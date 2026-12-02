use serde::{Deserialize, Serialize};

pub type SessionId = String;
pub type TurnId = String;
pub type UtteranceId = String;
pub type SpeakerId = String;
pub type TrackId = String;
pub type RevisionId = u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HypothesisStability {
    Partial,
    Stable,
    Final,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioObservation {
    pub session_id: SessionId,
    pub source_track_id: Option<TrackId>,
    pub timestamp_ms: u64,
    pub sample_rate_hz: u32,
    pub pcm_f32: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeechHypothesis {
    pub session_id: SessionId,
    pub utterance_id: UtteranceId,
    pub speaker_id: Option<SpeakerId>,
    pub revision: RevisionId,
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
    pub stability: HypothesisStability,
    pub overlap: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerActivity {
    pub speaker_id: SpeakerId,
    pub start_ms: u64,
    pub end_ms: u64,
    pub confidence: Option<f32>,
    pub source_evidence: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EndOfUtterance {
    pub utterance_id: UtteranceId,
    pub timestamp_ms: u64,
    pub detector: String,
    pub confidence: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IdentityUpdated {
    pub speaker_id: SpeakerId,
    pub name: Option<String>,
    pub evidence: String,
    pub revision: RevisionId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum FloorState {
    Listening,
    UserActive,
    EndCandidate,
    AssistantResponding,
    Yielding,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum FloorAction {
    Listen,
    Wait,
    Acknowledge,
    Speak,
    Yield,
    Interrupt,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FloorDecision {
    pub action: FloorAction,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InjectedFact {
    pub text: String,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextInjection {
    pub session_id: SessionId,
    pub turn_id: TurnId,
    pub revision_id: RevisionId,
    #[serde(default)]
    pub facts: Vec<InjectedFact>,
    /// Optional authoritative dialogue / real response produced by the external MCP client (e.g. Hermes)
    /// to transition into seamlessly from whatever speculative words Gemma 4 E2B has already spoken.
    #[serde(default)]
    pub response_text: Option<String>,
    #[serde(default)]
    pub guidance: Option<String>,
    #[serde(default)]
    pub expires_at_ms: Option<u64>,
    /// Explicitly dismisses the turn silently (e.g. side-speech to someone else in the room)
    /// without speaking any continuation or fallback.
    #[serde(default)]
    pub silent: bool,
    /// When `true` and the target turn already timed out or closed while no newer user turn is
    /// awaiting MCP, automatically delivers non-empty `response_text` as proactive speech.
    #[serde(default)]
    pub deliver_if_stale: bool,
}

impl ContextInjection {
    /// Returns `true` when this injection dismisses the turn silently without speaking aloud
    /// (`silent: true`, or `response_text: ""` with empty `facts`).
    pub fn is_silent_dismissal(&self) -> bool {
        self.silent
            || (self.facts.is_empty()
                && self
                    .response_text
                    .as_deref()
                    .is_some_and(|s| s.trim().is_empty()))
    }
}

/// Controls how QuixiVoice routes incoming user utterances between instant local answers and MCP hold-then-silence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RoutingMode {
    /// Gemma 4 E2B answers greetings, identity, capabilities, small talk, and pinned facts locally
    /// (`[DIRECT]`), and speaks a single brief hold sentence + waits silently for MCP on external lookups (`[HOLD]`).
    #[default]
    Auto,
    /// Always speak one brief hold sentence and wait silently for MCP `context.inject`.
    AlwaysHold,
    /// Answer locally from scenario + pinned facts without waiting on MCP.
    LocalOnly,
}

/// Per-turn routing decision made during initial speech planning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TurnRouteMode {
    /// Answered locally and completely; turn finishes without waiting on MCP.
    Direct,
    /// Spoke a single brief hold acknowledgment; waiting silently for MCP `context.inject`.
    #[default]
    Hold,
    /// User addressed the external MCP agent directly (e.g. "Antigravity, ..."); QuixiVoice stays
    /// completely silent and forwards the turn straight to MCP `turn_wait_next` -> `context_inject`.
    SilentHold,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InitialTurnPlan {
    pub route: TurnRouteMode,
    pub clauses: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedFact {
    pub key: String,
    pub value: String,
}

fn default_wake_phrases() -> Vec<String> {
    vec![
        "antigravity".to_string(),
        "anti gravity".to_string(),
        "anti-gravity".to_string(),
        "integ gravity".to_string(),
        "anti grav".to_string(),
        "anti-grav".to_string(),
    ]
}

/// Agent persona, capabilities, routing mode, greeting, and persistent session facts configured via MCP.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScenarioConfig {
    pub agent_name: String,
    #[serde(default)]
    pub purpose: Option<String>,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub limitations: Vec<String>,
    #[serde(default)]
    pub tone: Option<String>,
    #[serde(default)]
    pub routing_mode: RoutingMode,
    #[serde(default)]
    pub greeting: Option<String>,
    #[serde(default)]
    pub pinned_facts: Vec<PinnedFact>,
    #[serde(default = "default_wake_phrases")]
    pub wake_phrases: Vec<String>,
}

impl Default for ScenarioConfig {
    fn default() -> Self {
        Self {
            agent_name: "QuixiVoice".to_string(),
            purpose: None,
            capabilities: Vec::new(),
            limitations: Vec::new(),
            tone: None,
            routing_mode: RoutingMode::Auto,
            greeting: None,
            pinned_facts: Vec::new(),
            wake_phrases: default_wake_phrases(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScenarioPatch {
    #[serde(default)]
    pub replace: bool,
    #[serde(default)]
    pub agent_name: Option<String>,
    #[serde(default)]
    pub purpose: Option<Option<String>>,
    #[serde(default)]
    pub capabilities: Option<Vec<String>>,
    #[serde(default)]
    pub limitations: Option<Vec<String>>,
    #[serde(default)]
    pub tone: Option<Option<String>>,
    #[serde(default)]
    pub routing_mode: Option<RoutingMode>,
    #[serde(default)]
    pub greeting: Option<Option<String>>,
    #[serde(default)]
    pub pinned_facts: Option<Vec<PinnedFact>>,
    #[serde(default)]
    pub wake_phrases: Option<Vec<String>>,
}

impl ScenarioConfig {
    pub fn apply_patch(&mut self, patch: &ScenarioPatch) {
        if patch.replace {
            *self = Self::default();
        }
        if let Some(name) = &patch.agent_name {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                self.agent_name = trimmed.to_string();
            }
        }
        if let Some(purpose) = &patch.purpose {
            self.purpose = purpose
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
        }
        if let Some(caps) = &patch.capabilities {
            self.capabilities = caps
                .iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
        }
        if let Some(lims) = &patch.limitations {
            self.limitations = lims
                .iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
        }
        if let Some(tone) = &patch.tone {
            self.tone = tone
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
        }
        if let Some(mode) = patch.routing_mode {
            self.routing_mode = mode;
        }
        if let Some(greeting) = &patch.greeting {
            self.greeting = greeting
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
        }
        if let Some(facts) = &patch.pinned_facts {
            self.pinned_facts.clear();
            self.upsert_pinned_facts(facts);
        }
        if let Some(phrases) = &patch.wake_phrases {
            self.wake_phrases = phrases
                .iter()
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect();
        }
    }

    /// Returns `true` when `user_text` contains one of the configured MCP agent wake phrases
    /// (e.g. `"antigravity"`, `"anti gravity"`, `"integ gravity"`), indicating QuixiVoice should
    /// stay silent and pass the turn straight through to the external MCP agent.
    pub fn matches_agent_wake_phrase(&self, user_text: &str) -> bool {
        if self.wake_phrases.is_empty() {
            return false;
        }
        let lower = user_text.to_ascii_lowercase();
        self.wake_phrases.iter().any(|p| {
            let pat = p.trim();
            !pat.is_empty() && lower.contains(pat)
        })
    }

    pub fn upsert_pinned_facts(&mut self, facts: &[PinnedFact]) {
        for f in facts {
            let k = f.key.trim();
            let v = f.value.trim();
            if k.is_empty() {
                continue;
            }
            if let Some(existing) = self
                .pinned_facts
                .iter_mut()
                .find(|e| e.key.eq_ignore_ascii_case(k))
            {
                existing.key = k.to_string();
                existing.value = v.to_string();
            } else {
                self.pinned_facts.push(PinnedFact {
                    key: k.to_string(),
                    value: v.to_string(),
                });
            }
        }
    }

    pub fn remove_pinned_keys(&mut self, keys: &[String]) {
        self.pinned_facts
            .retain(|e| !keys.iter().any(|k| e.key.eq_ignore_ascii_case(k.trim())));
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BuiltinVoiceDescriptor {
    pub id: String,
    pub name: String,
    pub gender: String,
    pub language: String,
    pub accent: String,
    pub description: String,
    pub recommended_for: String,
    pub is_default: bool,
}

/// Returns the built-in English SFT IP voices shipped inside `Ming-3.0-TTS-0.5B`.
pub fn builtin_tts_voices() -> Vec<BuiltinVoiceDescriptor> {
    vec![
        BuiltinVoiceDescriptor {
            id: "US_Emma".to_string(),
            name: "Emma (US)".to_string(),
            gender: "Female".to_string(),
            language: "en-US".to_string(),
            accent: "General American".to_string(),
            description: "Warm, clear, conversational American English female voice with natural everyday pacing.".to_string(),
            recommended_for: "Default conversational assistant, support, concierge, and friendly dialogue".to_string(),
            is_default: true,
        },
        BuiltinVoiceDescriptor {
            id: "US_James".to_string(),
            name: "James (US)".to_string(),
            gender: "Male".to_string(),
            language: "en-US".to_string(),
            accent: "General American".to_string(),
            description: "Calm, articulate American English male baritone with steady, grounded delivery.".to_string(),
            recommended_for: "Technical copilot, executive briefings, narration, and steady guidance".to_string(),
            is_default: false,
        },
        BuiltinVoiceDescriptor {
            id: "UK_George".to_string(),
            name: "George (UK)".to_string(),
            gender: "Male".to_string(),
            language: "en-GB".to_string(),
            accent: "British (RP)".to_string(),
            description: "Polished, composed British English male voice with crisp diction and studio cadence.".to_string(),
            recommended_for: "Butler/steward personas, formal briefings, storytelling, and analytical explanations".to_string(),
            is_default: false,
        },
        BuiltinVoiceDescriptor {
            id: "UK_Charlotte".to_string(),
            name: "Charlotte (UK)".to_string(),
            gender: "Female".to_string(),
            language: "en-GB".to_string(),
            accent: "British (RP)".to_string(),
            description: "Bright, expressive British English female voice with refined, engaging warmth.".to_string(),
            recommended_for: "Interactive tutoring, creative brainstorming, host/guide personas, and lively chat".to_string(),
            is_default: false,
        },
    ]
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PronunciationRule {
    pub term: String,
    pub spoken: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceSessionConfig {
    pub voice_id: Option<String>,
    pub voice_ref_wav: Option<String>,
    /// Original reference specifier passed to `voice.configure` (filesystem path, URL, or `laion:<cid>`).
    #[serde(default)]
    pub voice_ref_source: Option<String>,
    /// Human-readable voice title (e.g. `"Emma (US)"` or LAION `"Ethereal Synth-Aide"`).
    #[serde(default)]
    pub voice_label: Option<String>,
    pub style_instruction: Option<String>,
    #[serde(default)]
    pub pronunciations: Vec<PronunciationRule>,
}

impl Default for VoiceSessionConfig {
    fn default() -> Self {
        Self {
            voice_id: Some("US_Emma".to_string()),
            voice_ref_wav: None,
            voice_ref_source: None,
            voice_label: Some("Emma (US)".to_string()),
            style_instruction: None,
            pronunciations: vec![PronunciationRule {
                term: "QuixiVoice".to_string(),
                spoken: "Quick-see Voice".to_string(),
            }],
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceConfigPatch {
    #[serde(default)]
    pub voice_id: Option<Option<String>>,
    #[serde(default)]
    pub voice_ref_wav: Option<Option<String>>,
    #[serde(default)]
    pub voice_ref_source: Option<Option<String>>,
    #[serde(default)]
    pub voice_label: Option<Option<String>>,
    #[serde(default)]
    pub style_instruction: Option<Option<String>>,
    #[serde(default)]
    pub pronunciations: Option<Vec<PronunciationRule>>,
    #[serde(default)]
    pub clear_pronunciations: bool,
}

impl VoiceSessionConfig {
    pub fn apply_patch(&mut self, patch: &VoiceConfigPatch) {
        if let Some(vid) = &patch.voice_id {
            self.voice_id = vid
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            // Switching to an explicit built-in voice clears any previous zero-shot reference WAV
            // unless a new `voice_ref_wav` is also supplied in the same patch.
            if self.voice_id.is_some() && patch.voice_ref_wav.is_none() {
                self.voice_ref_wav = None;
                self.voice_ref_source = None;
                if patch.voice_label.is_none() {
                    self.voice_label = builtin_tts_voices()
                        .into_iter()
                        .find(|b| Some(b.id.as_str()) == self.voice_id.as_deref())
                        .map(|b| b.name);
                }
            }
        }
        if let Some(wav) = &patch.voice_ref_wav {
            self.voice_ref_wav = wav
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
            // Activating a zero-shot reference voice clears built-in `voice_id` unless explicitly kept.
            if self.voice_ref_wav.is_some() && patch.voice_id.is_none() {
                self.voice_id = None;
            }
            if self.voice_ref_wav.is_none() && patch.voice_ref_source.is_none() {
                self.voice_ref_source = None;
            }
        }
        if let Some(src) = &patch.voice_ref_source {
            self.voice_ref_source = src
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
        }
        if let Some(lbl) = &patch.voice_label {
            self.voice_label = lbl
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
        }
        if let Some(style) = &patch.style_instruction {
            self.style_instruction = style
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned);
        }
        if patch.clear_pronunciations {
            self.pronunciations.clear();
        }
        if let Some(rules) = &patch.pronunciations {
            for r in rules {
                let term = r.term.trim();
                let spoken = r.spoken.trim();
                if term.is_empty() {
                    continue;
                }
                if let Some(existing) = self
                    .pronunciations
                    .iter_mut()
                    .find(|e| e.term.eq_ignore_ascii_case(term))
                {
                    existing.term = term.to_string();
                    existing.spoken = spoken.to_string();
                } else {
                    self.pronunciations.push(PronunciationRule {
                        term: term.to_string(),
                        spoken: spoken.to_string(),
                    });
                }
            }
        }
    }
}

/// Applies case-insensitive pronunciation substitutions on word boundaries (longest match first).
pub fn apply_pronunciations(text: &str, rules: &[PronunciationRule]) -> String {
    if rules.is_empty() || text.is_empty() {
        return text.to_string();
    }
    let mut active: Vec<&PronunciationRule> = rules
        .iter()
        .filter(|r| !r.term.trim().is_empty())
        .collect();
    if active.is_empty() {
        return text.to_string();
    }
    active.sort_by_key(|r| std::cmp::Reverse(r.term.len()));

    let mut current = text.to_string();
    for rule in active {
        let term = rule.term.as_str();
        if !term.is_ascii() {
            current = current.replace(term, &rule.spoken);
            continue;
        }
        let term_lower = term.to_ascii_lowercase();
        let req_left_boundary = term.chars().next().is_some_and(char::is_alphanumeric);
        let req_right_boundary = term.chars().last().is_some_and(char::is_alphanumeric);

        let mut out = String::with_capacity(current.len());
        let mut idx = 0usize;
        while idx < current.len() {
            let rem = &current[idx..];
            if rem.len() >= term.len()
                && rem.is_char_boundary(term.len())
                && rem[..term.len()].eq_ignore_ascii_case(&term_lower)
            {
                let left_ok = !req_left_boundary
                    || current[..idx]
                        .chars()
                        .next_back()
                        .is_none_or(|c| !c.is_alphanumeric());
                let right_ok = !req_right_boundary
                    || rem[term.len()..]
                        .chars()
                        .next()
                        .is_none_or(|c| !c.is_alphanumeric());
                if left_ok && right_ok {
                    out.push_str(&rule.spoken);
                    idx += term.len();
                    continue;
                }
            }
            let ch = rem.chars().next().unwrap();
            out.push(ch);
            idx += ch.len_utf8();
        }
        current = out;
    }
    current
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BargeInMode {
    #[default]
    Enabled,
    Strict,
    Disabled,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnTakingSessionConfig {
    pub turn_end_silence_ms: u64,
    pub vad_start_threshold: f32,
    pub vad_end_threshold: f32,
    pub barge_in_mode: BargeInMode,
}

impl Default for TurnTakingSessionConfig {
    fn default() -> Self {
        Self {
            turn_end_silence_ms: 928,
            vad_start_threshold: 0.50,
            vad_end_threshold: 0.20,
            barge_in_mode: BargeInMode::Enabled,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TurnTakingPatch {
    #[serde(default)]
    pub turn_end_silence_ms: Option<u64>,
    #[serde(default)]
    pub vad_start_threshold: Option<f32>,
    #[serde(default)]
    pub vad_end_threshold: Option<f32>,
    #[serde(default)]
    pub barge_in_mode: Option<BargeInMode>,
}

impl TurnTakingSessionConfig {
    pub fn apply_patch(&mut self, patch: &TurnTakingPatch) -> Result<(), String> {
        if let Some(ms) = patch.turn_end_silence_ms {
            if !(128..=10_000).contains(&ms) {
                return Err(format!(
                    "turn_end_silence_ms ({ms}) must be between 128 and 10000"
                ));
            }
            self.turn_end_silence_ms = ms;
        }
        if let Some(st) = patch.vad_start_threshold {
            if !(0.05..=0.98).contains(&st) {
                return Err(format!(
                    "vad_start_threshold ({st}) must be between 0.05 and 0.98"
                ));
            }
            self.vad_start_threshold = st;
        }
        if let Some(et) = patch.vad_end_threshold {
            if !(0.02..=0.95).contains(&et) {
                return Err(format!(
                    "vad_end_threshold ({et}) must be between 0.02 and 0.95"
                ));
            }
            self.vad_end_threshold = et;
        }
        if self.vad_end_threshold > self.vad_start_threshold {
            return Err(format!(
                "vad_end_threshold ({}) cannot exceed vad_start_threshold ({})",
                self.vad_end_threshold, self.vad_start_threshold
            ));
        }
        if let Some(mode) = patch.barge_in_mode {
            self.barge_in_mode = mode;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProactiveSpeechRequest {
    pub session_id: SessionId,
    pub text: String,
    #[serde(default)]
    pub interrupt_if_speaking: bool,
    #[serde(default)]
    pub turn_id: Option<TurnId>,
    #[serde(default)]
    pub extend_hard_timeout_ms: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pronunciation_rules_respect_word_boundaries_and_case() {
        let rules = vec![
            PronunciationRule {
                term: "QuixiVoice".into(),
                spoken: "Quick-see Voice".into(),
            },
            PronunciationRule {
                term: "AI".into(),
                spoken: "A I".into(),
            },
        ];
        let out = apply_pronunciations(
            "Hi! I'm quixivoice's AI helper in the rain.",
            &rules,
        );
        assert_eq!(out, "Hi! I'm Quick-see Voice's A I helper in the rain.");
    }
}
