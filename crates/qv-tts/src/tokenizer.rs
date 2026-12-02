use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use anyhow::{Context, Result, bail};
use qv_kernels::gguf::{GgufFile, GgufValue};
use serde::Deserialize;

pub const DENSE_SYSTEM_PREFIX: &str = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n";
pub const DENSE_USER_PREFIX: &str = "<|im_start|>user\n";
pub const DENSE_USER_SUFFIX: &str = "<|im_end|>\n";
pub const DENSE_ASSISTANT_PREFIX: &str = "<|im_start|>assistant\n";
pub const DENSE_SPEAKER_START: &str = "<|vision_start|>";
pub const DENSE_SPEAKER_PAD: &str = "<|vision_pad|>";
pub const DENSE_SPEAKER_END: &str = "<|vision_end|>\n";
pub const DENSE_INSTRUCTION_EOS: &str = "<|im_end|>";
pub const DEFAULT_TTS_PROMPT: &str = "Please generate speech based on the following description.\n";
pub const TEXT_INPUT_PREFIX: &str = " Text input:\n";
pub const AUDIO_START: &str = "<audio>";
pub const AUDIO_PATCH: &str = "<audioPatch>";

/// Built-in English SFT IP voices supported by `Ming-3.0-TTS-0.5B`.
pub const EN_IP_VOICES: &[&str] = &["US_Emma", "US_James", "UK_George", "UK_Charlotte"];

/// Locked special token IDs required by `inclusionAI/Ming-3.0-tts` (`prompt_contract.py`).
pub const EXPECTED_DENSE_TOKEN_IDS: &[(&str, i32)] = &[
    ("<|endoftext|>", 151_643),
    ("<|im_start|>", 151_644),
    ("<|im_end|>", 151_645),
    ("<|vision_start|>", 151_652),
    ("<|vision_end|>", 151_653),
    ("<|vision_pad|>", 151_654),
    ("<audioPatch>", 151_705),
    ("<audio>", 151_706),
];

#[derive(Debug, Deserialize)]
struct HfTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
    model: HfBpeModel,
}

#[derive(Debug, Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
}

#[derive(Debug, Deserialize)]
struct HfBpeModel {
    vocab: HashMap<String, u32>,
    merges: Vec<MergeRule>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum MergeRule {
    Pair([String; 2]),
    Line(String),
}

/// Extracts a named embedded file from `audiocpp.embedded_files.{names,offsets,data}`.
pub fn extract_embedded_file<'a>(gguf: &'a GgufFile, target_name: &str) -> Result<&'a [u8]> {
    let meta = gguf.metadata();
    let names = meta
        .get("audiocpp.embedded_files.names")
        .and_then(GgufValue::as_strings)
        .context("missing `audiocpp.embedded_files.names` in Ming 3.0 TTS GGUF")?;
    let idx = names
        .iter()
        .position(|n| n == target_name)
        .with_context(|| format!("embedded file `{target_name}` not found in Ming 3.0 TTS GGUF"))?;

    let offsets_val = meta
        .get("audiocpp.embedded_files.offsets")
        .context("missing `audiocpp.embedded_files.offsets` in Ming 3.0 TTS GGUF")?;
    let offsets: Vec<usize> = match offsets_val {
        GgufValue::U32s(v) => v.iter().map(|&x| x as usize).collect(),
        GgufValue::I32s(v) => v.iter().map(|&x| x.max(0) as usize).collect(),
        GgufValue::Values(vals) => vals
            .iter()
            .map(|v| {
                v.as_usize()
                    .context("non-integer element in `audiocpp.embedded_files.offsets`")
            })
            .collect::<Result<Vec<_>>>()?,
        other => bail!("unexpected GGUF value variant for `audiocpp.embedded_files.offsets`: {other:?}"),
    };

    if idx + 1 >= offsets.len() {
        bail!(
            "embedded file index {idx} out of bounds for offsets len {}",
            offsets.len()
        );
    }
    let data = meta
        .get("audiocpp.embedded_files.data")
        .and_then(GgufValue::as_bytes)
        .context("missing `audiocpp.embedded_files.data` byte payload in Ming 3.0 TTS GGUF")?;

    let start = offsets[idx];
    let end = offsets[idx + 1];
    if start > end || end > data.len() {
        bail!(
            "invalid embedded file byte range [{start}..{end}] for `{target_name}` (data len {})",
            data.len()
        );
    }
    Ok(&data[start..end])
}

/// Qwen2 byte-level BPE tokenizer + `Ming-3.0-tts` dense prompt builder loaded from embedded GGUF assets.
pub struct Ming3Tokenizer {
    vocab: HashMap<String, i32>,
    bpe_ranks: HashMap<(String, String), usize>,
    added_tokens_desc: Vec<(String, i32)>,
    byte_to_unicode: [char; 256],
}

impl Ming3Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let tok_bytes = extract_embedded_file(gguf, "tokenizer.json")?;
        Self::from_tokenizer_json_bytes(tok_bytes)
    }

    pub fn from_tokenizer_json_bytes(bytes: &[u8]) -> Result<Self> {
        let parsed: HfTokenizerJson = serde_json::from_slice(bytes)
            .context("failed to parse embedded `tokenizer.json` in Ming 3.0 TTS GGUF")?;

        let mut vocab = HashMap::with_capacity(parsed.model.vocab.len() + parsed.added_tokens.len());
        for (tok, id) in parsed.model.vocab {
            vocab.insert(tok, id as i32);
        }

        let mut added_tokens_desc = Vec::with_capacity(parsed.added_tokens.len());
        for at in parsed.added_tokens {
            let id = at.id as i32;
            vocab.insert(at.content.clone(), id);
            if !at.content.is_empty() {
                added_tokens_desc.push((at.content, id));
            }
        }
        // Greedy longest-token match first
        added_tokens_desc.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
        added_tokens_desc.dedup_by(|a, b| a.0 == b.0);

        let mut bpe_ranks = HashMap::with_capacity(parsed.model.merges.len());
        for (rank, rule) in parsed.model.merges.into_iter().enumerate() {
            match rule {
                MergeRule::Pair([a, b]) => {
                    bpe_ranks.insert((a, b), rank);
                }
                MergeRule::Line(line) => {
                    if let Some((a, b)) = line.split_once(' ') {
                        bpe_ranks.insert((a.to_owned(), b.to_owned()), rank);
                    }
                }
            }
        }

        let tokenizer = Self {
            vocab,
            bpe_ranks,
            added_tokens_desc,
            byte_to_unicode: build_gpt2_byte_to_unicode(),
        };
        tokenizer.validate_contract()?;
        Ok(tokenizer)
    }

    fn validate_contract(&self) -> Result<()> {
        for &(tok, expected_id) in EXPECTED_DENSE_TOKEN_IDS {
            let actual = self.token_to_id(tok);
            if actual != Some(expected_id) {
                bail!(
                    "Ming-3.0-tts tokenizer contract mismatch for `{tok}`: expected {expected_id}, got {actual:?}"
                );
            }
            let encoded = self.encode(tok)?;
            if encoded != [expected_id] {
                bail!(
                    "Ming-3.0-tts tokenizer split special token `{tok}` into {encoded:?} instead of [{expected_id}]"
                );
            }
        }
        Ok(())
    }

    pub fn token_to_id(&self, token: &str) -> Option<i32> {
        self.vocab.get(token).copied()
    }

    /// Encodes `text` matching HuggingFace `tokenizer.encode(text, add_special_tokens=False)`.
    pub fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let mut out = Vec::new();
        let mut cursor = 0usize;
        while cursor < text.len() {
            let rem = &text[cursor..];
            let mut best: Option<(usize, &str, i32)> = None;
            for (sp_str, sp_id) in &self.added_tokens_desc {
                if let Some(pos) = rem.find(sp_str.as_str()) {
                    match best {
                        None => best = Some((pos, sp_str.as_str(), *sp_id)),
                        Some((best_pos, best_str, _)) => {
                            if pos < best_pos || (pos == best_pos && sp_str.len() > best_str.len())
                            {
                                best = Some((pos, sp_str.as_str(), *sp_id));
                            }
                        }
                    }
                    if pos == 0 {
                        break;
                    }
                }
            }

            match best {
                Some((pos, sp_str, sp_id)) => {
                    if pos > 0 {
                        self.encode_raw_span(&rem[..pos], &mut out)?;
                    }
                    out.push(sp_id);
                    cursor += pos + sp_str.len();
                }
                None => {
                    self.encode_raw_span(rem, &mut out)?;
                    break;
                }
            }
        }
        Ok(out)
    }

    fn encode_raw_span(&self, raw: &str, out: &mut Vec<i32>) -> Result<()> {
        for piece in qwen2_pre_tokenize(raw) {
            self.bpe_encode_piece(piece, out)?;
        }
        Ok(())
    }

    fn bpe_encode_piece(&self, piece: &str, out: &mut Vec<i32>) -> Result<()> {
        if piece.is_empty() {
            return Ok(());
        }
        let mut mapped = String::with_capacity(piece.len() * 2);
        for &b in piece.as_bytes() {
            mapped.push(self.byte_to_unicode[b as usize]);
        }

        if let Some(&id) = self.vocab.get(&mapped) {
            out.push(id);
            return Ok(());
        }

        let symbols: Vec<String> = mapped.chars().map(|c| c.to_string()).collect();
        let n = symbols.len();
        if n == 1 {
            let id = self
                .vocab
                .get(&symbols[0])
                .copied()
                .with_context(|| format!("missing byte BPE symbol `{}`", symbols[0]))?;
            out.push(id);
            return Ok(());
        }

        let mut parts: Vec<String> = symbols;
        let mut prev: Vec<isize> = (0..n).map(|i| i as isize - 1).collect();
        let mut next: Vec<isize> = (0..n)
            .map(|i| if i + 1 < n { (i + 1) as isize } else { -1 })
            .collect();
        let mut alive = vec![true; n];

        let mut heap: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::new();
        for i in 0..(n - 1) {
            if let Some(&rank) = self.bpe_ranks.get(&(parts[i].clone(), parts[i + 1].clone())) {
                heap.push(Reverse((rank, i)));
            }
        }

        while let Some(Reverse((expected_rank, left))) = heap.pop() {
            if !alive[left] {
                continue;
            }
            let right_isize = next[left];
            if right_isize < 0 {
                continue;
            }
            let right = right_isize as usize;
            if !alive[right] {
                continue;
            }
            let Some(&cur_rank) = self
                .bpe_ranks
                .get(&(parts[left].clone(), parts[right].clone()))
            else {
                continue;
            };
            if cur_rank != expected_rank {
                continue;
            }

            let merged = format!("{}{}", parts[left], parts[right]);
            parts[left] = merged;
            alive[right] = false;
            let nr = next[right];
            next[left] = nr;
            if nr >= 0 {
                prev[nr as usize] = left as isize;
            }

            let pl = prev[left];
            if pl >= 0 {
                let p = pl as usize;
                if let Some(&r) = self.bpe_ranks.get(&(parts[p].clone(), parts[left].clone())) {
                    heap.push(Reverse((r, p)));
                }
            }
            if nr >= 0 {
                let r_idx = nr as usize;
                if let Some(&r) = self
                    .bpe_ranks
                    .get(&(parts[left].clone(), parts[r_idx].clone()))
                {
                    heap.push(Reverse((r, left)));
                }
            }
        }

        let mut cur = 0isize;
        while cur >= 0 {
            let idx = cur as usize;
            let tok = &parts[idx];
            let id = self
                .vocab
                .get(tok)
                .copied()
                .with_context(|| format!("missing merged BPE token `{tok}` in Ming vocab"))?;
            out.push(id);
            cur = next[idx];
        }
        Ok(())
    }

    /// Returns the constant prefix token IDs shared across all clauses for a given `language`.
    /// (`DENSE_SYSTEM_PREFIX + DENSE_USER_PREFIX + build_tts_prompt(language) + TEXT_INPUT_PREFIX`)
    pub fn build_constant_prefix_ids(&self, language: Option<&str>) -> Result<Vec<i32>> {
        let (ids, _) = self.build_constant_prefix_with_speaker(language, false)?;
        Ok(ids)
    }

    /// Returns `(prefix_ids, speaker_slot_pos)` matching `MingPrompt` in `audio.cpp/src/models/ming3_tts/prompt.cpp`.
    ///
    /// When `has_speaker` is `true`, inserts `"  speaker_1:<|vision_start|><|vision_pad|><|vision_end|>\n"`
    /// immediately before `" Text input:\n"`, returning `Some(speaker_pad_index)` where `<|vision_pad|>` (`151654`)
    /// resides so the projected `CAM++` `[896]` vector replaces that embedding slot.
    pub fn build_constant_prefix_with_speaker(
        &self,
        language: Option<&str>,
        has_speaker: bool,
    ) -> Result<(Vec<i32>, Option<usize>)> {
        let user_prompt = build_tts_prompt(language);
        let mut ids = self.encode(DENSE_SYSTEM_PREFIX)?;
        ids.extend(self.encode(DENSE_USER_PREFIX)?);
        ids.extend(self.encode(&user_prompt)?);
        let mut speaker_pos = None;
        if has_speaker {
            ids.extend(self.encode("  speaker_1:")?);
            ids.extend(self.encode(DENSE_SPEAKER_START)?);
            let pad_idx = ids.len();
            ids.extend(self.encode(DENSE_SPEAKER_PAD)?);
            if ids.get(pad_idx).copied() != Some(151_654) {
                bail!(
                    "expected `<|vision_pad|>` (151654) at speaker slot {pad_idx}, got {:?}",
                    ids.get(pad_idx)
                );
            }
            speaker_pos = Some(pad_idx);
            ids.extend(self.encode(DENSE_SPEAKER_END)?);
        }
        ids.extend(self.encode(TEXT_INPUT_PREFIX)?);
        Ok((ids, speaker_pos))
    }

    /// Builds the per-clause suffix token IDs appended immediately after [`Self::build_constant_prefix_ids`]:
    /// `encode(text.trim()) + encode(DENSE_USER_SUFFIX) + encode(DENSE_ASSISTANT_PREFIX) + instruction_block + encode("<audio>")`.
    pub fn build_clause_suffix_ids(
        &self,
        clause_text: &str,
        voice_id: Option<&str>,
        style_instruction: Option<&str>,
    ) -> Result<Vec<i32>> {
        let trimmed = clause_text.trim();
        let mut ids = self.encode(trimmed)?;
        ids.extend(self.encode(DENSE_USER_SUFFIX)?);
        ids.extend(self.encode(DENSE_ASSISTANT_PREFIX)?);

        let instruction = if let Some(ip) = voice_id.map(str::trim).filter(|s| !s.is_empty()) {
            Some(build_ip_instruction_json(ip))
        } else {
            style_instruction
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(build_style_instruction_json)
        };

        if let Some(inst) = instruction {
            ids.extend(self.encode(&inst)?);
            ids.extend(self.encode(DENSE_INSTRUCTION_EOS)?);
        }
        ids.extend(self.encode(AUDIO_START)?);
        Ok(ids)
    }

    /// Full sequence matching `prompt_contract.build_input_ids` for dense `Ming-3.0-tts-0.5b`.
    pub fn build_full_input_ids(
        &self,
        clause_text: &str,
        language: Option<&str>,
        voice_id: Option<&str>,
        style_instruction: Option<&str>,
    ) -> Result<Vec<i32>> {
        let mut ids = self.build_constant_prefix_ids(language)?;
        ids.extend(self.build_clause_suffix_ids(clause_text, voice_id, style_instruction)?);
        Ok(ids)
    }
}

pub fn build_tts_prompt(target_language: Option<&str>) -> String {
    let Some(lang) = target_language.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_TTS_PROMPT.to_owned();
    };
    let name = match lang.to_ascii_lowercase().as_str() {
        "zh" | "zh-cn" | "chinese" | "yue" | "zh-yue" | "cantonese" => "Chinese",
        "en" | "english" => "English",
        "ja" | "japanese" => "Japanese",
        "ko" | "korean" => "Korean",
        "de" | "german" => "German",
        "fr" | "french" => "French",
        "es" | "spanish" => "Spanish",
        _ => lang,
    };
    format!("{DEFAULT_TTS_PROMPT}Target language: {name}.\n")
}

/// Exact SFT JSON caption for built-in IP voices (`US_Emma`, `US_James`, `UK_George`, `UK_Charlotte`),
/// matching `tts_tasks.build_structured_instruction(ip=voice_id, schema="zh")` character-for-character.
pub fn build_ip_instruction_json(voice_id: &str) -> String {
    let escaped = escape_json_str(voice_id);
    format!(
        "{{\"audio_sequence\": [{{\"序号\": 1, \"说话人\": \"speaker_1\", \"方言\": null, \"风格\": null, \"语速\": null, \"基频\": null, \"音量\": null, \"情感\": null, \"BGM\": {{\"Genre\": null, \"Mood\": null, \"Instrument\": null, \"Theme\": null, \"ENV\": null, \"SNR\": null}}, \"IP\": \"{escaped}\"}}]}}"
    )
}

/// Exact SFT JSON caption for `VOICE_DESIGN` / `STYLE` description (`schema="zh"`).
pub fn build_style_instruction_json(style: &str) -> String {
    let escaped = escape_json_str(style);
    format!(
        "{{\"audio_sequence\": [{{\"序号\": 1, \"说话人\": \"speaker_1\", \"方言\": null, \"风格\": \"{escaped}\", \"语速\": null, \"基频\": null, \"音量\": null, \"情感\": null, \"BGM\": {{\"Genre\": null, \"Mood\": null, \"Instrument\": null, \"Theme\": null, \"ENV\": null, \"SNR\": null}}, \"IP\": null}}]}}"
    )
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

fn build_gpt2_byte_to_unicode() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut extra = 0u32;
    for b in 0u16..=255 {
        let is_direct = (b'!' as u16..=b'~' as u16).contains(&b)
            || (0xA1..=0xAC).contains(&b)
            || (0xAE..=0xFF).contains(&b);
        if is_direct {
            map[b as usize] = char::from_u32(b as u32).unwrap();
        } else {
            map[b as usize] = char::from_u32(256 + extra).unwrap();
            extra += 1;
        }
    }
    map
}

#[inline]
fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
fn is_number(c: char) -> bool {
    c.is_numeric()
}

#[inline]
fn is_newline(c: char) -> bool {
    c == '\r' || c == '\n'
}

#[inline]
fn is_punct_or_sym(c: char) -> bool {
    !c.is_whitespace() && !is_letter(c) && !is_number(c)
}

/// Exact zero-dependency scanner for Qwen2's pre-tokenization pattern:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn qwen2_pre_tokenize(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    let indices: Vec<(usize, char)> = text.char_indices().collect();
    let n = indices.len();
    let byte_at = |ci: usize| -> usize {
        if ci < n { indices[ci].0 } else { text.len() }
    };

    let mut pieces = Vec::new();
    let mut i = 0usize;
    while i < n {
        let c = indices[i].1;

        // 1. `(?i:'s|'t|'re|'ve|'m|'ll|'d)`
        if c == '\'' && i + 1 < n {
            if i + 2 < n {
                let c1 = indices[i + 1].1.to_ascii_lowercase();
                let c2 = indices[i + 2].1.to_ascii_lowercase();
                if matches!((c1, c2), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
                    pieces.push(&text[byte_at(i)..byte_at(i + 3)]);
                    i += 3;
                    continue;
                }
            }
            let c1 = indices[i + 1].1.to_ascii_lowercase();
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                pieces.push(&text[byte_at(i)..byte_at(i + 2)]);
                i += 2;
                continue;
            }
        }

        // 2. `[^\r\n\p{L}\p{N}]?\p{L}+`
        if is_letter(c) || (!is_newline(c) && !is_number(c) && i + 1 < n && is_letter(indices[i + 1].1))
        {
            let start = i;
            i += 1;
            while i < n && is_letter(indices[i].1) {
                i += 1;
            }
            pieces.push(&text[byte_at(start)..byte_at(i)]);
            continue;
        }

        // 3. `\p{N}` (single numeric character per Qwen2 split rule)
        if is_number(c) {
            pieces.push(&text[byte_at(i)..byte_at(i + 1)]);
            i += 1;
            continue;
        }

        // 4. ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        if is_punct_or_sym(c) || (c == ' ' && i + 1 < n && is_punct_or_sym(indices[i + 1].1)) {
            let start = i;
            if c == ' ' {
                i += 1;
            }
            while i < n && is_punct_or_sym(indices[i].1) {
                i += 1;
            }
            while i < n && is_newline(indices[i].1) {
                i += 1;
            }
            pieces.push(&text[byte_at(start)..byte_at(i)]);
            continue;
        }

        // 5-7. `\s*[\r\n]+|\s+(?!\S)|\s+`
        if c.is_whitespace() {
            let start = i;
            let mut ws_end = i;
            let mut last_nl: Option<usize> = None;
            while ws_end < n && indices[ws_end].1.is_whitespace() {
                if is_newline(indices[ws_end].1) {
                    last_nl = Some(ws_end);
                }
                ws_end += 1;
            }
            if let Some(nl_idx) = last_nl {
                // `\s*[\r\n]+` consumes up through the last `\r`/`\n` in the whitespace run
                i = nl_idx + 1;
                pieces.push(&text[byte_at(start)..byte_at(i)]);
                continue;
            }
            let run_len = ws_end - start;
            if ws_end < n && run_len > 1 {
                // `\s+(?!\S)` leaves the final space to attach to the upcoming token
                i = ws_end - 1;
            } else {
                i = ws_end;
            }
            pieces.push(&text[byte_at(start)..byte_at(i)]);
            continue;
        }

        // Fallback (unreachable since every char is letter, number, whitespace, or punct/sym)
        pieces.push(&text[byte_at(i)..byte_at(i + 1)]);
        i += 1;
    }

    pieces
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ip_instruction_json_matches_sft_contract() {
        let s = build_ip_instruction_json("US_Emma");
        assert_eq!(
            s,
            "{\"audio_sequence\": [{\"序号\": 1, \"说话人\": \"speaker_1\", \"方言\": null, \"风格\": null, \"语速\": null, \"基频\": null, \"音量\": null, \"情感\": null, \"BGM\": {\"Genre\": null, \"Mood\": null, \"Instrument\": null, \"Theme\": null, \"ENV\": null, \"SNR\": null}, \"IP\": \"US_Emma\"}]}"
        );
    }

    #[test]
    fn qwen2_pre_tokenize_splits_json_and_contractions_cleanly() {
        let toks = qwen2_pre_tokenize("I'm checking: 42.\n  speaker_1:");
        assert_eq!(
            toks,
            vec!["I", "'m", " checking", ":", " ", "4", "2", ".\n", " ", " speaker", "_", "1", ":"]
        );
    }
}
