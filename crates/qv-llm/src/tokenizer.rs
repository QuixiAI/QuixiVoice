use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use anyhow::{Context, Result, bail};
use qv_kernels::gguf::GgufFile;

const METASPACE: &str = "\u{2581}";

/// Exact Gemma 4 BPE tokenizer + streaming clause detokenizer loaded directly from GGUF metadata.
///
/// Mirrors `llama.cpp`'s `LLAMA_VOCAB_PRE_TYPE_GEMMA4` (`tokenizer.ggml.model == "gemma4"`):
/// - Special/control tokens (`<bos>`, `<eos>`, `<|turn>`, `<turn|>`, `<|channel>`, `<channel|>`, etc.)
///   are partitioned prior to BPE encoding.
/// - Raw text replaces ASCII `' '` with `▁` (`\u{2581}`, `add_space_prefix = false`), splits on `\n`
///   runs vs non-`\n` runs, and merges bigrams in priority-queue rank order (`tokenizer.ggml.merges`).
pub struct Gemma4Tokenizer {
    tokens: Vec<String>,
    token_types: Vec<i32>,
    token_to_id: HashMap<String, i32>,
    bpe_ranks: HashMap<(String, String), usize>,
    special_tokens_desc: Vec<(String, i32)>,
    byte_tokens: [i32; 256],
    bos_id: i32,
    eos_id: i32,
    eog_ids: HashSet<i32>,
    channel_open_id: Option<i32>,
    channel_close_id: Option<i32>,
}

impl Gemma4Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let meta = gguf.metadata();
        let tokens = meta
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_strings())
            .context("missing `tokenizer.ggml.tokens` string array in Gemma 4 GGUF")?
            .to_vec();

        let token_types = meta
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_i32s())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| vec![1; tokens.len()]);

        let merges_raw = meta
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_strings())
            .context("missing `tokenizer.ggml.merges` string array in Gemma 4 GGUF")?;

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (idx, tok) in tokens.iter().enumerate() {
            token_to_id.entry(tok.clone()).or_insert(idx as i32);
        }

        let mut bpe_ranks = HashMap::with_capacity(merges_raw.len());
        for (rank, entry) in merges_raw.iter().enumerate() {
            // Matches `llama-vocab.cpp`: `const char * sep = *word ? strchr(word + 1, ' ') : nullptr;`
            // Search raw UTF-8 bytes starting at byte 1 (`0x20` ASCII space never appears inside UTF-8 continuation bytes).
            if entry.len() > 1
                && let Some(rel) = entry.as_bytes()[1..].iter().position(|&b| b == b' ')
            {
                let sep = 1 + rel;
                let first = entry[..sep].to_owned();
                let second = entry[sep + 1..].to_owned();
                bpe_ranks.insert((first, second), rank);
            }
        }

        let mut byte_tokens = [-1i32; 256];
        for b in 0..=255u8 {
            let tag = format!("<0x{b:02X}>");
            if let Some(&id) = token_to_id.get(&tag) {
                byte_tokens[b as usize] = id;
            }
        }

        // Collect active control / user-defined special tokens (excluding `<unused...>` and `<0xXX>`)
        let mut special_tokens_desc = Vec::new();
        for (idx, tok) in tokens.iter().enumerate() {
            let ty = token_types.get(idx).copied().unwrap_or(1);
            let is_named_special = matches!(
                tok.as_str(),
                "<bos>"
                    | "<eos>"
                    | "<pad>"
                    | "<unk>"
                    | "<mask>"
                    | "<|turn>"
                    | "<turn|>"
                    | "<|channel>"
                    | "<channel|>"
                    | "<|think|>"
                    | "<|tool>"
                    | "<tool|>"
                    | "<|tool_call>"
                    | "<tool_call|>"
                    | "<|tool_response>"
                    | "<tool_response|>"
                    | "<|\"|>"
            );
            let is_ctrl = (ty == 3 || ty == 4)
                && !tok.starts_with("<unused")
                && !(tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>'));
            if (is_named_special || is_ctrl) && !tok.is_empty() {
                special_tokens_desc.push((tok.clone(), idx as i32));
            }
        }
        // Greedy longest-token match first
        special_tokens_desc.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
        special_tokens_desc.dedup_by(|a, b| a.1 == b.1);

        let bos_id = gguf
            .get_u32("tokenizer.ggml.bos_token_id")
            .unwrap_or(2) as i32;
        let eos_id = gguf
            .get_u32("tokenizer.ggml.eos_token_id")
            .unwrap_or(1) as i32;

        let mut eog_ids = HashSet::from([eos_id]);
        for name in ["<eos>", "<turn|>", "<|tool_response>", "<end_of_turn>"] {
            if let Some(&id) = token_to_id.get(name) {
                eog_ids.insert(id);
            }
        }

        let channel_open_id = token_to_id.get("<|channel>").copied();
        let channel_close_id = token_to_id.get("<channel|>").copied();

        Ok(Self {
            tokens,
            token_types,
            token_to_id,
            bpe_ranks,
            special_tokens_desc,
            byte_tokens,
            bos_id,
            eos_id,
            eog_ids,
            channel_open_id,
            channel_close_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn bos_id(&self) -> i32 {
        self.bos_id
    }

    pub fn eos_id(&self) -> i32 {
        self.eos_id
    }

    pub fn is_eog(&self, token_id: i32) -> bool {
        self.eog_ids.contains(&token_id)
    }

    pub fn channel_open_id(&self) -> Option<i32> {
        self.channel_open_id
    }

    pub fn channel_close_id(&self) -> Option<i32> {
        self.channel_close_id
    }

    pub fn token_str(&self, id: i32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// Encodes `text` into Gemma 4 token IDs.
    /// When `parse_special` is true, control tokens like `<bos>`, `<|turn>`, `<turn|>` are parsed directly.
    /// When `add_bos` is true, prepends `<bos>` unless the sequence already begins with `<bos>`.
    pub fn encode(&self, text: &str, add_bos: bool, parse_special: bool) -> Result<Vec<i32>> {
        let mut out = Vec::new();
        if add_bos {
            out.push(self.bos_id);
        }

        if parse_special {
            let mut cursor = 0usize;
            while cursor < text.len() {
                let rem = &text[cursor..];
                let mut best_match: Option<(usize, &str, i32)> = None;
                for (sp_str, sp_id) in &self.special_tokens_desc {
                    if let Some(pos) = rem.find(sp_str.as_str()) {
                        match best_match {
                            None => best_match = Some((pos, sp_str.as_str(), *sp_id)),
                            Some((best_pos, best_str, _)) => {
                                if pos < best_pos
                                    || (pos == best_pos && sp_str.len() > best_str.len())
                                {
                                    best_match = Some((pos, sp_str.as_str(), *sp_id));
                                }
                            }
                        }
                        if pos == 0 {
                            break;
                        }
                    }
                }

                match best_match {
                    Some((pos, sp_str, sp_id)) => {
                        if pos > 0 {
                            self.encode_raw_fragment(&rem[..pos], &mut out)?;
                        }
                        if !(sp_id == self.bos_id && out.len() == 1 && out[0] == self.bos_id) {
                            out.push(sp_id);
                        }
                        cursor += pos + sp_str.len();
                    }
                    None => {
                        self.encode_raw_fragment(rem, &mut out)?;
                        break;
                    }
                }
            }
        } else if !text.is_empty() {
            self.encode_raw_fragment(text, &mut out)?;
        }

        Ok(out)
    }

    fn encode_raw_fragment(&self, raw: &str, out: &mut Vec<i32>) -> Result<()> {
        if raw.is_empty() {
            return Ok(());
        }
        let escaped = raw.replace(' ', METASPACE);

        // Split into maximal runs of `\n` vs non-`\n` (`[^\n]+|[\n]+`)
        let bytes = escaped.as_bytes();
        let mut idx = 0usize;
        while idx < bytes.len() {
            let is_nl = bytes[idx] == b'\n';
            let start = idx;
            while idx < bytes.len() && (bytes[idx] == b'\n') == is_nl {
                idx += 1;
            }
            let word = &escaped[start..idx];
            if is_nl
                && let Some(&tok_id) = self.token_to_id.get(word)
            {
                out.push(tok_id);
                continue;
            }
            self.bpe_encode_word(word, out)?;
        }
        Ok(())
    }

    fn bpe_encode_word(&self, word: &str, out: &mut Vec<i32>) -> Result<()> {
        if word.is_empty() {
            return Ok(());
        }

        #[derive(Clone)]
        struct Sym {
            start: usize,
            len: usize,
            prev: isize,
            next: isize,
        }

        let mut symbols = Vec::new();
        for (char_idx, (byte_off, ch)) in word.char_indices().enumerate() {
            let ch_len = ch.len_utf8();
            symbols.push(Sym {
                start: byte_off,
                len: ch_len,
                prev: (char_idx as isize) - 1,
                next: if byte_off + ch_len == word.len() {
                    -1
                } else {
                    (char_idx + 1) as isize
                },
            });
        }

        // Heap item: `(Reverse(rank), Reverse(left_idx), right_idx, expected_merged_len)`
        let mut heap: BinaryHeap<(Reverse<usize>, Reverse<usize>, usize, usize)> =
            BinaryHeap::new();

        let push_bigram =
            |left: isize,
             right: isize,
             syms: &[Sym],
             heap: &mut BinaryHeap<(Reverse<usize>, Reverse<usize>, usize, usize)>| {
                if left < 0 || right < 0 {
                    return;
                }
                let l = &syms[left as usize];
                let r = &syms[right as usize];
                if l.len == 0 || r.len == 0 {
                    return;
                }
                let l_str = &word[l.start..l.start + l.len];
                let r_str = &word[r.start..r.start + r.len];
                // Temporary pair lookup
                if let Some(&rank) = self
                    .bpe_ranks
                    .get(&(l_str.to_owned(), r_str.to_owned()))
                {
                    heap.push((
                        Reverse(rank),
                        Reverse(left as usize),
                        right as usize,
                        l.len + r.len,
                    ));
                }
            };

        for i in 1..symbols.len() {
            push_bigram((i - 1) as isize, i as isize, &symbols, &mut heap);
        }

        while let Some((Reverse(_rank), Reverse(left), right, expected_len)) = heap.pop() {
            if symbols[left].len == 0
                || symbols[right].len == 0
                || symbols[left].next != right as isize
                || symbols[left].len + symbols[right].len != expected_len
            {
                continue;
            }
            let right_next = symbols[right].next;
            symbols[left].len += symbols[right].len;
            symbols[right].len = 0;
            symbols[left].next = right_next;
            if right_next >= 0 {
                symbols[right_next as usize].prev = left as isize;
            }
            let left_prev = symbols[left].prev;
            push_bigram(left_prev, left as isize, &symbols, &mut heap);
            push_bigram(left as isize, right_next, &symbols, &mut heap);
        }

        let mut cur = 0isize;
        while cur >= 0 {
            let sym = &symbols[cur as usize];
            if sym.len > 0 {
                let piece = &word[sym.start..sym.start + sym.len];
                if let Some(&id) = self.token_to_id.get(piece) {
                    out.push(id);
                } else {
                    for &b in piece.as_bytes() {
                        let bid = self.byte_tokens[b as usize];
                        if bid < 0 {
                            bail!("missing byte fallback token `<0x{b:02X}>` in Gemma 4 vocab");
                        }
                        out.push(bid);
                    }
                }
            }
            cur = sym.next;
        }

        Ok(())
    }

    /// Decodes generated token IDs to spoken UTF-8 text (skipping control tokens and `<|channel>...<channel|>` thoughts).
    pub fn decode(&self, token_ids: &[i32]) -> String {
        let mut decoder = StreamingDetokenizer::new(self);
        for &id in token_ids {
            decoder.push_token(id);
        }
        decoder.finish()
    }
}

/// Incremental UTF-8 + thought-stripping detokenizer for Gemma 4 token streams.
pub struct StreamingDetokenizer<'a> {
    tok: &'a Gemma4Tokenizer,
    in_channel_block: bool,
    pending_bytes: Vec<u8>,
    emitted: String,
}

impl<'a> StreamingDetokenizer<'a> {
    pub fn new(tok: &'a Gemma4Tokenizer) -> Self {
        Self {
            tok,
            in_channel_block: false,
            pending_bytes: Vec::new(),
            emitted: String::new(),
        }
    }

    /// Feeds one generated token and returns any newly decoded visible UTF-8 characters.
    pub fn push_token(&mut self, token_id: i32) -> &str {
        let prev_len = self.emitted.len();

        if Some(token_id) == self.tok.channel_open_id {
            self.flush_invalid_bytes();
            self.in_channel_block = true;
            return "";
        }
        if Some(token_id) == self.tok.channel_close_id {
            self.pending_bytes.clear();
            self.in_channel_block = false;
            return "";
        }
        if self.in_channel_block || self.tok.is_eog(token_id) {
            return "";
        }

        let Some(raw) = self.tok.tokens.get(token_id as usize) else {
            return "";
        };
        let ty = self.tok.token_types.get(token_id as usize).copied().unwrap_or(1);

        // Skip control tokens (`<bos>`, `<pad>`, `<|turn>`, `<|think|>`, etc.)
        if ty == 3
            || matches!(
                raw.as_str(),
                "<bos>" | "<pad>" | "<unk>" | "<mask>" | "<|turn>" | "<|think|>"
            )
        {
            return "";
        }

        // Byte fallback token `<0xXX>`
        if raw.len() == 6
            && raw.starts_with("<0x")
            && raw.ends_with('>')
            && let Ok(byte_val) = u8::from_str_radix(&raw[3..5], 16)
        {
            self.pending_bytes.push(byte_val);
            self.drain_valid_utf8();
            return &self.emitted[prev_len..];
        }

        self.flush_invalid_bytes();
        let piece = raw.replace(METASPACE, " ");
        self.emitted.push_str(&piece);
        &self.emitted[prev_len..]
    }

    fn drain_valid_utf8(&mut self) {
        loop {
            match std::str::from_utf8(&self.pending_bytes) {
                Ok(valid) => {
                    if !valid.is_empty() {
                        self.emitted.push_str(valid);
                    }
                    self.pending_bytes.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid = std::str::from_utf8(&self.pending_bytes[..valid_up_to]).unwrap();
                        self.emitted.push_str(valid);
                        self.pending_bytes.drain(..valid_up_to);
                        continue;
                    }
                    if let Some(err_len) = err.error_len() {
                        self.emitted.push(std::char::REPLACEMENT_CHARACTER);
                        self.pending_bytes.drain(..err_len);
                        continue;
                    }
                    // Incomplete multi-byte UTF-8 sequence — wait for next `<0xXX>` token.
                    break;
                }
            }
        }
    }

    fn flush_invalid_bytes(&mut self) {
        if !self.pending_bytes.is_empty() {
            self.emitted
                .push_str(&String::from_utf8_lossy(&self.pending_bytes));
            self.pending_bytes.clear();
        }
    }

    pub fn text(&self) -> &str {
        &self.emitted
    }

    pub fn finish(mut self) -> String {
        self.flush_invalid_bytes();
        self.emitted
    }
}

/// Incremental spoken-clause boundary detector for token-by-token streaming out of Gemma 4.
///
/// Emits Clause #1 as soon as `.`, `!`, `?`, `;` + trailing whitespace/quote (or `—`, or `, ` after
/// >= 7 words) arrives, without waiting for `<turn|>`, cutting Clause #1 LLM latency to ~60–90 ms.
#[derive(Debug, Default)]
pub struct IncrementalClauseSplitter {
    buf: String,
    emitted_count: usize,
}

impl IncrementalClauseSplitter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends raw decoded characters and returns `0..N` newly completed spoken clauses.
    pub fn push_delta(&mut self, delta: &str) -> Vec<String> {
        for ch in delta.chars() {
            match ch {
                '*' | '`' | '#' | '\r' => {}
                '\n' => {
                    if !self.buf.ends_with('\n') && !self.buf.is_empty() {
                        self.buf.push('\n');
                    }
                }
                _ => self.buf.push(ch),
            }
        }

        let mut ready = Vec::new();
        loop {
            let min_comma_words = 6;
            let Some(cut_char_idx) = Self::find_ready_cut(&self.buf, min_comma_words) else {
                break;
            };
            let byte_end = self
                .buf
                .char_indices()
                .nth(cut_char_idx)
                .map_or(self.buf.len(), |(b, _)| b);
            let clause = self.buf[..byte_end]
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            self.buf.drain(..byte_end);
            let trimmed_rem = self.buf.trim_start().to_owned();
            self.buf = trimmed_rem;

            if !clause.is_empty() {
                self.emitted_count += 1;
                ready.push(clause);
            }
        }
        ready
    }

    fn find_ready_cut(s: &str, min_comma_words: usize) -> Option<usize> {
        let chars: Vec<char> = s.chars().collect();
        if chars.len() < 2 {
            return None;
        }
        let mut running = String::new();
        // Only inspect up to `chars.len() - 1` so `next_ch` is guaranteed present (disambiguating `.` vs `...`).
        for i in 0..(chars.len() - 1) {
            let ch = chars[i];
            running.push(ch);
            let next_ch = chars[i + 1];
            let word_count = running.split_whitespace().count();
            if word_count < 2 {
                continue;
            }
            let is_ellipsis = ch == '.' && next_ch == '.';
            if is_ellipsis {
                continue;
            }
            let is_sentence_end = word_count >= 2
                && matches!(ch, '.' | '!' | '?' | ';')
                && (next_ch.is_whitespace() || next_ch == '"' || next_ch == '\'');
            let is_dash_or_nl = word_count >= 2 && (ch == '—' || ch == '\n');
            let is_comma = ch == ',' && word_count >= min_comma_words && next_ch == ' ';

            if is_sentence_end || is_dash_or_nl || is_comma {
                let mut cut = i + 1;
                if matches!(next_ch, '"' | '\'') && cut < chars.len() {
                    cut += 1;
                }
                return Some(cut);
            }
        }
        None
    }

    /// Flushes any remaining buffered words at end-of-turn (`<turn|>` / `max_new_tokens`).
    pub fn finish(self) -> Option<String> {
        let tail = self.buf.split_whitespace().collect::<Vec<_>>().join(" ");
        (!tail.is_empty()).then_some(tail)
    }
}

/// Splits incremental or completed conversational output into natural spoken clauses
/// suitable for low-latency TTS synthesis and `Committed / Buffered / Planned` revision boundaries.
pub fn split_into_spoken_clauses(raw_text: &str) -> Vec<String> {
    let cleaned = sanitize_for_speech(raw_text);
    if cleaned.is_empty() {
        return Vec::new();
    }

    let mut clauses = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = cleaned.chars().collect();
    let mut i = 0usize;

    while i < chars.len() {
        let ch = chars[i];
        current.push(ch);

        let next_ch = chars.get(i + 1).copied();
        let word_count = current.split_whitespace().count();

        let is_sentence_end = matches!(ch, '.' | '!' | '?' | ';')
            && next_ch.is_none_or(|n| n.is_whitespace() || n == '"' || n == '\'');
        // Avoid splitting right after common abbreviations like `Dr.` or `Mr.` or single-word `Okay.` if tiny
        let is_ellipsis_mid = ch == '.' && next_ch == Some('.');
        let is_dash_or_newline = ch == '—' || ch == '\n';
        let is_comma_break = ch == ',' && word_count >= 7 && next_ch == Some(' ');

        if !is_ellipsis_mid && word_count >= 3 && (is_sentence_end || is_dash_or_newline || is_comma_break) {
            let trimmed = current.trim();
            if !trimmed.is_empty() {
                clauses.push(trimmed.to_owned());
            }
            current.clear();
        }
        i += 1;
    }

    let tail = current.trim();
    if !tail.is_empty() {
        if tail.split_whitespace().count() <= 2
            && let Some(last) = clauses.last_mut()
        {
            if !last.ends_with(' ') {
                last.push(' ');
            }
            last.push_str(tail);
        } else {
            clauses.push(tail.to_owned());
        }
    }

    clauses
}

/// Strips markdown formatting (`**`, `*`, bullets) that should never be read literally by TTS.
pub fn sanitize_for_speech(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '*' | '`' | '#' => {}
            '\r' => {}
            '\n' => {
                if !out.ends_with(' ') && !out.is_empty() {
                    out.push(' ');
                }
            }
            _ => out.push(ch),
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}
