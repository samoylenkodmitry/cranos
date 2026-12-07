use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use crate::gguf::{GgufFile, GgufValue};

/// Role in an OpenAI-compatible chat completion message list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatRole {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

/// Assistant function call carried in an OpenAI chat history message.
#[derive(Clone, Debug)]
pub struct ChatToolCall {
    pub id: String,
    pub name: String,
    /// Ordered `(param_name, rendered_value)` pairs for XML templates such as Qwen4.
    pub params: Vec<(String, String)>,
    /// Raw JSON object string for JSON templates such as Qwen3.
    pub raw_arguments: String,
}

/// Single message in an OpenAI-compatible chat completion request.
#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ChatToolCall>,
    pub tool_call_id: Option<String>,
}

/// Splits top-level JSON objects inside a `[...]` array without full allocation.
fn split_json_array_objects(tools_json: &str) -> Vec<&str> {
    let trimmed = tools_json.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
    let mut out = Vec::new();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut esc = false;
    let mut start = None;
    for (idx, b) in inner.bytes().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else if b == b'"' {
            in_str = true;
        } else if b == b'{' {
            if depth == 0 {
                start = Some(idx);
            }
            depth += 1;
        } else if b == b'}' && depth > 0 {
            depth -= 1;
            if depth == 0
                && let Some(st) = start.take()
            {
                out.push(&inner[st..=idx]);
            }
        }
    }
    out
}

fn push_qwen4_tools_block(prompt: &mut String, tools_json: &str) {
    prompt.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for obj in split_json_array_objects(tools_json) {
        if obj.contains("\"function\":") {
            prompt.push_str(obj);
        } else {
            prompt.push_str("{\"type\":\"function\",\"function\":");
            prompt.push_str(obj);
            prompt.push('}');
        }
        prompt.push('\n');
    }
    prompt.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
}

fn push_chatml_json_tools(prompt: &mut String, tools_json: &str) {
    prompt.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for obj in split_json_array_objects(tools_json) {
        prompt.push_str(obj);
        prompt.push('\n');
    }
    prompt.push_str("</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
}

fn push_qwen4_tool_calls(prompt: &mut String, calls: &[ChatToolCall]) {
    for tc in calls {
        prompt.push_str("<tool_call>\n<function=");
        prompt.push_str(&tc.name);
        prompt.push_str(">\n");
        for (k, v) in &tc.params {
            prompt.push_str("<parameter=");
            prompt.push_str(k);
            prompt.push_str(">\n");
            prompt.push_str(v);
            prompt.push_str("\n</parameter>\n");
        }
        prompt.push_str("</function>\n</tool_call>");
    }
}

/// GPT-2 / Qwen / Inkling-2 byte-level BPE tokenizer loaded directly from GGUF metadata.
pub struct Tokenizer {
    vocab: Vec<String>,
    token_to_id: BTreeMap<String, u32>,
    merges: BTreeMap<(u32, u32), u32>,
    special_tokens: Vec<(String, u32)>,
    byte_to_char: [char; 256],
    char_to_byte: BTreeMap<char, u8>,
    ignore_merges: bool,
    gpt4o_digits: bool,
    pub add_bos: bool,
    pub is_minicpm5: bool,
    pub is_qwen4: bool,
    pub bos_id: Option<u32>,
    pub eos_id: u32,
    pub im_start_id: Option<u32>,
    pub im_end_id: Option<u32>,
    pub think_start_id: Option<u32>,
    pub think_end_id: Option<u32>,
    pub tool_call_open_id: Option<u32>,
    pub tool_call_close_id: Option<u32>,
    pub xml_func_open_id: Option<u32>,
    pub xml_func_close_id: Option<u32>,
    pub xml_param_open_id: Option<u32>,
    pub xml_param_close_id: Option<u32>,
    pub xml_tool_resp_open_id: Option<u32>,
    pub inkling2_user_id: Option<u32>,
    pub inkling2_model_id: Option<u32>,
    pub inkling2_tool_id: Option<u32>,
    pub inkling2_content_text_id: Option<u32>,
    pub inkling2_content_thinking_id: Option<u32>,
    pub inkling2_invoke_tool_json_id: Option<u32>,
    pub inkling2_end_message_id: Option<u32>,
    pub inkling2_end_sampling_id: Option<u32>,
    pub endoftext_id: Option<u32>,
}

fn build_gpt2_byte_tables() -> ([char; 256], BTreeMap<char, u8>) {
    let mut b2c = ['\0'; 256];
    let mut c2b = BTreeMap::new();
    let mut is_direct = [false; 256];
    for b in 33..=126usize {
        is_direct[b] = true;
    }
    for b in 161..=172usize {
        is_direct[b] = true;
    }
    for b in 174..=255usize {
        is_direct[b] = true;
    }

    let mut next_cp = 256u32;
    for b in 0..256usize {
        let cp = if is_direct[b] {
            b as u32
        } else {
            let v = next_cp;
            next_cp += 1;
            v
        };
        let ch = char::from_u32(cp).unwrap_or('?');
        b2c[b] = ch;
        c2b.insert(ch, b as u8);
    }
    (b2c, c2b)
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, &'static str> {
        let tokens_raw = match gguf.kv.get("tokenizer.ggml.tokens") {
            Some(GgufValue::StrArray(v)) => v,
            _ => return Err("missing tokenizer.ggml.tokens"),
        };

        let mut vocab = Vec::with_capacity(tokens_raw.len());
        let mut token_to_id = BTreeMap::new();
        for (i, &tok) in tokens_raw.iter().enumerate() {
            let s = String::from(tok);
            token_to_id.insert(s.clone(), i as u32);
            vocab.push(s);
        }

        let mut merges = BTreeMap::new();
        if let Some(GgufValue::StrArray(merges_raw)) = gguf.kv.get("tokenizer.ggml.merges") {
            for (rank, &line) in merges_raw.iter().enumerate() {
                if let Some((a, b)) = line.split_once(' ') {
                    if let (Some(&id_a), Some(&id_b)) = (token_to_id.get(a), token_to_id.get(b)) {
                        merges.insert((id_a, id_b), rank as u32);
                    }
                }
            }
        }

        // Collect special / control tokens (token_type == 3 in GGUF) plus known Qwen/Llama tags.
        let mut special_tokens = Vec::new();
        if let Some(GgufValue::I32Array(types)) = gguf.kv.get("tokenizer.ggml.token_type") {
            for (i, &ty) in types.iter().enumerate() {
                if ty == 3 && i < vocab.len() && !vocab[i].is_empty() {
                    special_tokens.push((vocab[i].clone(), i as u32));
                }
            }
        }
        for tag in [
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
        ] {
            if let Some(&id) = token_to_id.get(tag) {
                if !special_tokens.iter().any(|(_, eid)| *eid == id) {
                    special_tokens.push((String::from(tag), id));
                }
            }
        }
        // Longest-first matching for special tokens.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let pre = gguf.get_str("tokenizer.ggml.pre").unwrap_or("");
        let is_qwen4 = pre == "qwen4";
        let ignore_merges = matches!(pre, "inkling2" | "qwen4" | "minicpm5");
        let is_minicpm5 = pre == "minicpm5";
        let gpt4o_digits = matches!(
            pre,
            "inkling2" | "gpt-4o" | "llama4" | "llama-bpe" | "minicpm5"
        );
        let add_bos = if pre == "inkling2" {
            false
        } else {
            gguf.get_bool("tokenizer.ggml.add_bos_token").unwrap_or(false)
        };

        let bos_id = if pre == "inkling2" {
            None
        } else {
            gguf.get_u64("tokenizer.ggml.bos_token_id").map(|v| v as u32)
        };
        let eos_id = gguf
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32)
            .or_else(|| token_to_id.get("<|content_model_end_sampling|>").copied())
            .or_else(|| token_to_id.get("<|im_end|>").copied())
            .or_else(|| token_to_id.get("<|endoftext|>").copied())
            .unwrap_or(0);

        let im_start_id = token_to_id.get("<|im_start|>").copied();
        let im_end_id = token_to_id.get("<|im_end|>").copied();
        let tool_call_open_id = token_to_id.get("<tool_call>").copied();
        let tool_call_close_id = token_to_id.get("</tool_call>").copied();
        let xml_func_open_id = token_to_id.get("<function").copied();
        let xml_func_close_id = token_to_id.get("</function>").copied();
        let xml_param_open_id = token_to_id.get("<param").copied();
        let xml_param_close_id = token_to_id.get("</param>").copied();
        let xml_tool_resp_open_id = token_to_id.get("<tool_response>").copied();
        let inkling2_user_id = token_to_id.get("<|message_user|>").copied();
        let inkling2_model_id = token_to_id.get("<|message_model|>").copied();
        let inkling2_tool_id = token_to_id.get("<|message_tool|>").copied();
        let inkling2_content_text_id = token_to_id.get("<|content_text|>").copied();
        let inkling2_content_thinking_id = token_to_id.get("<|content_thinking|>").copied();
        let inkling2_invoke_tool_json_id = token_to_id.get("<|content_invoke_tool_json|>").copied();
        let inkling2_end_message_id = token_to_id.get("<|end_message|>").copied();
        let inkling2_end_sampling_id = token_to_id.get("<|content_model_end_sampling|>").copied();
        let endoftext_id = token_to_id.get("<|endoftext|>").copied();
        let think_start_id = token_to_id
            .get("<think>")
            .or_else(|| token_to_id.get("<|content_thinking|>"))
            .copied();
        let think_end_id = token_to_id
            .get("</think>")
            .or_else(|| token_to_id.get("<|content_text|>"))
            .copied();

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();

        Ok(Self {
            vocab,
            token_to_id,
            merges,
            special_tokens,
            byte_to_char,
            char_to_byte,
            ignore_merges,
            gpt4o_digits,
            add_bos,
            is_minicpm5,
            is_qwen4,
            bos_id,
            eos_id,
            im_start_id,
            im_end_id,
            think_start_id,
            think_end_id,
            tool_call_open_id,
            tool_call_close_id,
            xml_func_open_id,
            xml_func_close_id,
            xml_param_open_id,
            xml_param_close_id,
            xml_tool_resp_open_id,
            inkling2_user_id,
            inkling2_model_id,
            inkling2_tool_id,
            inkling2_content_text_id,
            inkling2_content_thinking_id,
            inkling2_invoke_tool_json_id,
            inkling2_end_message_id,
            inkling2_end_sampling_id,
            endoftext_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn supports_inkling2_tools(&self) -> bool {
        self.inkling2_user_id.is_some()
            && self.inkling2_model_id.is_some()
            && self.inkling2_tool_id.is_some()
            && self.inkling2_invoke_tool_json_id.is_some()
            && self.inkling2_end_message_id.is_some()
    }

    pub fn supports_xml_tools(&self) -> bool {
        !self.is_qwen4
            && self.im_start_id.is_some()
            && self.im_end_id.is_some()
            && self.xml_func_open_id.is_some()
            && self.xml_func_close_id.is_some()
            && self.xml_tool_resp_open_id.is_some()
    }

    pub fn supports_qwen4_tools(&self) -> bool {
        self.is_qwen4 && self.im_start_id.is_some() && self.im_end_id.is_some()
    }

    pub fn supports_any_tools(&self) -> bool {
        self.supports_inkling2_tools() || self.supports_xml_tools() || self.supports_qwen4_tools()
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        id == self.eos_id
            || self.im_end_id == Some(id)
            || self.inkling2_end_sampling_id == Some(id)
            || self.endoftext_id == Some(id)
    }

    fn bpe_encode_chunk(&self, text: &str, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        // When `ignore_merges` is enabled (Inkling-2 / o200k), emit exact whole-piece
        // vocabulary matches directly before falling back to BPE merges.
        if self.ignore_merges {
            let mut mapped = String::with_capacity(text.len() * 2);
            for b in text.bytes() {
                mapped.push(self.byte_to_char[b as usize]);
            }
            if let Some(&id) = self.token_to_id.get(&mapped) {
                out.push(id);
                return;
            }
        }
        // Map raw UTF-8 bytes to GPT-2 byte-level unicode characters, then look up single-char IDs.
        let mut ids: Vec<u32> = Vec::with_capacity(text.len());
        let mut tmp = [0u8; 4];
        for b in text.bytes() {
            let ch = self.byte_to_char[b as usize];
            let s = ch.encode_utf8(&mut tmp);
            if let Some(&id) = self.token_to_id.get(s) {
                ids.push(id);
            }
        }

        // Iteratively apply the highest-priority (lowest-rank) BPE merge.
        loop {
            if ids.len() < 2 {
                break;
            }
            let mut best_rank = u32::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..(ids.len() - 1) {
                if let Some(&rank) = self.merges.get(&(ids[i], ids[i + 1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let mut merged_str = String::with_capacity(
                self.vocab[ids[best_idx] as usize].len()
                    + self.vocab[ids[best_idx + 1] as usize].len(),
            );
            merged_str.push_str(&self.vocab[ids[best_idx] as usize]);
            merged_str.push_str(&self.vocab[ids[best_idx + 1] as usize]);
            if let Some(&new_id) = self.token_to_id.get(&merged_str) {
                ids[best_idx] = new_id;
                ids.remove(best_idx + 1);
            } else {
                break;
            }
        }
        out.extend_from_slice(&ids);
    }

    fn pretokenize_qwen35(&self, text: &str, out: &mut Vec<u32>) {
        // Matches llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35:
        // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
        let bytes = text.as_bytes();
        let len = bytes.len();
        let is_letter = |c: char| c.is_alphabetic();
        let is_digit = |c: char| c.is_numeric();
        let is_nl = |c: char| c == '\r' || c == '\n';
        let next_ch = |pos: usize| -> (char, usize) {
            let ch = text[pos..].chars().next().unwrap();
            (ch, pos + ch.len_utf8())
        };
        let mut i = 0usize;
        while i < len {
            let start = i;
            if bytes[i] == b'\'' && i + 1 < len {
                let c1 = bytes[i + 1].to_ascii_lowercase();
                if matches!(c1, b's' | b't' | b'm' | b'd') {
                    i += 2;
                    self.bpe_encode_chunk(&text[start..i], out);
                    continue;
                }
                if i + 2 < len {
                    let c2 = bytes[i + 2].to_ascii_lowercase();
                    if (c1 == b'r' && c2 == b'e')
                        || (c1 == b'v' && c2 == b'e')
                        || (c1 == b'l' && c2 == b'l')
                    {
                        i += 3;
                        self.bpe_encode_chunk(&text[start..i], out);
                        continue;
                    }
                }
            }
            let (ch, n1) = next_ch(i);
            if is_letter(ch) {
                i = n1;
                while i < len {
                    let (c, ni) = next_ch(i);
                    if is_letter(c) {
                        i = ni;
                    } else {
                        break;
                    }
                }
            } else if !is_nl(ch) && !is_digit(ch) && n1 < len && is_letter(next_ch(n1).0) {
                i = n1;
                while i < len {
                    let (c, ni) = next_ch(i);
                    if is_letter(c) {
                        i = ni;
                    } else {
                        break;
                    }
                }
            } else if is_digit(ch) {
                i = n1;
            } else if (!ch.is_whitespace() && !is_letter(ch) && !is_digit(ch))
                || (ch == ' ' && n1 < len && {
                    let c2 = next_ch(n1).0;
                    !c2.is_whitespace() && !is_letter(c2) && !is_digit(c2)
                })
            {
                i = if ch == ' ' { next_ch(n1).1 } else { n1 };
                while i < len {
                    let (c, ni) = next_ch(i);
                    if !c.is_whitespace() && !is_letter(c) && !is_digit(c) {
                        i = ni;
                    } else {
                        break;
                    }
                }
                while i < len && is_nl(next_ch(i).0) {
                    i = next_ch(i).1;
                }
            } else {
                let mut j = n1;
                let mut last_nl_end = if is_nl(ch) { n1 } else { 0 };
                while j < len {
                    let (c, nj) = next_ch(j);
                    if !c.is_whitespace() {
                        break;
                    }
                    if is_nl(c) {
                        last_nl_end = nj;
                    }
                    j = nj;
                }
                if last_nl_end > start {
                    i = last_nl_end;
                } else if j < len && j > n1 {
                    let prev = text[start..j]
                        .char_indices()
                        .last()
                        .map(|(o, _)| start + o)
                        .unwrap_or(n1);
                    i = prev.max(n1);
                } else {
                    i = j;
                }
            }
            self.bpe_encode_chunk(&text[start..i], out);
        }
    }

    /// Splits a plain text segment into GPT-2/Qwen-style pre-tokens (words with
    /// optional leading space, digits, punctuation, newlines) before BPE merges.
    fn pretokenize_and_encode(&self, text: &str, out: &mut Vec<u32>) {
        if self.is_qwen4 {
            self.pretokenize_qwen35(text, out);
            return;
        }
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let start = i;
            let b = bytes[i];
            if b == b'\n' || b == b'\r' {
                while i < bytes.len() && (bytes[i] == b'\n' || bytes[i] == b'\r') {
                    i += 1;
                }
            } else if b == b' ' {
                i += 1;
                if i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                    while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                } else if i < bytes.len() && bytes[i] == b' ' {
                    while i < bytes.len() && bytes[i] == b' ' {
                        i += 1;
                    }
                } else if i < bytes.len() && !bytes[i].is_ascii_alphanumeric() && bytes[i] != b'\n' && bytes[i] != b'\r' {
                    i += 1;
                }
            } else if b.is_ascii_alphabetic() || b >= 0x80 {
                while i < bytes.len() && (bytes[i].is_ascii_alphabetic() || bytes[i] >= 0x80) {
                    i += 1;
                }
            } else if b.is_ascii_digit() {
                if self.gpt4o_digits {
                    let mut n = 0usize;
                    while i < bytes.len() && bytes[i].is_ascii_digit() && n < 3 {
                        i += 1;
                        n += 1;
                    }
                } else {
                    // Qwen3 splits digits individually
                    i += 1;
                }
            } else {
                i += 1;
            }
            if let Ok(chunk) = core::str::from_utf8(&bytes[start..i]) {
                self.bpe_encode_chunk(chunk, out);
            }
        }
    }

    /// Encodes `text`, matching special tokens verbatim and BPE-encoding everything else.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // Find earliest occurring special token.
            let mut earliest: Option<(usize, usize, u32)> = None;
            for (tok, id) in &self.special_tokens {
                if let Some(pos) = rest.find(tok.as_str()) {
                    let replace = match earliest {
                        None => true,
                        Some((best_pos, best_len, _)) => {
                            pos < best_pos || (pos == best_pos && tok.len() > best_len)
                        }
                    };
                    if replace {
                        earliest = Some((pos, tok.len(), *id));
                    }
                }
            }
            match earliest {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        self.pretokenize_and_encode(&rest[..pos], &mut out);
                    }
                    out.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.pretokenize_and_encode(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    /// Formats a multi-turn conversation in Inkling-2 or Qwen3 ChatML format.
    /// When `enable_thinking` is false, requests direct answers without internal monologue.
    pub fn encode_chat_turns(
        &self,
        system_prompt: &str,
        turns: &[(bool, &str)], // (is_user, text)
        enable_thinking: bool,
    ) -> Vec<u32> {
        self.encode_chat_turns_with_tools(system_prompt, None, turns, enable_thinking)
    }

    /// Formats a multi-turn conversation with optional Inkling-2 JSON tool declarations.
    /// When `tools_json` is `Some` on an Inkling-2 model, omits any forced `<|content_text|>`
    /// prefix so the model can freely emit `<|content_invoke_tool_json|>` or `<|content_text|>`.
    pub fn encode_chat_turns_with_tools(
        &self,
        system_prompt: &str,
        tools_json: Option<&str>,
        turns: &[(bool, &str)],
        enable_thinking: bool,
    ) -> Vec<u32> {
        let mut prompt = String::new();
        if self.inkling2_user_id.is_some() {
            let has_tools = tools_json.is_some_and(|s| !s.is_empty());
            if let Some(tools) = tools_json
                && !tools.is_empty()
            {
                prompt.push_str("<|message_system|>tool_declare<|content_xml|>");
                prompt.push_str(tools);
                prompt.push_str("<|end_message|>");
            }
            if !system_prompt.is_empty() {
                prompt.push_str("<|message_system|><|content_text|>");
                prompt.push_str(system_prompt);
                prompt.push_str("<|end_message|>");
            }
            prompt.push_str("<|message_system|><|content_text|>Thinking effort level: ");
            if enable_thinking {
                prompt.push_str("0.7");
            } else {
                prompt.push('0');
            }
            prompt.push_str("<|end_message|>");
            for &(is_user, text) in turns {
                if is_user {
                    prompt.push_str("<|message_user|><|content_text|>");
                    prompt.push_str(text);
                    prompt.push_str("<|end_message|>");
                } else {
                    prompt.push_str("<|message_model|><|content_text|>");
                    prompt.push_str(text);
                    prompt.push_str("<|end_message|><|content_model_end_sampling|>");
                }
            }
            if !enable_thinking && !has_tools {
                prompt.push_str("<|message_model|><|content_text|>");
            }
        } else if self.is_qwen4 && self.im_start_id.is_some() {
            prompt.push_str("<|im_start|>system\nReasoning effort is set to ");
            prompt.push_str(if enable_thinking { "high" } else { "off" });
            prompt.push('.');
            if let Some(tools) = tools_json
                && !tools.is_empty()
            {
                prompt.push_str("\n\n");
                push_qwen4_tools_block(&mut prompt, tools);
            }
            prompt.push_str("<|im_end|>\n");
            if !system_prompt.is_empty() {
                prompt.push_str("<|im_start|>system\n");
                prompt.push_str(system_prompt);
                prompt.push_str("<|im_end|>\n");
            }
            for &(is_user, text) in turns {
                if is_user {
                    prompt.push_str("<|im_start|>user\n");
                    prompt.push_str(text);
                } else {
                    prompt.push_str("<|im_start|>assistant\n<think></think>");
                    prompt.push_str(text.trim());
                }
                prompt.push_str("<|im_end|>\n");
            }
            prompt.push_str("<|im_start|>assistant\n<think>");
            if !enable_thinking {
                prompt.push_str("</think>");
            }
        } else if self.im_start_id.is_some() {
            prompt.push_str("<|im_start|>system\n");
            prompt.push_str(system_prompt);
            if let Some(tools) = tools_json
                && !tools.is_empty()
                && self.supports_xml_tools()
            {
                prompt.push_str("\n\n# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
                // Emit one JSON tool object per line matching MiniCPM5/ZeroApp-2B chat_template.
                for obj in split_json_array_objects(tools) {
                    prompt.push_str(obj);
                    prompt.push('\n');
                }
                prompt.push_str("</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n- When calling a function, return an XML object within <function ... </function> using:\n<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>");
            }
            prompt.push_str("<|im_end|>\n");
            for &(is_user, text) in turns {
                if is_user {
                    prompt.push_str("<|im_start|>user\n");
                    prompt.push_str(text);
                } else {
                    prompt.push_str("<|im_start|>assistant\n");
                    if self.is_minicpm5 && !text.contains("<think>") && !text.contains("</think>") {
                        prompt.push_str("<think>\n\n</think>\n\n");
                    }
                    prompt.push_str(text);
                }
                prompt.push_str("<|im_end|>\n");
            }
            prompt.push_str("<|im_start|>assistant\n");
            if !enable_thinking
                && (self.is_minicpm5 || (self.think_start_id.is_some() && self.think_end_id.is_some()))
            {
                prompt.push_str("<think>\n\n</think>\n\n");
            } else if enable_thinking && self.is_minicpm5 {
                prompt.push_str("<think>\n");
            }
        } else {
            // Generic Llama-3 / plain fallback
            for &(is_user, text) in turns {
                if is_user {
                    prompt.push_str("User: ");
                } else {
                    prompt.push_str("Assistant: ");
                }
                prompt.push_str(text);
                prompt.push('\n');
            }
            prompt.push_str("Assistant:");
        }
        let mut ids = Vec::new();
        if self.add_bos
            && let Some(bos) = self.bos_id
        {
            ids.push(bos);
        }
        ids.extend_from_slice(&self.encode(&prompt));
        ids
    }

    /// Encodes a full OpenAI-format message list (`system`, `developer`, `user`, `assistant`, `tool`)
    /// with optional tool declarations, matching Qwen4's native GGUF `chat_template` and ChatML.
    pub fn encode_openai_messages(
        &self,
        messages: &[ChatMessage],
        tools_json: Option<&str>,
        enable_thinking: bool,
        reasoning_effort: Option<&str>,
    ) -> Vec<u32> {
        let mut ordered: Vec<&ChatMessage> = Vec::with_capacity(messages.len());
        let mut call_ids: Vec<&str> = Vec::new();
        let mut pending: Vec<(Option<usize>, &ChatMessage)> = Vec::new();
        let mut unresolved = false;
        fn flush_pending<'a>(
            ordered: &mut Vec<&'a ChatMessage>,
            pending: &mut Vec<(Option<usize>, &'a ChatMessage)>,
            unresolved: &mut bool,
        ) {
            if !*unresolved {
                pending.sort_by_key(|(pos, _)| pos.unwrap_or(usize::MAX));
            }
            for (_, m) in pending.drain(..) {
                ordered.push(m);
            }
            *unresolved = false;
        }
        for m in messages {
            if m.role == ChatRole::Tool {
                let pos = m.tool_call_id.as_deref().and_then(|cid| {
                    call_ids.iter().position(|&id| id == cid)
                });
                if pos.is_none() {
                    unresolved = true;
                }
                pending.push((pos, m));
            } else {
                flush_pending(&mut ordered, &mut pending, &mut unresolved);
                if m.role == ChatRole::Assistant {
                    call_ids.clear();
                    for tc in &m.tool_calls {
                        if !tc.id.is_empty() {
                            call_ids.push(tc.id.as_str());
                        }
                    }
                }
                ordered.push(m);
            }
        }
        flush_pending(&mut ordered, &mut pending, &mut unresolved);

        let effort = match reasoning_effort {
            Some(e @ ("xhigh" | "high" | "low" | "off")) => e,
            _ => if enable_thinking { "high" } else { "off" },
        };
        let has_tools = tools_json.is_some_and(|s| !s.trim().is_empty());
        let mut prompt = String::new();

        if self.is_qwen4 && self.im_start_id.is_some() {
            prompt.push_str("<|im_start|>system\nReasoning effort is set to ");
            prompt.push_str(effort);
            prompt.push('.');
            if let Some(tools) = tools_json
                && has_tools
            {
                prompt.push_str("\n\n");
                push_qwen4_tools_block(&mut prompt, tools);
            }
            prompt.push_str("<|im_end|>\n");
            for m in ordered {
                match m.role {
                    ChatRole::System | ChatRole::Developer => {
                        prompt.push_str("<|im_start|>system\n");
                        prompt.push_str(&m.content);
                        prompt.push_str("<|im_end|>\n");
                    }
                    ChatRole::User => {
                        prompt.push_str("<|im_start|>user\n");
                        prompt.push_str(&m.content);
                        prompt.push_str("<|im_end|>\n");
                    }
                    ChatRole::Assistant => {
                        prompt.push_str("<|im_start|>assistant\n<think>");
                        if let Some(r) = m.reasoning.as_deref().map(str::trim)
                            && !r.is_empty()
                        {
                            prompt.push_str(r);
                        }
                        prompt.push_str("</think>");
                        prompt.push_str(&m.content);
                        if !m.tool_calls.is_empty() {
                            push_qwen4_tool_calls(&mut prompt, &m.tool_calls);
                        }
                        prompt.push_str("<|im_end|>\n");
                    }
                    ChatRole::Tool => {
                        prompt.push_str("<|im_start|>tool\n");
                        prompt.push_str(&m.content);
                        prompt.push_str("\n<|im_end|>\n");
                    }
                }
            }
            prompt.push_str("<|im_start|>assistant\n<think>");
            if effort == "off" {
                prompt.push_str("</think>");
            }
        } else if self.im_start_id.is_some() {
            let mut emitted_tools = false;
            for (idx, m) in ordered.iter().enumerate() {
                match m.role {
                    ChatRole::System | ChatRole::Developer => {
                        prompt.push_str("<|im_start|>system\n");
                        prompt.push_str(&m.content);
                        if !emitted_tools
                            && idx == 0
                            && let Some(tools) = tools_json
                            && has_tools
                        {
                            emitted_tools = true;
                            push_chatml_json_tools(&mut prompt, tools);
                        }
                        prompt.push_str("<|im_end|>\n");
                    }
                    ChatRole::User => {
                        if !emitted_tools
                            && let Some(tools) = tools_json
                            && has_tools
                        {
                            emitted_tools = true;
                            prompt.push_str("<|im_start|>system\nYou are a helpful assistant.");
                            push_chatml_json_tools(&mut prompt, tools);
                            prompt.push_str("<|im_end|>\n");
                        }
                        prompt.push_str("<|im_start|>user\n");
                        prompt.push_str(&m.content);
                        prompt.push_str("<|im_end|>\n");
                    }
                    ChatRole::Assistant => {
                        prompt.push_str("<|im_start|>assistant\n");
                        if !m.content.is_empty() {
                            prompt.push_str(&m.content);
                        }
                        for tc in &m.tool_calls {
                            prompt.push_str("\n<tool_call>\n{\"name\":\"");
                            prompt.push_str(&tc.name);
                            prompt.push_str("\",\"arguments\":");
                            let args = tc.raw_arguments.trim();
                            prompt.push_str(if args.is_empty() { "{}" } else { args });
                            prompt.push_str("}\n</tool_call>");
                        }
                        prompt.push_str("<|im_end|>\n");
                    }
                    ChatRole::Tool => {
                        prompt.push_str("<|im_start|>user\n<tool_response>\n");
                        prompt.push_str(&m.content);
                        prompt.push_str("\n</tool_response><|im_end|>\n");
                    }
                }
            }
            if !emitted_tools
                && let Some(tools) = tools_json
                && has_tools
            {
                prompt.push_str("<|im_start|>system\nYou are a helpful assistant.");
                push_chatml_json_tools(&mut prompt, tools);
                prompt.push_str("<|im_end|>\n");
            }
            prompt.push_str("<|im_start|>assistant\n");
            if !enable_thinking
                && (self.is_minicpm5 || (self.think_start_id.is_some() && self.think_end_id.is_some()))
            {
                prompt.push_str("<think>\n\n</think>\n\n");
            }
        } else {
            let mut sys = String::new();
            let mut turns: Vec<(bool, &str)> = Vec::new();
            for m in &ordered {
                match m.role {
                    ChatRole::System | ChatRole::Developer => {
                        if !sys.is_empty() {
                            sys.push('\n');
                        }
                        sys.push_str(&m.content);
                    }
                    ChatRole::User | ChatRole::Tool => turns.push((true, m.content.as_str())),
                    ChatRole::Assistant => turns.push((false, m.content.as_str())),
                }
            }
            return self.encode_chat_turns_with_tools(&sys, tools_json, &turns, enable_thinking);
        }

        let mut ids = Vec::new();
        if self.add_bos
            && let Some(bos) = self.bos_id
        {
            ids.push(bos);
        }
        ids.extend_from_slice(&self.encode(&prompt));
        ids
    }

    /// Encodes only the incremental suffix needed to append a new user turn directly onto an
    /// active KV cache without re-prefilling earlier conversation history.
    pub fn encode_next_user_turn_delta(
        &self,
        last_kv_token: Option<u32>,
        user_text: &str,
        enable_thinking: bool,
        has_tools: bool,
    ) -> Vec<u32> {
        let mut s = String::new();
        if self.inkling2_user_id.is_some() {
            if last_kv_token != self.inkling2_end_sampling_id {
                if last_kv_token != self.inkling2_end_message_id {
                    s.push_str("<|end_message|>");
                }
                s.push_str("<|content_model_end_sampling|>");
            }
            s.push_str("<|message_user|><|content_text|>");
            s.push_str(user_text);
            s.push_str("<|end_message|>");
            if !enable_thinking && !has_tools {
                s.push_str("<|message_model|><|content_text|>");
            }
        } else if self.is_qwen4 && self.im_start_id.is_some() {
            if last_kv_token != self.im_end_id {
                s.push_str("<|im_end|>");
            }
            s.push_str("\n<|im_start|>user\n");
            s.push_str(user_text);
            s.push_str("<|im_end|>\n<|im_start|>assistant\n<think>");
            if !enable_thinking {
                s.push_str("</think>");
            }
        } else if self.im_start_id.is_some() {
            if last_kv_token != self.im_end_id {
                s.push_str("<|im_end|>");
            }
            s.push_str("\n<|im_start|>user\n");
            s.push_str(user_text);
            s.push_str("<|im_end|>\n<|im_start|>assistant\n");
            if !enable_thinking
                && (self.is_minicpm5 || (self.think_start_id.is_some() && self.think_end_id.is_some()))
            {
                s.push_str("<think>\n\n</think>\n\n");
            } else if enable_thinking && self.is_minicpm5 {
                s.push_str("<think>\n");
            }
        } else {
            s.push_str("\nUser: ");
            s.push_str(user_text);
            s.push_str("\nAssistant:");
        }
        self.encode(&s)
    }

    /// Encodes an Inkling-2 `<|message_tool|>` or MiniCPM5/ZeroApp `<tool_response>` delta
    /// to append directly onto the live KV cache right after a model tool invocation.
    pub fn encode_tool_result_delta(
        &self,
        last_kv_token: Option<u32>,
        tool_name: &str,
        result_text: &str,
        enable_thinking: bool,
    ) -> Vec<u32> {
        let mut s = String::new();
        if self.inkling2_user_id.is_some() {
            if last_kv_token != self.inkling2_end_sampling_id {
                if last_kv_token != self.inkling2_end_message_id {
                    s.push_str("<|end_message|>");
                }
                s.push_str("<|content_model_end_sampling|>");
            }
            s.push_str("<|message_tool|>");
            s.push_str(tool_name);
            s.push_str("<|content_text|>");
            s.push_str(result_text);
            s.push_str("<|end_message|>");
        } else if self.supports_qwen4_tools() {
            if last_kv_token != self.im_end_id {
                s.push_str("<|im_end|>");
            }
            s.push_str("\n<|im_start|>tool\n");
            s.push_str(result_text);
            s.push_str("\n<|im_end|>\n<|im_start|>assistant\n<think>");
            if !enable_thinking {
                s.push_str("</think>");
            }
        } else if self.supports_xml_tools() {
            if last_kv_token != self.im_end_id {
                s.push_str("<|im_end|>");
            }
            s.push_str("\n<|im_start|>user\n<tool_response>\n");
            s.push_str(result_text);
            s.push_str("\n</tool_response><|im_end|>\n<|im_start|>assistant\n");
            if !enable_thinking {
                s.push_str("<think>\n\n</think>\n\n");
            } else if self.is_minicpm5 {
                s.push_str("<think>\n");
            }
        }
        self.encode(&s)
    }

    /// Decodes a single token ID to raw UTF-8 bytes.
    pub fn decode_token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(tok) = self.vocab.get(id as usize) else {
            return Vec::new();
        };
        if self.special_tokens.iter().any(|(_, sid)| *sid == id) {
            return Vec::new();
        }
        let mut bytes = Vec::with_capacity(tok.len());
        for ch in tok.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                bytes.push(b);
            } else {
                let mut buf = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        bytes
    }

    pub fn token_str_raw(&self, id: u32) -> &str {
        self.vocab.get(id as usize).map(|s| s.as_str()).unwrap_or("")
    }
}

/// Buffers incomplete trailing UTF-8 byte sequences across streamed tokens.
#[derive(Default)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match core::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_len = e.valid_up_to();
                    if valid_len > 0 {
                        if let Ok(s) = core::str::from_utf8(&self.pending[..valid_len]) {
                            out.push_str(s);
                        }
                        self.pending.drain(..valid_len);
                    }
                    if let Some(err_len) = e.error_len() {
                        // Invalid byte sequence: skip and emit replacement char.
                        out.push('\u{FFFD}');
                        self.pending.drain(..err_len);
                    } else {
                        // Incomplete multi-byte char at end: wait for next token.
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn clear(&mut self) {
        self.pending.clear();
    }
}
