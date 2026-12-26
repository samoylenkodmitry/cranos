use alloc::collections::BinaryHeap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Reverse;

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

const EMPTY_U32: u32 = u32::MAX;
const EMPTY_U64: u64 = u64::MAX;
const CHAR_TO_BYTE_LEN: usize = 324;
const CHAR_TO_BYTE_ABSENT: u16 = u16::MAX;
const BPE_HEAP_THRESHOLD: usize = 32;

#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

#[inline]
fn hash_pair(key: u64) -> usize {
    let mut h = key.wrapping_add(0x9e37_79b9_7f4a_7c15);
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (h ^ (h >> 31)) as usize
}

#[derive(Clone, Copy)]
struct TokenSlot {
    hash32: u32,
    id: u32,
}

struct TokenLookup {
    slots: Vec<TokenSlot>,
    mask: usize,
}

impl TokenLookup {
    fn with_capacity(n_items: usize) -> Self {
        let cap = (n_items.saturating_mul(2)).next_power_of_two().max(16);
        Self {
            slots: vec![
                TokenSlot {
                    hash32: 0,
                    id: EMPTY_U32,
                };
                cap
            ],
            mask: cap - 1,
        }
    }

    fn insert(&mut self, vocab: &[String], key: &str, id: u32) {
        let h = hash_bytes(key.as_bytes());
        let h32 = h as u32;
        let mut idx = (h as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.id == EMPTY_U32 {
                self.slots[idx] = TokenSlot { hash32: h32, id };
                return;
            }
            if slot.hash32 == h32 && vocab[slot.id as usize].as_str() == key {
                self.slots[idx].id = id;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn get(&self, vocab: &[String], key: &str) -> Option<u32> {
        let h = hash_bytes(key.as_bytes());
        let h32 = h as u32;
        let mut idx = (h as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.id == EMPTY_U32 {
                return None;
            }
            if slot.hash32 == h32 && vocab[slot.id as usize].as_str() == key {
                return Some(slot.id);
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

#[derive(Clone, Copy)]
struct MergeSlot {
    key: u64,
    rank: u32,
    merged_id: u32,
}

struct MergeTable {
    slots: Vec<MergeSlot>,
    mask: usize,
}

impl MergeTable {
    fn empty() -> Self {
        Self {
            slots: Vec::new(),
            mask: 0,
        }
    }

    fn with_capacity(n_items: usize) -> Self {
        if n_items == 0 {
            return Self::empty();
        }
        let cap = (n_items.saturating_mul(2)).next_power_of_two().max(16);
        Self {
            slots: vec![
                MergeSlot {
                    key: EMPTY_U64,
                    rank: 0,
                    merged_id: EMPTY_U32,
                };
                cap
            ],
            mask: cap - 1,
        }
    }

    fn insert(&mut self, a: u32, b: u32, rank: u32, merged_id: u32) {
        let key = ((a as u64) << 32) | (b as u64);
        let mut idx = hash_pair(key) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.key == EMPTY_U64 || slot.key == key {
                self.slots[idx] = MergeSlot {
                    key,
                    rank,
                    merged_id,
                };
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn get(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        if self.slots.is_empty() {
            return None;
        }
        let key = ((a as u64) << 32) | (b as u64);
        let mut idx = hash_pair(key) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.key == EMPTY_U64 {
                return None;
            }
            if slot.key == key {
                return Some((slot.rank, slot.merged_id));
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

#[derive(Default)]
struct BpeScratch {
    mapped: String,
    ids: Vec<u32>,
    syms: Vec<u32>,
    prev: Vec<u32>,
    next: Vec<u32>,
    heap: BinaryHeap<Reverse<(u32, u32)>>,
}

/// GPT-2 / Qwen / Inkling-2 byte-level BPE tokenizer loaded directly from GGUF metadata.
pub struct Tokenizer {
    vocab: Vec<String>,
    token_lookup: TokenLookup,
    merges: MergeTable,
    special_tokens: Vec<(String, u32)>,
    special_first_byte: [u64; 4],
    special_single_first: Option<u8>,
    special_bucket_offsets: [u32; 257],
    special_bucket_indices: Vec<u32>,
    is_special_bits: Vec<u64>,
    byte_to_char: [char; 256],
    byte_to_token: [Option<u32>; 256],
    char_to_byte: [u16; CHAR_TO_BYTE_LEN],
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

fn build_gpt2_byte_tables() -> ([char; 256], [u16; CHAR_TO_BYTE_LEN]) {
    let mut b2c = ['\0'; 256];
    let mut c2b = [CHAR_TO_BYTE_ABSENT; CHAR_TO_BYTE_LEN];
    let mut is_direct = [false; 256];
    is_direct[33..=126].fill(true);
    is_direct[161..=172].fill(true);
    is_direct[174..=255].fill(true);

    let mut next_cp = 256u32;
    for (b, &direct) in is_direct.iter().enumerate() {
        let cp = if direct {
            b as u32
        } else {
            let v = next_cp;
            next_cp += 1;
            v
        };
        let ch = char::from_u32(cp).unwrap_or('?');
        b2c[b] = ch;
        if (cp as usize) < CHAR_TO_BYTE_LEN {
            c2b[cp as usize] = b as u16;
        }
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
        let mut token_lookup = TokenLookup::with_capacity(tokens_raw.len());
        for (i, &tok) in tokens_raw.iter().enumerate() {
            vocab.push(String::from(tok));
            token_lookup.insert(&vocab, tok, i as u32);
        }

        let merges = if let Some(GgufValue::StrArray(merges_raw)) =
            gguf.kv.get("tokenizer.ggml.merges")
        {
            let mut table = MergeTable::with_capacity(merges_raw.len());
            let mut concat_buf = String::with_capacity(64);
            for (rank, &line) in merges_raw.iter().enumerate() {
                if let Some((a, b)) = line.split_once(' ')
                    && let (Some(id_a), Some(id_b)) =
                        (token_lookup.get(&vocab, a), token_lookup.get(&vocab, b))
                {
                    concat_buf.clear();
                    concat_buf.push_str(a);
                    concat_buf.push_str(b);
                    let merged_id = token_lookup
                        .get(&vocab, &concat_buf)
                        .unwrap_or(EMPTY_U32);
                    table.insert(id_a, id_b, rank as u32, merged_id);
                }
            }
            table
        } else {
            MergeTable::empty()
        };

        // Collect special / control tokens (token_type == 3 in GGUF) plus known Qwen/Llama tags.
        let mut special_tokens = Vec::new();
        let mut is_special_bits = vec![0u64; vocab.len().div_ceil(64)];
        if let Some(GgufValue::I32Array(types)) = gguf.kv.get("tokenizer.ggml.token_type") {
            for (i, &ty) in types.iter().enumerate() {
                if ty == 3 && i < vocab.len() && !vocab[i].is_empty() {
                    special_tokens.push((vocab[i].clone(), i as u32));
                    is_special_bits[i >> 6] |= 1u64 << (i & 63);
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
            if let Some(id) = token_lookup.get(&vocab, tag) {
                let idx = id as usize;
                let mask = 1u64 << (idx & 63);
                if (is_special_bits[idx >> 6] & mask) == 0 {
                    is_special_bits[idx >> 6] |= mask;
                    special_tokens.push((String::from(tag), id));
                }
            }
        }
        // Longest-first matching for special tokens.
        special_tokens.sort_by_key(|t| Reverse(t.0.len()));

        // Build O(1) first-byte mask and longest-first per-byte bucket table for special tokens.
        let mut special_first_byte = [0u64; 4];
        let mut bucket_counts = [0u32; 256];
        let mut unique_first: Option<u8> = None;
        let mut multiple_first = false;
        for (tok, _) in &special_tokens {
            if let Some(&b0) = tok.as_bytes().first() {
                special_first_byte[(b0 >> 6) as usize] |= 1u64 << (b0 & 63);
                bucket_counts[b0 as usize] += 1;
                match unique_first {
                    None => unique_first = Some(b0),
                    Some(prev) if prev != b0 => multiple_first = true,
                    _ => {}
                }
            }
        }
        let special_single_first = if multiple_first { None } else { unique_first };
        let mut special_bucket_offsets = [0u32; 257];
        for b in 0..256usize {
            special_bucket_offsets[b + 1] = special_bucket_offsets[b] + bucket_counts[b];
        }
        let mut special_bucket_indices =
            vec![0u32; special_bucket_offsets[256] as usize];
        let mut write_pos = [0u32; 256];
        write_pos.copy_from_slice(&special_bucket_offsets[..256]);
        for (idx, (tok, _)) in special_tokens.iter().enumerate() {
            if let Some(&b0) = tok.as_bytes().first() {
                let dst = write_pos[b0 as usize] as usize;
                special_bucket_indices[dst] = idx as u32;
                write_pos[b0 as usize] += 1;
            }
        }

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
        let lookup = |s: &str| token_lookup.get(&vocab, s);
        let eos_id = gguf
            .get_u64("tokenizer.ggml.eos_token_id")
            .map(|v| v as u32)
            .or_else(|| lookup("<|content_model_end_sampling|>"))
            .or_else(|| lookup("<|im_end|>"))
            .or_else(|| lookup("<|endoftext|>"))
            .unwrap_or(0);

        let im_start_id = lookup("<|im_start|>");
        let im_end_id = lookup("<|im_end|>");
        let tool_call_open_id = lookup("<tool_call>");
        let tool_call_close_id = lookup("</tool_call>");
        let xml_func_open_id = lookup("<function");
        let xml_func_close_id = lookup("</function>");
        let xml_param_open_id = lookup("<param");
        let xml_param_close_id = lookup("</param>");
        let xml_tool_resp_open_id = lookup("<tool_response>");
        let inkling2_user_id = lookup("<|message_user|>");
        let inkling2_model_id = lookup("<|message_model|>");
        let inkling2_tool_id = lookup("<|message_tool|>");
        let inkling2_content_text_id = lookup("<|content_text|>");
        let inkling2_content_thinking_id = lookup("<|content_thinking|>");
        let inkling2_invoke_tool_json_id = lookup("<|content_invoke_tool_json|>");
        let inkling2_end_message_id = lookup("<|end_message|>");
        let inkling2_end_sampling_id = lookup("<|content_model_end_sampling|>");
        let endoftext_id = lookup("<|endoftext|>");
        let think_start_id = lookup("<think>").or_else(|| lookup("<|content_thinking|>"));
        let think_end_id = lookup("</think>").or_else(|| lookup("<|content_text|>"));

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let mut byte_to_token = [None; 256];
        let mut tmp = [0u8; 4];
        for (b, &ch) in byte_to_char.iter().enumerate() {
            let s = ch.encode_utf8(&mut tmp);
            byte_to_token[b] = token_lookup.get(&vocab, s);
        }

        Ok(Self {
            vocab,
            token_lookup,
            merges,
            special_tokens,
            special_first_byte,
            special_single_first,
            special_bucket_offsets,
            special_bucket_indices,
            is_special_bits,
            byte_to_char,
            byte_to_token,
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

    #[inline]
    fn is_special_id(&self, id: u32) -> bool {
        let idx = id as usize;
        let word = idx >> 6;
        word < self.is_special_bits.len() && (self.is_special_bits[word] & (1u64 << (idx & 63))) != 0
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

    fn bpe_encode_chunk(&self, text: &str, out: &mut Vec<u32>, scratch: &mut BpeScratch) {
        if text.is_empty() {
            return;
        }
        // When `ignore_merges` is enabled (Inkling-2 / o200k), emit exact whole-piece
        // vocabulary matches directly before falling back to BPE merges.
        if self.ignore_merges {
            scratch.mapped.clear();
            for b in text.bytes() {
                scratch.mapped.push(self.byte_to_char[b as usize]);
            }
            if let Some(id) = self.token_lookup.get(&self.vocab, &scratch.mapped) {
                out.push(id);
                return;
            }
        }
        // Map raw UTF-8 bytes directly to single-byte token IDs via O(1) LUT.
        scratch.ids.clear();
        for b in text.bytes() {
            if let Some(id) = self.byte_to_token[b as usize] {
                scratch.ids.push(id);
            }
        }
        let n = scratch.ids.len();
        if n < 2 {
            out.extend_from_slice(&scratch.ids);
            return;
        }

        // Fast in-place path for short words (< 32 symbols): zero heap/queue overhead.
        if n < BPE_HEAP_THRESHOLD {
            let ids = &mut scratch.ids;
            loop {
                if ids.len() < 2 {
                    break;
                }
                let mut best_rank = u32::MAX;
                let mut best_idx = usize::MAX;
                let mut best_merged = EMPTY_U32;
                for i in 0..(ids.len() - 1) {
                    if let Some((rank, merged_id)) = self.merges.get(ids[i], ids[i + 1])
                        && rank < best_rank
                    {
                        best_rank = rank;
                        best_idx = i;
                        best_merged = merged_id;
                    }
                }
                if best_idx == usize::MAX || best_merged == EMPTY_U32 {
                    break;
                }
                ids[best_idx] = best_merged;
                ids.remove(best_idx + 1);
            }
            out.extend_from_slice(ids);
            return;
        }

        // O(M log M) doubly-linked list + min-heap for long chunks (identifiers, URLs, hex, CJK).
        scratch.syms.clear();
        scratch.syms.extend_from_slice(&scratch.ids);
        scratch.prev.clear();
        scratch.next.clear();
        scratch.prev.reserve(n);
        scratch.next.reserve(n);
        for i in 0..n {
            scratch.prev.push(if i == 0 { EMPTY_U32 } else { (i - 1) as u32 });
            scratch
                .next
                .push(if i + 1 == n { EMPTY_U32 } else { (i + 1) as u32 });
        }
        scratch.heap.clear();
        for i in 0..(n - 1) {
            if let Some((rank, _)) = self.merges.get(scratch.syms[i], scratch.syms[i + 1]) {
                scratch.heap.push(Reverse((rank, i as u32)));
            }
        }

        while let Some(Reverse((rank, left_u32))) = scratch.heap.pop() {
            let left = left_u32 as usize;
            let sym_l = scratch.syms[left];
            let right_u32 = scratch.next[left];
            if sym_l == EMPTY_U32 || right_u32 == EMPTY_U32 {
                continue;
            }
            let right = right_u32 as usize;
            let sym_r = scratch.syms[right];
            if sym_r == EMPTY_U32 {
                continue;
            }
            let Some((cur_rank, merged_id)) = self.merges.get(sym_l, sym_r) else {
                continue;
            };
            if cur_rank != rank {
                continue;
            }
            if merged_id == EMPTY_U32 {
                break;
            }
            scratch.syms[left] = merged_id;
            scratch.syms[right] = EMPTY_U32;
            let rr = scratch.next[right];
            scratch.next[left] = rr;
            if rr != EMPTY_U32 {
                scratch.prev[rr as usize] = left_u32;
                if let Some((next_rank, _)) = self.merges.get(merged_id, scratch.syms[rr as usize]) {
                    scratch.heap.push(Reverse((next_rank, left_u32)));
                }
            }
            let ll = scratch.prev[left];
            if ll != EMPTY_U32
                && let Some((prev_rank, _)) = self.merges.get(scratch.syms[ll as usize], merged_id)
            {
                scratch.heap.push(Reverse((prev_rank, ll)));
            }
        }

        let mut cur = 0u32;
        while cur != EMPTY_U32 {
            let idx = cur as usize;
            out.push(scratch.syms[idx]);
            cur = scratch.next[idx];
        }
    }

    fn pretokenize_qwen35(&self, text: &str, out: &mut Vec<u32>, scratch: &mut BpeScratch) {
        // Matches llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35:
        // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
        let bytes = text.as_bytes();
        let len = bytes.len();
        let is_letter = |c: char| c.is_alphabetic();
        let is_digit = |c: char| c.is_numeric();
        let is_nl = |c: char| c == '\r' || c == '\n';
        let next_ch = |pos: usize| -> (char, usize) {
            let b = bytes[pos];
            if b < 0x80 {
                (b as char, pos + 1)
            } else {
                let ch = text[pos..].chars().next().unwrap();
                (ch, pos + ch.len_utf8())
            }
        };
        let mut i = 0usize;
        while i < len {
            let start = i;
            if bytes[i] == b'\'' && i + 1 < len {
                let c1 = bytes[i + 1].to_ascii_lowercase();
                if matches!(c1, b's' | b't' | b'm' | b'd') {
                    i += 2;
                    self.bpe_encode_chunk(&text[start..i], out, scratch);
                    continue;
                }
                if i + 2 < len {
                    let c2 = bytes[i + 2].to_ascii_lowercase();
                    if (c1 == b'r' && c2 == b'e')
                        || (c1 == b'v' && c2 == b'e')
                        || (c1 == b'l' && c2 == b'l')
                    {
                        i += 3;
                        self.bpe_encode_chunk(&text[start..i], out, scratch);
                        continue;
                    }
                }
            }
            let (ch, n1) = next_ch(i);
            if is_letter(ch) || (!is_nl(ch) && !is_digit(ch) && n1 < len && is_letter(next_ch(n1).0))
            {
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
            self.bpe_encode_chunk(&text[start..i], out, scratch);
        }
    }

    // Splits a plain text segment into GPT-2/Qwen-style pre-tokens (words with
    // optional leading space, digits, punctuation, newlines) before BPE merges.
    fn pretokenize_and_encode(&self, text: &str, out: &mut Vec<u32>, scratch: &mut BpeScratch) {
        if self.is_qwen4 {
            self.pretokenize_qwen35(text, out, scratch);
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
                if i < bytes.len() && (bytes[i].is_ascii_alphabetic() || bytes[i] >= 0x80) {
                    while i < bytes.len() && (bytes[i].is_ascii_alphabetic() || bytes[i] >= 0x80) {
                        i += 1;
                    }
                } else if i < bytes.len() && bytes[i] == b' ' {
                    while i < bytes.len() && bytes[i] == b' ' {
                        i += 1;
                    }
                } else if i < bytes.len()
                    && !bytes[i].is_ascii_alphanumeric()
                    && bytes[i] != b'\n'
                    && bytes[i] != b'\r'
                {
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
                self.bpe_encode_chunk(chunk, out, scratch);
            }
        }
    }

    #[inline]
    fn match_special_at(&self, bytes: &[u8], pos: usize) -> Option<(usize, u32)> {
        let b = bytes[pos] as usize;
        let start = self.special_bucket_offsets[b] as usize;
        let end = self.special_bucket_offsets[b + 1] as usize;
        let tail = &bytes[pos..];
        for &idx in &self.special_bucket_indices[start..end] {
            let (ref tok, id) = self.special_tokens[idx as usize];
            if tail.starts_with(tok.as_bytes()) {
                return Some((tok.len(), id));
            }
        }
        None
    }

    /// Appends encoded token IDs for `text` into `out`, reusing internal scratch buffers.
    pub fn encode_into(&self, text: &str, out: &mut Vec<u32>) {
        let mut scratch = BpeScratch::default();
        if self.special_tokens.is_empty() {
            self.pretokenize_and_encode(text, out, &mut scratch);
            return;
        }
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut seg_start = 0usize;
        let mut pos = 0usize;
        if let Some(only_first) = self.special_single_first {
            while pos < len {
                if bytes[pos] != only_first {
                    pos += 1;
                    continue;
                }
                if let Some((tok_len, id)) = self.match_special_at(bytes, pos) {
                    if pos > seg_start {
                        self.pretokenize_and_encode(&text[seg_start..pos], out, &mut scratch);
                    }
                    out.push(id);
                    pos += tok_len;
                    seg_start = pos;
                } else {
                    pos += 1;
                }
            }
        } else {
            while pos < len {
                let b = bytes[pos];
                if (self.special_first_byte[(b >> 6) as usize] & (1u64 << (b & 63))) == 0 {
                    pos += 1;
                    continue;
                }
                if let Some((tok_len, id)) = self.match_special_at(bytes, pos) {
                    if pos > seg_start {
                        self.pretokenize_and_encode(&text[seg_start..pos], out, &mut scratch);
                    }
                    out.push(id);
                    pos += tok_len;
                    seg_start = pos;
                } else {
                    pos += 1;
                }
            }
        }
        if seg_start < len {
            self.pretokenize_and_encode(&text[seg_start..], out, &mut scratch);
        }
    }

    /// Encodes `text`, matching special tokens verbatim and BPE-encoding everything else.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 8);
        self.encode_into(text, &mut out);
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
        let mut ids = Vec::with_capacity(prompt.len() / 3 + 8);
        if self.add_bos
            && let Some(bos) = self.bos_id
        {
            ids.push(bos);
        }
        self.encode_into(&prompt, &mut ids);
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

        let mut ids = Vec::with_capacity(prompt.len() / 3 + 8);
        if self.add_bos
            && let Some(bos) = self.bos_id
        {
            ids.push(bos);
        }
        self.encode_into(&prompt, &mut ids);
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

    /// Appends raw UTF-8 bytes decoded from `id` into `out` without intermediate allocation.
    pub fn decode_token_bytes_into(&self, id: u32, out: &mut Vec<u8>) {
        let Some(tok) = self.vocab.get(id as usize) else {
            return;
        };
        if self.is_special_id(id) {
            return;
        }
        out.reserve(tok.len());
        for ch in tok.chars() {
            let cp = ch as usize;
            if cp < CHAR_TO_BYTE_LEN && self.char_to_byte[cp] != CHAR_TO_BYTE_ABSENT {
                out.push(self.char_to_byte[cp] as u8);
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
    }

    /// Decodes a single token ID to raw UTF-8 bytes.
    pub fn decode_token_bytes(&self, id: u32) -> Vec<u8> {
        let mut bytes = Vec::new();
        self.decode_token_bytes_into(id, &mut bytes);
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
