use alloc::collections::BinaryHeap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Reverse;

use crate::gguf::{GgufFile, GgufValue, for_each_raw_bytes, for_each_raw_str};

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

// Invokes `f` on each top-level JSON object inside a `[...]` array without heap allocation.
fn for_each_json_array_object<'a>(tools_json: &'a str, mut f: impl FnMut(&'a str)) {
    let trimmed = tools_json.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);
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
                f(&inner[st..=idx]);
            }
        }
    }
}

fn push_qwen4_tools_block(prompt: &mut String, tools_json: &str) {
    prompt.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for_each_json_array_object(tools_json, |obj| {
        if obj.contains("\"function\":") {
            prompt.push_str(obj);
        } else {
            prompt.push_str("{\"type\":\"function\",\"function\":");
            prompt.push_str(obj);
            prompt.push('}');
        }
        prompt.push('\n');
    });
    prompt.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
}

fn push_chatml_json_tools(prompt: &mut String, tools_json: &str) {
    prompt.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    for_each_json_array_object(tools_json, |obj| {
        prompt.push_str(obj);
        prompt.push('\n');
    });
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
const BPE_STACK_MICRO: usize = 12;
const BPE_STACK_TINY: usize = 32;
const BPE_HEAP_THRESHOLD: usize = 96;

#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = (bytes.len() as u64).wrapping_mul(K);
    let (chunks8, rem) = bytes.as_chunks::<8>();
    for c in chunks8 {
        h = (h.rotate_left(5) ^ u64::from_le_bytes(*c)).wrapping_mul(K);
    }
    let (chunks4, rem) = rem.as_chunks::<4>();
    if let Some(c) = chunks4.first() {
        h = (h.rotate_left(5) ^ (u32::from_le_bytes(*c) as u64)).wrapping_mul(K);
    }
    for &b in rem {
        h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(K);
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
        let cap = n_items
            .checked_mul(2)
            .and_then(usize::checked_next_power_of_two)
            .unwrap_or(16)
            .max(16);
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

    fn insert(&mut self, vocab_data: &str, vocab_offsets: &[u32], key: &str, id: u32) {
        let h = hash_bytes(key.as_bytes());
        let h32 = h as u32;
        let mut idx = (h as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.id == EMPTY_U32 {
                self.slots[idx] = TokenSlot { hash32: h32, id };
                return;
            }
            if slot.hash32 == h32
                && vocab_str_at(vocab_data, vocab_offsets, slot.id as usize) == key
            {
                self.slots[idx].id = id;
                return;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn get_bytes(&self, vocab_data: &str, vocab_offsets: &[u32], key: &[u8]) -> Option<u32> {
        let h = hash_bytes(key);
        let h32 = h as u32;
        let mut idx = (h as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.id == EMPTY_U32 {
                return None;
            }
            if slot.hash32 == h32
                && vocab_str_at(vocab_data, vocab_offsets, slot.id as usize).as_bytes() == key
            {
                return Some(slot.id);
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    fn get(&self, vocab_data: &str, vocab_offsets: &[u32], key: &str) -> Option<u32> {
        self.get_bytes(vocab_data, vocab_offsets, key.as_bytes())
    }
}

#[inline]
fn vocab_str_at<'a>(vocab_data: &'a str, vocab_offsets: &[u32], id: usize) -> &'a str {
    let start = vocab_offsets[id] as usize;
    let end = vocab_offsets[id + 1] as usize;
    &vocab_data[start..end]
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
    prev: Vec<u32>,
    next: Vec<u32>,
    heap: BinaryHeap<Reverse<(u32, u32)>>,
}

/// Reusable scratch buffers for zero-allocation steady-state tokenization and chat prompt encoding.
#[derive(Default)]
pub struct EncodeScratch {
    bpe: BpeScratch,
    prompt: String,
    sys_buf: String,
    ordered_indices: Vec<usize>,
    call_id_refs: Vec<(usize, usize)>,
    pending_indices: Vec<(Option<usize>, usize)>,
}

impl EncodeScratch {
    /// Creates an empty scratch buffer set that retains heap capacity across calls.
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears buffered contents while retaining allocated heap capacity.
    pub fn clear(&mut self) {
        self.bpe.mapped.clear();
        self.bpe.ids.clear();
        self.bpe.prev.clear();
        self.bpe.next.clear();
        self.bpe.heap.clear();
        self.prompt.clear();
        self.sys_buf.clear();
        self.ordered_indices.clear();
        self.call_id_refs.clear();
        self.pending_indices.clear();
    }
}

enum ChatTurnsSource<'a> {
    Pairs(&'a [(bool, &'a str)]),
    OpenAi(&'a [ChatMessage], &'a [usize]),
}

/// GPT-2 / Qwen / Inkling-2 byte-level BPE tokenizer loaded directly from GGUF metadata.
pub struct Tokenizer {
    vocab_data: String,
    vocab_offsets: Vec<u32>,
    token_lookup: TokenLookup,
    merges: MergeTable,
    special_tokens: Vec<u32>,
    special_first_byte: [u64; 4],
    special_single_first: Option<u8>,
    special_bucket_offsets: [u32; 257],
    special_bucket_indices: Vec<u32>,
    is_special_bits: Vec<u64>,
    byte_to_char: [char; 256],
    byte_to_utf8: [([u8; 2], u8); 256],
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
        let (vocab_data, vocab_offsets, token_lookup, vocab_len) =
            if let Some(GgufValue::StrArray(tokens_raw)) = gguf.kv.get("tokenizer.ggml.tokens") {
                if tokens_raw.len() > u32::MAX as usize {
                    return Err("tokenizer vocab too large");
                }
                let mut total_bytes = 0usize;
                for &tok in tokens_raw {
                    total_bytes = total_bytes
                        .checked_add(tok.len())
                        .ok_or("tokenizer vocab too large")?;
                }
                if total_bytes > u32::MAX as usize {
                    return Err("tokenizer vocab too large");
                }
                let mut vocab_data = String::with_capacity(total_bytes);
                let mut vocab_offsets = Vec::with_capacity(tokens_raw.len() + 1);
                vocab_offsets.push(0);
                let mut token_lookup = TokenLookup::with_capacity(tokens_raw.len());
                for (i, &tok) in tokens_raw.iter().enumerate() {
                    vocab_data.push_str(tok);
                    vocab_offsets.push(vocab_data.len() as u32);
                    token_lookup.insert(&vocab_data, &vocab_offsets, tok, i as u32);
                }
                (vocab_data, vocab_offsets, token_lookup, tokens_raw.len())
            } else if let Some(raw_tokens) = gguf.raw_tokens() {
                let vocab_len = raw_tokens.count;
                if vocab_len > u32::MAX as usize {
                    return Err("tokenizer vocab too large");
                }
                let max_bytes = raw_tokens
                    .bytes
                    .len()
                    .saturating_sub(vocab_len.saturating_mul(8));
                if max_bytes > u32::MAX as usize {
                    return Err("tokenizer vocab too large");
                }
                let mut vocab_data = String::with_capacity(max_bytes);
                let mut vocab_offsets = Vec::with_capacity(vocab_len + 1);
                vocab_offsets.push(0);
                let mut token_lookup = TokenLookup::with_capacity(vocab_len);
                for_each_raw_str(raw_tokens, |i, tok| {
                    vocab_data.push_str(tok);
                    vocab_offsets.push(vocab_data.len() as u32);
                    token_lookup.insert(&vocab_data, &vocab_offsets, tok, i as u32);
                });
                (vocab_data, vocab_offsets, token_lookup, vocab_len)
            } else {
                return Err("missing tokenizer.ggml.tokens");
            };

        let merges = {
            let mut stack_concat = [0u8; 128];
            let mut heap_concat = Vec::new();
            let mut insert_merge_bytes = |table: &mut MergeTable, rank: usize, line: &[u8]| {
                if let Some(sp) = line.iter().position(|&b| b == b' ') {
                    let ab = &line[..sp];
                    let bb = &line[sp + 1..];
                    if let (Some(id_a), Some(id_b)) = (
                        token_lookup.get_bytes(&vocab_data, &vocab_offsets, ab),
                        token_lookup.get_bytes(&vocab_data, &vocab_offsets, bb),
                    ) {
                        let merged_len = ab.len() + bb.len();
                        let merged_id = if merged_len <= stack_concat.len() {
                            stack_concat[..ab.len()].copy_from_slice(ab);
                            stack_concat[ab.len()..merged_len].copy_from_slice(bb);
                            token_lookup
                                .get_bytes(&vocab_data, &vocab_offsets, &stack_concat[..merged_len])
                                .unwrap_or(EMPTY_U32)
                        } else {
                            heap_concat.clear();
                            heap_concat.reserve(merged_len);
                            heap_concat.extend_from_slice(ab);
                            heap_concat.extend_from_slice(bb);
                            token_lookup
                                .get_bytes(&vocab_data, &vocab_offsets, &heap_concat)
                                .unwrap_or(EMPTY_U32)
                        };
                        table.insert(id_a, id_b, rank as u32, merged_id);
                    }
                }
            };
            if let Some(GgufValue::StrArray(merges_raw)) = gguf.kv.get("tokenizer.ggml.merges") {
                let mut table = MergeTable::with_capacity(merges_raw.len());
                for (rank, &line) in merges_raw.iter().enumerate() {
                    insert_merge_bytes(&mut table, rank, line.as_bytes());
                }
                table
            } else if let Some(raw_merges) = gguf.raw_merges() {
                let mut table = MergeTable::with_capacity(raw_merges.count);
                for_each_raw_bytes(raw_merges, |rank, line| {
                    insert_merge_bytes(&mut table, rank, line);
                });
                table
            } else {
                MergeTable::empty()
            }
        };

        // Collect special / control tokens (token_type == 3 in GGUF) plus known Qwen/Llama tags.
        let mut special_tokens = Vec::with_capacity(64);
        let mut is_special_bits = vec![0u64; vocab_len.div_ceil(64)];
        if let Some(GgufValue::I32Array(types)) = gguf.kv.get("tokenizer.ggml.token_type") {
            for (i, &ty) in types.iter().enumerate() {
                if ty == 3
                    && i < vocab_len
                    && !vocab_str_at(&vocab_data, &vocab_offsets, i).is_empty()
                {
                    special_tokens.push(i as u32);
                    is_special_bits[i >> 6] |= 1u64 << (i & 63);
                }
            }
        } else if let Some(raw_types) = gguf.raw_token_types() {
            for (i, chunk) in raw_types
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .take(raw_types.count.min(vocab_len))
                .enumerate()
            {
                if i32::from_le_bytes(*chunk) == 3
                    && !vocab_str_at(&vocab_data, &vocab_offsets, i).is_empty()
                {
                    special_tokens.push(i as u32);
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
            if let Some(id) = token_lookup.get(&vocab_data, &vocab_offsets, tag) {
                let idx = id as usize;
                let mask = 1u64 << (idx & 63);
                if (is_special_bits[idx >> 6] & mask) == 0 {
                    is_special_bits[idx >> 6] |= mask;
                    special_tokens.push(id);
                }
            }
        }
        // Longest-first matching for special tokens.
        special_tokens.sort_by_key(|&id| {
            Reverse(vocab_str_at(&vocab_data, &vocab_offsets, id as usize).len())
        });

        // Build O(1) first-byte mask and longest-first per-byte bucket table for special tokens.
        let mut special_first_byte = [0u64; 4];
        let mut bucket_counts = [0u32; 256];
        let mut unique_first: Option<u8> = None;
        let mut multiple_first = false;
        for &id in &special_tokens {
            let tok = vocab_str_at(&vocab_data, &vocab_offsets, id as usize);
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
        let mut special_bucket_indices = vec![0u32; special_bucket_offsets[256] as usize];
        let mut write_pos = [0u32; 256];
        write_pos.copy_from_slice(&special_bucket_offsets[..256]);
        for (idx, &id) in special_tokens.iter().enumerate() {
            let tok = vocab_str_at(&vocab_data, &vocab_offsets, id as usize);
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
            gguf.get_bool("tokenizer.ggml.add_bos_token")
                .unwrap_or(false)
        };

        let bos_id = if pre == "inkling2" {
            None
        } else {
            gguf.get_u64("tokenizer.ggml.bos_token_id")
                .map(|v| v as u32)
        };
        let lookup = |s: &str| token_lookup.get(&vocab_data, &vocab_offsets, s);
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
        let mut byte_to_utf8 = [([0u8; 2], 0u8); 256];
        let mut tmp = [0u8; 4];
        for (b, &ch) in byte_to_char.iter().enumerate() {
            let s = ch.encode_utf8(&mut tmp);
            let s_bytes = s.as_bytes();
            let mut u = [0u8; 2];
            u[..s_bytes.len()].copy_from_slice(s_bytes);
            byte_to_utf8[b] = (u, s_bytes.len() as u8);
            byte_to_token[b] = token_lookup.get(&vocab_data, &vocab_offsets, s);
        }

        Ok(Self {
            vocab_data,
            vocab_offsets,
            token_lookup,
            merges,
            special_tokens,
            special_first_byte,
            special_single_first,
            special_bucket_offsets,
            special_bucket_indices,
            is_special_bits,
            byte_to_char,
            byte_to_utf8,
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
    fn vocab_get(&self, id: u32) -> Option<&str> {
        let idx = id as usize;
        if idx + 1 < self.vocab_offsets.len() {
            Some(vocab_str_at(&self.vocab_data, &self.vocab_offsets, idx))
        } else {
            None
        }
    }

    #[inline]
    fn is_special_id(&self, id: u32) -> bool {
        let idx = id as usize;
        let word = idx >> 6;
        word < self.is_special_bits.len()
            && (self.is_special_bits[word] & (1u64 << (idx & 63))) != 0
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_offsets.len().saturating_sub(1)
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

    fn bpe_encode_stack<const N: usize>(&self, bytes: &[u8], out: &mut Vec<u32>) {
        let mut stack_ids = [0u32; N];
        let mut len = 0usize;
        for &b in bytes {
            if let Some(id) = self.byte_to_token[b as usize] {
                stack_ids[len] = id;
                len += 1;
            }
        }
        if len >= 2 {
            let mut pair_ranks = [u32::MAX; N];
            let mut pair_merged = [EMPTY_U32; N];
            for i in 0..(len - 1) {
                if let Some((rank, merged_id)) = self.merges.get(stack_ids[i], stack_ids[i + 1]) {
                    pair_ranks[i] = rank;
                    pair_merged[i] = merged_id;
                }
            }
            while len >= 2 {
                let pairs = len - 1;
                let mut m0 = u32::MAX;
                let mut m1 = u32::MAX;
                let mut m2 = u32::MAX;
                let mut m3 = u32::MAX;
                let (chunks, rem) = pair_ranks[..pairs].as_chunks::<4>();
                for c in chunks {
                    m0 = m0.min(c[0]);
                    m1 = m1.min(c[1]);
                    m2 = m2.min(c[2]);
                    m3 = m3.min(c[3]);
                }
                let mut best_rank = m0.min(m1).min(m2.min(m3));
                for &r in rem {
                    best_rank = best_rank.min(r);
                }
                if best_rank == u32::MAX {
                    break;
                }
                let Some(best_idx) = pair_ranks[..pairs].iter().position(|&r| r == best_rank)
                else {
                    break;
                };
                let best_merged = pair_merged[best_idx];
                if best_merged == EMPTY_U32 {
                    break;
                }
                stack_ids[best_idx] = best_merged;
                stack_ids.copy_within(best_idx + 2..len, best_idx + 1);
                if best_idx + 2 < pairs {
                    pair_ranks.copy_within(best_idx + 2..pairs, best_idx + 1);
                    pair_merged.copy_within(best_idx + 2..pairs, best_idx + 1);
                }
                len -= 1;
                if best_idx > 0 {
                    if let Some((r, m)) = self.merges.get(stack_ids[best_idx - 1], best_merged) {
                        pair_ranks[best_idx - 1] = r;
                        pair_merged[best_idx - 1] = m;
                    } else {
                        pair_ranks[best_idx - 1] = u32::MAX;
                        pair_merged[best_idx - 1] = EMPTY_U32;
                    }
                }
                if best_idx + 1 < len {
                    if let Some((r, m)) = self.merges.get(best_merged, stack_ids[best_idx + 1]) {
                        pair_ranks[best_idx] = r;
                        pair_merged[best_idx] = m;
                    } else {
                        pair_ranks[best_idx] = u32::MAX;
                        pair_merged[best_idx] = EMPTY_U32;
                    }
                }
            }
        }
        out.extend_from_slice(&stack_ids[..len]);
    }

    fn bpe_encode_chunk(&self, text: &str, out: &mut Vec<u32>, scratch: &mut BpeScratch) {
        let bytes = text.as_bytes();
        if bytes.is_empty() {
            return;
        }
        if bytes.len() == 1 {
            if let Some(id) = self.byte_to_token[bytes[0] as usize] {
                out.push(id);
            }
            return;
        }
        // When `ignore_merges` is enabled (Inkling-2 / o200k), emit exact whole-piece
        // vocabulary matches directly before falling back to BPE merges.
        if self.ignore_merges {
            if (33..=126).contains(&bytes[0]) && bytes[1..].iter().all(|&b| (33..=126).contains(&b))
            {
                if let Some(id) =
                    self.token_lookup
                        .get_bytes(&self.vocab_data, &self.vocab_offsets, bytes)
                {
                    out.push(id);
                    return;
                }
            } else if bytes[0] == b' '
                && bytes.len() <= 126
                && bytes[1..].iter().all(|&b| (33..=126).contains(&b))
            {
                let mut mapped_buf = [0u8; 128];
                mapped_buf[0] = 0xC4;
                mapped_buf[1] = 0xA0;
                let tail_len = bytes.len() - 1;
                mapped_buf[2..2 + tail_len].copy_from_slice(&bytes[1..]);
                if let Some(id) = self.token_lookup.get_bytes(
                    &self.vocab_data,
                    &self.vocab_offsets,
                    &mapped_buf[..2 + tail_len],
                ) {
                    out.push(id);
                    return;
                }
            } else if bytes.len() <= 32 {
                let mut mapped_buf = [0u8; 64];
                let mut mlen = 0usize;
                for &b in bytes {
                    let (utf8, ulen) = self.byte_to_utf8[b as usize];
                    if ulen == 1 {
                        mapped_buf[mlen] = utf8[0];
                        mlen += 1;
                    } else {
                        mapped_buf[mlen..mlen + 2].copy_from_slice(&utf8);
                        mlen += 2;
                    }
                }
                if let Some(id) = self.token_lookup.get_bytes(
                    &self.vocab_data,
                    &self.vocab_offsets,
                    &mapped_buf[..mlen],
                ) {
                    out.push(id);
                    return;
                }
            } else if bytes.len() <= 128 {
                let mut mapped_buf = [0u8; 256];
                let mut mlen = 0usize;
                for &b in bytes {
                    let (utf8, ulen) = self.byte_to_utf8[b as usize];
                    if ulen == 1 {
                        mapped_buf[mlen] = utf8[0];
                        mlen += 1;
                    } else {
                        mapped_buf[mlen..mlen + 2].copy_from_slice(&utf8);
                        mlen += 2;
                    }
                }
                if let Some(id) = self.token_lookup.get_bytes(
                    &self.vocab_data,
                    &self.vocab_offsets,
                    &mapped_buf[..mlen],
                ) {
                    out.push(id);
                    return;
                }
            } else {
                scratch.mapped.clear();
                scratch.mapped.reserve(bytes.len() * 2);
                for &b in bytes {
                    scratch.mapped.push(self.byte_to_char[b as usize]);
                }
                if let Some(id) =
                    self.token_lookup
                        .get(&self.vocab_data, &self.vocab_offsets, &scratch.mapped)
                {
                    out.push(id);
                    return;
                }
            }
        }

        // Direct 2-byte fast path avoids initializing any stack merge tables.
        if bytes.len() == 2 {
            match (
                self.byte_to_token[bytes[0] as usize],
                self.byte_to_token[bytes[1] as usize],
            ) {
                (Some(a), Some(b)) => {
                    if let Some((_, merged_id)) = self.merges.get(a, b)
                        && merged_id != EMPTY_U32
                    {
                        out.push(merged_id);
                    } else {
                        out.push(a);
                        out.push(b);
                    }
                }
                (Some(a), None) => out.push(a),
                (None, Some(b)) => out.push(b),
                (None, None) => {}
            }
            return;
        }

        // Tiered stack-only BPE merge paths (<= 12B covers most words in a tiny stack frame;
        // 13..32B and 33..95B avoid heap allocation in `encode_into` with branchless rank scans).
        if bytes.len() <= BPE_STACK_MICRO {
            self.bpe_encode_stack::<BPE_STACK_MICRO>(bytes, out);
            return;
        }
        if bytes.len() <= BPE_STACK_TINY {
            self.bpe_encode_stack::<BPE_STACK_TINY>(bytes, out);
            return;
        }
        if bytes.len() < BPE_HEAP_THRESHOLD {
            self.bpe_encode_stack::<BPE_HEAP_THRESHOLD>(bytes, out);
            return;
        }

        // Map raw UTF-8 bytes directly to single-byte token IDs via O(1) LUT.
        scratch.ids.clear();
        for &b in bytes {
            if let Some(id) = self.byte_to_token[b as usize] {
                scratch.ids.push(id);
            }
        }
        let n = scratch.ids.len();
        if n < 2 {
            out.extend_from_slice(&scratch.ids);
            return;
        }

        // Fast in-place path when byte deletions shrink symbols under threshold.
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

        // O(M log M) doubly-linked list + min-heap mutating `scratch.ids` in place (no `syms` copy).
        let syms = &mut scratch.ids;
        scratch.prev.clear();
        scratch.next.clear();
        scratch.prev.reserve(n);
        scratch.next.reserve(n);
        for i in 0..n {
            scratch
                .prev
                .push(if i == 0 { EMPTY_U32 } else { (i - 1) as u32 });
            scratch.next.push(if i + 1 == n {
                EMPTY_U32
            } else {
                (i + 1) as u32
            });
        }
        scratch.heap.clear();
        for i in 0..(n - 1) {
            if let Some((rank, _)) = self.merges.get(syms[i], syms[i + 1]) {
                scratch.heap.push(Reverse((rank, i as u32)));
            }
        }

        while let Some(Reverse((rank, left_u32))) = scratch.heap.pop() {
            let left = left_u32 as usize;
            let sym_l = syms[left];
            let right_u32 = scratch.next[left];
            if sym_l == EMPTY_U32 || right_u32 == EMPTY_U32 {
                continue;
            }
            let right = right_u32 as usize;
            let sym_r = syms[right];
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
            syms[left] = merged_id;
            syms[right] = EMPTY_U32;
            let rr = scratch.next[right];
            scratch.next[left] = rr;
            if rr != EMPTY_U32 {
                scratch.prev[rr as usize] = left_u32;
                if let Some((next_rank, _)) = self.merges.get(merged_id, syms[rr as usize]) {
                    scratch.heap.push(Reverse((next_rank, left_u32)));
                }
            }
            let ll = scratch.prev[left];
            if ll != EMPTY_U32
                && let Some((prev_rank, _)) = self.merges.get(syms[ll as usize], merged_id)
            {
                scratch.heap.push(Reverse((prev_rank, ll)));
            }
        }

        let mut cur = 0u32;
        while cur != EMPTY_U32 {
            let idx = cur as usize;
            out.push(syms[idx]);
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
        let is_ascii_ws = |b: u8| b == b' ' || (0x09..=0x0D).contains(&b);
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
            let b0 = bytes[i];
            if b0 == b'\'' && i + 1 < len {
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
            if b0 < 0x80 {
                if b0.is_ascii_alphabetic() {
                    i += 1;
                    while i < len && bytes[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                    if i < len && bytes[i] >= 0x80 {
                        while i < len {
                            let (c, ni) = next_ch(i);
                            if is_letter(c) {
                                i = ni;
                            } else {
                                break;
                            }
                        }
                    }
                    self.bpe_encode_chunk(&text[start..i], out, scratch);
                    continue;
                }
                if b0.is_ascii_digit() {
                    i += 1;
                    self.bpe_encode_chunk(&text[start..i], out, scratch);
                    continue;
                }
                if b0 != b'\r' && b0 != b'\n' && i + 1 < len && bytes[i + 1] < 0x80 {
                    let b1 = bytes[i + 1];
                    if b1.is_ascii_alphabetic() {
                        i += 2;
                        while i < len && bytes[i].is_ascii_alphabetic() {
                            i += 1;
                        }
                        if i < len && bytes[i] >= 0x80 {
                            while i < len {
                                let (c, ni) = next_ch(i);
                                if is_letter(c) {
                                    i = ni;
                                } else {
                                    break;
                                }
                            }
                        }
                        self.bpe_encode_chunk(&text[start..i], out, scratch);
                        continue;
                    }
                    if (!is_ascii_ws(b0) && !b0.is_ascii_alphanumeric())
                        || (b0 == b' ' && !is_ascii_ws(b1) && !b1.is_ascii_alphanumeric())
                    {
                        i += if b0 == b' ' { 2 } else { 1 };
                        while i < len && bytes[i] < 0x80 {
                            let bx = bytes[i];
                            if !is_ascii_ws(bx) && !bx.is_ascii_alphanumeric() {
                                i += 1;
                            } else {
                                break;
                            }
                        }
                        if i < len && bytes[i] >= 0x80 {
                            while i < len {
                                let (c, ni) = next_ch(i);
                                if !c.is_whitespace() && !is_letter(c) && !is_digit(c) {
                                    i = ni;
                                } else {
                                    break;
                                }
                            }
                        }
                        while i < len && (bytes[i] == b'\r' || bytes[i] == b'\n') {
                            i += 1;
                        }
                        self.bpe_encode_chunk(&text[start..i], out, scratch);
                        continue;
                    }
                }
            }
            let (ch, n1) = next_ch(i);
            if is_letter(ch)
                || (!is_nl(ch) && !is_digit(ch) && n1 < len && is_letter(next_ch(n1).0))
            {
                i = n1;
                while i < len && bytes[i].is_ascii_alphabetic() {
                    i += 1;
                }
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
                while i < len && (bytes[i] == b'\r' || bytes[i] == b'\n') {
                    i += 1;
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
                    let prev = if bytes[j - 1] < 0x80 {
                        j - 1
                    } else {
                        text[start..j]
                            .char_indices()
                            .next_back()
                            .map(|(o, _)| start + o)
                            .unwrap_or(n1)
                    };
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
            if let Some(chunk) = text.get(start..i) {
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
            let id = self.special_tokens[idx as usize];
            let tok = vocab_str_at(&self.vocab_data, &self.vocab_offsets, id as usize);
            if tail.starts_with(tok.as_bytes()) {
                return Some((tok.len(), id));
            }
        }
        None
    }

    fn encode_core(&self, text: &str, out: &mut Vec<u32>, scratch: &mut BpeScratch) {
        if self.special_tokens.is_empty() {
            self.pretokenize_and_encode(text, out, scratch);
            return;
        }
        let bytes = text.as_bytes();
        let len = bytes.len();
        let mut seg_start = 0usize;
        let mut pos = 0usize;
        if let Some(only_first) = self.special_single_first {
            while let Some(rel) = bytes[pos..].iter().position(|&b| b == only_first) {
                let p = pos + rel;
                if let Some((tok_len, id)) = self.match_special_at(bytes, p) {
                    if p > seg_start {
                        self.pretokenize_and_encode(&text[seg_start..p], out, scratch);
                    }
                    out.push(id);
                    pos = p + tok_len;
                    seg_start = pos;
                } else {
                    pos = p + 1;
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
                        self.pretokenize_and_encode(&text[seg_start..pos], out, scratch);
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
            self.pretokenize_and_encode(&text[seg_start..], out, scratch);
        }
    }

    /// Appends encoded token IDs for `text` into `out`, reusing caller-owned `scratch`.
    pub fn encode_with_scratch(&self, text: &str, out: &mut Vec<u32>, scratch: &mut EncodeScratch) {
        self.encode_core(text, out, &mut scratch.bpe);
    }

    /// Appends encoded token IDs for `text` into `out`, reusing internal scratch buffers.
    pub fn encode_into(&self, text: &str, out: &mut Vec<u32>) {
        let mut scratch = BpeScratch::default();
        self.encode_core(text, out, &mut scratch);
    }

    /// Encodes `text`, matching special tokens verbatim and BPE-encoding everything else.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 8);
        self.encode_into(text, &mut out);
        out
    }

    fn format_chat_turns_prompt(
        &self,
        system_prompt: &str,
        tools_json: Option<&str>,
        turns: ChatTurnsSource<'_>,
        enable_thinking: bool,
        prompt: &mut String,
    ) {
        let for_each_turn = |cb: &mut dyn FnMut(bool, &str)| match turns {
            ChatTurnsSource::Pairs(pairs) => {
                for &(is_user, text) in pairs {
                    cb(is_user, text);
                }
            }
            ChatTurnsSource::OpenAi(messages, ordered_indices) => {
                for &idx in ordered_indices {
                    let m = &messages[idx];
                    match m.role {
                        ChatRole::System | ChatRole::Developer => {}
                        ChatRole::User | ChatRole::Tool => cb(true, m.content.as_str()),
                        ChatRole::Assistant => cb(false, m.content.as_str()),
                    }
                }
            }
        };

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
            for_each_turn(&mut |is_user, text| {
                if is_user {
                    prompt.push_str("<|message_user|><|content_text|>");
                    prompt.push_str(text);
                    prompt.push_str("<|end_message|>");
                } else {
                    prompt.push_str("<|message_model|><|content_text|>");
                    prompt.push_str(text);
                    prompt.push_str("<|end_message|><|content_model_end_sampling|>");
                }
            });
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
                push_qwen4_tools_block(prompt, tools);
            }
            prompt.push_str("<|im_end|>\n");
            if !system_prompt.is_empty() {
                prompt.push_str("<|im_start|>system\n");
                prompt.push_str(system_prompt);
                prompt.push_str("<|im_end|>\n");
            }
            for_each_turn(&mut |is_user, text| {
                if is_user {
                    prompt.push_str("<|im_start|>user\n");
                    prompt.push_str(text);
                } else {
                    prompt.push_str("<|im_start|>assistant\n<think></think>");
                    prompt.push_str(text.trim());
                }
                prompt.push_str("<|im_end|>\n");
            });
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
                for_each_json_array_object(tools, |obj| {
                    prompt.push_str(obj);
                    prompt.push('\n');
                });
                prompt.push_str("</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n- When calling a function, return an XML object within <function ... </function> using:\n<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>");
            }
            prompt.push_str("<|im_end|>\n");
            for_each_turn(&mut |is_user, text| {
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
            });
            prompt.push_str("<|im_start|>assistant\n");
            if !enable_thinking
                && (self.is_minicpm5
                    || (self.think_start_id.is_some() && self.think_end_id.is_some()))
            {
                prompt.push_str("<think>\n\n</think>\n\n");
            } else if enable_thinking && self.is_minicpm5 {
                prompt.push_str("<think>\n");
            }
        } else {
            // Generic Llama-3 / plain fallback
            for_each_turn(&mut |is_user, text| {
                if is_user {
                    prompt.push_str("User: ");
                } else {
                    prompt.push_str("Assistant: ");
                }
                prompt.push_str(text);
                prompt.push('\n');
            });
            prompt.push_str("Assistant:");
        }
    }

    /// Formats and encodes a multi-turn conversation into `out_ids`, reusing `scratch`.
    pub fn encode_chat_turns_into(
        &self,
        system_prompt: &str,
        turns: &[(bool, &str)],
        enable_thinking: bool,
        out_ids: &mut Vec<u32>,
        scratch: &mut EncodeScratch,
    ) {
        self.encode_chat_turns_with_tools_into(
            system_prompt,
            None,
            turns,
            enable_thinking,
            out_ids,
            scratch,
        );
    }

    /// Formats and encodes a multi-turn conversation with optional tools into `out_ids`, reusing `scratch`.
    pub fn encode_chat_turns_with_tools_into(
        &self,
        system_prompt: &str,
        tools_json: Option<&str>,
        turns: &[(bool, &str)],
        enable_thinking: bool,
        out_ids: &mut Vec<u32>,
        scratch: &mut EncodeScratch,
    ) {
        scratch.prompt.clear();
        out_ids.clear();
        self.format_chat_turns_prompt(
            system_prompt,
            tools_json,
            ChatTurnsSource::Pairs(turns),
            enable_thinking,
            &mut scratch.prompt,
        );
        if self.add_bos
            && let Some(bos) = self.bos_id
        {
            out_ids.push(bos);
        }
        self.encode_core(&scratch.prompt, out_ids, &mut scratch.bpe);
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
        let est_chars: usize = system_prompt.len()
            + tools_json.map_or(0, str::len)
            + turns.iter().map(|(_, t)| t.len() + 48).sum::<usize>()
            + 256;
        let mut scratch = EncodeScratch {
            prompt: String::with_capacity(est_chars),
            ..EncodeScratch::default()
        };
        let mut ids = Vec::with_capacity(est_chars / 3 + 8);
        self.encode_chat_turns_with_tools_into(
            system_prompt,
            tools_json,
            turns,
            enable_thinking,
            &mut ids,
            &mut scratch,
        );
        ids
    }

    /// Formats and encodes an OpenAI message list into `out_ids` with zero steady-state allocations.
    pub fn encode_openai_messages_into(
        &self,
        messages: &[ChatMessage],
        tools_json: Option<&str>,
        enable_thinking: bool,
        reasoning_effort: Option<&str>,
        out_ids: &mut Vec<u32>,
        scratch: &mut EncodeScratch,
    ) {
        out_ids.clear();
        scratch.prompt.clear();
        scratch.ordered_indices.clear();
        if messages.iter().any(|m| m.role == ChatRole::Tool) {
            scratch.call_id_refs.clear();
            scratch.pending_indices.clear();
            let mut unresolved = false;
            fn flush_pending(
                ordered: &mut Vec<usize>,
                pending: &mut Vec<(Option<usize>, usize)>,
                unresolved: &mut bool,
            ) {
                if !*unresolved {
                    pending.sort_by_key(|(pos, _)| pos.unwrap_or(usize::MAX));
                }
                for (_, idx) in pending.drain(..) {
                    ordered.push(idx);
                }
                *unresolved = false;
            }
            for (msg_idx, m) in messages.iter().enumerate() {
                if m.role == ChatRole::Tool {
                    let pos = m.tool_call_id.as_deref().and_then(|cid| {
                        scratch
                            .call_id_refs
                            .iter()
                            .position(|&(mi, ti)| messages[mi].tool_calls[ti].id == cid)
                    });
                    if pos.is_none() {
                        unresolved = true;
                    }
                    scratch.pending_indices.push((pos, msg_idx));
                } else {
                    flush_pending(
                        &mut scratch.ordered_indices,
                        &mut scratch.pending_indices,
                        &mut unresolved,
                    );
                    if m.role == ChatRole::Assistant {
                        scratch.call_id_refs.clear();
                        for (ti, tc) in m.tool_calls.iter().enumerate() {
                            if !tc.id.is_empty() {
                                scratch.call_id_refs.push((msg_idx, ti));
                            }
                        }
                    }
                    scratch.ordered_indices.push(msg_idx);
                }
            }
            flush_pending(
                &mut scratch.ordered_indices,
                &mut scratch.pending_indices,
                &mut unresolved,
            );
        } else {
            scratch.ordered_indices.extend(0..messages.len());
        }

        let effort = match reasoning_effort {
            Some(e @ ("xhigh" | "high" | "low" | "off")) => e,
            _ => {
                if enable_thinking {
                    "high"
                } else {
                    "off"
                }
            }
        };
        let has_tools = tools_json.is_some_and(|s| !s.trim().is_empty());

        if self.is_qwen4 && self.im_start_id.is_some() {
            scratch
                .prompt
                .push_str("<|im_start|>system\nReasoning effort is set to ");
            scratch.prompt.push_str(effort);
            scratch.prompt.push('.');
            if let Some(tools) = tools_json
                && has_tools
            {
                scratch.prompt.push_str("\n\n");
                push_qwen4_tools_block(&mut scratch.prompt, tools);
            }
            scratch.prompt.push_str("<|im_end|>\n");
            for &idx in &scratch.ordered_indices {
                let m = &messages[idx];
                match m.role {
                    ChatRole::System | ChatRole::Developer => {
                        scratch.prompt.push_str("<|im_start|>system\n");
                        scratch.prompt.push_str(&m.content);
                        scratch.prompt.push_str("<|im_end|>\n");
                    }
                    ChatRole::User => {
                        scratch.prompt.push_str("<|im_start|>user\n");
                        scratch.prompt.push_str(&m.content);
                        scratch.prompt.push_str("<|im_end|>\n");
                    }
                    ChatRole::Assistant => {
                        scratch.prompt.push_str("<|im_start|>assistant\n<think>");
                        if let Some(r) = m.reasoning.as_deref().map(str::trim)
                            && !r.is_empty()
                        {
                            scratch.prompt.push_str(r);
                        }
                        scratch.prompt.push_str("</think>");
                        scratch.prompt.push_str(&m.content);
                        if !m.tool_calls.is_empty() {
                            push_qwen4_tool_calls(&mut scratch.prompt, &m.tool_calls);
                        }
                        scratch.prompt.push_str("<|im_end|>\n");
                    }
                    ChatRole::Tool => {
                        scratch.prompt.push_str("<|im_start|>tool\n");
                        scratch.prompt.push_str(&m.content);
                        scratch.prompt.push_str("\n<|im_end|>\n");
                    }
                }
            }
            scratch.prompt.push_str("<|im_start|>assistant\n<think>");
            if effort == "off" {
                scratch.prompt.push_str("</think>");
            }
        } else if self.im_start_id.is_some() {
            let mut emitted_tools = false;
            for (pos, &idx) in scratch.ordered_indices.iter().enumerate() {
                let m = &messages[idx];
                match m.role {
                    ChatRole::System | ChatRole::Developer => {
                        scratch.prompt.push_str("<|im_start|>system\n");
                        scratch.prompt.push_str(&m.content);
                        if !emitted_tools
                            && pos == 0
                            && let Some(tools) = tools_json
                            && has_tools
                        {
                            emitted_tools = true;
                            push_chatml_json_tools(&mut scratch.prompt, tools);
                        }
                        scratch.prompt.push_str("<|im_end|>\n");
                    }
                    ChatRole::User => {
                        if !emitted_tools
                            && let Some(tools) = tools_json
                            && has_tools
                        {
                            emitted_tools = true;
                            scratch
                                .prompt
                                .push_str("<|im_start|>system\nYou are a helpful assistant.");
                            push_chatml_json_tools(&mut scratch.prompt, tools);
                            scratch.prompt.push_str("<|im_end|>\n");
                        }
                        scratch.prompt.push_str("<|im_start|>user\n");
                        scratch.prompt.push_str(&m.content);
                        scratch.prompt.push_str("<|im_end|>\n");
                    }
                    ChatRole::Assistant => {
                        scratch.prompt.push_str("<|im_start|>assistant\n");
                        if !m.content.is_empty() {
                            scratch.prompt.push_str(&m.content);
                        }
                        for tc in &m.tool_calls {
                            scratch.prompt.push_str("\n<tool_call>\n{\"name\":\"");
                            scratch.prompt.push_str(&tc.name);
                            scratch.prompt.push_str("\",\"arguments\":");
                            let args = tc.raw_arguments.trim();
                            scratch
                                .prompt
                                .push_str(if args.is_empty() { "{}" } else { args });
                            scratch.prompt.push_str("}\n</tool_call>");
                        }
                        scratch.prompt.push_str("<|im_end|>\n");
                    }
                    ChatRole::Tool => {
                        scratch
                            .prompt
                            .push_str("<|im_start|>user\n<tool_response>\n");
                        scratch.prompt.push_str(&m.content);
                        scratch.prompt.push_str("\n</tool_response><|im_end|>\n");
                    }
                }
            }
            if !emitted_tools
                && let Some(tools) = tools_json
                && has_tools
            {
                scratch
                    .prompt
                    .push_str("<|im_start|>system\nYou are a helpful assistant.");
                push_chatml_json_tools(&mut scratch.prompt, tools);
                scratch.prompt.push_str("<|im_end|>\n");
            }
            scratch.prompt.push_str("<|im_start|>assistant\n");
            if !enable_thinking
                && (self.is_minicpm5
                    || (self.think_start_id.is_some() && self.think_end_id.is_some()))
            {
                scratch.prompt.push_str("<think>\n\n</think>\n\n");
            }
        } else {
            scratch.sys_buf.clear();
            for &idx in &scratch.ordered_indices {
                let m = &messages[idx];
                if matches!(m.role, ChatRole::System | ChatRole::Developer) {
                    if !scratch.sys_buf.is_empty() {
                        scratch.sys_buf.push('\n');
                    }
                    scratch.sys_buf.push_str(&m.content);
                }
            }
            self.format_chat_turns_prompt(
                &scratch.sys_buf,
                tools_json,
                ChatTurnsSource::OpenAi(messages, &scratch.ordered_indices),
                enable_thinking,
                &mut scratch.prompt,
            );
        }

        if self.add_bos
            && let Some(bos) = self.bos_id
        {
            out_ids.push(bos);
        }
        self.encode_core(&scratch.prompt, out_ids, &mut scratch.bpe);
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
        let est_chars: usize = tools_json.map_or(0, str::len)
            + messages
                .iter()
                .map(|m| m.content.len() + m.reasoning.as_ref().map_or(0, String::len) + 48)
                .sum::<usize>()
            + 256;
        let mut scratch = EncodeScratch {
            prompt: String::with_capacity(est_chars),
            ..EncodeScratch::default()
        };
        let mut ids = Vec::with_capacity(est_chars / 3 + 8);
        self.encode_openai_messages_into(
            messages,
            tools_json,
            enable_thinking,
            reasoning_effort,
            &mut ids,
            &mut scratch,
        );
        ids
    }

    fn format_next_user_turn_delta(
        &self,
        last_kv_token: Option<u32>,
        user_text: &str,
        enable_thinking: bool,
        has_tools: bool,
        s: &mut String,
    ) {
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
                && (self.is_minicpm5
                    || (self.think_start_id.is_some() && self.think_end_id.is_some()))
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
    }

    /// Appends the incremental user-turn suffix into `out_ids` with zero steady-state allocations.
    pub fn encode_next_user_turn_delta_into(
        &self,
        last_kv_token: Option<u32>,
        user_text: &str,
        enable_thinking: bool,
        has_tools: bool,
        out_ids: &mut Vec<u32>,
        scratch: &mut EncodeScratch,
    ) {
        scratch.prompt.clear();
        out_ids.clear();
        self.format_next_user_turn_delta(
            last_kv_token,
            user_text,
            enable_thinking,
            has_tools,
            &mut scratch.prompt,
        );
        self.encode_core(&scratch.prompt, out_ids, &mut scratch.bpe);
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
        let mut scratch = EncodeScratch {
            prompt: String::with_capacity(user_text.len() + 128),
            ..EncodeScratch::default()
        };
        let mut ids = Vec::with_capacity(user_text.len() / 3 + 32);
        self.encode_next_user_turn_delta_into(
            last_kv_token,
            user_text,
            enable_thinking,
            has_tools,
            &mut ids,
            &mut scratch,
        );
        ids
    }

    fn format_tool_result_delta(
        &self,
        last_kv_token: Option<u32>,
        tool_name: &str,
        result_text: &str,
        enable_thinking: bool,
        s: &mut String,
    ) {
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
    }

    /// Encodes a tool result delta into `out_ids` with zero steady-state allocations.
    pub fn encode_tool_result_delta_into(
        &self,
        last_kv_token: Option<u32>,
        tool_name: &str,
        result_text: &str,
        enable_thinking: bool,
        out_ids: &mut Vec<u32>,
        scratch: &mut EncodeScratch,
    ) {
        scratch.prompt.clear();
        out_ids.clear();
        self.format_tool_result_delta(
            last_kv_token,
            tool_name,
            result_text,
            enable_thinking,
            &mut scratch.prompt,
        );
        if !scratch.prompt.is_empty() {
            self.encode_core(&scratch.prompt, out_ids, &mut scratch.bpe);
        }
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
        let est = tool_name.len() + result_text.len() + 144;
        let mut scratch = EncodeScratch {
            prompt: String::with_capacity(est),
            ..EncodeScratch::default()
        };
        let mut ids = Vec::with_capacity(est / 3 + 16);
        self.encode_tool_result_delta_into(
            last_kv_token,
            tool_name,
            result_text,
            enable_thinking,
            &mut ids,
            &mut scratch,
        );
        ids
    }

    /// Appends raw UTF-8 bytes decoded from `id` into `out` without intermediate allocation.
    pub fn decode_token_bytes_into(&self, id: u32, out: &mut Vec<u8>) {
        let Some(tok) = self.vocab_get(id) else {
            return;
        };
        if self.is_special_id(id) {
            return;
        }
        let raw = tok.as_bytes();
        if tok.is_ascii() {
            out.extend_from_slice(raw);
            return;
        }
        if raw == [0xC4, 0x8A] {
            out.push(b'\n');
            return;
        }
        if raw.starts_with(&[0xC4, 0xA0]) && tok[2..].is_ascii() {
            out.reserve(raw.len() - 1);
            out.push(b' ');
            out.extend_from_slice(&raw[2..]);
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

    #[inline(always)]
    fn try_push_ascii_token(tok: &str, out: &mut String) -> bool {
        if tok.is_ascii() {
            out.push_str(tok);
            return true;
        }
        let raw = tok.as_bytes();
        if raw.len() >= 2 && raw[0] == 0xC4 {
            if raw[1] == 0xA0 && tok[2..].is_ascii() {
                out.push(' ');
                out.push_str(&tok[2..]);
                return true;
            }
            if raw.len() == 2 && raw[1] == 0x8A {
                out.push('\n');
                return true;
            }
        }
        false
    }

    #[cold]
    #[inline(never)]
    fn decode_token_slow(&self, tok: &str, decoder: &mut Utf8StreamDecoder, out: &mut String) {
        let mut stack = [0u8; 64];
        if tok.len() <= stack.len() {
            let n = self.decode_tok_to_slice(tok, &mut stack);
            decoder.push_bytes_into(&stack[..n], out);
            return;
        }
        let mut written = 0usize;
        for ch in tok.chars() {
            let cp = ch as usize;
            if cp < CHAR_TO_BYTE_LEN && self.char_to_byte[cp] != CHAR_TO_BYTE_ABSENT {
                if written == stack.len() {
                    decoder.push_bytes_into(&stack[..written], out);
                    written = 0;
                }
                stack[written] = self.char_to_byte[cp] as u8;
                written += 1;
            } else {
                let mut buf = [0u8; 4];
                let enc = ch.encode_utf8(&mut buf).as_bytes();
                if written + enc.len() > stack.len() {
                    decoder.push_bytes_into(&stack[..written], out);
                    written = 0;
                }
                stack[written..written + enc.len()].copy_from_slice(enc);
                written += enc.len();
            }
        }
        if written > 0 {
            decoder.push_bytes_into(&stack[..written], out);
        }
    }

    #[inline]
    fn decode_tok_to_slice(&self, tok: &str, out: &mut [u8]) -> usize {
        let raw = tok.as_bytes();
        if tok.is_ascii() {
            let n = raw.len().min(out.len());
            out[..n].copy_from_slice(&raw[..n]);
            return n;
        }
        if raw == [0xC4, 0x8A] {
            out[0] = b'\n';
            return 1;
        }
        if raw.starts_with(&[0xC4, 0xA0]) && tok[2..].is_ascii() {
            out[0] = b' ';
            let tail = &raw[2..];
            let n = tail.len().min(out.len() - 1);
            out[1..1 + n].copy_from_slice(&tail[..n]);
            return 1 + n;
        }
        let mut written = 0usize;
        for ch in tok.chars() {
            let cp = ch as usize;
            if cp < CHAR_TO_BYTE_LEN && self.char_to_byte[cp] != CHAR_TO_BYTE_ABSENT {
                if written >= out.len() {
                    break;
                }
                out[written] = self.char_to_byte[cp] as u8;
                written += 1;
            } else {
                let mut buf = [0u8; 4];
                let enc = ch.encode_utf8(&mut buf).as_bytes();
                let n = enc.len().min(out.len() - written);
                out[written..written + n].copy_from_slice(&enc[..n]);
                written += n;
                if written >= out.len() {
                    break;
                }
            }
        }
        written
    }

    /// Writes raw UTF-8 bytes decoded from `id` directly into caller-owned slice `out`
    /// with zero heap allocations, returning the number of bytes written (truncated to `out.len()`).
    pub fn decode_token_bytes_to_slice(&self, id: u32, out: &mut [u8]) -> usize {
        if out.is_empty() || self.is_special_id(id) {
            return 0;
        }
        let Some(tok) = self.vocab_get(id) else {
            return 0;
        };
        self.decode_tok_to_slice(tok, out)
    }

    /// Decodes a single token ID directly into `out` via `decoder` using stack storage only
    /// (zero heap allocations for any token length when `out` has sufficient capacity).
    #[inline]
    pub fn decode_token_into(&self, id: u32, decoder: &mut Utf8StreamDecoder, out: &mut String) {
        if self.is_special_id(id) {
            return;
        }
        let Some(tok) = self.vocab_get(id) else {
            return;
        };
        if decoder.pending_len == 0 && Self::try_push_ascii_token(tok, out) {
            return;
        }
        self.decode_token_slow(tok, decoder, out);
    }

    /// Decodes a sequence of token IDs into `out` using caller-owned `byte_scratch` and `decoder`.
    pub fn decode_tokens_into(
        &self,
        ids: &[u32],
        byte_scratch: &mut Vec<u8>,
        decoder: &mut Utf8StreamDecoder,
        out: &mut String,
    ) {
        byte_scratch.clear();
        for &id in ids {
            self.decode_token_into(id, decoder, out);
        }
    }

    /// Decodes a single token ID to raw UTF-8 bytes.
    pub fn decode_token_bytes(&self, id: u32) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(16);
        self.decode_token_bytes_into(id, &mut bytes);
        bytes
    }

    pub fn token_str_raw(&self, id: u32) -> &str {
        self.vocab_get(id).unwrap_or("")
    }
}

/// Buffers incomplete trailing UTF-8 byte sequences across streamed tokens using inline stack storage
/// (zero heap allocations).
#[derive(Default)]
pub struct Utf8StreamDecoder {
    pending: [u8; 4],
    pending_len: u8,
}

impl Utf8StreamDecoder {
    /// Decodes `bytes` into `out` (appending), buffering any incomplete trailing UTF-8 sequence.
    pub fn push_bytes_into(&mut self, bytes: &[u8], out: &mut String) {
        if self.pending_len == 0 && bytes.is_ascii() {
            if let Ok(valid) = core::str::from_utf8(bytes) {
                out.push_str(valid);
            }
            return;
        }
        let mut rem = bytes;
        while self.pending_len > 0 {
            let plen = self.pending_len as usize;
            if !rem.is_empty() && plen < 4 {
                let need = (4 - plen).min(rem.len());
                self.pending[plen..plen + need].copy_from_slice(&rem[..need]);
                self.pending_len = (plen + need) as u8;
                rem = &rem[need..];
            }
            let total = self.pending_len as usize;
            let mut cur = 0usize;
            loop {
                let slice = &self.pending[cur..total];
                if slice.is_empty() {
                    self.pending_len = 0;
                    break;
                }
                match core::str::from_utf8(slice) {
                    Ok(valid) => {
                        out.push_str(valid);
                        self.pending_len = 0;
                        break;
                    }
                    Err(e) => {
                        let valid_len = e.valid_up_to();
                        if valid_len > 0 {
                            if let Ok(s) = core::str::from_utf8(&slice[..valid_len]) {
                                out.push_str(s);
                            }
                            cur += valid_len;
                        }
                        if let Some(err_len) = e.error_len() {
                            out.push('\u{FFFD}');
                            cur += err_len;
                        } else {
                            let left = total - cur;
                            self.pending.copy_within(cur..total, 0);
                            self.pending_len = left as u8;
                            if rem.is_empty() {
                                return;
                            }
                            break;
                        }
                    }
                }
            }
            if rem.is_empty() {
                return;
            }
        }

        while !rem.is_empty() {
            match core::str::from_utf8(rem) {
                Ok(valid) => {
                    out.push_str(valid);
                    break;
                }
                Err(e) => {
                    let valid_len = e.valid_up_to();
                    if valid_len > 0 {
                        if let Ok(s) = core::str::from_utf8(&rem[..valid_len]) {
                            out.push_str(s);
                        }
                        rem = &rem[valid_len..];
                    }
                    if let Some(err_len) = e.error_len() {
                        out.push('\u{FFFD}');
                        rem = &rem[err_len..];
                    } else {
                        let n = rem.len().min(4);
                        self.pending[..n].copy_from_slice(&rem[..n]);
                        self.pending_len = n as u8;
                        break;
                    }
                }
            }
        }
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        let mut out = String::with_capacity(bytes.len());
        self.push_bytes_into(bytes, &mut out);
        out
    }

    pub fn clear(&mut self) {
        self.pending_len = 0;
    }
}
