//! OpenAI-compatible Chat Completions wire parser, JSON value reader, tool-call extractor,
//! and SSE chunk formatter for bare-metal CranOS (`POST /v1/chat/completions`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_llm::{ChatMessage, ChatRole, ChatToolCall};

use crate::tools::json_escape;

/// How the request wants tool calling handled.
#[derive(Clone, Debug)]
pub enum ToolMode {
    None,
    /// Built-in CranOS hardware/search tools (`"tools": true`).
    Builtin,
    /// Client-supplied OpenAI function declarations (`"tools": [...]`).
    External { tools_json: String, forced_name: Option<String> },
}

/// Parsed OpenAI `/v1/chat/completions` request.
#[derive(Clone, Debug)]
pub struct OpenAiChatRequest {
    pub messages: Vec<ChatMessage>,
    pub tool_mode: ToolMode,
    pub stream: bool,
    pub include_usage: bool,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub greedy: Option<bool>,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub clear: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
}

/// Extracted assistant function call in OpenAI wire format.
#[derive(Clone, Debug)]
pub struct EmittedToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

/// Compact recursive JSON DOM (`#![no_std]`, zero external dependencies).
#[derive(Clone, Debug)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(f64, String),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    pub fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Obj(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonVal::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Num(n, _) => Some(*n),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            JsonVal::Num(_, raw) => raw.parse::<u64>().ok(),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_obj(&self) -> Option<&[(String, JsonVal)]> {
        match self {
            JsonVal::Obj(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn to_compact_json(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            JsonVal::Null => out.push_str("null"),
            JsonVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonVal::Num(_, raw) => out.push_str(raw),
            JsonVal::Str(s) => {
                out.push('"');
                out.push_str(&json_escape_strict(s));
                out.push('"');
            }
            JsonVal::Arr(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            JsonVal::Obj(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push('"');
                    out.push_str(&json_escape_strict(k));
                    out.push_str("\":");
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

/// Strict RFC 8259 JSON string escaper (escapes all control chars `< 0x20`).
pub fn json_escape_strict(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\n' | b'\r' | b'\t' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self, depth: usize) -> Option<JsonVal> {
        if depth > 48 {
            return None;
        }
        self.skip_ws();
        match self.peek()? {
            b'"' => self.parse_str().map(JsonVal::Str),
            b'{' => self.parse_obj(depth + 1),
            b'[' => self.parse_arr(depth + 1),
            b't' => self.consume_lit(b"true").then_some(JsonVal::Bool(true)),
            b'f' => self.consume_lit(b"false").then_some(JsonVal::Bool(false)),
            b'n' => self.consume_lit(b"null").then_some(JsonVal::Null),
            b'-' | b'0'..=b'9' => self.parse_num(),
            _ => None,
        }
    }

    fn consume_lit(&mut self, lit: &[u8]) -> bool {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            true
        } else {
            false
        }
    }

    fn parse_hex4(&mut self) -> Option<u16> {
        if self.pos + 4 > self.bytes.len() {
            return None;
        }
        let s = core::str::from_utf8(&self.bytes[self.pos..self.pos + 4]).ok()?;
        let v = u16::from_str_radix(s, 16).ok()?;
        self.pos += 4;
        Some(v)
    }

    fn parse_str(&mut self) -> Option<String> {
        if self.peek() != Some(b'"') {
            return None;
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Some(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos)?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0C'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let u1 = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&u1)
                            && self.bytes.get(self.pos..self.pos + 2) == Some(b"\\u")
                        {
                            self.pos += 2;
                            let u2 = self.parse_hex4()?;
                            if (0xDC00..=0xDFFF).contains(&u2) {
                                let cp = 0x10000
                                    + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                                out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                            } else {
                                out.push('\u{FFFD}');
                            }
                        } else {
                            out.push(char::from_u32(u1 as u32).unwrap_or('\u{FFFD}'));
                        }
                    }
                    other => out.push(other as char),
                }
                continue;
            }
            let start = self.pos;
            while self.pos < self.bytes.len()
                && self.bytes[self.pos] != b'"'
                && self.bytes[self.pos] != b'\\'
            {
                self.pos += 1;
            }
            let chunk = core::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
            out.push_str(chunk);
        }
        None
    }

    fn parse_num(&mut self) -> Option<JsonVal> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let raw = core::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
        let n = raw.parse::<f64>().ok()?;
        Some(JsonVal::Num(n, String::from(raw)))
    }

    fn parse_arr(&mut self, depth: usize) -> Option<JsonVal> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Some(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val(depth)?);
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    return Some(JsonVal::Arr(items));
                }
                _ => return None,
            }
        }
    }

    fn parse_obj(&mut self, depth: usize) -> Option<JsonVal> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Some(JsonVal::Obj(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return None;
            }
            self.pos += 1;
            let val = self.parse_val(depth)?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    return Some(JsonVal::Obj(entries));
                }
                _ => return None,
            }
        }
    }
}

/// Parses a JSON value from `input`.
pub fn parse_json(input: &str) -> Option<JsonVal> {
    let mut p = JsonParser::new(input);
    let v = p.parse_val(0)?;
    p.skip_ws();
    Some(v)
}

fn render_content_val(v: Option<&JsonVal>) -> String {
    match v {
        None | Some(JsonVal::Null) => String::new(),
        Some(JsonVal::Str(s)) => s.clone(),
        Some(JsonVal::Arr(parts)) => {
            let mut out = String::new();
            for part in parts {
                if let Some(s) = part.as_str() {
                    out.push_str(s);
                } else if let Some(ty) = part.get("type").and_then(JsonVal::as_str)
                    && ty == "text"
                    && let Some(t) = part.get("text").and_then(JsonVal::as_str)
                {
                    out.push_str(t);
                }
            }
            out
        }
        Some(other) => other.to_compact_json(),
    }
}

fn json_obj_to_params(v: &JsonVal) -> Vec<(String, String)> {
    let mut out = Vec::new();
    if let Some(entries) = v.as_obj() {
        for (k, val) in entries {
            let rendered = match val {
                JsonVal::Str(s) => s.clone(),
                other => other.to_compact_json(),
            };
            out.push((k.clone(), rendered));
        }
    }
    out
}

/// Parses an OpenAI `POST /v1/chat/completions` JSON request body.
pub fn parse_chat_request(body: &str) -> Result<OpenAiChatRequest, &'static str> {
    let root = parse_json(body).ok_or("invalid JSON body")?;
    let msgs_val = root
        .get("messages")
        .and_then(JsonVal::as_arr)
        .ok_or("missing messages array")?;
    if msgs_val.is_empty() {
        return Err("messages array is empty");
    }

    let mut messages = Vec::with_capacity(msgs_val.len());
    for mv in msgs_val {
        let role_s = mv.get("role").and_then(JsonVal::as_str).unwrap_or("user");
        let role = match role_s {
            "system" => ChatRole::System,
            "developer" => ChatRole::Developer,
            "assistant" => ChatRole::Assistant,
            "tool" => ChatRole::Tool,
            _ => ChatRole::User,
        };
        let content = render_content_val(mv.get("content"));
        let reasoning = mv
            .get("reasoning_content")
            .or_else(|| mv.get("reasoning"))
            .map(|v| render_content_val(Some(v)))
            .filter(|s| !s.is_empty());
        let mut tool_calls = Vec::new();
        if let Some(arr) = mv.get("tool_calls").and_then(JsonVal::as_arr) {
            for tcv in arr {
                let id = tcv
                    .get("id")
                    .and_then(JsonVal::as_str)
                    .map(String::from)
                    .unwrap_or_default();
                let fn_v = tcv.get("function").unwrap_or(tcv);
                let name = fn_v
                    .get("name")
                    .and_then(JsonVal::as_str)
                    .map(String::from)
                    .unwrap_or_default();
                let (params, raw_arguments) = match fn_v.get("arguments") {
                    Some(JsonVal::Str(s)) => {
                        let parsed = parse_json(s)
                            .map(|jv| json_obj_to_params(&jv))
                            .unwrap_or_default();
                        let raw = if s.trim().is_empty() {
                            String::from("{}")
                        } else {
                            s.clone()
                        };
                        (parsed, raw)
                    }
                    Some(obj @ JsonVal::Obj(_)) => (json_obj_to_params(obj), obj.to_compact_json()),
                    _ => (Vec::new(), String::from("{}")),
                };
                if !name.is_empty() {
                    tool_calls.push(ChatToolCall {
                        id,
                        name,
                        params,
                        raw_arguments,
                    });
                }
            }
        }
        let tool_call_id = mv
            .get("tool_call_id")
            .and_then(JsonVal::as_str)
            .map(String::from);
        messages.push(ChatMessage {
            role,
            content,
            reasoning,
            tool_calls,
            tool_call_id,
        });
    }

    let tool_choice_none = root
        .get("tool_choice")
        .and_then(JsonVal::as_str)
        .is_some_and(|s| s == "none");
    let forced_name = root.get("tool_choice").and_then(|tc| {
        tc.get("function")
            .and_then(|f| f.get("name"))
            .or_else(|| tc.get("name"))
            .and_then(JsonVal::as_str)
            .map(String::from)
    });
    let tool_mode = if tool_choice_none {
        ToolMode::None
    } else {
        match root.get("tools") {
            Some(JsonVal::Bool(true)) => ToolMode::Builtin,
            Some(arr @ JsonVal::Arr(items)) if !items.is_empty() => ToolMode::External {
                tools_json: arr.to_compact_json(),
                forced_name,
            },
            _ => ToolMode::None,
        }
    };

    let stream = root.get("stream").and_then(JsonVal::as_bool).unwrap_or(false);
    let include_usage = root
        .get("stream_options")
        .and_then(|so| so.get("include_usage"))
        .and_then(JsonVal::as_bool)
        .unwrap_or(false);
    let max_tokens = root
        .get("max_completion_tokens")
        .or_else(|| root.get("max_tokens"))
        .and_then(JsonVal::as_u64)
        .map(|v| v as usize)
        .filter(|&n| n > 0);
    let temperature = root
        .get("temperature")
        .and_then(JsonVal::as_f64)
        .map(|v| v as f32);
    let top_p = root.get("top_p").and_then(JsonVal::as_f64).map(|v| v as f32);
    let greedy = root.get("greedy").and_then(JsonVal::as_bool);
    let seed = root.get("seed").and_then(JsonVal::as_u64);
    let clear = root.get("clear").and_then(JsonVal::as_bool).unwrap_or(false);
    let enable_thinking = root
        .get("enable_thinking")
        .or_else(|| {
            root.get("chat_template_kwargs")
                .and_then(|k| k.get("enable_thinking"))
        })
        .and_then(JsonVal::as_bool);
    let reasoning_effort = root
        .get("reasoning_effort")
        .and_then(JsonVal::as_str)
        .map(String::from);

    let mut stop = Vec::new();
    match root.get("stop") {
        Some(JsonVal::Str(s)) if !s.is_empty() => stop.push(s.clone()),
        Some(JsonVal::Arr(arr)) => {
            for sv in arr.iter().take(8) {
                if let Some(s) = sv.as_str()
                    && !s.is_empty()
                {
                    stop.push(String::from(s));
                }
            }
        }
        _ => {}
    }

    Ok(OpenAiChatRequest {
        messages,
        tool_mode,
        stream,
        include_usage,
        max_tokens,
        temperature,
        top_p,
        greedy,
        seed,
        stop,
        clear,
        enable_thinking,
        reasoning_effort,
    })
}

/// Parses a single `<tool_call>` inner body in either Qwen4 XML format
/// (`<function=name><parameter=k>v</parameter></function>`) or Qwen3 JSON format
/// (`{"name":"...","arguments":{...}}`).
pub fn parse_single_tool_call_body(body: &str) -> Option<(String, String)> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(fpos) = trimmed.find("<function=") {
        let after = &trimmed[fpos + 10..];
        let gt = after.find('>')?;
        let name = after[..gt].trim();
        if name.is_empty() {
            return None;
        }
        let end = after.find("</function>").unwrap_or(after.len());
        let mut cursor = &after[gt + 1..end];
        let mut json = String::from("{");
        let mut first = true;
        while let Some(ppos) = cursor.find("<parameter=") {
            let pafter = &cursor[ppos + 11..];
            let Some(pgt) = pafter.find('>') else {
                break;
            };
            let pkey = pafter[..pgt].trim();
            let val_area = &pafter[pgt + 1..];
            let (raw_val, rest) = if let Some(pend) = val_area.find("</parameter>") {
                (&val_area[..pend], &val_area[pend + 12..])
            } else {
                (val_area, "")
            };
            // Qwen4 template wraps values with one leading and one trailing newline.
            let val = raw_val
                .strip_prefix('\n')
                .unwrap_or(raw_val);
            let val = val.strip_suffix('\n').unwrap_or(val);
            if !first {
                json.push(',');
            }
            first = false;
            json.push('"');
            json.push_str(&json_escape_strict(pkey));
            json.push_str("\":");
            let vt = val.trim();
            let is_typed_json = (vt == "true" || vt == "false" || vt == "null")
                || ((vt.starts_with('{') && vt.ends_with('}'))
                    || (vt.starts_with('[') && vt.ends_with(']')))
                    && parse_json(vt).is_some()
                || (!vt.is_empty()
                    && (vt.starts_with('-') || vt.as_bytes()[0].is_ascii_digit())
                    && !(vt.len() > 1 && vt.starts_with('0') && vt.as_bytes()[1].is_ascii_digit())
                    && vt.parse::<f64>().is_ok());
            if is_typed_json {
                json.push_str(vt);
            } else {
                json.push('"');
                json.push_str(&json_escape_strict(val));
                json.push('"');
            }
            cursor = rest;
        }
        json.push('}');
        return Some((String::from(name), json));
    }

    if trimmed.starts_with('{')
        && let Some(jv) = parse_json(trimmed)
        && let Some(name) = jv.get("name").and_then(JsonVal::as_str)
    {
        let args = match jv.get("arguments") {
            Some(JsonVal::Str(s)) => s.clone(),
            Some(other) => other.to_compact_json(),
            None => String::from("{}"),
        };
        return Some((String::from(name), args));
    }
    None
}

/// Extracts any inline `<tool_call>...</tool_call>` blocks from raw generated text.
pub fn extract_inline_tool_calls(
    text: &str,
    id_prefix: u64,
    start_idx: usize,
) -> (String, Vec<EmittedToolCall>) {
    let mut visible = String::with_capacity(text.len());
    let mut calls = Vec::new();
    let mut rest = text;
    let mut idx = start_idx;
    while let Some(open) = rest.find("<tool_call>") {
        visible.push_str(&rest[..open]);
        let after = &rest[open + 11..];
        let Some(close) = after.find("</tool_call>") else {
            visible.push_str(&rest[open..]);
            rest = "";
            break;
        };
        let inner = &after[..close];
        if let Some((name, arguments_json)) = parse_single_tool_call_body(inner) {
            calls.push(EmittedToolCall {
                id: format!("call_{}_{}", id_prefix, idx),
                name,
                arguments_json,
            });
            idx += 1;
        }
        rest = &after[close + 12..];
    }
    visible.push_str(rest);
    (visible, calls)
}

fn format_tool_calls_array(calls: &[EmittedToolCall]) -> String {
    let mut out = String::from("[");
    for (i, tc) in calls.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
            json_escape_strict(&tc.id),
            json_escape_strict(&tc.name),
            json_escape_strict(&tc.arguments_json),
        ));
    }
    out.push(']');
    out
}

/// Usage metadata for OpenAI Chat Completions responses and SSE streams.
#[derive(Clone, Copy, Default)]
pub struct UsageStats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
}

fn format_usage_json(u: UsageStats) -> String {
    format!(
        "{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}",
        u.prompt_tokens,
        u.completion_tokens,
        u.prompt_tokens + u.completion_tokens,
        u.cached_tokens,
    )
}

/// Formats a complete non-streaming `chat.completion` JSON response.
pub fn format_completion_json(
    req_id: &str,
    created: u64,
    model: &str,
    content: &str,
    tool_calls: &[EmittedToolCall],
    finish_reason: &str,
    usage: UsageStats,
) -> String {
    let content_field = if content.is_empty() && !tool_calls.is_empty() {
        String::from("null")
    } else {
        format!("\"{}\"", json_escape_strict(content))
    };
    let tc_field = if tool_calls.is_empty() {
        String::new()
    } else {
        format!(",\"tool_calls\":{}", format_tool_calls_array(tool_calls))
    };
    format!(
        "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}{}}},\"finish_reason\":\"{}\"}}],\"usage\":{}}}\n",
        json_escape(req_id),
        created,
        json_escape_strict(model),
        content_field,
        tc_field,
        finish_reason,
        format_usage_json(usage),
    )
}

/// Formats the initial SSE chunk announcing `delta.role = "assistant"`.
pub fn format_sse_role_chunk(req_id: &str, created: u64, model: &str) -> String {
    format!(
        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}\n\n",
        json_escape(req_id),
        created,
        json_escape_strict(model),
    )
}

/// Formats one incremental SSE `delta.content` chunk.
pub fn format_sse_content_chunk(req_id: &str, created: u64, model: &str, text: &str) -> String {
    format!(
        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
        json_escape(req_id),
        created,
        json_escape_strict(model),
        json_escape_strict(text),
    )
}

/// Formats one SSE `delta.tool_calls` chunk for index `tc_index`.
pub fn format_sse_tool_call_chunk(
    req_id: &str,
    created: u64,
    model: &str,
    tc_index: usize,
    tc: &EmittedToolCall,
) -> String {
    format!(
        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{},\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}]}},\"finish_reason\":null}}]}}\n\n",
        json_escape(req_id),
        created,
        json_escape_strict(model),
        tc_index,
        json_escape_strict(&tc.id),
        json_escape_strict(&tc.name),
        json_escape_strict(&tc.arguments_json),
    )
}

/// Formats the terminal SSE chunk (`finish_reason`), optional `usage` chunk, and `[DONE]`.
pub fn format_sse_done(
    req_id: &str,
    created: u64,
    model: &str,
    finish_reason: &str,
    usage: Option<UsageStats>,
) -> String {
    let mut out = format!(
        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}]}}\n\n",
        json_escape(req_id),
        created,
        json_escape_strict(model),
        finish_reason,
    );
    if let Some(u) = usage {
        out.push_str(&format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[],\"usage\":{}}}\n\n",
            json_escape(req_id),
            created,
            json_escape_strict(model),
            format_usage_json(u),
        ));
    }
    out.push_str("data: [DONE]\n\n");
    out
}

/// Converts CMOS RTC UTC fields into a Unix epoch timestamp (seconds since 1970-01-01).
pub fn rtc_to_unix_secs(year: u16, month: u8, day: u8, hour: u8, min: u8, sec: u8) -> u64 {
    let y = year as i64 - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = month as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + (day as u64).saturating_sub(1);
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe as i64 - 719468;
    if days < 0 {
        return 0;
    }
    (days as u64) * 86400 + (hour as u64) * 3600 + (min as u64) * 60 + (sec as u64)
}
