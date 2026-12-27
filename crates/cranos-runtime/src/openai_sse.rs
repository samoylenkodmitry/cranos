#![forbid(unsafe_code)]
//! Zero-allocation OpenAI Chat Completions SSE chunk, completion JSON, and desktop state JSON
//! encoders with RFC 8259 strict and CranOS-loose bulk-chunked JSON string escaping.

use alloc::string::String;

/// Usage statistics emitted in OpenAI Chat Completions JSON responses and SSE usage chunks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SseUsage {
    /// Prompt tokens processed for this request.
    pub prompt_tokens: usize,
    /// Prompt tokens served from KV prefix cache.
    pub cached_tokens: usize,
    /// Completion tokens generated for this request.
    pub completion_tokens: usize,
}

/// Borrowed assistant tool call view for zero-allocation OpenAI wire formatting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SseToolCall<'a> {
    /// Tool call identifier (e.g. `"call_1_0"`).
    pub id: &'a str,
    /// Invoked function name.
    pub name: &'a str,
    /// Compact JSON argument payload string.
    pub arguments_json: &'a str,
}

/// Appends decimal ASCII representation of `val` directly into `out` with zero heap allocations.
#[inline]
pub fn push_u64_dec(out: &mut String, mut val: u64) {
    if val == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    while val > 0 {
        i -= 1;
        buf[i] = b'0' + (val % 10) as u8;
        val /= 10;
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

/// Appends signed decimal ASCII representation of `val` directly into `out` with zero heap
/// allocations.
#[inline]
pub fn push_i32_dec(out: &mut String, val: i32) {
    if val < 0 {
        out.push('-');
        push_u64_dec(out, val.unsigned_abs() as u64);
    } else {
        push_u64_dec(out, val as u64);
    }
}

/// Appends `s` with strict RFC 8259 JSON string escaping directly into `out` in contiguous
/// safe-span chunks (escapes all control characters `< 0x20` as `\b`, `\f`, `\n`, `\r`, `\t`, or
/// `\u00xx` using a 6-byte stack buffer; zero temporary heap allocations).
pub fn push_json_escape_strict(out: &mut String, s: &str) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let esc: Option<&str> = match b {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            0x08 => Some("\\b"),
            0x0C => Some("\\f"),
            0..=0x1F => {
                if start < i {
                    out.push_str(&s[start..i]);
                }
                let seq = [
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(b >> 4) as usize],
                    HEX[(b & 0x0F) as usize],
                ];
                if let Ok(hex_str) = core::str::from_utf8(&seq) {
                    out.push_str(hex_str);
                }
                start = i + 1;
                i += 1;
                continue;
            }
            _ => None,
        };
        if let Some(rep) = esc {
            if start < i {
                out.push_str(&s[start..i]);
            }
            out.push_str(rep);
            start = i + 1;
        }
        i += 1;
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

/// Appends `s` with CranOS-loose JSON string escaping (`0..=0x1F` mapped to `' '`, matching
/// `tools::json_escape` byte-for-byte) directly into `out` with zero temporary heap allocations.
pub fn push_json_escape_loose(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let esc = match b {
            b'"' => Some("\\\""),
            b'\\' => Some("\\\\"),
            b'\n' => Some("\\n"),
            b'\r' => Some("\\r"),
            b'\t' => Some("\\t"),
            0..=0x1F => Some(" "),
            _ => None,
        };
        if let Some(rep) = esc {
            if start < i {
                out.push_str(&s[start..i]);
            }
            out.push_str(rep);
            start = i + 1;
        }
        i += 1;
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

#[inline]
fn write_sse_prefix(out: &mut String, req_id: &str, created: u64, model: &str) {
    out.push_str("data: {\"id\":\"");
    push_json_escape_loose(out, req_id);
    out.push_str("\",\"object\":\"chat.completion.chunk\",\"created\":");
    push_u64_dec(out, created);
    out.push_str(",\"model\":\"");
    push_json_escape_strict(out, model);
    out.push_str("\",");
}

/// Appends an OpenAI `usage` JSON object directly into `out` with zero heap allocations.
pub fn write_usage_json_into(out: &mut String, u: SseUsage) {
    out.push_str("{\"prompt_tokens\":");
    push_u64_dec(out, u.prompt_tokens as u64);
    out.push_str(",\"completion_tokens\":");
    push_u64_dec(out, u.completion_tokens as u64);
    out.push_str(",\"total_tokens\":");
    push_u64_dec(out, (u.prompt_tokens + u.completion_tokens) as u64);
    out.push_str(",\"prompt_tokens_details\":{\"cached_tokens\":");
    push_u64_dec(out, u.cached_tokens as u64);
    out.push_str("}}");
}

/// Appends the initial SSE chunk announcing `delta.role = "assistant"` directly into `out`.
pub fn write_sse_role_chunk_into(out: &mut String, req_id: &str, created: u64, model: &str) {
    out.reserve(168 + req_id.len() + model.len());
    write_sse_prefix(out, req_id, created, model);
    out.push_str(
        "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n",
    );
}

/// Appends one incremental SSE `delta.content` chunk directly into `out` with zero intermediate
/// allocations.
pub fn write_sse_content_chunk_into(
    out: &mut String,
    req_id: &str,
    created: u64,
    model: &str,
    text: &str,
) {
    out.reserve(152 + req_id.len() + model.len() + text.len());
    write_sse_prefix(out, req_id, created, model);
    out.push_str("\"choices\":[{\"index\":0,\"delta\":{\"content\":\"");
    push_json_escape_strict(out, text);
    out.push_str("\"},\"finish_reason\":null}]}\n\n");
}

/// Appends one SSE `delta.tool_calls` chunk for `tc_index` directly into `out`.
pub fn write_sse_tool_call_chunk_into(
    out: &mut String,
    req_id: &str,
    created: u64,
    model: &str,
    tc_index: usize,
    tc: SseToolCall<'_>,
) {
    out.reserve(
        220 + req_id.len() + model.len() + tc.id.len() + tc.name.len() + tc.arguments_json.len(),
    );
    write_sse_prefix(out, req_id, created, model);
    out.push_str("\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":");
    push_u64_dec(out, tc_index as u64);
    out.push_str(",\"id\":\"");
    push_json_escape_strict(out, tc.id);
    out.push_str("\",\"type\":\"function\",\"function\":{\"name\":\"");
    push_json_escape_strict(out, tc.name);
    out.push_str("\",\"arguments\":\"");
    push_json_escape_strict(out, tc.arguments_json);
    out.push_str("\"}}]},\"finish_reason\":null}]}\n\n");
}

/// Appends the terminal SSE chunk (`finish_reason`), optional `usage` chunk, and `[DONE]` directly
/// into `out`.
pub fn write_sse_done_into(
    out: &mut String,
    req_id: &str,
    created: u64,
    model: &str,
    finish_reason: &str,
    usage: Option<SseUsage>,
) {
    let extra = if usage.is_some() {
        260 + req_id.len() + model.len()
    } else {
        0
    };
    out.reserve(160 + req_id.len() + model.len() + finish_reason.len() + extra);
    write_sse_prefix(out, req_id, created, model);
    out.push_str("\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"");
    out.push_str(finish_reason);
    out.push_str("\"}]}\n\n");
    if let Some(u) = usage {
        write_sse_prefix(out, req_id, created, model);
        out.push_str("\"choices\":[],\"usage\":");
        write_usage_json_into(out, u);
        out.push_str("}\n\n");
    }
    out.push_str("data: [DONE]\n\n");
}

/// Appends a complete non-streaming `chat.completion` JSON response directly into `out` with zero
/// intermediate allocations.
#[expect(
    clippy::too_many_arguments,
    reason = "public OpenAI completion serializer preserves flat wire fields"
)]
pub fn write_completion_json_into(
    out: &mut String,
    req_id: &str,
    created: u64,
    model: &str,
    content: &str,
    tool_calls: &[SseToolCall<'_>],
    finish_reason: &str,
    usage: SseUsage,
    token_ids: Option<&[u32]>,
) {
    let tc_bytes: usize = tool_calls
        .iter()
        .map(|tc| 64 + tc.id.len() + tc.name.len() + tc.arguments_json.len())
        .sum();
    let tok_bytes = token_ids.map_or(0, |t| 16 + t.len() * 7);
    out.reserve(280 + req_id.len() + model.len() + content.len() + tc_bytes + tok_bytes);

    out.push_str("{\"id\":\"");
    push_json_escape_loose(out, req_id);
    out.push_str("\",\"object\":\"chat.completion\",\"created\":");
    push_u64_dec(out, created);
    out.push_str(",\"model\":\"");
    push_json_escape_strict(out, model);
    out.push_str("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    if content.is_empty() && !tool_calls.is_empty() {
        out.push_str("null");
    } else {
        out.push('"');
        push_json_escape_strict(out, content);
        out.push('"');
    }
    if !tool_calls.is_empty() {
        out.push_str(",\"tool_calls\":[");
        for (i, tc) in tool_calls.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"id\":\"");
            push_json_escape_strict(out, tc.id);
            out.push_str("\",\"type\":\"function\",\"function\":{\"name\":\"");
            push_json_escape_strict(out, tc.name);
            out.push_str("\",\"arguments\":\"");
            push_json_escape_strict(out, tc.arguments_json);
            out.push_str("\"}}");
        }
        out.push(']');
    }
    out.push_str("},\"finish_reason\":\"");
    out.push_str(finish_reason);
    out.push('"');
    if let Some(tokens) = token_ids {
        out.push_str(",\"token_ids\":[");
        for (i, &tok) in tokens.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            push_u64_dec(out, tok as u64);
        }
        out.push(']');
    }
    out.push_str("}],\"usage\":");
    write_usage_json_into(out, usage);
    out.push_str("}\n");
}

/// Appends one `/desktop` JSON window object directly into `out` with zero intermediate
/// allocations.
#[expect(
    clippy::too_many_arguments,
    reason = "public /desktop JSON serializer preserves flat window geometry fields"
)]
pub fn write_desktop_window_json_into(
    out: &mut String,
    app_lower: &str,
    ws_1based: u8,
    open: bool,
    minimized: bool,
    maximized: bool,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
) {
    out.reserve(112 + app_lower.len());
    out.push_str("{\"app\":\"");
    out.push_str(app_lower);
    out.push_str("\",\"ws\":");
    push_u64_dec(out, ws_1based as u64);
    out.push_str(",\"open\":");
    out.push_str(if open { "true" } else { "false" });
    out.push_str(",\"minimized\":");
    out.push_str(if minimized { "true" } else { "false" });
    out.push_str(",\"maximized\":");
    out.push_str(if maximized { "true" } else { "false" });
    out.push_str(",\"x\":");
    push_i32_dec(out, x);
    out.push_str(",\"y\":");
    push_i32_dec(out, y);
    out.push_str(",\"w\":");
    push_i32_dec(out, w);
    out.push_str(",\"h\":");
    push_i32_dec(out, h);
    out.push('}');
}
