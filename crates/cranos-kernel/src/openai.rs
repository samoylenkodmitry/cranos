//! OpenAI-compatible Chat Completions wire parser, JSON value reader, tool-call extractor,
//! and SSE chunk formatter for bare-metal CranOS (`POST /v1/chat/completions`).

use alloc::string::String;
use alloc::vec::Vec;
use cranos_llm::{ChatMessage, ChatRole, ChatToolCall};
use cranos_runtime::desktop_host_openai_hotpath::{
    JsonArena, JsonRef, parse_qwen_xml_tool_call_into, write_tool_call_id_into,
};
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    openai_completion_json_cap, openai_sse_content_cap, openai_sse_done_cap, openai_sse_role_cap,
    openai_sse_tool_call_cap, scan_inline_tool_calls,
};
use cranos_runtime::openai_sse::{
    SseToolCall, SseUsage, push_json_escape_strict, write_completion_json_into,
    write_sse_content_chunk_into, write_sse_done_into, write_sse_role_chunk_into,
    write_sse_tool_call_chunk_into,
};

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
    pub return_token_ids: bool,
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
    Bool,
    Num(Option<u64>),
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

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            JsonVal::Num(n) => *n,
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

/// Strict RFC 8259 JSON string escaper (escapes all control chars `< 0x20`).
pub fn json_escape_strict(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    push_json_escape_strict(&mut out, s);
    out
}

fn json_ref_to_val(v: JsonRef<'_>) -> JsonVal {
    if v.is_null() {
        JsonVal::Null
    } else if v.as_bool().is_some() {
        JsonVal::Bool
    } else if let Some(s) = v.as_str() {
        JsonVal::Str(String::from(s))
    } else if v.as_f64().is_some() {
        JsonVal::Num(v.as_u64())
    } else if let Some(arr) = v.arr_iter() {
        let mut items = Vec::with_capacity(v.arr_len().unwrap_or(0));
        for elem in arr {
            items.push(json_ref_to_val(elem));
        }
        JsonVal::Arr(items)
    } else if let Some(obj) = v.obj_iter() {
        let mut entries = Vec::with_capacity(v.obj_len().unwrap_or(0));
        for (k, val) in obj {
            entries.push((String::from(k), json_ref_to_val(val)));
        }
        JsonVal::Obj(entries)
    } else {
        JsonVal::Null
    }
}

/// Parses a JSON value from `input`.
pub fn parse_json(input: &str) -> Option<JsonVal> {
    let mut arena = JsonArena::with_capacity_for(input.len());
    let root = arena.parse(input)?;
    Some(json_ref_to_val(root))
}

fn render_content_ref(v: Option<JsonRef<'_>>) -> String {
    let Some(v) = v else {
        return String::new();
    };
    if v.is_null() {
        return String::new();
    }
    if let Some(s) = v.as_str() {
        return String::from(s);
    }
    if let Some(parts) = v.arr_iter() {
        let mut total = 0usize;
        for part in v.arr_iter().unwrap() {
            if let Some(s) = part.as_str() {
                total += s.len();
            } else if part.field("type").and_then(JsonRef::as_str) == Some("text")
                && let Some(t) = part.field("text").and_then(JsonRef::as_str)
            {
                total += t.len();
            }
        }
        let mut out = String::with_capacity(total);
        for part in parts {
            if let Some(s) = part.as_str() {
                out.push_str(s);
            } else if part.field("type").and_then(JsonRef::as_str) == Some("text")
                && let Some(t) = part.field("text").and_then(JsonRef::as_str)
            {
                out.push_str(t);
            }
        }
        return out;
    }
    let mut out = String::with_capacity(64);
    v.write_compact_json_into(&mut out);
    out
}

fn json_ref_obj_to_params(v: JsonRef<'_>) -> Vec<(String, String)> {
    let mut out = Vec::with_capacity(v.obj_len().unwrap_or(0));
    if let Some(entries) = v.obj_iter() {
        for (k, val) in entries {
            let rendered = if let Some(s) = val.as_str() {
                String::from(s)
            } else {
                let mut buf = String::with_capacity(32);
                val.write_compact_json_into(&mut buf);
                buf
            };
            out.push((String::from(k), rendered));
        }
    }
    out
}

/// Parses an OpenAI `POST /v1/chat/completions` JSON request body.
pub fn parse_chat_request(body: &str) -> Result<OpenAiChatRequest, &'static str> {
    let mut arena = JsonArena::with_capacity_for(body.len());
    let root = arena.parse(body).ok_or("invalid JSON body")?;
    let msgs_val = root.field("messages").ok_or("missing messages array")?;
    let msg_count = msgs_val.arr_len().ok_or("missing messages array")?;
    if msg_count == 0 {
        return Err("messages array is empty");
    }

    let mut arg_arena = JsonArena::new();
    let mut messages = Vec::with_capacity(msg_count);
    for mv in msgs_val.arr_iter().ok_or("missing messages array")? {
        let role_s = mv.field("role").and_then(JsonRef::as_str).unwrap_or("user");
        let role = match role_s {
            "system" => ChatRole::System,
            "developer" => ChatRole::Developer,
            "assistant" => ChatRole::Assistant,
            "tool" => ChatRole::Tool,
            _ => ChatRole::User,
        };
        let content = render_content_ref(mv.field("content"));
        let reasoning = mv
            .field("reasoning_content")
            .or_else(|| mv.field("reasoning"))
            .map(|v| render_content_ref(Some(v)))
            .filter(|s| !s.is_empty());
        let mut tool_calls = Vec::new();
        if let Some(arr) = mv.field("tool_calls").and_then(JsonRef::arr_iter) {
            for tcv in arr {
                let id = tcv
                    .field("id")
                    .and_then(JsonRef::as_str)
                    .map(String::from)
                    .unwrap_or_default();
                let fn_v = tcv.field("function").unwrap_or(tcv);
                let name = fn_v
                    .field("name")
                    .and_then(JsonRef::as_str)
                    .map(String::from)
                    .unwrap_or_default();
                let (params, raw_arguments) = match fn_v.field("arguments") {
                    Some(arg_v) if arg_v.as_str().is_some() => {
                        let s = arg_v.as_str().unwrap_or("");
                        let parsed = arg_arena
                            .parse(s)
                            .map(json_ref_obj_to_params)
                            .unwrap_or_default();
                        let raw = if s.trim().is_empty() {
                            String::from("{}")
                        } else {
                            String::from(s)
                        };
                        (parsed, raw)
                    }
                    Some(obj) if obj.is_obj() => {
                        let mut compact = String::with_capacity(64);
                        obj.write_compact_json_into(&mut compact);
                        (json_ref_obj_to_params(obj), compact)
                    }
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
            .field("tool_call_id")
            .and_then(JsonRef::as_str)
            .map(String::from);
        messages.push(ChatMessage {
            role,
            content,
            reasoning,
            tool_calls,
            tool_call_id,
        });
    }

    let tool_choice = root.field("tool_choice");
    let tool_choice_none = tool_choice
        .and_then(JsonRef::as_str)
        .is_some_and(|s| s == "none");
    let forced_name = tool_choice.and_then(|tc| {
        tc.field("function")
            .and_then(|f| f.field("name"))
            .or_else(|| tc.field("name"))
            .and_then(JsonRef::as_str)
            .map(String::from)
    });
    let tool_mode = if tool_choice_none {
        ToolMode::None
    } else {
        match root.field("tools") {
            Some(v) if v.as_bool() == Some(true) => ToolMode::Builtin,
            Some(arr) if arr.arr_len().is_some_and(|n| n > 0) => {
                let mut tools_json = String::with_capacity(body.len().min(4096));
                arr.write_compact_json_into(&mut tools_json);
                ToolMode::External {
                    tools_json,
                    forced_name,
                }
            }
            _ => ToolMode::None,
        }
    };

    let stream = root
        .field("stream")
        .and_then(JsonRef::as_bool)
        .unwrap_or(false);
    let return_token_ids =
        !stream && root.field("return_token_ids").and_then(JsonRef::as_bool) == Some(true);
    let include_usage = root
        .field("stream_options")
        .and_then(|so| so.field("include_usage"))
        .and_then(JsonRef::as_bool)
        .unwrap_or(false);
    let max_tokens = root
        .field("max_completion_tokens")
        .or_else(|| root.field("max_tokens"))
        .and_then(JsonRef::as_u64)
        .map(|v| v as usize)
        .filter(|&n| n > 0);
    let temperature = root
        .field("temperature")
        .and_then(JsonRef::as_f64)
        .map(|v| v as f32);
    let top_p = root.field("top_p").and_then(JsonRef::as_f64).map(|v| v as f32);
    let greedy = root.field("greedy").and_then(JsonRef::as_bool);
    let seed = root.field("seed").and_then(JsonRef::as_u64);
    let clear = root
        .field("clear")
        .and_then(JsonRef::as_bool)
        .unwrap_or(false);
    let enable_thinking = root
        .field("enable_thinking")
        .or_else(|| {
            root.field("chat_template_kwargs")
                .and_then(|k| k.field("enable_thinking"))
        })
        .and_then(JsonRef::as_bool);
    let reasoning_effort = root
        .field("reasoning_effort")
        .and_then(JsonRef::as_str)
        .map(String::from);

    let mut stop = Vec::new();
    if let Some(stop_val) = root.field("stop") {
        if let Some(s) = stop_val.as_str() {
            if !s.is_empty() {
                stop.push(String::from(s));
            }
        } else if let Some(arr) = stop_val.arr_iter() {
            for sv in arr.take(8) {
                if let Some(s) = sv.as_str()
                    && !s.is_empty()
                {
                    stop.push(String::from(s));
                }
            }
        }
    }

    Ok(OpenAiChatRequest {
        messages,
        tool_mode,
        stream,
        include_usage,
        return_token_ids,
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
    if trimmed.contains("<function=") {
        let mut json = String::with_capacity(trimmed.len());
        let name = parse_qwen_xml_tool_call_into(trimmed, &mut json)?;
        return Some((String::from(name), json));
    }

    if trimmed.starts_with('{') {
        let mut arena = JsonArena::with_capacity_for(trimmed.len());
        if let Some(jv) = arena.parse(trimmed)
            && let Some(name) = jv.field("name").and_then(JsonRef::as_str)
        {
            let args = match jv.field("arguments") {
                Some(v) if v.as_str().is_some() => String::from(v.as_str().unwrap_or("")),
                Some(other) => {
                    let mut out = String::with_capacity(trimmed.len());
                    other.write_compact_json_into(&mut out);
                    out
                }
                None => String::from("{}"),
            };
            return Some((String::from(name), args));
        }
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
    let mut idx = start_idx;
    scan_inline_tool_calls(
        text,
        |vis| visible.push_str(vis),
        |inner| {
            if let Some((name, arguments_json)) = parse_single_tool_call_body(inner) {
                let mut id = String::with_capacity(28);
                write_tool_call_id_into(&mut id, id_prefix, idx);
                calls.push(EmittedToolCall {
                    id,
                    name,
                    arguments_json,
                });
                idx += 1;
            }
        },
    );
    (visible, calls)
}

/// Usage metadata for OpenAI Chat Completions responses and SSE streams.
#[derive(Clone, Copy, Default)]
pub struct UsageStats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
}

impl UsageStats {
    #[inline]
    const fn to_sse(self) -> SseUsage {
        SseUsage {
            prompt_tokens: self.prompt_tokens,
            cached_tokens: self.cached_tokens,
            completion_tokens: self.completion_tokens,
        }
    }
}

/// Formats a complete non-streaming `chat.completion` JSON response.
#[allow(clippy::too_many_arguments)]
pub fn format_completion_json(
    req_id: &str,
    created: u64,
    model: &str,
    content: &str,
    tool_calls: &[EmittedToolCall],
    finish_reason: &str,
    usage: UsageStats,
    token_ids: Option<&[u32]>,
) -> String {
    const EMPTY_TC: SseToolCall<'static> = SseToolCall {
        id: "",
        name: "",
        arguments_json: "",
    };
    let mut out = String::with_capacity(openai_completion_json_cap(
        req_id.len(),
        model.len(),
        content.len(),
        tool_calls.len(),
        token_ids.map_or(0, <[u32]>::len),
    ));
    if tool_calls.is_empty() {
        write_completion_json_into(
            &mut out,
            req_id,
            created,
            model,
            content,
            &[],
            finish_reason,
            usage.to_sse(),
            token_ids,
        );
    } else if tool_calls.len() <= 16 {
        let mut stack = [EMPTY_TC; 16];
        for (slot, tc) in stack.iter_mut().zip(tool_calls.iter()) {
            *slot = SseToolCall {
                id: &tc.id,
                name: &tc.name,
                arguments_json: &tc.arguments_json,
            };
        }
        write_completion_json_into(
            &mut out,
            req_id,
            created,
            model,
            content,
            &stack[..tool_calls.len()],
            finish_reason,
            usage.to_sse(),
            token_ids,
        );
    } else {
        let mut views = Vec::with_capacity(tool_calls.len());
        for tc in tool_calls {
            views.push(SseToolCall {
                id: &tc.id,
                name: &tc.name,
                arguments_json: &tc.arguments_json,
            });
        }
        write_completion_json_into(
            &mut out,
            req_id,
            created,
            model,
            content,
            &views,
            finish_reason,
            usage.to_sse(),
            token_ids,
        );
    }
    out
}

/// Formats the initial SSE chunk announcing `delta.role = "assistant"`.
pub fn format_sse_role_chunk(req_id: &str, created: u64, model: &str) -> String {
    let mut out = String::with_capacity(openai_sse_role_cap(req_id.len(), model.len()));
    write_sse_role_chunk_into(&mut out, req_id, created, model);
    out
}

/// Formats one incremental SSE `delta.content` chunk.
pub fn format_sse_content_chunk(req_id: &str, created: u64, model: &str, text: &str) -> String {
    let mut out =
        String::with_capacity(openai_sse_content_cap(req_id.len(), model.len(), text.len()));
    write_sse_content_chunk_into(&mut out, req_id, created, model, text);
    out
}

/// Formats one SSE `delta.tool_calls` chunk for index `tc_index`.
pub fn format_sse_tool_call_chunk(
    req_id: &str,
    created: u64,
    model: &str,
    tc_index: usize,
    tc: &EmittedToolCall,
) -> String {
    let mut out = String::with_capacity(openai_sse_tool_call_cap(
        req_id.len(),
        model.len(),
        tc.id.len(),
        tc.name.len(),
        tc.arguments_json.len(),
    ));
    write_sse_tool_call_chunk_into(
        &mut out,
        req_id,
        created,
        model,
        tc_index,
        SseToolCall {
            id: &tc.id,
            name: &tc.name,
            arguments_json: &tc.arguments_json,
        },
    );
    out
}

/// Formats the terminal SSE chunk (`finish_reason`), optional `usage` chunk, and `[DONE]`.
pub fn format_sse_done(
    req_id: &str,
    created: u64,
    model: &str,
    finish_reason: &str,
    usage: Option<UsageStats>,
) -> String {
    let mut out = String::with_capacity(openai_sse_done_cap(
        req_id.len(),
        model.len(),
        usage.is_some(),
    ));
    write_sse_done_into(
        &mut out,
        req_id,
        created,
        model,
        finish_reason,
        usage.map(UsageStats::to_sse),
    );
    out
}
