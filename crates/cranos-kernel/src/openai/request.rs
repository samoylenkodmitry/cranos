use alloc::string::String;
use alloc::vec::Vec;
use cranos_llm::{ChatMessage, ChatRole, ChatToolCall};
use cranos_runtime::desktop_host_openai_hotpath::{JsonArena, JsonRef};

use super::types::{OpenAiChatRequest, ToolMode};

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
    let top_p = root
        .field("top_p")
        .and_then(JsonRef::as_f64)
        .map(|v| v as f32);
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
