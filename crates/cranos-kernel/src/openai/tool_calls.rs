use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::desktop_host_openai_hotpath::{
    JsonArena, JsonRef, parse_qwen_xml_tool_call_into, write_tool_call_id_into,
};
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::scan_inline_tool_calls;

use super::types::EmittedToolCall;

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
