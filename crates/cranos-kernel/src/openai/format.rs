use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    openai_completion_json_cap, openai_sse_content_cap, openai_sse_done_cap, openai_sse_role_cap,
    openai_sse_tool_call_cap,
};
use cranos_runtime::openai_sse::{
    SseToolCall, write_completion_json_into, write_sse_content_chunk_into, write_sse_done_into,
    write_sse_role_chunk_into, write_sse_tool_call_chunk_into,
};

use super::types::{EmittedToolCall, UsageStats};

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
    let mut out = String::with_capacity(openai_sse_content_cap(
        req_id.len(),
        model.len(),
        text.len(),
    ));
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
