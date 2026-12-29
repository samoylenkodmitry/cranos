use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_core_loop_hotpath::write_tool_outcome_json_into;

use crate::llm_session::LlmSession;
use crate::ui::{UiAction, UiShared};
use crate::{desktop, net, openai, power, tools};

use super::session::set_str_in_place;

pub(crate) struct ActiveApiStream {
    pub(crate) conn_idx: usize,
    pub(crate) req_id: String,
    pub(crate) req_seq: u64,
    pub(crate) created: u64,
    pub(crate) model: String,
    pub(crate) stream: bool,
    pub(crate) include_usage: bool,
    pub(crate) return_token_ids: bool,
    pub(crate) external_tools: bool,
    pub(crate) max_stop_hold: usize,
    pub(crate) stop: Vec<String>,
    pub(crate) prompt_tokens: usize,
    pub(crate) cached_tokens: usize,
    pub(crate) raw_text: String,
    pub(crate) emitted_bytes: usize,
    pub(crate) tool_calls: Vec<openai::EmittedToolCall>,
    pub(crate) sent_tc_count: usize,
}

pub(crate) fn finish_active_api(mut api: ActiveApiStream, sess: &mut LlmSession) {
    for tc in sess.drain_emitted_tool_calls() {
        api.tool_calls.push(tc);
    }
    let usage = openai::UsageStats {
        prompt_tokens: api.prompt_tokens,
        cached_tokens: api.cached_tokens,
        completion_tokens: sess.metrics.tokens_generated,
    };
    if api.stream {
        let tail = &api.raw_text[api.emitted_bytes..];
        let (vis_owned, extra_calls) = if api.external_tools {
            let (vis, calls) =
                openai::extract_inline_tool_calls(tail, api.req_seq, api.tool_calls.len());
            (Some(vis), calls)
        } else {
            (None, Vec::new())
        };
        let vis_tail = vis_owned.as_deref().unwrap_or(tail);
        if !vis_tail.is_empty() {
            let ev =
                openai::format_sse_content_chunk(&api.req_id, api.created, &api.model, vis_tail);
            net::push_api_sse_chunk(api.conn_idx, ev.as_bytes());
        }
        api.tool_calls.extend(extra_calls);
        while api.sent_tc_count < api.tool_calls.len() {
            let ev = openai::format_sse_tool_call_chunk(
                &api.req_id,
                api.created,
                &api.model,
                api.sent_tc_count,
                &api.tool_calls[api.sent_tc_count],
            );
            net::push_api_sse_chunk(api.conn_idx, ev.as_bytes());
            api.sent_tc_count += 1;
        }
        let fr = if !api.tool_calls.is_empty() {
            "tool_calls"
        } else if sess.ended_by_length() {
            "length"
        } else {
            "stop"
        };
        let done_ev = openai::format_sse_done(
            &api.req_id,
            api.created,
            &api.model,
            fr,
            api.include_usage.then_some(usage),
        );
        net::push_api_sse_chunk(api.conn_idx, done_ev.as_bytes());
        net::finish_api_sse(api.conn_idx);
    } else {
        let (vis_owned, extra_calls) = if api.external_tools {
            let (vis, calls) =
                openai::extract_inline_tool_calls(&api.raw_text, api.req_seq, api.tool_calls.len());
            (Some(vis), calls)
        } else {
            (None, Vec::new())
        };
        let vis = vis_owned.as_deref().unwrap_or(&api.raw_text);
        api.tool_calls.extend(extra_calls);
        let fr = if !api.tool_calls.is_empty() {
            "tool_calls"
        } else if sess.ended_by_length() {
            "length"
        } else {
            "stop"
        };
        let body = openai::format_completion_json(
            &api.req_id,
            api.created,
            &api.model,
            vis.trim_end(),
            &api.tool_calls,
            fr,
            usage,
            api.return_token_ids.then(|| sess.completion_token_ids()),
        );
        net::finish_api_json(api.conn_idx, &body);
    }
}

pub(crate) fn finish_tool_http(
    scratch: &mut String,
    conn_idx: usize,
    outcome: &tools::ToolOutcome,
) {
    write_tool_outcome_json_into(
        scratch,
        &outcome.resolved_name,
        &outcome.display_line,
        &outcome.result_text,
    );
    net::finish_http_response(conn_idx, "200 OK", "application/json", scratch.as_bytes());
}

pub(crate) fn apply_tool_completions(
    shared: &Rc<std::cell::RefCell<UiShared>>,
    need_full_repaint: &mut bool,
    hold_static_canvas: &mut bool,
    force_render: &mut bool,
) {
    let events = tools::drain_completions();
    if events.is_empty() {
        return;
    }
    let mut s = shared.borrow_mut();
    for ev in events {
        for eff in ev.effects {
            match eff {
                cranos_runtime::tool_completion::ToolUiEffect::PowerChanged => {
                    set_str_in_place(&mut s.power_label, power::profile().label());
                    s.thermal_pill = power::format_header_pill();
                    s.notify();
                }
                cranos_runtime::tool_completion::ToolUiEffect::LoopCdChanged { label } => {
                    s.loopcd_label = label;
                    s.notify();
                }
                cranos_runtime::tool_completion::ToolUiEffect::AccentRgbChanged([r, g, b]) => {
                    cranos_shell::theme::set_accent((r, g, b));
                    s.notify();
                    *force_render = true;
                }
                cranos_runtime::tool_completion::ToolUiEffect::MaxTokensChanged(mt) => {
                    s.max_gen_tokens = mt;
                }
                cranos_runtime::tool_completion::ToolUiEffect::OpenDemo { tab, gpu } => {
                    #[cfg(feature = "desktop-demo")]
                    s.actions.push(UiAction::OpenDemo { tab, gpu });
                    #[cfg(not(feature = "desktop-demo"))]
                    let _ = (tab, gpu);
                }
                cranos_runtime::tool_completion::ToolUiEffect::OpenComposeApp => {
                    s.actions
                        .push(UiAction::WinOpen(desktop::AppId::ComposeApp));
                    s.notify();
                    *force_render = true;
                }
                cranos_runtime::tool_completion::ToolUiEffect::CanvasDirty { interactive } => {
                    *need_full_repaint = true;
                    *hold_static_canvas = !interactive;
                    s.notify();
                    *force_render = true;
                }
            }
        }
    }
}
