// Top-level tool router, completion hub tickets, and Terminal command/result bridge.

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    ToolResultSliceView, validate_json_object_action_into, write_tool_result_err_into,
    write_tool_result_outcome_into, write_unknown_tool_outcome_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::write_error_prefixed_into;
use cranos_runtime::tool_completion::{
    ContinuationAction, HubError, InvocationTicket, ToolCompletionEvent, ToolCompletionHub,
    ToolUiEffect, plan_continuation,
};
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use crate::cranscript;

use super::apps::{exec_driver_tool, rust_app};
use super::build::submit_build;
use super::files::exec_write_file_tool;
use super::schema::{
    ToolContext, ToolOutcome, extract_json_str, extract_json_u64, extract_json_usize,
    format_script_result, outcome_pair,
};

pub struct PendingInvocation(pub(super) Option<InvocationTicket>);

impl PendingInvocation {
    fn take(&mut self) -> Option<InvocationTicket> {
        self.0.take()
    }
}

impl Drop for PendingInvocation {
    fn drop(&mut self) {
        if let Some(ticket) = self.0.take() {
            let _ = completion_hub().cancel_invocation(ticket);
        }
    }
}

pub struct BuildReceipt {
    pub inner: crate::build_job::Receipt<(String, String)>,
    pub(super) tool: &'static str,
    pub(super) invocation: Option<PendingInvocation>,
}

impl BuildReceipt {
    pub fn attach_invocation(&mut self, inv: PendingInvocation) {
        self.invocation = Some(inv);
    }
}

static TOOL_COMPLETION_HUB: std::sync::Mutex<ToolCompletionHub> =
    std::sync::Mutex::new(ToolCompletionHub::new());

fn completion_hub() -> std::sync::MutexGuard<'static, ToolCompletionHub> {
    TOOL_COMPLETION_HUB
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Reserves an invocation ticket before executing a tool so its completion effects cannot be
/// silently evicted or replayed.
pub fn try_begin_invocation() -> Result<PendingInvocation, HubError> {
    completion_hub()
        .try_begin_invocation()
        .map(|ticket| PendingInvocation(Some(ticket)))
}

/// Commits an executed tool outcome's authoritative UI/desktop effects once under `inv`.
pub fn commit_outcome(mut inv: PendingInvocation, outcome: &ToolOutcome) -> Result<(), HubError> {
    let Some(ticket) = inv.take() else {
        return Err(HubError::UnknownInvocation);
    };
    let mut effects = Vec::new();
    if outcome.power_changed {
        effects.push(ToolUiEffect::PowerChanged);
    }
    if let Some(lcd) = outcome.loopcd_changed {
        effects.push(ToolUiEffect::LoopCdChanged { label: lcd.label() });
    }
    if let Some((r, g, b)) = outcome.accent_rgb_changed {
        effects.push(ToolUiEffect::AccentRgbChanged([r, g, b]));
    }
    if let Some(mt) = outcome.max_tokens_changed {
        effects.push(ToolUiEffect::MaxTokensChanged(mt));
    }
    if let Some((tab, gpu)) = outcome.open_demo.clone() {
        effects.push(ToolUiEffect::OpenDemo { tab, gpu });
    }
    if outcome.open_compose_app {
        effects.push(ToolUiEffect::OpenComposeApp);
    }
    if outcome.canvas_dirty {
        effects.push(ToolUiEffect::CanvasDirty {
            interactive: outcome.interactive_canvas,
        });
    }
    completion_hub().commit(ticket, &outcome.resolved_name, effects)
}

/// Plans model-context continuation for a committed tool outcome, storing oversized outputs in
/// the bounded result-handle ring so the model can inspect slices via `tool_result`.
pub fn plan_model_continuation<F>(
    max_seq_len: usize,
    kv_len: usize,
    full_delta_len: usize,
    outcome: &ToolOutcome,
    encode_receipt_len: F,
) -> ContinuationAction
where
    F: FnOnce(&str) -> usize,
{
    let mut hub = completion_hub();
    plan_continuation(
        max_seq_len,
        kv_len,
        full_delta_len,
        hub.results_mut(),
        &outcome.resolved_name,
        &outcome.result_text,
        encode_receipt_len,
    )
}

/// Drains committed once-only tool completion events for the desktop event loop.
pub fn drain_completions() -> Vec<ToolCompletionEvent> {
    completion_hub().drain_events()
}

pub fn is_build_complete(receipt: &BuildReceipt) -> bool {
    receipt.inner.result().is_some()
}

pub fn take_completed_build(mut receipt: BuildReceipt) -> Option<(PendingInvocation, ToolOutcome)> {
    let (display, body) = receipt.inner.result()?;
    let outcome = ToolOutcome::plain(receipt.tool.into(), display.clone(), body.clone());
    let inv = receipt.invocation.take()?;
    Some((inv, outcome))
}

pub(super) fn completed_build(
    tool: &'static str,
    inner: &crate::build_job::Receipt<(String, String)>,
) -> Option<ToolOutcome> {
    let (display, body) = inner.result()?;
    Some(ToolOutcome::plain(
        tool.into(),
        display.clone(),
        body.clone(),
    ))
}

// Terminal shares the build slot and completion tickets with HTTP and chat.
// Report only the command and status here. The full reply belongs in Terminal.
pub(crate) fn terminal_result(outcome: ToolOutcome) -> (u8, String) {
    let failed = outcome.result_text.starts_with("error:");
    crate::kprintln!(
        "[terminal] {} {}",
        outcome.resolved_name,
        if failed { "error" } else { "ok" }
    );
    (if failed { 3 } else { 2 }, outcome.result_text)
}

pub(crate) fn terminal_command(
    line: &str,
    pending: &mut Option<BuildReceipt>,
) -> Option<(u8, String)> {
    let (name, args) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    let args = args.trim();
    match name {
        "toolchain" => {
            return Some(match crate::toolchain::terminal(args) {
                Ok(body) => (2, body),
                Err(e) => {
                    let mut msg = String::with_capacity(8 + e.len());
                    write_error_prefixed_into(&mut msg, e);
                    (3, msg)
                }
            });
        }
        "write_file" => {
            let Ok(inv) = try_begin_invocation() else {
                return Some((3, "tool queue full".into()));
            };
            let outcome = exec_write_file_tool(args);
            let _ = commit_outcome(inv, &outcome);
            return Some(terminal_result(outcome));
        }
        "driver" => {
            let Ok(inv) = try_begin_invocation() else {
                return Some((3, "tool queue full".into()));
            };
            let outcome = exec_driver_tool(args, cranos_runtime::dev_loop::DevCaller::User);
            let _ = commit_outcome(inv, &outcome);
            return Some(terminal_result(outcome));
        }
        "rust_app" | "vm_exec" => {}
        _ => return None,
    }
    let mut action = String::new();
    if let Err(err) = validate_json_object_action_into(args, &mut action) {
        return Some((3, String::from(err)));
    }
    if pending.is_some() && matches!(action.as_str(), "run" | "build" | "append") {
        return Some((3, "terminal build pending".into()));
    }
    let Ok(inv) = try_begin_invocation() else {
        return Some((3, "tool queue full".into()));
    };
    let mut outcome = if name == "rust_app" {
        rust_app(args)
    } else {
        submit_build(args)
    };
    if let Some(mut receipt) = outcome.wait_for_build.take() {
        receipt.attach_invocation(inv);
        *pending = Some(receipt);
        return Some((2, outcome.display_line));
    }
    let _ = commit_outcome(inv, &outcome);
    Some(terminal_result(outcome))
}

pub fn execute_tool(header_name: &str, json_payload: &str, ctx: &ToolContext<'_>) -> ToolOutcome {
    let resolved = if !header_name.trim().is_empty() {
        String::from(header_name.trim())
    } else {
        extract_json_str(json_payload, "name").unwrap_or_else(|| String::from("unknown"))
    };

    match resolved.as_str() {
        "triage" | "esp_rescue" | "wifi" | "nvme_smart" | "hw_diag" | "net_diag" | "web_search"
        | "web_fetch" | "audio_play" | "sys_info" | "gpu_info" | "pci_list" | "usb_list"
        | "adb_status" | "adb_shell" | "acpi_tables" | "hw_lookup" | "boot_slots" | "get_time"
        | "os_tune" => super::hardware::dispatch(resolved, json_payload, ctx),
        "grep_files" | "index_files" | "search_index" | "zim_list" | "zim_search" | "zim_read"
        | "list_files" | "read_file" | "write_file" => {
            super::files::dispatch(resolved, json_payload)
        }
        "dev" | "driver" | "application" | "rust_app" | "sandbox_elf" | "task" | "compose_app"
        | "run_script" | "exec_sandbox" | "exec_x86" | "register_tool" | "open_demo" => {
            super::apps::dispatch(resolved, json_payload, ctx)
        }
        "find_tools" => super::schema::exec_find_tools(resolved, json_payload),
        "calc" => super::calc::exec_calc(resolved, json_payload),
        "vm_exec" => super::build::submit_build(json_payload),
        "run_linux_vm" => super::guest::exec_run_linux_vm(resolved, json_payload),
        "tool_result" => exec_tool_result(resolved, json_payload),
        other => {
            if let Some(ct) = cranscript::find_custom_tool(other) {
                let arg = extract_json_str_cow(json_payload, "arg")
                    .unwrap_or(Cow::Borrowed(json_payload));
                return format_script_result(
                    &ct.name,
                    cranscript::run_script(&ct.script, Some(&arg)),
                );
            }
            let name_len = resolved.len();
            let mut display = String::with_capacity(28 + name_len);
            let mut body = String::with_capacity(32 + name_len);
            write_unknown_tool_outcome_into(&mut display, &mut body, &resolved);
            ToolOutcome::plain(resolved, display, body)
        }
    }
}

fn exec_tool_result(resolved: String, json_payload: &str) -> ToolOutcome {
    let Some(id) = extract_json_u64(json_payload, "id") else {
        return ToolOutcome::plain(
            resolved,
            String::from("[tool tool_result -> missing id]"),
            String::from("error: required integer parameter 'id' missing"),
        );
    };
    let offset = extract_json_usize(json_payload, "offset").unwrap_or(0);
    let limit = extract_json_usize(json_payload, "limit").unwrap_or(1_200);
    match completion_hub().results().read_slice(id, offset, limit) {
        Ok(slice) => outcome_pair(
            resolved,
            64 + slice.tool_name.len(),
            96 + slice.tool_name.len() + slice.text.len(),
            |display, body| {
                write_tool_result_outcome_into(
                    display,
                    body,
                    &ToolResultSliceView {
                        id: slice.id,
                        tool_name: &slice.tool_name,
                        offset: slice.offset,
                        returned_chars: slice.returned_chars,
                        total_chars: slice.total_chars,
                        original_chars: slice.original_chars,
                        truncated: slice.truncated,
                        has_more: slice.has_more,
                        text: &slice.text,
                    },
                );
            },
        ),
        Err(err) => outcome_pair(resolved, 56, 48, |display, body| {
            write_tool_result_err_into(display, body, id, &err);
        }),
    }
}
