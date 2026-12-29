use super::ops::{
    arm_slot_b_later, clear_slot_b_later, promote_slot_b_later, stage_and_arm_slot_b_later,
    status_json_later,
};
use super::state::enqueue_async;
use crate::net::HttpClient;
use crate::tools;
use alloc::borrow::Cow;
use alloc::{string::String, vec::Vec};
use cranos_runtime::dev_loop::DevCaller;
use cranos_runtime::kernel_boot_s3_search_hotpath::{
    format_prefixed_str, write_boot_slot_tool_display_into, write_boot_slot_unknown_action_into,
};
use cranos_runtime::kernel_zim_config_hotpath::{
    write_boot_slot_tool_reply_json, write_error_json_single_quoted,
};
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

/// Asynchronous `/boot/*` HTTP requests handled sequentially without blocking Core 0.
#[derive(Clone, Copy, Debug)]
pub enum HttpOp {
    Status,
    ArmB { tries: u32 },
    Promote,
    ClearB,
}

enum ToolSlotOp {
    Status,
    LastCrash,
    ArmLast { bytes: Vec<u8>, tries: u32 },
    Promote,
    Clear,
}

fn answer_http_err(client: HttpClient, status: &str, err: &str) {
    let mut body = String::with_capacity(25 + err.len());
    write_error_json_single_quoted(&mut body, err);
    client.answer_status(status, &body);
}

/// Starts a `/boot/*` HTTP operation asynchronously and answers `client` when complete.
pub fn start_http(client: HttpClient, op: HttpOp) {
    enqueue_async(async move {
        match op {
            HttpOp::Status => {
                let body = status_json_later().await;
                client.answer(&body);
            }
            HttpOp::ArmB { tries } => match arm_slot_b_later(tries).await {
                Ok(body) => client.answer(&body),
                Err(err) => answer_http_err(client, "422 Unprocessable Entity", &err),
            },
            HttpOp::Promote => match promote_slot_b_later().await {
                Ok(body) => client.answer(&body),
                Err(err) => answer_http_err(client, "422 Unprocessable Entity", &err),
            },
            HttpOp::ClearB => match clear_slot_b_later().await {
                Ok(body) => client.answer(&body),
                Err(err) => answer_http_err(client, "500 Internal Server Error", &err),
            },
        }
    });
}

/// Starts a `POST /tool` `boot_slots` invocation asynchronously without blocking the desktop core.
pub fn start_tool_http(
    client: HttpClient,
    invocation: tools::PendingInvocation,
    resolved: String,
    payload: String,
    caller: DevCaller,
) {
    let action: Cow<'static, str> = match extract_json_str_cow(&payload, "action").as_deref() {
        None | Some("status") => Cow::Borrowed("status"),
        Some("last_crash") => Cow::Borrowed("last_crash"),
        Some("arm_last") => Cow::Borrowed("arm_last"),
        Some("promote") => Cow::Borrowed("promote"),
        Some("clear") => Cow::Borrowed("clear"),
        Some(other) => Cow::Owned(String::from(other)),
    };
    let policy_res = if matches!(caller, DevCaller::Llm) {
        crate::dev_loop::authorize_llm_boot_slot_action(&action)
    } else {
        Ok(())
    };
    let prepared = match policy_res {
        Err(err) => Err(err),
        Ok(()) => match action.as_ref() {
            "status" => Ok(ToolSlotOp::Status),
            "last_crash" => Ok(ToolSlotOp::LastCrash),
            "arm_last" => {
                let tries = tools::extract_json_usize(&payload, "tries").unwrap_or(1) as u32;
                tools::selected_output(&payload, true)
                    .map(|(_, bytes)| ToolSlotOp::ArmLast { bytes, tries })
            }
            "promote" => Ok(ToolSlotOp::Promote),
            "clear" => Ok(ToolSlotOp::Clear),
            other => {
                let mut msg = String::with_capacity(17 + other.len());
                write_boot_slot_unknown_action_into(&mut msg, other);
                Err(msg)
            }
        },
    };
    enqueue_async(async move {
        let res = match prepared {
            Err(err) => Err(err),
            Ok(ToolSlotOp::Status) => Ok(status_json_later().await),
            Ok(ToolSlotOp::LastCrash) => Ok(crate::crash_log::read_last()),
            Ok(ToolSlotOp::ArmLast { bytes, tries }) => {
                stage_and_arm_slot_b_later(bytes, tries).await
            }
            Ok(ToolSlotOp::Promote) => promote_slot_b_later().await,
            Ok(ToolSlotOp::Clear) => clear_slot_b_later().await,
        };
        let mut display = String::with_capacity(28 + action.len());
        let outcome = match res {
            Ok(body) => {
                write_boot_slot_tool_display_into(&mut display, &action, true);
                tools::ToolOutcome::plain(resolved, display, body)
            }
            Err(err) => {
                write_boot_slot_tool_display_into(&mut display, &action, false);
                tools::ToolOutcome::plain(resolved, display, format_prefixed_str("error: ", &err))
            }
        };
        let _ = tools::commit_outcome(invocation, &outcome);
        let mut body = String::with_capacity(
            48 + outcome.resolved_name.len()
                + outcome.display_line.len()
                + outcome.result_text.len(),
        );
        write_boot_slot_tool_reply_json(
            &mut body,
            &outcome.resolved_name,
            &outcome.display_line,
            &outcome.result_text,
        );
        client.answer(&body);
    });
}
