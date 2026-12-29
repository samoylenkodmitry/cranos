use alloc::borrow::Cow;
use alloc::string::String;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    parse_driver_top_fields_into, write_dev_exec_err_outcome_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::write_error_prefixed_into;
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use super::super::schema::{ToolOutcome, outcome_arg_ok, outcome_arg_status_err, outcome_pair};

pub(super) fn exec_dev_tool(json_payload: &str) -> ToolOutcome {
    let resolved = String::from("dev");
    let op = extract_json_str_cow(json_payload, "op").unwrap_or(Cow::Borrowed("unknown"));
    match crate::dev_loop::exec_op_json(cranos_runtime::dev_loop::DevCaller::Llm, json_payload) {
        Ok(body) => outcome_arg_ok(resolved, "dev", &op, body),
        Err((code, err)) => {
            outcome_pair(resolved, 36 + op.len(), 40 + err.len(), |display, body| {
                write_dev_exec_err_outcome_into(display, body, &op, code, &err);
            })
        }
    }
}

pub(in crate::tools) fn exec_driver_tool(
    json_payload: &str,
    caller: cranos_runtime::dev_loop::DevCaller,
) -> ToolOutcome {
    let resolved = String::from("driver");
    let mut action = String::with_capacity(24);
    let mut top_name_buf = String::new();
    let (has_name, top_id) =
        match parse_driver_top_fields_into(json_payload, &mut action, &mut top_name_buf) {
            Ok(v) => v,
            Err(err) => {
                let mut body = String::with_capacity(8 + err.len());
                write_error_prefixed_into(&mut body, err);
                return ToolOutcome::plain(resolved, String::from("[tool driver -> error]"), body);
            }
        };
    let top_name = if has_name {
        Some(top_name_buf.as_str())
    } else {
        None
    };
    let mut norm_buf = [0u8; 32];
    let trimmed_action = action.trim();
    let action_norm: &str = if trimmed_action.len() <= norm_buf.len() {
        for (dst, &b) in norm_buf[..trimmed_action.len()]
            .iter_mut()
            .zip(trimmed_action.as_bytes())
        {
            *dst = b.to_ascii_lowercase();
        }
        core::str::from_utf8(&norm_buf[..trimmed_action.len()]).unwrap_or("")
    } else {
        ""
    };
    // Route LLM driver lifecycle mutations through `dev_loop` so no tool path can bypass
    // authoritative source-provenance verification, verified trial/test receipts, or CRNDEV01
    // hash-chained receipt issuance.
    if matches!(caller, cranos_runtime::dev_loop::DevCaller::Llm)
        && matches!(action_norm, "trial" | "install" | "rollback")
    {
        return match crate::dev_loop::exec_llm_driver_tool(action_norm, json_payload) {
            Ok(out) => outcome_arg_ok(resolved, "driver", &action, out),
            Err(e) => outcome_arg_status_err(resolved, "driver", &action, &e),
        };
    }
    let policy_res = if matches!(caller, cranos_runtime::dev_loop::DevCaller::Llm) {
        crate::dev_loop::authorize_llm_driver_action(action_norm, top_name)
    } else {
        Ok(())
    };
    let res: Result<String, String> = match policy_res {
        Err(err) => Err(err),
        Ok(()) => match action_norm {
            "status" | "inspect" => Ok(crate::driver_host::status_json()),
            "receipts" => Ok(crate::driver_host::receipts_json()),
            "job_status" => Ok(crate::driver_host::job_status_json(top_id.unwrap_or(0))),
            "trial" => crate::driver_host::trial_json(json_payload),
            "cancel" => Ok(crate::driver_host::cancel_json(top_id.unwrap_or(0))),
            "install" => crate::driver_host::install_json(json_payload),
            "rollback" => crate::driver_host::rollback_json(json_payload),
            "uninstall" => crate::driver_host::uninstall_json(json_payload),
            "fault" => crate::driver_host::fault_json(json_payload),
            "service_start" => crate::driver_service::start_json(json_payload),
            "service_stop" => crate::driver_service::stop_json(json_payload),
            "service_call" => crate::driver_service::call_json(json_payload),
            "service_reply" => match top_name {
                Some(name) => Ok(crate::driver_service::reply_json(name, top_id.unwrap_or(0))),
                None => Err(String::from("'name' string required")),
            },
            "service_cancel_call" => crate::driver_service::cancel_call_json(json_payload),
            _ => Err(String::from(
                "unknown driver action (use status|receipts|trial|job_status|cancel|install|rollback|uninstall|fault|service_start|service_stop|service_call|service_reply|service_cancel_call)",
            )),
        },
    };
    match res {
        Ok(out) => outcome_arg_ok(resolved, "driver", &action, out),
        Err(e) => outcome_arg_status_err(resolved, "driver", &action, &e),
    }
}
