use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    append_space_surface_id_into, write_vm_exec_pinned_body_into, write_vm_exec_queued_body_into,
    write_vm_exec_running_body_into, write_vm_exec_tag_into, write_vm_exec_unpinned_body_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::write_error_prefixed_into;
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use super::super::dispatch::{BuildReceipt, completed_build};
use super::super::guest_slots::{cancelled, guests};
use super::super::schema::{
    ToolOutcome, extract_json_u64, extract_optional_str_field, parse_build_backend,
};
use super::execute::run_build;

pub(in super::super) fn submit_build(json: &str) -> ToolOutcome {
    let action = extract_json_str_cow(json, "action").unwrap_or(Cow::Borrowed("run"));
    let error = |msg: &str| {
        let mut body = String::with_capacity(8 + msg.len());
        write_error_prefixed_into(&mut body, msg);
        ToolOutcome::plain("vm_exec".into(), "[vm_exec error]".into(), body)
    };
    let mut jobs = guests();
    let slot = &mut jobs.build;
    match action.as_ref() {
        "backends" => ToolOutcome::plain(
            "vm_exec".into(),
            String::from("[vm_exec backends]"),
            crate::build_service::backends_report(),
        ),
        "pinned" => ToolOutcome::plain(
            "vm_exec".into(),
            String::from("[vm_exec pinned]"),
            crate::build_service::pinned_builds_report(),
        ),
        "pin" => {
            let Some(id) = extract_json_u64(json, "build_id") else {
                return error("expected build_id");
            };
            match crate::build_service::pin_build(id) {
                Ok(count) => {
                    let mut display = String::with_capacity(32);
                    let mut body = String::with_capacity(48);
                    write_vm_exec_tag_into(&mut display, id, "pinned");
                    write_vm_exec_pinned_body_into(&mut body, id, count);
                    ToolOutcome::plain("vm_exec".into(), display, body)
                }
                Err(msg) => error(&msg),
            }
        }
        "unpin" => {
            let Some(id) = extract_json_u64(json, "build_id") else {
                return error("expected build_id");
            };
            match crate::build_service::unpin_build(id) {
                Ok(()) => {
                    let mut display = String::with_capacity(32);
                    let mut body = String::with_capacity(40);
                    write_vm_exec_tag_into(&mut display, id, "unpinned");
                    write_vm_exec_unpinned_body_into(&mut body, id);
                    ToolOutcome::plain("vm_exec".into(), display, body)
                }
                Err(msg) => error(&msg),
            }
        }
        "cancel" | "status" => {
            let Some(id) = extract_json_u64(json, "build_id") else {
                return error("expected build_id");
            };
            if action.as_ref() == "cancel" {
                slot.cancel(id, || cancelled(id));
            }
            let Some(ticket) = slot.lookup(id) else {
                return error("unknown or expired build_id");
            };
            completed_build("vm_exec", ticket).unwrap_or_else(|| {
                let mut display = String::with_capacity(32);
                let mut body = String::with_capacity(64);
                write_vm_exec_tag_into(&mut display, id, "running");
                write_vm_exec_running_body_into(&mut body, id, slot.polls, slot.longest_ns / 1000);
                ToolOutcome::plain("vm_exec".into(), display, body)
            })
        }
        "run" | "start" | "window" => {
            if slot.busy() {
                return error("builder busy");
            }
            if let Err(reason) = crate::session_end::may_start() {
                return error(reason);
            }
            let interactive = action.as_ref() == "window";
            let backend = match parse_build_backend(json) {
                Ok(backend) => backend,
                Err(msg) => return error(&msg),
            };
            if let Err(msg) = backend.validate_mode(interactive) {
                return error(msg);
            }
            if interactive && crate::live_window::surface() != 0 {
                return error("guest window busy");
            }
            let declared_inputs = match extract_optional_str_field(json, "inputs") {
                Ok(v) => v,
                Err(_) => return error("invalid 'inputs' parameter: expected string"),
            };
            if extract_optional_str_field(json, "kernel_output").is_err() {
                return error("invalid 'kernel_output' parameter: expected string");
            }
            let id = crate::build_service::begin_build();
            let mut lease = if interactive {
                match crate::live_window::Lease::attach(id, None) {
                    Ok(lease) => Some(lease),
                    Err(reason) => return error(reason),
                }
            } else {
                None
            };
            let receipt = match slot.start(|| {
                let payload = String::from(json);
                let files = if interactive && declared_inputs.is_none() {
                    Vec::new()
                } else {
                    crate::cranscript::ram_snapshot()
                };
                (id, async move {
                    let binding = lease.as_ref().map(|producer| producer.0);
                    let result = run_build(id, backend, &payload, files, binding).await;
                    if let Some(producer) = &mut lease
                        && result.result_text.starts_with("error:")
                    {
                        producer.failed(&result.result_text);
                    }
                    (result.display_line, result.result_text)
                })
            }) {
                Ok(r) => r,
                Err(msg) => return error(msg),
            };
            crate::kprintln!(
                "[tool] vm_exec({}) -> queued build_id={}",
                backend.as_str(),
                receipt.id
            );
            let mut display = String::with_capacity(32);
            let mut body = String::with_capacity(64);
            write_vm_exec_tag_into(&mut display, receipt.id, "queued");
            write_vm_exec_queued_body_into(&mut body, receipt.id);
            if interactive {
                append_space_surface_id_into(&mut body, crate::live_window::surface());
            }
            let mut accepted = ToolOutcome::plain("vm_exec".into(), display, body);
            if action.as_ref() == "run" {
                accepted.wait_for_build = Some(BuildReceipt {
                    tool: "vm_exec",
                    inner: receipt,
                    invocation: None,
                });
            }
            accepted
        }
        _ => error("expected run, start, window, status, cancel, pin, unpin, pinned or backends"),
    }
}
