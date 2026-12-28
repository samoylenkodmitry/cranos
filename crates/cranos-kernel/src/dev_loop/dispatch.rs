use alloc::string::String;

use cranos_runtime::dev_loop::{DevCaller, DevOp};
use cranos_runtime::kernel_driver_build_intents_hotpath::is_async_kernel_op_json;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join3;
use cranos_runtime::tools_script_mload_hotpath::write_dev_error_json_into;

use crate::boot_slots;

use super::build_test::*;
use super::deploy::*;
use super::store::*;

/// Returns true when a `/dev/op` or `/dev/llm_op` payload requests a kernel slot operation
/// that performs large ESP I/O and should run asynchronously via [`start_kernel_op_http`].
pub fn is_async_kernel_op(body: &str) -> bool {
    is_async_kernel_op_json(body)
}

/// Runs `kernel.trial`, `kernel.promote`, or `rollback(target="kernel")` asynchronously on the
/// `boot_slots` worker queue so kernel ELF reads/writes never stall the desktop core.
pub fn start_kernel_op_http(client: crate::net::HttpClient, caller: DevCaller, body: String) {
    boot_slots::enqueue_async(async move {
        let reply = exec_kernel_op_later(caller, &body).await;
        match reply {
            Ok(json) => client.answer(&json),
            Err((code, err)) => {
                let mut json = String::with_capacity(32 + err.len());
                write_dev_error_json_into(&mut json, &err);
                client.answer_status(crate::net::dev_http_status(code), &json);
            }
        }
    });
}

pub(super) async fn exec_kernel_op_later(
    caller: DevCaller,
    body: &str,
) -> Result<String, (u16, String)> {
    let obj = parse_dev_op_object(body)?;
    let op_cow = match obj.get_str("op") {
        Some(Ok(s)) => s,
        _ => return Err((400, String::from("missing string field 'op'"))),
    };
    match DevOp::from_name(&op_cow) {
        Some(DevOp::KernelTrial) => handle_kernel_trial_later(caller, &obj).await,
        Some(DevOp::KernelPromote) => handle_kernel_promote_later(caller).await,
        Some(DevOp::Rollback) => handle_rollback_kernel_later(caller).await,
        _ => exec_op_json(caller, body),
    }
}

/// Dispatches any of the 11 structured autonomous development API operations under the given
/// caller trust domain (`DevCaller::User` or `DevCaller::Llm`).
pub fn exec_op_json(caller: DevCaller, body: &str) -> Result<String, (u16, String)> {
    let obj = parse_dev_op_object(body)?;
    let op_cow = match obj.get_str("op") {
        Some(Ok(s)) => s,
        _ => return Err((400, String::from("missing string field 'op'"))),
    };
    let op_str = op_cow.as_ref();
    let Some(op) = DevOp::from_name(op_str) else {
        return Err((
            400,
            join3(
                "unsupported dev op '",
                op_str,
                "' (expected one of the 11 structured dev ops)",
            ),
        ));
    };

    match op {
        DevOp::HardwareInspect => handle_hardware_inspect(caller),
        DevOp::SourceSearch => handle_source_search(caller, &obj),
        DevOp::SourcePatch => handle_source_patch(caller, &obj),
        DevOp::BuildSubmit => handle_build_submit(caller, &obj),
        DevOp::BuildStatus => handle_build_status(&obj),
        DevOp::TestRun => handle_test_run(caller, &obj),
        DevOp::DriverTrial => handle_driver_trial(caller, &obj),
        DevOp::DriverInstall => handle_driver_install(caller, &obj),
        DevOp::KernelTrial => handle_kernel_trial(caller, &obj),
        DevOp::KernelPromote => handle_kernel_promote(caller),
        DevOp::Rollback => handle_rollback(caller, &obj),
    }
}
