use alloc::borrow::Cow;
use alloc::string::String;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    write_task_err_display_into, write_task_ok_display_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::write_error_prefixed_into;
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use super::super::schema::{
    ToolContext, ToolOutcome, outcome_bracket_err, outcome_pair, outcome_with_display,
};
use super::compose::{exec_compose_app, exec_open_demo};
use super::dev_driver::{exec_dev_tool, exec_driver_tool};
use super::rust_app::rust_app;
use super::sandbox::{
    exec_register_tool, exec_run_script, exec_sandbox, exec_sandbox_elf, exec_x86,
};

pub(in crate::tools) fn dispatch(
    resolved: String,
    json_payload: &str,
    ctx: &ToolContext<'_>,
) -> ToolOutcome {
    match resolved.as_str() {
        "dev" => exec_dev_tool(json_payload),
        "driver" => exec_driver_tool(json_payload, ctx.caller),
        "application" => match crate::applications::tool(json_payload) {
            Ok(value) => ToolOutcome::plain(resolved, String::from("[application ok]"), value),
            Err(e) => {
                let mut body = String::with_capacity(8 + e.len());
                write_error_prefixed_into(&mut body, &e);
                ToolOutcome::plain(resolved, String::from("[application error]"), body)
            }
        },
        "rust_app" => rust_app(json_payload),
        "sandbox_elf" => exec_sandbox_elf(resolved, json_payload),
        "task" => {
            let action = extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed(""));
            let id = extract_json_str_cow(json_payload, "id").unwrap_or(Cow::Borrowed(""));
            let source = extract_json_str_cow(json_payload, "source").unwrap_or(Cow::Borrowed(""));
            match crate::tasks::handle(&action, &id, &source) {
                Ok(report) => outcome_with_display(
                    resolved,
                    report,
                    32 + action.len() + id.len(),
                    |display| {
                        write_task_ok_display_into(display, &action, &id);
                    },
                ),
                Err(e) => {
                    outcome_pair(resolved, 28 + action.len(), 8 + e.len(), |display, body| {
                        write_task_err_display_into(display, &action);
                        write_error_prefixed_into(body, e);
                    })
                }
            }
        }
        "compose_app" => exec_compose_app(resolved, json_payload),
        "run_script" => exec_run_script(resolved, json_payload),
        "exec_sandbox" => exec_sandbox(resolved, json_payload),
        "exec_x86" => exec_x86(resolved, json_payload),
        "register_tool" => exec_register_tool(resolved, json_payload),
        "open_demo" => exec_open_demo(resolved, json_payload),
        _ => outcome_bracket_err(resolved, "apps", "unknown tool"),
    }
}
