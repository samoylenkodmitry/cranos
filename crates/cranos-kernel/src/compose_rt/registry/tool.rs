use alloc::string::String;

use cranos_runtime::compose_shell_files_hotpath::write_quoted_field_error_into;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    write_compose_app_list_into, write_compose_unknown_action_into,
};
use cranos_runtime::lifecycle::ActionId;
use cranos_runtime::tasks::ActionCaller;

use super::super::ui::API_DOCS;
use super::actions::invoke_action_by_id;
use super::apps::{active_app_name, list_saved_apps, select_app, undo_app};
use super::tool_ops::{
    handle_actions, handle_check, handle_invoke, handle_query, handle_remove, handle_run,
    handle_spawn,
};

/// Arguments accepted by the `compose_app` tool dispatcher.
#[derive(Default)]
pub struct ToolCall<'a> {
    pub action: &'a str,
    pub name: Option<&'a str>,
    pub code: Option<&'a str>,
    pub title: Option<&'a str>,
    pub control: Option<&'a str>,
    pub input: Option<&'a str>,
    pub instance: Option<u64>,
    pub surface: Option<u64>,
    pub action_id: Option<u64>,
}

/// Dispatches the `compose_app` agent tool. Returns `(result_text, should_open_window)`.
pub fn handle_tool(call: ToolCall<'_>) -> (Result<String, String>, bool) {
    match call.action.trim() {
        "docs" => (Ok(String::from(API_DOCS)), false),
        "check" => handle_check(&call),
        "list" => {
            let saved = list_saved_apps();
            let active = active_app_name();
            let mut body = String::with_capacity(64 + active.len() + saved.len() * 16);
            write_compose_app_list_into(&mut body, &active, &saved);
            (Ok(body), false)
        }
        "open" => {
            let target = call.name.unwrap_or("showcase");
            match select_app(target) {
                Ok(()) => {
                    let mut out = String::with_capacity(24 + target.len());
                    write_quoted_field_error_into("opened compose app '", target, "'", &mut out);
                    (Ok(out), true)
                }
                Err(e) => (Err(e), false),
            }
        }
        "remove" => handle_remove(&call),
        "run" => handle_run(&call),
        "undo" => {
            let target = call.name.map(String::from).unwrap_or_else(active_app_name);
            (undo_app(&target), false)
        }
        "query" => handle_query(&call),
        "spawn" => handle_spawn(&call),
        "invoke" => handle_invoke(&call),
        "actions" => handle_actions(),
        "invoke_action" => {
            let Some(raw_id) = call.action_id else {
                return (Err(String::from("missing 'action_id'")), false);
            };
            (
                invoke_action_by_id(ActionId(raw_id), ActionCaller::Chat, call.input),
                false,
            )
        }
        other => {
            let mut err = String::with_capacity(120 + other.len());
            write_compose_unknown_action_into(&mut err, other);
            (Err(err), false)
        }
    }
}
