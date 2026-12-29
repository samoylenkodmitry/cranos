// Built-in tool schema declarations, `ToolContext`, `ToolOutcome`, and JSON/formatting helpers.

mod catalog;
mod discover;
mod json;
mod outcome;
mod types;

pub use catalog::{build_core_tools_declare_json, build_tools_declare_json};
pub(super) use discover::exec_find_tools;
pub(crate) use json::{
    extract_json_bool, extract_json_str, extract_json_u64, extract_json_usize, selected_output,
};
pub(super) use json::{extract_optional_str_field, parse_accent_color, parse_build_backend};
pub(super) use outcome::{
    format_script_result, outcome_arg_bracket_err, outcome_arg_ok, outcome_arg_status_err,
    outcome_bracket_err, outcome_pair, outcome_with_display,
};
pub use types::{ToolContext, ToolOutcome};
