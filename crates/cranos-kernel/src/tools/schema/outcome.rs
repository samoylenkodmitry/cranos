use alloc::string::String;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    write_tool_arg_bracket_err_into, write_tool_arg_status_err_into, write_tool_bracket_err_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::write_tool_arg_display_into;
use cranos_runtime::tools_script_mload_hotpath::{
    write_script_outcome_body_into, write_script_outcome_display_into,
};

use crate::cranscript;

use super::types::ToolOutcome;

pub(in crate::tools) fn outcome_with_display(
    resolved: String,
    body: String,
    cap: usize,
    fill_display: impl FnOnce(&mut String),
) -> ToolOutcome {
    let mut display = String::with_capacity(cap);
    fill_display(&mut display);
    ToolOutcome::plain(resolved, display, body)
}

pub(in crate::tools) fn outcome_pair(
    resolved: String,
    display_cap: usize,
    body_cap: usize,
    fill: impl FnOnce(&mut String, &mut String),
) -> ToolOutcome {
    let mut display = String::with_capacity(display_cap);
    let mut body = String::with_capacity(body_cap);
    fill(&mut display, &mut body);
    ToolOutcome::plain(resolved, display, body)
}

pub(in crate::tools) fn outcome_bracket_err(
    resolved: String,
    tool: &str,
    err: &str,
) -> ToolOutcome {
    outcome_pair(
        resolved,
        tool.len() + err.len() + 16,
        err.len() + 8,
        |display, body| write_tool_bracket_err_into(display, body, tool, err),
    )
}

pub(in crate::tools) fn outcome_arg_bracket_err(
    resolved: String,
    tool: &str,
    arg: &str,
    err: &str,
) -> ToolOutcome {
    outcome_pair(
        resolved,
        tool.len() + arg.len() + err.len() + 20,
        err.len() + 8,
        |display, body| write_tool_arg_bracket_err_into(display, body, tool, arg, err),
    )
}

pub(in crate::tools) fn outcome_arg_status_err(
    resolved: String,
    tool: &str,
    arg: &str,
    err: &str,
) -> ToolOutcome {
    outcome_pair(
        resolved,
        tool.len() + arg.len() + 24,
        err.len() + 8,
        |display, body| write_tool_arg_status_err_into(display, body, tool, arg, err),
    )
}

pub(in crate::tools) fn outcome_arg_ok(
    resolved: String,
    tool: &str,
    arg: &str,
    body: String,
) -> ToolOutcome {
    outcome_with_display(resolved, body, tool.len() + arg.len() + 20, |display| {
        write_tool_arg_display_into(display, tool, arg, "ok");
    })
}

pub(in crate::tools) fn format_script_result(
    label: &str,
    res: Result<cranscript::ScriptRunResult, cranscript::ScriptRunError>,
) -> ToolOutcome {
    match res {
        Ok(r) => {
            let mut body = String::with_capacity(r.output.len() + r.return_val.len() + 72);
            write_script_outcome_body_into(
                &mut body,
                &r.output,
                &r.return_val,
                r.steps,
                r.elapsed_us,
                r.drew_canvas,
            );
            let mut display = String::with_capacity(label.len() + r.return_val.len() + 56);
            write_script_outcome_display_into(
                &mut display,
                label,
                &r.return_val,
                r.steps,
                r.elapsed_us,
                r.drew_canvas,
            );
            let mut out = ToolOutcome::plain(String::from(label), display, body);
            out.canvas_dirty = r.drew_canvas;
            out.interactive_canvas = r.interactive_canvas;
            out
        }
        Err(e) => {
            let mut out = outcome_bracket_err(String::from(label), label, &e.message);
            out.canvas_dirty = e.drew_canvas;
            out.interactive_canvas = e.interactive_canvas || e.drew_canvas;
            out
        }
    }
}
