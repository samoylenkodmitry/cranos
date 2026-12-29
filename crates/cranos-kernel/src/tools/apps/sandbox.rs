use alloc::borrow::Cow;
use alloc::string::String;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    write_exec_sandbox_ok_display_into, write_exec_sandbox_trap_display_into,
    write_exec_x86_ok_outcome_into, write_ram_not_found_outcome_into,
    write_register_tool_not_found_into, write_register_tool_outcome_into,
    write_unknown_action_err_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    write_error_prefixed_into, write_sandbox_elf_run_json_into, write_tool_display_into,
};
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use crate::cranscript;
use crate::ring0;
use crate::sandbox;

use super::super::schema::{
    ToolOutcome, extract_json_u64, format_script_result, outcome_arg_ok, outcome_arg_status_err,
    outcome_bracket_err, outcome_pair, outcome_with_display, selected_output,
};

pub(super) fn exec_sandbox_elf(resolved: String, json_payload: &str) -> ToolOutcome {
    let action = extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("list"));
    let a0 = extract_json_u64(json_payload, "a0").unwrap_or(0);
    let a1 = extract_json_u64(json_payload, "a1").unwrap_or(0);
    let a2 = extract_json_u64(json_payload, "a2").unwrap_or(0);
    let a3 = extract_json_u64(json_payload, "a3").unwrap_or(0);
    let res = match action.as_ref() {
        "list" => Ok(crate::elf_store::list_json()),
        "run_last" => match selected_output(json_payload, false) {
            Ok((name, bytes)) => crate::elf_loader::exec_elf64(&bytes, a0, a1, a2, a3, 250)
                .map(|r| {
                    let mut out = String::with_capacity(96 + name.len());
                    write_sandbox_elf_run_json_into(
                        &mut out,
                        &name,
                        bytes.len(),
                        r.rax,
                        r.code_bytes,
                        r.elapsed_ns,
                    );
                    out
                })
                .map_err(|e| format_debug_err("", &e)),
            Err(err) => Err(err),
        },
        "install_last" => match (
            extract_json_str_cow(json_payload, "name"),
            selected_output(json_payload, false),
        ) {
            (Some(name), Ok((_, bytes))) => {
                let expect = extract_json_u64(json_payload, "expect_rax");
                crate::elf_store::install_verified(&name, &bytes, a0, a1, expect)
            }
            (None, _) => Err(String::from("missing 'name'")),
            (_, Err(err)) => Err(err),
        },
        "run" => match extract_json_str_cow(json_payload, "name") {
            Some(name) => crate::elf_store::run_module(&name, a0, a1),
            None => Err(String::from("missing 'name'")),
        },
        "remove" => match extract_json_str_cow(json_payload, "name") {
            Some(name) => crate::elf_store::remove_module(&name),
            None => Err(String::from("missing 'name'")),
        },
        other => {
            let mut msg = String::with_capacity(20 + other.len());
            write_unknown_action_err_into(&mut msg, other);
            Err(msg)
        }
    };
    match res {
        Ok(body) => outcome_arg_ok(resolved, "sandbox_elf", &action, body),
        Err(err) => outcome_arg_status_err(resolved, "sandbox_elf", &action, &err),
    }
}

pub(super) fn exec_run_script(resolved: String, json_payload: &str) -> ToolOutcome {
    let arg = extract_json_str_cow(json_payload, "arg");
    let code = if let Some(c) =
        extract_json_str_cow(json_payload, "code").filter(|c| !c.trim().is_empty())
    {
        c
    } else if let Some(p) = extract_json_str_cow(json_payload, "path") {
        match cranscript::ram_read(&p) {
            Some(c) => Cow::Owned(c),
            None => {
                return outcome_pair(resolved, 44 + p.len(), 44 + p.len(), |display, body| {
                    write_ram_not_found_outcome_into(display, body, "run_script", &p, "script ");
                });
            }
        }
    } else if arg.as_deref().map(str::trim) == Some("hw_docs") {
        return ToolOutcome::plain(
            resolved,
            String::from("[tool run_script(hw_docs)]"),
            String::from(cranscript::HW_PRIMITIVES_DOCS),
        );
    } else {
        return ToolOutcome::plain(
            resolved,
            String::from("[tool run_script -> missing code or path]"),
            String::from("error: pass 'code', '/ram/...' 'path', or arg='hw_docs'"),
        );
    };
    format_script_result("run_script", cranscript::run_script(&code, arg.as_deref()))
}

pub(super) fn exec_sandbox(resolved: String, json_payload: &str) -> ToolOutcome {
    let code = extract_json_str_cow(json_payload, "code")
        .or_else(|| extract_json_str_cow(json_payload, "asm"))
        .unwrap_or(Cow::Borrowed(""));
    let a0 = extract_json_u64(json_payload, "a0").unwrap_or(0);
    let a1 = extract_json_u64(json_payload, "a1").unwrap_or(0);
    let a2 = extract_json_u64(json_payload, "a2").unwrap_or(0);
    let a3 = extract_json_u64(json_payload, "a3").unwrap_or(0);
    let timeout_ms =
        extract_json_u64(json_payload, "timeout_ms").unwrap_or(sandbox::DEFAULT_TIMEOUT_MS);
    let res = sandbox::exec_x86_ring3(&code, a0, a1, a2, a3, timeout_ms);
    let json = sandbox::format_result_json(&res);
    outcome_with_display(resolved, json, 80, |display| match res {
        Ok(r) => write_exec_sandbox_ok_display_into(display, r.rax, r.elapsed_ns, r.code_bytes),
        Err(sandbox::SandboxError::Fault(f)) => write_exec_sandbox_trap_display_into(
            display,
            f.fault.vector_name(),
            f.code_offset,
            f.fault.cr2,
        ),
        Err(sandbox::SandboxError::Assemble(e)) => {
            write_tool_display_into(display, "exec_sandbox", "asm error: ");
            display.pop();
            display.push_str(&e);
            display.push(']');
        }
        Err(sandbox::SandboxError::NotReady(e)) => {
            write_tool_display_into(display, "exec_sandbox", e);
        }
    })
}

pub(super) fn exec_x86(resolved: String, json_payload: &str) -> ToolOutcome {
    let code = extract_json_str_cow(json_payload, "code")
        .or_else(|| extract_json_str_cow(json_payload, "asm"))
        .unwrap_or(Cow::Borrowed(""));
    let a0 = extract_json_u64(json_payload, "a0").unwrap_or(0);
    let a1 = extract_json_u64(json_payload, "a1").unwrap_or(0);
    let a2 = extract_json_u64(json_payload, "a2").unwrap_or(0);
    let a3 = extract_json_u64(json_payload, "a3").unwrap_or(0);
    match ring0::exec_x86(&code, a0, a1, a2, a3) {
        Ok((rax, ns, len)) => outcome_pair(resolved, 72, 96, |display, body| {
            write_exec_x86_ok_outcome_into(display, body, rax, ns, len);
        }),
        Err(e) => outcome_pair(resolved, 24 + e.len(), 8 + e.len(), |display, body| {
            write_tool_display_into(display, "exec_x86", &e);
            write_error_prefixed_into(body, &e);
        }),
    }
}

pub(super) fn exec_register_tool(resolved: String, json_payload: &str) -> ToolOutcome {
    let name = extract_json_str_cow(json_payload, "name").unwrap_or(Cow::Borrowed(""));
    let remove = extract_json_str_cow(json_payload, "remove")
        .map(|s| s.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if remove {
        return outcome_pair(
            resolved,
            48 + name.len(),
            96 + name.len(),
            |display, body| {
                if cranscript::remove_custom_tool(&name) {
                    let persist_res = crate::persist::save_ram_state();
                    write_register_tool_outcome_into(
                        display,
                        body,
                        &name,
                        true,
                        persist_res.as_ref().map(|s| s.bytes),
                        cranscript::custom_tools().len(),
                    );
                } else {
                    write_register_tool_not_found_into(display, body, &name);
                }
            },
        );
    }
    let desc = extract_json_str_cow(json_payload, "description").unwrap_or(Cow::Borrowed(""));
    let script = extract_json_str_cow(json_payload, "script")
        .or_else(|| extract_json_str_cow(json_payload, "code"))
        .unwrap_or(Cow::Borrowed(""));
    match cranscript::register_custom_tool(&name, &desc, &script) {
        Ok(()) => {
            let persist_res = crate::persist::save_ram_state();
            outcome_pair(
                resolved,
                48 + name.len(),
                96 + name.len(),
                |display, body| {
                    write_register_tool_outcome_into(
                        display,
                        body,
                        &name,
                        false,
                        persist_res.as_ref().map(|s| s.bytes),
                        cranscript::custom_tools().len(),
                    );
                },
            )
        }
        Err(e) => outcome_bracket_err(resolved, "register_tool", &e),
    }
}
