// Native applications, `rust_app`, `compose_app`, `task`, `dev`, `driver`, and script/sandbox tools.

use alloc::borrow::Cow;
use alloc::string::String;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    parse_driver_top_fields_into, write_dev_exec_err_outcome_into,
    write_exec_sandbox_ok_display_into, write_exec_sandbox_trap_display_into,
    write_exec_x86_ok_outcome_into, write_ram_not_found_outcome_into,
    write_register_tool_not_found_into, write_register_tool_outcome_into, write_rust_app_tag_into,
    write_task_err_display_into, write_task_ok_display_into, write_unknown_action_err_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    truncate_chars_in_place, write_error_prefixed_into, write_sandbox_elf_run_json_into,
    write_tool_display_into,
};
use cranos_runtime::openai_sse::push_u64_dec;
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use crate::cranscript;
use crate::ring0;
use crate::sandbox;

use super::dispatch::BuildReceipt;
use super::guest_slots::guests;
use super::schema::{
    ToolContext, ToolOutcome, extract_json_bool, extract_json_u64, format_script_result,
    outcome_arg_ok, outcome_arg_status_err, outcome_bracket_err, outcome_pair,
    outcome_with_display, parse_build_backend, selected_output,
};

pub(super) fn dispatch(resolved: String, json_payload: &str, ctx: &ToolContext<'_>) -> ToolOutcome {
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
        "sandbox_elf" => {
            let action =
                extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("list"));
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
        "compose_app" => {
            let action =
                extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("list"));
            let name = extract_json_str_cow(json_payload, "name");
            let code = extract_json_str_cow(json_payload, "code");
            let title = extract_json_str_cow(json_payload, "title");
            let control = extract_json_str_cow(json_payload, "control");
            let input = extract_json_str_cow(json_payload, "input");
            let instance = extract_json_u64(json_payload, "instance");
            let surface = extract_json_u64(json_payload, "surface");
            let action_id = extract_json_u64(json_payload, "action_id");
            if action.as_ref() == "compile_leaf" {
                let backend = match parse_build_backend(json_payload) {
                    Ok(b) => b,
                    Err(e) => return outcome_arg_status_err(resolved, "compose_app", &action, &e),
                };
                let arg_count = input
                    .as_deref()
                    .and_then(|s| s.trim().parse::<u8>().ok())
                    .unwrap_or(0);
                let prepared = match crate::compose_rt::prepare_leaf_compile(
                    name.as_deref().unwrap_or(""),
                    control.as_deref().unwrap_or(""),
                    code.as_deref().unwrap_or(""),
                    arg_count,
                ) {
                    Ok(p) => p,
                    Err(e) => return outcome_arg_status_err(resolved, "compose_app", &action, &e),
                };
                let mut jobs = guests();
                let receipt = match jobs.build.start(|| {
                    let id = crate::build_service::begin_build();
                    (id, async move {
                        match crate::compose_rt::compile_and_promote_leaf(id, backend, prepared)
                            .await
                        {
                            Ok(report) => (String::from("[compose_app:compile_leaf ok]"), report),
                            Err(err) => (String::from("[compose_app:compile_leaf rejected]"), err),
                        }
                    })
                }) {
                    Ok(r) => r,
                    Err(e) => return outcome_arg_status_err(resolved, "compose_app", &action, e),
                };
                let mut out = ToolOutcome::plain(
                    String::from("compose_app"),
                    String::from("[compose_app:compile_leaf compiling]"),
                    String::new(),
                );
                out.wait_for_build = Some(BuildReceipt {
                    tool: "compose_app",
                    inner: receipt,
                    invocation: None,
                });
                return out;
            }
            let (result, open_win) = crate::compose_rt::handle_tool(crate::compose_rt::ToolCall {
                action: &action,
                name: name.as_deref(),
                code: code.as_deref(),
                title: title.as_deref(),
                control: control.as_deref(),
                input: input.as_deref(),
                instance,
                surface,
                action_id,
            });
            match result {
                Ok(body) => {
                    let mut out = outcome_arg_ok(resolved, "compose_app", &action, body);
                    out.open_compose_app = open_win;
                    out
                }
                Err(err) => outcome_arg_status_err(resolved, "compose_app", &action, &err),
            }
        }
        "run_script" => {
            let arg = extract_json_str_cow(json_payload, "arg");
            let code = if let Some(c) =
                extract_json_str_cow(json_payload, "code").filter(|c| !c.trim().is_empty())
            {
                c
            } else if let Some(p) = extract_json_str_cow(json_payload, "path") {
                match cranscript::ram_read(&p) {
                    Some(c) => Cow::Owned(c),
                    None => {
                        return outcome_pair(
                            resolved,
                            44 + p.len(),
                            44 + p.len(),
                            |display, body| {
                                write_ram_not_found_outcome_into(
                                    display,
                                    body,
                                    "run_script",
                                    &p,
                                    "script ",
                                );
                            },
                        );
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
        "exec_sandbox" => {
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
                Ok(r) => {
                    write_exec_sandbox_ok_display_into(display, r.rax, r.elapsed_ns, r.code_bytes)
                }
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
        "exec_x86" => {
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
        "register_tool" => {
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
            let desc =
                extract_json_str_cow(json_payload, "description").unwrap_or(Cow::Borrowed(""));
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
        "open_demo" => {
            let tab = extract_json_str_cow(json_payload, "tab").filter(|s| !s.is_empty());
            let want_gpu = extract_json_bool(json_payload, "gpu").unwrap_or(true);
            #[cfg(feature = "desktop-demo")]
            {
                let label = tab.as_deref().unwrap_or("counter");
                let gpu_free = crate::nvgpu_exec::is_compute_ready()
                    && crate::vram_arbiter::mode()
                        == crate::vram_arbiter::VramPoolMode::DesktopOnly;
                let use_gpu = want_gpu && gpu_free;
                let note = if want_gpu && !gpu_free && crate::nvgpu_exec::is_compute_ready() {
                    " (CPU renderer because active LLM holds VRAM; unload model for RTX GPU shaders)"
                } else if use_gpu {
                    " (RTX 2070 wgpu::custom 0xC597)"
                } else {
                    " (CPU PixelsRenderer)"
                };
                let mut out = outcome_pair(
                    resolved,
                    48 + label.len() + note.len(),
                    48 + label.len() + note.len(),
                    |display, body| {
                        cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::write_open_demo_outcome_into(
                            display,
                            body,
                            label,
                            note,
                        );
                    },
                );
                out.open_demo = Some((tab.map(Cow::into_owned), use_gpu));
                out
            }
            #[cfg(not(feature = "desktop-demo"))]
            {
                let _ = (tab, want_gpu);
                ToolOutcome::plain(
                    resolved,
                    String::from("[tool open_demo -> unavailable]"),
                    String::from("This EFI was built without desktop-demo,wgpu-custom features."),
                )
            }
        }
        _ => unreachable!("apps::dispatch called with non-apps tool"),
    }
}

fn exec_dev_tool(json_payload: &str) -> ToolOutcome {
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

pub(super) fn exec_driver_tool(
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

pub(super) fn rust_app(json: &str) -> ToolOutcome {
    let action = extract_json_str_cow(json, "action").unwrap_or(Cow::Borrowed(""));
    let name = extract_json_str_cow(json, "name").unwrap_or(Cow::Borrowed(""));
    let finish = |result: Result<String, String>| match result {
        Ok(report) => ToolOutcome::plain("rust_app".into(), "[rust_app ok]".into(), report),
        Err(msg) => {
            let mut body = String::with_capacity(8 + msg.len());
            write_error_prefixed_into(&mut body, &msg);
            ToolOutcome::plain("rust_app".into(), "[rust_app error]".into(), body)
        }
    };
    if !matches!(action.as_ref(), "build" | "append") {
        let button = extract_json_str_cow(json, "button").unwrap_or(Cow::Borrowed(""));
        let input = extract_json_str_cow(json, "input");
        return finish(crate::interactive::action_with_input(
            &action,
            &name,
            &button,
            input.as_deref(),
        ));
    }
    let backend = match parse_build_backend(json) {
        Ok(backend) => backend,
        Err(msg) => return finish(Err(msg)),
    };
    let source = extract_json_str_cow(json, "source").unwrap_or(Cow::Borrowed(""));
    let counter = extract_json_str_cow(json, "counter");
    let candidate = match crate::interactive::prepare(
        &name,
        action.as_ref() == "append",
        &source,
        counter.as_deref(),
    ) {
        Ok(candidate) => candidate,
        Err(e) => return finish(Err(e)),
    };
    let mut jobs = guests();
    let slot = &mut jobs.build;
    let receipt = match slot.start(|| {
        let id = crate::build_service::begin_build();
        (id, async move {
            match crate::interactive::install(id, backend, candidate).await {
                Ok(report) => {
                    let mut tag = String::with_capacity(32);
                    write_rust_app_tag_into(&mut tag, id, "opened");
                    (tag, report)
                }
                Err(mut e) => {
                    truncate_chars_in_place(&mut e, 1200);
                    crate::kprintln!("[rust_app] rejected build={id} {e}");
                    let mut body = String::with_capacity(28 + e.len());
                    body.push_str("error: build_id=");
                    push_u64_dec(&mut body, id);
                    body.push(' ');
                    body.push_str(&e);
                    let mut tag = String::with_capacity(32);
                    write_rust_app_tag_into(&mut tag, id, "rejected");
                    (tag, body)
                }
            }
        })
    }) {
        Ok(receipt) => receipt,
        Err(e) => return finish(Err(e.into())),
    };
    crate::kprintln!(
        "[tool] rust_app({}) -> queued build_id={}",
        backend.as_str(),
        receipt.id
    );
    let mut display = String::with_capacity(36);
    write_rust_app_tag_into(&mut display, receipt.id, "compiling");
    let mut out = ToolOutcome::plain("rust_app".into(), display, String::new());
    out.wait_for_build = Some(BuildReceipt {
        tool: "rust_app",
        inner: receipt,
        invocation: None,
    });
    out
}
