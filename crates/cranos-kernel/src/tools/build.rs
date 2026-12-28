// Disposable builder submission (`vm_exec`) and async workspace build execution.

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    append_space_surface_id_into, write_build_ram_arena_err_into, write_build_simple_err_into,
    write_vm_exec_pinned_body_into, write_vm_exec_queued_body_into,
    write_vm_exec_running_body_into, write_vm_exec_tag_into, write_vm_exec_unpinned_body_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    write_build_arena_err_into, write_error_prefixed_into, write_vm_exec_report_into,
};
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use crate::mem;

use super::dispatch::{BuildReceipt, completed_build};
use super::guest_slots::{cancelled, guests};
use super::schema::{
    ToolOutcome, extract_json_u64, extract_json_usize, extract_optional_str_field, outcome_pair,
    parse_build_backend,
};

pub(super) fn submit_build(json: &str) -> ToolOutcome {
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

fn build_arena_err_outcome(
    resolved: String,
    build_id: u64,
    err: &str,
    arena_bytes: usize,
) -> ToolOutcome {
    let mut msg = String::with_capacity(64 + err.len());
    write_build_arena_err_into(&mut msg, build_id, err, arena_bytes);
    ToolOutcome::plain(resolved, String::from("[tool vm_exec -> error]"), msg)
}

async fn run_build(
    build_id: u64,
    backend: cranos_runtime::builder::BuildBackend,
    json_payload: &str,
    snap: Vec<(String, String)>,
    surface: Option<cranos_runtime::surface::Binding>,
) -> ToolOutcome {
    let resolved = String::from("vm_exec");
    let kernel_output = match extract_optional_str_field(json_payload, "kernel_output") {
        Ok(v) => v,
        Err(_) => {
            return build_arena_err_outcome(
                resolved,
                build_id,
                "invalid 'kernel_output' parameter: expected string",
                mem::vm_arena_used_bytes(),
            );
        }
    };
    let inputs = match extract_optional_str_field(json_payload, "inputs") {
        Ok(v) => v,
        Err(_) => {
            return build_arena_err_outcome(
                resolved,
                build_id,
                "invalid 'inputs' parameter: expected string",
                mem::vm_arena_used_bytes(),
            );
        }
    };
    let command = extract_json_str_cow(json_payload, "cmd");
    let sketch = surface.is_some() && command.is_none();
    let command = command.or(sketch.then_some(Cow::Borrowed(
        "rustc --edition 2024 --sysroot /mnt/rust -C panic=abort -C opt-level=2 \
         -C relocation-model=static -C linker=ld -C link-arg=-static \
         linux_sketch.rs -o sketch && ./sketch",
    )));
    let Some(cmd) = command.filter(|s| !s.trim().is_empty()) else {
        return ToolOutcome::plain(
            resolved,
            String::from("[tool vm_exec -> error]"),
            String::from("error: missing required 'cmd' string"),
        );
    };
    let native_spec = if backend == cranos_runtime::builder::BuildBackend::NativeProcess {
        if crate::build_service::backend_status(backend)
            != cranos_runtime::builder::BackendStatus::Available
        {
            return build_arena_err_outcome(
                resolved,
                build_id,
                backend.unavailable_error(),
                mem::vm_arena_used_bytes(),
            );
        }
        match cranos_runtime::builder::NativeBuildSpec::parse_command(&cmd) {
            Ok(spec) => spec,
            Err(msg) => {
                return build_arena_err_outcome(
                    resolved,
                    build_id,
                    &msg,
                    mem::vm_arena_used_bytes(),
                );
            }
        }
    } else {
        cranos_runtime::builder::NativeBuildSpec::default()
    };
    let kernel_output = if backend == cranos_runtime::builder::BuildBackend::NativeProcess {
        match native_spec.resolve_kernel_output(kernel_output) {
            Ok(v) => v,
            Err(msg) => {
                return build_arena_err_outcome(
                    resolved,
                    build_id,
                    &msg,
                    mem::vm_arena_used_bytes(),
                );
            }
        }
    } else {
        kernel_output
    };
    let kernel = extract_json_str_cow(json_payload, "kernel")
        .unwrap_or(Cow::Borrowed(crate::build_service::DEFAULT_LINUX_KERNEL));
    let initrd = extract_json_str_cow(json_payload, "initrd")
        .unwrap_or(Cow::Borrowed(crate::build_service::DEFAULT_LINUX_INITRD));
    let blk = extract_json_str_cow(json_payload, "blk")
        .or(Some(Cow::Borrowed(crate::build_service::DEFAULT_LINUX_BLK)));
    let cache_blk = extract_json_str_cow(json_payload, "cache_blk");
    let toolchain_blk = extract_json_str_cow(json_payload, "toolchain_blk");
    let mem_mib = extract_json_usize(json_payload, "mem_mib")
        .unwrap_or(crate::build_service::DEFAULT_LINUX_MEM_MIB);
    let disk_mib = extract_json_usize(json_payload, "disk_mib")
        .unwrap_or(crate::build_service::DEFAULT_LINUX_DISK_MIB);
    let max_exits = extract_json_usize(json_payload, "max_exits")
        .unwrap_or(crate::build_service::DEFAULT_LINUX_MAX_EXITS as usize)
        as u32;
    let reserved: &[&str] = if backend == cranos_runtime::builder::BuildBackend::NativeProcess {
        cranos_runtime::builder::NativeBuildSpec::RESERVED_INPUT_PATHS
    } else if sketch {
        &["linux_sketch.rs"]
    } else {
        &[]
    };
    // A frozen build never inherits the caller's ambient /ram snapshot.
    let inputs = if native_spec.frozen.is_some() && inputs.is_none() {
        Some(String::new())
    } else {
        inputs
    };
    let scoped = match cranos_runtime::builder::select_workspace_inputs(
        &snap,
        inputs.as_deref(),
        surface.is_some(),
        reserved,
    ) {
        Ok(entries) => entries,
        Err(msg) => {
            return build_arena_err_outcome(resolved, build_id, &msg, mem::vm_arena_used_bytes());
        }
    };
    let mut owned_entries: Vec<(String, Vec<u8>)> = Vec::with_capacity(scoped.len() + 2);
    if backend == cranos_runtime::builder::BuildBackend::LinuxGuest {
        let mut script_bytes = Vec::with_capacity(17 + cmd.len());
        script_bytes.extend_from_slice(b"#!/usr/bin/bash\n");
        script_bytes.extend_from_slice(cmd.as_bytes());
        script_bytes.push(b'\n');
        owned_entries.push((String::from(".cmd.sh"), script_bytes));
        if sketch {
            owned_entries.push((
                "linux_sketch.rs".into(),
                include_bytes!("../../../../scripts/linux_sketch.rs").to_vec(),
            ));
        }
    }
    owned_entries.extend(scoped);
    let file_refs: Vec<(&str, &[u8])> = owned_entries
        .iter()
        .map(|(p, b)| (p.as_str(), b.as_slice()))
        .collect();
    let request = crate::build_service::WorkspaceRequest {
        backend,
        files: &file_refs,
        surface: surface.map(cranos_runtime::guest::Window::Job),
        linux: crate::build_service::LinuxGuestConfig {
            kernel: &kernel,
            initrd: &initrd,
            blk: blk.as_deref(),
            cache_blk: cache_blk.as_deref(),
            toolchain_blk: toolchain_blk.as_deref(),
            mem_mib,
            disk_mib,
            max_exits,
        },
        native: native_spec,
    };
    match crate::build_service::run_workspace(request).await {
        Ok(exec) => {
            let prepared = cranos_runtime::builder::prepare_build_outputs(
                &exec.out_files,
                kernel_output.as_deref(),
            );
            if let Err(err) = crate::cranscript::ram_preflight_batch(&prepared.pending_ram_writes) {
                let mut msg = String::with_capacity(80 + err.len());
                write_build_ram_arena_err_into(
                    &mut msg,
                    build_id,
                    "/ram/out save failed",
                    err,
                    exec.arena_bytes_after,
                );
                return ToolOutcome::plain(resolved, String::from("[tool vm_exec -> error]"), msg);
            }
            if let Err(err) = crate::build_service::publish_build(
                build_id,
                exec.backend,
                exec.out_files,
                kernel_output,
            ) {
                return build_arena_err_outcome(resolved, build_id, err, exec.arena_bytes_after);
            }
            if let Err(err) = crate::cranscript::ram_commit_batch(&prepared.pending_ram_writes) {
                let _ = crate::build_service::begin_build();
                let mut msg = String::with_capacity(80 + err.len());
                write_build_ram_arena_err_into(
                    &mut msg,
                    build_id,
                    "/ram/out commit failed",
                    err,
                    exec.arena_bytes_after,
                );
                return ToolOutcome::plain(resolved, String::from("[tool vm_exec -> error]"), msg);
            }
            let out_text = prepared
                .log_tail
                .filter(|s| !s.is_empty())
                .unwrap_or(exec.fallback_log);
            let status_str = prepared.exit_status.as_str();
            outcome_pair(
                resolved,
                48,
                160 + prepared.artifact_lines.len() * 48 + out_text.len(),
                |display, report| {
                    write_vm_exec_report_into(
                        display,
                        report,
                        build_id,
                        status_str,
                        &exec.metrics,
                        &prepared.artifact_lines,
                        &out_text,
                    );
                },
            )
        }
        Err(err) => {
            let mut msg = String::with_capacity(48 + err.len());
            write_build_simple_err_into(&mut msg, build_id, &err);
            ToolOutcome::plain(resolved, String::from("[tool vm_exec -> error]"), msg)
        }
    }
}
