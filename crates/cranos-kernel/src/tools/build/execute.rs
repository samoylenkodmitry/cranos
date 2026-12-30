use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    write_build_ram_arena_err_into, write_build_simple_err_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    write_build_arena_err_into, write_vm_exec_report_into,
};

use crate::mem;

use super::super::schema::{ToolOutcome, outcome_pair};
use super::inputs::{InputError, prepare_workspace};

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

pub(super) async fn run_build(
    build_id: u64,
    backend: cranos_runtime::builder::BuildBackend,
    json_payload: &str,
    snap: Vec<(String, String)>,
    surface: Option<cranos_runtime::surface::Binding>,
) -> ToolOutcome {
    let resolved = String::from("vm_exec");
    let workspace = match prepare_workspace(backend, json_payload, &snap, surface.is_some()) {
        Ok(workspace) => workspace,
        Err(InputError::MissingCmd) => {
            return ToolOutcome::plain(
                resolved,
                String::from("[tool vm_exec -> error]"),
                String::from("error: missing required 'cmd' string"),
            );
        }
        Err(InputError::Arena(err)) => {
            return build_arena_err_outcome(resolved, build_id, &err, mem::vm_arena_used_bytes());
        }
    };
    let file_refs: Vec<(&str, &[u8])> = workspace
        .owned_entries
        .iter()
        .map(|(p, b)| (p.as_str(), b.as_slice()))
        .collect();
    let request = crate::build_service::WorkspaceRequest {
        backend,
        files: &file_refs,
        surface: surface.map(cranos_runtime::guest::Window::Job),
        linux: crate::build_service::LinuxGuestConfig {
            kernel: &workspace.kernel,
            initrd: &workspace.initrd,
            blk: workspace.blk.as_deref(),
            cache_blk: workspace.cache_blk.as_deref(),
            toolchain_blk: workspace.toolchain_blk.as_deref(),
            mem_mib: workspace.mem_mib,
            disk_mib: workspace.disk_mib,
            max_exits: workspace.max_exits,
        },
        native: workspace.native,
    };
    let kernel_output = workspace.kernel_output;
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
