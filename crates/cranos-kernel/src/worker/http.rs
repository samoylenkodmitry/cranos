use alloc::{string::String, vec, vec::Vec};

use cranos_runtime::kernel_aux_hotpath::{
    WorkerCompletedView, WorkerStatsView, write_worker_completed_status_json_into,
    write_worker_error_status_json_into, write_worker_stats_json_into,
};
use cranos_runtime::kernel_json_worker_fileops_vr_tasks_hotpath::{
    WorkerRequestSpans, WorkerSourceSpec, scan_worker_start_json,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::fill_worker_input_pattern;
use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    write_storage_text_parts_into, write_worker_cancelled_json_into,
    write_worker_cancelled_status_json_into, write_worker_read_elf_err_into,
    write_worker_running_json_into, write_worker_seed_err_into, write_worker_seed_inline_err_into,
    write_worker_started_json_into, write_worker_unknown_id_json_into,
};
use cranos_runtime::worker::{WORKER_IMAGE_LIMIT, WORKER_STACK_LEN, Workspace};

use crate::{cpu, process};

use super::exec::run_loaded_worker;
use super::process::{HeadlessProcess, WorkerConfig, WorkerOutcome};

struct WorkerJobReport {
    cancelled: bool,
    error: Option<String>,
    outcome: Option<WorkerOutcome>,
    workspace_files: Vec<(String, usize)>,
    child_preview: Option<String>,
}

static WORKER_SLOT: std::sync::Mutex<crate::build_job::Slot<WorkerJobReport>> =
    std::sync::Mutex::new(crate::build_job::Slot::new());
static NEXT_WORKER_ID: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);

fn worker_slot() -> std::sync::MutexGuard<'static, crate::build_job::Slot<WorkerJobReport>> {
    WORKER_SLOT.lock().unwrap_or_else(|e| e.into_inner())
}

/// Polls the active headless worker slot for one bounded CPU slice between desktop frames.
pub fn poll_worker() -> bool {
    let mut slot = worker_slot();
    if !slot.busy() {
        return false;
    }
    slot.tick(cpu::now_nanos);
    true
}

pub fn stats_json() -> String {
    let slot = worker_slot();
    let mut out = String::with_capacity(96);
    write_worker_stats_json_into(
        &mut out,
        &WorkerStatsView {
            busy: slot.busy(),
            running_id: slot.running_id(),
            allocated_bytes: process::allocated(),
            page_allocs: process::page_alloc_count(),
        },
    );
    out
}

async fn read_worker_elf(elf_name: &str) -> Result<Vec<u8>, String> {
    let mut path = String::with_capacity(16 + elf_name.len());
    write_storage_text_parts_into("/esp/EFI/cranos/", elf_name, "", &mut path);
    crate::fat32::read_complete_later(&path, WORKER_IMAGE_LIMIT)
        .await
        .map_err(|e| {
            let mut msg = String::with_capacity(48 + path.len());
            write_worker_read_elf_err_into(&path, e, &mut msg);
            msg
        })
}

enum WorkerSource {
    Esp(String),
    Tool(&'static str),
    Artifact(Vec<u8>),
}

impl WorkerSource {
    fn resolve(request: &WorkerRequestSpans<'_>, has_toolchain: bool) -> Result<Self, String> {
        match request.resolve_source(has_toolchain)? {
            WorkerSourceSpec::Artifact { build_id, artifact } => {
                // Snapshot the exact non-kernel output before queueing. A later build
                // or unpin must not change which executable this request runs.
                let (_, bytes) = crate::build_service::build_output(
                    Some(build_id),
                    Some(artifact.as_ref()),
                    false,
                )?;
                Ok(Self::Artifact(bytes))
            }
            WorkerSourceSpec::Tool(name) => Ok(Self::Tool(name)),
            WorkerSourceSpec::Esp(name) => Ok(Self::Esp(name.into_owned())),
        }
    }
}

fn push_u64_ascii(out: &mut String, mut val: u64) {
    let mut digits = [0u8; 20];
    let mut idx = digits.len();
    loop {
        idx -= 1;
        digits[idx] = b'0' + (val % 10) as u8;
        val /= 10;
        if val == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&digits[idx..]) {
        out.push_str(s);
    }
}

pub fn start_json(body: &str) -> Result<String, String> {
    let parsed = scan_worker_start_json(body)?;
    let service_grants = crate::services::parse_worker_service_grants(body)?;
    let inputs = parsed
        .toolchain_raw
        .map(crate::toolchain::Selection::parse_json)
        .transpose()?;
    let source = WorkerSource::resolve(&parsed, inputs.is_some())?;
    let mut slot = worker_slot();
    if slot.busy() {
        return Err(String::from("worker slot busy"));
    }
    let mut args = Vec::new();
    parsed.decode_args_into(&mut args);
    let mut env = Vec::new();
    parsed.decode_env_into(&mut env);
    let input_bytes = parsed.input_bytes;
    let seed_self = parsed.seed_self;
    let memory_limit = parsed.memory_limit;
    let time_budget_ns = parsed.time_budget_ns;
    let mut inline_files = Vec::new();
    parsed.decode_inline_files_into(&mut inline_files)?;
    let id = NEXT_WORKER_ID.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    let receipt = slot
        .start(|| {
            (id, async move {
                let run_result: Result<(WorkerOutcome, Workspace), String> = async {
                    let mut workspace = Workspace::default();
                    let volume_elf = if let Some(inputs) = inputs {
                        let exec_name = match &source {
                            WorkerSource::Tool(name) => Some(*name),
                            _ => None,
                        };
                        let (ws, elf) = inputs.grant_with_executable(workspace, exec_name).await?;
                        workspace = ws;
                        elf
                    } else {
                        None
                    };
                    let elf = match source {
                        WorkerSource::Tool(_) => {
                            volume_elf.ok_or("missing toolchain executable grant")?
                        }
                        WorkerSource::Esp(name) => read_worker_elf(&name).await?,
                        WorkerSource::Artifact(bytes) => bytes,
                    };
                    for (ws_path, data) in inline_files {
                        workspace.insert(&ws_path, data).map_err(|e| {
                            let mut msg = String::new();
                            write_worker_seed_inline_err_into(&ws_path, e, &mut msg);
                            msg
                        })?;
                    }
                    if input_bytes > 0 {
                        let mut buf = vec![0u8; input_bytes];
                        fill_worker_input_pattern(&mut buf);
                        workspace.insert("input.bin", buf).map_err(|e| {
                            let mut msg = String::new();
                            write_worker_seed_err_into("input.bin", e, &mut msg);
                            msg
                        })?;
                    }
                    let cfg = WorkerConfig {
                        args,
                        env,
                        stdin: Vec::new(),
                        memory_limit,
                        stack_len: WORKER_STACK_LEN,
                        time_budget_ns,
                        depth: 0,
                    };
                    let mut proc = if seed_self {
                        workspace.insert("bin/worker.elf", elf).map_err(|e| {
                            let mut msg = String::new();
                            write_worker_seed_err_into("bin/worker.elf", e, &mut msg);
                            msg
                        })?;
                        let seeded = workspace
                            .get("bin/worker.elf")
                            .ok_or_else(|| String::from("seeded worker ELF missing"))?;
                        HeadlessProcess::load(seeded, cfg)?
                    } else {
                        HeadlessProcess::load(&elf, cfg)?
                    };
                    crate::services::set_active_worker_ipc_proc(proc.service_proc_id());
                    if let Some(ref grant_spec) = service_grants {
                        let storage_handle = crate::services::apply_worker_service_grants(
                            proc.service_proc_id(),
                            grant_spec,
                        )?;
                        let mut proc_id_str = String::new();
                        push_u64_ascii(&mut proc_id_str, proc.service_proc_id());
                        proc.env
                            .push((String::from("CRANOS_IPC_PROC_ID"), proc_id_str));
                        if let Some(hid) = storage_handle {
                            let mut hid_str = String::new();
                            push_u64_ascii(&mut hid_str, hid);
                            proc.env
                                .push((String::from("CRANOS_STORAGE_HANDLE"), hid_str));
                        }
                    }
                    run_loaded_worker(proc, workspace).await
                }
                .await;
                match run_result {
                    Ok((outcome, ws)) => {
                        let child_preview = ws
                            .get("out/child.txt")
                            .and_then(|b| core::str::from_utf8(b).ok())
                            .map(String::from);
                        let mut workspace_files = Vec::with_capacity(ws.file_count());
                        for (p, b) in ws.iter() {
                            workspace_files.push((String::from(p), b.len()));
                        }
                        WorkerJobReport {
                            cancelled: false,
                            error: None,
                            outcome: Some(outcome),
                            workspace_files,
                            child_preview,
                        }
                    }
                    Err(err) => WorkerJobReport {
                        cancelled: false,
                        error: Some(err),
                        outcome: None,
                        workspace_files: Vec::new(),
                        child_preview: None,
                    },
                }
            })
        })
        .map_err(String::from)?;
    let mut out = String::with_capacity(72);
    write_worker_started_json_into(receipt.id, process::allocated(), &mut out);
    Ok(out)
}

pub fn cancel_json(id: u64) -> String {
    let mut slot = worker_slot();
    let cancelled = slot.cancel(id, || WorkerJobReport {
        cancelled: true,
        error: None,
        outcome: None,
        workspace_files: Vec::new(),
        child_preview: None,
    });
    let mut out = String::with_capacity(96);
    write_worker_cancelled_json_into(id, cancelled, process::allocated(), &mut out);
    out
}

pub fn status_json(id: u64) -> String {
    let slot = worker_slot();
    let allocated = process::allocated();
    let Some(ticket) = slot.lookup(id) else {
        let mut out = String::with_capacity(96);
        write_worker_unknown_id_json_into(allocated, &mut out);
        return out;
    };
    let Some(report) = ticket.result() else {
        let mut out = String::with_capacity(128);
        write_worker_running_json_into(id, slot.polls, slot.longest_ns / 1000, allocated, &mut out);
        return out;
    };
    if let Some(err) = report.error.as_deref() {
        let mut out = String::with_capacity(128 + err.len());
        write_worker_error_status_json_into(&mut out, id, err, allocated);
        return out;
    }
    if report.cancelled {
        let mut out = String::with_capacity(96);
        write_worker_cancelled_status_json_into(id, allocated, &mut out);
        return out;
    }
    let out_res = report.outcome.as_ref().expect("completed worker outcome");
    let files_cap: usize = report
        .workspace_files
        .iter()
        .map(|(p, _)| p.len() + 16)
        .sum();
    let child_cap = report.child_preview.as_deref().map_or(4, |s| s.len() + 8);
    let mut out = String::with_capacity(
        256 + out_res.stdout.len() + out_res.stderr.len() + files_cap + child_cap,
    );
    write_worker_completed_status_json_into(
        &mut out,
        &WorkerCompletedView {
            id,
            exit_code: out_res.exit_code,
            fault_vector: out_res.fault_vector,
            fault_rip: out_res.fault_rip,
            stdout: &out_res.stdout,
            stderr: &out_res.stderr,
            cpu_ns: out_res.cpu_ns,
            slices: out_res.slices,
            syscalls: out_res.syscalls,
            peak_bytes: out_res.peak_bytes,
            child_preview: report.child_preview.as_deref(),
            allocated_bytes: allocated,
        },
        report.workspace_files.iter().map(|(p, n)| (p.as_str(), *n)),
    );
    out
}
