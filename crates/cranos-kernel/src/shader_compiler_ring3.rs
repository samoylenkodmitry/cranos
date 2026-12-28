// Standalone Ring-3 trusted shader compiler host (`cranos-nak-compile.elf`).
//
// Runs the pinned Mesa 26.0.1 NAK compiler as an isolated `HeadlessProcess` (`INT 0x81`,
// strict `W^X` + `NX`, private PML4 page tables, LAPIC preemption timeout, bounded
// in-memory `Workspace`, zero host filesystem/network/device/child-spawn capabilities)
// behind the unchanged `/gpu/compile_wgsl` and `/gpu/compile_spirv` endpoints with zero
// Linux guest boots.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

#[cfg(feature = "wgpu-custom")]
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::write_u64_dec_into;
use cranos_runtime::ring3_shader_compiler::{
    RING3_NAK_CANDIDATE_PATHS, RING3_NAK_INPUT_PATH, RING3_NAK_MAX_ELF_BYTES,
    RING3_NAK_MIN_TIMEOUT_NS, RING3_NAK_NO_SPAWN_DEPTH, RING3_NAK_SLICE_MS, Ring3CompilerPolicy,
    Ring3CompilerSelftestView, Ring3CompilerStatusView, Ring3FaultProbeKind, build_ring3_fault_elf,
    write_ring3_compiler_status_json_into, write_ring3_selftest_json_into,
};
#[cfg(feature = "wgpu-custom")]
use cranos_runtime::ring3_shader_compiler::{RING3_NAK_OUTPUT_PATH, Ring3CompilerInvocationPlan};
use cranos_runtime::shader_handles::fnv1a64;
#[cfg(feature = "wgpu-custom")]
use cranos_runtime::shader_handles::parse_crnv;
#[cfg(feature = "wgpu-custom")]
use cranos_runtime::wgsl_pipeline::{ShaderStage, WgslPipelineError};
use cranos_runtime::worker::{Workspace, worker_image};

use crate::sync::SpinMutex;
use crate::worker::{HeadlessProcess, WorkerConfig, WorkerOutcome};
use crate::{build_service, cpu, process};

struct CachedCompilerElf {
    source_path: &'static str,
    bytes: Arc<[u8]>,
    fnv1a64: u64,
}

static COMPILER_ELF_CACHE: SpinMutex<Option<CachedCompilerElf>> = SpinMutex::new(None);
static RING3_NAK_RUNS: AtomicU64 = AtomicU64::new(0);
static RING3_NAK_SUCCEEDED: AtomicU64 = AtomicU64::new(0);
static RING3_NAK_FAULTS: AtomicU64 = AtomicU64::new(0);
static RING3_NAK_TIMEOUTS: AtomicU64 = AtomicU64::new(0);
static RING3_NAK_LAST_CPU_NS: AtomicU64 = AtomicU64::new(0);
static RING3_NAK_LAST_PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);
static RING3_NAK_LAST_SYSCALLS: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "wgpu-custom")]
pub struct Ring3CompileOutput {
    pub crnv: Vec<u8>,
    pub ring3_bytes_before: u64,
    pub ring3_bytes_after: u64,
}

fn read_candidate_elf(path: &str) -> Result<Vec<u8>, String> {
    if path.contains(':') {
        crate::ext4::read_file_all(path, RING3_NAK_MAX_ELF_BYTES)
    } else {
        crate::fat32::read_file(path, RING3_NAK_MAX_ELF_BYTES).map_err(|e| {
            let mut msg = String::with_capacity(14 + path.len() + 24);
            msg.push_str("fat32 read ");
            msg.push_str(path);
            msg.push_str(": ");
            let _ = core::fmt::write(&mut msg, format_args!("{e}"));
            msg
        })
    }
}

fn load_or_probe_compiler_elf() -> Option<(&'static str, Arc<[u8]>, u64)> {
    {
        let guard = COMPILER_ELF_CACHE.lock();
        if let Some(cached) = guard.as_ref() {
            return Some((
                cached.source_path,
                Arc::clone(&cached.bytes),
                cached.fnv1a64,
            ));
        }
    }
    for path in RING3_NAK_CANDIDATE_PATHS {
        let Ok(raw) = read_candidate_elf(path) else {
            continue;
        };
        if worker_image(&raw).is_err() {
            crate::kprintln!("[ring3-nak] rejecting invalid ELF at {}", path);
            continue;
        }
        let digest = fnv1a64(&raw);
        let shared: Arc<[u8]> = Arc::from(raw);
        let mut guard = COMPILER_ELF_CACHE.lock();
        let entry = guard.get_or_insert_with(|| CachedCompilerElf {
            source_path: path,
            bytes: Arc::clone(&shared),
            fnv1a64: digest,
        });
        return Some((entry.source_path, Arc::clone(&entry.bytes), entry.fnv1a64));
    }
    None
}

#[cfg(feature = "wgpu-custom")]
pub fn is_installed() -> bool {
    load_or_probe_compiler_elf().is_some()
}

fn run_isolated_ring3(
    elf: &[u8],
    cfg: WorkerConfig,
    workspace: &mut Workspace,
    wall_timeout_ns: u64,
) -> Result<WorkerOutcome, String> {
    let mut proc = HeadlessProcess::load(elf, cfg)?;
    let wall_start = cpu::now_nanos();
    let (exit_code, fault_vector, fault_rip) = loop {
        match proc.step(workspace, RING3_NAK_SLICE_MS)? {
            Some(done) => break done,
            None => {
                if cpu::now_nanos().saturating_sub(wall_start) >= wall_timeout_ns {
                    break (-1, Some(0x40), 0);
                }
            }
        }
    };
    Ok(proc
        .finish_driver_service(exit_code, fault_vector, fault_rip)
        .worker)
}

#[cfg(feature = "wgpu-custom")]
pub fn compile_spirv_ring3(
    target_sm: u32,
    stage: ShaderStage,
    entry: &str,
    spirv: &[u8],
    policy: Ring3CompilerPolicy,
) -> Result<Ring3CompileOutput, WgslPipelineError> {
    let plan = Ring3CompilerInvocationPlan::plan(target_sm, stage, entry, spirv, policy)?;
    let (_, elf, _) = load_or_probe_compiler_elf().ok_or_else(|| {
        WgslPipelineError::BuilderCompilationFailed(String::from(
            "standalone Ring-3 NAK compiler ELF is not installed",
        ))
    })?;

    let mut ws = Workspace::new(plan.policy.max_ws_files, plan.policy.max_ws_bytes);
    ws.insert_input(RING3_NAK_INPUT_PATH, spirv.to_vec())
        .map_err(|_| {
            WgslPipelineError::BuilderCompilationFailed(String::from(
                "failed to stage SPIR-V input in Ring-3 compiler workspace",
            ))
        })?;

    let cfg = WorkerConfig {
        args: plan.args,
        env: Vec::new(),
        stdin: Vec::new(),
        memory_limit: plan.policy.memory_limit,
        stack_len: plan.policy.stack_len,
        time_budget_ns: plan.policy.timeout_ns,
        depth: RING3_NAK_NO_SPAWN_DEPTH,
    };

    RING3_NAK_RUNS.fetch_add(1, Ordering::Relaxed);
    let ring3_bytes_before = process::allocated() as u64;
    let boots_before = build_service::linux_guest_boots();

    let outcome = run_isolated_ring3(&elf, cfg, &mut ws, plan.policy.timeout_ns)
        .map_err(WgslPipelineError::BuilderCompilationFailed);

    // `HeadlessProcess` is already dropped inside `run_isolated_ring3` via `finish()`.
    let ring3_bytes_after = process::allocated() as u64;
    let boots_after = build_service::linux_guest_boots();

    let out = outcome?;
    RING3_NAK_LAST_CPU_NS.store(out.cpu_ns, Ordering::Relaxed);
    RING3_NAK_LAST_PEAK_BYTES.store(out.peak_bytes, Ordering::Relaxed);
    RING3_NAK_LAST_SYSCALLS.store(out.syscalls, Ordering::Relaxed);

    if ring3_bytes_after != ring3_bytes_before {
        return Err(WgslPipelineError::BuilderCompilationFailed(String::from(
            "Ring-3 shader compiler leaked process pages on teardown",
        )));
    }
    if boots_after != boots_before {
        return Err(WgslPipelineError::BuilderCompilationFailed(String::from(
            "unexpected Linux guest boot during Ring-3 shader compilation",
        )));
    }

    if let Some(vec) = out.fault_vector {
        if vec == 0x40 {
            RING3_NAK_TIMEOUTS.fetch_add(1, Ordering::Relaxed);
            return Err(WgslPipelineError::BuilderCompilationFailed(String::from(
                "Ring-3 NAK compiler timed out and was cleanly reaped",
            )));
        }
        RING3_NAK_FAULTS.fetch_add(1, Ordering::Relaxed);
        let mut msg = String::with_capacity(96);
        let _ = core::fmt::write(
            &mut msg,
            format_args!(
                "Ring-3 NAK compiler faulted (vector={} rip={:#x}) and was cleanly reaped",
                vec, out.fault_rip
            ),
        );
        return Err(WgslPipelineError::BuilderCompilationFailed(msg));
    }

    if out.exit_code != 0 {
        let stderr_tail_start = out.stderr.len().saturating_sub(256);
        let stderr_tail = core::str::from_utf8(&out.stderr[stderr_tail_start..]).unwrap_or("");
        let mut msg = String::with_capacity(64 + stderr_tail.len());
        let _ = core::fmt::write(
            &mut msg,
            format_args!(
                "Ring-3 NAK compiler exited with status {}: {}",
                out.exit_code,
                stderr_tail.trim()
            ),
        );
        return Err(WgslPipelineError::BuilderCompilationFailed(msg));
    }

    let crnv = ws.get(RING3_NAK_OUTPUT_PATH).ok_or_else(|| {
        WgslPipelineError::BuilderCompilationFailed(String::from(
            "Ring-3 NAK compiler did not emit stage.crnv",
        ))
    })?;
    if crnv.len() > plan.policy.max_crnv_bytes {
        return Err(WgslPipelineError::BuilderCompilationFailed(String::from(
            "Ring-3 NAK compiler CRNV output exceeded size cap",
        )));
    }
    let parsed = parse_crnv(crnv).ok_or_else(|| {
        WgslPipelineError::BuilderCompilationFailed(String::from(
            "Ring-3 NAK compiler emitted malformed CRNV binary",
        ))
    })?;
    if parsed.sm != target_sm {
        let mut msg = String::with_capacity(64);
        msg.push_str("Ring-3 NAK compiler emitted CRNV for sm_");
        write_u64_dec_into(&mut msg, u64::from(parsed.sm));
        msg.push_str(" instead of requested sm_");
        write_u64_dec_into(&mut msg, u64::from(target_sm));
        return Err(WgslPipelineError::BuilderCompilationFailed(msg));
    }

    RING3_NAK_SUCCEEDED.fetch_add(1, Ordering::Relaxed);
    Ok(Ring3CompileOutput {
        crnv: crnv.to_vec(),
        ring3_bytes_before,
        ring3_bytes_after,
    })
}

pub fn status_json() -> String {
    let (installed, source_path, elf_bytes, elf_fnv1a64) = match load_or_probe_compiler_elf() {
        Some((path, elf, digest)) => (true, path, elf.len(), digest),
        None => (false, "", 0, 0),
    };
    let policy = Ring3CompilerPolicy::default();
    let mut out = String::with_capacity(420);
    write_ring3_compiler_status_json_into(
        &mut out,
        &Ring3CompilerStatusView {
            installed,
            source_path,
            elf_bytes,
            elf_fnv1a64,
            runs: RING3_NAK_RUNS.load(Ordering::Relaxed),
            succeeded: RING3_NAK_SUCCEEDED.load(Ordering::Relaxed),
            faults: RING3_NAK_FAULTS.load(Ordering::Relaxed),
            timeouts: RING3_NAK_TIMEOUTS.load(Ordering::Relaxed),
            last_cpu_ns: RING3_NAK_LAST_CPU_NS.load(Ordering::Relaxed),
            last_peak_bytes: RING3_NAK_LAST_PEAK_BYTES.load(Ordering::Relaxed),
            last_syscalls: RING3_NAK_LAST_SYSCALLS.load(Ordering::Relaxed),
            linux_guest_boots: build_service::linux_guest_boots(),
            ring3_allocated_bytes: process::allocated(),
            memory_limit: policy.memory_limit,
            timeout_ms: policy.timeout_ns / 1_000_000,
        },
    );
    out
}

// Exercises all six standalone Ring-3 fault, timeout, and capability-denial containment probes
// inside isolated `HeadlessProcess` instances, proving zero leaked pages and zero guest boots.
pub fn run_fault_recovery_selftest_json() -> (bool, String) {
    let policy = Ring3CompilerPolicy::default();
    let allocated_before = process::allocated();
    let boots_before = build_service::linux_guest_boots();

    let mut probes_passed = 0u32;
    let mut ud2_vector = 0u64;
    let mut pf_vector = 0u64;
    let mut timeout_vector = 0u64;
    let mut path_escape_denied = false;
    let mut drv_op_denied = false;
    let mut spawn_denied = false;

    for kind in Ring3FaultProbeKind::ALL {
        let elf = build_ring3_fault_elf(kind);
        let timeout_ns = if kind == Ring3FaultProbeKind::InfiniteLoop {
            RING3_NAK_MIN_TIMEOUT_NS
        } else {
            1_000_000_000
        };
        let cfg = WorkerConfig {
            args: Vec::new(),
            env: Vec::new(),
            stdin: Vec::new(),
            memory_limit: policy.memory_limit,
            stack_len: policy.stack_len,
            time_budget_ns: timeout_ns,
            depth: RING3_NAK_NO_SPAWN_DEPTH,
        };
        let mut ws = Workspace::new(policy.max_ws_files, policy.max_ws_bytes);
        let _ = ws.insert_input(RING3_NAK_INPUT_PATH, Vec::from(&b"spv"[..]));
        let before_one = process::allocated();
        let res = run_isolated_ring3(&elf, cfg, &mut ws, timeout_ns);
        let after_one = process::allocated();
        let no_leak = before_one == after_one;

        if let Ok(out) = res {
            match kind {
                Ring3FaultProbeKind::Ud2 => {
                    ud2_vector = out.fault_vector.unwrap_or(0);
                    if no_leak && ud2_vector == 6 {
                        probes_passed += 1;
                    }
                }
                Ring3FaultProbeKind::NullDeref => {
                    pf_vector = out.fault_vector.unwrap_or(0);
                    if no_leak && pf_vector == 14 {
                        probes_passed += 1;
                    }
                }
                Ring3FaultProbeKind::InfiniteLoop => {
                    timeout_vector = out.fault_vector.unwrap_or(0);
                    if no_leak && timeout_vector == 0x40 {
                        probes_passed += 1;
                    }
                }
                Ring3FaultProbeKind::PathEscapeOpen => {
                    path_escape_denied =
                        no_leak && out.fault_vector.is_none() && out.exit_code == 0;
                    if path_escape_denied {
                        probes_passed += 1;
                    }
                }
                Ring3FaultProbeKind::ForbiddenDrvOp => {
                    drv_op_denied = no_leak && out.fault_vector.is_none() && out.exit_code == 0;
                    if drv_op_denied {
                        probes_passed += 1;
                    }
                }
                Ring3FaultProbeKind::ForbiddenSpawn => {
                    spawn_denied = no_leak && out.fault_vector.is_none() && out.exit_code == 0;
                    if spawn_denied {
                        probes_passed += 1;
                    }
                }
            }
        }
    }

    let allocated_after = process::allocated();
    let boots_after = build_service::linux_guest_boots();
    let total = Ring3FaultProbeKind::ALL.len() as u32;
    let ok = probes_passed == total
        && allocated_after == allocated_before
        && boots_after == boots_before;

    let mut out = String::with_capacity(320);
    write_ring3_selftest_json_into(
        &mut out,
        &Ring3CompilerSelftestView {
            ok,
            probes_passed,
            probes_total: total,
            ud2_vector,
            pf_vector,
            timeout_vector,
            path_escape_denied,
            drv_op_denied,
            spawn_denied,
            allocated_before,
            allocated_after,
            linux_guest_boots_before: boots_before,
            linux_guest_boots_after: boots_after,
        },
    );
    (ok, out)
}
