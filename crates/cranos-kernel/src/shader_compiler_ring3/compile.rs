use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::write_u64_dec_into;
use cranos_runtime::ring3_shader_compiler::{
    RING3_NAK_INPUT_PATH, RING3_NAK_NO_SPAWN_DEPTH, RING3_NAK_OUTPUT_PATH,
    Ring3CompilerInvocationPlan, Ring3CompilerPolicy,
};
use cranos_runtime::shader_handles::parse_crnv;
use cranos_runtime::wgsl_pipeline::{ShaderStage, WgslPipelineError};
use cranos_runtime::worker::Workspace;

use crate::worker::WorkerConfig;
use crate::{build_service, process};

use super::cache::{
    RING3_NAK_FAULTS, RING3_NAK_LAST_CPU_NS, RING3_NAK_LAST_PEAK_BYTES, RING3_NAK_LAST_SYSCALLS,
    RING3_NAK_RUNS, RING3_NAK_SUCCEEDED, RING3_NAK_TIMEOUTS, load_or_probe_compiler_elf,
};
use super::runner::run_isolated_ring3;

pub struct Ring3CompileOutput {
    pub crnv: Vec<u8>,
    pub ring3_bytes_before: u64,
    pub ring3_bytes_after: u64,
}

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
