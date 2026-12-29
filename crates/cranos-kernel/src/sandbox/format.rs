use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_session_docs_hotpath::{
    SandboxFaultView, SandboxResultView, SandboxRunView, clean_asm_source_into,
    decode_sandbox_pf_error_into, format_bytes_hex_spaced_into, format_sandbox_result_json_into,
    format_sandbox_summary_into, sandbox_patch_hint,
};

use super::layout::{
    SANDBOX_CODE_SIZE, SANDBOX_FAULTS, SANDBOX_NX_ENABLED, SANDBOX_RUNS, SandboxError, SandboxRun,
    is_ready,
};
use crate::idt::FaultInfo;
use crate::ring0;
use crate::smp;

/// Strips `;` comment text from multi-line assembly and joins non-empty statements with `; `.
pub fn clean_asm_source(src: &str) -> String {
    let mut out = String::new();
    clean_asm_source_into(src, &mut out);
    out
}

/// Validates and assembles Ring-3 x86_64 source without touching executable sandbox memory.
/// Returns the assembled byte length on success so callers can swap active artifacts atomically.
pub fn validate_x86_ring3(source: &str) -> Result<usize, String> {
    let joined = clean_asm_source(source);
    if joined.is_empty() {
        return Err(String::from("assembly source contains no instructions"));
    }
    let bytes = ring0::assemble_x86_64(&joined)?;
    if bytes.len() > SANDBOX_CODE_SIZE - 32 {
        return Err(String::from(
            "assembled code exceeds 64 KiB Ring-3 code region",
        ));
    }
    Ok(bytes.len())
}

pub fn summary_line() -> String {
    let mut out = String::with_capacity(64);
    format_sandbox_summary_into(
        is_ready(),
        SANDBOX_NX_ENABLED.load(Ordering::Relaxed),
        smp::lapic_timer_ready(),
        SANDBOX_RUNS.load(Ordering::Relaxed),
        SANDBOX_FAULTS.load(Ordering::Relaxed),
        &mut out,
    );
    out
}

pub(super) fn decode_pf_error(err: u64, cr2: u64) -> String {
    let mut out = String::with_capacity(64);
    decode_sandbox_pf_error_into(err, cr2, &mut out);
    out
}

pub(super) fn build_patch_hint(fault: &FaultInfo, pf_reason: &str) -> String {
    String::from(sandbox_patch_hint(
        fault.vector,
        fault.error_code,
        pf_reason,
    ))
}

pub(super) fn format_bytes_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(3));
    format_bytes_hex_spaced_into(bytes, &mut out);
    out
}

/// Formats a `SandboxResult` as structured JSON suitable for `POST /sandbox` and self-healing
/// agent fault-to-patch loops.
pub fn format_result_json(res: &Result<SandboxRun, SandboxError>) -> String {
    let view = match res {
        Ok(r) => SandboxResultView::Ok(SandboxRunView {
            nx_enabled: SANDBOX_NX_ENABLED.load(Ordering::Relaxed),
            rax: r.rax,
            elapsed_ns: r.elapsed_ns,
            code_bytes: r.code_bytes,
            code_va: r.code_va,
            scratch_va: r.scratch_va,
            scratch_nonzero_qwords: &r.scratch_nonzero_qwords,
        }),
        Err(SandboxError::NotReady(msg)) => SandboxResultView::NotReady(msg),
        Err(SandboxError::Assemble(msg)) => SandboxResultView::Assemble(msg),
        Err(SandboxError::Fault(f)) => SandboxResultView::Fault(SandboxFaultView {
            vector: f.fault.vector,
            vector_name: f.fault.vector_name(),
            error_code: f.fault.error_code,
            pf_reason: &f.pf_reason,
            rip: f.fault.rip,
            code_offset: f.code_offset,
            faulting_bytes_hex: &f.faulting_bytes_hex,
            cr2: f.fault.cr2,
            rsp: f.fault.rsp,
            rax: f.fault.rax,
            rbx: f.fault.rbx,
            rcx: f.fault.rcx,
            rdx: f.fault.rdx,
            rsi: f.fault.rsi,
            rdi: f.fault.rdi,
            elapsed_ns: f.elapsed_ns,
            code_bytes: f.code_bytes,
            patch_hint: &f.patch_hint,
        }),
    };
    let mut out = String::with_capacity(384);
    format_sandbox_result_json_into(&view, &mut out);
    out
}
