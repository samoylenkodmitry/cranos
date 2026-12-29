use alloc::string::String;

use crate::build_service;
use crate::elf_loader;
use cranos_runtime::builder::BuildBackend;
use cranos_runtime::generated_app::{
    AppRights, CandidateSpec, FakeClock, LeafBackendKind, MAX_LEAF_ARGS, PreviewInteraction,
    PreviewServices, RecordedTelemetry, parse_leaf_args_json_into, push_sha256_hex_into,
};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    push_i64_dec, write_compose_app_not_found_into,
};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::preview_diagnostic_string;
use cranos_runtime::wgsl_pipeline::json_escape_into;

use super::super::evaluator::KernelComposeEvaluator;
use super::super::registry::{MANAGER, now_ms, persist_to_ram, sanitize_name};
use super::format::{
    leaf_err_json, push_leaf_mismatch_json_into, push_leaf_receipt_json_into, push_u64_dec,
};
use super::runner::KernelRing3LeafRunner;

/// Registers and commits a CranScript app for pure-leaf baseline evaluation and parity switching.
pub fn leaf_register_json(body: &str) -> (bool, String) {
    let Some(name) = crate::tools::extract_json_str(body, "app")
        .or_else(|| crate::tools::extract_json_str(body, "name"))
    else {
        return (false, leaf_err_json("missing 'app'"));
    };
    let Some(code) = crate::tools::extract_json_str(body, "code") else {
        return (false, leaf_err_json("missing 'code'"));
    };
    let title = crate::tools::extract_json_str(body, "title");
    let clean = match sanitize_name(&name) {
        Ok(c) => c,
        Err(e) => return (false, leaf_err_json(&e)),
    };
    let mut mgr_guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let mgr = &mut *mgr_guard;
    let mut services = PreviewServices::new(
        AppRights::standard_ui(),
        FakeClock::new(now_ms()),
        RecordedTelemetry::default(),
    );
    let verified = {
        let mut evaluator = KernelComposeEvaluator::for_preview(&mut mgr.program_cache);
        match mgr.registry.stage_candidate(
            CandidateSpec {
                name: &clean,
                title: title.as_deref().unwrap_or(&clean),
                code: &code,
                schema_version: 1,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::Passive,
            },
            &mut evaluator,
            &mut services,
        ) {
            Ok(v) => v,
            Err(diag) => return (false, leaf_err_json(&preview_diagnostic_string(&diag))),
        }
    };
    match mgr.registry.commit_candidate(verified, persist_to_ram) {
        Ok(receipt) => {
            let mut out = String::with_capacity(96 + clean.len());
            out.push_str("{\"ok\":true,\"app\":\"");
            json_escape_into(&clean, &mut out);
            out.push_str("\",\"revision\":");
            push_u64_dec(&mut out, receipt.revision_id.0);
            out.push_str("}\n");
            (true, out)
        }
        Err(diag) => (false, leaf_err_json(&preview_diagnostic_string(&diag))),
    }
}

/// Evaluates a pure leaf function through the active backend (recording samples on CranScript,
/// or executing the promoted Ring-3 ELF after parity switch).
pub fn leaf_eval_json(body: &str) -> (bool, String) {
    let Some(app_raw) = crate::tools::extract_json_str(body, "app")
        .or_else(|| crate::tools::extract_json_str(body, "name"))
    else {
        return (false, leaf_err_json("missing 'app'"));
    };
    let Some(func) = crate::tools::extract_json_str(body, "func") else {
        return (false, leaf_err_json("missing 'func'"));
    };
    let clean = match sanitize_name(&app_raw) {
        Ok(c) => c,
        Err(e) => return (false, leaf_err_json(&e)),
    };
    let mut args = [0i64; MAX_LEAF_ARGS];
    let argc = match parse_leaf_args_json_into(body, &mut args) {
        Ok(n) => n,
        Err(diag) => return (false, leaf_err_json(&preview_diagnostic_string(&diag))),
    };
    let mut mgr_guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let mgr = &mut *mgr_guard;
    let mut evaluator = KernelComposeEvaluator::for_live(&mut mgr.program_cache);
    let mut runner = KernelRing3LeafRunner;
    match mgr
        .registry
        .invoke_leaf(&clean, &func, &args[..argc], &mut evaluator, &mut runner)
    {
        Ok((value, backend)) => {
            let status = mgr.registry.leaf_backend_status(&clean, &func);
            let samples = status.as_ref().map_or(0, |s| s.recorded_samples);
            let mut out = String::with_capacity(192);
            out.push_str("{\"ok\":true,\"value\":");
            push_i64_dec(&mut out, value);
            out.push_str(",\"backend\":\"");
            out.push_str(backend.as_str());
            out.push_str("\",\"samples\":");
            push_u64_dec(&mut out, samples as u64);
            if let Some(sha) = status.and_then(|s| s.artifact_sha256) {
                out.push_str(",\"sha256\":\"");
                push_sha256_hex_into(&sha, &mut out);
                out.push('"');
            }
            out.push_str("}\n");
            (true, out)
        }
        Err(diag) => (false, leaf_err_json(&preview_diagnostic_string(&diag))),
    }
}

/// Verifies a compiled Ring-3 ELF64 leaf across every recorded CranScript baseline sample and
/// atomically promotes it only on 100% bit-for-bit parity.
pub fn leaf_promote_json(body: &str) -> (bool, String) {
    let Some(app_raw) = crate::tools::extract_json_str(body, "app")
        .or_else(|| crate::tools::extract_json_str(body, "name"))
    else {
        return (false, leaf_err_json("missing 'app'"));
    };
    let Some(func) = crate::tools::extract_json_str(body, "func") else {
        return (false, leaf_err_json("missing 'func'"));
    };
    let Some(elf_hex) = crate::tools::extract_json_str(body, "elf_hex") else {
        return (false, leaf_err_json("missing 'elf_hex'"));
    };
    let clean = match sanitize_name(&app_raw) {
        Ok(c) => c,
        Err(e) => return (false, leaf_err_json(&e)),
    };
    let backend_raw = crate::tools::extract_json_str(body, "backend");
    let build_backend =
        match BuildBackend::resolve(backend_raw.as_deref(), build_service::default_backend()) {
            Ok(b) => b,
            Err(e) => return (false, leaf_err_json(&e)),
        };
    let elf = match elf_loader::decode_hex(&elf_hex) {
        Ok(bytes) => bytes,
        Err(e) => return (false, leaf_err_json(&e)),
    };
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let mut runner = KernelRing3LeafRunner;
    match mgr
        .registry
        .verify_and_promote_leaf(&clean, &func, build_backend, elf, &mut runner)
    {
        Ok(receipt) => {
            let mut out = String::with_capacity(256);
            push_leaf_receipt_json_into(&receipt, &mut out);
            (true, out)
        }
        Err(mismatch) => {
            let active = mgr
                .registry
                .leaf_backend_status(&clean, &func)
                .map_or(LeafBackendKind::CranScript, |s| s.active_backend);
            let mut out = String::with_capacity(256);
            push_leaf_mismatch_json_into(active, &mismatch, &mut out);
            (false, out)
        }
    }
}

/// Rolls a pure leaf computation back to the original CranScript backend.
pub fn leaf_rollback_json(body: &str) -> (bool, String) {
    let Some(app_raw) = crate::tools::extract_json_str(body, "app")
        .or_else(|| crate::tools::extract_json_str(body, "name"))
    else {
        return (false, leaf_err_json("missing 'app'"));
    };
    let Some(func) = crate::tools::extract_json_str(body, "func") else {
        return (false, leaf_err_json("missing 'func'"));
    };
    let clean = match sanitize_name(&app_raw) {
        Ok(c) => c,
        Err(e) => return (false, leaf_err_json(&e)),
    };
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    match mgr.registry.rollback_leaf_backend(&clean, &func) {
        Ok(active) => {
            let mut out = String::with_capacity(96);
            out.push_str("{\"ok\":true,\"active_backend\":\"");
            out.push_str(active.as_str());
            out.push_str("\"}\n");
            (true, out)
        }
        Err(diag) => (false, leaf_err_json(&preview_diagnostic_string(&diag))),
    }
}

/// Returns the active backend and parity receipt metadata for `(app, func)`.
pub fn leaf_status_json(app_raw: &str, func: &str) -> (bool, String) {
    let clean = match sanitize_name(app_raw) {
        Ok(c) => c,
        Err(e) => return (false, leaf_err_json(&e)),
    };
    let mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(st) = mgr.registry.leaf_backend_status(&clean, func.trim()) else {
        let mut msg = String::with_capacity(32 + clean.len());
        write_compose_app_not_found_into(&mut msg, &clean);
        return (false, leaf_err_json(&msg));
    };
    let mut out = String::with_capacity(256);
    out.push_str("{\"ok\":true,\"active_backend\":\"");
    out.push_str(st.active_backend.as_str());
    out.push_str("\",\"recorded_samples\":");
    push_u64_dec(&mut out, st.recorded_samples as u64);
    out.push_str(",\"samples_verified\":");
    push_u64_dec(&mut out, st.samples_verified as u64);
    out.push_str(",\"elf_bytes\":");
    push_u64_dec(&mut out, st.elf_bytes as u64);
    out.push_str(",\"rollback_available\":");
    out.push_str(if st.rollback_available {
        "true"
    } else {
        "false"
    });
    if let Some(b) = st.promoted_backend {
        out.push_str(",\"build_backend\":\"");
        out.push_str(b.as_str());
        out.push('"');
    }
    if let Some(sha) = st.artifact_sha256 {
        out.push_str(",\"sha256\":\"");
        push_sha256_hex_into(&sha, &mut out);
        out.push('"');
    }
    if let Some(ref mismatch) = st.last_mismatch {
        out.push_str(",\"last_mismatch\":\"");
        json_escape_into(mismatch, &mut out);
        out.push('"');
    }
    out.push_str("}\n");
    (true, out)
}
