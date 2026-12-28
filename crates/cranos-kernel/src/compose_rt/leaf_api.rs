use alloc::string::String;

use crate::build_service;
use crate::elf_loader;
use crate::sandbox::SandboxError;
use cranos_runtime::builder::BuildBackend;
#[cfg(feature = "wgpu-custom")]
use cranos_runtime::generated_app::AppEvaluator;
use cranos_runtime::generated_app::{
    AppRights, CandidateSpec, FakeClock, LeafBackendKind, LeafExecError, LeafParityMismatch,
    LeafParityReceipt, LeafSandboxRunner, MAX_LEAF_ARGS, MAX_LEAF_ELF_BYTES, PreviewInteraction,
    PreviewServices, RecordedTelemetry, parse_leaf_args_json_into, push_sha256_hex_into,
    validate_pure_cranscript_leaf, wrap_pure_rust_leaf_source,
};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    push_i64_dec, write_compose_app_not_found_into,
};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::preview_diagnostic_string;
use cranos_runtime::wgsl_pipeline::json_escape_into;

use super::evaluator::KernelComposeEvaluator;
#[cfg(feature = "wgpu-custom")]
use super::registry::ensure_app_registered;
use super::registry::{MANAGER, now_ms, persist_to_ram, sanitize_name};

const BUILD_LEAF_SH: &[u8] = include_bytes!("../../../../scripts/build_rust_app.sh");

pub(super) struct KernelRing3LeafRunner;

impl LeafSandboxRunner for KernelRing3LeafRunner {
    fn validate_elf(&self, elf: &[u8]) -> Result<(), LeafExecError> {
        elf_loader::parse_and_validate(elf)
            .map(|_| ())
            .map_err(LeafExecError::ElfRejected)
    }

    fn run_leaf(&mut self, elf: &[u8], args: [u64; MAX_LEAF_ARGS]) -> Result<u64, LeafExecError> {
        match elf_loader::exec_elf64(elf, args[0], args[1], args[2], args[3], 250) {
            Ok(run) => Ok(run.rax),
            Err(SandboxError::Fault(fault)) => {
                if fault.fault.vector == 0x40 {
                    Err(LeafExecError::Timeout)
                } else {
                    Err(LeafExecError::Fault {
                        vector: fault.fault.vector as u8,
                        message: String::from(fault.fault.vector_name()),
                    })
                }
            }
            Err(SandboxError::Assemble(msg)) => Err(LeafExecError::ElfRejected(msg)),
            Err(SandboxError::NotReady(msg)) => Err(LeafExecError::InvalidAbi(String::from(msg))),
        }
    }
}

/// Validated compilation payload prepared before launching the disposable or native Rust builder.
pub struct PreparedLeafBuild {
    app_name: String,
    function_name: String,
    wrapped_rust_source: String,
}

/// Validates pure-leaf eligibility, non-empty recorded samples, and safe Rust wrapper generation
/// before allocating a builder slot.
pub fn prepare_leaf_compile(
    app_name: &str,
    function_name: &str,
    rust_fn_source: &str,
    arg_count: u8,
) -> Result<PreparedLeafBuild, String> {
    let clean_app = sanitize_name(app_name)?;
    let clean_fn = function_name.trim();
    {
        let mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
        let app = mgr.registry.app(&clean_app).ok_or_else(|| {
            let mut msg = String::with_capacity(32 + clean_app.len());
            write_compose_app_not_found_into(&mut msg, &clean_app);
            msg
        })?;
        validate_pure_cranscript_leaf(&app.current.code, clean_fn).map_err(|m| {
            let mut s = String::new();
            let _ = core::fmt::write(&mut s, format_args!("{m}"));
            s
        })?;
        if mgr.registry.leaf_samples(&clean_app, clean_fn).is_empty() {
            return Err(String::from(
                "cannot switch backend without at least one recorded baseline sample",
            ));
        }
    }
    let wrapped = wrap_pure_rust_leaf_source(rust_fn_source, arg_count).map_err(|m| {
        let mut s = String::new();
        let _ = core::fmt::write(&mut s, format_args!("{m}"));
        s
    })?;
    Ok(PreparedLeafBuild {
        app_name: clean_app,
        function_name: String::from(clean_fn),
        wrapped_rust_source: wrapped,
    })
}

fn push_u64_dec(out: &mut String, mut value: u64) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (value % 10) as u8;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

fn push_leaf_receipt_json_into(receipt: &LeafParityReceipt, out: &mut String) {
    out.push_str("{\"ok\":true,\"switched\":true,\"app\":\"");
    json_escape_into(&receipt.app_name, out);
    out.push_str("\",\"func\":\"");
    json_escape_into(&receipt.function_name, out);
    out.push_str("\",\"active_backend\":\"");
    out.push_str(receipt.active_backend.as_str());
    out.push_str("\",\"build_backend\":\"");
    out.push_str(receipt.build_backend.as_str());
    out.push_str("\",\"samples_verified\":");
    push_u64_dec(out, receipt.samples_verified as u64);
    out.push_str(",\"elf_bytes\":");
    push_u64_dec(out, receipt.elf_bytes as u64);
    out.push_str(",\"parity_passed\":");
    out.push_str(if receipt.parity_passed {
        "true"
    } else {
        "false"
    });
    out.push_str(",\"sha256\":\"");
    push_sha256_hex_into(&receipt.artifact_sha256, out);
    out.push_str("\"}\n");
}

fn push_leaf_mismatch_json_into(
    active_backend: LeafBackendKind,
    mismatch: &LeafParityMismatch,
    out: &mut String,
) {
    let mut reason = String::new();
    let _ = core::fmt::write(&mut reason, format_args!("{mismatch}"));
    out.push_str("{\"ok\":false,\"switched\":false,\"active_backend\":\"");
    out.push_str(active_backend.as_str());
    out.push_str("\",\"code\":\"");
    out.push_str(mismatch.code());
    out.push_str("\",\"reason\":\"");
    json_escape_into(&reason, out);
    out.push('"');
    match mismatch {
        LeafParityMismatch::OutputMismatch {
            sample_index,
            expected,
            actual,
            ..
        } => {
            out.push_str(",\"sample_index\":");
            push_u64_dec(out, *sample_index as u64);
            out.push_str(",\"expected\":");
            push_i64_dec(out, *expected);
            out.push_str(",\"actual\":");
            push_i64_dec(out, *actual);
        }
        LeafParityMismatch::SandboxFault {
            sample_index,
            error,
            ..
        } => {
            out.push_str(",\"sample_index\":");
            push_u64_dec(out, *sample_index as u64);
            if let LeafExecError::Fault { vector, .. } = error {
                out.push_str(",\"fault_vector\":");
                push_u64_dec(out, u64::from(*vector));
            }
        }
        _ => {}
    }
    out.push_str("}\n");
}

fn leaf_err_json(msg: &str) -> String {
    let mut out = String::with_capacity(32 + msg.len());
    out.push_str("{\"ok\":false,\"error\":\"");
    json_escape_into(msg, &mut out);
    out.push_str("\"}\n");
    out
}

/// Compiles a prepared pure Rust leaf via the disposable Linux or native builder, verifies
/// 100% sample parity in hardware Ring-3 `W^X` isolation, and switches backends only on parity.
pub async fn compile_and_promote_leaf(
    build_id: u64,
    backend: BuildBackend,
    prepared: PreparedLeafBuild,
) -> Result<String, String> {
    let linux_files = [
        (".cmd.sh", BUILD_LEAF_SH),
        ("app.rs", prepared.wrapped_rust_source.as_bytes()),
    ];
    let native_files = [("app.rs", prepared.wrapped_rust_source.as_bytes())];
    let files: &[(&str, &[u8])] = match backend {
        BuildBackend::LinuxGuest => &linux_files,
        BuildBackend::NativeProcess => &native_files,
    };
    let exec =
        build_service::run_workspace(build_service::WorkspaceRequest::sandbox_app(backend, files))
            .await?;
    let elf = exec
        .out_files
        .into_iter()
        .find(|(name, _)| name == "app.elf")
        .map(|(_, bytes)| bytes)
        .ok_or_else(|| String::from("builder produced no app.elf"))?;
    if elf.len() > MAX_LEAF_ELF_BYTES {
        return Err(String::from("leaf ELF exceeds 128 KiB Ring-3 ceiling"));
    }
    let mut mgr = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
    let mut runner = KernelRing3LeafRunner;
    match mgr.registry.verify_and_promote_leaf(
        &prepared.app_name,
        &prepared.function_name,
        backend,
        elf,
        &mut runner,
    ) {
        Ok(receipt) => {
            crate::kprintln!(
                "[leaf] build={} promoted {}.{} backend={} samples={} bytes={}",
                build_id,
                receipt.app_name,
                receipt.function_name,
                receipt.build_backend.as_str(),
                receipt.samples_verified,
                receipt.elf_bytes
            );
            let mut out = String::with_capacity(256);
            push_leaf_receipt_json_into(&receipt, &mut out);
            Ok(out)
        }
        Err(mismatch) => {
            let active = mgr
                .registry
                .leaf_backend_status(&prepared.app_name, &prepared.function_name)
                .map_or(LeafBackendKind::CranScript, |s| s.active_backend);
            let mut out = String::with_capacity(256);
            push_leaf_mismatch_json_into(active, &mismatch, &mut out);
            Err(out)
        }
    }
}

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

pub fn render_app_shader_json(body: &str) -> (bool, String) {
    #[cfg(not(feature = "wgpu-custom"))]
    {
        let _ = body;
        (false, leaf_err_json("built without wgpu-custom feature"))
    }
    #[cfg(feature = "wgpu-custom")]
    {
        let width = crate::tools::extract_json_u64(body, "width").unwrap_or(64) as u32;
        let height = crate::tools::extract_json_u64(body, "height").unwrap_or(64) as u32;
        let requested_instance = crate::tools::extract_json_u64(body, "instance")
            .or_else(|| crate::tools::extract_json_u64(body, "instance_id"));
        let requested_surface = crate::tools::extract_json_u64(body, "surface")
            .or_else(|| crate::tools::extract_json_u64(body, "surface_id"));
        let requested_app = crate::tools::extract_json_str(body, "app")
            .or_else(|| crate::tools::extract_json_str(body, "name"));

        let (app_name, instance_id, surface_id, shader_handles) = {
            let mut mgr_guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
            let mgr = &mut *mgr_guard;
            let (app_name, app_id, rev_id, code, mut state, rights, instance_id, surface_id) =
                if let Some(inst_id) = requested_instance {
                    let Some(inst) = mgr
                        .registry
                        .instances()
                        .iter()
                        .find(|i| i.status().run == Some(inst_id))
                    else {
                        return (false, leaf_err_json("compose instance not found"));
                    };
                    let surf = inst.status().surface.unwrap_or(0);
                    if let Some(req_surf) = requested_surface
                        && req_surf != surf
                    {
                        return (
                            false,
                            leaf_err_json("surface_id does not match compose instance"),
                        );
                    }
                    (
                        inst.title.clone(),
                        inst.app_id,
                        inst.current_revision.id,
                        inst.current_revision.code.clone(),
                        inst.state.clone(),
                        inst.rights.clone(),
                        inst_id,
                        surf,
                    )
                } else if let Some(raw_app) = requested_app {
                    let clean = match sanitize_name(&raw_app) {
                        Ok(c) => c,
                        Err(e) => return (false, leaf_err_json(&e)),
                    };
                    if let Err(e) = ensure_app_registered(mgr, &clean) {
                        return (false, leaf_err_json(&e));
                    }
                    let app = mgr.registry.app(&clean).unwrap();
                    let surf = requested_surface.unwrap_or(0);
                    (
                        app.name.clone(),
                        app.id,
                        app.current.id,
                        app.current.code.clone(),
                        app.live_state.clone(),
                        app.rights.clone(),
                        0,
                        surf,
                    )
                } else {
                    return (
                        false,
                        leaf_err_json("missing 'instance' or 'app' parameter"),
                    );
                };

            let mut services = PreviewServices::new(
                rights,
                FakeClock::new(now_ms()),
                RecordedTelemetry::default(),
            );
            let mut evaluator = KernelComposeEvaluator::for_live(&mut mgr.program_cache);
            evaluator.bind_revision(app_id, rev_id);
            let eval_res = evaluator.eval_frame(&code, &mut state, &mut services);
            evaluator.unbind_revision();
            if let Err(diag) = eval_res {
                return (false, leaf_err_json(&preview_diagnostic_string(&diag)));
            }
            (
                app_name,
                instance_id,
                surface_id,
                evaluator.last_shader_handles,
            )
        };

        if surface_id == 0 {
            return (
                false,
                leaf_err_json("session shader render requires a non-zero surface_id"),
            );
        }
        if shader_handles.is_empty() {
            return (
                false,
                leaf_err_json("CranScript program emitted no ShaderRect nodes"),
            );
        }

        let mut last_rendered = None;
        for &hid in &shader_handles {
            match crate::wgpu_custom::render_session_shader_for_surface(
                surface_id, hid, width, height,
            ) {
                Ok(res) => last_rendered = Some(res),
                Err(err) => return (false, leaf_err_json(&err)),
            }
        }
        let Some(rendered) = last_rendered else {
            return (false, leaf_err_json("no shader rendered"));
        };
        let mut out = String::with_capacity(384);
        cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::write_session_shader_render_json_into(
            &mut out,
            &cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::SessionShaderRenderJsonView {
                app: &app_name,
                instance_id,
                surface_id: rendered.surface_id,
                handle_id: rendered.handle_id,
                compiler_id: rendered.compiler_id,
                sm: rendered.sm,
                crnv_bytes: rendered.crnv_bytes,
                width: rendered.width,
                height: rendered.height,
                non_blank_px: rendered.non_blank_px,
                unique_colors: rendered.unique_colors,
                corner: rendered.corner,
                center: rendered.center,
                frame_fnv1a64: rendered.frame_fnv1a64,
                hw_0xc597: rendered.hw_0xc597,
                render_passes: rendered.render_passes,
                draws: rendered.draws,
                shader_nodes: shader_handles.len(),
            },
        );
        (true, out)
    }
}
