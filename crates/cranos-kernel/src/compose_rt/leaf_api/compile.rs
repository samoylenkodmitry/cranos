use alloc::string::String;

use crate::build_service;
use cranos_runtime::builder::BuildBackend;
use cranos_runtime::generated_app::{
    LeafBackendKind, MAX_LEAF_ELF_BYTES, validate_pure_cranscript_leaf, wrap_pure_rust_leaf_source,
};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::write_compose_app_not_found_into;

use super::super::registry::{MANAGER, sanitize_name};
use super::format::{push_leaf_mismatch_json_into, push_leaf_receipt_json_into};
use super::runner::KernelRing3LeafRunner;

const BUILD_LEAF_SH: &[u8] = include_bytes!("../../../../../scripts/build_rust_app.sh");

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
