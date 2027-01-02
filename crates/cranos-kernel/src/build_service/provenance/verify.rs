use alloc::string::String;

use cranos_runtime::builder::NativeLayout;
use cranos_runtime::native_llvm_shader_provenance::{
    CodegenBackend, KERNEL_LINKER_SCRIPT_PATH, KERNEL_TARGET_SPEC_PATH, NAGA_PROVENANCE_VERSION,
    NativeLinker, PINNED_NAK_COMPILER_ID, SimdFeatureSet, TOOL_LLD, TOOL_NAK_COMPILE,
    plan_codegen_args, plan_linker_args,
};
use cranos_runtime::worker::WORKER_IMAGE_LIMIT;

use crate::mem;
use crate::process;
use crate::toolchain;

use super::super::registry::linux_guest_boots;
use super::lld_probe::run_lld_probe;
use super::shader_probe::{ShaderProbeReport, run_shader_probe};

pub(super) fn poll_nvme<T>() -> Result<(), T> {
    crate::nvme::background::poll();
    core::hint::spin_loop();
    Ok(())
}

pub fn backend_capabilities_json() -> String {
    let caps = toolchain::active_backend_capabilities();
    let payload = serde_json::json!({
        "ok": true,
        "cranelift_present": caps.cranelift_present,
        "llvm_present": caps.llvm_present,
        "cranos_ld_present": caps.cranos_ld_present,
        "lld_present": caps.lld_present,
        "kernel_linker_script_present": caps.kernel_linker_script_present,
        "kernel_target_spec_present": caps.kernel_target_spec_present,
        "nak_compiler_present": caps.nak_compiler_present,
        "pinned_nak_compiler_id": PINNED_NAK_COMPILER_ID,
        "naga_provenance_version": NAGA_PROVENANCE_VERSION,
        "linux_guest_boots": linux_guest_boots(),
    });
    payload.to_string()
}

pub fn run_llvm_lld_shader_provenance_verify_json(body: &str) -> Result<String, String> {
    let val: serde_json::Value = serde_json::from_str(body)
        .map_err(|_| String::from("invalid llvm_lld_shader verify JSON payload"))?;
    let pin_str = val
        .get("pin")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| String::from("missing CRANBLD1 volume pin"))?;
    let req_backend_str = val
        .get("backend")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("cranelift");
    let req_linker_str = val
        .get("linker")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("cranos-ld");
    let req_simd_str = val
        .get("simd")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let do_shader_probe = val
        .get("run_shader_probe")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);
    let do_lld_probe = val
        .get("run_lld_probe")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);

    let pin = cranos_runtime::toolchain::digest(pin_str).map_err(String::from)?;
    let backend = CodegenBackend::parse(req_backend_str).map_err(|e| String::from(e.as_str()))?;
    let linker = NativeLinker::parse(req_linker_str).map_err(|e| String::from(e.as_str()))?;
    let simd = SimdFeatureSet::parse_csv(req_simd_str).map_err(|e| String::from(e.as_str()))?;

    let boots_before = linux_guest_boots();
    let mut cat =
        cranos_runtime::drive(toolchain::open_catalog(pin), poll_nvme).map_err(String::from)?;
    let caps = cat.capabilities();
    caps.validate_selection(backend, linker, NativeLayout::Kernel, &simd)
        .map_err(|e| String::from(e.as_str()))?;
    toolchain::record_active_backend_capabilities(caps);

    // Validate canonical SIMD/LLVM & LLD invocation plans.
    let llvm_simd =
        SimdFeatureSet::parse_csv("avx2,fma,f16c").map_err(|e| String::from(e.as_str()))?;
    let llvm_plan = plan_codegen_args(
        CodegenBackend::Llvm,
        NativeLayout::Kernel,
        &llvm_simd,
        "cranos_kernel",
        "2024",
        "tmp/libkernel.a",
        "cranos/src/lib.rs",
    )
    .map_err(|e| String::from(e.as_str()))?;
    let lld_kernel_plan = plan_linker_args(
        NativeLinker::Lld,
        NativeLayout::Kernel,
        "out/kernel.elf",
        &["tmp/libkernel.a"],
        false,
    )
    .map_err(|e| String::from(e.as_str()))?;

    let lld_probe_stdout = if do_lld_probe && caps.lld_present {
        let (lld_elf, _) = cranos_runtime::drive(
            cat.load_verified_file(TOOL_LLD, WORKER_IMAGE_LIMIT),
            poll_nvme,
        )
        .map_err(String::from)?;
        let (kernel_ld_bytes, _) = cranos_runtime::drive(
            cat.load_verified_file(KERNEL_LINKER_SCRIPT_PATH, 64 * 1024),
            poll_nvme,
        )
        .map_err(String::from)?;
        run_lld_probe(lld_elf, kernel_ld_bytes, lld_kernel_plan.clone())?
    } else {
        String::new()
    };

    let shader_report = if do_shader_probe && caps.nak_compiler_present {
        let (nak_elf, nak_sha) = cranos_runtime::drive(
            cat.load_verified_file(TOOL_NAK_COMPILE, WORKER_IMAGE_LIMIT),
            poll_nvme,
        )
        .map_err(String::from)?;
        run_shader_probe(nak_elf, nak_sha, boots_before, &llvm_simd)?
    } else {
        ShaderProbeReport::default()
    };

    let boots_after = linux_guest_boots();
    let payload = serde_json::json!({
        "ok": true,
        "commit": cat.commit(),
        "release": cat.release(),
        "cranelift_present": caps.cranelift_present,
        "llvm_present": caps.llvm_present,
        "cranos_ld_present": caps.cranos_ld_present,
        "lld_present": caps.lld_present,
        "kernel_linker_script_present": caps.kernel_linker_script_present,
        "kernel_target_spec_present": caps.kernel_target_spec_present,
        "kernel_target_spec_path": KERNEL_TARGET_SPEC_PATH,
        "nak_compiler_present": caps.nak_compiler_present,
        "llvm_plan_len": llvm_plan.len(),
        "lld_kernel_plan_len": lld_kernel_plan.len(),
        "lld_probe_stdout": lld_probe_stdout,
        "nak_elf_sha256": shader_report.nak_elf_sha_hex,
        "crnv_sha256": shader_report.crnv_sha_hex,
        "crnp_sha256": shader_report.crnp_sha_hex,
        "crnshp01_sha256": shader_report.manifest_sha_hex,
        "adversarial_denials": shader_report.adversarial_denials,
        "linux_guest_boots": boots_after.saturating_sub(boots_before),
        "worker_allocated_after": process::allocated(),
        "arena_bytes_after": mem::vm_arena_used_bytes(),
    });
    Ok(payload.to_string())
}
