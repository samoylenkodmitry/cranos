use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::builder::NativeLayout;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join2;
use cranos_runtime::worker::Workspace;

use crate::mem;
use crate::process;
use crate::toolchain;
use crate::worker::{self, HeadlessProcess, WorkerConfig};

use super::registry::linux_guest_boots;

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
        "pinned_nak_compiler_id": cranos_runtime::native_llvm_shader_provenance::PINNED_NAK_COMPILER_ID,
        "naga_provenance_version": cranos_runtime::native_llvm_shader_provenance::NAGA_PROVENANCE_VERSION,
        "linux_guest_boots": linux_guest_boots(),
    });
    payload.to_string()
}

pub fn run_llvm_lld_shader_provenance_verify_json(body: &str) -> Result<String, String> {
    use cranos_runtime::native_llvm_shader_provenance::{
        BackendSelectionError, CodegenBackend, KERNEL_LINKER_SCRIPT_PATH, KERNEL_TARGET_SPEC_PATH,
        NAGA_PROVENANCE_VERSION, NativeLinker, PINNED_NAK_COMPILER_ID, ShaderBuildArtifact,
        ShaderCompilerOrigin, ShaderProvenanceError, SimdFeatureSet, TOOL_LLD, TOOL_NAK_COMPILE,
        decode_and_verify_shader_provenance_manifest, encode_shader_provenance_manifest,
        plan_codegen_args, plan_linker_args, verify_shader_artifact_provenance,
    };
    use cranos_runtime::ring3_shader_compiler::{
        RING3_NAK_INPUT_PATH, RING3_NAK_NO_SPAWN_DEPTH, RING3_NAK_OUTPUT_PATH,
    };
    use cranos_runtime::shader_handles::{CrnpStageKey, encode_crnp_v2_pack, fnv1a64};
    use cranos_runtime::wgsl_pipeline::ShaderStage;
    use cranos_runtime::worker::WORKER_IMAGE_LIMIT;

    fn poll_nvme<T>() -> Result<(), T> {
        crate::nvme::background::poll();
        core::hint::spin_loop();
        Ok(())
    }

    fn hex_sha(id: [u8; 32]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(64);
        for b in id {
            s.push(HEX[(b >> 4) as usize] as char);
            s.push(HEX[(b & 0x0f) as usize] as char);
        }
        s
    }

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
    let run_shader_probe = val
        .get("run_shader_probe")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);
    let run_lld_probe = val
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

    let mut lld_probe_stdout = String::new();
    if run_lld_probe && caps.lld_present {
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
        let mut lld_ws = Workspace::default();
        lld_ws
            .insert_input(KERNEL_LINKER_SCRIPT_PATH, kernel_ld_bytes)
            .map_err(|_| String::from("failed to stage link/kernel.ld for lld probe"))?;
        let lld_cfg = WorkerConfig {
            args: lld_kernel_plan.clone(),
            env: Vec::new(),
            stdin: Vec::new(),
            memory_limit: 64 << 20,
            stack_len: cranos_runtime::worker::WORKER_STACK_LEN,
            time_budget_ns: 15_000_000_000,
            depth: 0,
        };
        let lld_proc = HeadlessProcess::load(&lld_elf, lld_cfg)?;
        drop(lld_elf);
        let (lld_out, _lld_ws_after) =
            cranos_runtime::drive(worker::run_loaded_worker(lld_proc, lld_ws), poll_nvme)?;
        if lld_out.fault_vector.is_some() || lld_out.exit_code != 0 {
            return Err(join2(
                "Ring-3 bin/lld probe failed: ",
                String::from_utf8_lossy(&lld_out.stderr).trim(),
            ));
        }
        lld_probe_stdout.push_str(String::from_utf8_lossy(&lld_out.stdout).trim());
        if process::allocated() != 0 {
            return Err(String::from("Ring-3 bin/lld probe leaked worker pages"));
        }
    }

    let mut nak_elf_sha_hex = String::new();
    let mut crnv_sha_hex = String::new();
    let mut crnp_sha_hex = String::new();
    let mut manifest_sha_hex = String::new();
    let mut adversarial_denials = 0u32;

    if run_shader_probe && caps.nak_compiler_present {
        let (nak_elf, nak_sha) = cranos_runtime::drive(
            cat.load_verified_file(TOOL_NAK_COMPILE, WORKER_IMAGE_LIMIT),
            poll_nvme,
        )
        .map_err(String::from)?;
        nak_elf_sha_hex = hex_sha(nak_sha);

        let wgsl = b"@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(0.25, 0.5, 0.75, 1.0); }\n";
        // Valid SPIR-V 1.3 module (bound=2) with OpEntryPoint Fragment %1 "fs_main".
        let spirv_words: [u32; 10] = [
            0x0723_0203,
            0x0001_0300,
            0,
            2,
            0,
            0x0005_000F,
            4,
            1,
            0x6D5F_7366,
            0x006E_6961,
        ];
        let mut spirv = Vec::with_capacity(40);
        for w in spirv_words {
            spirv.extend_from_slice(&w.to_le_bytes());
        }

        let mut nak_ws = Workspace::new(8, 16 << 20);
        nak_ws
            .insert_input(RING3_NAK_INPUT_PATH, spirv.clone())
            .map_err(|_| String::from("failed to stage SPIR-V input for Ring-3 NAK"))?;
        let nak_cfg = WorkerConfig {
            args: alloc::vec![
                String::from("cranos-nak-compile"),
                String::from("--sm"),
                String::from("75"),
                String::from("--stage"),
                String::from("fragment"),
                String::from("--entry"),
                String::from("fs_main"),
                String::from("--crnv"),
                String::from("-o"),
                String::from("/stage.crnv"),
                String::from("/stage.spv"),
            ],
            env: Vec::new(),
            stdin: Vec::new(),
            memory_limit: 128 << 20,
            stack_len: cranos_runtime::worker::WORKER_STACK_LEN,
            time_budget_ns: 15_000_000_000,
            depth: RING3_NAK_NO_SPAWN_DEPTH,
        };
        let nak_proc = HeadlessProcess::load(&nak_elf, nak_cfg)?;
        drop(nak_elf);
        let (nak_out, nak_ws_after) =
            cranos_runtime::drive(worker::run_loaded_worker(nak_proc, nak_ws), poll_nvme)?;
        if nak_out.fault_vector.is_some() || nak_out.exit_code != 0 {
            return Err(join2(
                "Ring-3 bin/nak-compile failed: ",
                String::from_utf8_lossy(&nak_out.stderr).trim(),
            ));
        }
        let crnv = nak_ws_after
            .get(RING3_NAK_OUTPUT_PATH)
            .ok_or_else(|| String::from("Ring-3 bin/nak-compile produced no stage.crnv"))?
            .to_vec();
        drop(nak_ws_after);
        if process::allocated() != 0 {
            return Err(String::from("Ring-3 bin/nak-compile leaked worker pages"));
        }

        let stage_key = CrnpStageKey {
            source_hash: fnv1a64(wgsl),
            overrides_hash: 0,
            entry_hash: fnv1a64(b"fs_main"),
        };
        let crnp = encode_crnp_v2_pack(75, PINNED_NAK_COMPILER_ID, &[(stage_key, crnv.as_slice())]);
        let boots_delta = linux_guest_boots().saturating_sub(boots_before);

        let wgsl_sha = cranos_boot_info::digest::sha256(wgsl);
        let spirv_sha = cranos_boot_info::digest::sha256(&spirv);
        let crnv_sha = cranos_boot_info::digest::sha256(&crnv);
        let crnp_sha = cranos_boot_info::digest::sha256(&crnp);

        let artifact = ShaderBuildArtifact {
            wgsl_sha256: wgsl_sha,
            naga_version: String::from(NAGA_PROVENANCE_VERSION),
            spirv_sha256: spirv_sha,
            nak_elf_sha256: nak_sha,
            compiler_id: PINNED_NAK_COMPILER_ID,
            target_sm: 75,
            stage: ShaderStage::Fragment,
            entry_point: String::from("fs_main"),
            stage_key,
            crnv_sha256: crnv_sha,
            crnp_sha256: crnp_sha,
            origin: ShaderCompilerOrigin::Ring3Nak,
            linux_guest_boots: boots_delta,
        };
        verify_shader_artifact_provenance(&artifact, wgsl, &spirv, &crnv, &crnp, nak_sha)
            .map_err(|e| String::from(e.as_str()))?;
        let (manifest_bytes, manifest_pin) =
            encode_shader_provenance_manifest(core::slice::from_ref(&artifact))
                .map_err(|e| String::from(e.as_str()))?;
        let decoded = decode_and_verify_shader_provenance_manifest(&manifest_bytes, manifest_pin)
            .map_err(|e| String::from(e.as_str()))?;
        if decoded.len() != 1 || decoded[0] != artifact {
            return Err(String::from("CRNSHP01 manifest round-trip mismatch"));
        }

        // Prove 4 real fail-closed adversarial rejections inside Ring 0:
        // (1) Tampered CRNP payload byte rejected.
        let mut bad_crnp = crnp.clone();
        if let Some(last) = bad_crnp.last_mut() {
            *last ^= 0xFF;
        }
        let mut tampered_art = artifact.clone();
        tampered_art.crnp_sha256 = cranos_boot_info::digest::sha256(&bad_crnp);
        if verify_shader_artifact_provenance(&tampered_art, wgsl, &spirv, &crnv, &bad_crnp, nak_sha)
            == Err(ShaderProvenanceError::CrnpStageMissingOrTampered)
        {
            adversarial_denials += 1;
        }
        // (2) Wrong NAK compiler ID rejected.
        let mut wrong_cid = artifact.clone();
        wrong_cid.compiler_id = 0xDEAD_BEEF;
        if verify_shader_artifact_provenance(&wrong_cid, wgsl, &spirv, &crnv, &crnp, nak_sha)
            == Err(ShaderProvenanceError::CompilerIdMismatch)
        {
            adversarial_denials += 1;
        }
        // (3) Linux-guest-tainted provenance rejected.
        let mut linux_tainted = artifact.clone();
        linux_tainted.origin = ShaderCompilerOrigin::LinuxGuestDisallowed;
        linux_tainted.linux_guest_boots = 1;
        if verify_shader_artifact_provenance(&linux_tainted, wgsl, &spirv, &crnv, &crnp, nak_sha)
            == Err(ShaderProvenanceError::HiddenLinuxDependency)
        {
            adversarial_denials += 1;
        }
        // (4) Explicit AVX2/FMA SIMD requested on Cranelift backend rejected.
        if plan_codegen_args(
            CodegenBackend::Cranelift,
            NativeLayout::Standalone,
            &llvm_simd,
            "simd_test",
            "2024",
            "tmp/libsimd.a",
            "cranos/src/lib.rs",
        ) == Err(BackendSelectionError::LlvmRequiredForSimd)
        {
            adversarial_denials += 1;
        }

        crnv_sha_hex = hex_sha(crnv_sha);
        crnp_sha_hex = hex_sha(crnp_sha);
        manifest_sha_hex = hex_sha(manifest_pin);
    }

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
        "nak_elf_sha256": nak_elf_sha_hex,
        "crnv_sha256": crnv_sha_hex,
        "crnp_sha256": crnp_sha_hex,
        "crnshp01_sha256": manifest_sha_hex,
        "adversarial_denials": adversarial_denials,
        "linux_guest_boots": boots_after.saturating_sub(boots_before),
        "worker_allocated_after": process::allocated(),
        "arena_bytes_after": mem::vm_arena_used_bytes(),
    });
    Ok(payload.to_string())
}
