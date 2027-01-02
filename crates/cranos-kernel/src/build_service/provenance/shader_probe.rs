use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::builder::NativeLayout;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join2;
use cranos_runtime::native_llvm_shader_provenance::{
    BackendSelectionError, CodegenBackend, NAGA_PROVENANCE_VERSION, PINNED_NAK_COMPILER_ID,
    ShaderBuildArtifact, ShaderCompilerOrigin, ShaderProvenanceError, SimdFeatureSet,
    decode_and_verify_shader_provenance_manifest, encode_shader_provenance_manifest,
    plan_codegen_args, verify_shader_artifact_provenance,
};
use cranos_runtime::ring3_shader_compiler::{
    RING3_NAK_INPUT_PATH, RING3_NAK_NO_SPAWN_DEPTH, RING3_NAK_OUTPUT_PATH,
};
use cranos_runtime::shader_handles::{CrnpStageKey, encode_crnp_v2_pack, fnv1a64};
use cranos_runtime::wgsl_pipeline::ShaderStage;
use cranos_runtime::worker::{WORKER_STACK_LEN, Workspace};

use crate::process;
use crate::worker::{self, HeadlessProcess, WorkerConfig};

use super::super::registry::linux_guest_boots;
use super::verify::poll_nvme;

#[derive(Default)]
pub(super) struct ShaderProbeReport {
    pub(super) nak_elf_sha_hex: String,
    pub(super) crnv_sha_hex: String,
    pub(super) crnp_sha_hex: String,
    pub(super) manifest_sha_hex: String,
    pub(super) adversarial_denials: u32,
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

pub(super) fn run_shader_probe(
    nak_elf: Vec<u8>,
    nak_sha: [u8; 32],
    boots_before: u64,
    llvm_simd: &SimdFeatureSet,
) -> Result<ShaderProbeReport, String> {
    let nak_elf_sha_hex = hex_sha(nak_sha);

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
        stack_len: WORKER_STACK_LEN,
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

    let mut adversarial_denials = 0u32;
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
        llvm_simd,
        "simd_test",
        "2024",
        "tmp/libsimd.a",
        "cranos/src/lib.rs",
    ) == Err(BackendSelectionError::LlvmRequiredForSimd)
    {
        adversarial_denials += 1;
    }

    Ok(ShaderProbeReport {
        nak_elf_sha_hex,
        crnv_sha_hex: hex_sha(crnv_sha),
        crnp_sha_hex: hex_sha(crnp_sha),
        manifest_sha_hex: hex_sha(manifest_pin),
        adversarial_denials,
    })
}
