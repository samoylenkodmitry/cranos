// Host integration tests for Track F dual-backend (Cranelift + LLVM) and dual-linker
// (cranos-ld + LLD) planning, CRANBLD1 verification of optional bin/rustc-llvm / bin/lld /
// bin/nak-compile / link/kernel.ld / x86_64-cranos.json, SIMD feature gating, and
// explicit Linux-free Naga/NAK GPU shader provenance (`CRNSHP01`).

#![forbid(unsafe_code)]

use cranos_runtime::{
    builder::NativeLayout,
    checkpoint, drive,
    native_llvm_shader_provenance::{
        BackendSelectionError, CodegenBackend, NAGA_PROVENANCE_VERSION, NativeLinker,
        PINNED_NAK_COMPILER_ID, ShaderBuildArtifact, ShaderCompilerOrigin, ShaderProvenanceError,
        SimdFeature, SimdFeatureSet, ToolchainBackendCapabilities,
        decode_and_verify_shader_provenance_manifest, encode_shader_provenance_manifest,
        plan_codegen_args, plan_linker_args, verify_shader_artifact_provenance,
    },
    shader_handles::{CrnpStageKey, encode_crnp_v2_pack, encode_crnv_bytes_for_sm, fnv1a64},
    toolchain::{CHUNK, Catalog, Id, PAGE, Source, TARGET},
    wgsl_pipeline::ShaderStage,
    worker::WORKER_ABI_VERSION,
};
use sha2::{Digest, Sha256};

struct Disk(Vec<u8>);

impl Source for Disk {
    fn size(&self) -> usize {
        self.0.len()
    }

    async fn read(&mut self, offset: usize, out: &mut [u8]) -> Result<(), &'static str> {
        assert_eq!(offset % PAGE, 0);
        assert_eq!(out.len() % PAGE, 0);
        assert!(out.len() <= CHUNK);
        checkpoint().await;
        out.copy_from_slice(&self.0[offset..offset + out.len()]);
        Ok(())
    }
}

fn run<T>(future: impl Future<Output = T>) -> T {
    drive(future, || Ok(()))
}

fn build_cranbld1_volume(extra: &[(&str, &[u8])]) -> (Disk, Id) {
    let mut files: Vec<(&str, &[u8])> = vec![
        (
            "x86_64-unknown-cranos.json",
            include_bytes!("../../../x86_64-unknown-cranos.json"),
        ),
        ("link/app.ld", include_bytes!("../../cranos-user/app.ld")),
        (
            "link/sandbox.ld",
            include_bytes!("../../../scripts/sandbox.ld"),
        ),
        (
            "lib/rustlib/x86_64-unknown-cranos/lib/libcore-0123456789abcdef.rlib",
            b"core-rlib",
        ),
        (
            "lib/rustlib/x86_64-unknown-cranos/lib/libcore-0123456789abcdef.rmeta",
            b"core-rmeta",
        ),
        (
            "lib/rustlib/x86_64-unknown-cranos/lib/liballoc-0123456789abcdef.rlib",
            b"alloc-rlib",
        ),
        (
            "lib/rustlib/x86_64-unknown-cranos/lib/liballoc-0123456789abcdef.rmeta",
            b"alloc-rmeta",
        ),
        (
            "lib/rustlib/x86_64-unknown-cranos/lib/libstd-0123456789abcdef.rlib",
            b"std-rlib",
        ),
        (
            "lib/rustlib/x86_64-unknown-cranos/lib/libstd-0123456789abcdef.rmeta",
            b"std-rmeta",
        ),
        (
            "lib/rustlib/x86_64-unknown-cranos/lib/libcompiler_builtins-0123456789abcdef.rlib",
            b"cb-rlib",
        ),
        (
            "lib/rustlib/x86_64-unknown-cranos/lib/libcompiler_builtins-0123456789abcdef.rmeta",
            b"cb-rmeta",
        ),
        (
            "lib/rustlib/x86_64-unknown-cranos/lib/libpanic_abort-0123456789abcdef.rlib",
            b"pa-rlib",
        ),
        (
            "lib/rustlib/x86_64-unknown-cranos/lib/libpanic_abort-0123456789abcdef.rmeta",
            b"pa-rmeta",
        ),
        (
            "lib/rustlib/x86_64-unknown-cranos/lib/libcranos_hosted-0123456789abcdef.rlib",
            b"hosted-rlib",
        ),
        (
            "lib/rustlib/x86_64-unknown-cranos/lib/libcranos_hosted-0123456789abcdef.rmeta",
            b"hosted-rmeta",
        ),
    ];
    files.extend_from_slice(extra);
    files.sort_by_key(|&(name, _)| name);

    let mut manifest = format!(
        "rustc=1.101.0-nightly\ncommit={}\ntarget={TARGET}\nabi={WORKER_ABI_VERSION:016x}\n",
        "a".repeat(40)
    );
    let mut payload = Vec::new();
    for (name, data) in files {
        let digest = Sha256::digest(data);
        manifest.push_str(&format!("{digest:x} {} {name}\n", data.len()));
        payload.extend_from_slice(data);
        payload.resize(payload.len().next_multiple_of(PAGE), 0);
    }
    let pin = Id::from(Sha256::digest(manifest.as_bytes()));
    let mut bytes = vec![0u8; PAGE + manifest.len().next_multiple_of(PAGE)];
    bytes.extend(payload);
    bytes[..8].copy_from_slice(b"CRANBLD1");
    bytes[8..12].copy_from_slice(&(manifest.len() as u32).to_le_bytes());
    bytes[12..44].copy_from_slice(&pin);
    bytes[PAGE..PAGE + manifest.len()].copy_from_slice(manifest.as_bytes());
    (Disk(bytes), pin)
}

fn minimal_valid_spirv() -> Vec<u8> {
    // Valid SPIR-V 1.3 module (bound=2) with OpEntryPoint Fragment %1 "fs_main".
    let words: [u32; 10] = [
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
    let mut out = Vec::with_capacity(40);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

#[test]
fn dual_backend_llvm_lld_simd_and_kernel_linker_planning_enforces_capabilities() {
    assert_eq!(
        CodegenBackend::parse("cranelift"),
        Ok(CodegenBackend::Cranelift)
    );
    assert_eq!(CodegenBackend::parse("LLVM"), Ok(CodegenBackend::Llvm));
    assert_eq!(
        CodegenBackend::parse("gcc"),
        Err(BackendSelectionError::UnknownCodegenBackend)
    );
    assert_eq!(NativeLinker::parse("cranos-ld"), Ok(NativeLinker::CranosLd));
    assert_eq!(NativeLinker::parse("rust-lld"), Ok(NativeLinker::Lld));
    assert_eq!(
        NativeLinker::parse("gold"),
        Err(BackendSelectionError::UnknownLinker)
    );

    let simd = SimdFeatureSet::parse_csv("fma,avx2,f16c").unwrap();
    assert_eq!(
        simd.as_slice(),
        &[SimdFeature::Avx2, SimdFeature::Fma, SimdFeature::F16c]
    );
    let mut flag = String::new();
    simd.write_rustc_flag_into(&mut flag);
    assert_eq!(flag, "-Ctarget-feature=+avx2,+fma,+f16c");

    // Reject disallowed, negated, duplicate, or shell-injected SIMD features.
    assert_eq!(
        SimdFeatureSet::parse_csv("-sse2"),
        Err(BackendSelectionError::UnsupportedSimdFeature)
    );
    assert_eq!(
        SimdFeatureSet::parse_csv("avx2;rm"),
        Err(BackendSelectionError::UnsupportedSimdFeature)
    );
    assert_eq!(
        SimdFeatureSet::parse_csv("avx2,avx2"),
        Err(BackendSelectionError::DuplicateSimdFeature)
    );

    // Cranelift-only catalog rejects LLVM, LLD, and SIMD requests fail-closed.
    let cl_only = ToolchainBackendCapabilities {
        cranelift_present: true,
        cranos_ld_present: true,
        ..ToolchainBackendCapabilities::default()
    };
    assert_eq!(
        cl_only.validate_selection(
            CodegenBackend::Cranelift,
            NativeLinker::CranosLd,
            NativeLayout::Standalone,
            &SimdFeatureSet::default()
        ),
        Ok(())
    );
    assert_eq!(
        cl_only.validate_selection(
            CodegenBackend::Cranelift,
            NativeLinker::CranosLd,
            NativeLayout::Standalone,
            &simd
        ),
        Err(BackendSelectionError::LlvmRequiredForSimd)
    );
    assert_eq!(
        cl_only.validate_selection(
            CodegenBackend::Llvm,
            NativeLinker::CranosLd,
            NativeLayout::Standalone,
            &simd
        ),
        Err(BackendSelectionError::MissingLlvmBackend)
    );
    assert_eq!(
        cl_only.validate_selection(
            CodegenBackend::Cranelift,
            NativeLinker::Lld,
            NativeLayout::Standalone,
            &SimdFeatureSet::default()
        ),
        Err(BackendSelectionError::MissingLldLinker)
    );

    // Full LLVM + LLD + kernel script catalog validates SIMD + higher-half kernel builds.
    let full = ToolchainBackendCapabilities {
        cranelift_present: true,
        llvm_present: true,
        cranos_ld_present: true,
        lld_present: true,
        kernel_linker_script_present: true,
        kernel_target_spec_present: true,
        nak_compiler_present: true,
    };
    assert_eq!(
        full.validate_selection(
            CodegenBackend::Llvm,
            NativeLinker::Lld,
            NativeLayout::Kernel,
            &simd
        ),
        Ok(())
    );

    // Codegen & linker args for LLVM SIMD kernel vs Cranelift standalone.
    let llvm_args = plan_codegen_args(
        CodegenBackend::Llvm,
        NativeLayout::Kernel,
        &simd,
        "cranos_kernel",
        "2024",
        "tmp/libkernel.a",
        "cranos/src/lib.rs",
    )
    .unwrap();
    assert_eq!(llvm_args[0], "/bin/rustc-llvm");
    assert!(llvm_args.contains(&String::from("--target=/x86_64-cranos.json")));
    assert!(llvm_args.contains(&String::from("-Zcodegen-backend=llvm")));
    assert!(llvm_args.contains(&String::from("-Cno-redzone=yes")));
    assert!(llvm_args.contains(&String::from("-Ctarget-feature=+avx2,+fma,+f16c")));

    let lld_args = plan_linker_args(
        NativeLinker::Lld,
        NativeLayout::Kernel,
        "out/kernel.elf",
        &["tmp/libkernel.a", "lib/libcore.rlib"],
        false,
    )
    .unwrap();
    assert_eq!(lld_args[0], "lld");
    assert!(lld_args.contains(&String::from("-flavor")));
    assert!(lld_args.contains(&String::from("/link/kernel.ld")));
    assert!(lld_args.contains(&String::from("--gc-sections")));
    assert!(lld_args.contains(&String::from("--build-id=none")));
}

#[test]
fn cranbld1_catalog_verifies_optional_llvm_lld_nak_and_kernel_script_digests() {
    let kernel_ld = include_bytes!("../../cranos-kernel/linker.ld");
    let kernel_spec = include_bytes!("../../../x86_64-cranos.json");
    let (mut disk, pin) = build_cranbld1_volume(&[
        ("bin/rustc", b"\x7fELFcranelift"),
        ("bin/rustc-llvm", b"\x7fELFllvm"),
        ("bin/ld", b"\x7fELFcranosld"),
        ("bin/lld", b"\x7fELFlld"),
        ("bin/nak-compile", b"\x7fELFnak"),
        ("link/kernel.ld", kernel_ld),
        ("x86_64-cranos.json", kernel_spec),
    ]);
    let catalog = run(Catalog::open(&mut disk, pin)).unwrap().unwrap();
    let caps = catalog.backend_capabilities();
    assert!(caps.cranelift_present);
    assert!(caps.llvm_present);
    assert!(caps.cranos_ld_present);
    assert!(caps.lld_present);
    assert!(caps.kernel_linker_script_present);
    assert!(caps.kernel_target_spec_present);
    assert!(caps.nak_compiler_present);

    // Tampered link/kernel.ld or x86_64-cranos.json inside CRANBLD1 MUST fail closed.
    let (mut bad_ld_disk, bad_ld_pin) = build_cranbld1_volume(&[("link/kernel.ld", b"tampered")]);
    assert_eq!(
        run(Catalog::open(&mut bad_ld_disk, bad_ld_pin)).err(),
        Some("kernel linker script mismatch")
    );
    let (mut bad_spec_disk, bad_spec_pin) = build_cranbld1_volume(&[("x86_64-cranos.json", b"{}")]);
    assert_eq!(
        run(Catalog::open(&mut bad_spec_disk, bad_spec_pin)).err(),
        Some("kernel target specification mismatch")
    );
}

#[test]
fn explicit_linux_free_naga_nak_shader_provenance_verifies_and_fails_closed() {
    let wgsl = b"@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }\n";
    let spirv = minimal_valid_spirv();
    let nak_elf = b"\x7fELF_PINNED_MESA_26_0_1_RING3_NAK";
    let nak_sha: Id = Sha256::digest(nak_elf).into();

    let hdr = [0u32; 32];
    let sass = [0x42u8; 64];
    let crnv = encode_crnv_bytes_for_sm(75, 4, 8, &hdr, &sass);
    let stage_key = CrnpStageKey {
        source_hash: fnv1a64(wgsl),
        overrides_hash: 0,
        entry_hash: fnv1a64(b"fs_main"),
    };
    let crnp = encode_crnp_v2_pack(75, PINNED_NAK_COMPILER_ID, &[(stage_key, crnv.as_slice())]);

    let artifact = ShaderBuildArtifact {
        wgsl_sha256: Sha256::digest(wgsl).into(),
        naga_version: String::from(NAGA_PROVENANCE_VERSION),
        spirv_sha256: Sha256::digest(&spirv).into(),
        nak_elf_sha256: nak_sha,
        compiler_id: PINNED_NAK_COMPILER_ID,
        target_sm: 75,
        stage: ShaderStage::Fragment,
        entry_point: String::from("fs_main"),
        stage_key,
        crnv_sha256: Sha256::digest(&crnv).into(),
        crnp_sha256: Sha256::digest(&crnp).into(),
        origin: ShaderCompilerOrigin::Ring3Nak,
        linux_guest_boots: 0,
    };

    assert_eq!(
        verify_shader_artifact_provenance(&artifact, wgsl, &spirv, &crnv, &crnp, nak_sha),
        Ok(())
    );

    // Round-trip CRNSHP01 provenance manifest with SHA-256 pin verification.
    let (manifest_bytes, manifest_pin) =
        encode_shader_provenance_manifest(core::slice::from_ref(&artifact)).unwrap();
    let decoded = decode_and_verify_shader_provenance_manifest(&manifest_bytes, manifest_pin)
        .expect("valid CRNSHP01 manifest");
    assert_eq!(decoded, vec![artifact.clone()]);

    // 1-bit manifest tamper fails closed.
    let mut bad_manifest = manifest_bytes.clone();
    bad_manifest[12] ^= 0x01;
    assert_eq!(
        decode_and_verify_shader_provenance_manifest(&bad_manifest, manifest_pin),
        Err(ShaderProvenanceError::ManifestFormatError)
    );

    // Hidden Linux dependency (origin=linux_guest or linux_guest_boots > 0) fails closed.
    let mut linux_origin = artifact.clone();
    linux_origin.origin = ShaderCompilerOrigin::LinuxGuestDisallowed;
    assert_eq!(
        verify_shader_artifact_provenance(&linux_origin, wgsl, &spirv, &crnv, &crnp, nak_sha),
        Err(ShaderProvenanceError::HiddenLinuxDependency)
    );
    assert_eq!(
        encode_shader_provenance_manifest(&[linux_origin]),
        Err(ShaderProvenanceError::HiddenLinuxDependency)
    );

    let mut linux_booted = artifact.clone();
    linux_booted.linux_guest_boots = 1;
    assert_eq!(
        verify_shader_artifact_provenance(&linux_booted, wgsl, &spirv, &crnv, &crnp, nak_sha),
        Err(ShaderProvenanceError::HiddenLinuxDependency)
    );

    // Wrong NAK compiler ID fails closed.
    let mut wrong_cid = artifact.clone();
    wrong_cid.compiler_id = 0xDEAD_BEEF;
    assert_eq!(
        verify_shader_artifact_provenance(&wrong_cid, wgsl, &spirv, &crnv, &crnp, nak_sha),
        Err(ShaderProvenanceError::CompilerIdMismatch)
    );

    // Unpinned/mismatched NAK binary digest fails closed.
    assert_eq!(
        verify_shader_artifact_provenance(&artifact, wgsl, &spirv, &crnv, &crnp, [0x99; 32]),
        Err(ShaderProvenanceError::NakBinaryDigestMismatch)
    );

    // Tampered CRNP v2 payload fails closed.
    let mut bad_crnp = crnp.clone();
    *bad_crnp.last_mut().unwrap() ^= 0xFF;
    let mut tampered_art = artifact.clone();
    tampered_art.crnp_sha256 = Sha256::digest(&bad_crnp).into();
    assert_eq!(
        verify_shader_artifact_provenance(&tampered_art, wgsl, &spirv, &crnv, &bad_crnp, nak_sha),
        Err(ShaderProvenanceError::CrnpStageMissingOrTampered)
    );
}
