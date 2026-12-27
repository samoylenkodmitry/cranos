#![forbid(unsafe_code)]

use cranos_runtime::ring3_shader_compiler::{
    RING3_NAK_CANDIDATE_PATHS, RING3_NAK_DEFAULT_MEMORY_LIMIT, RING3_NAK_DEFAULT_TIMEOUT_NS,
    RING3_NAK_INPUT_PATH, RING3_NAK_MAX_MEMORY_LIMIT, RING3_NAK_MAX_TIMEOUT_NS,
    RING3_NAK_MIN_MEMORY_LIMIT, RING3_NAK_MIN_TIMEOUT_NS, RING3_NAK_OUTPUT_PATH,
    Ring3CompilerInvocationPlan, Ring3CompilerPolicy, Ring3CompilerSelftestView,
    Ring3CompilerStatusView, Ring3FaultProbeKind, build_ring3_fault_elf,
    compute_session_crnp_digest, write_ring3_compiler_status_json_into,
    write_ring3_selftest_json_into,
};
use cranos_runtime::shader_handles::{
    ShaderHandleRegistry, SurfaceId, encode_crnv_bytes_for_sm, fnv1a64,
    pinned_nak_provenance_compiler_id,
};
use cranos_runtime::wgsl_pipeline::{
    ShaderCompilePolicy, ShaderStage, WgslCompileRequest, WgslPipelineError,
    bind_session_shader_into, validate_wgsl_request,
};
use cranos_runtime::worker::{WORKER_IMAGE_START, worker_image, worker_image_min_bytes};

const TEST_HDR: [u32; 32] = [0x1122_3344; 32];
const TEST_CODE: [u8; 32] = [0xA5; 32];

fn minimal_valid_spirv() -> Vec<u8> {
    let words: [u32; 10] = [
        0x0723_0203, // Magic
        0x0001_0300, // SPIR-V 1.3
        0,
        2, // Bound
        0,
        (2u32 << 16) | 17u32, // OpCapability
        1u32,                 // Shader
        (3u32 << 16) | 14u32, // OpMemoryModel
        0u32,                 // Logical
        1u32,                 // GLSL450
    ];
    let mut out = Vec::with_capacity(words.len() * 4);
    for w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

#[test]
fn ring3_compiler_policy_clamps_bounds_and_plans_canonical_args() {
    let tiny = Ring3CompilerPolicy {
        memory_limit: 1,
        stack_len: 1,
        timeout_ns: 1,
        max_ws_files: 0,
        max_ws_bytes: 0,
        max_spirv_bytes: 1,
        max_crnv_bytes: 1,
    }
    .clamped();
    assert_eq!(tiny.memory_limit, RING3_NAK_MIN_MEMORY_LIMIT);
    assert_eq!(tiny.timeout_ns, RING3_NAK_MIN_TIMEOUT_NS);
    assert_eq!(tiny.max_ws_files, 2);
    assert_eq!(tiny.max_ws_bytes, 1 << 20);

    let huge = Ring3CompilerPolicy {
        memory_limit: usize::MAX,
        stack_len: usize::MAX,
        timeout_ns: u64::MAX,
        max_ws_files: usize::MAX,
        max_ws_bytes: usize::MAX,
        max_spirv_bytes: usize::MAX,
        max_crnv_bytes: usize::MAX,
    }
    .clamped();
    assert_eq!(huge.memory_limit, RING3_NAK_MAX_MEMORY_LIMIT);
    assert_eq!(huge.timeout_ns, RING3_NAK_MAX_TIMEOUT_NS);

    let spv = minimal_valid_spirv();
    let plan = Ring3CompilerInvocationPlan::plan(
        75,
        ShaderStage::Fragment,
        "fs_unseen_ring3",
        &spv,
        Ring3CompilerPolicy::default(),
    )
    .expect("valid invocation plan");
    assert_eq!(plan.target_sm, 75);
    assert_eq!(
        plan.args,
        vec![
            "cranos-nak-compile",
            "--sm",
            "75",
            "--stage",
            "fs",
            "--entry",
            "fs_unseen_ring3",
            "--crnv",
            RING3_NAK_OUTPUT_PATH,
            RING3_NAK_INPUT_PATH,
        ]
    );
    assert!(RING3_NAK_CANDIDATE_PATHS.contains(&"/EFI/cranos/NAK_COMP.ELF"));

    // Reject unsupported SM, shell-injection entry, and malformed SPIR-V fail-closed.
    assert!(matches!(
        Ring3CompilerInvocationPlan::plan(
            50,
            ShaderStage::Fragment,
            "fs_main",
            &spv,
            Ring3CompilerPolicy::default(),
        ),
        Err(WgslPipelineError::UnsupportedSm(50))
    ));
    assert!(matches!(
        Ring3CompilerInvocationPlan::plan(
            75,
            ShaderStage::Fragment,
            "fs_bad;rm",
            &spv,
            Ring3CompilerPolicy::default(),
        ),
        Err(WgslPipelineError::InvalidEntryIdentifier(_))
    ));
    assert!(
        Ring3CompilerInvocationPlan::plan(
            75,
            ShaderStage::Fragment,
            "fs_main",
            &[0u8; 20],
            Ring3CompilerPolicy::default(),
        )
        .is_err()
    );
}

#[test]
fn all_six_ring3_fault_and_isolation_probe_elfs_pass_strict_worker_wx_validation() {
    for kind in Ring3FaultProbeKind::ALL {
        let elf = build_ring3_fault_elf(kind);
        let parsed = worker_image(&elf).unwrap_or_else(|e| {
            panic!(
                "probe {} failed worker_image validation: {e}",
                kind.as_str()
            )
        });
        assert!(!parsed.dynamic);
        assert_eq!(parsed.entry, WORKER_IMAGE_START);
        assert_eq!(parsed.segments.len(), 2);
        assert!(parsed.segments[0].executable && !parsed.segments[0].writable);
        assert!(!parsed.segments[1].executable && parsed.segments[1].writable);
        let min_bytes = worker_image_min_bytes(&parsed).expect("min bytes");
        assert!(min_bytes <= RING3_NAK_DEFAULT_MEMORY_LIMIT);
    }
}

#[test]
fn crnp_parity_digest_matches_registry_session_pack_bit_for_bit() {
    let build_sh = include_str!("../../../scripts/build_nak_compiler.sh");
    let nak_c = include_bytes!("../../../scripts/cranos_nak_compile.c");
    let mesa_ver =
        cranos_runtime::shader_handles::parse_pinned_mesa_version(build_sh).expect("MESA_VER");
    let cid = pinned_nak_provenance_compiler_id(mesa_ver, nak_c);
    let crnv = encode_crnv_bytes_for_sm(75, 10, 32, &TEST_HDR, &TEST_CODE);

    let source = "@fragment fn fs_a() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }";
    let surface_id = SurfaceId::new(8).unwrap();
    let req = validate_wgsl_request(
        WgslCompileRequest {
            surface_id: surface_id.get(),
            source,
            stage: "fs",
            entry: "fs_a",
            requested_sm: Some(75),
            policy: ShaderCompilePolicy::Restricted,
        },
        Some(75),
    )
    .unwrap();
    let naga_hash = Some(0xDEAD_BEEF_CAFE_BABEu64);

    let mut reg: ShaderHandleRegistry<u32> = ShaderHandleRegistry::new(Some(75), cid);
    let mut pack_scratch = Vec::new();
    let (binding, _) =
        bind_session_shader_into(&mut reg, &req, naga_hash, &crnv, &mut pack_scratch, |_| {
            Ok(1u32)
        })
        .unwrap();
    assert_eq!(binding.compiler_id, cid);

    let digest = compute_session_crnp_digest(75, cid, req.wgsl_hash, naga_hash, "fs_a", &crnv)
        .expect("compute parity digest");
    assert_eq!(digest.crnv_bytes, crnv.len());
    assert_eq!(digest.crnv_fnv1a64, fnv1a64(&crnv));
    assert_eq!(digest.crnp_bytes, pack_scratch.len());
    assert_eq!(digest.crnp_fnv1a64, fnv1a64(&pack_scratch));

    // Wrong SM CRNV must fail closed.
    let bad_sm = encode_crnv_bytes_for_sm(86, 10, 32, &TEST_HDR, &TEST_CODE);
    assert!(
        compute_session_crnp_digest(75, cid, req.wgsl_hash, naga_hash, "fs_a", &bad_sm).is_none()
    );
}

#[test]
fn ring3_compiler_status_and_selftest_json_formatters_emit_expected_fields() {
    let mut out = String::new();
    write_ring3_compiler_status_json_into(
        &mut out,
        &Ring3CompilerStatusView {
            installed: true,
            source_path: "/EFI/cranos/NAK_COMP.ELF",
            elf_bytes: 11_633_216,
            elf_fnv1a64: 0x0123_4567_89AB_CDEF,
            runs: 3,
            succeeded: 2,
            faults: 1,
            timeouts: 0,
            last_cpu_ns: 45_000_000,
            last_peak_bytes: 28_000_000,
            last_syscalls: 512,
            linux_guest_boots: 0,
            ring3_allocated_bytes: 0,
            memory_limit: RING3_NAK_DEFAULT_MEMORY_LIMIT,
            timeout_ms: RING3_NAK_DEFAULT_TIMEOUT_NS / 1_000_000,
        },
    );
    assert!(out.contains("\"backend\":\"ring3_nak\""));
    assert!(out.contains("\"installed\":true"));
    assert!(out.contains("\"linux_guest_boots\":0"));
    assert!(out.contains("\"ring3_allocated_bytes\":0"));

    write_ring3_selftest_json_into(
        &mut out,
        &Ring3CompilerSelftestView {
            ok: true,
            probes_passed: 6,
            probes_total: 6,
            ud2_vector: 6,
            pf_vector: 14,
            timeout_vector: 0x40,
            path_escape_denied: true,
            drv_op_denied: true,
            spawn_denied: true,
            allocated_before: 0,
            allocated_after: 0,
            linux_guest_boots_before: 0,
            linux_guest_boots_after: 0,
        },
    );
    assert!(out.contains("\"ok\":true"));
    assert!(out.contains("\"probes_passed\":6,\"probes_total\":6"));
    assert!(out.contains("\"zero_leaked_pages\":true"));
    assert!(out.contains("\"zero_guest_boots\":true"));
}
