use cranos_runtime::shader_handles::{
    ShaderHandleRegistry, ShaderPackScope, ShaderRegistryError, ShaderSourceKind, SurfaceId,
    SurfaceScope, TrustedShaderOrigin, crnp_header, encode_crnv_bytes_for_sm, wgsl_source_hash,
};
use cranos_runtime::wgsl_pipeline::{
    MAX_WGSL_SOURCE_BYTES, SPIRV_EXECUTION_MODEL_FRAGMENT, SPIRV_EXECUTION_MODEL_GL_COMPUTE,
    SPIRV_EXECUTION_MODEL_VERTEX, SPIRV_MAGIC, SPIRV_OP_CAPABILITY, SPIRV_OP_ENTRY_POINT,
    ShaderCompilePolicy, ShaderStage, WgslCompileRequest, WgslPipelineError, bind_session_shader,
    parse_compile_wgsl_http_input, validate_entry_identifier, validate_spirv_binary,
    validate_wgsl_request,
};

fn build_spirv_binary(
    version: u32,
    bound: u32,
    schema: u32,
    capabilities: &[u32],
    entry_points: &[(u32, u32, &str)],
) -> Vec<u8> {
    let mut words = vec![SPIRV_MAGIC, version, 0x0001_0000, bound, schema];
    for &cap in capabilities {
        words.push((2u32 << 16) | u32::from(SPIRV_OP_CAPABILITY));
        words.push(cap);
    }
    for &(exec_model, fn_id, name) in entry_points {
        let mut name_bytes = name.as_bytes().to_vec();
        name_bytes.push(0);
        while !name_bytes.len().is_multiple_of(4) {
            name_bytes.push(0);
        }
        let name_words = name_bytes.len() / 4;
        let wc = (3 + name_words) as u32;
        words.push((wc << 16) | u32::from(SPIRV_OP_ENTRY_POINT));
        words.push(exec_model);
        words.push(fn_id);
        for chunk in name_bytes.as_chunks::<4>().0 {
            words.push(u32::from_le_bytes(*chunk));
        }
    }
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn dummy_crnv(sm: u32, stage: u32, tag_byte: u8) -> Vec<u8> {
    let mut hdr = [0u32; 32];
    hdr[0] = sm;
    hdr[1] = stage;
    let code = [tag_byte; 32];
    encode_crnv_bytes_for_sm(sm, stage, 12, &hdr, &code)
}

#[test]
fn valid_wgsl_request_and_spirv_header_bounds_alignment() {
    let source = "@fragment fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { return vec4<f32>(uv, 0.0, 1.0); }";
    let req = WgslCompileRequest {
        surface_id: 42,
        source,
        stage: "fragment",
        entry: "fs_main",
        requested_sm: None,
        policy: ShaderCompilePolicy::Restricted,
    };
    let validated = validate_wgsl_request(req, Some(75)).expect("valid restricted fragment request");
    assert_eq!(validated.owner.get(), 42);
    assert_eq!(validated.stage, ShaderStage::Fragment);
    assert_eq!(validated.stage.nak_arg(), "fs");
    assert_eq!(validated.target_sm, 75);
    assert_eq!(validated.wgsl_hash, wgsl_source_hash(source));
    assert_eq!(validated.policy, ShaderCompilePolicy::Restricted);

    // Exact 64 KiB boundary succeeds.
    let mut max_source = String::from("//");
    max_source.push_str(&"a".repeat(MAX_WGSL_SOURCE_BYTES - 2));
    assert_eq!(max_source.len(), MAX_WGSL_SOURCE_BYTES);
    let max_req = WgslCompileRequest {
        surface_id: 1,
        source: &max_source,
        stage: "vs",
        entry: "_vs_0",
        requested_sm: Some(89),
        policy: ShaderCompilePolicy::Standard,
    };
    let max_ok = validate_wgsl_request(max_req, None).expect("exact 64 KiB WGSL fits cap");
    assert_eq!(max_ok.stage, ShaderStage::Vertex);
    assert_eq!(max_ok.target_sm, 89);

    // Stage alias normalization.
    for (raw, expected) in [
        ("vs", ShaderStage::Vertex),
        ("vert", ShaderStage::Vertex),
        ("vertex", ShaderStage::Vertex),
        ("fs", ShaderStage::Fragment),
        ("frag", ShaderStage::Fragment),
        ("fragment", ShaderStage::Fragment),
        ("cs", ShaderStage::Compute),
        ("comp", ShaderStage::Compute),
        ("compute", ShaderStage::Compute),
    ] {
        assert_eq!(ShaderStage::parse(raw).unwrap(), expected);
    }

    // Valid SPIR-V 1.3 binary passes magic, word-alignment, bound, capability, and entry-point checks.
    let spv = build_spirv_binary(
        0x0001_0300,
        16,
        0,
        &[1], // Capability Shader
        &[(SPIRV_EXECUTION_MODEL_FRAGMENT, 3, "fs_main")],
    );
    let info = validate_spirv_binary(
        &spv,
        Some(ShaderStage::Fragment),
        Some("fs_main"),
        ShaderCompilePolicy::Restricted,
    )
    .expect("valid SPIR-V 1.3 fragment binary");
    assert_eq!(info.version_major, 1);
    assert_eq!(info.version_minor, 3);
    assert_eq!(info.bound, 16);
    assert_eq!(info.entry_point_count, 1);
}

#[test]
fn fail_closed_request_and_spirv_rejections() {
    let sample_wgsl = "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }";

    // 1. Oversized WGSL (> 64 KiB)
    let huge = "x".repeat(MAX_WGSL_SOURCE_BYTES + 1);
    let err = validate_wgsl_request(
        WgslCompileRequest {
            surface_id: 1,
            source: &huge,
            stage: "fs",
            entry: "main",
            requested_sm: None,
            policy: ShaderCompilePolicy::Standard,
        },
        Some(75),
    )
    .unwrap_err();
    assert_eq!(err.code(), "wgsl_too_large");
    assert!(err.to_http_422_json().contains("\"ok\":false"));
    assert!(err.to_http_422_json().contains("\"code\":\"wgsl_too_large\""));

    // 2. Empty / whitespace / NUL byte WGSL
    for (src, code) in [("", "wgsl_empty"), ("   \n\t ", "wgsl_empty"), ("fn a()\0{}", "wgsl_nul_byte")] {
        let e = validate_wgsl_request(
            WgslCompileRequest {
                surface_id: 1,
                source: src,
                stage: "fs",
                entry: "main",
                requested_sm: None,
                policy: ShaderCompilePolicy::Standard,
            },
            Some(75),
        )
        .unwrap_err();
        assert_eq!(e.code(), code);
    }

    // 3. surface_id == 0
    let e = validate_wgsl_request(
        WgslCompileRequest {
            surface_id: 0,
            source: sample_wgsl,
            stage: "fs",
            entry: "main",
            requested_sm: None,
            policy: ShaderCompilePolicy::Standard,
        },
        Some(75),
    )
    .unwrap_err();
    assert_eq!(e, WgslPipelineError::SurfaceIdRequired);
    assert_eq!(e.code(), "surface_id_required");

    // 4. Unknown stage & policy-disallowed stage
    for bad_stage in ["", "ps", "pixel", "geom", "VS", "frag;rm"] {
        let e = validate_wgsl_request(
            WgslCompileRequest {
                surface_id: 1,
                source: sample_wgsl,
                stage: bad_stage,
                entry: "main",
                requested_sm: None,
                policy: ShaderCompilePolicy::Standard,
            },
            Some(75),
        )
        .unwrap_err();
        assert_eq!(e.code(), "invalid_stage");
    }
    let cs_restricted = validate_wgsl_request(
        WgslCompileRequest {
            surface_id: 1,
            source: "@compute @workgroup_size(1) fn main() {}",
            stage: "compute",
            entry: "main",
            requested_sm: None,
            policy: ShaderCompilePolicy::Restricted,
        },
        Some(75),
    )
    .unwrap_err();
    assert_eq!(cs_restricted.code(), "disallowed_stage_for_policy");

    // 5. Invalid entry identifiers (command injection / empty / numeric start / non-ASCII / >128B)
    let long_entry = "a".repeat(129);
    for bad_entry in ["", "_", "0main", "main-1", "main;id", "main foo", "fn_ü", &long_entry] {
        let e = validate_entry_identifier(bad_entry).unwrap_err();
        assert_eq!(e.code(), "invalid_entry_point");
    }

    // 6. Unsupported SM & active GPU SM mismatch
    let e = validate_wgsl_request(
        WgslCompileRequest {
            surface_id: 1,
            source: sample_wgsl,
            stage: "fs",
            entry: "main",
            requested_sm: Some(50),
            policy: ShaderCompilePolicy::Standard,
        },
        Some(75),
    )
    .unwrap_err();
    assert_eq!(e.code(), "unsupported_sm");

    let e = validate_wgsl_request(
        WgslCompileRequest {
            surface_id: 1,
            source: sample_wgsl,
            stage: "fs",
            entry: "main",
            requested_sm: Some(86),
            policy: ShaderCompilePolicy::Standard,
        },
        Some(75),
    )
    .unwrap_err();
    assert_eq!(e.code(), "sm_mismatch");

    // 7. Bad SPIR-V magic, misaligned bytes, truncated length, bad version/bound/schema
    let misaligned = vec![0x03u8; 21];
    assert_eq!(
        validate_spirv_binary(&misaligned, None, None, ShaderCompilePolicy::Standard)
            .unwrap_err()
            .code(),
        "spirv_misaligned"
    );

    let short = vec![0u8; 16];
    assert_eq!(
        validate_spirv_binary(&short, None, None, ShaderCompilePolicy::Standard)
            .unwrap_err()
            .code(),
        "spirv_invalid_length"
    );

    let mut bad_magic = build_spirv_binary(0x0001_0300, 8, 0, &[1], &[]);
    bad_magic[0..4].copy_from_slice(&0x0302_2307u32.to_le_bytes()); // swapped endianness magic
    assert_eq!(
        validate_spirv_binary(&bad_magic, None, None, ShaderCompilePolicy::Standard)
            .unwrap_err()
            .code(),
        "spirv_invalid_magic"
    );

    let bad_ver = build_spirv_binary(0x0002_0000, 8, 0, &[1], &[]);
    assert_eq!(
        validate_spirv_binary(&bad_ver, None, None, ShaderCompilePolicy::Standard)
            .unwrap_err()
            .code(),
        "spirv_unsupported_version"
    );

    let bad_bound = build_spirv_binary(0x0001_0300, 0, 0, &[1], &[]);
    assert_eq!(
        validate_spirv_binary(&bad_bound, None, None, ShaderCompilePolicy::Standard)
            .unwrap_err()
            .code(),
        "spirv_invalid_bound"
    );

    let bad_schema = build_spirv_binary(0x0001_0300, 8, 1, &[1], &[]);
    assert_eq!(
        validate_spirv_binary(&bad_schema, None, None, ShaderCompilePolicy::Standard)
            .unwrap_err()
            .code(),
        "spirv_invalid_schema"
    );

    // 8. Truncated / zero-word-count SPIR-V instruction smuggling
    let mut bad_insn = build_spirv_binary(0x0001_0300, 8, 0, &[], &[]);
    bad_insn.extend_from_slice(&((5u32 << 16) | u32::from(SPIRV_OP_CAPABILITY)).to_le_bytes());
    assert_eq!(
        validate_spirv_binary(&bad_insn, None, None, ShaderCompilePolicy::Standard)
            .unwrap_err()
            .code(),
        "spirv_malformed_instruction"
    );

    // 9. Missing / mismatched OpEntryPoint stage or name
    let vs_only = build_spirv_binary(
        0x0001_0300,
        10,
        0,
        &[1],
        &[(SPIRV_EXECUTION_MODEL_VERTEX, 2, "vs_main")],
    );
    assert_eq!(
        validate_spirv_binary(
            &vs_only,
            Some(ShaderStage::Fragment),
            Some("vs_main"),
            ShaderCompilePolicy::Standard,
        )
        .unwrap_err()
        .code(),
        "spirv_missing_entry_point"
    );
    assert_eq!(
        validate_spirv_binary(
            &vs_only,
            Some(ShaderStage::Vertex),
            Some("other_entry"),
            ShaderCompilePolicy::Standard,
        )
        .unwrap_err()
        .code(),
        "spirv_missing_entry_point"
    );

    // 10. Disallowed SPIR-V capabilities per policy
    let kernel_cap = build_spirv_binary(
        0x0001_0300,
        10,
        0,
        &[6], // Capability::Kernel
        &[(SPIRV_EXECUTION_MODEL_GL_COMPUTE, 2, "main")],
    );
    assert_eq!(
        validate_spirv_binary(&kernel_cap, None, None, ShaderCompilePolicy::Standard)
            .unwrap_err()
            .code(),
        "disallowed_capability"
    );

    let atomic_cap = build_spirv_binary(
        0x0001_0300,
        10,
        0,
        &[1, 4445], // Shader + AtomicStorageOps
        &[(SPIRV_EXECUTION_MODEL_FRAGMENT, 2, "main")],
    );
    assert!(
        validate_spirv_binary(
            &atomic_cap,
            Some(ShaderStage::Fragment),
            Some("main"),
            ShaderCompilePolicy::Standard,
        )
        .is_ok()
    );
    assert_eq!(
        validate_spirv_binary(
            &atomic_cap,
            Some(ShaderStage::Fragment),
            Some("main"),
            ShaderCompilePolicy::Restricted,
        )
        .unwrap_err()
        .code(),
        "disallowed_capability"
    );
}

#[test]
fn http_compile_wgsl_input_parsing_raw_json_and_422_errors() {
    // Raw WGSL + query parameters
    let raw_wgsl = "@fragment fn backdrop_fs() -> @location(0) vec4<f32> { return vec4<f32>(0.2); }";
    let parsed_raw = parse_compile_wgsl_http_input(
        "/gpu/compile_wgsl?surface_id=17&stage=fs&entry=backdrop_fs&sm=75&policy=backdrop",
        raw_wgsl,
    )
    .expect("raw WGSL body parses");
    assert_eq!(parsed_raw.surface_id, 17);
    assert_eq!(parsed_raw.stage, "fs");
    assert_eq!(parsed_raw.entry, "backdrop_fs");
    assert_eq!(parsed_raw.sm, Some(75));
    assert_eq!(parsed_raw.policy, ShaderCompilePolicy::Restricted);
    assert_eq!(parsed_raw.wgsl, raw_wgsl);

    // JSON body with escapes and UTF-8 / \u0020
    let json_body = r#"{
        "surface_id": 99,
        "stage": "vertex",
        "entry": "vs_entry",
        "sm": 75,
        "policy": "standard",
        "wgsl": "@vertex\nfn vs_entry() -> @builtin(position) vec4<f32> {\n  // \"quote\" \\ {} \u0021\n  return vec4<f32>(0.0, 0.0, 0.0, 1.0);\n}"
    }"#;
    let parsed_json =
        parse_compile_wgsl_http_input("/gpu/compile_wgsl", json_body).expect("JSON body parses");
    assert_eq!(parsed_json.surface_id, 99);
    assert_eq!(parsed_json.stage, "vertex");
    assert_eq!(parsed_json.entry, "vs_entry");
    assert_eq!(parsed_json.sm, Some(75));
    assert_eq!(parsed_json.policy, ShaderCompilePolicy::Standard);
    assert!(parsed_json.wgsl.contains("// \"quote\" \\ {} !"));

    // Fail-closed JSON error cases
    assert_eq!(
        parse_compile_wgsl_http_input("/gpu/compile_wgsl", "{\"surface_id\":0,\"stage\":\"fs\",\"wgsl\":\"x\"}")
            .unwrap_err()
            .code(),
        "surface_id_required"
    );
    assert_eq!(
        parse_compile_wgsl_http_input("/gpu/compile_wgsl", "{\"surface_id\":1,\"policy\":\"unsafe_mode\",\"wgsl\":\"x\"}")
            .unwrap_err()
            .code(),
        "invalid_policy"
    );
    assert_eq!(
        parse_compile_wgsl_http_input("/gpu/compile_wgsl", "{\"surface_id\":1,\"stage\":\"fs\"}")
            .unwrap_err()
            .code(),
        "wgsl_empty"
    );
    assert_eq!(
        parse_compile_wgsl_http_input("/gpu/compile_wgsl", "{not valid json")
            .unwrap_err()
            .code(),
        "invalid_request"
    );
}

#[test]
fn end_to_end_session_handle_minting_isolation_and_teardown_reclamation() {
    const COMPILER_ID: u64 = 0xDEAD_BEEF_CAFE_BABE;
    let s1 = SurfaceId::new(101).unwrap();
    let s2 = SurfaceId::new(202).unwrap();
    let mut reg: ShaderHandleRegistry<u32> = ShaderHandleRegistry::new(Some(75), COMPILER_ID);

    let wgsl_s1 = "@fragment fn effect_fs() -> @location(0) vec4<f32> { return vec4<f32>(0.5); }";
    let naga_hash_s1: u64 = 0x1122_3344_5566_7788;
    let req_s1 = validate_wgsl_request(
        WgslCompileRequest {
            surface_id: s1.get(),
            source: wgsl_s1,
            stage: "fs",
            entry: "effect_fs",
            requested_sm: Some(75),
            policy: ShaderCompilePolicy::Restricted,
        },
        reg.active_sm(),
    )
    .expect("valid s1 request");

    // Cross-SM CRNV binary MUST fail closed before binding or minting handles!
    let wrong_sm_crnv = dummy_crnv(86, 4, 0xAA);
    let err = bind_session_shader(&mut reg, &req_s1, Some(naga_hash_s1), &wrong_sm_crnv, |_| {
        Ok(999u32)
    })
    .unwrap_err();
    assert_eq!(
        err,
        WgslPipelineError::Registry(ShaderRegistryError::CrnvSmMismatch {
            expected: 75,
            got: 86,
        })
    );
    assert_eq!(reg.handle_count(), 0);
    assert_eq!(reg.pack_stats(), (0, 0));

    // Valid sm_75 CRNV binds Session CRNP v2 pack + mints opaque handle attributed to s1.
    let crnv_s1 = dummy_crnv(75, 4, 0x11);
    let (binding_s1, reclaimed0) =
        bind_session_shader(&mut reg, &req_s1, Some(naga_hash_s1), &crnv_s1, |blob| {
            assert_eq!(blob.sm, 75);
            Ok(7001u32)
        })
        .expect("s1 session shader bound");
    assert!(reclaimed0.is_empty());
    assert_eq!(binding_s1.owner, s1);
    assert_eq!(binding_s1.compiler_id, COMPILER_ID);
    assert_eq!(binding_s1.target_sm, 75);
    assert_eq!(binding_s1.wgsl_hash, req_s1.wgsl_hash);
    assert_eq!(binding_s1.naga_hash, Some(naga_hash_s1));
    assert_eq!(reg.surface_handle_count(s1), 1);
    assert_eq!(reg.pack_stats(), (1, 2)); // Both WGSL and Naga IR keys indexed

    // Owner surface authorizes handle; attribution preserves metadata cleanly.
    let (attr, &payload) = reg
        .authorize(binding_s1.handle, SurfaceScope::Surface(s1))
        .expect("s1 authorizes own handle");
    assert_eq!(payload, 7001);
    assert_eq!(attr.scope, ShaderPackScope::Session);
    assert_eq!(attr.owner_surface, SurfaceScope::Surface(s1));
    assert_eq!(attr.compiler_id, COMPILER_ID);
    assert_eq!(attr.source_kind, ShaderSourceKind::Wgsl);
    assert_eq!(attr.source_hash, req_s1.wgsl_hash);
    assert_eq!(attr.target_sm, 75);
    assert_eq!(attr.origin, TrustedShaderOrigin::VerifiedCrnpPack);
    assert_eq!(attr.pack_id, Some(binding_s1.pack_id));

    // Same owning surface can also resolve the matching Naga IR module key from the same session pack.
    let (naga_handle_s1, cached) = reg
        .resolve_and_mint(
            SurfaceScope::Surface(s1),
            ShaderSourceKind::Naga,
            naga_hash_s1,
            &[],
            "effect_fs",
            "effect_fs",
            75,
            |_| Ok::<u32, ()>(7002u32),
        )
        .expect("s1 resolves Naga IR stage from same CRNP v2 session pack");
    assert!(!cached);
    assert_eq!(reg.surface_handle_count(s1), 2);
    assert_eq!(
        *reg.authorize(naga_handle_s1, SurfaceScope::Surface(s1)).unwrap().1,
        7002
    );

    // Zero cross-surface leakage: Global context and sibling surface s2 are denied fail-closed.
    assert_eq!(
        reg.authorize(binding_s1.handle, SurfaceScope::Surface(s2)),
        Err(ShaderRegistryError::CrossSurfaceAccessDenied {
            owner: SurfaceScope::Surface(s1),
            requester: SurfaceScope::Surface(s2),
        })
    );
    assert_eq!(
        reg.authorize(binding_s1.handle, SurfaceScope::Global),
        Err(ShaderRegistryError::CrossSurfaceAccessDenied {
            owner: SurfaceScope::Surface(s1),
            requester: SurfaceScope::Global,
        })
    );
    let miss_s2 = reg.resolve_and_mint(
        SurfaceScope::Surface(s2),
        ShaderSourceKind::Wgsl,
        req_s1.wgsl_hash,
        &[],
        "effect_fs",
        "effect_fs",
        75,
        |_| Ok::<u32, ()>(9999u32),
    );
    assert!(matches!(
        miss_s2,
        Err(cranos_runtime::shader_handles::ResolveStageError::Registry(
            ShaderRegistryError::StageNotFound
        ))
    ));

    // Bind an independent shader for surface s2 so we prove s1 teardown doesn't disturb s2.
    let req_s2 = validate_wgsl_request(
        WgslCompileRequest {
            surface_id: s2.get(),
            source: "@vertex fn vs_s2() {}",
            stage: "vs",
            entry: "vs_s2",
            requested_sm: Some(75),
            policy: ShaderCompilePolicy::Standard,
        },
        reg.active_sm(),
    )
    .unwrap();
    let crnv_s2 = dummy_crnv(75, 0, 0x22);
    let (binding_s2, _) =
        bind_session_shader(&mut reg, &req_s2, None, &crnv_s2, |_| Ok(8001u32)).unwrap();
    assert_eq!(reg.surface_handle_count(s2), 1);

    // Teardown revocation reclaims s1's session pack and both handles cleanly while leaving s2 alive.
    let report = reg.revoke_surface(s1);
    assert_eq!(report.packs_removed, 1);
    assert_eq!(report.handles_revoked, 2);
    assert_eq!(reg.surface_handle_count(s1), 0);
    assert_eq!(reg.surface_handle_count(s2), 1);
    assert_eq!(reg.pack_stats().0, 1);
    let reclaimed_vals: Vec<u32> = report.reclaimed.iter().map(|&(_, v)| v).collect();
    assert!(reclaimed_vals.contains(&7001));
    assert!(reclaimed_vals.contains(&7002));

    // Revoked handles fail closed even for s1; s2 remains valid.
    assert_eq!(
        reg.authorize(binding_s1.handle, SurfaceScope::Surface(s1)),
        Err(ShaderRegistryError::InvalidOrRevokedHandle)
    );
    assert_eq!(
        reg.authorize(naga_handle_s1, SurfaceScope::Surface(s1)),
        Err(ShaderRegistryError::InvalidOrRevokedHandle)
    );
    assert_eq!(
        *reg.authorize(binding_s2.handle, SurfaceScope::Surface(s2)).unwrap().1,
        8001
    );

    // Verify CRNP v2 header parsing and Python/Rust canonical override hash equivalence.
    let v2_sample = cranos_runtime::shader_handles::encode_crnp_v2_pack(75, COMPILER_ID, &[]);
    let hdr = crnp_header(&v2_sample).unwrap();
    assert_eq!(hdr.version, 2);
    assert_eq!(hdr.compiler_id, COMPILER_ID);
    assert_eq!(
        cranos_runtime::shader_handles::canonical_overrides_hash(&[
            ("BLUR_BLOCK", 4.0),
            ("BLUR_TILE_MODE", 2.0),
        ]),
        0x41D2_0546_70AF_FA92
    );
}
