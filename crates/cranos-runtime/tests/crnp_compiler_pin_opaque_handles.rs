use cranos_runtime::shader_handles::{
    CanonicalHasher, CrnpStageKey, ResolveStageError, ShaderHandleRegistry, ShaderPackScope,
    ShaderRegistryError, ShaderSourceKind, SurfaceId, SurfaceScope, TrustedShaderOrigin,
    UnifiedShaderKey, canonical_overrides_hash, crnp_header, encode_crnp_v1_pack,
    encode_crnp_v2_pack, encode_crnv_bytes_for_sm, fnv1a64, parse_pinned_mesa_version,
    pinned_nak_provenance_compiler_id, wgsl_source_hash,
};
use cranos_runtime::wgsl_pipeline::{
    ShaderCompilePolicy, ValidatedWgslRequest, bind_session_shader,
};

fn dummy_crnv(sm: u32, stage: u32, tag: u8) -> Vec<u8> {
    let mut hdr = [0u32; 32];
    hdr[0] = 0x0002_5482 ^ u32::from(tag);
    let code = [tag; 16];
    encode_crnv_bytes_for_sm(sm, stage, 24, &hdr, &code)
}

fn naga_ir_digest(workgroup_x: u32, override_default: f32) -> u64 {
    let mut h = CanonicalHasher::naga();
    h.write_tag(0x04);
    h.write_len(2);
    h.write_opt_str(Some("SHAPE_TIER"));
    h.write_opt_str(Some("BLUR_BLOCK"));
    h.write_tag(0x06);
    h.write_f32(override_default);
    h.write_tag(0x08);
    h.write_str("fs_main");
    h.write_u32(workgroup_x);
    h.finish()
}

#[test]
fn pinned_nak_provenance_id_is_nonzero_deterministic_and_sensitive() {
    let build_sh = include_str!("../../../scripts/build_nak_compiler.sh");
    let nak_c = include_bytes!("../../../scripts/cranos_nak_compile.c");
    let mesa_ver = parse_pinned_mesa_version(build_sh).expect("MESA_VER in build_nak_compiler.sh");
    assert_eq!(mesa_ver, "26.0.1");

    let id1 = pinned_nak_provenance_compiler_id(mesa_ver, nak_c);
    let id2 = pinned_nak_provenance_compiler_id(mesa_ver, nak_c);
    assert_ne!(id1, 0);
    assert_eq!(id1, id2);

    let bumped_ver = pinned_nak_provenance_compiler_id("26.0.2", nak_c);
    assert_ne!(bumped_ver, id1);

    let mut mutated_c = nak_c.to_vec();
    mutated_c[0] ^= 0x01;
    assert_ne!(pinned_nak_provenance_compiler_id(mesa_ver, &mutated_c), id1);
}

#[test]
fn pinned_compiler_id_naga_override_specialization_and_stale_rejection() {
    let build_sh = include_str!("../../../scripts/build_nak_compiler.sh");
    let nak_c = include_bytes!("../../../scripts/cranos_nak_compile.c");
    let mesa_ver = parse_pinned_mesa_version(build_sh).unwrap();
    let pinned_id = pinned_nak_provenance_compiler_id(mesa_ver, nak_c);
    let stale_id = pinned_nak_provenance_compiler_id("25.3.0", nak_c);
    assert_ne!(pinned_id, stale_id);

    let mut reg: ShaderHandleRegistry<u64> = ShaderHandleRegistry::new(Some(75), pinned_id);
    assert!(reg.is_compiler_id_pinned());
    assert_eq!(reg.expected_compiler_id(), pinned_id);

    let naga_hash = naga_ir_digest(1, 0.25);
    let ov = [("SHAPE_TIER", 2.0), ("BLUR_BLOCK", 4.0)];
    let ov_perm = [("BLUR_BLOCK", 4.0), ("SHAPE_TIER", 2.0)];
    let ov_hash = canonical_overrides_hash(&ov);
    assert_eq!(ov_hash, canonical_overrides_hash(&ov_perm));
    assert_ne!(ov_hash, 0);

    let naga_key = CrnpStageKey {
        source_hash: naga_hash,
        overrides_hash: ov_hash,
        entry_hash: fnv1a64(b"fs_main"),
    };
    let crnv_75 = dummy_crnv(75, 4, 0x5A);
    let crnv_86 = dummy_crnv(86, 4, 0x6B);
    let s1 = SurfaceId::new(401).unwrap();

    let stale_pack = encode_crnp_v2_pack(75, stale_id, &[(naga_key, &crnv_75)]);
    assert_eq!(
        reg.register_pack(
            ShaderPackScope::Session,
            SurfaceScope::Surface(s1),
            &stale_pack,
        )
        .unwrap_err(),
        ShaderRegistryError::CompilerIdMismatch {
            expected: pinned_id,
            got: stale_id,
        }
    );

    let zero_pack = encode_crnp_v2_pack(75, 0, &[(naga_key, &crnv_75)]);
    assert_eq!(
        reg.register_pack(
            ShaderPackScope::Session,
            SurfaceScope::Surface(s1),
            &zero_pack,
        )
        .unwrap_err(),
        ShaderRegistryError::CompilerIdMismatch {
            expected: pinned_id,
            got: 0,
        }
    );

    let v1_pack = encode_crnp_v1_pack(75, &[(naga_hash, fnv1a64(b"fs_main"), &crnv_75)]);
    assert_eq!(
        reg.register_pack(
            ShaderPackScope::Session,
            SurfaceScope::Surface(s1),
            &v1_pack,
        )
        .unwrap_err(),
        ShaderRegistryError::V1PackRejectedWhenCompilerPinned {
            expected: pinned_id,
        }
    );

    let cross_sm_pack = encode_crnp_v2_pack(86, pinned_id, &[(naga_key, &crnv_86)]);
    assert_eq!(
        reg.register_pack(
            ShaderPackScope::Session,
            SurfaceScope::Surface(s1),
            &cross_sm_pack,
        )
        .unwrap_err(),
        ShaderRegistryError::SmMismatch {
            expected: 75,
            got: 86,
        }
    );

    let valid_pack = encode_crnp_v2_pack(75, pinned_id, &[(naga_key, &crnv_75)]);
    let hdr = crnp_header(&valid_pack).expect("valid v2 header");
    assert_eq!(hdr.version, 2);
    assert_eq!(hdr.compiler_id, pinned_id);
    assert_eq!(hdr.sm, 75);
    reg.register_pack(
        ShaderPackScope::Session,
        SurfaceScope::Surface(s1),
        &valid_pack,
    )
    .expect("matching pinned Naga pack accepted");

    let (h, cached) = reg
        .resolve_and_mint(
            SurfaceScope::Surface(s1),
            ShaderSourceKind::Naga,
            naga_hash,
            &ov_perm,
            "fs_main",
            "fs_main?BLUR_BLOCK=4&SHAPE_TIER=2",
            75,
            |blob| Ok::<u64, ()>(u64::from(blob.code[0])),
        )
        .expect("override-specialized Naga stage resolves");
    assert!(!cached);
    let attr = reg.attribution(h).expect("handle attribution");
    assert_eq!(attr.compiler_id, pinned_id);
    assert_eq!(attr.source_kind, ShaderSourceKind::Naga);
    assert_eq!(attr.overrides_hash, ov_hash);
    assert_eq!(attr.target_sm, 75);
    assert_eq!(attr.owner_surface, SurfaceScope::Surface(s1));

    let wrong_ov_err = reg
        .resolve_and_mint(
            SurfaceScope::Surface(s1),
            ShaderSourceKind::Naga,
            naga_hash,
            &[("SHAPE_TIER", 1.0)],
            "fs_main",
            "fs_main?SHAPE_TIER=1",
            75,
            |_| Ok::<u64, ()>(0),
        )
        .unwrap_err();
    assert_eq!(
        wrong_ov_err,
        ResolveStageError::Registry(ShaderRegistryError::StageNotFound)
    );
}

#[test]
fn opaque_per_surface_handles_compiler_attribution_isolation_and_zero_leak_revocation() {
    let pinned_id = pinned_nak_provenance_compiler_id(
        "26.0.1",
        include_bytes!("../../../scripts/cranos_nak_compile.c"),
    );
    let mut reg: ShaderHandleRegistry<u64> = ShaderHandleRegistry::new(Some(75), pinned_id);
    let surface_a = SurfaceId::new(1001).unwrap();
    let surface_b = SurfaceId::new(1002).unwrap();

    let wgsl = "@fragment fn fs_custom() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }";
    let naga_hash = naga_ir_digest(4, 0.5);
    let crnv_a = dummy_crnv(75, 4, 0xAA);
    let crnv_base = dummy_crnv(75, 4, 0xBB);

    let base_key =
        UnifiedShaderKey::from_wgsl("cranos://system/base.wgsl", &[], "base_fs", pinned_id, 75);
    let base_pack = encode_crnp_v2_pack(75, pinned_id, &[(base_key.crnp_stage_key(), &crnv_base)]);
    reg.load_base_pack(&base_pack)
        .expect("load pinned base pack");

    let req_a = ValidatedWgslRequest {
        owner: surface_a,
        source: wgsl,
        wgsl_hash: wgsl_source_hash(wgsl),
        stage: cranos_runtime::wgsl_pipeline::ShaderStage::Fragment,
        entry: "fs_custom",
        target_sm: 75,
        policy: ShaderCompilePolicy::Restricted,
    };
    let (binding_a, _) = bind_session_shader(&mut reg, &req_a, Some(naga_hash), &crnv_a, |b| {
        Ok::<u64, cranos_runtime::wgsl_pipeline::WgslPipelineError>(u64::from(b.code[0]))
    })
    .expect("bind session shader exclusively to Surface A");

    assert_eq!(binding_a.owner, surface_a);
    assert_eq!(binding_a.compiler_id, pinned_id);
    assert_eq!(binding_a.naga_hash, Some(naga_hash));

    let (attr_a, &payload_a) = reg
        .authorize(binding_a.handle, SurfaceScope::Surface(surface_a))
        .expect("Surface A authorized for its own handle");
    assert_eq!(payload_a, 0xAA);
    assert_eq!(attr_a.compiler_id, pinned_id);
    assert_eq!(attr_a.owner_surface, SurfaceScope::Surface(surface_a));
    assert_eq!(attr_a.origin, TrustedShaderOrigin::VerifiedCrnpPack);
    assert!(attr_a.pack_id.is_some());

    let direct_key = UnifiedShaderKey::from_naga_hash(naga_hash, &[], "fs_direct", pinned_id, 75);
    let stale_direct_key =
        UnifiedShaderKey::from_naga_hash(naga_hash, &[], "fs_direct", pinned_id ^ 1, 75);
    assert_eq!(
        reg.mint_from_trusted_blob(
            ShaderPackScope::Session,
            SurfaceScope::Surface(surface_a),
            TrustedShaderOrigin::TrustedBuilderCompiler,
            &crnv_a,
            stale_direct_key,
            0xCC,
        )
        .unwrap_err(),
        ShaderRegistryError::CompilerIdMismatch {
            expected: pinned_id,
            got: pinned_id ^ 1,
        }
    );
    let direct_handle = reg
        .mint_from_trusted_blob(
            ShaderPackScope::Session,
            SurfaceScope::Surface(surface_a),
            TrustedShaderOrigin::TrustedBuilderCompiler,
            &crnv_a,
            direct_key,
            0xCC,
        )
        .expect("mint trusted builder handle for Surface A");
    let (direct_attr, &direct_payload) = reg
        .authorize(direct_handle, SurfaceScope::Surface(surface_a))
        .expect("Surface A authorized for direct trusted builder handle");
    assert_eq!(direct_payload, 0xCC);
    assert_eq!(direct_attr.compiler_id, pinned_id);
    assert_eq!(
        direct_attr.origin,
        TrustedShaderOrigin::TrustedBuilderCompiler
    );
    assert_eq!(
        reg.authorize(direct_handle, SurfaceScope::Surface(surface_b))
            .unwrap_err(),
        ShaderRegistryError::CrossSurfaceAccessDenied {
            owner: SurfaceScope::Surface(surface_a),
            requester: SurfaceScope::Surface(surface_b),
        }
    );

    assert_eq!(
        reg.authorize(binding_a.handle, SurfaceScope::Surface(surface_b))
            .unwrap_err(),
        ShaderRegistryError::CrossSurfaceAccessDenied {
            owner: SurfaceScope::Surface(surface_a),
            requester: SurfaceScope::Surface(surface_b),
        }
    );
    assert_eq!(
        reg.authorize(binding_a.handle, SurfaceScope::Global)
            .unwrap_err(),
        ShaderRegistryError::CrossSurfaceAccessDenied {
            owner: SurfaceScope::Surface(surface_a),
            requester: SurfaceScope::Global,
        }
    );

    let (h_base_b, _) = reg
        .resolve_and_mint(
            SurfaceScope::Surface(surface_b),
            ShaderSourceKind::Wgsl,
            base_key.source_hash,
            &[],
            "base_fs",
            "base_fs",
            75,
            |b| Ok::<u64, ()>(u64::from(b.code[0])),
        )
        .expect("system base pack remains usable by Surface B");
    assert_eq!(
        *reg.authorize(h_base_b, SurfaceScope::Surface(surface_b))
            .unwrap()
            .1,
        0xBB
    );

    let revoked = reg.revoke_surface(surface_a);
    assert_eq!(revoked.handles_revoked, 2);
    assert_eq!(revoked.packs_removed, 1);
    assert_eq!(reg.surface_handle_count(surface_a), 0);
    assert_eq!(
        reg.authorize(binding_a.handle, SurfaceScope::Surface(surface_a))
            .unwrap_err(),
        ShaderRegistryError::InvalidOrRevokedHandle
    );
    assert_eq!(
        reg.authorize(direct_handle, SurfaceScope::Surface(surface_a))
            .unwrap_err(),
        ShaderRegistryError::InvalidOrRevokedHandle
    );

    let handles_before_churn = reg.handle_count();
    let packs_before_churn = reg.pack_stats().0;
    for idx in 1..=100u64 {
        let sid = SurfaceId::new(2000 + idx).unwrap();
        let req = ValidatedWgslRequest {
            owner: sid,
            source: wgsl,
            wgsl_hash: wgsl_source_hash(wgsl).wrapping_add(idx),
            stage: cranos_runtime::wgsl_pipeline::ShaderStage::Fragment,
            entry: "fs_custom",
            target_sm: 75,
            policy: ShaderCompilePolicy::Standard,
        };
        let (b, _) = bind_session_shader(&mut reg, &req, None, &crnv_a, |blob| {
            Ok::<u64, cranos_runtime::wgsl_pipeline::WgslPipelineError>(u64::from(blob.code[0]))
        })
        .expect("mint session handle");
        let rep = reg.revoke_surface(sid);
        assert_eq!(rep.handles_revoked, 1);
        assert_eq!(rep.packs_removed, 1);
        assert_eq!(
            reg.authorize(b.handle, SurfaceScope::Surface(sid))
                .unwrap_err(),
            ShaderRegistryError::InvalidOrRevokedHandle
        );
    }
    assert_eq!(reg.handle_count(), handles_before_churn);
    assert_eq!(reg.pack_stats().0, packs_before_churn);
}
