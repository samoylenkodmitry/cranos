use cranos_runtime::shader_handles::{
    CRNP_MAGIC, CanonicalHasher, CrnpStageKey, ResolveStageError, ShaderHandleRegistry,
    ShaderPackScope, ShaderRegistryError, ShaderSourceKind, SurfaceId, SurfaceScope,
    TrustedShaderOrigin, UnifiedShaderKey, canonical_overrides_hash, crnp_header,
    encode_crnp_v1_pack, encode_crnp_v2_pack, encode_crnv_bytes_for_sm, fnv1a64, lookup_crnp_key,
    parse_crnv, wgsl_source_hash,
};

const COMPILER_A: u64 = 0xDEAD_BEEF_CAFE_2601;
const COMPILER_B: u64 = 0x0000_0000_BEEF_2509;

fn dummy_crnv(sm: u32, stage: u32, tag: u8) -> Vec<u8> {
    let mut hdr = [0u32; 32];
    hdr[0] = 0x0002_5482 ^ tag as u32;
    let code = [tag; 16];
    encode_crnv_bytes_for_sm(sm, stage, 24, &hdr, &code)
}

fn canonical_naga_fixture(workgroup_x: u32, constant_val: f32, extra_stmt: bool) -> u64 {
    let mut h = CanonicalHasher::naga();
    // Types arena (spans omitted by canonical representation)
    h.write_tag(0x01);
    h.write_len(2);
    h.write_handle(0);
    h.write_opt_str(Some("f32"));
    h.write_tag(1);
    h.write_tag(3);
    h.write_u8(4);

    h.write_handle(1);
    h.write_opt_str(Some("vec4f"));
    h.write_tag(2);
    h.write_u8(4);
    h.write_tag(3);
    h.write_u8(4);

    // Literal + entry point workgroup
    h.write_tag(0x06);
    h.write_len(1);
    h.write_handle(0);
    h.write_tag(1);
    h.write_tag(2);
    h.write_f32(constant_val);

    h.write_tag(0x08);
    h.write_len(1);
    h.write_str("fs_main");
    h.write_tag(4);
    h.write_u32(workgroup_x);
    h.write_u32(1);
    h.write_u32(1);
    if extra_stmt {
        h.write_tag(8);
        h.write_opt_handle(Some(0));
    }
    h.finish()
}

#[test]
fn deterministic_crnp_v2_key_hashing_for_wgsl_naga_and_overrides() {
    let wgsl = "@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }";

    // Canonical overrides hash: empty == 0, permutation-invariant, duplicate last-wins, sign-sensitive.
    assert_eq!(canonical_overrides_hash(&[]), 0);
    let ov_a = canonical_overrides_hash(&[("SHAPE_TIER", 2.0), ("BLUR_BLOCK", 4.0), ("SHAPE_DITHER", 1.0)]);
    let ov_b = canonical_overrides_hash(&[("SHAPE_DITHER", 1.0), ("BLUR_BLOCK", 4.0), ("SHAPE_TIER", 2.0)]);
    assert_eq!(ov_a, ov_b);
    assert_ne!(ov_a, 0);

    let ov_two = canonical_overrides_hash(&[("SHAPE_TIER", 2.0), ("BLUR_BLOCK", 4.0)]);
    let dup_last = canonical_overrides_hash(&[
        ("SHAPE_TIER", 1.0),
        ("BLUR_BLOCK", 4.0),
        ("SHAPE_TIER", 2.0),
    ]);
    assert_eq!(dup_last, ov_two);
    assert_ne!(dup_last, ov_a);

    let key_wgsl_1 = UnifiedShaderKey::from_wgsl(
        wgsl,
        &[("SHAPE_TIER", 2.0), ("BLUR_BLOCK", 4.0)],
        "fs_main",
        COMPILER_A,
        75,
    );
    let key_wgsl_2 = UnifiedShaderKey::from_wgsl(
        wgsl,
        &[("BLUR_BLOCK", 4.0), ("SHAPE_TIER", 2.0)],
        "fs_main",
        COMPILER_A,
        75,
    );
    assert_eq!(key_wgsl_1, key_wgsl_2);
    assert_eq!(key_wgsl_1.source_kind, ShaderSourceKind::Wgsl);
    assert_eq!(key_wgsl_1.source_hash, wgsl_source_hash(wgsl));

    // Canonical Naga structural hash is deterministic, domain-separated from WGSL, and sensitive to IR changes.
    let naga_base_a = canonical_naga_fixture(1, 0.5, false);
    let naga_base_b = canonical_naga_fixture(1, 0.5, false);
    assert_eq!(naga_base_a, naga_base_b);
    assert_ne!(naga_base_a, wgsl_source_hash(wgsl));
    assert_ne!(naga_base_a, canonical_naga_fixture(8, 0.5, false));
    assert_ne!(naga_base_a, canonical_naga_fixture(1, 0.75, false));
    assert_ne!(naga_base_a, canonical_naga_fixture(1, 0.5, true));
    // Signed zero bit distinction for bitcast fidelity, while NaN is canonicalized.
    assert_ne!(
        canonical_naga_fixture(1, 0.0f32, false),
        canonical_naga_fixture(1, -0.0f32, false)
    );
    assert_eq!(
        canonical_naga_fixture(1, f32::from_bits(0x7FC0_0001), false),
        canonical_naga_fixture(1, f32::from_bits(0x7FFF_FFFF), false)
    );

    let key_naga = UnifiedShaderKey::from_naga_hash(
        naga_base_a,
        &[("BLUR_BLOCK", 4.0), ("SHAPE_TIER", 2.0)],
        "fs_main",
        COMPILER_A,
        75,
    );
    assert_eq!(key_naga.source_kind, ShaderSourceKind::Naga);
    assert_eq!(key_naga.overrides_hash, key_wgsl_1.overrides_hash);
    assert_ne!(key_naga, key_wgsl_1);

    // Encode CRNP v2 pack containing both WGSL and Naga stage keys and verify exact lookup.
    let vs_blob = dummy_crnv(75, 0, 0x11);
    let fs_naga_blob = dummy_crnv(75, 4, 0x22);
    let pack = encode_crnp_v2_pack(
        75,
        COMPILER_A,
        &[
            (key_wgsl_1.crnp_stage_key(), &vs_blob),
            (key_naga.crnp_stage_key(), &fs_naga_blob),
        ],
    );
    let hdr = crnp_header(&pack).expect("valid CRNP v2 header");
    assert_eq!(hdr.version, 2);
    assert_eq!(hdr.sm, 75);
    assert_eq!(hdr.compiler_id, COMPILER_A);
    assert_eq!(hdr.entry_count, 2);

    assert_eq!(lookup_crnp_key(&pack, key_wgsl_2.crnp_stage_key()), Some(vs_blob.as_slice()));
    assert_eq!(lookup_crnp_key(&pack, key_naga.crnp_stage_key()), Some(fs_naga_blob.as_slice()));
    // Mismatched overrides hash misses.
    let wrong_ov_key = CrnpStageKey {
        overrides_hash: 0,
        ..key_naga.crnp_stage_key()
    };
    assert_eq!(lookup_crnp_key(&pack, wrong_ov_key), None);
}

#[test]
fn pinned_compiler_id_and_sm_mismatch_reject_fail_closed() {
    let wgsl = "fn fs_main() {}";
    let naga_hash = canonical_naga_fixture(1, 1.0, false);
    let crnv_75 = dummy_crnv(75, 4, 0x33);
    let crnv_86 = dummy_crnv(86, 4, 0x44);

    let wgsl_key = CrnpStageKey {
        source_hash: wgsl_source_hash(wgsl),
        overrides_hash: canonical_overrides_hash(&[("BLUR_BLOCK", 4.0)]),
        entry_hash: fnv1a64(b"fs_main"),
    };
    let naga_key = CrnpStageKey {
        source_hash: naga_hash,
        overrides_hash: wgsl_key.overrides_hash,
        entry_hash: wgsl_key.entry_hash,
    };

    // Unpinned initially (0), loading pinned Base CRNP v2 pack populates expected_compiler_id.
    let mut reg: ShaderHandleRegistry<u64> = ShaderHandleRegistry::new(Some(75), 0);
    assert_eq!(reg.expected_compiler_id(), 0);
    assert!(!reg.is_compiler_id_pinned());

    let pinned_base_pack = encode_crnp_v2_pack(75, COMPILER_A, &[(wgsl_key, &crnv_75)]);
    let (count, _) = reg.load_base_pack(&pinned_base_pack).expect("base v2 pack pins compiler");
    assert_eq!(count, 1);
    assert_eq!(reg.expected_compiler_id(), COMPILER_A);
    assert!(reg.is_compiler_id_pinned());

    // Resolve both via Base pack (WGSL) and a Session pack stamped with matching compiler + SM (Naga).
    let s1 = SurfaceId::new(101).unwrap();
    let session_naga_pack = encode_crnp_v2_pack(75, COMPILER_A, &[(naga_key, &crnv_75)]);
    reg.register_pack(ShaderPackScope::Session, SurfaceScope::Surface(s1), &session_naga_pack)
        .expect("matching SM + compiler_id accepted");

    let (h_naga, cached0) = reg
        .resolve_and_mint(
            SurfaceScope::Surface(s1),
            ShaderSourceKind::Naga,
            naga_hash,
            &[("BLUR_BLOCK", 4.0)],
            "fs_main",
            "fs_main",
            75,
            |blob| Ok::<u64, ()>(blob.num_gprs as u64),
        )
        .expect("Naga stage resolves through CRNP v2");
    assert!(!cached0);
    assert_eq!(reg.attribution(h_naga).unwrap().compiler_id, COMPILER_A);
    assert_eq!(reg.attribution(h_naga).unwrap().source_kind, ShaderSourceKind::Naga);

    // Reject stale cross-Mesa compiler ID in Session, App, and Base scopes fail-closed!
    let stale_compiler_pack = encode_crnp_v2_pack(75, COMPILER_B, &[(wgsl_key, &crnv_75)]);
    assert_eq!(
        reg.register_pack(ShaderPackScope::Session, SurfaceScope::Surface(s1), &stale_compiler_pack)
            .unwrap_err(),
        ShaderRegistryError::CompilerIdMismatch {
            expected: COMPILER_A,
            got: COMPILER_B,
        }
    );
    assert_eq!(
        reg.load_base_pack(&stale_compiler_pack).unwrap_err(),
        ShaderRegistryError::CompilerIdMismatch {
            expected: COMPILER_A,
            got: COMPILER_B,
        }
    );

    // Reject CRNP v2 wildcard compiler_id == 0 once pinned!
    let wildcard_v2_pack = encode_crnp_v2_pack(75, 0, &[(wgsl_key, &crnv_75)]);
    assert_eq!(
        reg.register_pack(ShaderPackScope::Session, SurfaceScope::Surface(s1), &wildcard_v2_pack)
            .unwrap_err(),
        ShaderRegistryError::CompilerIdMismatch {
            expected: COMPILER_A,
            got: 0,
        }
    );

    // Reject CRNP v1 wildcard pack once compiler_id is pinned!
    let v1_pack = encode_crnp_v1_pack(75, &[(wgsl_source_hash(wgsl), fnv1a64(b"fs_main"), &crnv_75)]);
    assert_eq!(
        reg.register_pack(ShaderPackScope::Session, SurfaceScope::Surface(s1), &v1_pack)
            .unwrap_err(),
        ShaderRegistryError::V1PackRejectedWhenCompilerPinned {
            expected: COMPILER_A,
        }
    );
    assert_eq!(
        reg.load_base_pack(&v1_pack).unwrap_err(),
        ShaderRegistryError::V1PackRejectedWhenCompilerPinned {
            expected: COMPILER_A,
        }
    );

    // Reject cross-SM pack (sm_86 vs active sm_75) and unsupported SM pack fail-closed!
    let cross_sm_pack = encode_crnp_v2_pack(86, COMPILER_A, &[(wgsl_key, &crnv_86)]);
    assert_eq!(
        reg.register_pack(ShaderPackScope::Session, SurfaceScope::Surface(s1), &cross_sm_pack)
            .unwrap_err(),
        ShaderRegistryError::SmMismatch {
            expected: 75,
            got: 86,
        }
    );
    let mut bad_sm_pack = encode_crnp_v2_pack(75, COMPILER_A, &[(wgsl_key, &crnv_75)]);
    bad_sm_pack[8..12].copy_from_slice(&99u32.to_le_bytes());
    assert_eq!(
        reg.register_pack(ShaderPackScope::Session, SurfaceScope::Surface(s1), &bad_sm_pack)
            .unwrap_err(),
        ShaderRegistryError::InvalidCrnpHeader
    );

    // Reject CRNP header smuggling where an entry offset points back inside the CRNP table!
    let mut smuggled_pack = encode_crnp_v2_pack(75, COMPILER_A, &[(wgsl_key, &crnv_75)]);
    smuggled_pack[24 + 24..24 + 28].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(lookup_crnp_key(&smuggled_pack, wgsl_key), None);

    // Reject inner CRNV blob SM mismatch inside an otherwise valid CRNP sm_75 header!
    let smuggled_crnv_pack = encode_crnp_v2_pack(75, COMPILER_A, &[(naga_key, &crnv_86)]);
    let mut reg_smug: ShaderHandleRegistry<u64> = ShaderHandleRegistry::new(Some(75), COMPILER_A);
    reg_smug
        .register_pack(ShaderPackScope::Session, SurfaceScope::Surface(s1), &smuggled_crnv_pack)
        .unwrap();
    let err = reg_smug
        .resolve_and_mint(
            SurfaceScope::Surface(s1),
            ShaderSourceKind::Naga,
            naga_hash,
            &[("BLUR_BLOCK", 4.0)],
            "fs_main",
            "fs_main",
            75,
            |_| Ok::<u64, ()>(1),
        )
        .unwrap_err();
    assert_eq!(
        err,
        ResolveStageError::Registry(ShaderRegistryError::CrnvSmMismatch {
            expected: 75,
            got: 86,
        })
    );

    // Confirm CRNP header magic constant sanity
    assert_eq!(CRNP_MAGIC, 0x504E_5243);
}

#[test]
fn opaque_handles_surface_isolation_authorization_and_revocation_cleanup() {
    let surface_a = SurfaceId::new(11).unwrap();
    let surface_b = SurfaceId::new(22).unwrap();
    assert!(SurfaceId::new(0).is_none());

    let wgsl_shared = "@fragment fn fs_shared() -> @location(0) vec4<f32> { return vec4<f32>(0.2); }";
    let wgsl_sess_a = "@fragment fn fs_custom_a() -> @location(0) vec4<f32> { return vec4<f32>(0.9); }";

    let blob_base = dummy_crnv(75, 4, 0xA1);
    let blob_sess_a_override = dummy_crnv(75, 4, 0xB2);
    let blob_compiler_a = dummy_crnv(75, 4, 0xC3);

    let key_base = UnifiedShaderKey::from_wgsl(wgsl_shared, &[], "fs_shared", COMPILER_A, 75);
    let key_sess_a = UnifiedShaderKey::from_wgsl(wgsl_sess_a, &[], "fs_custom_a", COMPILER_A, 75);

    let mut reg: ShaderHandleRegistry<u64> = ShaderHandleRegistry::new(Some(75), COMPILER_A);

    // Session pack/handle MUST reject Global owner fail-closed.
    let sess_pack_a = encode_crnp_v2_pack(
        75,
        COMPILER_A,
        &[
            (key_base.crnp_stage_key(), &blob_sess_a_override),
            (key_sess_a.crnp_stage_key(), &blob_sess_a_override),
        ],
    );
    assert_eq!(
        reg.register_pack(ShaderPackScope::Session, SurfaceScope::Global, &sess_pack_a)
            .unwrap_err(),
        ShaderRegistryError::SessionRequiresSurfaceOwner
    );

    // Load Base global pack + register Session pack strictly for Surface A.
    let base_pack = encode_crnp_v2_pack(75, COMPILER_A, &[(key_base.crnp_stage_key(), &blob_base)]);
    reg.load_base_pack(&base_pack).unwrap();
    reg.register_pack(
        ShaderPackScope::Session,
        SurfaceScope::Surface(surface_a),
        &sess_pack_a,
    )
    .unwrap();

    // Mint Surface A handle for `fs_shared` (hits Session override A) and Surface B handle (hits Base Global).
    let (h_a_override, cached_a) = reg
        .resolve_and_mint(
            SurfaceScope::Surface(surface_a),
            ShaderSourceKind::Wgsl,
            key_base.source_hash,
            &[],
            "fs_shared",
            "fs_shared",
            75,
            |b| Ok::<u64, ()>(b.code[0] as u64),
        )
        .unwrap();
    assert!(!cached_a);

    let (h_b_base, cached_b) = reg
        .resolve_and_mint(
            SurfaceScope::Surface(surface_b),
            ShaderSourceKind::Wgsl,
            key_base.source_hash,
            &[],
            "fs_shared",
            "fs_shared",
            75,
            |b| Ok::<u64, ()>(b.code[0] as u64),
        )
        .unwrap();
    assert!(!cached_b);
    assert_ne!(h_a_override, h_b_base);

    // Verify Surface B CANNOT see Surface A's custom session-only shader (`fs_custom_a`).
    let err_b_custom = reg
        .resolve_and_mint(
            SurfaceScope::Surface(surface_b),
            ShaderSourceKind::Wgsl,
            key_sess_a.source_hash,
            &[],
            "fs_custom_a",
            "fs_custom_a",
            75,
            |b| Ok::<u64, ()>(b.code[0] as u64),
        )
        .unwrap_err();
    assert_eq!(err_b_custom, ResolveStageError::Registry(ShaderRegistryError::StageNotFound));

    // Verify Surface A resolves its own Session handle & gets cache hit on repeat lookup.
    let (h_a_again, cached_a2) = reg
        .resolve_and_mint(
            SurfaceScope::Surface(surface_a),
            ShaderSourceKind::Wgsl,
            key_base.source_hash,
            &[],
            "fs_shared",
            "fs_shared",
            75,
            |_| -> Result<u64, ()> { panic!("cache hit should not rebuild payload") },
        )
        .unwrap();
    assert!(cached_a2);
    assert_eq!(h_a_again, h_a_override);

    // Also mint a direct handle from trusted builder compiler output for Surface A.
    assert!(parse_crnv(&blob_compiler_a).is_some());
    let h_a_direct = reg
        .mint_from_trusted_blob(
            ShaderPackScope::Session,
            SurfaceScope::Surface(surface_a),
            TrustedShaderOrigin::TrustedBuilderCompiler,
            &blob_compiler_a,
            key_sess_a,
            0xC3,
        )
        .unwrap();

    // Verify attribution metadata and same-surface authorization.
    let (attr_a, payload_a) = reg.authorize(h_a_override, SurfaceScope::Surface(surface_a)).unwrap();
    assert_eq!(*payload_a, 0xB2);
    assert_eq!(attr_a.owner_surface, SurfaceScope::Surface(surface_a));
    assert_eq!(attr_a.compiler_id, COMPILER_A);
    assert_eq!(attr_a.source_hash, key_base.source_hash);
    assert_eq!(attr_a.target_sm, 75);

    let (attr_direct, payload_direct) = reg.authorize(h_a_direct, SurfaceScope::Surface(surface_a)).unwrap();
    assert_eq!(*payload_direct, 0xC3);
    assert_eq!(attr_direct.origin, TrustedShaderOrigin::TrustedBuilderCompiler);

    let (_, payload_b) = reg.authorize(h_b_base, SurfaceScope::Surface(surface_b)).unwrap();
    assert_eq!(*payload_b, 0xA1);

    // Reject cross-surface use of Surface A's handles by Surface B AND by Global!
    assert_eq!(
        reg.authorize(h_a_override, SurfaceScope::Surface(surface_b)).unwrap_err(),
        ShaderRegistryError::CrossSurfaceAccessDenied {
            owner: SurfaceScope::Surface(surface_a),
            requester: SurfaceScope::Surface(surface_b),
        }
    );
    assert_eq!(
        reg.authorize(h_a_direct, SurfaceScope::Surface(surface_b)).unwrap_err(),
        ShaderRegistryError::CrossSurfaceAccessDenied {
            owner: SurfaceScope::Surface(surface_a),
            requester: SurfaceScope::Surface(surface_b),
        }
    );
    assert_eq!(
        reg.authorize(h_a_direct, SurfaceScope::Global).unwrap_err(),
        ShaderRegistryError::CrossSurfaceAccessDenied {
            owner: SurfaceScope::Surface(surface_a),
            requester: SurfaceScope::Global,
        }
    );

    // Verify cross-compiler rejection in direct minting.
    let bad_key = UnifiedShaderKey::from_wgsl(wgsl_sess_a, &[], "fs_custom_a", COMPILER_B, 75);
    assert_eq!(
        reg.mint_from_trusted_blob(
            ShaderPackScope::Session,
            SurfaceScope::Surface(surface_a),
            TrustedShaderOrigin::TrustedBuilderCompiler,
            &blob_compiler_a,
            bad_key,
            0xFF,
        )
        .unwrap_err(),
        ShaderRegistryError::CompilerIdMismatch {
            expected: COMPILER_A,
            got: COMPILER_B,
        }
    );

    // Verify Debug does not leak nonce secret & handle counts before close.
    let dbg_str = format!("{h_a_direct:?}");
    assert!(dbg_str.starts_with("OpaqueShaderHandle("));
    assert_eq!(reg.surface_handle_count(surface_a), 2);
    assert_eq!(reg.pack_stats().0, 2);

    // Surface A closes: revoke ALL session packs, stage cache mappings, and handles owned by Surface A!
    let report = reg.revoke_surface(surface_a);
    assert_eq!(report.packs_removed, 1);
    assert_eq!(report.handles_revoked, 2);
    assert_eq!(report.reclaimed.len(), 2);
    assert_eq!(reg.surface_handle_count(surface_a), 0);
    assert_eq!(reg.pack_stats().0, 1); // Base pack preserved

    // Post-close: both previously valid handles for Surface A MUST fail fail-closed!
    assert_eq!(
        reg.authorize(h_a_override, SurfaceScope::Surface(surface_a)).unwrap_err(),
        ShaderRegistryError::InvalidOrRevokedHandle
    );
    assert_eq!(
        reg.authorize(h_a_direct, SurfaceScope::Surface(surface_a)).unwrap_err(),
        ShaderRegistryError::InvalidOrRevokedHandle
    );
    // And Surface A now resolves `fs_shared` only via Global Base (never revoked Session override!).
    let (h_a_post_close, _) = reg
        .resolve_and_mint(
            SurfaceScope::Surface(surface_a),
            ShaderSourceKind::Wgsl,
            key_base.source_hash,
            &[],
            "fs_shared",
            "fs_shared",
            75,
            |b| Ok::<u64, ()>(b.code[0] as u64),
        )
        .unwrap();
    assert_eq!(h_a_post_close, h_b_base);

    // Surface B's Global/Base handle remained completely unaffected by Surface A's teardown.
    assert_eq!(
        *reg.authorize(h_b_base, SurfaceScope::Surface(surface_b)).unwrap().1,
        0xA1
    );

    // Unregistering App pack revokes handles minted from it without touching Base pack handles.
    let app_blob = dummy_crnv(75, 4, 0xD4);
    let key_app = UnifiedShaderKey::from_wgsl("fn fs_app() {}", &[], "fs_app", COMPILER_A, 75);
    let app_pack = encode_crnp_v2_pack(75, COMPILER_A, &[(key_app.crnp_stage_key(), &app_blob)]);
    let (app_pack_id, _, _) = reg
        .register_pack(ShaderPackScope::App, SurfaceScope::Global, &app_pack)
        .unwrap();
    let (h_app, _) = reg
        .resolve_and_mint(
            SurfaceScope::Surface(surface_b),
            ShaderSourceKind::Wgsl,
            key_app.source_hash,
            &[],
            "fs_app",
            "fs_app",
            75,
            |b| Ok::<u64, ()>(b.code[0] as u64),
        )
        .unwrap();
    assert_eq!(
        *reg.authorize(h_app, SurfaceScope::Surface(surface_b)).unwrap().1,
        0xD4
    );
    let (removed, reclaimed_app) = reg.unregister_pack(app_pack_id);
    assert!(removed);
    assert_eq!(reclaimed_app.len(), 1);
    assert_eq!(
        reg.authorize(h_app, SurfaceScope::Surface(surface_b)).unwrap_err(),
        ShaderRegistryError::InvalidOrRevokedHandle
    );
    assert_eq!(
        *reg.authorize(h_b_base, SurfaceScope::Surface(surface_b)).unwrap().1,
        0xA1
    );
}
