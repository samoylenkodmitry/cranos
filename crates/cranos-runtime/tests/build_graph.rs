use std::collections::BTreeMap;

use cranos_runtime::build_graph::{
    ArtifactFingerprint, BuildEnvironment, BuildGraphError, BuildPlane, BuildRequest, DepKind,
    DependencySpec, IncrementalArtifactCache, PackageId, PackageSpec, ProcMacroPolicyEnvelope,
    SandboxBuildDirectives, SandboxPolicyLimits, WorkspaceGraph, plan_execution_waves,
    run_selftest,
};
use sha2::{Digest, Sha256};

fn make_cranos_cranpose_workspace() -> (
    WorkspaceGraph,
    PackageId,
    PackageId,
    PackageId,
    PackageId,
    PackageId,
) {
    let mut ws = WorkspaceGraph::new();
    let shared = PackageId::new("cranpose-common", "0.32.0");
    let trace = PackageId::new("trace-log", "0.1.0");
    let macros = PackageId::new("cranpose-macros", "0.32.0");
    let runtime = PackageId::new("cranos-runtime", "0.22.0");
    let app_lib = PackageId::new("cranpose-shell", "0.32.0");
    let kernel = PackageId::new("cranos-kernel", "0.22.0");

    ws.add_package(PackageSpec::new(trace.clone(), [0x15; 32]).with_feature("perf", &[]))
        .unwrap();
    // Shared crate compiled BOTH on Host (for proc-macros / build.rs with `std`) AND on Target
    // (with `no_std`, zero `std` leak).
    ws.add_package(
        PackageSpec::new(shared.clone(), [0x10; 32])
            .with_feature("default", &["std"])
            .with_feature("std", &[])
            .with_feature("simd", &[]),
    )
    .unwrap();
    ws.add_package(
        PackageSpec::new(macros.clone(), [0x20; 32])
            .as_proc_macro(true)
            .with_dep(DependencySpec::required(shared.clone(), DepKind::Normal)),
    )
    .unwrap();
    ws.add_package(
        PackageSpec::new(runtime.clone(), [0x30; 32])
            .with_build_script([0x31; 32])
            .with_feature("default", &[])
            .with_feature("gpu", &["shared/simd"])
            .with_dep(
                DependencySpec::required(shared.clone(), DepKind::Normal)
                    .with_alias("shared")
                    .with_default_features(false),
            ),
    )
    .unwrap();
    ws.add_package(
        PackageSpec::new(app_lib.clone(), [0x40; 32])
            .with_feature("default", &["optional_trace?/perf"])
            .with_feature("trace", &["dep:optional_trace", "optional_trace?/perf"])
            .with_dep(
                DependencySpec::required(runtime.clone(), DepKind::Normal).with_features(&["gpu"]),
            )
            .with_dep(DependencySpec::required(macros.clone(), DepKind::ProcMacro))
            .with_dep(
                DependencySpec::required(trace.clone(), DepKind::Normal)
                    .with_alias("optional_trace")
                    .with_optional(true)
                    .with_default_features(false),
            ),
    )
    .unwrap();
    ws.add_package(
        PackageSpec::new(kernel.clone(), [0x50; 32])
            .with_dep(DependencySpec::required(app_lib.clone(), DepKind::Normal)),
    )
    .unwrap();
    (ws, shared, macros, runtime, app_lib, kernel)
}

#[test]
fn workspace_dag_isolates_host_and_target_features_is_deterministic_and_incrementally_rebuilds() {
    let (mut ws, shared, macros, runtime, app_lib, kernel) = make_cranos_cranpose_workspace();
    let req = BuildRequest {
        root: kernel.clone(),
        root_plane: BuildPlane::TargetKernel,
        default_features: true,
        features: Vec::new(),
    };
    let graph = ws.resolve(&req).unwrap();

    // Shared crate compiled on both host and target maintains strictly disjoint features:
    let host_shared = graph
        .unit(&shared, BuildPlane::HostProcMacro, false)
        .expect("host shared");
    let target_shared = graph
        .unit(&shared, BuildPlane::TargetLib, false)
        .expect("target shared");
    assert!(host_shared.unified_features.contains(&String::from("std")));
    assert!(!host_shared.unified_features.contains(&String::from("simd")));
    assert!(
        !target_shared
            .unified_features
            .contains(&String::from("std"))
    );
    assert!(
        target_shared
            .unified_features
            .contains(&String::from("simd"))
    );

    // Weak optional dependency `optional_trace?/perf` did NOT activate `trace-log` when `trace` is disabled!
    assert!(
        graph
            .unit(
                &PackageId::new("trace-log", "0.1.0"),
                BuildPlane::TargetLib,
                false
            )
            .is_none()
    );

    // Turning on `trace` in `cranpose-shell` activates `optional_trace` + `"perf"` cleanly!
    let mut trace_req = req.clone();
    trace_req.root = app_lib.clone();
    trace_req.root_plane = BuildPlane::TargetLib;
    trace_req.features = vec![String::from("trace")];
    let graph_trace = ws.resolve(&trace_req).unwrap();
    let trace_unit = graph_trace
        .unit(
            &PackageId::new("trace-log", "0.1.0"),
            BuildPlane::TargetLib,
            false,
        )
        .expect("dep: + weak feature activated trace-log");
    assert_eq!(trace_unit.unified_features, vec![String::from("perf")]);

    // 3-run bit-exact clean-build determinism across waves, triples, flags, and fingerprints.
    let env = BuildEnvironment::default();
    let bs_dir = SandboxBuildDirectives::parse_stdout(
        "cargo:rustc-cfg=cranos_abi_v1\ncargo:rustc-env=TARGET_ARCH=x86_64\n",
        &SandboxPolicyLimits::default(),
    )
    .unwrap();
    let mut bs_map = BTreeMap::new();
    bs_map.insert(runtime.clone(), bs_dir);

    let p1 = plan_execution_waves(&graph, &env, None, &bs_map).unwrap();
    let p2 = plan_execution_waves(&graph, &env, None, &bs_map).unwrap();
    let p3 = plan_execution_waves(&graph, &env, None, &bs_map).unwrap();
    assert_eq!(p1, p2);
    assert_eq!(p2, p3);
    assert_eq!(p1.plan_sha256, p2.plan_sha256);

    // Verify HostBuildScript and HostProcMacro strictly precede downstream Target consumers.
    let rt_bs_plan = p1
        .find_unit(&runtime, BuildPlane::HostBuildScript, true)
        .unwrap();
    let rt_lib_plan = p1
        .find_unit(&runtime, BuildPlane::TargetLib, false)
        .unwrap();
    let macros_plan = p1
        .find_unit(&macros, BuildPlane::HostProcMacro, false)
        .unwrap();
    let shell_plan = p1
        .find_unit(&app_lib, BuildPlane::TargetLib, false)
        .unwrap();
    assert!(rt_bs_plan.wave < rt_lib_plan.wave);
    assert!(macros_plan.wave < shell_plan.wave);
    assert_eq!(macros_plan.target_triple, env.host_triple);
    assert_eq!(shell_plan.target_triple, env.target_triple);
    assert_eq!(macros_plan.rustflags, env.host_rustflags);
    assert_eq!(shell_plan.rustflags, env.target_rustflags);

    // Populate content-addressed cache from clean run, then edit leaf `cranos-runtime` ->
    // ONLY {cranos-runtime, cranpose-shell, cranos-kernel} rebuild (3), while {host shared,
    // target shared, proc-macro, runtime build.rs} ALL hit cache cleanly (4)!
    let mut cache = IncrementalArtifactCache::new(64, 4 * 1024 * 1024);
    for u in &p1.build_order {
        let bytes = format!("obj:{}", u.fingerprint.to_hex()).into_bytes();
        let sha: [u8; 32] = Sha256::digest(&bytes).into();
        cache.insert(u.fingerprint, sha, bytes).unwrap();
    }

    ws.update_source_sha256(&runtime, [0x99; 32]).unwrap();
    let graph_inc = ws.resolve(&req).unwrap();
    let p_inc = plan_execution_waves(&graph_inc, &env, Some(&cache), &bs_map).unwrap();
    assert_eq!(p_inc.rebuilds, 3);
    assert_eq!(p_inc.cache_hits, 4);
    assert!(
        p_inc
            .find_unit(&macros, BuildPlane::HostProcMacro, false)
            .unwrap()
            .cache_hit
    );
    assert!(
        p_inc
            .find_unit(&shared, BuildPlane::HostProcMacro, false)
            .unwrap()
            .cache_hit
    );
    assert!(
        p_inc
            .find_unit(&shared, BuildPlane::TargetLib, false)
            .unwrap()
            .cache_hit
    );
    assert!(
        !p_inc
            .find_unit(&runtime, BuildPlane::TargetLib, false)
            .unwrap()
            .cache_hit
    );
    assert!(
        !p_inc
            .find_unit(&app_lib, BuildPlane::TargetLib, false)
            .unwrap()
            .cache_hit
    );
    assert!(
        !p_inc
            .find_unit(&kernel, BuildPlane::TargetKernel, false)
            .unwrap()
            .cache_hit
    );
}

#[test]
fn fail_closed_validation_rejects_cycles_missing_items_and_sandbox_escapes() {
    // 1. Unknown feature & missing dependency fail closed.
    let mut ws = WorkspaceGraph::new();
    let a = PackageId::new("a", "0.1.0");
    let b = PackageId::new("b", "0.1.0");
    ws.add_package(PackageSpec::new(a.clone(), [1; 32]).with_dep(
        DependencySpec::required(b.clone(), DepKind::Normal).with_features(&["missing_feat"]),
    ))
    .unwrap();
    assert!(matches!(
        ws.resolve(&BuildRequest {
            root: a.clone(),
            root_plane: BuildPlane::TargetLib,
            default_features: true,
            features: Vec::new(),
        }),
        Err(BuildGraphError::MissingDependency { .. })
    ));

    ws.add_package(PackageSpec::new(b.clone(), [2; 32]))
        .unwrap();
    assert!(matches!(
        ws.resolve(&BuildRequest {
            root: a.clone(),
            root_plane: BuildPlane::TargetLib,
            default_features: true,
            features: Vec::new(),
        }),
        Err(BuildGraphError::UnknownFeature { .. })
    ));

    // 2. Duplicate package & proc-macro resolved on target plane fail closed.
    assert!(matches!(
        ws.add_package(PackageSpec::new(b.clone(), [3; 32])),
        Err(BuildGraphError::DuplicatePackage(_))
    ));
    let mut ws_pm = WorkspaceGraph::new();
    let pm = PackageId::new("pm", "0.1.0");
    ws_pm
        .add_package(PackageSpec::new(pm.clone(), [4; 32]).as_proc_macro(true))
        .unwrap();
    assert!(matches!(
        ws_pm.resolve(&BuildRequest {
            root: pm,
            root_plane: BuildPlane::TargetKernel,
            default_features: true,
            features: Vec::new(),
        }),
        Err(BuildGraphError::HostTargetLeak(_))
    ));

    // 3. Cycle fails closed across normal / build / proc-macro edges.
    let mut cyc = WorkspaceGraph::new();
    cyc.add_package(
        PackageSpec::new(a.clone(), [1; 32])
            .with_dep(DependencySpec::required(b.clone(), DepKind::Normal)),
    )
    .unwrap();
    cyc.add_package(
        PackageSpec::new(b.clone(), [2; 32])
            .with_dep(DependencySpec::required(a.clone(), DepKind::ProcMacro)),
    )
    .unwrap();
    assert!(matches!(
        cyc.resolve(&BuildRequest {
            root: a,
            root_plane: BuildPlane::TargetBin,
            default_features: true,
            features: Vec::new(),
        }),
        Err(BuildGraphError::DependencyCycle(_))
    ));

    // 4. Sandbox build.rs directives reject path traversal, absolute escapes, network/preload env,
    //    unsupported flags, and oversized directive streams fail-closed.
    let limits = SandboxPolicyLimits {
        max_cfgs: 2,
        max_envs: 2,
        allowed_store_prefixes: vec![String::from("src/"), String::from("store/")],
        ..Default::default()
    };
    for bad in [
        "cargo:rerun-if-changed=../secret.txt",
        "cargo:rerun-if-changed=/etc/passwd",
        "cargo:rustc-link-search=/var/evil",
        "cargo:rustc-link-search=native=../out_of_store",
        "cargo:rerun-if-changed=https://example.com/x.rs",
        "cargo:rerun-if-changed=other/file.rs",
        "cargo:rustc-env=LD_PRELOAD=evil.so",
        "cargo:rustc-cfg=a\ncargo:rustc-cfg=b\ncargo:rustc-cfg=c",
        "cargo:rustc-flags=-C linker=/tmp/pwn",
    ] {
        assert!(
            matches!(
                SandboxBuildDirectives::parse_stdout(bad, &limits),
                Err(BuildGraphError::SandboxPolicyViolation(_))
            ),
            "expected reject for directive: {bad}"
        );
    }

    let bad_env = ProcMacroPolicyEnvelope {
        allow_network: true,
        ..Default::default()
    };
    assert!(matches!(
        bad_env.validate(),
        Err(BuildGraphError::SandboxPolicyViolation(_))
    ));
}

#[test]
fn hundred_cycle_incremental_cache_eviction_pins_and_corruption_checks() {
    let mut cache = IncrementalArtifactCache::new(16, 4096);
    let pinned_payload = b"pinned-kernel-artifact".to_vec();
    let pinned_sha: [u8; 32] = Sha256::digest(&pinned_payload).into();
    let pinned_fp = ArtifactFingerprint([0xAA; 32]);
    cache.insert(pinned_fp, pinned_sha, pinned_payload).unwrap();
    cache.pin(pinned_fp);

    for i in 0..100u64 {
        let payload = format!("artifact-payload-cycle-{i:04}-data").into_bytes();
        let sha: [u8; 32] = Sha256::digest(&payload).into();
        let mut fp_bytes = [0u8; 32];
        fp_bytes[0..8].copy_from_slice(&i.to_le_bytes());
        let fp = ArtifactFingerprint(fp_bytes);
        cache.insert(fp, sha, payload.clone()).unwrap();
        assert_eq!(cache.get_verified(fp).unwrap().unwrap().payload, payload);
        assert!(cache.get_verified(pinned_fp).unwrap().is_some());
    }

    assert!(cache.len() <= 16);
    assert!(cache.total_bytes() <= 4096);
    assert!(cache.evictions() >= 80);
    assert!(cache.get_verified(pinned_fp).unwrap().is_some());

    // Tampering with stored cache payload MUST fail closed cleanly instead of returning stale bytes.
    assert!(cache.corrupt_payload_for_test(pinned_fp));
    assert!(matches!(
        cache.get_verified(pinned_fp),
        Err(BuildGraphError::CorruptCacheEntry(_))
    ));

    let st = run_selftest();
    assert!(st.ok, "selftest failed: {:?}", st);
    assert_eq!(st.passed_checks, st.total_checks);
    assert!(st.to_json().contains("\"ok\":true"));
}
