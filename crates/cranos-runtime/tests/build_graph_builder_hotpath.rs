use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;

use cranos_runtime::build_graph::{
    ArtifactFingerprint, BuildEnvironment, BuildGraphError, BuildGraphSelftestReport, BuildPlane,
    BuildRequest, DepKind, DependencySpec, IncrementalArtifactCache, PackageId, PackageSpec,
    PlanScratch, ProcMacroPolicyEnvelope, ResolveScratch, SandboxBuildDirectives,
    SandboxPolicyLimits, WorkspaceGraph, plan_execution_waves, run_selftest,
};
use cranos_runtime::builder::{
    BackendStatus, BuildBackend, Builds, MAX_PINNED_BUILDS, NativeBuildSpec, NativeLayout,
    NativeToolRole, OutputKind, PreparedOutputs, RAM_MAX_FILE_BYTES, RAM_MAX_FILES,
    application_failure, classify_output, decode_application, decode_output,
    format_backends_report, is_control_output, is_safe_workspace_path, log_tail, programs_left,
    normalize_ram_path, preflight_ram_writes, preflight_ram_writes_into, prepare_build_outputs,
    prepare_build_outputs_into, scan_workspace_entries, select_named_output,
    select_workspace_inputs, select_workspace_inputs_ref,
};
use sha2::{Digest, Sha256};

struct CountingAlloc;

thread_local! {
    static COUNTING_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING_ACTIVE.with(|active| {
            if active.get() {
                THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNTING_ACTIVE.with(|active| {
            if active.get() {
                THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    THREAD_ALLOCS.with(|c| c.set(0));
    THREAD_ALLOC_BYTES.with(|b| b.set(0));
    COUNTING_ACTIVE.with(|a| a.set(true));
    let res = f();
    COUNTING_ACTIVE.with(|a| a.set(false));
    let count = THREAD_ALLOCS.with(|c| c.get());
    let bytes = THREAD_ALLOC_BYTES.with(|b| b.get());
    (res, count, bytes)
}

fn make_large_workspace(
    crate_count: usize,
) -> (
    WorkspaceGraph,
    BuildRequest,
    PackageId,
    PackageId,
    PackageId,
) {
    assert!((16..=400).contains(&crate_count));
    let mut ws = WorkspaceGraph::new();
    let shared_id = PackageId::new("shared-core", "1.2.3");
    let macro_id = PackageId::new("derive-codegen", "0.4.0");
    let bs_leaf_id = PackageId::new("crate-010", "0.1.0");

    ws.add_package(
        PackageSpec::new(shared_id.clone(), [0x11; 32])
            .with_feature("default", &["std"])
            .with_feature("std", &[])
            .with_feature("simd", &[])
            .with_feature("extra", &["simd"]),
    )
    .unwrap();

    ws.add_package(
        PackageSpec::new(macro_id.clone(), [0x22; 32])
            .as_proc_macro(true)
            .with_dep(DependencySpec::required(shared_id.clone(), DepKind::Normal)),
    )
    .unwrap();

    let mut pkgs: Vec<PackageId> = Vec::with_capacity(crate_count);
    for i in 0..crate_count {
        let id = PackageId::new(&format!("crate-{i:03}"), "0.1.0");
        let mut sha = [0u8; 32];
        sha[0..8].copy_from_slice(&(i as u64 + 1).to_le_bytes());
        let mut spec = PackageSpec::new(id.clone(), sha)
            .with_feature("default", &["fast"])
            .with_feature("fast", &[]);
        if i % 11 == 3 {
            let mut bsha = [0x5A; 32];
            bsha[0] = i as u8;
            spec = spec.with_build_script(bsha);
        }
        if i == 0 {
            spec = spec.with_dep(
                DependencySpec::required(shared_id.clone(), DepKind::Normal)
                    .with_alias("shared")
                    .with_default_features(false)
                    .with_features(&["simd"]),
            );
        } else {
            let dep_a = &pkgs[i - 1];
            spec = spec.with_dep(DependencySpec::required(dep_a.clone(), DepKind::Normal));
            if i >= 4 {
                let dep_b = &pkgs[i / 2];
                if dep_b != dep_a {
                    spec = spec.with_dep(
                        DependencySpec::required(dep_b.clone(), DepKind::Normal)
                            .with_alias("mid")
                            .with_features(&["fast"]),
                    );
                }
            }
            if i % 7 == 0 {
                spec = spec.with_dep(DependencySpec::required(
                    macro_id.clone(),
                    DepKind::ProcMacro,
                ));
            }
        }
        if i == crate_count - 1 {
            spec = spec
                .with_dep(
                    DependencySpec::required(shared_id.clone(), DepKind::Normal)
                        .with_alias("opt_shared")
                        .with_optional(true)
                        .with_default_features(false),
                )
                .with_feature("early", &["opt_shared?/extra"])
                .with_feature("late", &["dep:opt_shared"]);
        }
        ws.add_package(spec).unwrap();
        pkgs.push(id);
    }

    let root = pkgs[crate_count - 1].clone();
    let req = BuildRequest {
        root: root.clone(),
        root_plane: BuildPlane::TargetKernel,
        default_features: true,
        features: vec![String::from("early"), String::from("late")],
    };
    (ws, req, shared_id, macro_id, bs_leaf_id)
}

fn encode_crws0001(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"CRWS0001");
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (path, data) in entries {
        out.extend_from_slice(&(path.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(path.as_bytes());
        out.extend_from_slice(data);
    }
    out
}

#[test]
fn large_dag_differential_parity_and_dirty_cone_invalidation() {
    let (mut ws, req, shared_id, macro_id, leaf_id) = make_large_workspace(120);
    let env = BuildEnvironment::default();

    let bs_dir = SandboxBuildDirectives::parse_stdout(
        "cargo:rustc-cfg=feature_gate\ncargo:rustc-env=CRANOS_OPT=fast\ncargo:rerun-if-changed=src/table.rs\n",
        &SandboxPolicyLimits::default(),
    )
    .unwrap();
    let mut bs_map = BTreeMap::new();
    bs_map.insert(PackageId::new("crate-014", "0.1.0"), bs_dir);

    let g1 = ws.resolve(&req).unwrap();
    let mut r_scratch = ResolveScratch::new();
    let g2 = ws.resolve_with_scratch(&req, &mut r_scratch).unwrap();
    assert_eq!(g1, g2);

    // Host/target isolation AND out-of-order weak feature `early: opt_shared?/extra` + `late: dep:opt_shared`
    // must unify cleanly on target `shared-core` while host `shared-core` retains `std`.
    let host_shared = g1
        .unit(&shared_id, BuildPlane::HostProcMacro, false)
        .unwrap();
    let target_shared = g1.unit(&shared_id, BuildPlane::TargetLib, false).unwrap();
    assert!(host_shared.unified_features.contains(&String::from("std")));
    assert!(
        !target_shared
            .unified_features
            .contains(&String::from("std"))
    );
    assert!(
        target_shared
            .unified_features
            .contains(&String::from("extra"))
    );
    assert!(
        target_shared
            .unified_features
            .contains(&String::from("simd"))
    );

    let p1 = plan_execution_waves(&g1, &env, None, &bs_map).unwrap();
    let mut p_scratch = PlanScratch::new();
    ws.resolve_into_scratch(&req, &mut r_scratch).unwrap();
    let summary1 = p_scratch
        .plan_from_resolve(&ws, &r_scratch, &env, None, &bs_map)
        .unwrap();

    assert_eq!(p1.waves.len(), summary1.waves);
    assert_eq!(p1.build_order.len(), summary1.units_planned);
    assert_eq!(p1.cache_hits, summary1.cache_hits);
    assert_eq!(p1.rebuilds, summary1.rebuilds);
    assert_eq!(p1.plan_sha256, summary1.plan_sha256);
    assert_eq!(p1.build_order.len(), p_scratch.planned_units().len());
    for (u, pu) in p1.build_order.iter().zip(p_scratch.planned_units().iter()) {
        assert_eq!(u.wave, pu.wave);
        assert_eq!(u.key.plane, pu.plane);
        assert_eq!(u.key.is_build_script, pu.is_build_script);
        assert_eq!(u.fingerprint, pu.fingerprint);
        assert_eq!(u.cache_hit, pu.cache_hit);
    }

    // Populate cache, then mutate a mid-graph crate `crate-010` and confirm identical dirty cone.
    let mut cache = IncrementalArtifactCache::new(512, 8 * 1024 * 1024);
    for u in &p1.build_order {
        let payload = u.fingerprint.to_hex().into_bytes();
        let sha: [u8; 32] = Sha256::digest(&payload).into();
        cache.insert(u.fingerprint, sha, payload).unwrap();
    }

    ws.update_source_sha256(&leaf_id, [0x7E; 32]).unwrap();
    let g_inc = ws.resolve(&req).unwrap();
    let p_inc = plan_execution_waves(&g_inc, &env, Some(&cache), &bs_map).unwrap();
    ws.resolve_into_scratch(&req, &mut r_scratch).unwrap();
    let s_inc = p_scratch
        .plan_from_resolve(&ws, &r_scratch, &env, Some(&cache), &bs_map)
        .unwrap();

    assert_eq!(p_inc.waves.len(), s_inc.waves);
    assert_eq!(p_inc.build_order.len(), s_inc.units_planned);
    assert_eq!(p_inc.cache_hits, s_inc.cache_hits);
    assert_eq!(p_inc.rebuilds, s_inc.rebuilds);
    assert_eq!(p_inc.plan_sha256, s_inc.plan_sha256);
    assert!(p_inc.cache_hits > 0 && p_inc.rebuilds > 0);
    assert!(
        p_inc
            .find_unit(&macro_id, BuildPlane::HostProcMacro, false)
            .unwrap()
            .cache_hit
    );

    // Parallel alias edges (`a` depends on `b` via two aliases `dep1` and `dep2`) stay in sync.
    let mut par_ws = WorkspaceGraph::new();
    let a = PackageId::new("top", "0.1.0");
    let b = PackageId::new("bot", "0.1.0");
    par_ws
        .add_package(
            PackageSpec::new(b.clone(), [2; 32])
                .with_feature("f1", &[])
                .with_feature("f2", &[]),
        )
        .unwrap();
    par_ws
        .add_package(
            PackageSpec::new(a.clone(), [1; 32])
                .with_dep(
                    DependencySpec::required(b.clone(), DepKind::Normal)
                        .with_alias("dep1")
                        .with_features(&["f1"]),
                )
                .with_dep(
                    DependencySpec::required(b, DepKind::Normal)
                        .with_alias("dep2")
                        .with_features(&["f2"]),
                ),
        )
        .unwrap();
    let par_req = BuildRequest {
        root: a,
        root_plane: BuildPlane::TargetBin,
        default_features: true,
        features: Vec::new(),
    };
    let par_g = par_ws.resolve(&par_req).unwrap();
    let par_p = plan_execution_waves(&par_g, &env, None, &BTreeMap::new()).unwrap();
    par_ws
        .resolve_into_scratch(&par_req, &mut r_scratch)
        .unwrap();
    let par_s = p_scratch
        .plan_from_resolve(&par_ws, &r_scratch, &env, None, &BTreeMap::new())
        .unwrap();
    assert_eq!(par_p.plan_sha256, par_s.plan_sha256);
}

#[test]
fn weak_optional_implicit_feature_cycle_and_sandbox_parity() {
    let mut ws = WorkspaceGraph::new();
    let root = PackageId::new("root", "0.1.0");
    let opt_pkg = PackageId::new("opt-pkg", "0.1.0");
    ws.add_package(
        PackageSpec::new(opt_pkg.clone(), [1; 32])
            .with_feature("default", &[])
            .with_feature("sub", &[]),
    )
    .unwrap();
    ws.add_package(
        PackageSpec::new(root.clone(), [2; 32])
            .with_dep(
                DependencySpec::required(opt_pkg.clone(), DepKind::Normal)
                    .with_optional(true)
                    .with_default_features(false),
            )
            .with_feature("weak_only", &["opt-pkg?/sub"])
            .with_feature("turn_on", &["opt-pkg"]),
    )
    .unwrap();

    // Enabling only `weak_only` does NOT pull in `opt-pkg`.
    let g_off = ws
        .resolve(&BuildRequest {
            root: root.clone(),
            root_plane: BuildPlane::TargetLib,
            default_features: false,
            features: vec![String::from("weak_only")],
        })
        .unwrap();
    assert!(g_off.unit(&opt_pkg, BuildPlane::TargetLib, false).is_none());

    // Enabling `weak_only` followed by `turn_on` (implicit optional feature) activates `sub` cleanly.
    let g_on = ws
        .resolve(&BuildRequest {
            root,
            root_plane: BuildPlane::TargetLib,
            default_features: false,
            features: vec![String::from("weak_only"), String::from("turn_on")],
        })
        .unwrap();
    let u_opt = g_on.unit(&opt_pkg, BuildPlane::TargetLib, false).unwrap();
    assert_eq!(u_opt.unified_features, vec![String::from("sub")]);

    assert!(ProcMacroPolicyEnvelope::default().validate().is_ok());
    assert!(
        ProcMacroPolicyEnvelope {
            allow_host_fs: true,
            ..Default::default()
        }
        .validate()
        .is_err()
    );

    // Missing build-script SHA-256 fails closed.
    let mut bad_bs = WorkspaceGraph::new();
    let mut spec = PackageSpec::new(PackageId::new("p", "0.1.0"), [0; 32]);
    spec.has_build_script = true;
    assert!(matches!(
        bad_bs.add_package(spec),
        Err(BuildGraphError::SandboxPolicyViolation(_))
    ));

    // Sandbox directive buffer reuse: `parse_stdout_into` overwrites stale state cleanly.
    let limits = SandboxPolicyLimits::default();
    let mut reused = SandboxBuildDirectives::default();
    reused
        .parse_stdout_into(
            "cargo:rustc-cfg=old_cfg\ncargo:rustc-env=OLD=1\ncargo:rerun-if-changed=old.rs\ncargo:rustc-link-search=native=oldlib\n",
            &limits,
        )
        .unwrap();
    let stream_b = "cargo:rustc-cfg=zeta\ncargo:rustc-cfg=alpha\ncargo:rustc-cfg=zeta\ncargo:rustc-env=K=v1\ncargo:rustc-env=K=v2\ncargo:rerun-if-changed=b.rs\ncargo:rerun-if-changed=a.rs\ncargo:warning=ok\n";
    reused.parse_stdout_into(stream_b, &limits).unwrap();
    let fresh = SandboxBuildDirectives::parse_stdout(stream_b, &limits).unwrap();
    assert_eq!(reused, fresh);
    assert_eq!(reused.canonical_sha256(), fresh.canonical_sha256());

    // IncrementalArtifactCache 1,000-cycle pin/unpin churn preserves pinned items & evicts LRU.
    let mut cache = IncrementalArtifactCache::new(12, 2048);
    let pin_a = ArtifactFingerprint([0x11; 32]);
    let pay_a = b"pinned-A-payload".to_vec();
    let sha_a: [u8; 32] = Sha256::digest(&pay_a).into();
    cache.insert(pin_a, sha_a, pay_a.clone()).unwrap();
    cache.pin(pin_a);

    for i in 0..1000u64 {
        let mut fp_b = [0u8; 32];
        fp_b[..8].copy_from_slice(&i.to_le_bytes());
        let fp = ArtifactFingerprint(fp_b);
        let payload = format!("item-{i:04}-payload-bytes").into_bytes();
        let sha: [u8; 32] = Sha256::digest(&payload).into();
        cache.insert(fp, sha, payload.clone()).unwrap();
        assert!(cache.get_verified(pin_a).unwrap().is_some());
        if i % 50 == 0 {
            // Re-inserting existing fp updates touch seq cleanly without corrupting totals.
            cache.insert(fp, sha, payload).unwrap();
        }
    }
    assert!(cache.len() <= 12);
    assert!(cache.total_bytes() <= 2048);
    cache.unpin(pin_a);
    assert!(!cache.is_pinned(pin_a));
    // Further inserts evict pin_a cleanly now that it's unpinned.
    for i in 2000..2020u64 {
        let mut fp_b = [0u8; 32];
        fp_b[..8].copy_from_slice(&i.to_le_bytes());
        let payload = format!("post-unpin-{i:04}").into_bytes();
        let sha: [u8; 32] = Sha256::digest(&payload).into();
        cache
            .insert(ArtifactFingerprint(fp_b), sha, payload)
            .unwrap();
    }
    assert!(cache.get_verified(pin_a).unwrap().is_none());
}

#[test]
fn builder_workspace_ram_archive_and_pinning_parity() {
    // Path collision edge cases: "a" vs "a-x" must NOT collide; "a" vs "a/b" MUST collide either order.
    let snap = vec![
        (String::from("/ram/a"), String::from("file-a")),
        (String::from("/ram/a-x"), String::from("ok-sibling")),
        (String::from("/ram/a/b"), String::from("collides-after")),
        (String::from("/ram/dir/sub/c.rs"), String::from("nested")),
        (String::from("/ram/dir"), String::from("collides-ancestor")),
        (
            String::from("/ram/apps/demo"),
            String::from("excluded-apps"),
        ),
        (String::from("/ram/out/elf"), String::from("excluded-out")),
        (
            String::from("/ram/tmp/scratch"),
            String::from("excluded-reserved"),
        ),
    ];
    let reserved = NativeBuildSpec::RESERVED_INPUT_PATHS;
    let owned = select_workspace_inputs(&snap, None, false, reserved).unwrap();
    let mut borrowed = Vec::new();
    select_workspace_inputs_ref(&snap, None, false, reserved, &mut borrowed).unwrap();
    assert_eq!(owned.len(), 3);
    assert_eq!(owned.len(), borrowed.len());
    for ((p1, b1), (p2, b2)) in owned.iter().zip(borrowed.iter()) {
        assert_eq!(p1, p2);
        assert_eq!(b1.as_slice(), *b2);
    }
    assert!(owned.iter().any(|(p, _)| p == "a-x"));
    assert!(owned.iter().any(|(p, _)| p == "dir/sub/c.rs"));

    // Declared path conflict in both orders (ancestor then child, child then ancestor)
    assert!(select_workspace_inputs(&snap, Some("a\na/b\n"), false, &[]).is_err());
    assert!(select_workspace_inputs(&snap, Some("dir/sub/c.rs\ndir\n"), false, &[]).is_err());
    let dedup_decl = select_workspace_inputs(
        &snap,
        Some("/ram/a-x\na-x\ndir/sub/c.rs\n"),
        false,
        reserved,
    )
    .unwrap();
    assert_eq!(dedup_decl.len(), 2);

    // Interactive sessions import nothing when declared is None.
    assert!(
        select_workspace_inputs(&snap, None, true, reserved)
            .unwrap()
            .is_empty()
    );

    // preflight_ram_writes & preflight_ram_writes_into parity + capacity limit
    let existing: Vec<String> = (0..126).map(|i| format!("/ram/f{i}.txt")).collect();
    let writes = vec![
        (String::from("new1.rs"), String::from("v1")),
        (String::from("/ram/new1.rs"), String::from("v2")),
        (
            String::from("ram/f0.txt"),
            String::from("overwrite-existing"),
        ),
        (String::from("/new2.rs"), String::from("second-new")),
    ];
    let p_owned = preflight_ram_writes(&existing, &writes).unwrap();
    let mut p_into = Vec::new();
    preflight_ram_writes_into(&existing, &writes, &mut p_into).unwrap();
    assert_eq!(p_owned, p_into);
    assert_eq!(p_owned.len(), 3);
    assert_eq!(p_owned[0].1, "v2");

    let mut overflow = writes;
    overflow.push((String::from("third-new.rs"), String::from("too-many")));
    assert_eq!(
        preflight_ram_writes(&existing, &overflow),
        Err("/ram directory full (max 128 files)")
    );
    assert_eq!(
        preflight_ram_writes_into(&existing, &overflow, &mut p_into),
        Err("/ram directory full (max 128 files)")
    );
    assert!(p_into.is_empty());

    assert!(
        preflight_ram_writes(
            &[],
            &[(String::from("big"), "x".repeat(RAM_MAX_FILE_BYTES + 1))]
        )
        .is_err()
    );
    assert_eq!(
        preflight_ram_writes(&[], &[(String::from(" /ram/ "), String::from("x"))]),
        Err("filename cannot be empty")
    );
    assert_eq!(normalize_ram_path(" ram/src/lib.rs "), "/ram/src/lib.rs");
    assert_eq!(RAM_MAX_FILES, 128);

    // CRWS0001 scanning, decoding, application_failure, and prepare_build_outputs_into parity
    let mut big_log = vec![b'a'; 7000];
    big_log.extend_from_slice(b"\nwarn line\n  fatal: out of memory  \n\n");
    let raw_archive = encode_crws0001(&[
        (".vm_status.txt", b"1\n"),
        (".vm_log.txt", &big_log),
        ("app.elf", b"\x7fELFdemo"),
        ("notes.txt", b"hello world"),
        ("data.bin", &[0u8, 1, 2, 3]),
    ]);
    let mut scanned = Vec::new();
    scan_workspace_entries(&raw_archive, |_, p, b| scanned.push((p, b.len()))).unwrap();
    assert_eq!(scanned.len(), 5);

    assert!(decode_output(&raw_archive, Some(0)).is_err());
    let app_files = decode_application(&raw_archive, Some(2)).unwrap();
    assert_eq!(
        application_failure("test-app", &app_files).as_deref(),
        Some("Linux container 'test-app' exited with status 1: fatal: out of memory")
    );
    assert!(decode_output(&raw_archive, None).is_err());

    let sigint_files = vec![
        (String::from(".vm_status.txt"), b"130\n".to_vec()),
        (String::from(".vm_log.txt"), b"cancelled\n".to_vec()),
    ];
    assert_eq!(application_failure("cancelled", &sigint_files), None);

    let mut prep_into = PreparedOutputs::default();
    prepare_build_outputs_into(&app_files, Some("kernel.elf"), &mut prep_into);
    assert_eq!(
        prep_into,
        prepare_build_outputs(&app_files, Some("kernel.elf"))
    );

    // Reusing `prep_into` on a smaller build with different status & log clears stale entries cleanly.
    let ok_archive = encode_crws0001(&[
        (".vm_status.txt", b"0\n"),
        (".vm_log.txt", b"clean\n"),
        ("kernel.elf", b"\x7fELFk"),
    ]);
    let ok_files = decode_output(&ok_archive, Some(0)).unwrap();
    prepare_build_outputs_into(&ok_files, Some("kernel.elf"), &mut prep_into);
    assert_eq!(
        prep_into,
        prepare_build_outputs(&ok_files, Some("kernel.elf"))
    );
    assert_eq!(
        select_named_output(&ok_files, "kernel.elf").unwrap(),
        b"\x7fELFk"
    );
    assert!(select_named_output(&ok_files, ".vm_log.txt").is_err());
    assert!(log_tail(&ok_files).is_some());

    // A session that CranOS ended names its last processes. The output of the program comes before.
    let log = |text: &[u8]| [(".vm_log.txt".into(), text.to_vec())];
    assert_eq!(programs_left(&log(b"start\n[left] text\n[left] one two\n")), Some("one two"));
    assert_eq!(programs_left(&log(b"start\n [left] one\n")), None);
    assert_eq!(programs_left(&[]), None);

    // Duplicate & bad paths in CRWS0001 fail closed.
    let dup_archive = encode_crws0001(&[("a.txt", b"1"), ("a.txt", b"2")]);
    assert_eq!(
        scan_workspace_entries(&dup_archive, |_, _, _| {}),
        Err("invalid or duplicate workspace path")
    );
    assert!(is_safe_workspace_path("src/main.rs"));
    assert!(!is_safe_workspace_path("out/app.elf"));
    assert!(is_control_output(".vm_log.txt"));
    assert_eq!(
        classify_output("kernel.elf", b"\x7fELFx", Some("kernel.elf")),
        OutputKind::Kernel
    );

    // Backend reports & #155 pinning parity
    assert_eq!(
        format_backends_report(
            BuildBackend::NativeProcess,
            BackendStatus::Unsupported,
            BackendStatus::Available
        ),
        "default=native_process backends=linux_guest(unsupported),native_process(available)"
    );
    let mut builds = Builds::new();
    let g1 = builds.begin();
    builds
        .publish_with_backend(
            g1,
            BuildBackend::NativeProcess,
            ok_files,
            Some(String::from("kernel.elf")),
        )
        .unwrap();
    assert_eq!(builds.pin(g1), Ok(1));
    assert_eq!(builds.pinned_summary().len(), 1);
    assert!(
        builds
            .select_pinned_native(g1, "kernel.elf", NativeToolRole::Compiler)
            .is_err()
    );
    assert_eq!(MAX_PINNED_BUILDS, 4);
    assert_eq!(
        NativeBuildSpec::parse_command("build --kernel --compiler-build 7").unwrap(),
        NativeBuildSpec {
            layout: NativeLayout::Kernel,
            exec: false,
            frozen: None,
            compiler_build: Some(7),
            linker_build: None,
        }
    );
}

#[test]
fn zero_allocation_steady_state_hotpaths() {
    // 1. Warm all reusable scratch buffers for 120-node DAG resolve + wave plan + cache verify
    let (ws, req, _, _, _) = make_large_workspace(120);
    let env = BuildEnvironment::default();
    let mut bs_map = BTreeMap::new();
    bs_map.insert(
        PackageId::new("crate-014", "0.1.0"),
        SandboxBuildDirectives::parse_stdout(
            "cargo:rustc-cfg=opt\ncargo:rustc-env=MODE=release\n",
            &SandboxPolicyLimits::default(),
        )
        .unwrap(),
    );

    let mut r_scratch = ResolveScratch::new();
    let mut p_scratch = PlanScratch::new();
    ws.resolve_into_scratch(&req, &mut r_scratch).unwrap();
    let warm_summary = p_scratch
        .plan_from_resolve(&ws, &r_scratch, &env, None, &bs_map)
        .unwrap();

    let mut cache = IncrementalArtifactCache::new(512, 8 * 1024 * 1024);
    for u in p_scratch.planned_units() {
        let payload = u.fingerprint.to_hex().into_bytes();
        let sha: [u8; 32] = Sha256::digest(&payload).into();
        cache.insert(u.fingerprint, sha, payload).unwrap();
    }
    let root_fp = p_scratch.planned_units().last().unwrap().fingerprint;

    let mut hex_buf = String::with_capacity(64);
    let mut dir_scratch = SandboxBuildDirectives::default();
    let dir_input = "cargo:rustc-cfg=avx2\ncargo:rustc-env=K=V\ncargo:rerun-if-changed=src/a.rs\ncargo:rustc-link-search=native=lib/x64\n";
    dir_scratch
        .parse_stdout_into(dir_input, &SandboxPolicyLimits::default())
        .unwrap();
    let selftest_rep: BuildGraphSelftestReport = run_selftest();
    let mut json_buf = String::with_capacity(512);
    selftest_rep.write_json_into(&mut json_buf);

    // Warm builder reusable buffers
    let snap: Vec<(String, String)> = (0..48)
        .map(|i| {
            (
                format!("/ram/src/mod_{i:02}.rs"),
                format!("pub const N{i}: u32 = {i};"),
            )
        })
        .collect();
    let decl = "/ram/src/mod_00.rs\n/ram/src/mod_07.rs\n/ram/src/mod_25.rs\n";
    let mut borrowed_inputs: Vec<(&str, &[u8])> = Vec::with_capacity(64);
    select_workspace_inputs_ref(
        &snap,
        None,
        false,
        NativeBuildSpec::RESERVED_INPUT_PATHS,
        &mut borrowed_inputs,
    )
    .unwrap();
    select_workspace_inputs_ref(
        &snap,
        Some(decl),
        false,
        NativeBuildSpec::RESERVED_INPUT_PATHS,
        &mut borrowed_inputs,
    )
    .unwrap();

    let archive = encode_crws0001(&[
        (".vm_status.txt", b"0\n"),
        (".vm_log.txt", b"ok\nbuild done\n"),
        ("app.elf", b"\x7fELFapp"),
        ("out.txt", b"notes"),
    ]);
    let files = decode_output(&archive, Some(0)).unwrap();
    let mut prep_out = PreparedOutputs::default();
    prepare_build_outputs_into(&files, None, &mut prep_out);

    let existing: Vec<String> = (0..32).map(|i| format!("/ram/old_{i}.txt")).collect();
    let writes: Vec<(String, String)> = (0..8)
        .map(|i| (format!("new_{i}.rs"), format!("body-{i}")))
        .collect();
    let mut planned_writes = Vec::with_capacity(16);
    preflight_ram_writes_into(&existing, &writes, &mut planned_writes).unwrap();

    let mut builds = Builds::new();
    let gid = builds.begin();
    builds
        .publish_with_backend(gid, BuildBackend::NativeProcess, files.clone(), None)
        .unwrap();
    builds.pin(gid).unwrap();

    let ((), allocs, bytes) = measure_allocs(|| {
        let mut sink = 0usize;
        for _ in 0..500 {
            ws.resolve_into_scratch(&req, &mut r_scratch).unwrap();
            let s = p_scratch
                .plan_from_resolve(&ws, &r_scratch, &env, Some(&cache), &bs_map)
                .unwrap();
            sink ^= s.units_planned ^ s.cache_hits;
            assert_eq!(s.plan_sha256, warm_summary.plan_sha256);

            let _ = cache.is_pinned(root_fp);
            hex_buf.clear();
            root_fp.write_hex(&mut hex_buf);

            dir_scratch
                .parse_stdout_into(dir_input, &SandboxPolicyLimits::default())
                .unwrap();
            let sha = dir_scratch.canonical_sha256();
            sink ^= usize::from(sha[0]);

            json_buf.clear();
            selftest_rep.write_json_into(&mut json_buf);

            select_workspace_inputs_ref(
                &snap,
                None,
                false,
                NativeBuildSpec::RESERVED_INPUT_PATHS,
                &mut borrowed_inputs,
            )
            .unwrap();
            sink ^= borrowed_inputs.len();

            select_workspace_inputs_ref(
                &snap,
                Some(decl),
                false,
                NativeBuildSpec::RESERVED_INPUT_PATHS,
                &mut borrowed_inputs,
            )
            .unwrap();
            sink ^= borrowed_inputs.len();

            scan_workspace_entries(&archive, |_, p, data| {
                sink ^= p.len() ^ data.len();
            })
            .unwrap();

            prepare_build_outputs_into(&files, None, &mut prep_out);
            sink ^= prep_out.artifact_lines.len();

            preflight_ram_writes_into(&existing, &writes, &mut planned_writes).unwrap();
            sink ^= planned_writes.len();

            assert_eq!(
                BuildBackend::parse("native").unwrap(),
                BuildBackend::NativeProcess
            );
            assert!(NativeBuildSpec::parse_command("build --exec --compiler-build 1").is_ok());
            assert!(builds.select(Some(gid), Some("app.elf"), false).is_ok());
            assert!(
                builds
                    .select_pinned_native(gid, "app.elf", NativeToolRole::Compiler)
                    .is_ok()
            );
            assert!(application_failure("app", &files).is_none());
        }
        std::hint::black_box(sink);
    });

    assert_eq!(
        allocs, 0,
        "steady-state hotpaths must make 0 heap allocations, saw {allocs} ({bytes} B)"
    );
}
