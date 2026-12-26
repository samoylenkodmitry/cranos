use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use cranos_runtime::cargo_graph::{
    BuildGraph, BuildPlanConfig, BuildScriptConfig, CargoGraphError, CompileTarget, Lockfile,
    Manifest, PackageSourceInput, UnitId, UnitKind, parse_lock_packages_iter,
    parse_workspace_defaults,
};
use std::alloc::System;
use std::collections::BTreeSet;
use std::path::PathBuf;

struct CountingAllocator;

thread_local! {
    static COUNT_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

// SAFETY: Delegates directly to `std::alloc::System` while counting allocations only on the
// calling thread when measurement is active (immune to parallel test thread noise).
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNT_ALLOCS.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        // SAFETY: Forwarding unchanged `layout` to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarding pointer/layout produced by `System.alloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNT_ALLOCS.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        // SAFETY: Forwarding unchanged arguments to the system allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize) {
    // Touch TLS slots before enabling counting so lazy TLS init cannot skew counts.
    ALLOC_COUNT.with(|c| c.set(0));
    COUNT_ALLOCS.with(|a| a.set(true));
    let out = f();
    COUNT_ALLOCS.with(|a| a.set(false));
    let count = ALLOC_COUNT.with(|c| c.get());
    (out, count)
}

fn fake_sha(tag: u8) -> [u8; 32] {
    [tag; 32]
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("resolve workspace root")
}

#[test]
fn parses_real_cranos_workspace_cargo_lock_and_manifests() {
    let root = workspace_root();
    let lock_text = std::fs::read_to_string(root.join("Cargo.lock")).expect("read Cargo.lock");
    let root_toml = std::fs::read_to_string(root.join("Cargo.toml")).expect("read root Cargo.toml");
    let runtime_toml = std::fs::read_to_string(root.join("crates/cranos-runtime/Cargo.toml"))
        .expect("read cranos-runtime/Cargo.toml");
    let user_toml = std::fs::read_to_string(root.join("crates/cranos-user/Cargo.toml"))
        .expect("read cranos-user/Cargo.toml");
    let kernel_toml = std::fs::read_to_string(root.join("crates/cranos-kernel/Cargo.toml"))
        .expect("read cranos-kernel/Cargo.toml");

    // 1. Parse real workspace Cargo.lock (v4) completely with zero errors.
    let lock = Lockfile::parse(&lock_text).expect("must parse real CranOS Cargo.lock");
    assert!(
        lock.format_version() == 3 || lock.format_version() == 4,
        "unexpected lock version {}",
        lock.format_version()
    );
    assert!(
        lock.packages().len() >= 100,
        "expected >= 100 packages in real Cargo.lock, got {}",
        lock.packages().len()
    );

    let rt_idx = lock
        .find_package("cranos-runtime", None, None)
        .expect("cranos-runtime in Cargo.lock");
    let rt_lock = &lock.packages()[rt_idx];
    assert!(rt_lock.source.is_none());
    let sha2_dep = rt_lock
        .dependencies
        .iter()
        .find(|d| d.name == "sha2")
        .expect("cranos-runtime must depend on sha2 in Cargo.lock");
    let sha2_idx = lock
        .find_package(sha2_dep.name, sha2_dep.version, sha2_dep.source)
        .expect("resolve cranos-runtime's exact locked sha2 version");
    assert!(
        lock.packages()[sha2_idx]
            .checksum
            .is_some_and(|c| c.len() == 64),
        "registry crate sha2 must carry a 64-hex SHA-256 checksum"
    );

    // 2. Parse workspace defaults and real workspace member manifests.
    let ws = parse_workspace_defaults(&root_toml).expect("parse root workspace defaults");
    assert_eq!(ws.edition, "2024");
    assert!(!ws.version.is_empty());

    let rt_manifest = Manifest::parse(&runtime_toml, Some(&ws)).expect("parse cranos-runtime");
    assert_eq!(rt_manifest.name, "cranos-runtime");
    assert_eq!(rt_manifest.version, ws.version);
    assert_eq!(rt_manifest.edition, "2024");
    assert_eq!(
        rt_manifest.features.get("default"),
        Some(&vec![String::from("math-shims")])
    );
    assert!(
        rt_manifest
            .dependencies
            .iter()
            .any(|d| d.alias == "aes-gcm" && !d.default_features && d.features.len() == 3)
    );

    let user_manifest = Manifest::parse(&user_toml, Some(&ws)).expect("parse cranos-user");
    assert_eq!(user_manifest.name, "cranos-user");
    assert!(user_manifest.bins.iter().any(|b| b.name == "cranos-user"));
    assert!(
        user_manifest
            .features
            .get("desktop")
            .is_some_and(|f| f.iter().any(|r| r == "dep:cranpose"))
    );

    let kernel_manifest = Manifest::parse(&kernel_toml, Some(&ws)).expect("parse cranos-kernel");
    assert_eq!(kernel_manifest.name, "cranos-kernel");
    assert!(
        kernel_manifest
            .dependencies
            .iter()
            .any(|d| d.alias == "naga" && d.package == "cranpose-naga" && d.optional)
    );
    assert!(
        kernel_manifest
            .dependencies
            .iter()
            .any(|d| d.alias == "wgpu" && d.package == "cranpose-wgpu" && d.optional)
    );
}

#[test]
fn host_target_split_diamond_proc_macro_build_rs_and_weak_feature_propagation() {
    // Topology:
    //   app (target bin, has build.rs)
    //     --[build-dep]--> codegen_tool (host lib) --> shared_util (host lib, features=["default","std"])
    //     --[dep]--------> derive_macros (host proc-macro) --> shared_util (host lib)
    //     --[dep]--------> mid_left (target lib) --> shared_util (target lib, default-features=false, features=["alloc"])
    //     --[dep]--------> mid_right (target lib, weak "opt_extra?/fast") --> shared_util (target lib)
    //
    // Proves:
    //   1. `shared_util` compiles TWICE: once on Host (`["default", "std"]`) and once on Target (`["alloc"]`),
    //      with ZERO feature bleed between Host and Target!
    //   2. `opt_extra?/fast` does NOT activate `opt_extra` until `with_extra` enables `dep:opt_extra`.
    //   3. Waves execute leaves -> mid/host -> build-script/proc-macro -> target app in valid topological order.
    let lock_src = r#"
version = 4

[[package]]
name = "app"
version = "0.1.0"
dependencies = [
 "codegen_tool",
 "derive_macros",
 "mid_left",
 "mid_right",
]

[[package]]
name = "codegen_tool"
version = "0.1.0"
dependencies = [
 "shared_util",
]

[[package]]
name = "derive_macros"
version = "0.1.0"
dependencies = [
 "shared_util",
]

[[package]]
name = "mid_left"
version = "0.1.0"
dependencies = [
 "shared_util",
]

[[package]]
name = "mid_right"
version = "0.1.0"
dependencies = [
 "opt_extra",
 "shared_util",
]

[[package]]
name = "opt_extra"
version = "0.2.0"

[[package]]
name = "shared_util"
version = "1.0.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
"#;

    let app_toml = r#"
[package]
name = "app"
version = "0.1.0"
edition = "2024"
build = "build.rs"

[[bin]]
name = "app"
path = "src/main.rs"

[features]
default = ["mid_right/weak_only"]
enable_extra = ["mid_right/with_extra"]

[dependencies]
derive_macros = "0.1.0"
mid_left = "0.1.0"
mid_right = "0.1.0"

[build-dependencies]
codegen_tool = "0.1.0"
"#;

    let codegen_toml = r#"
[package]
name = "codegen_tool"
version = "0.1.0"
edition = "2024"

[dependencies]
shared_util = { version = "1.0.0", features = ["std"] }
"#;

    let derive_toml = r#"
[package]
name = "derive_macros"
version = "0.1.0"
edition = "2024"

[lib]
proc-macro = true

[dependencies]
shared_util = { version = "1.0.0", default-features = false, features = ["host_macro_mode"] }
"#;

    let mid_left_toml = r#"
[package]
name = "mid_left"
version = "0.1.0"
edition = "2024"

[dependencies]
shared_util = { version = "1.0.0", default-features = false, features = ["alloc"] }
"#;

    let mid_right_toml = r#"
[package]
name = "mid_right"
version = "0.1.0"
edition = "2024"

[features]
weak_only = ["opt_extra?/fast"]
with_extra = ["dep:opt_extra"]

[dependencies]
shared_util = { version = "1.0.0", default-features = false }
opt_extra = { version = "0.2.0", optional = true, default-features = false }
"#;

    let opt_extra_toml = r#"
[package]
name = "opt_extra"
version = "0.2.0"
edition = "2024"

[features]
fast = []
"#;

    let shared_util_toml = r#"
[package]
name = "shared_util"
version = "1.0.0"
edition = "2021"

[features]
default = ["std"]
std = []
alloc = []
host_macro_mode = []
"#;

    let app_manifest = Manifest::parse(app_toml, None).unwrap();
    assert_eq!(
        app_manifest.build_script,
        BuildScriptConfig::Path(String::from("build.rs"))
    );
    let disabled_bs = Manifest::parse(
        "[package]\nname = \"nobs\"\nversion = \"0.1.0\"\nbuild = false\n",
        None,
    )
    .unwrap();
    assert_eq!(disabled_bs.build_script, BuildScriptConfig::Disabled);

    let lock = Lockfile::parse(lock_src).expect("parse synthetic lockfile");
    let packages = vec![
        PackageSourceInput {
            manifest: app_manifest,
            source_tree_sha256: fake_sha(1),
            has_default_build_rs: true,
        },
        PackageSourceInput {
            manifest: Manifest::parse(codegen_toml, None).unwrap(),
            source_tree_sha256: fake_sha(2),
            has_default_build_rs: false,
        },
        PackageSourceInput {
            manifest: Manifest::parse(derive_toml, None).unwrap(),
            source_tree_sha256: fake_sha(3),
            has_default_build_rs: false,
        },
        PackageSourceInput {
            manifest: Manifest::parse(mid_left_toml, None).unwrap(),
            source_tree_sha256: fake_sha(4),
            has_default_build_rs: false,
        },
        PackageSourceInput {
            manifest: Manifest::parse(mid_right_toml, None).unwrap(),
            source_tree_sha256: fake_sha(5),
            has_default_build_rs: false,
        },
        PackageSourceInput {
            manifest: Manifest::parse(opt_extra_toml, None).unwrap(),
            source_tree_sha256: fake_sha(6),
            has_default_build_rs: false,
        },
        PackageSourceInput {
            manifest: Manifest::parse(shared_util_toml, None).unwrap(),
            source_tree_sha256: fake_sha(7),
            has_default_build_rs: false,
        },
    ];

    // Run 1: default features only (`weak_only` -> `opt_extra?/fast` MUST NOT pull in `opt_extra`).
    let mut cfg = BuildPlanConfig::cranos_default("app", fake_sha(0xAA));
    cfg.root_bin = Some(String::from("app"));
    let graph = BuildGraph::plan(&lock, &packages, &cfg).expect("plan host/target graph");

    assert!(
        !graph.units().iter().any(|u| u.package.name == "opt_extra"),
        "weak dep?/feat must not activate disabled optional dependency"
    );

    // `shared_util` must appear as TWO separate units (Host vs Target) with disjoint features!
    let shared_host = graph
        .units()
        .iter()
        .find(|u| u.package.name == "shared_util" && u.target == CompileTarget::Host)
        .expect("host shared_util unit");
    let shared_target = graph
        .units()
        .iter()
        .find(|u| u.package.name == "shared_util" && u.target == CompileTarget::Target)
        .expect("target shared_util unit");
    assert_ne!(shared_host.id, shared_target.id);
    assert_ne!(shared_host.cache_key, shared_target.cache_key);
    assert_eq!(
        shared_host.features,
        vec![
            String::from("default"),
            String::from("host_macro_mode"),
            String::from("std"),
        ]
    );
    assert_eq!(shared_target.features, vec![String::from("alloc")]);

    // Verify proc-macro and build.rs units are on Host plane.
    let proc_macro = graph
        .units()
        .iter()
        .find(|u| u.package.name == "derive_macros")
        .expect("proc-macro unit");
    assert_eq!(proc_macro.target, CompileTarget::Host);
    assert_eq!(proc_macro.kind, UnitKind::ProcMacro);

    let build_script = graph
        .units()
        .iter()
        .find(|u| u.kind == UnitKind::BuildScript)
        .expect("build script unit");
    assert_eq!(build_script.target, CompileTarget::Host);
    assert_eq!(build_script.crate_name, "build_script_build");
    assert_eq!(build_script.source_path, "build.rs");

    // Verify every dependency strictly precedes its dependent in topological wave index!
    let mut seen_units = BTreeSet::new();
    for w in 0..graph.wave_count() {
        let wave = graph.wave_slice(w).unwrap();
        assert!(!wave.is_empty());
        for &uid in wave {
            let u = graph.unit(uid).unwrap();
            assert_eq!(u.wave, w);
            for dep in &u.deps {
                let dep_u = graph.unit(dep.unit_id).unwrap();
                assert!(
                    dep_u.wave < w,
                    "dependency {} (wave {}) must precede {} (wave {})",
                    dep_u.crate_name,
                    dep_u.wave,
                    u.crate_name,
                    w
                );
            }
            assert!(seen_units.insert(uid));
        }
    }
    assert_eq!(seen_units.len(), graph.units().len());

    // Verify synthesized `rustc` invocation for root target binary includes `-C linker=cranos-ld`,
    // `-C panic=abort`, `--target x86_64-unknown-cranos`, `--extern`, and `--cfg feature=...`.
    let root_inv = graph
        .rustc_invocation(graph.root_unit(), "/work/out")
        .expect("root rustc invocation");
    assert_eq!(root_inv.target, CompileTarget::Target);
    assert!(
        root_inv
            .args
            .windows(2)
            .any(|w| w == ["--crate-name", "app"])
    );
    assert!(
        root_inv
            .args
            .windows(2)
            .any(|w| w == ["--crate-type", "bin"])
    );
    assert!(
        root_inv
            .args
            .windows(2)
            .any(|w| w == ["--target", "x86_64-unknown-cranos"])
    );
    assert!(
        root_inv
            .args
            .windows(2)
            .any(|w| w == ["-C", "linker=cranos-ld"])
    );
    assert!(root_inv.args.windows(2).any(|w| w == ["-C", "panic=abort"]));
    assert!(
        root_inv.args.iter().any(
            |a| a.starts_with("derive_macros=/work/out/libderive_macros-") && a.ends_with(".so")
        )
    );
    assert!(
        root_inv
            .args
            .iter()
            .any(|a| a.starts_with("mid_left=/work/out/libmid_left-") && a.ends_with(".rlib"))
    );

    // Run 2: enabling `enable_extra` activates `dep:opt_extra` AND weak `opt_extra?/fast` now
    // forwards `"fast"` onto `opt_extra`!
    cfg.root_features = vec![String::from("enable_extra")];
    let graph2 = BuildGraph::plan(&lock, &packages, &cfg).expect("plan with opt_extra");
    let opt_u = graph2
        .units()
        .iter()
        .find(|u| u.package.name == "opt_extra")
        .expect("opt_extra now activated");
    assert_eq!(opt_u.target, CompileTarget::Target);
    assert_eq!(opt_u.features, vec![String::from("fast")]);
}

#[test]
fn incremental_rebuild_invalidates_only_dirty_cone_and_preserves_unrelated_branch_cache_keys() {
    // Two independent branches under `app`:
    //   app -> branch_a -> leaf_a
    //   app -> branch_b -> leaf_b
    let lock_src = r#"
version = 4
[[package]]
name = "app"
version = "0.1.0"
dependencies = ["branch_a", "branch_b"]
[[package]]
name = "branch_a"
version = "0.1.0"
dependencies = ["leaf_a"]
[[package]]
name = "branch_b"
version = "0.1.0"
dependencies = ["leaf_b"]
[[package]]
name = "leaf_a"
version = "0.1.0"
[[package]]
name = "leaf_b"
version = "0.1.0"
"#;

    let make_pkg = |name: &str, deps: &[&str], sha_tag: u8| -> PackageSourceInput {
        let mut toml = format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\n"
        );
        for d in deps {
            toml.push_str(&format!("{d} = \"0.1.0\"\n"));
        }
        PackageSourceInput {
            manifest: Manifest::parse(&toml, None).unwrap(),
            source_tree_sha256: fake_sha(sha_tag),
            has_default_build_rs: false,
        }
    };

    let lock = Lockfile::parse(lock_src).unwrap();
    let base_pkgs = vec![
        make_pkg("app", &["branch_a", "branch_b"], 1),
        make_pkg("branch_a", &["leaf_a"], 2),
        make_pkg("branch_b", &["leaf_b"], 3),
        make_pkg("leaf_a", &[], 4),
        make_pkg("leaf_b", &[], 5),
    ];

    let cfg = BuildPlanConfig::cranos_default("app", fake_sha(0x55));
    let g1 = BuildGraph::plan(&lock, &base_pkgs, &cfg).expect("plan g1");

    // Planning again with reversed input order MUST yield byte-identical keys for every unit!
    let mut reversed_pkgs = base_pkgs.clone();
    reversed_pkgs.reverse();
    let g1_rev = BuildGraph::plan(&lock, &reversed_pkgs, &cfg).expect("plan g1 reversed");
    assert_eq!(g1.units().len(), g1_rev.units().len());
    for (a, b) in g1.units().iter().zip(g1_rev.units().iter()) {
        assert_eq!(a.package, b.package);
        assert_eq!(a.cache_key, b.cache_key);
        assert_eq!(a.wave, b.wave);
    }

    // Mutate ONLY `leaf_a`'s `source_tree_sha256`:
    let mut mutated_pkgs = base_pkgs.clone();
    mutated_pkgs[3].source_tree_sha256 = fake_sha(0xFE);
    let g2 = BuildGraph::plan(&lock, &mutated_pkgs, &cfg).expect("plan g2");

    let dirty = g1.dirty_cone(&[("leaf_a", "0.1.0")]);
    let dirty_names: Vec<&str> = dirty
        .iter()
        .map(|&uid| g1.unit(uid).unwrap().package.name.as_str())
        .collect();
    assert_eq!(dirty_names, vec!["leaf_a", "branch_a", "app"]);

    let misses = g2.cache_misses_against(&g1);
    let miss_names: Vec<&str> = misses
        .iter()
        .map(|&uid| g2.unit(uid).unwrap().package.name.as_str())
        .collect();
    assert_eq!(miss_names, vec!["leaf_a", "branch_a", "app"]);

    // Unrelated branch (`leaf_b` and `branch_b`) MUST have 100% byte-identical cache keys!
    for unchanged in ["leaf_b", "branch_b"] {
        let u1 = g1
            .units()
            .iter()
            .find(|u| u.package.name == unchanged)
            .unwrap();
        let u2 = g2
            .units()
            .iter()
            .find(|u| u.package.name == unchanged)
            .unwrap();
        assert_eq!(
            u1.cache_key, u2.cache_key,
            "unrelated crate {unchanged} must remain a 100% cache hit"
        );
        assert_eq!(g1.find_unit_by_key(&u2.cache_key), Some(u1.id));
    }
}

#[test]
fn rejects_cycles_missing_lock_entries_unknown_features_and_500_malformed_inputs() {
    // 1. 2-node dependency cycle (a <-> b).
    let lock_2 = r#"
version = 4
[[package]]
name = "a"
version = "0.1.0"
dependencies = ["b"]
[[package]]
name = "b"
version = "0.1.0"
dependencies = ["a"]
"#;
    let pkgs_2 = vec![
        PackageSourceInput {
            manifest: Manifest::parse(
                "[package]\nname=\"a\"\nversion=\"0.1.0\"\n[dependencies]\nb=\"0.1.0\"\n",
                None,
            )
            .unwrap(),
            source_tree_sha256: fake_sha(1),
            has_default_build_rs: false,
        },
        PackageSourceInput {
            manifest: Manifest::parse(
                "[package]\nname=\"b\"\nversion=\"0.1.0\"\n[dependencies]\na=\"0.1.0\"\n",
                None,
            )
            .unwrap(),
            source_tree_sha256: fake_sha(2),
            has_default_build_rs: false,
        },
    ];
    let err2 = BuildGraph::plan(
        &Lockfile::parse(lock_2).unwrap(),
        &pkgs_2,
        &BuildPlanConfig::cranos_default("a", fake_sha(9)),
    )
    .unwrap_err();
    match err2 {
        CargoGraphError::DependencyCycle { cycle } => {
            assert_eq!(cycle.len(), 3, "2-node cycle must be [X, Y, X]: {cycle:?}");
            assert_eq!(cycle.first(), cycle.last());
        }
        other => panic!("expected DependencyCycle for 2-node cycle, got {other:?}"),
    }

    // 2. 3-node dependency cycle reachable from root (`root -> x -> y -> z -> x`).
    let lock_3 = r#"
version = 4
[[package]]
name = "root"
version = "0.1.0"
dependencies = ["x"]
[[package]]
name = "x"
version = "0.1.0"
dependencies = ["y"]
[[package]]
name = "y"
version = "0.1.0"
dependencies = ["z"]
[[package]]
name = "z"
version = "0.1.0"
dependencies = ["x"]
"#;
    let mk = |n: &str, d: &str, t: u8| PackageSourceInput {
        manifest: Manifest::parse(
            &format!("[package]\nname=\"{n}\"\nversion=\"0.1.0\"\n[dependencies]\n{d}=\"0.1.0\"\n"),
            None,
        )
        .unwrap(),
        source_tree_sha256: fake_sha(t),
        has_default_build_rs: false,
    };
    let pkgs_3 = vec![
        mk("root", "x", 1),
        mk("x", "y", 2),
        mk("y", "z", 3),
        mk("z", "x", 4),
    ];
    let err3 = BuildGraph::plan(
        &Lockfile::parse(lock_3).unwrap(),
        &pkgs_3,
        &BuildPlanConfig::cranos_default("root", fake_sha(9)),
    )
    .unwrap_err();
    match err3 {
        CargoGraphError::DependencyCycle { cycle } => {
            assert_eq!(
                cycle.len(),
                4,
                "3-node cycle must be [X, Y, Z, X]: {cycle:?}"
            );
            assert_eq!(cycle.first(), cycle.last());
        }
        other => panic!("expected DependencyCycle for 3-node cycle, got {other:?}"),
    }

    // 3. Missing lockfile entry + unknown feature + unsupported lock version.
    assert!(matches!(
        BuildGraph::plan(
            &Lockfile::parse(lock_2).unwrap(),
            &pkgs_2,
            &BuildPlanConfig::cranos_default("nonexistent", fake_sha(9)),
        ),
        Err(CargoGraphError::MissingLockPackage { .. })
    ));
    let mut bad_feat_cfg = BuildPlanConfig::cranos_default("a", fake_sha(9));
    bad_feat_cfg.root_features = vec![String::from("does_not_exist")];
    assert!(matches!(
        BuildGraph::plan(&Lockfile::parse(lock_2).unwrap(), &pkgs_2, &bad_feat_cfg),
        Err(CargoGraphError::UnknownFeature { .. })
    ));
    assert!(matches!(
        Lockfile::parse("version = 2\n"),
        Err(CargoGraphError::UnsupportedLockVersion(2))
    ));
    assert!(matches!(
        Lockfile::parse(
            "version = 4\n[[package]]\nname=\"a\"\nversion=\"1.0.0\"\nchecksum=\"not_hex\"\n"
        ),
        Err(CargoGraphError::InvalidField {
            field: "checksum",
            ..
        })
    ));

    // 4. 520+ adversarial malformed TOML / Cargo.lock probes (100% zero panics, fail-closed!).
    let fixed_bad_manifests = [
        "",
        "[package]\n",
        "[package]\nname = \"\"\n",
        "[package]\nname = \"a\"\nedition = \"1999\"\n",
        "[package]\nname = \"unterminated\n",
        "[package\nname = \"a\"\n",
        "[[bin]\nname = \"a\"\n",
        "[package]\nname = \"a\"\n[dependencies]\nfoo = { version = \"1.0\"\n",
        "[package]\nname = \"a\"\n[features]\ndefault = [\"a\", \"b\"\n",
        "[package]\nname = \"a\"\n[features]\ndefault = [\"\\uZZZZ\"]\n",
        "[package]\nname = \"a\"\n[dependencies]\nfoo = 12345\n",
        "[package]\nname = \"a\"\nbuild = 42\n",
        "[package]\nname = \"a\"\n[lib]\nproc-macro = \"yes\"\n",
        "[package]\nname = \"a\"\n[features]\ndefault = \"not-an-array\"\n",
        "[package]\nname = \"a\" trailing_garbage\n",
        "[package]\nname = \"a\"\n= \"missing_key\"\n",
        "[package]\nname = \"a\"\nkey =\n",
        "[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[",
        "[package]\nname = \"a\"\n[features]\na = [[[[[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]]]]\n",
    ];
    for sample in fixed_bad_manifests {
        assert!(
            Manifest::parse(sample, None).is_err(),
            "malformed manifest should fail closed: {sample:?}"
        );
    }

    let mut state = 0xD1B5_4A32_D192_ED03u64;
    let alphabet = b"[]{}='\"#,.\n\t \\0123456789abcdefxyz_-\r";
    let mut lock_rejections = 0usize;
    let mut man_rejections = 0usize;
    for case in 0..520usize {
        let len = 8 + (case % 96);
        let mut buf = String::with_capacity(len + 32);
        if case % 2 == 0 {
            buf.push_str("version = 4\n[[package]]\nname = ");
        } else {
            buf.push_str("[package]\nname = \"f\"\n");
        }
        for _ in 0..len {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let ch = alphabet[(state >> 33) as usize % alphabet.len()] as char;
            buf.push(ch);
        }
        if Lockfile::parse(&buf).is_err() {
            lock_rejections += 1;
        }
        if Manifest::parse(&buf, None).is_err() {
            man_rejections += 1;
        }
    }
    assert!(
        lock_rejections >= 480 && man_rejections >= 480,
        "expected malformed corpus rejections, got lock={lock_rejections}, man={man_rejections}"
    );
}

#[test]
fn zero_allocation_hot_paths_on_lock_stream_wave_slice_and_cache_key_lookup() {
    let lock_src = r#"
version = 4

[[package]]
name = "alpha"
version = "1.0.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
dependencies = [
 "beta",
 "gamma 0.2.0",
]

[[package]]
name = "beta"
version = "0.5.0"
dependencies = [
 "gamma 0.2.0",
]

[[package]]
name = "gamma"
version = "0.2.0"
"#;

    let mk = |n: &str, v: &str, deps: &[&str], tag: u8| {
        let mut s =
            format!("[package]\nname=\"{n}\"\nversion=\"{v}\"\nedition=\"2024\"\n[dependencies]\n");
        for d in deps {
            s.push_str(&format!("{d} = \"*\"\n"));
        }
        PackageSourceInput {
            manifest: Manifest::parse(&s, None).unwrap(),
            source_tree_sha256: fake_sha(tag),
            has_default_build_rs: false,
        }
    };

    let lock = Lockfile::parse(lock_src).unwrap();
    let pkgs = vec![
        mk("alpha", "1.0.0", &["beta", "gamma"], 1),
        mk("beta", "0.5.0", &["gamma"], 2),
        mk("gamma", "0.2.0", &[], 3),
    ];
    let graph = BuildGraph::plan(
        &lock,
        &pkgs,
        &BuildPlanConfig::cranos_default("alpha", fake_sha(0x99)),
    )
    .unwrap();
    let keys: Vec<([u8; 32], UnitId)> = graph.units().iter().map(|u| (u.cache_key, u.id)).collect();
    let miss_key = [0xFFu8; 32];

    // Prove strictly ZERO heap allocations over 1,000 full streaming lockfile scans +
    // 5,000 O(log N) cache-key lookups + 5,000 wave_slice traversals!
    let ((total_pkgs, total_deps, hits, misses), allocs) = measure_allocs(|| {
        let mut total_pkgs = 0usize;
        let mut total_deps = 0usize;
        for _ in 0..1_000 {
            let iter = parse_lock_packages_iter(lock_src).unwrap();
            for pkg_res in iter {
                let pkg = pkg_res.unwrap();
                total_pkgs += 1;
                for dep_res in pkg.iter_deps() {
                    let _ = dep_res.unwrap();
                    total_deps += 1;
                }
            }
        }
        let mut hits = 0usize;
        let mut misses = 0usize;
        for _ in 0..5_000 {
            for &(key, expected_id) in &keys {
                if graph.find_unit_by_key(&key) == Some(expected_id) {
                    hits += 1;
                }
            }
            if graph.find_unit_by_key(&miss_key).is_none() {
                misses += 1;
            }
            for w in 0..graph.wave_count() {
                if let Some(slice) = graph.wave_slice(w) {
                    hits += slice.len();
                }
            }
        }
        (total_pkgs, total_deps, hits, misses)
    });

    assert_eq!(total_pkgs, 3_000);
    assert_eq!(total_deps, 3_000);
    assert_eq!(hits, 5_000 * (keys.len() + graph.units().len()));
    assert_eq!(misses, 5_000);
    assert_eq!(
        allocs, 0,
        "expected strictly 0 heap allocations on streaming lockfile + wave_slice + find_unit_by_key hot paths, observed {allocs}"
    );
}
