use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use std::alloc::System;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use cranos_runtime::build_graph::{
    BuildEnvironment, BuildGraphError, BuildPlane, BuildRequest, DepKind, DependencySpec,
    IncrementalArtifactCache, PackageId, PackageSpec, PlanScratch, ResolveScratch,
    SandboxBuildDirectives, SandboxPolicyLimits, WorkspaceGraph, plan_execution_waves,
    run_selftest,
};
use cranos_runtime::cargo_graph::{
    BuildGraph, BuildPlanConfig, BuildScriptConfig, CargoGraphError, CargoPlanScratch,
    CargoTomlScratch, CompileTarget, Lockfile, Manifest, PackageSourceInput, RustcInvocation,
    RustcInvocationScratch, UnitId, UnitKind, WorkspaceDefaults, parse_lock_packages_iter,
    parse_workspace_defaults, parse_workspace_defaults_into,
};
use cranos_runtime::source_store::frozen::{
    FrozenScratch, LIVE_MACRO_WORKERS_LIMIT, LoadedFrozen, StageBudgetTracker, Volume,
    decode_macro_reply,
};
use cranos_runtime::source_store::{GrantScratch, INDEX_LIMIT, Index, Objects};
use cranos_runtime::toolchain::{CHUNK, Id, PAGE, Source};
use cranos_runtime::worker::Workspace;
use cranos_runtime::{checkpoint, drive};
use sha2::{Digest, Sha256};

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|active| {
            if active.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING.try_with(|active| {
            if active.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOCS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    COUNTING.with(|a| a.set(true));
    let out = f();
    COUNTING.with(|a| a.set(false));
    let allocs = ALLOCS.with(|c| c.get());
    let bytes = ALLOC_BYTES.with(|b| b.get());
    (out, allocs, bytes)
}

fn run_fut<T>(future: impl Future<Output = T>) -> T {
    drive(future, || Ok(()))
}

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("resolve workspace root")
}

fn fake_sha(tag: u8) -> [u8; 32] {
    [tag; 32]
}

fn build_64_crate_cargo_fixture() -> (String, Vec<PackageSourceInput>, BuildPlanConfig) {
    let mut lock = String::from("version = 4\n\n");
    let mut pkgs = Vec::new();

    // Shared leaf used on both Host (via macro + build.rs dep) and Target (via app/libs).
    lock.push_str(
        "[[package]]\nname = \"shared_core\"\nversion = \"1.0.0\"\n\
         source = \"registry+https://github.com/rust-lang/crates.io-index\"\n\
         checksum = \"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\"\n\n",
    );
    pkgs.push(PackageSourceInput {
        manifest: Manifest::parse(
            "[package]\nname = \"shared_core\"\nversion = \"1.0.0\"\nedition = \"2024\"\n\
             [features]\ndefault = [\"std\"]\nstd = []\nalloc = []\nfast = []\n",
            None,
        )
        .unwrap(),
        source_tree_sha256: fake_sha(1),
        has_default_build_rs: false,
    });

    // Optional dependency toggled weakly (`opt_addon?/fast`) and activated cleanly.
    lock.push_str("[[package]]\nname = \"opt_addon\"\nversion = \"0.2.0\"\n\n");
    pkgs.push(PackageSourceInput {
        manifest: Manifest::parse(
            "[package]\nname = \"opt_addon\"\nversion = \"0.2.0\"\nedition = \"2024\"\n\
             [features]\nfast = []\n",
            None,
        )
        .unwrap(),
        source_tree_sha256: fake_sha(2),
        has_default_build_rs: false,
    });

    // Host proc-macro crate depending on `shared_core` with std default.
    lock.push_str(
        "[[package]]\nname = \"macros_host\"\nversion = \"0.1.0\"\n\
         dependencies = [\n \"shared_core\",\n]\n\n",
    );
    pkgs.push(PackageSourceInput {
        manifest: Manifest::parse(
            "[package]\nname = \"macros_host\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\
             [lib]\nproc-macro = true\n\
             [dependencies]\nshared_core = \"1.0.0\"\n",
            None,
        )
        .unwrap(),
        source_tree_sha256: fake_sha(3),
        has_default_build_rs: false,
    });

    // Host codegen helper used as build-dependency.
    lock.push_str(
        "[[package]]\nname = \"build_gen\"\nversion = \"0.1.0\"\n\
         dependencies = [\n \"shared_core\",\n]\n\n",
    );
    pkgs.push(PackageSourceInput {
        manifest: Manifest::parse(
            "[package]\nname = \"build_gen\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\
             [dependencies]\nshared_core = { version = \"1.0.0\", features = [\"fast\"] }\n",
            None,
        )
        .unwrap(),
        source_tree_sha256: fake_sha(4),
        has_default_build_rs: false,
    });

    // 60 layered crates (`layer_00`..`layer_59`) forming a multi-wave diamond DAG.
    const LAYERS: usize = 60;
    for i in 0..LAYERS {
        let name = format!("layer-{i:02}");
        lock.push_str(&format!(
            "[[package]]\nname = \"{name}\"\nversion = \"0.1.0\"\ndependencies = [\n"
        ));
        if i == 0 {
            lock.push_str(" \"shared_core\",\n");
        } else {
            lock.push_str(&format!(" \"layer-{:02}\",\n", i - 1));
            if i >= 4 {
                lock.push_str(&format!(" \"layer-{:02}\",\n", i / 2));
            }
            if i % 9 == 0 {
                lock.push_str(" \"macros_host\",\n");
            }
            if i % 15 == 5 {
                lock.push_str(" \"build_gen\",\n");
            }
            if i + 1 == LAYERS {
                lock.push_str(" \"opt_addon\",\n");
            }
        }
        lock.push_str("]\n\n");

        let mut toml =
            format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n");
        if i % 15 == 5 {
            toml.push_str("build = \"build.rs\"\n");
        }
        if i + 1 == LAYERS {
            toml.push_str(
                "[[bin]]\nname = \"root-app\"\npath = \"src/main.rs\"\n\
                 [features]\ndefault = [\"opt_addon?/fast\"]\nenable_addon = [\"dep:opt_addon\"]\n",
            );
        } else {
            toml.push_str("[features]\ndefault = [\"f0\"]\nf0 = [\"f1\"]\nf1 = []\n");
        }
        toml.push_str("[dependencies]\n");
        if i == 0 {
            toml.push_str(
                "shared_core = { version = \"1.0.0\", default-features = false, features = [\"alloc\"] }\n",
            );
        } else {
            let prev = format!("layer-{:02}", i - 1);
            toml.push_str(&format!("{prev} = \"0.1.0\"\n"));
            if i >= 4 && i / 2 != i - 1 {
                let mid = format!("layer-{:02}", i / 2);
                toml.push_str(&format!("{mid} = \"0.1.0\"\n"));
            }
            if i % 9 == 0 {
                toml.push_str("macros_host = \"0.1.0\"\n");
            }
            if i + 1 == LAYERS {
                toml.push_str(
                    "opt_addon = { version = \"0.2.0\", optional = true, default-features = false }\n",
                );
            }
        }
        if i % 15 == 5 {
            toml.push_str("[build-dependencies]\nbuild_gen = \"0.1.0\"\n");
        }

        pkgs.push(PackageSourceInput {
            manifest: Manifest::parse(&toml, None).unwrap(),
            source_tree_sha256: fake_sha((10 + i) as u8),
            has_default_build_rs: i % 15 == 5,
        });
    }

    let mut cfg = BuildPlanConfig::cranos_default("layer-59", fake_sha(0xCC));
    cfg.root_bin = Some(String::from("root-app"));
    cfg.root_features = vec![String::from("enable_addon")];
    (lock, pkgs, cfg)
}

fn build_120_crate_build_graph(
    crate_count: usize,
    extra_features_on_root: usize,
) -> (WorkspaceGraph, BuildRequest, PackageId) {
    let mut ws = WorkspaceGraph::new();
    let shared_id = PackageId::new("shared-core", "1.0.0");
    let macro_id = PackageId::new("ui-macro", "0.1.0");
    ws.add_package(
        PackageSpec::new(shared_id.clone(), [0x11; 32])
            .with_feature("default", &["std"])
            .with_feature("std", &[])
            .with_feature("simd", &[]),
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
        let id = PackageId::new(&format!("unit-{i:03}"), "0.1.0");
        let mut sha = [0u8; 32];
        sha[..8].copy_from_slice(&(i as u64 + 1).to_le_bytes());
        let mut spec = PackageSpec::new(id.clone(), sha)
            .with_feature("default", &["fast"])
            .with_feature("fast", &[]);
        if i % 13 == 3 {
            spec = spec.with_build_script([0x44; 32]);
        }
        if i == 0 {
            spec = spec.with_dep(
                DependencySpec::required(shared_id.clone(), DepKind::Normal)
                    .with_default_features(false)
                    .with_features(&["simd"]),
            );
        } else {
            spec = spec.with_dep(DependencySpec::required(
                pkgs[i - 1].clone(),
                DepKind::Normal,
            ));
            if i >= 4 && i / 2 != i - 1 {
                spec = spec.with_dep(
                    DependencySpec::required(pkgs[i / 2].clone(), DepKind::Normal)
                        .with_alias("mid"),
                );
            }
            if i % 10 == 0 {
                spec = spec.with_dep(DependencySpec::required(
                    macro_id.clone(),
                    DepKind::ProcMacro,
                ));
            }
        }
        if i + 1 == crate_count && extra_features_on_root > 0 {
            for f in 0..extra_features_on_root {
                let fname = format!("fe_{f:03}");
                if f + 1 < extra_features_on_root {
                    let next = format!("fe_{:03}", f + 1);
                    spec = spec.with_feature(&fname, &[next.as_str()]);
                } else {
                    spec = spec.with_feature(&fname, &[]);
                }
            }
        }
        ws.add_package(spec).unwrap();
        pkgs.push(id);
    }

    let req = BuildRequest {
        root: pkgs[crate_count - 1].clone(),
        root_plane: BuildPlane::TargetKernel,
        default_features: true,
        features: if extra_features_on_root > 0 {
            vec![String::from("fe_000")]
        } else {
            Vec::new()
        },
    };
    (ws, req, pkgs[10.min(crate_count - 1)].clone())
}

struct MemDisk(Vec<u8>);

impl Source for MemDisk {
    fn size(&self) -> usize {
        self.0.len()
    }

    async fn read(&mut self, offset: usize, out: &mut [u8]) -> Result<(), &'static str> {
        if !offset.is_multiple_of(PAGE) || !out.len().is_multiple_of(PAGE) || out.len() > CHUNK {
            return Err("unaligned read");
        }
        checkpoint().await;
        let slice = self
            .0
            .get(offset..offset + out.len())
            .ok_or("read out of range")?;
        out.copy_from_slice(slice);
        Ok(())
    }
}

struct MemStore {
    objects: BTreeMap<Id, Vec<u8>>,
}

impl MemStore {
    fn new() -> Self {
        Self {
            objects: BTreeMap::new(),
        }
    }

    fn put(&mut self, data: &[u8]) -> Id {
        let id = Sha256::digest(data).into();
        self.objects.insert(id, data.to_vec());
        id
    }
}

impl Objects for MemStore {
    async fn read(&mut self, id: Id, limit: usize) -> Result<Vec<u8>, &'static str> {
        checkpoint().await;
        let data = self.objects.get(&id).ok_or("missing object")?;
        if data.len() > limit {
            return Err("too large");
        }
        Ok(data.clone())
    }
}

fn build_scoped_frozen_142_volume() -> (MemDisk, Id, String) {
    const UNITS: usize = 142;
    const WORKER_SIZE: usize = 256 << 10;
    let worker_names: Vec<String> = (0..10).map(|k| format!("macros/m{k}.elf")).collect();
    let worker_blobs: Vec<Vec<u8>> = (0..10)
        .map(|k| {
            let mut b = vec![(k as u8).wrapping_add(1); WORKER_SIZE];
            b[..4].copy_from_slice(b"\x7fELF");
            b
        })
        .collect();

    let gen_payload = b"pub const GENERATED: u32 = 198;\n";
    let gen_hex = format!("{:x}", Sha256::digest(gen_payload));
    let isle_payload = b"pub const ISLE_TABLE: u32 = 7;\n";
    let isle_hex = format!("{:x}", Sha256::digest(isle_payload));

    let mut graph = String::new();
    let mut input_names = Vec::with_capacity(UNITS);
    let mut input_bodies: Vec<Vec<u8>> = Vec::with_capacity(UNITS);

    for i in 0..UNITS {
        input_names.push(format!("inputs/{i}"));
        if i == 0 {
            graph.push_str("u0 2024 vendor/dep/src/lib.rs\n");
            graph.push_str(&format!("generated:vendor/dep/out/gen.rs {gen_hex}\n"));
            graph.push_str("proc-macro:m8 macros/m8.elf\n");
            input_bodies.push(
                b"vendor/dep/Cargo.toml\nvendor/dep/out/gen.rs\nvendor/dep/src/lib.rs\n".to_vec(),
            );
        } else if i == 1 {
            graph.push_str("u1 2024 cranos/lib.rs dep=0\n");
            graph.push_str("cargo:rustc-env=ISLE_DIR=/vendor/dep/isle\n");
            graph.push_str(&format!("generated:vendor/dep/isle/rules.rs {isle_hex}\n"));
            graph.push_str("proc-macro:m9 macros/m9.elf\n");
            input_bodies.push(b"cranos/lib.rs\nvendor/dep/isle/rules.rs\n".to_vec());
        } else if i == 10 {
            graph.push_str("u10 2024 cranos/lib.rs dep=9\n");
            for k in 0..6 {
                graph.push_str(&format!("proc-macro:priv:m{k} macros/m{k}.elf\n"));
            }
            input_bodies.push(b"cranos/lib.rs\n".to_vec());
        } else if i == 50 {
            graph.push_str("u50 2024 cranos/lib.rs dep=49\n");
            graph.push_str("proc-macro:priv:m6 macros/m6.elf\n");
            graph.push_str("proc-macro:priv:m7 macros/m7.elf\n");
            input_bodies.push(b"cranos/lib.rs\n".to_vec());
        } else if i + 1 == UNITS {
            graph.push_str(&format!("app 2024 cranos/main.rs dep={}\n", i - 1));
            input_bodies.push(b"cranos/main.rs\n".to_vec());
        } else {
            graph.push_str(&format!("u{i} 2024 cranos/lib.rs dep={}\n", i - 1));
            input_bodies.push(b"cranos/lib.rs\n".to_vec());
        }
    }

    let plan_text = format!("v5 {} {}\n{graph}", "aa".repeat(32), "bb".repeat(32));
    let filler: Vec<String> = (0..1500)
        .map(|i| format!("vendor/unused/mod_{i:04}.rs"))
        .collect();

    let mut entries: Vec<(&str, &str, &[u8])> = vec![
        ("cranos/Cargo.lock", "644", b"version = 4"),
        ("cranos/lib.rs", "644", b"pub const L: u32 = 1;"),
        ("cranos/main.rs", "644", b"fn main() {}"),
        ("plan", "644", plan_text.as_bytes()),
        (
            "vendor/dep/Cargo.toml",
            "644",
            b"[package]\nname = \"dep\"\n",
        ),
        ("vendor/dep/isle/rules.rs", "644", isle_payload),
        ("vendor/dep/out/gen.rs", "644", gen_payload),
        ("vendor/dep/src/lib.rs", "644", b"pub const D: u32 = 2;"),
    ];
    for i in 0..UNITS {
        entries.push((input_names[i].as_str(), "644", input_bodies[i].as_slice()));
    }
    for k in 0..10 {
        entries.push((worker_names[k].as_str(), "755", worker_blobs[k].as_slice()));
    }
    for f in &filler {
        entries.push((f.as_str(), "644", b"// filler\n"));
    }
    entries.sort_by_key(|&(name, _, _)| name);

    let mut payload = Vec::new();
    let mut index_text = String::new();
    let mut seen = std::collections::BTreeSet::new();
    for (name, mode, data) in entries {
        let id = Sha256::digest(data);
        index_text.push_str(&format!("{id:x} {mode} {} {name}\n", data.len()));
        if seen.insert(id) {
            payload.extend_from_slice(data);
            payload.resize(payload.len().next_multiple_of(PAGE), 0);
        }
    }
    let pin = Id::from(Sha256::digest(&index_text));
    let mut bytes = vec![0; PAGE + index_text.len().next_multiple_of(PAGE)];
    bytes.extend(payload);
    bytes[..8].copy_from_slice(b"CRANSRC1");
    bytes[8..12].copy_from_slice(&(index_text.len() as u32).to_le_bytes());
    bytes[12..44].copy_from_slice(&pin);
    bytes[PAGE..PAGE + index_text.len()].copy_from_slice(index_text.as_bytes());
    (MemDisk(bytes), pin, index_text)
}

#[test]
fn bit_exact_parity_across_build_graph_cargo_graph_and_source_store_frozen() {
    // 1. Real CranOS Cargo.lock & manifests: single-pass scratch parser vs direct parser parity.
    let root = workspace_root();
    let root_toml = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
    let rt_toml = std::fs::read_to_string(root.join("crates/cranos-runtime/Cargo.toml")).unwrap();
    let user_toml = std::fs::read_to_string(root.join("crates/cranos-user/Cargo.toml")).unwrap();
    let kernel_toml =
        std::fs::read_to_string(root.join("crates/cranos-kernel/Cargo.toml")).unwrap();

    let d1 = parse_workspace_defaults(&root_toml).unwrap();
    let mut d2 = WorkspaceDefaults::default();
    let mut toml_sc = CargoTomlScratch::new();
    parse_workspace_defaults_into(&root_toml, &mut d2, &mut toml_sc).unwrap();
    assert_eq!(d1, d2);

    let mut m_reuse = Manifest::default();
    for manifest_src in [&rt_toml, &user_toml, &kernel_toml] {
        let m1 = Manifest::parse(manifest_src, Some(&d1)).unwrap();
        let m2 = Manifest::parse_with_scratch(manifest_src, Some(&d1), &mut toml_sc).unwrap();
        m_reuse
            .parse_into(manifest_src, Some(&d1), &mut toml_sc)
            .unwrap();
        assert_eq!(m1, m2);
        assert_eq!(m1, m_reuse);
    }

    // Quoted headers, escapes, literal strings, underscored ints, inline dep tables.
    let tricky_toml = r#"
[package]
name = "tricky-pkg"
version = '0.9.1'
edition = "2024"
build = "gen\\build.rs"

[ "lib" ]
name = "tricky_lib"
path = 'src/lib.rs'
crate-type = ["rlib"]

[[bin]]
name = "tool"
required-features = ["cli"]

[dependencies]
"alpha-beta" = { package = "actual\u002ddep", version = "1.0", default-features = false, features = ["std", "alloc"] }
nested_ignored = { git = "https://example.invalid/x.git", tag = "v1" }

[package.metadata]
big_num = 1_000_250
flag = true

[features]
cli = ["alpha-beta/std"]
"#;
    let tm1 = Manifest::parse(tricky_toml, None).unwrap();
    let tm2 = Manifest::parse_with_scratch(tricky_toml, None, &mut toml_sc).unwrap();
    assert_eq!(tm1, tm2);
    assert_eq!(tm1.lib_crate_name(), "tricky_lib");
    assert_eq!(tm1.bins[0].path, "src/bin/tool.rs");
    assert_eq!(tm1.dependencies[0].package, "actual-dep");
    assert_eq!(
        tm1.build_script,
        BuildScriptConfig::Path(String::from("gen\\build.rs"))
    );

    // 2. CargoGraph 64-crate host/target diamond: BuildGraph::plan vs plan_with_scratch vs plan_into_scratch.
    let (lock_src, mut pkgs, mut cfg) = build_64_crate_cargo_fixture();
    let lock = Lockfile::parse(&lock_src).unwrap();
    let g1 = BuildGraph::plan(&lock, &pkgs, &cfg).unwrap();
    let mut c_scratch = CargoPlanScratch::new();
    let g2 = BuildGraph::plan_with_scratch(&lock, &pkgs, &cfg, &mut c_scratch).unwrap();
    assert_eq!(g1, g2);

    let summary = c_scratch.plan_into_scratch(&lock, &pkgs, &cfg).unwrap();
    assert_eq!(summary.root_unit, g1.root_unit());
    assert_eq!(summary.unit_count, g1.units().len());
    assert_eq!(summary.wave_count, g1.wave_count());
    assert_eq!(c_scratch.planned_units().len(), g1.units().len());
    for (u, pu) in g1.units().iter().zip(c_scratch.planned_units().iter()) {
        assert_eq!(u.id, pu.id);
        assert_eq!(u.target, pu.target);
        assert_eq!(u.kind, pu.kind);
        assert_eq!(u.wave, pu.wave);
        assert_eq!(u.cache_key, pu.cache_key);
        assert_eq!(g1.find_unit_by_key(&u.cache_key), Some(u.id));
        assert_eq!(c_scratch.find_unit_by_key(&u.cache_key), Some(u.id));
        assert_eq!(g1.reverse_deps(u.id), c_scratch.reverse_deps(u.id));
        let mut h = String::new();
        u.write_cache_key_hex(&mut h);
        assert_eq!(h, u.cache_key_hex());
        let mut f = String::new();
        u.write_artifact_filename(&mut f);
        assert_eq!(f, u.artifact_filename());
    }
    for w in 0..g1.wave_count() {
        assert_eq!(g1.wave_slice(w), c_scratch.wave_slice(w));
    }

    // Mutate `layer-10` and check dirty_cone + cache_misses + rustc_invocation_into parity.
    pkgs[14].source_tree_sha256 = fake_sha(0xFE);
    let g_mut = BuildGraph::plan(&lock, &pkgs, &cfg).unwrap();
    let dc1 = g1.dirty_cone(&[("layer-10", "0.1.0")]);
    let mut dc2 = Vec::new();
    g1.dirty_cone_into(&[("layer-10", "0.1.0")], &mut dc2);
    let mut dc3 = Vec::new();
    c_scratch.dirty_cone_into(&lock, &[("layer-10", "0.1.0")], &mut dc3);
    assert_eq!(dc1, dc2);
    assert_eq!(dc1, dc3);

    let miss1 = g_mut.cache_misses_against(&g1);
    let mut miss2 = Vec::new();
    g_mut.cache_misses_against_into(&g1, &mut miss2);
    assert_eq!(miss1, miss2);
    assert!(!miss1.is_empty());

    let mut inv_sc = RustcInvocationScratch::new();
    let mut reused_inv = RustcInvocation {
        unit_id: UnitId(0),
        target: CompileTarget::Host,
        output_path: String::new(),
        args: Vec::new(),
    };
    for u in g1.units() {
        let direct = g1.rustc_invocation(u.id, "/out/art/").unwrap();
        g1.rustc_invocation_into(u.id, "/out/art/", &mut reused_inv, &mut inv_sc)
            .unwrap();
        assert_eq!(direct, reused_inv);
    }

    // Reorder `root_bin` / non-bin parity check (`cfg.root_bin = None` falls back to lib).
    cfg.root_bin = None;
    let g_lib = BuildGraph::plan(&lock, &pkgs, &cfg).unwrap();
    assert_eq!(g_lib.unit(g_lib.root_unit()).unwrap().kind, UnitKind::Lib);

    // 3. `build_graph`: 120-crate + 160-feature DAG differential parity + CSR wave matching.
    let (mut bg_ws, bg_req, leaf_id) = build_120_crate_build_graph(120, 160);
    let env = BuildEnvironment::default();
    let bs_dir = SandboxBuildDirectives::parse_stdout(
        "cargo:rustc-cfg=simd_fast\ncargo:rustc-env=MODE=1\n",
        &SandboxPolicyLimits::default(),
    )
    .unwrap();
    let mut bs_map = BTreeMap::new();
    bs_map.insert(PackageId::new("unit-003", "0.1.0"), bs_dir);

    let bg_g1 = bg_ws.resolve(&bg_req).unwrap();
    let mut r_sc = ResolveScratch::new();
    let bg_g2 = bg_ws.resolve_with_scratch(&bg_req, &mut r_sc).unwrap();
    assert_eq!(bg_g1, bg_g2);

    let p1 = plan_execution_waves(&bg_g1, &env, None, &bs_map).unwrap();
    let mut p_sc = PlanScratch::new();
    bg_ws.resolve_into_scratch(&bg_req, &mut r_sc).unwrap();
    let ps = p_sc
        .plan_from_resolve(&bg_ws, &r_sc, &env, None, &bs_map)
        .unwrap();
    assert_eq!(p1.plan_sha256, ps.plan_sha256);
    assert_eq!(p1.build_order.len(), p_sc.planned_units().len());
    let ps_combined = bg_ws
        .resolve_and_plan_into(&bg_req, &mut r_sc, &mut p_sc, &env, None, &bs_map)
        .unwrap();
    assert_eq!(p1.plan_sha256, ps_combined.plan_sha256);

    let mut cache = IncrementalArtifactCache::new(256, 8 * 1024 * 1024);
    for u in &p1.build_order {
        let pay = u.fingerprint.to_hex().into_bytes();
        let sha: [u8; 32] = Sha256::digest(&pay).into();
        cache.insert(u.fingerprint, sha, pay).unwrap();
    }
    bg_ws.update_source_sha256(&leaf_id, [0x77; 32]).unwrap();
    let bg_inc = bg_ws.resolve(&bg_req).unwrap();
    let p_inc = plan_execution_waves(&bg_inc, &env, Some(&cache), &bs_map).unwrap();
    bg_ws.resolve_into_scratch(&bg_req, &mut r_sc).unwrap();
    let ps_inc = p_sc
        .plan_from_resolve(&bg_ws, &r_sc, &env, Some(&cache), &bs_map)
        .unwrap();
    assert_eq!(p_inc.plan_sha256, ps_inc.plan_sha256);
    assert_eq!(p_inc.cache_hits, ps_inc.cache_hits);
    assert_eq!(p_inc.rebuilds, ps_inc.rebuilds);
    assert!(run_selftest().ok);

    // 4. `source_store` + `frozen`: Index dir_files / grant_with_scratch / verify_closure_with_scratch / unit_inline_workers_into.
    let (mut disk, pin, index_text) = build_scoped_frozen_142_volume();
    let mut mem_store = MemStore::new();
    let idx_key = mem_store.put(index_text.as_bytes());
    let idx = run_fut(Index::open(&mut mem_store, idx_key)).unwrap();
    for prefix in [
        "macros/",
        "inputs/",
        "vendor/dep/out/",
        "vendor/dep/isle/",
        "nonexistent/",
    ] {
        let expected: Vec<&str> = idx
            .files()
            .iter()
            .filter(|f| f.path().starts_with(prefix))
            .map(|f| f.path())
            .collect();
        let got: Vec<&str> = idx.dir_files(prefix).iter().map(|f| f.path()).collect();
        assert_eq!(expected, got, "dir_files mismatch for {prefix}");
    }
    assert_eq!(
        idx.find_joined("vendor/dep", "/Cargo.toml")
            .map(|f| f.path()),
        Some("vendor/dep/Cargo.toml")
    );

    let grant_paths = ["vendor/dep/Cargo.toml", "vendor/dep/out/gen.rs"];
    mem_store.put(b"[package]\nname = \"dep\"\n");
    mem_store.put(b"pub const GENERATED: u32 = 198;\n");
    let ws1 = run_fut(idx.grant(&mut mem_store, Workspace::default(), &grant_paths)).unwrap();
    let mut g_sc = GrantScratch::new();
    let ws2 = run_fut(idx.grant_with_scratch(
        &mut mem_store,
        Workspace::default(),
        &grant_paths,
        &mut g_sc,
    ))
    .unwrap();
    assert_eq!(ws1.file_count(), ws2.file_count());
    assert_eq!(
        ws1.get("vendor/dep/Cargo.toml"),
        ws2.get("vendor/dep/Cargo.toml")
    );

    let vol = run_fut(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let LoadedFrozen { plan, .. } = run_fut(vol.load(&mut disk, [0xaa; 32])).unwrap();
    let rep1 = run_fut(vol.verify_closure(&mut disk, &plan)).unwrap();
    let mut f_sc = FrozenScratch::new();
    let rep2 = run_fut(vol.verify_closure_with_scratch(&mut disk, &plan, &mut f_sc)).unwrap();
    assert_eq!(rep1, rep2);
    assert_eq!(rep1.units, 142);
    assert_eq!(rep1.generated_files, 2);

    let mut workers_into = Vec::new();
    for i in 0..plan.unit_count() {
        let set = plan.unit_inline_workers(i);
        plan.unit_inline_workers_into(i, &mut workers_into);
        let expected: Vec<&str> = set.into_iter().collect();
        assert_eq!(workers_into, expected, "unit {i} workers mismatch");
    }

    let mut inv_f = cranos_runtime::source_store::frozen::Invocation {
        args: Vec::new(),
        env: Vec::new(),
        output: String::new(),
    };
    for (i, step) in plan
        .invocations(cranos_runtime::builder::NativeLayout::Standalone)
        .enumerate()
    {
        plan.invocation_into(
            i,
            cranos_runtime::builder::NativeLayout::Standalone,
            &mut inv_f,
        );
        assert_eq!(step.args, inv_f.args);
        assert_eq!(step.env, inv_f.env);
        assert_eq!(step.output, inv_f.output);
    }
    let _ = LIVE_MACRO_WORKERS_LIMIT;
}

#[test]
fn zero_allocation_steady_state_canary_across_all_modules() {
    let root = workspace_root();
    let root_toml = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
    let lock_real = std::fs::read_to_string(root.join("Cargo.lock")).unwrap();
    let mut defaults = WorkspaceDefaults::default();
    let mut toml_sc = CargoTomlScratch::new();
    parse_workspace_defaults_into(&root_toml, &mut defaults, &mut toml_sc).unwrap();

    // CargoGraph planner & query warmup.
    let (lock_src, pkgs, cfg) = build_64_crate_cargo_fixture();
    let lock = Lockfile::parse(&lock_src).unwrap();
    let g1 = BuildGraph::plan(&lock, &pkgs, &cfg).unwrap();
    let mut pkgs_mut = pkgs.clone();
    pkgs_mut[14].source_tree_sha256 = fake_sha(0xFE);
    let g2 = BuildGraph::plan(&lock, &pkgs_mut, &cfg).unwrap();

    let mut c_sc = CargoPlanScratch::new();
    let warm_sum = c_sc.plan_into_scratch(&lock, &pkgs, &cfg).unwrap();
    let mut dc_buf = Vec::with_capacity(g1.units().len());
    let mut miss_buf = Vec::with_capacity(g1.units().len());
    g1.dirty_cone_into(&[("layer-10", "0.1.0")], &mut dc_buf);
    c_sc.dirty_cone_into(&lock, &[("layer-10", "0.1.0")], &mut dc_buf);
    g2.cache_misses_against_into(&g1, &mut miss_buf);

    let mut inv_sc = RustcInvocationScratch::new();
    let mut inv = RustcInvocation {
        unit_id: UnitId(0),
        target: CompileTarget::Host,
        output_path: String::with_capacity(96),
        args: Vec::with_capacity(64),
    };
    for u in g1.units() {
        g1.rustc_invocation_into(u.id, "/out/art", &mut inv, &mut inv_sc)
            .unwrap();
    }
    let mut hex_str = String::with_capacity(64);
    let mut fname_str = String::with_capacity(64);

    // BuildGraph warmup (120 crates + 160 chained features).
    let (bg_ws, bg_req, _) = build_120_crate_build_graph(120, 160);
    let env = BuildEnvironment::default();
    let mut r_sc = ResolveScratch::new();
    let mut p_sc = PlanScratch::new();
    bg_ws.resolve_into_scratch(&bg_req, &mut r_sc).unwrap();
    let warm_bg = p_sc
        .plan_from_resolve(&bg_ws, &r_sc, &env, None, &BTreeMap::new())
        .unwrap();
    let mut bg_cache = IncrementalArtifactCache::new(256, 8 * 1024 * 1024);
    for pu in p_sc.planned_units() {
        let p = pu.fingerprint.to_hex().into_bytes();
        let sha: [u8; 32] = Sha256::digest(&p).into();
        bg_cache.insert(pu.fingerprint, sha, p).unwrap();
    }
    let root_fp = p_sc.planned_units().last().unwrap().fingerprint;
    let mut sb_dir = SandboxBuildDirectives::default();
    sb_dir
        .parse_stdout_into(
            "cargo:rustc-cfg=avx2\ncargo:rustc-env=MODE=release\ncargo:rerun-if-changed=src/a.rs\n",
            &SandboxPolicyLimits::default(),
        )
        .unwrap();

    // SourceStore + Frozen warmup.
    let (mut disk, pin, index_text) = build_scoped_frozen_142_volume();
    let mut mem_store = MemStore::new();
    let idx_key = mem_store.put(index_text.as_bytes());
    let idx = run_fut(Index::open(&mut mem_store, idx_key)).unwrap();
    let vol = run_fut(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let LoadedFrozen { plan, .. } = run_fut(vol.load(&mut disk, [0xaa; 32])).unwrap();
    let mut workers_vec: Vec<&str> = Vec::with_capacity(32);
    for i in 0..plan.unit_count() {
        plan.unit_inline_workers_into(i, &mut workers_vec);
    }

    let (sink, allocs, bytes) = measure_allocs(|| {
        let mut sink = 0usize;
        for iter in 0..100 {
            parse_workspace_defaults_into(&root_toml, &mut defaults, &mut toml_sc).unwrap();
            sink ^= defaults.version.len();

            for pkg_res in parse_lock_packages_iter(&lock_real).unwrap() {
                let pkg = pkg_res.unwrap();
                sink ^= pkg.name.len();
                for dep_res in pkg.iter_deps() {
                    let dep = dep_res.unwrap();
                    sink ^= dep.name.len();
                }
            }

            let sum = c_sc.plan_into_scratch(&lock, &pkgs, &cfg).unwrap();
            assert_eq!(sum.plan_sha256, warm_sum.plan_sha256);
            c_sc.dirty_cone_into(&lock, &[("layer-10", "0.1.0")], &mut dc_buf);
            sink ^= dc_buf.len();

            g1.dirty_cone_into(&[("layer-10", "0.1.0")], &mut dc_buf);
            g2.cache_misses_against_into(&g1, &mut miss_buf);
            sink ^= dc_buf.len() ^ miss_buf.len();

            for u in g1.units() {
                assert_eq!(g1.find_unit_by_key(&u.cache_key), Some(u.id));
                g1.rustc_invocation_into(u.id, "/out/art", &mut inv, &mut inv_sc)
                    .unwrap();
                sink ^= inv.args.len();
            }
            let u0 = &g1.units()[iter % g1.units().len()];
            hex_str.clear();
            u0.write_cache_key_hex(&mut hex_str);
            fname_str.clear();
            u0.write_artifact_filename(&mut fname_str);
            sink ^= hex_str.len() ^ fname_str.len();

            let ps = bg_ws
                .resolve_and_plan_into(
                    &bg_req,
                    &mut r_sc,
                    &mut p_sc,
                    &env,
                    Some(&bg_cache),
                    &BTreeMap::new(),
                )
                .unwrap();
            assert_eq!(ps.plan_sha256, warm_bg.plan_sha256);
            assert!(bg_cache.get_verified(root_fp).unwrap().is_some());
            sb_dir
                .parse_stdout_into(
                    "cargo:rustc-cfg=avx2\ncargo:rustc-env=MODE=release\ncargo:rerun-if-changed=src/a.rs\n",
                    &SandboxPolicyLimits::default(),
                )
                .unwrap();

            sink ^= idx.dir_files("macros/").len();
            sink ^= idx.dir_files_joined("vendor/dep", "/out/").len();
            sink ^= usize::from(idx.find_joined("vendor/dep", "/Cargo.toml").is_some());

            for ui in 0..plan.unit_count() {
                plan.unit_inline_workers_into(ui, &mut workers_vec);
                sink ^= workers_vec.len();
                sink ^= vol.unit_live_macro_bytes(&plan, ui).unwrap();
            }
        }
        sink
    });
    std::hint::black_box(sink);
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "steady-state hot paths must perform strictly (0, 0) heap allocations, saw ({allocs}, {bytes} B)"
    );
}

fn measure_paired_bench<F1, F2>(iters: usize, mut legacy: F1, mut optimized: F2) -> (f64, f64, f64)
where
    F1: FnMut() -> usize,
    F2: FnMut() -> usize,
{
    let iters = if cfg!(debug_assertions) {
        iters.min(16)
    } else {
        iters
    };
    let mut warmup = 0usize;
    for _ in 0..2 {
        warmup ^= legacy();
        warmup ^= optimized();
    }
    std::hint::black_box(warmup);

    let mut a1_sink = 0usize;
    let t_a1 = Instant::now();
    for _ in 0..iters {
        a1_sink ^= legacy();
    }
    let a1 = t_a1.elapsed().as_secs_f64();

    let mut b1_sink = 0usize;
    let t_b1 = Instant::now();
    for _ in 0..iters {
        b1_sink ^= optimized();
    }
    let b1 = t_b1.elapsed().as_secs_f64();

    let mut a2_sink = 0usize;
    let t_a2 = Instant::now();
    for _ in 0..iters {
        a2_sink ^= legacy();
    }
    let a2 = t_a2.elapsed().as_secs_f64();

    let mut b2_sink = 0usize;
    let t_b2 = Instant::now();
    for _ in 0..iters {
        b2_sink ^= optimized();
    }
    let b2 = t_b2.elapsed().as_secs_f64();

    std::hint::black_box((a1_sink, b1_sink, a2_sink, b2_sink));
    let avg_a = ((a1 + a2) * 0.5) * 1e9 / iters as f64;
    let avg_b = ((b1 + b2) * 0.5) * 1e9 / iters as f64;
    (avg_a, avg_b, avg_a / avg_b.max(1.0))
}

#[test]
fn paired_abab_release_benchmarks() {
    let root = workspace_root();
    let root_toml = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
    let lock_real = std::fs::read_to_string(root.join("Cargo.lock")).unwrap();

    // 1. `build_graph`: 120-crate + 160-feature resolve + wave plan
    let (bg_ws, bg_req, _) = build_120_crate_build_graph(120, 160);
    let env = BuildEnvironment::default();
    let bs_empty = BTreeMap::new();
    let mut r_sc = ResolveScratch::new();
    let mut p_sc = PlanScratch::new();
    bg_ws.resolve_into_scratch(&bg_req, &mut r_sc).unwrap();
    p_sc.plan_from_resolve(&bg_ws, &r_sc, &env, None, &bs_empty)
        .unwrap();

    let (_, allocs_bg_a, _) = measure_allocs(|| {
        let g = bg_ws.resolve(&bg_req).unwrap();
        let p = plan_execution_waves(&g, &env, None, &bs_empty).unwrap();
        p.build_order.len()
    });
    let (_, allocs_bg_b, _) = measure_allocs(|| {
        bg_ws
            .resolve_and_plan_into(&bg_req, &mut r_sc, &mut p_sc, &env, None, &bs_empty)
            .unwrap()
            .units_planned
    });
    let (bg_a_ns, bg_b_ns, bg_sp) = measure_paired_bench(
        120,
        || {
            let g = bg_ws.resolve(&bg_req).unwrap();
            let p = plan_execution_waves(&g, &env, None, &bs_empty).unwrap();
            p.units_planned_sum()
        },
        || {
            bg_ws
                .resolve_and_plan_into(&bg_req, &mut r_sc, &mut p_sc, &env, None, &bs_empty)
                .unwrap()
                .units_planned
        },
    );

    // 2. `cargo_graph`: 64-crate plan + dirty_cone + rustc_invocations across all units
    let (lock_src, pkgs, cfg) = build_64_crate_cargo_fixture();
    let lock = Lockfile::parse(&lock_src).unwrap();
    let g_base = BuildGraph::plan(&lock, &pkgs, &cfg).unwrap();
    let mut c_sc = CargoPlanScratch::new();
    c_sc.plan_into_scratch(&lock, &pkgs, &cfg).unwrap();
    let mut dc_buf = Vec::with_capacity(64);
    let mut inv_sc = RustcInvocationScratch::new();
    let mut inv = RustcInvocation {
        unit_id: UnitId(0),
        target: CompileTarget::Host,
        output_path: String::with_capacity(96),
        args: Vec::with_capacity(64),
    };
    for u in g_base.units() {
        g_base
            .rustc_invocation_into(u.id, "/out/art", &mut inv, &mut inv_sc)
            .unwrap();
    }

    let (_, allocs_cg_plan_a, _) =
        measure_allocs(|| BuildGraph::plan(&lock, &pkgs, &cfg).unwrap().units().len());
    let (_, allocs_cg_plan_b, _) = measure_allocs(|| {
        c_sc.plan_into_scratch(&lock, &pkgs, &cfg)
            .unwrap()
            .unit_count
    });
    let (cg_plan_a_ns, cg_plan_b_ns, cg_plan_sp) = measure_paired_bench(
        40,
        || BuildGraph::plan(&lock, &pkgs, &cfg).unwrap().units().len(),
        || {
            c_sc.plan_into_scratch(&lock, &pkgs, &cfg)
                .unwrap()
                .unit_count
        },
    );

    let (_, allocs_cg_ops_a, _) = measure_allocs(|| {
        let mut s = g_base.dirty_cone(&[("layer-10", "0.1.0")]).len();
        for u in g_base.units() {
            s ^= g_base
                .rustc_invocation(u.id, "/out/art")
                .unwrap()
                .args
                .len();
        }
        s
    });
    let (_, allocs_cg_ops_b, _) = measure_allocs(|| {
        g_base.dirty_cone_into(&[("layer-10", "0.1.0")], &mut dc_buf);
        let mut s = dc_buf.len();
        for u in g_base.units() {
            g_base
                .rustc_invocation_into(u.id, "/out/art", &mut inv, &mut inv_sc)
                .unwrap();
            s ^= inv.args.len();
        }
        s
    });
    let (cg_ops_a_ns, cg_ops_b_ns, cg_ops_sp) = measure_paired_bench(
        200,
        || {
            let mut s = g_base.dirty_cone(&[("layer-10", "0.1.0")]).len();
            for u in g_base.units() {
                s ^= g_base
                    .rustc_invocation(u.id, "/out/art")
                    .unwrap()
                    .args
                    .len();
            }
            s
        },
        || {
            g_base.dirty_cone_into(&[("layer-10", "0.1.0")], &mut dc_buf);
            let mut s = dc_buf.len();
            for u in g_base.units() {
                g_base
                    .rustc_invocation_into(u.id, "/out/art", &mut inv, &mut inv_sc)
                    .unwrap();
                s ^= inv.args.len();
            }
            s
        },
    );

    // 4. `cargo_graph::parse_workspace_defaults` vs `parse_workspace_defaults_into`
    let mut ws_def = WorkspaceDefaults::default();
    let mut toml_sc = CargoTomlScratch::new();
    parse_workspace_defaults_into(&root_toml, &mut ws_def, &mut toml_sc).unwrap();
    let (_, allocs_ws_a, _) =
        measure_allocs(|| parse_workspace_defaults(&root_toml).unwrap().edition.len());
    let (_, allocs_ws_b, _) = measure_allocs(|| {
        parse_workspace_defaults_into(&root_toml, &mut ws_def, &mut toml_sc).unwrap();
        ws_def.edition.len()
    });
    let (ws_a_ns, ws_b_ns, ws_sp) = measure_paired_bench(
        5_000,
        || parse_workspace_defaults(&root_toml).unwrap().edition.len(),
        || {
            parse_workspace_defaults_into(&root_toml, &mut ws_def, &mut toml_sc).unwrap();
            ws_def.edition.len()
        },
    );

    // 5. `cargo_graph::Lockfile::parse` vs `parse_lock_packages_iter` (real 5.8k-line Cargo.lock)
    let (_, allocs_lk_a, _) = measure_allocs(|| {
        let lf = Lockfile::parse(&lock_real).unwrap();
        lf.packages()
            .iter()
            .fold(0usize, |acc, p| acc.wrapping_add(p.dependencies.len() + 1))
    });
    let (_, allocs_lk_b, _) = measure_allocs(|| {
        let mut count = 0usize;
        for pkg_res in parse_lock_packages_iter(&lock_real).unwrap() {
            let pkg = pkg_res.unwrap();
            count += 1;
            for dep_res in pkg.iter_deps() {
                let _ = dep_res.unwrap();
                count += 1;
            }
        }
        count
    });
    let (lk_a_ns, lk_b_ns, lk_sp) = measure_paired_bench(
        200,
        || {
            let lf = Lockfile::parse(&lock_real).unwrap();
            lf.packages()
                .iter()
                .fold(0usize, |acc, p| acc.wrapping_add(p.dependencies.len() + 1))
        },
        || {
            let mut count = 0usize;
            for pkg_res in parse_lock_packages_iter(&lock_real).unwrap() {
                let pkg = pkg_res.unwrap();
                count += 1;
                for dep_res in pkg.iter_deps() {
                    let _ = dep_res.unwrap();
                    count += 1;
                }
            }
            count
        },
    );

    // 6. `source_store` + `frozen`: 142-unit workers + O(log N) prefix queries vs linear scan + BTreeSet
    let (mut disk, pin, index_text) = build_scoped_frozen_142_volume();
    let mut mem_store = MemStore::new();
    let idx_key = mem_store.put(index_text.as_bytes());
    let idx = run_fut(Index::open(&mut mem_store, idx_key)).unwrap();
    let vol = run_fut(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let LoadedFrozen { plan, .. } = run_fut(vol.load(&mut disk, [0xaa; 32])).unwrap();
    let mut workers_buf = Vec::with_capacity(32);
    for i in 0..plan.unit_count() {
        plan.unit_inline_workers_into(i, &mut workers_buf);
    }

    let (_, allocs_fr_a, _) = measure_allocs(|| {
        let mut s = 0usize;
        for i in 0..plan.unit_count() {
            s ^= plan.unit_inline_workers(i).len();
        }
        s ^= idx
            .files()
            .iter()
            .filter(|f| f.path().starts_with("vendor/dep/out/"))
            .count();
        s ^= idx
            .files()
            .iter()
            .filter(|f| f.path().starts_with("macros/"))
            .count();
        s
    });
    let (_, allocs_fr_b, _) = measure_allocs(|| {
        let mut s = 0usize;
        for i in 0..plan.unit_count() {
            plan.unit_inline_workers_into(i, &mut workers_buf);
            s ^= workers_buf.len();
        }
        s ^= idx.dir_files_joined("vendor/dep", "/out/").len();
        s ^= idx.dir_files("macros/").len();
        s
    });
    let (fr_a_ns, fr_b_ns, fr_sp) = measure_paired_bench(
        500,
        || {
            let mut s = 0usize;
            for i in 0..plan.unit_count() {
                s ^= plan.unit_inline_workers(i).len();
            }
            s ^= idx
                .files()
                .iter()
                .filter(|f| f.path().starts_with("vendor/dep/out/"))
                .count();
            s ^= idx
                .files()
                .iter()
                .filter(|f| f.path().starts_with("macros/"))
                .count();
            s
        },
        || {
            let mut s = 0usize;
            for i in 0..plan.unit_count() {
                plan.unit_inline_workers_into(i, &mut workers_buf);
                s ^= workers_buf.len();
            }
            s ^= idx.dir_files_joined("vendor/dep", "/out/").len();
            s ^= idx.dir_files("macros/").len();
            s
        },
    );

    println!(
        "\n=== Stream 198 Paired ABAB (--release) Benchmark Summary ===\n\
         1. build_graph (120c+160f DAG): {bg_a_ns:.0} ns ({allocs_bg_a} allocs) -> {bg_b_ns:.0} ns ({allocs_bg_b} allocs) | {bg_sp:.2}x\n\
         2. cargo_graph::plan (64c DAG): {cg_plan_a_ns:.0} ns ({allocs_cg_plan_a} allocs) -> {cg_plan_b_ns:.0} ns ({allocs_cg_plan_b} allocs) | {cg_plan_sp:.2}x\n\
         3. cargo_graph::dirty_cone+inv (64c): {cg_ops_a_ns:.0} ns ({allocs_cg_ops_a} allocs) -> {cg_ops_b_ns:.0} ns ({allocs_cg_ops_b} allocs) | {cg_ops_sp:.2}x\n\
         4. cargo_graph::ws_defaults: {ws_a_ns:.0} ns ({allocs_ws_a} allocs) -> {ws_b_ns:.0} ns ({allocs_ws_b} allocs) | {ws_sp:.2}x\n\
         5. cargo_graph::lock_iter (5.8k lock): {lk_a_ns:.0} ns ({allocs_lk_a} allocs) -> {lk_b_ns:.0} ns ({allocs_lk_b} allocs) | {lk_sp:.2}x\n\
         6. source_store+frozen (142u/1.7k): {fr_a_ns:.0} ns ({allocs_fr_a} allocs) -> {fr_b_ns:.0} ns ({allocs_fr_b} allocs) | {fr_sp:.2}x"
    );

    assert_eq!(allocs_bg_b, 0);
    assert_eq!(allocs_cg_plan_b, 0);
    assert_eq!(allocs_cg_ops_b, 0);
    assert_eq!(allocs_ws_b, 0);
    assert_eq!(allocs_lk_b, 0);
    assert_eq!(allocs_fr_b, 0);
}

trait PlanUnitsExt {
    fn units_planned_sum(&self) -> usize;
}

impl PlanUnitsExt for cranos_runtime::build_graph::ExecutionPlan {
    fn units_planned_sum(&self) -> usize {
        self.build_order.len()
    }
}

#[test]
fn adversarial_550_plus_probes_fail_closed_with_zero_panics() {
    let mut rejected = 0usize;

    // A. Cyclic graphs & host-target leaks in `build_graph` + `cargo_graph` (50 probes)
    for cycle_len in 1..=10usize {
        let mut ws = WorkspaceGraph::new();
        for i in 0..cycle_len {
            let cur = PackageId::new(&format!("c{i}"), "0.1.0");
            let next = PackageId::new(&format!("c{}", (i + 1) % cycle_len), "0.1.0");
            let kind = if i % 3 == 2 {
                DepKind::ProcMacro
            } else {
                DepKind::Normal
            };
            ws.add_package(
                PackageSpec::new(cur, [i as u8; 32])
                    .as_proc_macro(i % 3 == 2)
                    .with_dep(DependencySpec::required(next, kind)),
            )
            .unwrap();
        }
        assert!(matches!(
            ws.resolve(&BuildRequest {
                root: PackageId::new("c0", "0.1.0"),
                root_plane: BuildPlane::TargetLib,
                default_features: true,
                features: Vec::new(),
            }),
            Err(BuildGraphError::DependencyCycle(_) | BuildGraphError::HostTargetLeak(_))
        ));
        rejected += 1;

        let mut lock_s = String::from("version = 4\n");
        let mut pin = Vec::new();
        for i in 0..cycle_len {
            let n = format!("k{i}");
            let nxt = format!("k{}", (i + 1) % cycle_len);
            lock_s.push_str(&format!(
                "[[package]]\nname = \"{n}\"\nversion = \"0.1.0\"\ndependencies = [\"{nxt}\"]\n"
            ));
            let man = format!(
                "[package]\nname = \"{n}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n[dependencies]\n{nxt} = \"0.1.0\"\n"
            );
            pin.push(PackageSourceInput {
                manifest: Manifest::parse(&man, None).unwrap(),
                source_tree_sha256: fake_sha(i as u8),
                has_default_build_rs: false,
            });
        }
        let lock = Lockfile::parse(&lock_s).unwrap();
        assert!(matches!(
            BuildGraph::plan(&lock, &pin, &BuildPlanConfig::cranos_default("k0", [9; 32])),
            Err(CargoGraphError::DependencyCycle { .. })
        ));
        rejected += 1;
    }

    // B. Feature explosion & invalid directive probes (60 probes)
    let (exp_ws, _, _) = build_120_crate_build_graph(8, 256);
    let root_exp = PackageId::new("unit-007", "0.1.0");
    let g_exp = exp_ws
        .resolve(&BuildRequest {
            root: root_exp,
            root_plane: BuildPlane::TargetKernel,
            default_features: true,
            features: vec![String::from("fe_000")],
        })
        .unwrap();
    assert!(
        g_exp
            .units
            .values()
            .any(|u| u.unified_features.len() >= 256)
    );

    for i in 0..30 {
        let bad = match i % 5 {
            0 => "cargo:rustc-link-search=../../etc",
            1 => "cargo:rustc-env=LD_PRELOAD=/tmp/bad.so",
            2 => "cargo:rustc-cfg=a;rm",
            3 => "cargo:rustc-flags=-Cpanic=unwind",
            _ => "cargo:rerun-if-changed=/root/.ssh",
        };
        assert!(
            SandboxBuildDirectives::parse_stdout(bad, &SandboxPolicyLimits::default()).is_err()
        );
        rejected += 1;
    }

    // C. Malformed/corrupt Cargo manifests & Cargo.lock (250+ probes)
    let mut prng = 0x9E37_79B9_7F4A_7C15u64;
    let charset = b"[]{}='\"#.,\\n\t 012345abcdef_\n\r\x7f\xc3";
    for case in 0..260usize {
        let mut s = if case % 2 == 0 {
            String::from("[package]\nname = \"x\"\n")
        } else {
            String::from("version = 4\n[[package]]\nname = \"x\"\n")
        };
        let len = 10 + (case % 80);
        for _ in 0..len {
            prng = prng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let b = charset[((prng >> 32) as usize) % charset.len()];
            s.push(if b.is_ascii() { b as char } else { '\u{00E9}' });
        }
        if Manifest::parse(&s, None).is_err() {
            rejected += 1;
        }
        if Lockfile::parse(&s).is_err() {
            rejected += 1;
        }
    }

    // D. Path traversal, ordering conflicts, executable generated files & truncated/corrupt frozen volumes (200+ probes)
    let mut store = MemStore::new();
    let empty_id = store.put(b"");
    let _ = empty_id;
    let key = format!("{:x}", Sha256::digest(b""));
    let bad_paths = [
        "",
        "/",
        "//a",
        "../x",
        "a/../b",
        "a/./b",
        "a\\b",
        "C:/x",
        "a:b",
        "a\0b",
        "a\rb",
        ".",
        "..",
        "cranos/../secret",
    ];
    for bp in bad_paths {
        let idx_txt = format!("{key} 644 0 {bp}\n");
        let pin = store.put(idx_txt.as_bytes());
        assert!(run_fut(Index::open(&mut store, pin)).is_err());
        rejected += 1;
    }
    for prefix_trap in [
        format!("{key} 644 0 a\n{key} 644 0 a-b\n{key} 644 0 a/b\n"),
        format!("{key} 644 0 z\n{key} 644 0 a\n"),
        format!("{key} 644 0 same\n{key} 644 0 same\n"),
    ] {
        let pin = store.put(prefix_trap.as_bytes());
        assert!(run_fut(Index::open(&mut store, pin)).is_err());
        rejected += 1;
    }

    let (disk, pin, _) = build_scoped_frozen_142_volume();
    for bit_idx in 0..160usize {
        let mut corrupt = MemDisk(disk.0.clone());
        let byte_off = (bit_idx * 71) % corrupt.0.len();
        corrupt.0[byte_off] ^= 0x5A;
        let open_res = run_fut(Volume::open(&mut corrupt, pin));
        if let Ok(Some(vol)) = open_res {
            let load_res = run_fut(vol.load(&mut corrupt, [0xaa; 32]));
            if let Ok(LoadedFrozen { plan, .. }) = load_res {
                if run_fut(vol.verify_closure(&mut corrupt, &plan)).is_err() {
                    rejected += 1;
                }
            } else {
                rejected += 1;
            }
        } else {
            rejected += 1;
        }
    }

    // Corrupt CRNMAC1 proc-macro reply probes
    for bad_mac in [
        b"CRNMAC1\n00\n".as_slice(),
        b"CRNMAC1\n01\na",
        b"CRNMAC1\n99\na",
        b"CRNMAC2\n0\n",
        b"CRNMAC1\n2\nabc",
        b"\xff\xfe",
    ] {
        assert!(decode_macro_reply(bad_mac).is_err());
        rejected += 1;
    }

    // Reject oversized INDEX_LIMIT probe cleanly
    let oversized_pin = store.put(&vec![b'a'; INDEX_LIMIT + 1]);
    assert!(run_fut(Index::open(&mut store, oversized_pin)).is_err());
    rejected += 1;

    // Grant prefix collision & StageBudgetTracker bounds
    let valid_txt = format!("{key} 644 0 vendor/dep/a.rs\n");
    let vpin = store.put(valid_txt.as_bytes());
    let vidx = run_fut(Index::open(&mut store, vpin)).unwrap();
    let mut g_sc = GrantScratch::new();
    let mut ws = Workspace::default();
    ws.insert("vendor/dep", b"file".to_vec()).unwrap();
    assert!(
        run_fut(vidx.grant_with_scratch(&mut store, ws, &["vendor/dep/a.rs"], &mut g_sc)).is_err()
    );
    rejected += 1;

    let mut sbt = StageBudgetTracker::new(true, 1024, 1024, 1024);
    assert!(sbt.check_link_output(0).is_err());
    assert!(sbt.check_link_output(2048).is_err());
    rejected += 2;

    assert!(
        rejected >= 550,
        "expected >= 550 fail-closed adversarial rejections, saw {rejected}"
    );
}
