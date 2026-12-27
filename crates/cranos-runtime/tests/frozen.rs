use cranos_runtime::{
    builder::{NativeBuildSpec, NativeLayout},
    checkpoint, drive,
    source_store::frozen::{
        LIVE_MACRO_WORKERS_LIMIT, LoadedFrozen, MAX_MACRO_REPLY_BYTES, MAX_MACRO_REQUEST_BYTES,
        MacroExpansion, StageBudgetTracker, TargetSpec, Volume, decode_macro_reply,
    },
    toolchain::{CHUNK, Id, PAGE, Source},
    worker::{EACCES, Workspace},
};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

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

const GRAPH: &str = "dep 2021 vendor/dep/src/lib.rs +alloc\nlib 2024 cranos/lib.rs renamed=0\napp 2024 cranos/main.rs lib=1\n";

fn volume(graph: &str) -> (Disk, Id) {
    versioned("v1", graph)
}

fn versioned_with_files(version: &str, graph: &str, extra: &[(&str, &str, &[u8])]) -> (Disk, Id) {
    let plan = format!("{version} {} {}\n{graph}", "aa".repeat(32), "bb".repeat(32));
    let mut entries: Vec<(&str, &str, &[u8])> = vec![
        ("cranos/Cargo.lock", "644", b"version = 4"),
        ("cranos/lib.rs", "644", b"shared input"),
        ("cranos/main.rs", "644", b"entry"),
        ("plan", "644", plan.as_bytes()),
        ("vendor/dep/src/lib.rs", "644", b"shared input"),
    ];
    entries.extend_from_slice(extra);
    entries.sort_by_key(|&(name, _, _)| name);
    let mut payload = Vec::new();
    let mut index = String::new();
    let mut seen = BTreeSet::new();
    for (name, mode, data) in entries {
        let id = Sha256::digest(data);
        index.push_str(&format!("{id:x} {mode} {} {name}\n", data.len()));
        if seen.insert(id) {
            payload.extend_from_slice(data);
            payload.resize(payload.len().next_multiple_of(PAGE), 0);
        }
    }
    let pin = Id::from(Sha256::digest(&index));
    let mut bytes = vec![0; PAGE + index.len().next_multiple_of(PAGE)];
    bytes.extend(payload);
    bytes[..8].copy_from_slice(b"CRANSRC1");
    bytes[8..12].copy_from_slice(&(index.len() as u32).to_le_bytes());
    bytes[12..44].copy_from_slice(&pin);
    bytes[PAGE..PAGE + index.len()].copy_from_slice(index.as_bytes());
    (Disk(bytes), pin)
}

fn versioned(version: &str, graph: &str) -> (Disk, Id) {
    versioned_with_files(version, graph, &[])
}

fn run<T>(future: impl Future<Output = T>) -> T {
    drive(future, || Ok(()))
}

#[test]
fn source_grants_and_intermediate_artifacts_are_immutable() {
    let (mut disk, pin) = volume(GRAPH);
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let LoadedFrozen {
        workspace: mut ws,
        plan,
        macro_workers,
    } = run(vol.load(&mut disk, [0xaa; 32])).unwrap();
    assert!(macro_workers.is_empty());
    assert_eq!(plan.snapshot, [0xbb; 32]);
    assert_eq!(ws.file_count(), 4);
    assert_eq!(ws.get("plan"), None);
    assert_eq!(ws.get("vendor/dep/src/lib.rs"), ws.get("cranos/lib.rs"));
    assert_eq!(ws.insert("cranos/lib.rs", vec![1]), Err(EACCES));
    let steps = plan
        .invocations(NativeLayout::Standalone)
        .collect::<Vec<_>>();
    assert_eq!(steps.len(), 3);
    assert!(steps[0].args.contains(&"--cfg=feature=\"alloc\"".into()));
    assert!(
        steps[1]
            .args
            .contains(&format!("--extern=renamed=/{}", steps[0].output))
    );
    assert!(
        steps[2]
            .args
            .contains(&format!("--extern=lib=/{}", steps[1].output))
    );
    assert!(!steps[2].args.iter().any(|a| a.contains("renamed")));
    assert!(steps[2].args.contains(&"--crate-type=staticlib".into()));
    assert!(steps[2].args.contains(&"--extern=cranos_hosted".into()));
    assert!(
        steps
            .iter()
            .all(|s| !s.args.contains(&"-Cno-redzone=yes".into()))
    );
    let ksteps = plan.invocations(NativeLayout::Kernel).collect::<Vec<_>>();
    assert_eq!(ksteps.len(), 3);
    assert!(ksteps[2].args.contains(&"--crate-type=staticlib".into()));
    assert!(!ksteps[2].args.contains(&"--extern=cranos_hosted".into()));
    assert!(
        ksteps
            .iter()
            .all(|s| s.args.contains(&"-Cno-redzone=yes".into()))
    );
    assert!(ws.clone().seal_output("cranos/lib.rs").is_err());
    assert!(ws.clone().seal_output("tmp/missing").is_err());
    let old = ws.total_bytes();
    ws.insert("out/unexpected", vec![0; 4096]).unwrap();
    ws.mkdir("empty").unwrap();
    let lib = &steps[0].output;
    ws.insert(lib, vec![1; 20]).unwrap();
    let mut sealed = ws.seal_output(lib).unwrap();
    assert!(!sealed.is_dir("empty"));
    assert!(sealed.get("out/unexpected").is_none());
    assert_eq!(sealed.total_bytes(), old + 20);
    assert_eq!(sealed.insert(lib, vec![0]), Err(EACCES));
}

#[test]
fn rejects_ambiguous_edges_and_unsupported_arguments() {
    for bad in [
        GRAPH.replace("lib=1", "lib=2"),
        GRAPH.replace("lib=1", "lib=0"),
        GRAPH.replace("lib=1", "lib=1 lib=0"),
        GRAPH.replace("lib=1", "cranos_hosted=1"),
        GRAPH.replace("lib=1", "-Cpanic=unwind"),
        GRAPH.replace("+alloc", "+alloc +alloc"),
        GRAPH.replace("2021", "2030"),
        GRAPH.replace("cranos/main.rs", "cranos/missing.rs"),
        GRAPH.replace("dep 2021", "--cfg 2021"),
        String::new(),
    ] {
        let (mut disk, pin) = volume(&bad);
        let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
        assert!(run(vol.load(&mut disk, [0xaa; 32])).is_err(), "{bad}");
    }
}

#[test]
fn verifies_both_pins_and_rechecks_bytes_after_a_cancelled_load() {
    let (mut disk, pin) = volume(GRAPH);
    assert!(run(Volume::open(&mut disk, [0; 32])).unwrap().is_none());
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    assert!(matches!(
        run(vol.load(&mut disk, [0; 32])),
        Err("frozen toolchain mismatch")
    ));
    let mut polls = 0;
    let cancelled = drive(
        async { vol.load(&mut disk, [0xaa; 32]).await.map(|_| ()) },
        || {
            polls += 1;
            if polls == 3 {
                Err(Err("cancelled"))
            } else {
                Ok(())
            }
        },
    );
    assert!(matches!(cancelled, Err("cancelled")));
    assert!(run(vol.load(&mut disk, [0xaa; 32])).is_ok());
    disk.0[3 * PAGE] ^= 1;
    assert!(matches!(
        run(vol.load(&mut disk, [0xaa; 32])),
        Err("invalid source object")
    ));
    disk.0.pop();
    assert!(run(Volume::open(&mut disk, pin)).is_err());
    disk.0[PAGE] ^= 1;
    assert!(matches!(
        run(Volume::open(&mut disk, pin)),
        Err("manifest digest mismatch")
    ));
}

#[test]
fn frozen_commands_require_explicit_pins_and_execution() {
    let pin = "af".repeat(32);
    let parse = NativeBuildSpec::parse_command;
    let cmd = format!("build --frozen {pin}");
    let spec = parse(&cmd).unwrap();
    assert_eq!(spec.frozen, Some([0xaf; 32]));
    assert!(!spec.exec);
    assert!(parse(&format!("{cmd} --exec")).unwrap().exec);
    let kspec = parse(&format!("{cmd} --kernel")).unwrap();
    assert_eq!(kspec.frozen, Some([0xaf; 32]));
    assert_eq!(kspec.layout, NativeLayout::Kernel);
    assert!(!kspec.exec);
    for s in [
        "build --frozen",
        "build --frozen 1234",
        "build --frozen --exec",
        &format!("{cmd} --sandbox"),
        &format!("{cmd} --kernel --exec"),
        &format!("{cmd} --exec --kernel"),
        &format!("{cmd} # --exec"),
    ] {
        assert!(parse(s).is_err());
    }
}

#[test]
#[ignore = "requires an exported source volume"]
fn published_cargo_projection() {
    use cranos_runtime::toolchain::digest;
    let mut disk = Disk(std::fs::read(std::env::var("CRANOS_TEST_VOLUME").unwrap()).unwrap());
    let pin = digest(&std::env::var("CRANOS_TEST_PIN").unwrap()).unwrap();
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let mut toolchain = [0; 32];
    toolchain[31] = 1;
    let LoadedFrozen {
        workspace: ws,
        plan,
        macro_workers,
    } = run(vol.load(&mut disk, toolchain)).unwrap();
    assert!(macro_workers.is_empty());
    let steps = plan
        .invocations(NativeLayout::Standalone)
        .collect::<Vec<_>>();
    assert_eq!(
        vol.is_scoped(),
        std::env::var("CRANOS_TEST_MODE").as_deref() == Ok("scoped")
    );
    if vol.is_scoped() {
        let mut ws = ws;
        assert_eq!(ws.file_count(), 0);
        for (i, step) in steps.iter().enumerate() {
            ws = run(vol.grant_unit(&mut disk, &plan, i, ws)).unwrap();
            let entry = step.args.last().unwrap().strip_prefix('/').unwrap();
            assert!(ws.get(entry).is_some());
            assert!(ws.get("cranos/Cargo.lock").is_none());
            ws.insert(&step.output, vec![1]).unwrap();
            ws = ws.seal_output(&step.output).unwrap();
            assert_eq!(ws.file_count(), i + 1);
        }
    } else {
        assert_eq!(
            ws.get("cranos/Cargo.lock"),
            Some(include_bytes!("../../../Cargo.lock").as_slice())
        );
    }
    assert_eq!(steps.len(), 3);
    let root = &steps[2].args;
    assert!(
        root.iter()
            .any(|arg| arg.starts_with("--extern=cranos_boot_info="))
    );
    assert!(root.iter().any(|arg| arg.starts_with("--extern=hex=")));
    assert!(
        steps
            .iter()
            .any(|step| step.args.contains(&"--cfg=feature=\"alloc\"".into()))
    );
}

#[test]
fn compiler_records_belong_to_one_unit() {
    let graph = GRAPH.replace(
        "+alloc",
        "+alloc\ncargo:rustc-check-cfg=cfg(arch_enabled)\ncargo:rustc-cfg=arch_enabled\ncargo:rustc-env=CFG_ITEMS=[\"a\", \"b=c\"]",
    ).replace("renamed=0", "renamed=0\ncargo:rustc-cfg=relaxed_coherence\ncargo:rustc-env=CFG_ITEMS=x");
    let (mut disk, pin) = versioned("v2", &graph);
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let LoadedFrozen { plan, .. } = run(vol.load(&mut disk, [0xaa; 32])).unwrap();
    let steps: Vec<_> = plan.invocations(NativeLayout::Standalone).collect();
    let flags = |i: usize| {
        steps[i]
            .args
            .iter()
            .filter(|s| s.starts_with("--cfg=") || s.starts_with("--check-cfg="))
            .cloned()
            .collect::<Vec<_>>()
    };
    assert_eq!(
        flags(0),
        [
            "--cfg=feature=\"alloc\"",
            "--check-cfg=cfg(arch_enabled)",
            "--cfg=arch_enabled"
        ]
    );
    assert_eq!(
        steps[0].env,
        [
            ("CARGO_MANIFEST_DIR".into(), "/vendor/dep/src".into()),
            ("CARGO_PKG_NAME".into(), "dep".into()),
            ("CFG_ITEMS".into(), "[\"a\", \"b=c\"]".into()),
        ]
    );
    assert_eq!(flags(1), ["--cfg=relaxed_coherence"]);
    assert_eq!(
        steps[1].env,
        [
            ("CARGO_MANIFEST_DIR".into(), "/cranos".into()),
            ("CARGO_PKG_NAME".into(), "lib".into()),
            ("CFG_ITEMS".into(), "x".into()),
        ]
    );
    assert!(flags(2).is_empty());
    assert_eq!(
        steps[2].env,
        [
            ("CARGO_MANIFEST_DIR".into(), "/cranos".into()),
            ("CARGO_PKG_NAME".into(), "app".into()),
        ]
    );
    assert!(
        steps
            .iter()
            .flat_map(|s| &s.args)
            .all(|a| !a.contains("CFG_ITEMS"))
    );
}

#[test]
fn resolves_deterministic_cargo_manifest_dir_from_verified_ancestors() {
    let (mut disk, pin) = versioned_with_files(
        "v1",
        GRAPH,
        &[
            (
                "vendor/dep/Cargo.toml",
                "644",
                b"[package]\nname = \"dep\"\n",
            ),
            (
                "vendor/dep/out/private.rs",
                "644",
                b"pub const GEN: u32 = 1;\n",
            ),
            ("cranos/Cargo.toml", "644", b"[package]\nname = \"app\"\n"),
        ],
    );
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let LoadedFrozen { plan, .. } = run(vol.load(&mut disk, [0xaa; 32])).unwrap();
    let steps: Vec<_> = plan.invocations(NativeLayout::Standalone).collect();
    // vendor/dep/src/lib.rs walks up to vendor/dep/Cargo.toml -> /vendor/dep and finds /vendor/dep/out.
    assert_eq!(
        steps[0].env,
        [
            ("CARGO_MANIFEST_DIR".into(), "/vendor/dep".into()),
            ("CARGO_PKG_NAME".into(), "dep".into()),
            ("OUT_DIR".into(), "/vendor/dep/out".into()),
        ]
    );
    assert_eq!(
        steps[2].env,
        [
            ("CARGO_MANIFEST_DIR".into(), "/cranos".into()),
            ("CARGO_PKG_NAME".into(), "app".into()),
        ]
    );
    let single = cranos_runtime::source_store::frozen::Plan::single("app.rs")
        .invocations(NativeLayout::Standalone)
        .next()
        .unwrap();
    assert_eq!(
        single.env,
        [
            ("CARGO_MANIFEST_DIR".into(), "/".into()),
            ("CARGO_PKG_NAME".into(), "app".into()),
        ]
    );
}

#[test]
fn rejects_unscoped_and_unsafe_compiler_records() {
    let rejected = |version, graph: &str| {
        let (mut disk, pin) = versioned(version, graph);
        let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
        assert!(run(vol.load(&mut disk, [0xaa; 32])).is_err(), "{graph}");
    };
    rejected("v1", &format!("{GRAPH}cargo:rustc-cfg=fast\n"));
    rejected("v5", GRAPH);
    rejected("v2", &format!("cargo:rustc-cfg=fast\n{GRAPH}"));
    for setting in [
        "rustc-flags=-Cpanic=unwind",
        "rustc-cfg=test",
        "rustc-cfg=feature=\"injected\"",
        "rustc-cfg=a --extern=other",
        "rustc-cfg=flag\ncargo:rustc-cfg=flag",
        "rustc-check-cfg=cfg()",
        "rustc-check-cfg=cfg(foo) --cfg=bar",
        "rustc-env=RUSTC_BOOTSTRAP=0",
        "rustc-env=CFG_=bad",
        "rustc-env=CFG_A=bad\0value",
        "rustc-env=CFG_A=one\ncargo:rustc-env=CFG_A=two",
        "rustc-link-arg=foo",
        "rerun-if-changed=build.rs",
    ] {
        rejected("v2", &format!("{GRAPH}cargo:{setting}\n"));
    }
    rejected(
        "v2",
        &format!("{GRAPH}cargo:rustc-env=CFG_A={}\n", "x".repeat(257)),
    );
    let overflow = (0..33)
        .map(|i| format!("cargo:rustc-cfg=f{i}\n"))
        .collect::<String>();
    rejected("v2", &format!("{GRAPH}{overflow}"));
}

#[test]
fn v3_frozen_macro_workers_stay_outside_compiler_workspace_and_verify_pins() {
    let worker_elf = b"\x7fELFmock-macro-worker-v3";
    let req_tag = b"CRNMAC1\ntag\n0\nstruct Sample;";
    let req_twice = b"CRNMAC1\ntwice\n0\n20 + 1";
    let graph = format!(
        "{GRAPH}cargo:rustc-cfg=macro_enabled\n\
         macro:macros/examples.elf cranos/tag.req gen/tag.rs\n\
         macro:macros/examples.elf cranos/twice.req gen/sub/twice.rs\n"
    );
    let (mut disk, pin) = versioned_with_files(
        "v3",
        &graph,
        &[
            ("cranos/tag.req", "644", req_tag),
            ("cranos/twice.req", "644", req_twice),
            ("macros/examples.elf", "755", worker_elf),
        ],
    );
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let LoadedFrozen {
        workspace: ws,
        plan,
        macro_workers,
    } = run(vol.load(&mut disk, [0xaa; 32])).unwrap();
    assert_eq!(ws.get("macros/examples.elf"), None);
    assert_eq!(ws.get("cranos/tag.req"), Some(req_tag.as_slice()));
    assert_eq!(ws.get("cranos/twice.req"), Some(req_twice.as_slice()));
    assert_eq!(macro_workers.len(), 1);
    assert_eq!(
        macro_workers.get("macros/examples.elf").map(Vec::as_slice),
        Some(worker_elf.as_slice())
    );
    assert_eq!(plan.macro_count(), 2);
    let expansions: Vec<(usize, MacroExpansion)> = plan
        .macro_expansions()
        .map(|(u, m)| (u, m.clone()))
        .collect();
    assert_eq!(
        expansions,
        vec![
            (
                2,
                MacroExpansion {
                    worker: "macros/examples.elf".into(),
                    request: "cranos/tag.req".into(),
                    output: "gen/tag.rs".into(),
                }
            ),
            (
                2,
                MacroExpansion {
                    worker: "macros/examples.elf".into(),
                    request: "cranos/twice.req".into(),
                    output: "gen/sub/twice.rs".into(),
                }
            ),
        ]
    );
    let steps: Vec<_> = plan.invocations(NativeLayout::Standalone).collect();
    assert!(steps[2].args.contains(&"--cfg=macro_enabled".into()));

    // Corrupting the pinned worker ELF payload must fail SHA-256 verification on load.
    let offset = disk
        .0
        .windows(worker_elf.len())
        .position(|w| w == worker_elf)
        .unwrap();
    disk.0[offset] ^= 1;
    assert_eq!(
        run(vol.load(&mut disk, [0xaa; 32])).err(),
        Some("invalid source object")
    );
}

#[test]
fn rejects_invalid_v3_macro_records_and_unreferenced_workers() {
    let worker_elf = b"\x7fELFmock";
    let req = b"CRNMAC1\ntag\n0\nstruct S;";

    // Non-executable 644 worker or wrong extension is rejected when opening the volume.
    for (path, mode) in [
        ("macros/examples.elf", "644"),
        ("macros/examples.bin", "755"),
        ("macros/examples.elf", "755"),
    ] {
        let data: &[u8] = if path == "macros/examples.elf" && mode == "755" {
            b""
        } else {
            worker_elf
        };
        let (mut disk, pin) = versioned_with_files("v3", GRAPH, &[(path, mode, data)]);
        assert!(run(Volume::open(&mut disk, pin)).is_err(), "{path} {mode}");
    }

    // Unreferenced worker in v2 or v3 is rejected on load.
    for version in ["v1", "v2", "v3"] {
        let (mut disk, pin) =
            versioned_with_files(version, GRAPH, &[("macros/unused.elf", "755", worker_elf)]);
        let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
        assert_eq!(
            run(vol.load(&mut disk, [0xaa; 32])).err(),
            Some("unreferenced frozen macro worker"),
            "{version}"
        );
    }

    // macro: lines rejected in v1/v2, before first unit, with bad paths, collisions, or over quota.
    type Entry<'a> = (&'a str, &'a str, &'a [u8]);
    let big_req = vec![b'x'; MAX_MACRO_REQUEST_BYTES + 1];
    let bad_cases: Vec<(&str, String, Vec<Entry<'_>>)> = vec![
        (
            "v2",
            format!("{GRAPH}macro:macros/a.elf cranos/r.req gen/out.rs\n"),
            vec![
                ("cranos/r.req", "644", req),
                ("macros/a.elf", "755", worker_elf),
            ],
        ),
        (
            "v3",
            format!("macro:macros/a.elf cranos/r.req gen/out.rs\n{GRAPH}"),
            vec![
                ("cranos/r.req", "644", req),
                ("macros/a.elf", "755", worker_elf),
            ],
        ),
        (
            "v3",
            format!("{GRAPH}macro:macros/missing.elf cranos/r.req gen/out.rs\n"),
            vec![("cranos/r.req", "644", req)],
        ),
        (
            "v3",
            format!("{GRAPH}macro:macros/a.elf cranos/big.req gen/out.rs\n"),
            vec![
                ("cranos/big.req", "644", &big_req),
                ("macros/a.elf", "755", worker_elf),
            ],
        ),
        (
            "v3",
            format!("{GRAPH}macro:macros/a.elf cranos/r.req cranos/escape.rs\n"),
            vec![
                ("cranos/r.req", "644", req),
                ("macros/a.elf", "755", worker_elf),
            ],
        ),
        (
            "v3",
            format!("{GRAPH}macro:macros/a.elf cranos/r.req gen/../escape.rs\n"),
            vec![
                ("cranos/r.req", "644", req),
                ("macros/a.elf", "755", worker_elf),
            ],
        ),
        (
            "v3",
            format!(
                "{GRAPH}macro:macros/a.elf cranos/r.req gen/dup.rs\nmacro:macros/a.elf cranos/r.req gen/dup.rs\n"
            ),
            vec![
                ("cranos/r.req", "644", req),
                ("macros/a.elf", "755", worker_elf),
            ],
        ),
        (
            "v3",
            format!(
                "{GRAPH}macro:macros/a.elf cranos/r.req gen/a.rs\nmacro:macros/a.elf cranos/r.req gen/a.rs/b.rs\n"
            ),
            vec![
                ("cranos/r.req", "644", req),
                ("macros/a.elf", "755", worker_elf),
            ],
        ),
        (
            "v3",
            format!(
                "{GRAPH}{}",
                (0..9)
                    .map(|i| format!("macro:macros/a.elf cranos/r.req gen/m{i}.rs\n"))
                    .collect::<String>()
            ),
            vec![
                ("cranos/r.req", "644", req),
                ("macros/a.elf", "755", worker_elf),
            ],
        ),
    ];
    for (version, graph, extra) in bad_cases {
        let (mut disk, pin) = versioned_with_files(version, &graph, &extra);
        let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
        assert!(
            run(vol.load(&mut disk, [0xaa; 32])).is_err(),
            "{version} {graph}"
        );
    }
}

#[test]
fn decodes_and_validates_crnmac1_replies() {
    assert_eq!(decode_macro_reply(b"CRNMAC1\n0\n"), Ok(""));
    assert_eq!(
        decode_macro_reply("CRNMAC1\n11\n(β + 2)* 2".as_bytes()),
        Ok("(β + 2)* 2")
    );
    let max_body = "a".repeat(MAX_MACRO_REPLY_BYTES);
    let max_frame = format!("CRNMAC1\n{}\n{max_body}", max_body.len());
    assert_eq!(
        decode_macro_reply(max_frame.as_bytes()),
        Ok(max_body.as_str())
    );

    let over_frame = format!("CRNMAC1\n{}\n{}a", max_body.len() + 1, max_body);
    for bad in [
        b"CRNMAC2\n0\n".as_slice(),
        b"CRNMAC1\n00\n",
        b"CRNMAC1\n01\na",
        b"CRNMAC1\n5\nabc",
        b"CRNMAC1\n2\nabc",
        b"CRNMAC1\n1\n\xff",
        over_frame.as_bytes(),
    ] {
        assert!(decode_macro_reply(bad).is_err(), "{bad:?}");
    }
}

#[test]
fn loads_v4_inline_proc_macro_plan_and_propagates_transitive_macro_search_path() {
    let worker_elf = b"\x7fELFfake-proc-macro-worker";
    let prepass_elf = b"\x7fELFfake-prepass-worker";
    let req = b"CRNMAC1\ntwice\n0\n21";
    let graph = concat!(
        "dep 2021 vendor/dep/src/lib.rs\n",
        "proc-macro:dep_macros macros/dep_macros.elf\n",
        "app 2024 cranos/main.rs dep=0\n",
        "macro:macros/prepass.elf cranos/r.req gen/out.rs\n",
    );
    let (mut disk, pin) = versioned_with_files(
        "v4",
        graph,
        &[
            ("cranos/r.req", "644", req),
            ("macros/dep_macros.elf", "755", worker_elf),
            ("macros/prepass.elf", "755", prepass_elf),
        ],
    );
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let loaded = run(vol.load(&mut disk, [0xaa; 32])).unwrap();

    // Pre-pass and inline workers are both verified and kept out of the initial source workspace.
    assert_eq!(loaded.workspace.get("macros/dep_macros.elf"), None);
    assert_eq!(loaded.workspace.get("macros/prepass.elf"), None);
    assert_eq!(
        loaded
            .macro_workers
            .get("macros/dep_macros.elf")
            .map(Vec::as_slice),
        Some(worker_elf.as_slice())
    );
    assert_eq!(
        loaded
            .macro_workers
            .get("macros/prepass.elf")
            .map(Vec::as_slice),
        Some(prepass_elf.as_slice())
    );
    let inline: Vec<_> = loaded.plan.inline_macro_workers().into_iter().collect();
    assert_eq!(inline, vec!["macros/dep_macros.elf"]);

    let steps: Vec<_> = loaded.plan.invocations(NativeLayout::Standalone).collect();
    assert_eq!(steps.len(), 2);
    // Direct proc-macro consumer receives both --extern and -Ldependency=/macros.
    assert!(
        steps[0]
            .args
            .iter()
            .any(|a| a == "--extern=dep_macros=/macros/dep_macros.elf")
    );
    assert!(steps[0].args.iter().any(|a| a == "-Ldependency=/macros"));
    // Downstream crate depending transitively on dep also receives -Ldependency=/macros for re-exported macros.
    assert!(
        !steps[1]
            .args
            .iter()
            .any(|a| a.starts_with("--extern=dep_macros="))
    );
    assert!(steps[1].args.iter().any(|a| a == "-Ldependency=/macros"));
}

#[test]
fn rejects_invalid_v4_inline_proc_macro_plans() {
    type Entry<'a> = (&'a str, &'a str, &'a [u8]);
    let worker_elf = b"\x7fELFworker";
    let bad_cases: Vec<(&str, String, Vec<Entry<'_>>)> = vec![
        // proc-macro: is rejected in v3 plans.
        (
            "v3",
            format!("{GRAPH}proc-macro:my_mac macros/a.elf\n"),
            vec![("macros/a.elf", "755", worker_elf)],
        ),
        // proc-macro: before first unit.
        (
            "v4",
            format!("proc-macro:my_mac macros/a.elf\n{GRAPH}"),
            vec![("macros/a.elf", "755", worker_elf)],
        ),
        // Alias collides with regular dependency alias (`lib=1` on `app`).
        (
            "v4",
            format!("{GRAPH}proc-macro:lib macros/a.elf\n"),
            vec![("macros/a.elf", "755", worker_elf)],
        ),
        // Duplicate proc-macro alias.
        (
            "v4",
            format!("{GRAPH}proc-macro:m macros/a.elf\nproc-macro:m macros/a.elf\n"),
            vec![("macros/a.elf", "755", worker_elf)],
        ),
        // Reserved cranos_hosted alias.
        (
            "v4",
            format!("{GRAPH}proc-macro:cranos_hosted macros/a.elf\n"),
            vec![("macros/a.elf", "755", worker_elf)],
        ),
        // Unreferenced macro worker binary in v4.
        (
            "v4",
            format!("{GRAPH}proc-macro:m macros/a.elf\n"),
            vec![
                ("macros/a.elf", "755", worker_elf),
                ("macros/unused.elf", "755", worker_elf),
            ],
        ),
        // Missing worker file.
        (
            "v4",
            format!("{GRAPH}proc-macro:m macros/missing.elf\n"),
            vec![],
        ),
        // Bad worker prefix.
        (
            "v4",
            format!("{GRAPH}proc-macro:m cranos/a.elf\n"),
            vec![("cranos/a.elf", "755", worker_elf)],
        ),
    ];
    for (version, graph, extra) in bad_cases {
        let (mut disk, pin) = versioned_with_files(version, &graph, &extra);
        let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
        assert!(
            run(vol.load(&mut disk, [0xaa; 32])).is_err(),
            "{version} {graph}"
        );
    }
}

#[test]
fn large_scoped_index_reads_in_chunks_and_keeps_only_live_files() {
    let mut graph = String::from("lib0 2024 cranos/lib.rs\n");
    let mut names = vec!["inputs/0".to_string()];
    for i in 1..256 {
        graph.push_str(&format!("lib{i} 2024 cranos/lib.rs dep={}\n", i - 1));
        names.push(format!("inputs/{i}"));
    }
    let filler: Vec<_> = (0..1500).map(|i| format!("vendor/unused/{i}")).collect();
    let mut extra: Vec<_> = names
        .iter()
        .map(|n| (n.as_str(), "644", b"cranos/lib.rs\n".as_slice()))
        .collect();
    extra.extend(filler.iter().map(|n| (n.as_str(), "644", b"".as_slice())));
    let (mut disk, pin) = versioned_with_files("v5", &graph, &extra);
    assert!(u32::from_le_bytes(disk.0[8..12].try_into().unwrap()) as usize > CHUNK);
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let loaded = run(vol.load(&mut disk, [0xaa; 32])).unwrap();
    let mut ws = loaded.workspace;
    for (i, step) in loaded
        .plan
        .invocations(NativeLayout::Standalone)
        .enumerate()
    {
        ws = run(vol.grant_unit(&mut disk, &loaded.plan, i, ws)).unwrap();
        assert_eq!(ws.file_count(), i + 1);
        ws.insert(&step.output, vec![1]).unwrap();
        ws = ws.seal_output(&step.output).unwrap();
    }
    assert_eq!(ws.file_count(), 256);
    graph.push_str("overflow 2024 cranos/main.rs dep=255\n");
    let (mut disk, pin) = versioned_with_files("v5", &graph, &extra);
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    assert!(matches!(
        run(vol.load(&mut disk, [0xaa; 32])),
        Err("invalid frozen crate")
    ));
}

#[test]
fn scoped_sources_expire_at_seal_but_dependencies_survive() {
    let graph = "a 2021 vendor/dep/src/lib.rs\nproc-macro:derive macros/derive.elf\n\
                 b 2024 cranos/lib.rs\ncargo:rustc-cfg=feature_b\n\
                 app 2024 cranos/main.rs a=0 b=1\n";
    let (mut disk, pin) = versioned_with_files(
        "v5",
        graph,
        &[
            ("inputs/0", "644", b"vendor/dep/src/lib.rs\n"),
            ("inputs/1", "644", b"cranos/lib.rs\n"),
            ("inputs/2", "644", b"cranos/main.rs\n"),
            ("macros/derive.elf", "755", b"worker"),
        ],
    );
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    assert!(vol.is_scoped());
    let loaded = run(vol.load(&mut disk, [0xaa; 32])).unwrap();
    assert!(loaded.macro_workers.is_empty());
    let mut sysroot = cranos_runtime::worker::Workspace::default();
    sysroot.insert_input("lib/sysroot", vec![1; 7]).unwrap();
    let mut ws = loaded.workspace.mount_inputs(sysroot).unwrap();
    let bytes = ws.remaining_bytes();
    let entries = ["vendor/dep/src/lib.rs", "cranos/lib.rs", "cranos/main.rs"];
    for (i, step) in loaded
        .plan
        .invocations(NativeLayout::Standalone)
        .enumerate()
    {
        ws = run(vol.grant_unit(&mut disk, &loaded.plan, i, ws)).unwrap();
        for (j, path) in entries.iter().enumerate() {
            assert_eq!(ws.get(path).is_some(), i == j);
        }
        assert_eq!(ws.get("macros/derive.elf").is_some(), i != 1);
        assert_eq!(step.args.contains(&"--cfg=feature_b".into()), i == 1);
        assert!(ws.get("inputs/0").is_none() && ws.get("cranos/Cargo.lock").is_none());
        assert_eq!(ws.insert(entries[i], vec![1]), Err(EACCES));
        assert!(ws.clone().seal_output(entries[i]).is_err());
        if i == 0 {
            assert!(run(vol.grant_unit(&mut disk, &loaded.plan, 1, ws.clone())).is_err());
        }
        ws.insert("scratch", vec![2; 10]).unwrap();
        ws.insert(&step.output, vec![3]).unwrap();
        ws = ws.seal_output(&step.output).unwrap();
        assert_eq!(ws.file_count(), i + 2);
        assert_eq!(ws.remaining_bytes(), bytes - i - 1);
        assert_eq!(ws.get("lib/sysroot"), Some([1; 7].as_slice()));
        assert_eq!(ws.insert(&step.output, vec![4]), Err(EACCES));
        assert!(ws.get(entries[i]).is_none() && ws.get("macros/derive.elf").is_none());
    }
}

#[test]
fn deferred_grants_verify_lists_and_payloads_on_each_attempt() {
    let graph = "app 2024 cranos/main.rs\n";
    let (mut disk, pin) = versioned_with_files(
        "v5",
        graph,
        &[("inputs/0", "644", b"cranos/lib.rs\ncranos/main.rs\n")],
    );
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let loaded = run(vol.load(&mut disk, [0xaa; 32])).unwrap();
    let mut polls = 0;
    let cancelled = drive(
        vol.grant_unit(&mut disk, &loaded.plan, 0, loaded.workspace),
        || {
            polls += 1;
            if polls == 3 {
                Err(Err("cancelled"))
            } else {
                Ok(())
            }
        },
    );
    assert!(matches!(cancelled, Err("cancelled")));
    for needle in [b"cranos/lib.rs\ncranos/main.rs\n".as_slice(), b"entry"] {
        let pos = disk
            .0
            .chunks(PAGE)
            .position(|p| p.starts_with(needle))
            .unwrap()
            * PAGE;
        disk.0[pos] ^= 1;
        let retry = run(vol.load(&mut disk, [0xaa; 32])).unwrap();
        assert!(matches!(
            run(vol.grant_unit(&mut disk, &retry.plan, 0, retry.workspace)),
            Err("invalid source object")
        ));
        disk.0[pos] ^= 1;
    }
    let retry = run(vol.load(&mut disk, [0xaa; 32])).unwrap();
    assert_eq!(
        run(vol.grant_unit(&mut disk, &retry.plan, 0, retry.workspace))
            .unwrap()
            .file_count(),
        2
    );
}

#[test]
fn scoped_input_lists_require_exact_coverage_and_canonical_source_paths() {
    let graph = "app 2024 cranos/main.rs\n";
    let entry = b"cranos/main.rs\n".as_slice();
    for bad in [
        "cranos/lib.rs\n",
        "cranos/main.rs",
        "cranos/main.rs\r\n",
        "/cranos/main.rs\n",
        "cranos/main.rs\ncranos/main.rs\n",
        "cranos/main.rs\ncranos/lib.rs\n",
        "cranos/main.rs\nplan\n",
        "cranos/main.rs\nmacros/derive.elf\n",
        "cranos/main.rs\nvendor/../plan\n",
        "cranos/main.rs\nvendor/missing.rs\n",
    ] {
        let (mut disk, pin) =
            versioned_with_files("v5", graph, &[("inputs/0", "644", bad.as_bytes())]);
        let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
        let loaded = run(vol.load(&mut disk, [0xaa; 32])).unwrap();
        assert!(
            run(vol.grant_unit(&mut disk, &loaded.plan, 0, loaded.workspace)).is_err(),
            "{bad}"
        );
    }
    for (version, body, files) in [
        ("v4", graph, vec![("inputs/0", "644", entry)]),
        ("v5", graph, vec![]),
        (
            "v5",
            graph,
            vec![("inputs/0", "644", entry), ("inputs/1", "644", entry)],
        ),
        ("v5", GRAPH, vec![("inputs/0", "644", entry)]),
        (
            "v5",
            GRAPH,
            vec![
                ("inputs/0", "644", entry),
                ("inputs/1", "644", entry),
                ("inputs/3", "644", entry),
            ],
        ),
    ] {
        let (mut disk, pin) = versioned_with_files(version, body, &files);
        let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
        assert!(run(vol.load(&mut disk, [0xaa; 32])).is_err());
    }
    for bad in ["inputs/00", "inputs/-1", "inputs/256", "inputs/x"] {
        let (mut disk, pin) = versioned_with_files(
            "v5",
            graph,
            &[("inputs/0", "644", entry), (bad, "644", entry)],
        );
        assert!(run(Volume::open(&mut disk, pin)).is_err());
    }
}

#[test]
fn self_hosted_sysroot_and_runtime_plans_validate_strictly() {
    let sysroot_graph = "\
core 2024 vendor/dep/src/lib.rs
compiler_builtins 2024 cranos/lib.rs core=0
app 2024 cranos/main.rs core=0 compiler_builtins=1
";
    let (mut disk, pin) = versioned_with_files("v4", sysroot_graph, &[]);
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let loaded = run(vol.load(&mut disk, [0xaa; 32])).unwrap();
    assert_eq!(
        loaded.plan.self_hosted_core_archives(),
        Some((
            "tmp/libcore-0.rlib".into(),
            "tmp/libcompiler_builtins-1.rlib".into(),
        ))
    );
    assert!(!loaded.plan.has_self_hosted_runtime());
    let steps: Vec<_> = loaded.plan.invocations(NativeLayout::Kernel).collect();
    assert_eq!(steps.len(), 3);
    for step in &steps {
        assert!(
            !step
                .args
                .iter()
                .any(|a| a.starts_with("-Lall=/lib/rustlib/"))
        );
    }

    let hosted_graph = "\
dep 2024 vendor/dep/src/lib.rs
cranos_hosted 2024 cranos/lib.rs dep=0
app 2024 cranos/main.rs cranos_hosted=1
";
    let (mut disk, pin) = versioned_with_files("v4", hosted_graph, &[]);
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let loaded = run(vol.load(&mut disk, [0xaa; 32])).unwrap();
    assert_eq!(loaded.plan.self_hosted_core_archives(), None);
    assert!(loaded.plan.has_self_hosted_runtime());
    let steps: Vec<_> = loaded.plan.invocations(NativeLayout::Standalone).collect();
    assert!(!steps[2].args.contains(&"--extern=cranos_hosted".into()));
    assert!(
        steps[2]
            .args
            .contains(&"--extern=cranos_hosted=/tmp/libcranos_hosted-1.rlib".into())
    );

    for bad in [
        // Incomplete sysroot: core without compiler_builtins.
        "core 2024 vendor/dep/src/lib.rs\napp 2024 cranos/main.rs core=0\n",
        // Incomplete sysroot: compiler_builtins without core.
        "compiler_builtins 2024 cranos/lib.rs\napp 2024 cranos/main.rs compiler_builtins=0\n",
        // Incomplete sysroot: std without core + compiler_builtins.
        "std 2024 vendor/dep/src/lib.rs\napp 2024 cranos/main.rs std=0\n",
        // compiler_builtins must depend on core.
        "core 2024 vendor/dep/src/lib.rs\ncompiler_builtins 2024 cranos/lib.rs\napp 2024 cranos/main.rs core=0 compiler_builtins=1\n",
        // core as root.
        "core 2024 cranos/main.rs\n",
        // cranos_hosted as root.
        "cranos_hosted 2024 cranos/main.rs\n",
        // Duplicate cranos_hosted.
        "cranos_hosted 2024 vendor/dep/src/lib.rs\ncranos_hosted 2024 cranos/lib.rs\napp 2024 cranos/main.rs cranos_hosted=0 h2=1\n",
        // Aliasing unrelated crate as cranos_hosted.
        "dep 2024 vendor/dep/src/lib.rs\napp 2024 cranos/main.rs cranos_hosted=0\n",
    ] {
        let (mut disk, pin) = versioned_with_files("v4", bad, &[]);
        let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
        assert!(
            run(vol.load(&mut disk, [0xaa; 32])).is_err(),
            "accepted: {bad}"
        );
    }
}

#[test]
fn key_value_cfg_package_metadata_and_std_private_edges_work_and_prune() {
    let graph = "\
core 2024 vendor/dep/src/lib.rs
compiler_builtins 2024 vendor/dep/src/lib.rs core=0
cfg_if 2018 vendor/dep/src/lib.rs +rustc-dep-of-std core=0
std 2024 vendor/dep/src/lib.rs core=0 priv:compiler_builtins=1 priv:cfg_if=2
cargo:rustc-env=STD_ENV_ARCH=x86_64
cargo:rustc-cfg=backtrace_in_libstd
cfg_if 2018 vendor/dep/src/lib.rs noprelude:core=0
cranos_hosted 2024 cranos/lib.rs noprelude:core=0 std=3 cfg_if=4
cargo:rustc-cfg=getrandom_backend=\"custom\"
cargo:rustc-check-cfg=cfg(getrandom_backend, values(none(), \"custom\"))
cargo:rustc-env=CARGO_PKG_VERSION=0.4.4
cargo:rustc-env=ISLE_DIR=/vendor/dep/out
app 2024 cranos/main.rs core=0 std=3 cranos_hosted=5
";
    let (mut disk, pin) = versioned_with_files("v4", graph, &[]);
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let mut loaded = run(vol.load(&mut disk, [0xaa; 32])).unwrap();
    let steps: Vec<_> = loaded.plan.invocations(NativeLayout::Standalone).collect();
    assert_eq!(steps.len(), 7);
    assert!(
        steps[0]
            .args
            .contains(&"-Zforce-unstable-if-unmarked".into())
    );
    assert!(steps[0].args.contains(&"--cap-lints=allow".into()));
    // std-internal cfg_if (+rustc-dep-of-std) gets -Zforce-unstable-if-unmarked; crates.io cfg_if does not.
    assert!(
        steps[2]
            .args
            .contains(&"-Zforce-unstable-if-unmarked".into())
    );
    assert!(
        !steps[4]
            .args
            .contains(&"-Zforce-unstable-if-unmarked".into())
    );
    assert!(steps[4].args.contains(&"--cap-lints=allow".into()));
    assert!(
        steps[3]
            .args
            .contains(&"--extern=priv:compiler_builtins=/tmp/libcompiler_builtins-1.rlib".into())
    );
    assert!(
        steps[3]
            .env
            .contains(&("STD_ENV_ARCH".into(), "x86_64".into()))
    );
    assert!(
        steps[5]
            .args
            .contains(&"--extern=noprelude:core=/tmp/libcore-0.rlib".into())
    );
    assert!(
        steps[5]
            .args
            .contains(&"--cfg=getrandom_backend=\"custom\"".into())
    );
    assert!(
        steps[5]
            .args
            .contains(&"--check-cfg=cfg(getrandom_backend, values(none(), \"custom\"))".into())
    );
    assert!(
        steps[5]
            .env
            .contains(&("CARGO_PKG_VERSION".into(), "0.4.4".into()))
    );
    assert!(
        steps[5]
            .env
            .contains(&("ISLE_DIR".into(), "/vendor/dep/out".into()))
    );
    assert!(
        !steps[5]
            .args
            .contains(&"-Zforce-unstable-if-unmarked".into())
    );

    // Link-time pruning reclaims intermediate rlibs/sysroot files while keeping link inputs & user files.
    loaded
        .workspace
        .insert("tmp/libstd-2.rlib", vec![9; 1024])
        .unwrap();
    loaded
        .workspace
        .insert("tmp/libapp.a", vec![7; 512])
        .unwrap();
    loaded
        .workspace
        .insert("tmp/libcore-0.rlib", vec![3; 256])
        .unwrap();
    loaded
        .workspace
        .prune_for_link(&["tmp/libapp.a", "tmp/libcore-0.rlib"]);
    assert!(loaded.workspace.get("tmp/libstd-2.rlib").is_none());
    assert!(loaded.workspace.get("tmp/libapp.a").is_some());
    assert!(loaded.workspace.get("tmp/libcore-0.rlib").is_some());
    assert!(loaded.workspace.get("cranos/main.rs").is_some());

    // Invalid key-value cfgs and disallowed env vars fail closed.
    for bad_setting in [
        "rustc-cfg=getrandom_backend=\"bad value\"",
        "rustc-cfg=test=\"custom\"",
        "rustc-cfg=getrandom_backend=unquoted",
        "rustc-check-cfg=cfg(getrandom_backend, values())",
        "rustc-check-cfg=cfg(getrandom_backend, values(\"a b\"))",
        "rustc-env=CARGO_PKG_NAME=spoof",
        "rustc-env=ISLE_DIR=/etc/passwd",
        "rustc-env=ISLE_DIR=/vendor/../escape",
        "rustc-env=RUSTC_WRAPPER=/evil",
    ] {
        let bad = format!("{GRAPH}cargo:{bad_setting}\n");
        let (mut disk, pin) = versioned_with_files("v2", &bad, &[]);
        let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
        assert!(
            run(vol.load(&mut disk, [0xaa; 32])).is_err(),
            "accepted: {bad_setting}"
        );
    }
}

#[test]
fn compiler_host_target_spec_requires_self_hosted_sysroot_and_omits_hosted_extern() {
    let graph = "\
target:x86_64-cranos-none-elf
core 2024 vendor/dep/src/lib.rs
compiler_builtins 2024 vendor/dep/src/lib.rs core=0
app 2024 cranos/main.rs core=0 compiler_builtins=1
";
    let inputs = [
        ("inputs/0", "644", b"vendor/dep/src/lib.rs\n".as_slice()),
        ("inputs/1", "644", b"vendor/dep/src/lib.rs\n".as_slice()),
        ("inputs/2", "644", b"cranos/main.rs\n".as_slice()),
    ];
    let (mut disk, pin) = versioned_with_files("v5", graph, &inputs);
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let loaded = run(vol.load(&mut disk, [0xaa; 32])).unwrap();
    assert_eq!(loaded.plan.target_spec(), TargetSpec::CompilerHost);
    assert_eq!(
        loaded.plan.target_spec().spec_filename(),
        "x86_64-cranos-none-elf.json"
    );
    let spec_json = loaded.plan.target_spec().builtin_json().unwrap();
    assert!(spec_json.contains("\"os\": \"cranos\""));
    let steps: Vec<_> = loaded.plan.invocations(NativeLayout::Standalone).collect();
    assert_eq!(steps.len(), 3);
    for step in &steps {
        assert!(
            step.args
                .contains(&"--target=/x86_64-cranos-none-elf.json".into())
        );
        assert!(!step.args.contains(&"--extern=cranos_hosted".into()));
    }

    // Rejected: without self-hosted sysroot, unknown target, after unit, duplicate, or in v4.
    let single_input = [("inputs/0", "644", b"cranos/main.rs\n".as_slice())];
    for (version, bad_graph, extra) in [
        (
            "v5",
            "target:x86_64-cranos-none-elf\napp 2024 cranos/main.rs\n",
            single_input.as_slice(),
        ),
        (
            "v5",
            "target:x86_64-unknown-linux-gnu\ncore 2024 vendor/dep/src/lib.rs\ncompiler_builtins 2024 vendor/dep/src/lib.rs core=0\napp 2024 cranos/main.rs core=0 compiler_builtins=1\n",
            inputs.as_slice(),
        ),
        (
            "v5",
            "core 2024 vendor/dep/src/lib.rs\ntarget:x86_64-cranos-none-elf\ncompiler_builtins 2024 vendor/dep/src/lib.rs core=0\napp 2024 cranos/main.rs core=0 compiler_builtins=1\n",
            inputs.as_slice(),
        ),
        (
            "v5",
            "target:x86_64-cranos-none-elf\ntarget:x86_64-cranos-none-elf\ncore 2024 vendor/dep/src/lib.rs\ncompiler_builtins 2024 vendor/dep/src/lib.rs core=0\napp 2024 cranos/main.rs core=0 compiler_builtins=1\n",
            inputs.as_slice(),
        ),
        ("v4", graph, &[]),
    ] {
        let (mut disk, pin) = versioned_with_files(version, bad_graph, extra);
        let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
        assert!(
            run(vol.load(&mut disk, [0xaa; 32])).is_err(),
            "accepted {version}: {bad_graph}"
        );
    }
}

#[test]
fn generated_inputs_verify_out_dir_isle_dir_and_explicit_digests_fail_closed() {
    let tables = b"pub const TABLES: [u8; 4] = [1, 2, 3, 4];\n";
    let consts = b"pub const VERSION: u32 = 173;\n";
    let isle = b"pub fn lower(x: u32) -> u32 { x + 1 }\n";
    let tables_hex = format!("{:x}", Sha256::digest(tables));
    let isle_hex = format!("{:x}", Sha256::digest(isle));

    let graph = format!(
        "dep 2024 vendor/dep/src/lib.rs\n\
         generated:vendor/dep/out/tables.rs {tables_hex}\n\
         codegen 2024 vendor/codegen/src/lib.rs dep=0\n\
         cargo:rustc-env=ISLE_DIR=/vendor/codegen/isle\n\
         generated:vendor/codegen/isle/rules.rs {isle_hex}\n\
         app 2024 cranos/main.rs codegen=1\n"
    );
    let base_files: Vec<(&str, &str, &[u8])> = vec![
        ("inputs/0", "644", b"vendor/dep/Cargo.toml\nvendor/dep/out/consts.rs\nvendor/dep/out/tables.rs\nvendor/dep/src/lib.rs\n"),
        ("inputs/1", "644", b"vendor/codegen/Cargo.toml\nvendor/codegen/isle/rules.rs\nvendor/codegen/src/lib.rs\n"),
        ("inputs/2", "644", b"cranos/main.rs\n"),
        ("vendor/codegen/Cargo.toml", "644", b"[package]\nname = \"codegen\"\n"),
        ("vendor/codegen/isle/rules.rs", "644", isle),
        ("vendor/codegen/src/lib.rs", "644", b"pub fn build() {}\n"),
        ("vendor/dep/Cargo.toml", "644", b"[package]\nname = \"dep\"\n"),
        ("vendor/dep/out/consts.rs", "644", consts),
        ("vendor/dep/out/tables.rs", "644", tables),
    ];

    let (mut disk, pin) = versioned_with_files("v5", &graph, &base_files);
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let loaded = run(vol.load(&mut disk, [0xaa; 32])).unwrap();

    // Cooperative cancellation during closure verification leaves the volume clean for retry.
    let mut polls = 0usize;
    let cancelled = drive(vol.verify_closure(&mut disk, &loaded.plan), || {
        polls += 1;
        if polls == 2 {
            Err(Err("cancelled"))
        } else {
            Ok(())
        }
    });
    assert_eq!(cancelled.unwrap_err(), "cancelled");

    let report = run(vol.verify_closure(&mut disk, &loaded.plan)).unwrap();
    assert_eq!(report.units, 3);
    assert_eq!(report.generated_files, 3);
    assert_eq!(
        report.generated_bytes,
        tables.len() + consts.len() + isle.len()
    );

    // Granting unit 0 and unit 1 exposes verified read-only generated inputs and exact env vars.
    let steps: Vec<_> = loaded.plan.invocations(NativeLayout::Standalone).collect();
    assert!(
        steps[0]
            .env
            .contains(&("OUT_DIR".into(), "/vendor/dep/out".into()))
    );
    assert!(
        steps[1]
            .env
            .contains(&("ISLE_DIR".into(), "/vendor/codegen/isle".into()))
    );
    let mut ws = run(vol.grant_unit(&mut disk, &loaded.plan, 0, loaded.workspace)).unwrap();
    assert_eq!(ws.get("vendor/dep/out/tables.rs"), Some(tables.as_slice()));
    assert_eq!(ws.get("vendor/dep/out/consts.rs"), Some(consts.as_slice()));
    assert_eq!(ws.insert("vendor/dep/out/tables.rs", vec![0]), Err(EACCES));
    ws.insert(&steps[0].output, vec![7; 32]).unwrap();
    ws = ws.seal_output(&steps[0].output).unwrap();
    assert!(ws.get("vendor/dep/out/tables.rs").is_none());

    // Corrupting a generated payload on disk fails verify_closure AND grant_unit immediately.
    let tables_off = disk
        .0
        .windows(tables.len())
        .position(|w| w == tables)
        .unwrap();
    disk.0[tables_off] ^= 0xff;
    assert_eq!(
        run(vol.verify_closure(&mut disk, &loaded.plan)).unwrap_err(),
        "invalid source object"
    );
    let fresh = run(vol.load(&mut disk, [0xaa; 32])).unwrap();
    assert_eq!(
        run(vol.grant_unit(&mut disk, &fresh.plan, 0, fresh.workspace)).unwrap_err(),
        "invalid source object"
    );
    disk.0[tables_off] ^= 0xff;

    // Missing one OUT_DIR generated file from inputs/0 fails closed.
    let mut missing_out = base_files.clone();
    missing_out[0].2 = b"vendor/dep/Cargo.toml\nvendor/dep/out/tables.rs\nvendor/dep/src/lib.rs\n";
    let (mut disk, pin) = versioned_with_files("v5", &graph, &missing_out);
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let loaded = run(vol.load(&mut disk, [0xaa; 32])).unwrap();
    assert_eq!(
        run(vol.verify_closure(&mut disk, &loaded.plan)).unwrap_err(),
        "missing verified generated input in unit selection"
    );
    assert_eq!(
        run(vol.grant_unit(&mut disk, &loaded.plan, 0, loaded.workspace)).unwrap_err(),
        "missing verified generated input in unit selection"
    );

    // Missing ISLE_DIR generated file from inputs/1 fails closed.
    let mut missing_isle = base_files.clone();
    missing_isle[1].2 = b"vendor/codegen/Cargo.toml\nvendor/codegen/src/lib.rs\n";
    let (mut disk, pin) = versioned_with_files("v5", &graph, &missing_isle);
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let loaded = run(vol.load(&mut disk, [0xaa; 32])).unwrap();
    assert_eq!(
        run(vol.verify_closure(&mut disk, &loaded.plan)).unwrap_err(),
        "missing verified generated input in unit selection"
    );

    // Executable (755) file inside OUT_DIR or ISLE_DIR fails Plan::parse.
    let mut exec_out = base_files.clone();
    exec_out.push(("vendor/dep/out/evil.elf", "755", b"\x7fELF"));
    let (mut disk, pin) = versioned_with_files("v5", &graph, &exec_out);
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    assert_eq!(
        run(vol.load(&mut disk, [0xaa; 32])).err(),
        Some("executable file in generated OUT_DIR")
    );

    let mut exec_isle = base_files.clone();
    exec_isle.push(("vendor/codegen/isle/evil.elf", "755", b"\x7fELF"));
    let (mut disk, pin) = versioned_with_files("v5", &graph, &exec_isle);
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    assert_eq!(
        run(vol.load(&mut disk, [0xaa; 32])).err(),
        Some("executable file in generated ISLE_DIR")
    );

    // Bad generated: directives (wrong SHA-256, uppercase hex, duplicate, before first unit, in v3).
    for (ver, bad_graph, files) in [
        (
            "v5",
            graph.replace(&tables_hex, &"0".repeat(64)),
            base_files.as_slice(),
        ),
        (
            "v5",
            graph.replace(&tables_hex, &tables_hex.to_ascii_uppercase()),
            base_files.as_slice(),
        ),
        (
            "v5",
            format!(
                "dep 2024 vendor/dep/src/lib.rs\ngenerated:vendor/dep/out/tables.rs {tables_hex}\ngenerated:vendor/dep/out/tables.rs {tables_hex}\napp 2024 cranos/main.rs dep=0\n"
            ),
            &base_files[..base_files.len()],
        ),
        (
            "v5",
            format!("generated:vendor/dep/out/tables.rs {tables_hex}\n{graph}"),
            base_files.as_slice(),
        ),
        (
            "v3",
            format!(
                "dep 2024 vendor/dep/src/lib.rs\ngenerated:vendor/dep/out/tables.rs {tables_hex}\napp 2024 cranos/main.rs dep=0\n"
            ),
            &[
                ("vendor/dep/Cargo.toml", "644", b"[package]\n".as_slice()),
                ("vendor/dep/out/tables.rs", "644", tables),
            ],
        ),
    ] {
        let (mut disk, pin) = versioned_with_files(ver, &bad_graph, files);
        let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
        assert!(
            run(vol.load(&mut disk, [0xaa; 32])).is_err(),
            "{ver}: {bad_graph}"
        );
    }
}

#[test]
fn ten_macro_crates_across_142_unit_graph_stay_within_32mib_live_budget_with_stage_reclamation() {
    // Models Issue #173's 142-unit cranos-user graph with 10 distinct proc-macro crates whose
    // aggregate on-disk size (40 MiB) exceeds the 32 MiB combined live worker limit, proving
    // stage-by-stage reclamation keeps every unit <= 32 MiB while all 10 macro crates execute.
    const UNITS: usize = 142;
    const WORKER_BYTES: usize = 4 << 20; // 4 MiB each -> 10 workers = 40 MiB total on disk
    let worker_names: Vec<String> = (0..10).map(|k| format!("macros/m{k}.elf")).collect();
    let worker_blobs: Vec<Vec<u8>> = (0..10)
        .map(|k| {
            let mut blob = vec![(k as u8).wrapping_add(1); WORKER_BYTES];
            blob[..4].copy_from_slice(b"\x7fELF");
            blob
        })
        .collect();

    let gen_payload = b"pub const GENERATED_TABLE: u32 = 42;\n";
    let gen_hex = format!("{:x}", Sha256::digest(gen_payload));

    let mut graph = String::new();
    let mut input_names = Vec::with_capacity(UNITS);
    let mut input_bodies: Vec<Vec<u8>> = Vec::with_capacity(UNITS);
    for i in 0..UNITS {
        input_names.push(format!("inputs/{i}"));
        if i == 0 {
            graph.push_str("u0 2024 vendor/dep/src/lib.rs\n");
            graph.push_str(&format!("generated:vendor/dep/out/gen.rs {gen_hex}\n"));
            // Public re-exported macro m8 (4 MiB) visible to downstream units.
            graph.push_str("proc-macro:m8 macros/m8.elf\n");
            input_bodies.push(
                b"vendor/dep/Cargo.toml\nvendor/dep/out/gen.rs\nvendor/dep/src/lib.rs\n".to_vec(),
            );
        } else if i == 1 {
            graph.push_str("u1 2024 cranos/lib.rs dep=0\n");
            // Second public re-exported macro m9 (4 MiB) -> 8 MiB transitive public baseline.
            graph.push_str("proc-macro:m9 macros/m9.elf\n");
            input_bodies.push(b"cranos/lib.rs\n".to_vec());
        } else if i == 10 {
            // Peak stage: 6 private proc-macros (m0..m5 = 24 MiB) + 2 public transitive (m8, m9 = 8 MiB)
            // = exactly 32 MiB == LIVE_MACRO_WORKERS_LIMIT!
            graph.push_str("u10 2024 cranos/lib.rs dep=9\n");
            for k in 0..6 {
                graph.push_str(&format!("proc-macro:priv:m{k} macros/m{k}.elf\n"));
            }
            input_bodies.push(b"cranos/lib.rs\n".to_vec());
        } else if i == 50 {
            // Later stage uses the remaining 2 private proc-macros (m6, m7 = 8 MiB) + 2 public (8 MiB)
            // = 16 MiB after m0..m5 were reclaimed at unit 10's seal_output!
            graph.push_str("u50 2024 cranos/lib.rs dep=49\n");
            graph.push_str("proc-macro:priv:m6 macros/m6.elf\n");
            graph.push_str("proc-macro:priv:m7 macros/m7.elf\n");
            input_bodies.push(b"cranos/lib.rs\n".to_vec());
        } else if i + 1 == UNITS {
            graph.push_str(&format!("cranos_user 2024 cranos/main.rs dep={}\n", i - 1));
            input_bodies.push(b"cranos/main.rs\n".to_vec());
        } else {
            graph.push_str(&format!("u{i} 2024 cranos/lib.rs dep={}\n", i - 1));
            input_bodies.push(b"cranos/lib.rs\n".to_vec());
        }
    }

    let mut extra: Vec<(&str, &str, &[u8])> = vec![
        (
            "vendor/dep/Cargo.toml",
            "644",
            b"[package]\nname = \"dep\"\n",
        ),
        ("vendor/dep/out/gen.rs", "644", gen_payload),
    ];
    for i in 0..UNITS {
        extra.push((input_names[i].as_str(), "644", input_bodies[i].as_slice()));
    }
    for k in 0..10 {
        extra.push((worker_names[k].as_str(), "755", worker_blobs[k].as_slice()));
    }

    let (mut disk, pin) = versioned_with_files("v5", &graph, &extra);
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let loaded = run(vol.load(&mut disk, [0xaa; 32])).unwrap();

    // Pre-flight closure verification proves all 142 units, generated inputs, and all 10 macro
    // crates fit cleanly within the 32 MiB live combined worker limit despite 40 MiB on disk.
    let report = run(vol.verify_closure(&mut disk, &loaded.plan)).unwrap();
    assert_eq!(report.units, UNITS);
    assert_eq!(report.generated_files, 1);
    assert_eq!(report.generated_bytes, gen_payload.len());
    assert_eq!(report.distinct_macro_workers, 10);
    assert_eq!(report.total_macro_worker_bytes, 10 * WORKER_BYTES);
    assert_eq!(report.peak_live_macro_workers, 8);
    assert_eq!(report.peak_live_macro_bytes, LIVE_MACRO_WORKERS_LIMIT);
    assert_eq!(report.live_macro_budget_bytes, LIVE_MACRO_WORKERS_LIMIT);

    // Private proc-macros stay local to their stage and never leak into downstream units.
    assert_eq!(loaded.plan.unit_inline_workers(10).len(), 8);
    assert_eq!(loaded.plan.unit_inline_workers(11).len(), 2);
    assert_eq!(loaded.plan.unit_inline_workers(50).len(), 4);
    assert_eq!(loaded.plan.unit_inline_workers(UNITS - 1).len(), 2);

    // Simulate all 142 compilation stages with sysroot mount, archive accumulation,
    // stage-by-stage macro reclamation, and final link pruning.
    let mut sysroot = Workspace::default();
    sysroot
        .insert_input(
            "lib/rustlib/x86_64-unknown-cranos/lib/libcore-01.rlib",
            vec![1; 16 * 1024],
        )
        .unwrap();
    sysroot
        .insert_input(
            "lib/rustlib/x86_64-unknown-cranos/lib/libstd-01.rmeta",
            vec![2; 32 * 1024],
        )
        .unwrap();
    let mut ws = loaded.workspace;
    ws.raise_limits(2048, 256 << 20);
    ws = ws.mount_inputs(sysroot).unwrap();
    let initial_writable_budget = ws.writable_budget_bytes();
    assert_eq!(initial_writable_budget, 256 << 20);

    let mut tracker = StageBudgetTracker::new(
        true,
        loaded.plan.live_macro_worker_limit(),
        initial_writable_budget,
        64 << 20,
    );
    let steps: Vec<_> = loaded.plan.invocations(NativeLayout::Standalone).collect();
    assert_eq!(steps.len(), UNITS);

    for (i, step) in steps.iter().enumerate() {
        ws = run(vol.grant_unit(&mut disk, &loaded.plan, i, ws)).unwrap();
        tracker.begin_stage(&ws).unwrap();
        let active_macro_bytes = ws.usage().macro_worker_bytes;
        assert!(active_macro_bytes <= LIVE_MACRO_WORKERS_LIMIT);
        if i == 10 {
            assert_eq!(active_macro_bytes, LIVE_MACRO_WORKERS_LIMIT);
        } else if i == 50 {
            assert_eq!(active_macro_bytes, 4 * WORKER_BYTES);
        } else if i == UNITS - 1 {
            assert_eq!(active_macro_bytes, 2 * WORKER_BYTES);
        }
        // Emit deterministic intermediate .rlib (or final staticlib tmp/libapp.a at root).
        let archive_size = if i + 1 == UNITS { 64 * 1024 } else { 4096 };
        ws.insert(&step.output, vec![0xaa; archive_size]).unwrap();
        ws = ws.seal_output(&step.output).unwrap();
        assert_eq!(
            ws.usage().macro_worker_bytes,
            0,
            "stage {i} must reclaim all live macro workers on seal"
        );
        tracker.finish_stage(&ws).unwrap();
    }

    let before_prune = tracker.summary();
    assert_eq!(before_prune.stages_completed, UNITS);
    assert_eq!(before_prune.sealed_archives, UNITS);
    assert_eq!(before_prune.peak_live_macro_bytes, LIVE_MACRO_WORKERS_LIMIT);
    assert!(before_prune.reclaimed_macro_bytes > 10 * WORKER_BYTES);
    let expected_peak_archives = (UNITS - 1) * 4096 + 64 * 1024;
    assert_eq!(before_prune.peak_archive_bytes, expected_peak_archives);

    // Link-time pruning reclaims all 141 intermediate .rlib archives + unused sysroot .rmeta
    // while keeping the writable budget invariant (no mounted capacity leak).
    let reclaimed = ws.prune_for_link(&[
        "tmp/libapp.a",
        "lib/rustlib/x86_64-unknown-cranos/lib/libcore-01.rlib",
    ]);
    assert_eq!(reclaimed, (UNITS - 1) * 4096 + 32 * 1024);
    assert_eq!(ws.writable_budget_bytes(), initial_writable_budget);
    assert_eq!(ws.usage().archive_files, 1);
    assert_eq!(ws.usage().archive_bytes, 64 * 1024);
    tracker.record_link_prune(&ws);
    tracker.check_link_output(512 * 1024).unwrap();
    let final_summary = tracker.summary();
    assert_eq!(final_summary.reclaimed_archive_bytes, (UNITS - 1) * 4096);
    assert_eq!(final_summary.live_archive_bytes, 64 * 1024);
    assert_eq!(final_summary.link_output_bytes, 512 * 1024);

    // Overflow check: pushing unit 10 to 7 private + 2 public = 36 MiB (> 32 MiB) MUST fail closed!
    let overflow_graph = graph.replace(
        "proc-macro:priv:m5 macros/m5.elf\n",
        "proc-macro:priv:m5 macros/m5.elf\nproc-macro:priv:m6 macros/m6.elf\n",
    );
    let (mut bad_disk, bad_pin) = versioned_with_files("v5", &overflow_graph, &extra);
    let bad_vol = run(Volume::open(&mut bad_disk, bad_pin)).unwrap().unwrap();
    let bad_loaded = run(bad_vol.load(&mut bad_disk, [0xaa; 32])).unwrap();
    assert_eq!(
        run(bad_vol.verify_closure(&mut bad_disk, &bad_loaded.plan)).unwrap_err(),
        "frozen unit macro workers exceed budget"
    );
    let mut bad_ws = bad_loaded.workspace;
    bad_ws.raise_limits(2048, 256 << 20);
    assert_eq!(
        run(bad_vol.grant_unit(&mut bad_disk, &bad_loaded.plan, 10, bad_ws)).unwrap_err(),
        "frozen unit macro workers exceed budget"
    );
}

#[test]
fn stage_budget_tracker_enforces_archive_macro_and_link_caps_fail_closed() {
    let mut ws = Workspace::new(32, 64 * 1024);
    ws.insert_input("macros/a.elf", vec![1; 16 * 1024]).unwrap();
    // Macro limit exceeded at begin_stage fails closed.
    let mut tight_macro = StageBudgetTracker::new(true, 8 * 1024, 64 * 1024, 32 * 1024);
    assert_eq!(
        tight_macro.begin_stage(&ws).unwrap_err(),
        "live macro workers exceed budget"
    );

    // Unreclaimed macro worker on scoped finish_stage fails closed.
    let mut scoped = StageBudgetTracker::new(true, 32 * 1024, 64 * 1024, 32 * 1024);
    scoped.begin_stage(&ws).unwrap();
    assert_eq!(
        scoped.finish_stage(&ws).unwrap_err(),
        "macro workers were not reclaimed at stage boundary"
    );

    // Archive budget overflow on finish_stage fails closed.
    let mut archive_ws = Workspace::new(32, 64 * 1024);
    archive_ws
        .insert("tmp/libbig-0.rlib", vec![9; 20 * 1024])
        .unwrap();
    archive_ws = archive_ws.seal_output("tmp/libbig-0.rlib").unwrap();
    let mut tight_archive = StageBudgetTracker::new(true, 32 * 1024, 16 * 1024, 32 * 1024);
    assert_eq!(
        tight_archive.finish_stage(&archive_ws).unwrap_err(),
        "intermediate archives exceed budget"
    );

    // Empty or oversized final linked ELF fails closed.
    assert_eq!(
        tight_archive.check_link_output(0).unwrap_err(),
        "linked ELF output exceeds budget"
    );
    assert_eq!(
        tight_archive.check_link_output(32 * 1024 + 1).unwrap_err(),
        "linked ELF output exceeds budget"
    );
}
