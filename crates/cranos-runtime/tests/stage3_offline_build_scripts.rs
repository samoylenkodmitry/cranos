// Integration tests for Stage 3 offline content-addressed source store,
// sandboxed Ring-3 build-script scheduling (`build-script:elf` & `build-script:src`),
// directive validation & fail-closed denials, `/out` output harvesting, per-unit
// workspace isolation, and combined 32 MiB proc-macro worker budgeting.

#![forbid(unsafe_code)]

use cranos_runtime::{
    builder::NativeLayout,
    checkpoint, drive,
    source_store::frozen::{
        BuildScriptKind, LIVE_MACRO_WORKERS_LIMIT, MAX_BUILD_SCRIPT_STDOUT, Plan,
        StageBudgetTracker, Volume, harvest_build_script_outputs, parse_build_script_stdout,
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

fn run<T>(future: impl Future<Output = T>) -> T {
    drive(future, || Ok(()))
}

fn build_v5_volume(graph: &str, extra: &[(&str, &str, &[u8])]) -> (Disk, Id) {
    let plan = format!("v5 {} {}\n{graph}", "aa".repeat(32), "bb".repeat(32));
    let mut entries: Vec<(&str, &str, &[u8])> = vec![
        ("cranos/Cargo.lock", "644", b"version = 4\n"),
        ("cranos/main.rs", "644", b"fn main() {}\n"),
        ("plan", "644", plan.as_bytes()),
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

#[test]
fn v5_build_script_elf_and_src_closure_isolation_and_harvest_work_end_to_end() {
    let expected_stdout = concat!(
        "cargo::rerun-if-changed=src/lib.rs\n",
        "cargo:rerun-if-env-changed=TARGET\n",
        "cargo:rustc-check-cfg=cfg(stage3_fast, stage3_alt)\n",
        "cargo:rustc-cfg=stage3_fast\n",
        "cargo:rustc-env=CFG_STAGE3_REV=432\n",
    );
    let expected_sha: Id = Sha256::digest(expected_stdout.as_bytes()).into();
    let expected_hex: String = expected_sha.iter().map(|b| format!("{b:02x}")).collect();

    let script_elf = [b"\x7fELF".as_slice(), &[0xAAu8; 252]].concat();
    let macro_elf = [b"\x7fELF".as_slice(), &[0xBBu8; 252]].concat();
    let graph = format!(
        "dep 2024 vendor/dep/src/lib.rs +stage3-demo\n\
         build-script:elf scripts/dep_bs.elf {expected_hex}\n\
         proc-macro:priv:demo_pm macros/demo_pm.elf\n\
         app 2024 cranos/main.rs dep=0\n\
         build-script:src 2024 cranos/build.rs\n"
    );

    let (mut disk, pin) = build_v5_volume(
        &graph,
        &[
            ("cranos/Cargo.toml", "644", b"[package]\nname=\"app\"\n"),
            ("cranos/build.rs", "644", b"fn main() {}\n"),
            (
                "inputs/0",
                "644",
                b"vendor/dep/Cargo.toml\nvendor/dep/src/lib.rs\n",
            ),
            (
                "inputs/1",
                "644",
                b"cranos/Cargo.toml\ncranos/build.rs\ncranos/main.rs\n",
            ),
            ("macros/demo_pm.elf", "755", &macro_elf),
            ("scripts/dep_bs.elf", "755", &script_elf),
            ("vendor/dep/Cargo.toml", "644", b"[package]\nname=\"dep\"\n"),
            (
                "vendor/dep/src/lib.rs",
                "644",
                b"pub fn dep() -> u32 { 42 }\n",
            ),
        ],
    );

    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let loaded = run(vol.load(&mut disk, [0xaa; 32])).unwrap();
    let report = run(vol.verify_closure(&mut disk, &loaded.plan)).unwrap();
    assert_eq!(report.units, 2);
    assert_eq!(report.build_scripts, 2);
    assert_eq!(report.build_script_elf_bytes, script_elf.len());
    assert_eq!(report.distinct_macro_workers, 1);
    assert_eq!(report.peak_live_macro_bytes, macro_elf.len());
    assert_eq!(report.live_macro_budget_bytes, LIVE_MACRO_WORKERS_LIMIT);

    // Verify build-script specs and on-demand loading.
    let bs0 = loaded
        .plan
        .unit_build_script(0)
        .expect("unit 0 build script");
    assert_eq!(bs0.kind, BuildScriptKind::Elf("scripts/dep_bs.elf".into()));
    assert_eq!(bs0.expected_stdout_sha256, Some(expected_sha));
    assert_eq!(
        run(vol.load_build_script(&mut disk, "scripts/dep_bs.elf")).unwrap(),
        script_elf
    );
    let bs1 = loaded
        .plan
        .unit_build_script(1)
        .expect("unit 1 build script");
    assert_eq!(
        bs1.kind,
        BuildScriptKind::Source {
            edition: "2024".into(),
            path: "cranos/build.rs".into(),
        }
    );

    // Verify build script workspace strictly isolates unit 0 from unit 1's files & macro workers.
    let mut script_ws = run(vol.grant_build_script_workspace(&mut disk, &loaded.plan, 0)).unwrap();
    assert!(script_ws.get("vendor/dep/src/lib.rs").is_some());
    assert!(script_ws.get("cranos/main.rs").is_none());
    assert!(script_ws.get("cranos/build.rs").is_none());
    assert!(script_ws.get("macros/demo_pm.elf").is_none());
    assert!(script_ws.get("scripts/dep_bs.elf").is_none());
    assert_eq!(
        script_ws.insert("vendor/dep/src/lib.rs", vec![0]),
        Err(EACCES),
        "frozen package inputs must remain read-only inside build script sandbox"
    );

    // Verify deterministic sandbox env includes unit features and excludes ambient env.
    let env0 = loaded.plan.build_script_env(0, "/out").unwrap();
    assert!(env0.contains(&("OUT_DIR".into(), "/out".into())));
    assert!(env0.contains(&("CARGO_MANIFEST_DIR".into(), "/vendor/dep".into())));
    assert!(env0.contains(&("CARGO_PKG_NAME".into(), "dep".into())));
    assert!(env0.contains(&("CARGO_FEATURE_STAGE3_DEMO".into(), "1".into())));
    assert!(!env0.iter().any(|(k, _)| k == "RUSTC_BOOTSTRAP"));

    // Verify native build.rs compile invocation for unit 1.
    let bs1_compile = loaded.plan.build_script_compile_invocation(1).unwrap();
    assert!(
        bs1_compile
            .args
            .contains(&"--crate-name=build_script_build".into())
    );
    assert!(bs1_compile.args.contains(&"/cranos/build.rs".into()));

    // Simulate sandboxed build script writing generated files under /out and emitting directives.
    script_ws
        .insert(
            "out/table.rs",
            b"pub const STAGE3_MAGIC: u64 = 0x5354_4733;\n".to_vec(),
        )
        .unwrap();
    script_ws
        .insert(
            "out/shaders/pass.wgsl",
            b"@fragment fn main() {}\n".to_vec(),
        )
        .unwrap();

    let delta = parse_build_script_stdout(
        expected_stdout.as_bytes(),
        Some(expected_sha),
        loaded.plan.unit_manifest_dir(0).unwrap(),
        vol.index(),
        true,
    )
    .unwrap();
    assert_eq!(delta.directives_applied, 5);
    assert!(delta.flags.contains(&"--cfg=stage3_fast".into()));
    assert!(
        delta
            .flags
            .contains(&"--check-cfg=cfg(stage3_fast, stage3_alt)".into())
    );
    assert!(delta.env.contains(&("CFG_STAGE3_REV".into(), "432".into())));

    // Grant unit 0 into compiler workspace, harvest /out/* as scoped read-only inputs, and verify
    // seal_output reclaims both inputs/0, demo_pm.elf, and harvested OUT_DIR files before unit 1!
    let mut comp_ws =
        run(vol.grant_unit(&mut disk, &loaded.plan, 0, Workspace::default())).unwrap();
    let out_dir0 = loaded.plan.unit_out_dir_path(0).unwrap();
    assert_eq!(out_dir0, "/vendor/dep/out");
    let harvested = harvest_build_script_outputs(
        &script_ws,
        out_dir0.trim_start_matches('/'),
        Some(&mut comp_ws),
    )
    .unwrap();
    assert_eq!(harvested.len(), 2);
    assert!(comp_ws.get("vendor/dep/out/table.rs").is_some());
    assert!(comp_ws.get("vendor/dep/out/shaders/pass.wgsl").is_some());
    assert_eq!(
        comp_ws.insert("vendor/dep/out/table.rs", vec![0]),
        Err(EACCES),
        "harvested generated files must be read-only during crate compile"
    );

    // Apply delta ONLY to unit 0's invocation; unit 1 stays clean.
    let mut invs: Vec<_> = loaded.plan.invocations(NativeLayout::Standalone).collect();
    Plan::apply_build_script_delta_to_invocation(&mut invs[0], &delta, Some(&out_dir0)).unwrap();
    assert!(invs[0].args.contains(&"--cfg=stage3_fast".into()));
    assert!(
        invs[0]
            .env
            .contains(&("OUT_DIR".into(), "/vendor/dep/out".into()))
    );
    assert!(!invs[1].args.contains(&"--cfg=stage3_fast".into()));
    assert!(!invs[1].env.iter().any(|(k, _)| k == "CFG_STAGE3_REV"));

    // Verify StageBudgetTracker enforces live macro limit and stage-boundary reclamation.
    let mut tracker = StageBudgetTracker::new(
        true,
        loaded.plan.live_macro_worker_limit(),
        comp_ws.writable_budget_bytes(),
        16 << 20,
    );
    tracker.begin_stage(&comp_ws).unwrap();
    comp_ws.insert(&invs[0].output, vec![0x77; 1024]).unwrap();
    let sealed_ws = comp_ws.seal_output(&invs[0].output).unwrap();
    tracker.finish_stage(&sealed_ws).unwrap();
    assert!(sealed_ws.get("vendor/dep/out/table.rs").is_none());
    assert!(sealed_ws.get("macros/demo_pm.elf").is_none());
    assert!(sealed_ws.get(&invs[0].output).is_some());
}

#[test]
fn build_script_parser_and_plan_fail_closed_on_forged_directives_and_invalid_volumes() {
    let script_elf = [b"\x7fELF".as_slice(), &[0x11u8; 64]].concat();
    let graph = "app 2024 cranos/main.rs\nbuild-script:elf scripts/ok.elf\n";
    let (mut disk, pin) = build_v5_volume(
        graph,
        &[
            ("cranos/Cargo.toml", "644", b"[package]\nname=\"app\"\n"),
            ("inputs/0", "644", b"cranos/Cargo.toml\ncranos/main.rs\n"),
            ("scripts/ok.elf", "755", &script_elf),
        ],
    );
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let idx = vol.index();

    // Reject forged directives, linker args, RUSTC_BOOTSTRAP, forbidden cfgs, traversal, and digest mismatch.
    for bad_stdout in [
        b"cargo:rustc-link-arg=-Wl,--evil\n".as_slice(),
        b"cargo:rustc-link-lib=dylib=evil\n",
        b"cargo:rustc-env=RUSTC_BOOTSTRAP=1\n",
        b"cargo:rustc-env=LD_PRELOAD=/evil.so\n",
        b"cargo:rustc-cfg=feature=\"all\"\n",
        b"cargo:rustc-cfg=test\n",
        b"cargo:rustc-cfg=proc_macro\n",
        b"cargo:rerun-if-changed=../Cargo.lock\n",
        b"cargo:rerun-if-changed=nonexistent.rs\n",
        b"arbitrary non-cargo stdout\n",
        b"cargo:rustc-cfg=missing_newline",
        b"cargo:rustc-cfg=dup\ncargo:rustc-cfg=dup\n",
        b"cargo:rustc-cfg=a\n\ncargo:rustc-cfg=b\n",
    ] {
        assert!(
            parse_build_script_stdout(bad_stdout, None, "/cranos", idx, true).is_err(),
            "expected fail-closed rejection for {:?}",
            core::str::from_utf8(bad_stdout)
        );
    }

    // Reject SHA-256 digest mismatch and oversized stdout (> 32 KiB).
    assert!(
        parse_build_script_stdout(
            b"cargo:rustc-cfg=valid_flag\n",
            Some([0xFF; 32]),
            "/cranos",
            idx,
            true
        )
        .is_err()
    );
    let huge = vec![b'x'; MAX_BUILD_SCRIPT_STDOUT + 1];
    assert!(parse_build_script_stdout(&huge, None, "/cranos", idx, true).is_err());

    // Reject unreferenced scripts/*.elf in CRANSRC1 volume.
    let (mut unref_disk, unref_pin) = build_v5_volume(
        "app 2024 cranos/main.rs\n",
        &[
            ("inputs/0", "644", b"cranos/main.rs\n"),
            ("scripts/stray.elf", "755", &script_elf),
        ],
    );
    let unref_vol = run(Volume::open(&mut unref_disk, unref_pin))
        .unwrap()
        .unwrap();
    assert_eq!(
        run(unref_vol.load(&mut unref_disk, [0xaa; 32])).err(),
        Some("unreferenced frozen build script")
    );

    // Reject build-script:src omitted from unit inputs/0.
    let (mut omit_disk, omit_pin) = build_v5_volume(
        "app 2024 cranos/main.rs\nbuild-script:src 2024 cranos/build.rs\n",
        &[
            ("cranos/build.rs", "644", b"fn main() {}\n"),
            ("inputs/0", "644", b"cranos/main.rs\n"),
        ],
    );
    let omit_vol = run(Volume::open(&mut omit_disk, omit_pin))
        .unwrap()
        .unwrap();
    let omit_loaded = run(omit_vol.load(&mut omit_disk, [0xaa; 32])).unwrap();
    assert_eq!(
        run(omit_vol.verify_closure(&mut omit_disk, &omit_loaded.plan)).err(),
        Some("missing frozen build script source in unit selection")
    );
}
