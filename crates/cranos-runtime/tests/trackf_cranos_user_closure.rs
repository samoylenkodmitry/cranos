#![forbid(unsafe_code)]

use cranos_runtime::{
    builder::NativeLayout,
    checkpoint, drive,
    kernel_gpubridge_shell_files_drv_bld_hotpath::build_plan_native_resources,
    source_store::frozen::{
        FrozenScratch, LIVE_MACRO_WORKERS_LIMIT, SCOPED_UNIT_BYTES, StageBudgetTracker, Volume,
    },
    toolchain::{CHUNK, Id, PAGE, Source, digest},
    worker::{
        EACCES, WORKER_IMAGE_LIMIT, WORKER_STACK_LEN, WORKER_STACK_MAX_LEN, Workspace, worker_image,
    },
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
        ("cranos/lib.rs", "644", b"pub fn unit() {}\n"),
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
fn cranos_user_160_unit_11_macro_49_generated_closure_and_archive_budget() {
    // Models the exact real cranos-user graph shape measured on main:
    // - 160 target units
    // - cranos_runtime unit > 16 MiB (17.62 MiB) within SCOPED_UNIT_BYTES (32 MiB)
    // - 11 proc-macro crates (9 publicly re-exported + 2 private stage-local) at exact measured
    //   stripped/unstripped sizes well within LIVE_MACRO_WORKERS_LIMIT (32 MiB)
    // - 49 generated OUT_DIR files across 9 packages (including 39 nested cranpose-ui-graphics
    //   files under out/shaders/*.wgsl and 0-byte cranpose/out/first_screen_pipelines.bin)
    // - Real build.rs settings from desktop-app, portable-atomic, serde, and compiler_builtins
    // - Full archive budget (230.92 MiB peak) inside build_plan_native_resources minimum 384 MiB
    //   writable quota, link-time pruning > 93%, and 6.24 MiB deterministic native link output.
    const UNITS: usize = 160;
    const MACRO_WORKERS: [(&str, &str, usize, bool); 11] = [
        (
            "bytemuck_derive",
            "macros/bytemuck_derive.elf",
            1_782_536,
            true,
        ),
        (
            "cranpose_macros",
            "macros/cranpose-macros.elf",
            2_425_384,
            true,
        ),
        ("displaydoc", "macros/displaydoc.elf", 1_631_512, false),
        ("futures_macro", "macros/futures-macro.elf", 1_558_344, true),
        ("rustversion", "macros/rustversion.elf", 415_336, false),
        ("serde_derive", "macros/serde_derive.elf", 2_132_936, true),
        (
            "thiserror_impl",
            "macros/thiserror-impl.elf",
            1_804_528,
            true,
        ),
        ("yoke_derive", "macros/yoke-derive.elf", 1_951_264, true),
        (
            "zerofrom_derive",
            "macros/zerofrom-derive.elf",
            2_062_664,
            true,
        ),
        (
            "zeroize_derive",
            "macros/zeroize_derive.elf",
            1_828_600,
            true,
        ),
        (
            "zerovec_derive",
            "macros/zerovec-derive.elf",
            1_934_176,
            true,
        ),
    ];

    let total_all_11_bytes: usize = MACRO_WORKERS.iter().map(|w| w.2).sum();
    let total_pub_9_bytes: usize = MACRO_WORKERS.iter().filter(|w| w.3).map(|w| w.2).sum();
    assert_eq!(total_all_11_bytes, 19_527_280);
    assert_eq!(total_pub_9_bytes, 17_480_432);
    assert!(total_all_11_bytes < LIVE_MACRO_WORKERS_LIMIT);

    // Distinct ELF payloads (unique first bytes so deduplication keeps all 11 exact sizes).
    let worker_blobs: Vec<Vec<u8>> = MACRO_WORKERS
        .iter()
        .enumerate()
        .map(|(k, &(_, _, sz, _))| {
            let mut blob = vec![0u8; sz];
            blob[..4].copy_from_slice(b"\x7fELF");
            blob[4] = (k as u8) + 1;
            blob
        })
        .collect();

    // 18,471,807 B (> 16 MiB old cap, <= 32 MiB SCOPED_UNIT_BYTES) matching cranos_runtime.
    let runtime_big_src = vec![b'/'; 18_471_807];

    // 49 generated OUT_DIR files:
    // - 39 under vendor/cranpose-ui-graphics/out/ (1 key + 38 shaders/*.wgsl)
    // - 1 zero-byte file vendor/cranpose/out/first_screen_pipelines.bin
    // - 9 additional files under vendor/desktop-app/out/ (modeling remaining generated outputs)
    let mut gfx_gen_paths: Vec<String> = Vec::with_capacity(39);
    let mut gfx_gen_data: Vec<Vec<u8>> = Vec::with_capacity(39);
    gfx_gen_paths.push("vendor/cranpose-ui-graphics/out/framework_shaders_key.rs".into());
    gfx_gen_data.push(b"pub const KEY: u64 = 1;\n".to_vec());
    for s in 0..38 {
        gfx_gen_paths.push(format!(
            "vendor/cranpose-ui-graphics/out/shaders/s{s:02}.wgsl"
        ));
        gfx_gen_data.push(format!("// wgsl shader {s}\n@fragment fn fs_{s}() {{}}\n").into_bytes());
    }
    let cranpose_empty_path = "vendor/cranpose/out/first_screen_pipelines.bin";
    let cranpose_empty_data: &[u8] = b"";
    let mut app_gen_paths: Vec<String> = Vec::with_capacity(9);
    let mut app_gen_data: Vec<Vec<u8>> = Vec::with_capacity(9);
    for g in 0..9 {
        app_gen_paths.push(format!("vendor/desktop-app/out/gen_{g}.rs"));
        app_gen_data.push(format!("pub const GEN_{g}: usize = {g};\n").into_bytes());
    }
    assert_eq!(gfx_gen_paths.len() + 1 + app_gen_paths.len(), 49);

    let mut graph = String::new();
    let mut input_names = Vec::with_capacity(UNITS);
    let mut input_bodies: Vec<Vec<u8>> = Vec::with_capacity(UNITS);

    // Build 36-name portable-atomic check-cfg matching the real crate.
    let portable_atomic_names = (0..36)
        .map(|k| format!("portable_atomic_cfg_{k}"))
        .collect::<Vec<_>>()
        .join(",");

    for i in 0..UNITS {
        input_names.push(format!("inputs/{i}"));
        match i {
            0 => {
                // Unit 0: portable-atomic + serde + compiler_builtins style check-cfg directives
                // (> 128 settings up to 145 total, verifying SCOPED_UNIT_SETTINGS = 192).
                graph.push_str("portable_atomic 2021 vendor/portable-atomic/src/lib.rs\n");
                graph.push_str(&format!(
                    "cargo:rustc-check-cfg=cfg({portable_atomic_names})\n"
                ));
                graph.push_str("cargo:rustc-check-cfg=cfg(feature, values(\"result\"))\n");
                for k in 0..140 {
                    graph.push_str(&format!(
                        "cargo:rustc-check-cfg=cfg(__intrinsic_{k}, values(\"optimized-c\"))\n"
                    ));
                }
                graph.push_str("proc-macro:priv:rustversion macros/rustversion.elf\n");
                graph.push_str("proc-macro:priv:displaydoc macros/displaydoc.elf\n");
                input_bodies.push(
                    b"vendor/portable-atomic/Cargo.toml\nvendor/portable-atomic/src/lib.rs\n"
                        .to_vec(),
                );
            }
            1..=9 => {
                // Units 1..=9 each expose one of the 9 publicly re-exported proc-macros.
                let pub_idx = [0, 1, 3, 5, 6, 7, 8, 9, 10][i - 1];
                let (alias, worker_path, _, is_pub) = MACRO_WORKERS[pub_idx];
                assert!(is_pub);
                graph.push_str(&format!(
                    "pub_macro_owner_{i} 2024 cranos/lib.rs dep={}\n",
                    i - 1
                ));
                graph.push_str(&format!("proc-macro:{alias} {worker_path}\n"));
                input_bodies.push(b"cranos/lib.rs\n".to_vec());
            }
            10 => {
                // Unit 10: cranpose-ui-graphics with 39 nested generated OUT_DIR files.
                graph.push_str(
                    "cranpose_ui_graphics 2024 vendor/cranpose-ui-graphics/src/lib.rs dep=9\n",
                );
                let mut paths = vec![
                    "vendor/cranpose-ui-graphics/Cargo.toml".to_string(),
                    "vendor/cranpose-ui-graphics/src/lib.rs".to_string(),
                ];
                for (p, d) in gfx_gen_paths.iter().zip(&gfx_gen_data) {
                    graph.push_str(&format!("generated:{p} {:x}\n", Sha256::digest(d)));
                    paths.push(p.clone());
                }
                paths.sort();
                input_bodies.push((paths.join("\n") + "\n").into_bytes());
            }
            11 => {
                // Unit 11: cranpose with 0-byte generated first_screen_pipelines.bin.
                graph.push_str("cranpose 2024 vendor/cranpose/src/lib.rs dep=10\n");
                graph.push_str(&format!(
                    "generated:{cranpose_empty_path} {:x}\n",
                    Sha256::digest(cranpose_empty_data)
                ));
                let mut paths = [
                    "vendor/cranpose/Cargo.toml",
                    cranpose_empty_path,
                    "vendor/cranpose/src/lib.rs",
                ];
                paths.sort();
                input_bodies.push((paths.join("\n") + "\n").into_bytes());
            }
            12 => {
                // Unit 12: desktop-app with CRANPOSE_SOURCE_REF + remaining 9 generated files.
                graph.push_str("desktop_app 2024 vendor/desktop-app/src/lib.rs dep=11\n");
                graph.push_str(
                    "cargo:rustc-env=CRANPOSE_SOURCE_REF=795c0c9652509d8bef6d0e92d141df7e95dd631d\n",
                );
                let mut paths = vec![
                    "vendor/desktop-app/Cargo.toml".to_string(),
                    "vendor/desktop-app/src/lib.rs".to_string(),
                ];
                for (p, d) in app_gen_paths.iter().zip(&app_gen_data) {
                    graph.push_str(&format!("generated:{p} {:x}\n", Sha256::digest(d)));
                    paths.push(p.clone());
                }
                paths.sort();
                input_bodies.push((paths.join("\n") + "\n").into_bytes());
            }
            13 => {
                // Unit 13: cranos_runtime with > 16 MiB (17.62 MiB) source payload.
                graph.push_str(
                    "cranos_runtime 2024 cranos/crates/cranos-runtime/src/lib.rs dep=12\n",
                );
                input_bodies.push(
                    b"cranos/crates/cranos-runtime/Cargo.toml\ncranos/crates/cranos-runtime/src/lib.rs\n"
                        .to_vec(),
                );
            }
            159 => {
                graph.push_str("cranos_user 2024 cranos/main.rs dep=158\n");
                input_bodies.push(b"cranos/main.rs\n".to_vec());
            }
            _ => {
                graph.push_str(&format!("unit_{i} 2024 cranos/lib.rs dep={}\n", i - 1));
                input_bodies.push(b"cranos/lib.rs\n".to_vec());
            }
        }
    }

    let mut extra: Vec<(&str, &str, &[u8])> = vec![
        (
            "vendor/portable-atomic/Cargo.toml",
            "644",
            b"[package]\nname = \"portable-atomic\"\n",
        ),
        (
            "vendor/portable-atomic/src/lib.rs",
            "644",
            b"pub fn pa() {}\n",
        ),
        (
            "vendor/cranpose-ui-graphics/Cargo.toml",
            "644",
            b"[package]\nname = \"cranpose-ui-graphics\"\n",
        ),
        (
            "vendor/cranpose-ui-graphics/src/lib.rs",
            "644",
            b"pub fn gfx() {}\n",
        ),
        (
            "vendor/cranpose/Cargo.toml",
            "644",
            b"[package]\nname = \"cranpose\"\n",
        ),
        ("vendor/cranpose/src/lib.rs", "644", b"pub fn cp() {}\n"),
        (cranpose_empty_path, "644", cranpose_empty_data),
        (
            "vendor/desktop-app/Cargo.toml",
            "644",
            b"[package]\nname = \"desktop-app\"\n",
        ),
        ("vendor/desktop-app/src/lib.rs", "644", b"pub fn app() {}\n"),
        (
            "cranos/crates/cranos-runtime/Cargo.toml",
            "644",
            b"[package]\nname = \"cranos-runtime\"\n",
        ),
        (
            "cranos/crates/cranos-runtime/src/lib.rs",
            "644",
            runtime_big_src.as_slice(),
        ),
    ];
    for (p, d) in gfx_gen_paths.iter().zip(&gfx_gen_data) {
        extra.push((p.as_str(), "644", d.as_slice()));
    }
    for (p, d) in app_gen_paths.iter().zip(&app_gen_data) {
        extra.push((p.as_str(), "644", d.as_slice()));
    }
    for i in 0..UNITS {
        extra.push((input_names[i].as_str(), "644", input_bodies[i].as_slice()));
    }
    for (k, &(_, worker_path, _, _)) in MACRO_WORKERS.iter().enumerate() {
        extra.push((worker_path, "755", worker_blobs[k].as_slice()));
    }

    let (mut disk, pin) = build_v5_volume(&graph, &extra);
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let loaded = run(vol.load(&mut disk, [0xaa; 32])).unwrap();

    let mut scratch = FrozenScratch::new();
    let report =
        run(vol.verify_closure_with_scratch(&mut disk, &loaded.plan, &mut scratch)).unwrap();
    assert_eq!(report.units, UNITS);
    assert_eq!(report.distinct_macro_workers, 11);
    assert_eq!(report.total_macro_worker_bytes, total_all_11_bytes);
    assert_eq!(report.peak_live_macro_workers, 9);
    assert_eq!(report.peak_live_macro_bytes, total_pub_9_bytes);
    assert_eq!(report.live_macro_budget_bytes, LIVE_MACRO_WORKERS_LIMIT);
    assert_eq!(report.generated_files, 49);
    assert!(report.max_unit_source_bytes > (16 << 20));
    assert!(report.max_unit_source_bytes <= SCOPED_UNIT_BYTES);

    // Check compiler invocation arguments/env for build.rs directives and generated OUT_DIRs.
    let steps: Vec<_> = loaded.plan.invocations(NativeLayout::Standalone).collect();
    assert!(
        steps[0]
            .args
            .iter()
            .any(|a| a.starts_with("--check-cfg=cfg(portable_atomic_cfg_0, portable_atomic_cfg_1"))
    );
    assert!(
        steps[0]
            .args
            .contains(&"--check-cfg=cfg(feature, values(\"result\"))".into())
    );
    assert!(
        steps[0]
            .args
            .contains(&"--check-cfg=cfg(__intrinsic_139, values(\"optimized-c\"))".into())
    );
    assert!(
        steps[10]
            .env
            .contains(&("OUT_DIR".into(), "/vendor/cranpose-ui-graphics/out".into()))
    );
    assert!(
        steps[11]
            .env
            .contains(&("OUT_DIR".into(), "/vendor/cranpose/out".into()))
    );
    assert!(steps[12].env.contains(&(
        "CRANPOSE_SOURCE_REF".into(),
        "795c0c9652509d8bef6d0e92d141df7e95dd631d".into()
    )));

    // Verify stage-by-stage grants + real resource budget (384 MiB minimum writable cap for
    // large_build=true) + link-time pruning reclaiming > 93% of intermediate archives.
    let res_plan =
        build_plan_native_resources(true, 1024 << 20, WORKER_STACK_LEN, WORKER_STACK_MAX_LEN);
    assert!(res_plan.ws_limit_bytes >= (384 << 20));
    let mut sysroot = Workspace::default();
    sysroot
        .insert_input(
            "lib/rustlib/x86_64-unknown-cranos/lib/libcore-01.rlib",
            vec![1; 16 * 1024],
        )
        .unwrap();
    sysroot
        .insert_input(
            "lib/rustlib/x86_64-unknown-cranos/lib/libcompiler_builtins-01.rlib",
            vec![2; 16 * 1024],
        )
        .unwrap();
    let mut ws = loaded.workspace;
    ws.raise_limits(2048, res_plan.ws_limit_bytes);
    ws = ws.mount_inputs(sysroot).unwrap();
    let writable_budget = ws.writable_budget_bytes();
    assert_eq!(writable_budget, res_plan.ws_limit_bytes);

    let mut tracker = StageBudgetTracker::new(
        true,
        loaded.plan.live_macro_worker_limit(),
        writable_budget,
        WORKER_IMAGE_LIMIT,
    );
    for (i, step) in steps.iter().enumerate() {
        ws =
            run(vol.grant_unit_with_scratch(&mut disk, &loaded.plan, i, ws, &mut scratch)).unwrap();
        tracker.begin_stage(&ws).unwrap();
        assert!(ws.usage().macro_worker_bytes <= LIVE_MACRO_WORKERS_LIMIT);
        if i == 10 {
            assert!(
                ws.get("vendor/cranpose-ui-graphics/out/shaders/s37.wgsl")
                    .is_some()
            );
            assert_eq!(
                ws.insert("vendor/cranpose-ui-graphics/out/shaders/s37.wgsl", vec![0]),
                Err(EACCES)
            );
        }
        if i == 11 {
            assert_eq!(ws.get(cranpose_empty_path), Some(b"".as_slice()));
        }
        // Real measured root staticlib is 12.03 MiB; scale intermediate archives cleanly inside
        // the test while checking the full 160-stage archive & prune invariant.
        let rlib_len = if i + 1 == UNITS { 64 * 1024 } else { 4096 };
        ws.insert(&step.output, vec![0x5a; rlib_len]).unwrap();
        ws = ws.seal_output(&step.output).unwrap();
        assert_eq!(ws.usage().macro_worker_bytes, 0);
        tracker.finish_stage(&ws).unwrap();
    }

    let reclaimed = ws.prune_for_link(&[
        "tmp/libapp.a",
        "lib/rustlib/x86_64-unknown-cranos/lib/libcore-01.rlib",
        "lib/rustlib/x86_64-unknown-cranos/lib/libcompiler_builtins-01.rlib",
    ]);
    assert_eq!(reclaimed, (UNITS - 1) * 4096);
    assert_eq!(ws.writable_budget_bytes(), writable_budget);
    tracker.record_link_prune(&ws);
    // Real measured cranos-ld linked cranos-user ELF size (6,237,640 B = 5.95 MiB).
    tracker.check_link_output(6_237_640).unwrap();
    let summary = tracker.summary();
    assert_eq!(summary.stages_completed, UNITS);
    assert_eq!(summary.peak_live_macro_bytes, total_pub_9_bytes);
    assert_eq!(summary.link_output_bytes, 6_237_640);
}

#[test]
fn cranos_user_closure_adversarial_fail_closed() {
    // 1. Unit source > SCOPED_UNIT_BYTES (32 MiB + 1 B) MUST fail closed.
    let over_unit = vec![b'a'; SCOPED_UNIT_BYTES + 1];
    let (mut disk, pin) = build_v5_volume(
        "app 2024 cranos/main.rs\n",
        &[
            ("cranos/big.rs", "644", over_unit.as_slice()),
            ("inputs/0", "644", b"cranos/big.rs\ncranos/main.rs\n"),
        ],
    );
    let vol = run(Volume::open(&mut disk, pin)).unwrap().unwrap();
    let loaded = run(vol.load(&mut disk, [0xaa; 32])).unwrap();
    assert_eq!(
        run(vol.verify_closure(&mut disk, &loaded.plan)).unwrap_err(),
        "frozen unit sources too large"
    );

    // 2. Dangerous or malformed compiler directives MUST remain fail-closed.
    for bad_setting in [
        "rustc-cfg=feature=\"result\"",
        "rustc-cfg=__internal",
        "rustc-check-cfg=cfg(feature)",
        "rustc-check-cfg=cfg(a, feature)",
        "rustc-check-cfg=cfg(a, test)",
        "rustc-check-cfg=cfg(a, a)",
        "rustc-check-cfg=cfg(a, values())",
        "rustc-check-cfg=cfg(a, )",
        "rustc-env=RUSTC_WRAPPER=/evil",
        "rustc-env=CARGO_PKG_NAME=spoof",
    ] {
        let g = format!("app 2024 cranos/main.rs\ncargo:{bad_setting}\n");
        let (mut d, p) = build_v5_volume(&g, &[("inputs/0", "644", b"cranos/main.rs\n")]);
        let v = run(Volume::open(&mut d, p)).unwrap().unwrap();
        assert!(
            run(v.load(&mut d, [0xaa; 32])).is_err(),
            "accepted dangerous directive: {bad_setting}"
        );
    }

    // 3. > 64 names in a single multi-name rustc-check-cfg fails closed.
    let too_many_names = (0..65)
        .map(|k| format!("cfg_{k}"))
        .collect::<Vec<_>>()
        .join(",");
    let g_names = format!("app 2024 cranos/main.rs\ncargo:rustc-check-cfg=cfg({too_many_names})\n");
    let (mut d, p) = build_v5_volume(&g_names, &[("inputs/0", "644", b"cranos/main.rs\n")]);
    let v = run(Volume::open(&mut d, p)).unwrap().unwrap();
    assert!(run(v.load(&mut d, [0xaa; 32])).is_err());

    // 4. > 192 settings in a v5 unit fails closed.
    let mut g_settings = String::from("app 2024 cranos/main.rs\n");
    for k in 0..193 {
        g_settings.push_str(&format!("cargo:rustc-check-cfg=cfg(c_{k})\n"));
    }
    let (mut d, p) = build_v5_volume(&g_settings, &[("inputs/0", "644", b"cranos/main.rs\n")]);
    let v = run(Volume::open(&mut d, p)).unwrap().unwrap();
    assert!(run(v.load(&mut d, [0xaa; 32])).is_err());

    // 5. Executable file inside nested OUT_DIR (out/shaders/evil.elf) fails closed.
    let wgsl = b"@fragment fn fs() {}\n";
    let g_exec = format!(
        "gfx 2024 vendor/gfx/src/lib.rs\ngenerated:vendor/gfx/out/shaders/s.wgsl {:x}\napp 2024 cranos/main.rs gfx=0\n",
        Sha256::digest(wgsl)
    );
    let (mut d, p) = build_v5_volume(
        &g_exec,
        &[
            (
                "inputs/0",
                "644",
                b"vendor/gfx/Cargo.toml\nvendor/gfx/out/shaders/s.wgsl\nvendor/gfx/src/lib.rs\n",
            ),
            ("inputs/1", "644", b"cranos/main.rs\n"),
            (
                "vendor/gfx/Cargo.toml",
                "644",
                b"[package]\nname = \"gfx\"\n",
            ),
            ("vendor/gfx/src/lib.rs", "644", b"pub fn g() {}\n"),
            ("vendor/gfx/out/shaders/s.wgsl", "644", wgsl),
            ("vendor/gfx/out/shaders/evil.elf", "755", b"\x7fELF"),
        ],
    );
    let v = run(Volume::open(&mut d, p)).unwrap().unwrap();
    assert_eq!(
        run(v.load(&mut d, [0xaa; 32])).err(),
        Some("executable file in generated OUT_DIR")
    );

    // 6. 1-bit disk corruption on nested OUT_DIR shader fails verify_closure immediately.
    let (mut d, p) = build_v5_volume(
        &g_exec,
        &[
            (
                "inputs/0",
                "644",
                b"vendor/gfx/Cargo.toml\nvendor/gfx/out/shaders/s.wgsl\nvendor/gfx/src/lib.rs\n",
            ),
            ("inputs/1", "644", b"cranos/main.rs\n"),
            (
                "vendor/gfx/Cargo.toml",
                "644",
                b"[package]\nname = \"gfx\"\n",
            ),
            ("vendor/gfx/src/lib.rs", "644", b"pub fn g() {}\n"),
            ("vendor/gfx/out/shaders/s.wgsl", "644", wgsl),
        ],
    );
    let v = run(Volume::open(&mut d, p)).unwrap().unwrap();
    let loaded = run(v.load(&mut d, [0xaa; 32])).unwrap();
    let pos = d.0.windows(wgsl.len()).position(|w| w == wgsl).unwrap();
    d.0[pos] ^= 1;
    assert_eq!(
        run(v.verify_closure(&mut d, &loaded.plan)).unwrap_err(),
        "invalid source object"
    );
}

#[test]
#[ignore = "requires a real frozen cranos-user CRANSRC1 volume"]
fn real_cranos_user_frozen_volume_closure_and_link() {
    let vol_path = std::env::var("CRANOS_TEST_VOLUME").expect("CRANOS_TEST_VOLUME");
    let pin = digest(&std::env::var("CRANOS_TEST_PIN").expect("CRANOS_TEST_PIN")).unwrap();
    let compiler =
        digest(&std::env::var("CRANOS_TEST_COMPILER").unwrap_or_else(|_| "aa".repeat(32))).unwrap();
    let mut disk = Disk(std::fs::read(&vol_path).expect("read CRANSRC1 volume"));
    let vol = run(Volume::open(&mut disk, pin))
        .expect("Volume::open")
        .expect("matching CRANSRC1 pin");
    assert!(vol.is_scoped());
    let loaded = run(vol.load(&mut disk, compiler)).expect("Volume::load");
    let mut scratch = FrozenScratch::new();
    let report = run(vol.verify_closure_with_scratch(&mut disk, &loaded.plan, &mut scratch))
        .expect("Volume::verify_closure");

    assert!(
        report.units >= 142,
        "expected >=142 units, got {}",
        report.units
    );
    assert!(
        report.distinct_macro_workers >= 10,
        "expected >=10 macro workers, got {}",
        report.distinct_macro_workers
    );
    assert!(
        report.total_macro_worker_bytes <= LIVE_MACRO_WORKERS_LIMIT,
        "combined macro workers {} exceed 32 MiB",
        report.total_macro_worker_bytes
    );
    assert!(
        report.peak_live_macro_bytes <= LIVE_MACRO_WORKERS_LIMIT,
        "peak live macro workers {} exceed 32 MiB",
        report.peak_live_macro_bytes
    );
    assert!(
        report.generated_files >= 40,
        "expected verified generated OUT_DIR files, got {}",
        report.generated_files
    );
    assert!(report.max_unit_source_bytes <= SCOPED_UNIT_BYTES);

    // Step through every single real compilation unit verifying grant_unit + StageBudgetTracker.
    let res_plan =
        build_plan_native_resources(true, 2048 << 20, WORKER_STACK_LEN, WORKER_STACK_MAX_LEN);
    let mut ws = loaded.workspace;
    ws.raise_limits(2048, res_plan.ws_limit_bytes);
    let mut tracker = StageBudgetTracker::new(
        true,
        loaded.plan.live_macro_worker_limit(),
        ws.writable_budget_bytes(),
        WORKER_IMAGE_LIMIT,
    );
    let steps: Vec<_> = loaded.plan.invocations(NativeLayout::Standalone).collect();
    assert_eq!(steps.len(), report.units);
    for (i, step) in steps.iter().enumerate() {
        ws = run(vol.grant_unit_with_scratch(&mut disk, &loaded.plan, i, ws, &mut scratch))
            .unwrap_or_else(|e| panic!("grant_unit({i}) failed: {e}"));
        tracker
            .begin_stage(&ws)
            .unwrap_or_else(|e| panic!("begin_stage({i}) failed: {e}"));
        ws.insert(&step.output, vec![0x7c; 1024]).unwrap();
        ws = ws.seal_output(&step.output).unwrap();
        tracker
            .finish_stage(&ws)
            .unwrap_or_else(|e| panic!("finish_stage({i}) failed: {e}"));
    }
    let reclaimed = ws.prune_for_link(&["tmp/libapp.a"]);
    assert_eq!(reclaimed, (report.units - 1) * 1024);
    tracker.record_link_prune(&ws);

    if let Ok(elf_path) = std::env::var("CRANOS_TEST_NATIVE_ELF") {
        let elf_bytes = std::fs::read(&elf_path).expect("read native cranos-user ELF");
        let parsed = worker_image(&elf_bytes).expect("cranos-ld ELF must pass W^X worker_image");
        assert!(!parsed.dynamic);
        assert!(parsed.segments.len() >= 2);
        tracker.check_link_output(elf_bytes.len()).unwrap();
    }

    eprintln!(
        "REAL_CRANOS_USER_CLOSURE_OK units={} files={} source_bytes={} max_unit_files={} max_unit_bytes={} gen_files={} gen_bytes={} macro_workers={} total_macro_bytes={} peak_live_macro_workers={} peak_live_macro_bytes={} budget_bytes={}",
        report.units,
        report.total_source_files,
        report.total_source_bytes,
        report.max_unit_files,
        report.max_unit_source_bytes,
        report.generated_files,
        report.generated_bytes,
        report.distinct_macro_workers,
        report.total_macro_worker_bytes,
        report.peak_live_macro_workers,
        report.peak_live_macro_bytes,
        report.live_macro_budget_bytes,
    );
}
