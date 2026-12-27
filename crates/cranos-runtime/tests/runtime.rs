use cranos_runtime::{
    builder::{
        BackendStatus, BuildBackend, Builds, MAX_PINNED_BUILDS, MAX_PINNED_BYTES, NativeBuildSpec,
        NativeLayout, NativeToolRole, OutputKind, RAM_MAX_FILE_BYTES, RAM_MAX_FILES,
        application_failure, classify_output, decode_application, decode_output,
        format_backends_report, preflight_ram_writes, prepare_build_outputs, select_named_output,
        select_workspace_inputs,
    },
    continuation_fits, dense_kv_range,
};

#[test]
fn dense_kv_fits_after_weights_and_below_guest() {
    // Qwen3-4B, 36 layers, 8 KV heads, 128 channels, 16K positions.
    // Dense KV starts on the next 2 MiB boundary after weights so an IOMMU ReadWindow
    // covering weights never overlaps conversation state.
    let elements = 2 * 36 * 8 * 128 * 16_384;
    let bytes = 2_304 << 20;
    let weights = (2_381 << 20) + 1;
    let start = 2_382 << 20;
    let guest = 768 << 20;
    let cap = start + bytes + guest;
    assert_eq!(
        dense_kv_range(weights, elements, cap, guest),
        Some(start..start + bytes)
    );
    assert_eq!(dense_kv_range(weights, elements, cap - 1, guest), None);
    assert_eq!(
        dense_kv_range(2 << 20, 4096, 16 << 20, 0),
        Some((2 << 20)..(2 << 20) + 8192)
    );
    assert_eq!(
        dense_kv_range(1, 4096, 16 << 20, 0),
        Some((2 << 20)..(2 << 20) + 8192)
    );
    assert_eq!(dense_kv_range(0, elements, bytes, 0), Some(0..bytes));
    assert_eq!(dense_kv_range(0, 1, 100, 101), None);
    assert_eq!(dense_kv_range(0, usize::MAX, usize::MAX, 0), None);
    assert_eq!(dense_kv_range(usize::MAX, 1, usize::MAX, 0), None);
}

fn disk(files: &[(&str, &[u8])]) -> Vec<u8> {
    let mut d = b"CRWS0001".to_vec();
    d.extend((files.len() as u32).to_le_bytes());
    for (path, data) in files {
        d.extend((path.len() as u32).to_le_bytes());
        d.extend((data.len() as u32).to_le_bytes());
        d.extend(path.as_bytes());
        d.extend(*data);
    }
    d
}
#[test]
fn failed_build_clears_candidate_and_keeps_diagnostics() {
    let mut builds = Builds::new();
    let id = builds.begin();
    let good = disk(&[(".vm_status.txt", b"0\n"), ("app", b"\x7fELF")]);
    builds
        .publish(id, decode_output(&good, Some(0)).unwrap(), None)
        .unwrap();
    assert_eq!(builds.select(None, None, false).unwrap().0, "app");
    builds.begin();
    let bad = disk(&[
        (".vm_status.txt", b"1"),
        (".vm_log.txt", b"bad input"),
        ("app", b"\x7fELF"),
    ]);
    assert!(
        decode_output(&bad, Some(2))
            .unwrap_err()
            .contains("bad input")
    );
    assert!(builds.select(None, None, false).is_err());
    assert!(
        builds
            .publish(id, decode_output(&good, Some(0)).unwrap(), None)
            .is_err()
    );
}
#[test]
fn a_failed_application_names_its_status_and_last_line() {
    let log: &[u8] = b"no such library\nchrome ended with status 137 before a frame\n\n";
    let result = |status: &[u8], log: &[u8], code| {
        let bytes = disk(&[(".vm_status.txt", status), (".vm_log.txt", log)]);
        let files = decode_application(&bytes, Some(code))?;
        Ok::<_, String>(application_failure("Chrome", &files))
    };
    assert_eq!(
        result(b"14\n", log, 2).unwrap().unwrap(),
        "Linux container 'Chrome' exited with status 14: chrome ended with status 137 before a frame"
    );
    assert_eq!(
        result(b"78", b"", 2).unwrap().unwrap(),
        "Linux container 'Chrome' exited with status 78"
    );
    for (status, code) in [(&b"0"[..], 0), (b"130", 2), (b"143", 2)] {
        assert_eq!(result(status, log, code), Ok(None));
    }
    // The guest could not write its output.
    assert!(result(b"0", log, 3).is_err());
    assert!(result(b"14", log, 3).is_err());
    assert!(decode_application(&disk(&[(".vm_status.txt", b"0")]), None).is_err());
}
#[test]
fn incomplete_transfers_never_publish_partial_output() {
    let good = disk(&[(".vm_status.txt", b"0\n"), ("app", b"\x7fELF")]);
    for n in 0..good.len() {
        assert!(decode_output(&good[..n], Some(0)).is_err());
    }
    assert!(decode_output(&good, None).is_err());
    assert!(decode_output(&good, Some(3)).is_err());
    for bad in [
        disk(&[("app", b"\x7fELF")]),
        disk(&[(".vm_status.txt", b"0"), (".vm_status.txt", b"1")]),
        disk(&[(".vm_status.txt", b"invalid")]),
        disk(&[(".vm_status.txt", b"0"), ("../app", b"")]),
    ] {
        assert!(decode_output(&bad, Some(0)).is_err());
    }
}
#[test]
fn explicit_artifacts_separate_kernels_from_apps() {
    let mut builds = Builds::new();
    let id = builds.begin();
    let outputs = disk(&[
        (".vm_status.txt", b"0"),
        ("app", b"\x7fELF"),
        ("helper", b"\x7fELF larger"),
        ("kernel", b"\x7fELF"),
        ("readme", b"hello"),
    ]);
    builds
        .publish(
            id,
            decode_output(&outputs, Some(0)).unwrap(),
            Some("kernel".into()),
        )
        .unwrap();
    assert!(builds.select(None, None, false).is_err());
    assert_eq!(
        builds.select(Some(id), Some("app"), false).unwrap().0,
        "app"
    );
    assert!(builds.select(Some(id), Some("readme"), false).is_err());
    assert!(builds.select(Some(id), Some("app"), true).is_err());
    assert!(builds.select(Some(id), None, true).is_err());
    assert!(builds.select(Some(id), Some("kernel"), false).is_err());
    assert!(builds.select(Some(id), Some("kernel"), true).is_ok());
    assert!(builds.select(Some(id + 1), Some("app"), false).is_err());
}

#[test]
fn pinned_known_good_build_survives_failures_without_becoming_implicit_default() {
    let mut builds = Builds::new();

    // Control files (.vm_log.txt, .vm_status.txt) are never published, pinned, or selectable even
    // if their contents begin with the ELF magic header.
    let id_ctrl = builds.begin();
    let elf_log = disk(&[
        (".vm_status.txt", b"0"),
        (".vm_log.txt", b"\x7fELF pretending to be binary"),
    ]);
    builds
        .publish(id_ctrl, decode_output(&elf_log, Some(0)).unwrap(), None)
        .unwrap();
    assert!(builds.select(None, None, false).is_err());
    assert!(
        builds
            .select(Some(id_ctrl), Some(".vm_log.txt"), false)
            .is_err()
    );
    assert!(builds.pin(id_ctrl).is_err());
    assert!(
        builds
            .publish(
                id_ctrl,
                decode_output(&elf_log, Some(0)).unwrap(),
                Some(".vm_log.txt".into()),
            )
            .is_err()
    );

    // Build 1 succeeds with an app ELF and a kernel ELF; deliberately pin build 1.
    let id1 = builds.begin();
    let v1 = disk(&[
        (".vm_status.txt", b"0"),
        ("app.elf", b"\x7fELF-v1"),
        ("kernel.elf", b"\x7fELF-k1"),
    ]);
    builds
        .publish(
            id1,
            decode_output(&v1, Some(0)).unwrap(),
            Some("kernel.elf".into()),
        )
        .unwrap();
    assert_eq!(builds.pin(id1), Ok(2));
    assert_eq!(builds.pin(id1), Ok(2)); // idempotent

    // Build 2 starts and fails with partial ELF + diagnostics: implicit default must fail,
    // pinned build 1 requires an explicit (build_id, artifact) pair (even when only one app ELF
    // exists), and strict app/kernel separation holds on pinned builds.
    let id2 = builds.begin();
    let bad = disk(&[
        (".vm_status.txt", b"1"),
        (".vm_log.txt", b"compile error at line 7"),
        ("app.elf", b"\x7fELF-partial"),
    ]);
    assert!(decode_output(&bad, Some(0)).unwrap_err().contains("line 7"));
    assert!(builds.select(None, None, false).is_err());
    assert!(builds.select(Some(id1), None, false).is_err());
    assert!(builds.select(Some(id2), Some("app.elf"), false).is_err());
    assert_eq!(
        builds.select(Some(id1), Some("app.elf"), false).unwrap().1,
        b"\x7fELF-v1"
    );
    assert_eq!(
        builds
            .select(Some(id1), Some("kernel.elf"), true)
            .unwrap()
            .1,
        b"\x7fELF-k1"
    );
    assert!(builds.select(Some(id1), Some("kernel.elf"), false).is_err());
    assert!(builds.select(Some(id1), Some("app.elf"), true).is_err());

    // Build 3 succeeds as log-only (no ELFs): implicit default fails, pinning fails,
    // pinned build 1 remains explicitly launchable until unpinned.
    let id3 = builds.begin();
    let log_only = disk(&[(".vm_status.txt", b"0"), (".vm_log.txt", b"just logs")]);
    builds
        .publish(id3, decode_output(&log_only, Some(0)).unwrap(), None)
        .unwrap();
    assert!(builds.select(None, None, false).is_err());
    assert!(builds.pin(id3).is_err());
    assert_eq!(builds.pinned_summary().len(), 1);
    assert_eq!(
        builds.select(Some(id1), Some("app.elf"), false).unwrap().1,
        b"\x7fELF-v1"
    );
    assert_eq!(builds.unpin(id1), Ok(()));
    assert!(builds.select(Some(id1), Some("app.elf"), false).is_err());

    // Pinning enforces the MAX_PINNED_BUILDS cap cleanly.
    for _ in 0..MAX_PINNED_BUILDS {
        let id = builds.begin();
        let ok = disk(&[(".vm_status.txt", b"0"), ("a.elf", b"\x7fELF")]);
        builds
            .publish(id, decode_output(&ok, Some(0)).unwrap(), None)
            .unwrap();
        builds.pin(id).unwrap();
    }
    let extra = builds.begin();
    let ok = disk(&[(".vm_status.txt", b"0"), ("a.elf", b"\x7fELF")]);
    builds
        .publish(extra, decode_output(&ok, Some(0)).unwrap(), None)
        .unwrap();
    assert!(builds.pin(extra).is_err());
}

#[test]
fn timeout_and_missing_status_preserve_diagnostics_and_reject_outputs() {
    let timed_out = disk(&[
        (".vm_status.txt", b"0"),
        (".vm_log.txt", b"step 1 ok\nhung on link"),
        ("app.elf", b"\x7fELF"),
    ]);
    let err = decode_output(&timed_out, None).unwrap_err();
    assert!(err.contains("interrupted before shutdown"), "{err}");
    assert!(err.contains("hung on link"), "{err}");

    let missing_status = disk(&[
        (".vm_log.txt", b"crashed before status write"),
        ("app.elf", b"\x7fELF"),
    ]);
    let err = decode_output(&missing_status, Some(0)).unwrap_err();
    assert!(err.contains("missing or invalid guest status"), "{err}");
    assert!(err.contains("crashed before status write"), "{err}");
}

#[test]
fn workspace_inputs_and_output_classification_are_strictly_scoped() {
    let snap = vec![
        ("/ram/src/main.rs".into(), "fn main() {}".into()),
        ("/ram/helper.rs".into(), "pub fn f() {}".into()),
        ("/ram/apps/watch.cp.cs".into(), "fn App() {}".into()),
        ("/ram/out/stale.txt".into(), "old".into()),
        ("/ram/.cmd.sh".into(), "evil".into()),
    ];

    // Interactive shell default imports no /ram files.
    assert!(
        select_workspace_inputs(&snap, None, true, &[])
            .unwrap()
            .is_empty()
    );

    // Non-interactive default excludes apps/, out/, and .cmd.sh.
    let def = select_workspace_inputs(&snap, None, false, &[]).unwrap();
    let def_names: Vec<&str> = def.iter().map(|(p, _)| p.as_str()).collect();
    assert_eq!(def_names, vec!["src/main.rs", "helper.rs"]);

    // Explicit empty string imports nothing.
    assert!(
        select_workspace_inputs(&snap, Some(""), false, &[])
            .unwrap()
            .is_empty()
    );

    // Explicit declared list scopes strictly to declared files and normalizes /ram/ prefix.
    let scoped =
        select_workspace_inputs(&snap, Some("/ram/src/main.rs\nsrc/main.rs\n"), false, &[])
            .unwrap();
    assert_eq!(scoped.len(), 1);
    assert_eq!(scoped[0].0, "src/main.rs");

    // Missing, traversal, control, reserved files/descendants/ancestors, or output collisions are rejected.
    let collide_snap = vec![
        ("/ram/src/main.rs".into(), "fn main() {}".into()),
        ("/ram/out".into(), "clash".into()),
        ("/ram/.cmd.sh/child".into(), "clash".into()),
        ("/ram/linux_sketch.rs/child".into(), "clash".into()),
        ("/ram/src".into(), "dir-vs-file".into()),
    ];
    for bad in [
        "missing.rs",
        "../escape.rs",
        "out",
        "out/stale.txt",
        ".cmd.sh",
        ".cmd.sh/child",
        "linux_sketch.rs",
        "linux_sketch.rs/child",
        "src\nsrc/main.rs",
    ] {
        assert!(
            select_workspace_inputs(&collide_snap, Some(bad), false, &["linux_sketch.rs"]).is_err(),
            "expected error for declared input {bad}"
        );
    }

    // Atomic /ram/out preflight enforces normalized paths, 256 KiB cap, and 128-file limit.
    let existing: Vec<String> = (0..(RAM_MAX_FILES - 1))
        .map(|i| format!("/ram/f{i}.txt"))
        .collect();
    // Overwriting an existing normalized file + adding 1 new file fits at 128 exactly.
    let ok_batch = vec![
        ("ram/f0.txt".into(), "updated".into()),
        ("/ram/out/new.txt".into(), "ok".into()),
    ];
    assert_eq!(preflight_ram_writes(&existing, &ok_batch).unwrap().len(), 2);
    // Adding 2 new files exceeds 128 and rejects the entire batch atomically.
    let full_batch = vec![
        ("/ram/out/a.txt".into(), "a".into()),
        ("/ram/out/b.txt".into(), "b".into()),
    ];
    assert!(preflight_ram_writes(&existing, &full_batch).is_err());
    // Oversized text file (> 256 KiB) rejects the entire batch atomically.
    let big_batch = vec![
        ("/ram/out/small.txt".into(), "ok".into()),
        (
            "/ram/out/huge.txt".into(),
            "x".repeat(RAM_MAX_FILE_BYTES + 1),
        ),
    ];
    assert!(preflight_ram_writes(&[], &big_batch).is_err());

    // Output classification and shared named extraction (used by NAK shader & rust_app builders).
    assert_eq!(
        classify_output(".vm_log.txt", b"\x7fELF log", Some(".vm_log.txt")),
        OutputKind::Text
    );
    assert_eq!(
        classify_output("kernel.elf", b"\x7fELF", Some("kernel.elf")),
        OutputKind::Kernel
    );
    assert_eq!(
        classify_output("app.elf", b"\x7fELF", Some("kernel.elf")),
        OutputKind::Elf
    );
    assert_eq!(
        classify_output("notes.txt", b"hello", None),
        OutputKind::Text
    );
    assert_eq!(
        classify_output("stage.crnv", b"\x00\x01\x02\x03", None),
        OutputKind::Binary
    );
    let out = decode_output(
        &disk(&[(".vm_status.txt", b"0"), ("stage.crnv", b"CRNV1234")]),
        Some(0),
    )
    .unwrap();
    assert_eq!(
        select_named_output(&out, "stage.crnv"),
        Ok(&b"CRNV1234"[..])
    );
    assert!(select_named_output(&out, ".vm_status.txt").is_err());
    assert!(select_named_output(&out, "missing.crnv").is_err());
}
#[test]
fn tool_result_context_boundary() {
    assert!(continuation_fits(1024, 944, 32));
    assert!(!continuation_fits(1024, 945, 32));
    assert!(!continuation_fits(1024, 945, usize::MAX));
}

#[test]
fn build_backend_selection_and_substitution_preserve_artifact_identity() {
    assert_eq!(
        BuildBackend::resolve(None, BuildBackend::LinuxGuest),
        Ok(BuildBackend::LinuxGuest)
    );
    assert_eq!(
        BuildBackend::resolve(Some("auto"), BuildBackend::NativeProcess),
        Ok(BuildBackend::NativeProcess)
    );
    assert_eq!(
        BuildBackend::resolve(Some("linux_guest"), BuildBackend::NativeProcess),
        Ok(BuildBackend::LinuxGuest)
    );
    assert_eq!(
        BuildBackend::resolve(Some("native_process"), BuildBackend::LinuxGuest),
        Ok(BuildBackend::NativeProcess)
    );
    assert!(BuildBackend::resolve(Some("bogus"), BuildBackend::LinuxGuest).is_err());
    assert!(BuildBackend::LinuxGuest.validate_mode(true).is_ok());
    assert!(BuildBackend::NativeProcess.validate_mode(false).is_ok());
    assert!(BuildBackend::NativeProcess.validate_mode(true).is_err());
    assert!(
        BuildBackend::NativeProcess
            .unavailable_error()
            .contains("not installed")
    );
    assert_eq!(
        format_backends_report(
            BuildBackend::LinuxGuest,
            BackendStatus::Available,
            BackendStatus::NotInstalled,
        ),
        "default=linux_guest backends=linux_guest(available),native_process(not_installed)"
    );
    assert_eq!(
        format_backends_report(
            BuildBackend::LinuxGuest,
            BackendStatus::Unsupported,
            BackendStatus::NotInstalled,
        ),
        "default=linux_guest backends=linux_guest(unsupported),native_process(not_installed)"
    );

    // NativeBuildSpec uses explicit typed commands (never substring matching) and reserves
    // toolchain/scratch/output paths against user input shadowing.
    assert_eq!(
        NativeBuildSpec::default(),
        NativeBuildSpec {
            frozen: None,
            layout: NativeLayout::Standalone,
            exec: false,
            compiler_build: None,
            linker_build: None,
        }
    );
    assert_eq!(
        NativeBuildSpec::parse_command("build"),
        Ok(NativeBuildSpec {
            frozen: None,
            layout: NativeLayout::Standalone,
            exec: false,
            compiler_build: None,
            linker_build: None,
        })
    );
    assert_eq!(
        NativeBuildSpec::parse_command("  build --standalone  "),
        Ok(NativeBuildSpec {
            frozen: None,
            layout: NativeLayout::Standalone,
            exec: false,
            compiler_build: None,
            linker_build: None,
        })
    );
    assert_eq!(
        NativeBuildSpec::parse_command("build --exec"),
        Ok(NativeBuildSpec {
            frozen: None,
            layout: NativeLayout::Standalone,
            exec: true,
            compiler_build: None,
            linker_build: None,
        })
    );
    assert_eq!(
        NativeBuildSpec::parse_command("build --linker-build 7 --exec"),
        Ok(NativeBuildSpec {
            frozen: None,
            layout: NativeLayout::Standalone,
            exec: true,
            compiler_build: None,
            linker_build: Some(7),
        })
    );
    assert_eq!(
        NativeBuildSpec::parse_command("build --compiler-build 9 --linker-build 7 --exec"),
        Ok(NativeBuildSpec {
            frozen: None,
            layout: NativeLayout::Standalone,
            exec: true,
            compiler_build: Some(9),
            linker_build: Some(7),
        })
    );
    assert_eq!(
        NativeBuildSpec::parse_command("build --kernel --compiler-build 11 --linker-build 42"),
        Ok(NativeBuildSpec {
            frozen: None,
            layout: NativeLayout::Kernel,
            exec: false,
            compiler_build: Some(11),
            linker_build: Some(42),
        })
    );
    assert_eq!(
        NativeBuildSpec::parse_command("build --sandbox"),
        Ok(NativeBuildSpec::sandbox())
    );
    assert_eq!(
        NativeBuildSpec::parse_command("build --kernel"),
        Ok(NativeBuildSpec::kernel())
    );
    assert_eq!(NativeLayout::Standalone.output_name(), "app.elf");
    assert_eq!(NativeLayout::Sandbox.output_name(), "app.elf");
    assert_eq!(NativeLayout::Kernel.output_name(), "kernel.elf");
    assert_eq!(
        NativeBuildSpec::kernel().resolve_kernel_output(None),
        Ok(Some(String::from("kernel.elf")))
    );
    assert_eq!(
        NativeBuildSpec::kernel().resolve_kernel_output(Some(String::from("kernel.elf"))),
        Ok(Some(String::from("kernel.elf")))
    );
    assert!(
        NativeBuildSpec::kernel()
            .resolve_kernel_output(Some(String::from("other.elf")))
            .is_err()
    );
    assert!(
        NativeBuildSpec::default()
            .resolve_kernel_output(Some(String::from("kernel.elf")))
            .is_err()
    );
    assert_eq!(
        NativeBuildSpec::default().resolve_kernel_output(None),
        Ok(None)
    );
    for invalid in [
        "",
        "echo --exec",
        "build --execute-disabled",
        "build --sandbox --exec",
        "build --kernel --exec",
        "rustc app.rs && ld -T sandbox.ld",
        "build --exec extra",
        "build --compiler-build",
        "build --compiler-build 0",
        "build --compiler-build abc",
        "build --compiler-build 1 --compiler-build 2",
        "build --linker-build",
        "build --linker-build 0",
        "build --linker-build abc",
        "build --linker-build 1 --linker-build 2",
        "build --standalone --kernel",
    ] {
        assert!(
            NativeBuildSpec::parse_command(invalid).is_err(),
            "expected native command rejection for: {invalid:?}"
        );
    }

    // Self-hosting compiler & linker selection accept only deliberately pinned native app.elf artifacts.
    const { assert!(MAX_PINNED_BYTES >= 256 * 1024 * 1024) };
    let mut ld_reg = Builds::new();
    let g_linux = ld_reg.begin();
    ld_reg
        .publish_with_backend(
            g_linux,
            BuildBackend::LinuxGuest,
            vec![(String::from("app.elf"), b"\x7fELFlinux".to_vec())],
            None,
        )
        .unwrap();
    ld_reg.pin(g_linux).unwrap();
    assert_eq!(
        ld_reg.select_pinned_native(g_linux, "app.elf", NativeToolRole::Linker),
        Err("linker build_id must come from native_process backend")
    );
    assert_eq!(
        ld_reg.select_pinned_native(g_linux, "app.elf", NativeToolRole::Compiler),
        Err("compiler build_id must come from native_process backend")
    );
    let g_native = ld_reg.begin();
    ld_reg
        .publish_with_backend(
            g_native,
            BuildBackend::NativeProcess,
            vec![(String::from("app.elf"), b"\x7fELFgenB".to_vec())],
            None,
        )
        .unwrap();
    assert_eq!(
        ld_reg.select_pinned_native(g_native, "app.elf", NativeToolRole::Linker),
        Err("linker build_id must be pinned")
    );
    assert_eq!(
        ld_reg.select_pinned_native(g_native, "app.elf", NativeToolRole::Compiler),
        Err("compiler build_id must be pinned")
    );
    ld_reg.pin(g_native).unwrap();
    assert_eq!(
        ld_reg
            .select_pinned_native(g_native, "app.elf", NativeToolRole::Linker)
            .unwrap()
            .1,
        b"\x7fELFgenB"
    );
    assert_eq!(
        ld_reg
            .select_pinned_native(g_native, "app.elf", NativeToolRole::Compiler)
            .unwrap()
            .1,
        b"\x7fELFgenB"
    );
    let g_kernel = ld_reg.begin();
    ld_reg
        .publish_with_backend(
            g_kernel,
            BuildBackend::NativeProcess,
            vec![(String::from("kernel.elf"), b"\x7fELFkern".to_vec())],
            Some(String::from("kernel.elf")),
        )
        .unwrap();
    ld_reg.pin(g_kernel).unwrap();
    assert_eq!(
        ld_reg.select_pinned_native(g_kernel, "kernel.elf", NativeToolRole::Linker),
        Err("linker build_id cannot reference a kernel image")
    );
    assert_eq!(
        ld_reg.select_pinned_native(g_kernel, "kernel.elf", NativeToolRole::Compiler),
        Err("compiler build_id cannot reference a kernel image")
    );
    assert_eq!(
        ld_reg.select_pinned_native(g_kernel, "app.elf", NativeToolRole::Linker),
        Err("pinned linker build missing app.elf artifact")
    );
    assert_eq!(
        ld_reg.select_pinned_native(g_kernel, "app.elf", NativeToolRole::Compiler),
        Err("pinned compiler build missing app.elf artifact")
    );
    for reserved in [
        "out",
        "out/app.elf",
        "tmp",
        "tmp/libapp.a",
        "lib",
        "lib/rustlib/x86_64-unknown-cranos/lib/libcore.rlib",
        "bin",
        "bin/rustc",
        ".cmd.sh",
        "x86_64-unknown-cranos.json",
    ] {
        assert!(
            NativeBuildSpec::is_reserved_input_path(reserved),
            "expected reserved native input path: {reserved}"
        );
    }
    assert!(!NativeBuildSpec::is_reserved_input_path("src/app.rs"));
    assert!(!NativeBuildSpec::is_reserved_input_path("app.rs"));

    // Output preparation produces identical SHA-256 digests, classifications, and /ram/out writes
    // independent of which build backend produced the files.
    let files = vec![
        (String::from(".vm_status.txt"), b"0\n".to_vec()),
        (String::from(".vm_log.txt"), b"compiled ok\n".to_vec()),
        (String::from("app.elf"), b"\x7fELF-app".to_vec()),
        (String::from("kernel.elf"), b"\x7fELF-kern".to_vec()),
        (String::from("notes.txt"), b"hello".to_vec()),
        (String::from("blob.bin"), vec![0u8, 1, 2, 3]),
    ];
    let prepared = prepare_build_outputs(&files, Some("kernel.elf"));
    assert_eq!(prepared.exit_status, "0");
    assert_eq!(prepared.log_tail.as_deref(), Some("compiled ok\n"));
    assert_eq!(
        prepared.pending_ram_writes,
        vec![(String::from("/ram/out/notes.txt"), String::from("hello"))]
    );
    assert_eq!(prepared.artifact_lines.len(), 4);
    assert!(prepared.artifact_lines[0].contains("app.elf (8 bytes, kind=elf) sha256="));
    assert!(prepared.artifact_lines[1].contains("kernel.elf (9 bytes, kind=kernel) sha256="));
    assert!(prepared.artifact_lines[2].contains("notes.txt (5 bytes, kind=text -> /ram/out) sha256=2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"));
    assert!(prepared.artifact_lines[3].contains("blob.bin (4 bytes, kind=binary) sha256="));

    // Substituting NativeProcess for LinuxGuest preserves build IDs, pinning, and artifact
    // selection identically. A failed native attempt clears transient defaults without dropping
    // explicitly pinned Linux builds.
    let mut builds = Builds::new();
    let linux_id = builds.begin();
    builds
        .publish_with_backend(
            linux_id,
            BuildBackend::LinuxGuest,
            files.clone(),
            Some("kernel.elf".into()),
        )
        .unwrap();
    assert_eq!(builds.backend_of(linux_id), Some(BuildBackend::LinuxGuest));
    assert_eq!(builds.pin(linux_id), Ok(2));

    let native_id = builds.begin();
    assert!(native_id > linux_id);
    builds
        .publish_with_backend(
            native_id,
            BuildBackend::NativeProcess,
            files,
            Some("kernel.elf".into()),
        )
        .unwrap();
    assert_eq!(
        builds.backend_of(native_id),
        Some(BuildBackend::NativeProcess)
    );
    assert_eq!(
        builds
            .select(Some(native_id), Some("app.elf"), false)
            .unwrap()
            .1,
        builds
            .select(Some(linux_id), Some("app.elf"), false)
            .unwrap()
            .1
    );
    assert_eq!(
        builds
            .select(Some(native_id), Some("kernel.elf"), true)
            .unwrap()
            .1,
        builds
            .select(Some(linux_id), Some("kernel.elf"), true)
            .unwrap()
            .1
    );

    let failed_native = builds.begin();
    assert_eq!(builds.backend_of(failed_native), None);
    assert!(builds.select(None, None, false).is_err());
    assert_eq!(builds.backend_of(linux_id), Some(BuildBackend::LinuxGuest));
    assert_eq!(
        builds
            .select(Some(linux_id), Some("app.elf"), false)
            .unwrap()
            .1,
        b"\x7fELF-app"
    );
}

use cranos_runtime::tasks::{Action, MAX_TASKS, Registry, Sensor};

fn edit(r: &mut Registry, id: &str, action: Action<'_>) {
    r.apply(id, action, 0, |_| panic!("unexpected persistence"))
        .unwrap();
}

#[test]
fn headless_to_window_and_back_preserves_one_sampler() {
    let mut r = Registry::new();
    edit(&mut r, "heat", Action::Run("gpu_c 1000 60 1 line"));
    let id = r.get("heat").unwrap().instance().unwrap();
    for (ms, v) in [(0, 60), (1000, 80), (2000, 70)] {
        assert!(!r.tick(ms, |s| {
            assert_eq!(s, Sensor::Gpu);
            Some(v)
        }));
        r.tick(ms + 1, |_| panic!("double sample"));
    }
    edit(&mut r, "heat", Action::Open);
    let surface = r.get("heat").unwrap().surface().unwrap();
    edit(&mut r, "heat", Action::Run("gpu_c 1000 60 2 bars"));
    edit(&mut r, "heat", Action::Open);
    let t = r.get("heat").unwrap();
    assert_eq!(t.series(), vec![Some(60.), Some(70.), Some(75.)]);
    assert!(
        t.report()
            .contains("smoothing=mean(2) plotted_average=75.00 [raw] latest=70 peak=80")
    );
    assert_eq!(t.instance(), Some(id));
    assert_eq!(t.surface(), Some(surface));
    assert_eq!(t.peak(), Some(80));
    let revision = t.revision();
    for bad in [
        "gpu_c 1000 60 2 bogus",
        "cpu_c 1000 60 2 line",
        "gpu_c 1000 60 2 line extra",
    ] {
        assert!(r.apply("heat", Action::Run(bad), 0, |_| Ok(())).is_err());
        assert_eq!(r.get("heat").unwrap().revision(), revision);
    }
    edit(&mut r, "heat", Action::Undo);
    assert_eq!(
        r.get("heat").unwrap().series(),
        vec![Some(60.), Some(80.), Some(70.)]
    );
    edit(&mut r, "heat", Action::Close);
    assert!(!r.tick(3000, |_| Some(85)));
    assert_eq!(r.get("heat").unwrap().peak(), Some(85));
    edit(&mut r, "heat", Action::Open);
    assert_ne!(r.get("heat").unwrap().surface(), Some(surface));
    assert_eq!(r.get("heat").unwrap().instance(), Some(id));
    assert!(
        r.get("heat")
            .unwrap()
            .report()
            .contains("smoothing=off [raw] latest=85 peak=85")
    );
    edit(&mut r, "heat", Action::Stop);
    assert_eq!(r.get("heat").unwrap().surface(), None);
    r.tick(5000, |_| panic!("stopped sampler"));
}
#[test]
fn pins_are_transactional_and_restore_dormant() {
    let mut r = Registry::new();
    edit(&mut r, "heat", Action::Run("gpu_c 1000 60 1 line"));
    edit(&mut r, "other", Action::Run("cpu_c 1000 60 1 line"));
    let mut disk = String::new();
    r.apply("heat", Action::Pin(true), 0, |s| {
        disk = s.to_owned();
        Ok(())
    })
    .unwrap();
    r.tick(0, |_| Some(75));
    assert!(
        r.apply("heat", Action::Run("gpu_c 1000 60 5 bars"), 1, |_| Err(
            "full"
        ))
        .is_err()
    );
    assert_eq!(r.get("heat").unwrap().peak(), Some(75));
    assert_eq!(r.snapshot(), disk);
    let mut restored = Registry::restore(&disk).unwrap();
    assert_eq!(restored.tasks().len(), 1);
    restored.tick(0, |_| panic!("autostart"));
    edit(&mut restored, "heat", Action::Open);
    assert!(restored.tick(0, |_| Some(33)));
    assert_eq!(restored.get("heat").unwrap().peak(), Some(33));
    assert!(Registry::restore("CRANTASK1\nheat bad\n").is_err());
}
#[test]
fn missing_sensor_and_clock_gaps_are_not_zero_or_invented_samples() {
    let mut r = Registry::new();
    edit(&mut r, "absent", Action::Run("gpu_c 250 4 2 bars"));
    r.tick(0, |_| None);
    assert_eq!(r.get("absent").unwrap().peak(), None);
    assert!(
        r.get("absent")
            .unwrap()
            .report()
            .contains("[window] samples=1 valid=0 [since_start] readings=0")
    );
    r.tick(250, |_| Some(100));
    r.tick(500, |_| Some(40));
    assert_eq!(
        r.get("absent").unwrap().series(),
        vec![None, None, Some(70.)]
    );
    let mut reads = 0;
    r.tick(50_000, |_| {
        reads += 1;
        Some(42)
    });
    let t = r.get("absent").unwrap();
    assert_eq!(reads, 1);
    assert_eq!(t.series(), vec![None; 4]);
    assert_eq!(t.latest(), Some(42));
    assert_eq!(t.peak(), Some(100));
    assert!(
        t.report()
            .contains("plotted_average=unavailable [raw] latest=42")
    );
    assert!(
        t.report()
            .contains("[window] samples=4 valid=1 [since_start] readings=3")
    );
    edit(&mut r, "absent", Action::Open);
    r.tick(50_250, |_| Some(39));
    r.tick(50_500, |_| Some(40));
    assert!(
        r.get("absent")
            .unwrap()
            .report()
            .contains("plotted_average=39.50 [raw] latest=40")
    );
    assert!(
        r.get("absent")
            .unwrap()
            .report()
            .contains("[window] samples=4 valid=3 [since_start] readings=5")
    );
    edit(&mut r, "absent", Action::Stop);
    edit(&mut r, "absent", Action::Start);
    assert!(
        r.get("absent")
            .unwrap()
            .report()
            .contains("[window] samples=0 valid=0 [since_start] readings=0")
    );
}
#[test]
fn bounded_instances_route_independently() {
    let mut r = Registry::new();
    let src = Action::Run("cpu_mhz 500 60 1 bars");
    for i in 0..MAX_TASKS {
        let name = format!("clock{i}");
        edit(&mut r, &name, src);
        edit(&mut r, &name, Action::Open);
    }
    assert!(r.apply("overflow", src, 0, |_| Ok(())).is_err());
    let other = r.get("clock1").unwrap().surface().unwrap();
    assert_ne!(r.get("clock0").unwrap().surface(), Some(other));
    edit(&mut r, "clock0", Action::Remove);
    assert_eq!(r.get("clock1").unwrap().surface(), Some(other));
    edit(&mut r, "clock0", src);
    for s in [
        "gpu_c 1 60 1 line",
        "cpu_c 250 12345 1 line",
        "cpu_c 250 3 0 bars",
        "cpu_c 250 3 4 bars",
        "bad 250 3 2 line",
    ] {
        let mut probe = Registry::new();
        assert!(
            probe
                .apply("invalid", Action::Run(s), 1, |_| Ok(()))
                .is_err()
        );
        assert!(probe.tasks().is_empty());
    }
}

#[test]
fn boot_requires_a_unique_exact_path_and_preserves_manual_and_preload_modes() {
    use cranos_runtime::{BootModel::*, boot_model};
    let a = "vol0:/models/small.gguf";
    let b = "vol1:/models/small.gguf";
    let select = |v: &[u8]| boot_model(false, Some(v), [a, b].into_iter());
    assert_eq!(boot_model(false, None, [a].into_iter()), Ok(Manual));
    assert_eq!(
        boot_model(true, Some(b"missing"), [a].into_iter()),
        Ok(Preloaded)
    );
    assert_eq!(select(format!("{b}\r\n").as_bytes()), Ok(Discovered(1)));
    assert_eq!(
        boot_model(false, Some(b.as_bytes()), [b, a].into_iter()),
        Ok(Discovered(0))
    );
    assert!(boot_model(false, Some(a.as_bytes()), [a, a].into_iter()).is_err());
    for bad in [
        "0",
        "small.gguf",
        "vol1:/models/Small.gguf",
        "",
        "missing",
        "a\nb",
    ] {
        assert!(select(bad.as_bytes()).is_err());
    }
    assert!(select(&[0xff]).is_err());
    assert!(select(format!("{a}{}", " ".repeat(1024)).as_bytes()).is_err());
}

#[test]
fn cooperative_guest_retains_state_and_drops_it_on_cancel() {
    use cranos_runtime::{checkpoint, drive};
    let mut polls = 0;
    let work = async {
        let mut counter = 0;
        for _ in 0..3 {
            counter += 1;
            checkpoint().await;
        }
        counter
    };
    assert_eq!(
        drive(work, || {
            polls += 1;
            Ok(())
        }),
        3
    );
    assert_eq!(polls, 3);
    let mut owned = Some(1);
    let work = async {
        let _borrow = owned.take();
        checkpoint().await;
        owned = Some(2);
        100
    };
    assert_eq!(drive(work, || Err(7)), 7);
    assert!(owned.is_none());
}
