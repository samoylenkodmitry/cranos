use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::app_model::{
    AppBackend, AppRecord, AppSource, ContainerProfile, ContainerTarget,
};
use cranos_runtime::block_volume::crc32_ieee;
use cranos_runtime::desktop_look::{Accent, Appearance, DesktopLook};
use cranos_runtime::dock::DockItems;
use cranos_runtime::gpu_startup_policy::GpuModePreference;
use cranos_runtime::hotkeys::{HotkeyAction, HotkeyBinding, HotkeyChord, HotkeyModifiers};
use cranos_runtime::idle::IdleConfig;
use cranos_runtime::intent::{
    IntentCatalog, IntentResolution, IntentScratch, IntentTarget, IntentVerb, MediaType,
    NativeHandler, ResolvedDefaultTarget, describe_binary_preview, describe_binary_preview_into,
    resolve_default_intent_for_kind, resolve_intent_for_kind, resolve_intent_for_kind_into,
    sanitize_open_filename, sanitize_open_filename_into,
};
use cranos_runtime::keyboard::Layout as KbLayout;
use cranos_runtime::linux_app::{Entry, parse as parse_catalog};
use cranos_runtime::program_types::ProgramTypes;
use cranos_runtime::shader_handles::{
    CrnpStageKey, encode_crnp_v2_pack, encode_crnv_bytes_for_sm, fnv1a64,
};
use cranos_runtime::shader_pack_store::{
    ActivePackSlot, MAX_MANIFEST_ENTRIES, ShaderPackInput, ShaderPackManifest, ShaderPackStore,
    ShaderPackStoreError, ShaderSmArch, build_provenance_manifest, sha256_bytes,
    verify_pack_manifest_and_archive,
};
use cranos_runtime::system_config::{
    BootApp, BuiltinBootApp, DisplayLayout, DisplayOutputPref, LaunchPersistence, MAGIC,
    SystemConfig, VrConfig, VrRuntimePref, container_key, container_key_eq, write_container_key,
};
use cranos_runtime::time_zone::{ClockStyle, Zone};
use cranos_runtime::wgsl_pipeline::ShaderStage;

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn record_alloc(sz: usize) {
    let _ = TRACK_ALLOCS.try_with(|a| {
        if a.get() {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + sz));
        }
    });
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|a| a.set(true));
    let out = f();
    TRACK_ALLOCS.with(|a| a.set(false));
    (
        out,
        ALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    )
}

fn build_manifest_and_pack(sm: ShaderSmArch, entry_count: usize) -> (ShaderPackManifest, Vec<u8>) {
    let cid = 0xA11C_E001_5700_0001;
    let tc = sha256_bytes(b"cranos-nak-570.144-hotpath");
    let mut entries_src = Vec::with_capacity(entry_count);
    let mut blobs = Vec::with_capacity(entry_count);
    for idx in 0..entry_count {
        let name = format!("shader_ep_{idx}");
        let wgsl = format!(
            "@fragment fn {name}() -> @location(0) vec4<f32> {{ return vec4<f32>({idx}.0); }}"
        );
        let stage = match idx % 3 {
            0 => ShaderStage::Vertex,
            1 => ShaderStage::Fragment,
            _ => ShaderStage::Compute,
        };
        let stage_code = match stage {
            ShaderStage::Vertex => 0,
            ShaderStage::Fragment => 4,
            ShaderStage::Compute => 5,
        };
        let mut hdr = [0u32; 32];
        hdr[0] = sm.as_u32();
        hdr[1] = stage_code;
        let code = vec![(idx as u8).wrapping_add(1); 48];
        let crnv = encode_crnv_bytes_for_sm(sm.as_u32(), stage_code, 16, &hdr, &code);
        entries_src.push((
            name,
            sha256_bytes(wgsl.as_bytes()),
            sha256_bytes(b"NAGA_IR"),
            fnv1a64(wgsl.as_bytes()),
            idx as u64,
            stage,
        ));
        blobs.push(crnv);
    }
    let archive_entries: Vec<(CrnpStageKey, &[u8])> = entries_src
        .iter()
        .zip(&blobs)
        .map(|((name, _, _, sh, oh, _), b)| {
            (
                CrnpStageKey {
                    source_hash: *sh,
                    overrides_hash: *oh,
                    entry_hash: fnv1a64(name.as_bytes()),
                },
                b.as_slice(),
            )
        })
        .collect();
    let pack = encode_crnp_v2_pack(sm.as_u32(), cid, &archive_entries);
    let inputs: Vec<ShaderPackInput<'_>> = entries_src
        .iter()
        .map(|(name, w, n, sh, oh, stage)| ShaderPackInput {
            wgsl_sha256: *w,
            naga_ir_sha256: *n,
            source_hash: *sh,
            overrides_hash: *oh,
            stage: *stage,
            entry_point: name.as_str(),
        })
        .collect();
    let man = build_provenance_manifest(sm, cid, tc, true, &inputs, &pack).unwrap();
    (man, pack)
}

fn build_populated_store(entry_count: usize) -> (ShaderPackStore, ShaderPackManifest, Vec<u8>) {
    let (m75, p75) = build_manifest_and_pack(ShaderSmArch::Sm75, entry_count);
    let (m86, _) = build_manifest_and_pack(ShaderSmArch::Sm86, entry_count);
    let (m89, _) = build_manifest_and_pack(ShaderSmArch::Sm89, entry_count);
    let mut store = ShaderPackStore::new(0xA11C_E001_5700_0001);
    store.generation = 7;
    store.promotions = 3;
    store.rollbacks = 1;
    store.slot_mut(ShaderSmArch::Sm75).recovery = Some(m75.clone());
    store.slot_mut(ShaderSmArch::Sm75).stable = Some(m75.clone());
    store.slot_mut(ShaderSmArch::Sm75).active_slot = ActivePackSlot::Stable;
    store.slot_mut(ShaderSmArch::Sm86).recovery = Some(m86);
    store.slot_mut(ShaderSmArch::Sm86).active_slot = ActivePackSlot::Recovery;
    store.slot_mut(ShaderSmArch::Sm89).recovery = Some(m89);
    store.slot_mut(ShaderSmArch::Sm89).active_slot = ActivePackSlot::Recovery;
    (store, m75, p75)
}

fn build_stream_config(include_profiles_and_apps: bool) -> SystemConfig {
    let mut cfg = SystemConfig {
        look: DesktopLook {
            appearance: Appearance::Light,
            accent: Accent::Pink,
        },
        dock: DockItems::earlier(),
        vr: VrConfig {
            runtime: VrRuntimePref::SteamVr,
            floor_offset_mm: -80,
            ..Default::default()
        },
        idle: IdleConfig {
            display_minutes: Some(15),
            lock: false,
        },
        gpu_mode: GpuModePreference::NativeOnly,
        windows_processors: Some(2),
        ..Default::default()
    };
    cfg.set_zone(Zone::find("Asia/Kolkata"));
    cfg.set_clock(ClockStyle::Hours12);
    cfg.set_network_time(false);
    cfg.set_keyboard_layouts(KbLayout::parse_list("us,de").unwrap());
    for i in 0..8 {
        cfg.set_container_persistence(
            &format!("pkg{i}/app{i}+venus"),
            LaunchPersistence::Temporary,
        )
        .unwrap();
    }
    cfg.set_muted("pkg0/app0+venus", true).unwrap();
    cfg.set_muted("pkg1/app1+venus", true).unwrap();
    cfg.set_intent_binding(
        MediaType::ImagePng,
        IntentVerb::View,
        IntentTarget::Container {
            key: String::from("venus/chrome+venus"),
        },
    )
    .unwrap();
    cfg.set_intent_binding(
        MediaType::Pdf,
        IntentVerb::View,
        IntentTarget::Container {
            key: String::from("venus/chrome+venus"),
        },
    )
    .unwrap();
    cfg.set_boot_on_start(BootApp::Builtin(BuiltinBootApp::Files), true)
        .unwrap();
    cfg.set_boot_on_start(BootApp::Container(String::from("venus/chrome+venus")), true)
        .unwrap();
    cfg.set_display_pref(DisplayOutputPref {
        name: String::from("DP-1"),
        enabled: true,
        width: 3840,
        height: 2160,
        millihz: 144000,
        layout: DisplayLayout::ExtendRight,
    })
    .unwrap();
    if include_profiles_and_apps {
        cfg.dock = DockItems::first();
        cfg.set_hotkey(HotkeyBinding {
            id: String::from("custom_shot"),
            chord: HotkeyChord::new(
                HotkeyModifiers {
                    ctrl: true,
                    shift: true,
                    ..HotkeyModifiers::none()
                },
                "f12",
            )
            .unwrap(),
            action: HotkeyAction::Screenshot,
            intercept_in_guest: true,
        })
        .unwrap();
        cfg.upsert_profile(ContainerProfile::new_default(
            String::from("work"),
            String::from("Work Desktop"),
            String::from("desktop"),
        ))
        .unwrap();
        cfg.upsert_app(AppRecord {
            id: String::from("notes"),
            label: String::from("Notes"),
            source: AppSource::Linux,
            command: String::from("/usr/bin/notes"),
            backend: AppBackend::LinuxContainer,
            container_target: ContainerTarget::Assigned(String::from("work")),
            steam_app_id: None,
            library_root: None,
        })
        .unwrap();
    }
    cfg.unknown.push(String::from("future.feature=enabled"));
    cfg.unknown.push(String::from("vr.foveation=high"));
    cfg
}

#[test]
fn shader_pack_store_parity_tamper_and_zero_alloc_hotpaths() {
    for count in [16usize, 64usize, MAX_MANIFEST_ENTRIES] {
        let (store, man75, pack75) = build_populated_store(count);
        man75.validate_invariants().unwrap();
        verify_pack_manifest_and_archive(&man75, &pack75).unwrap();

        let owned_bytes = store.encode().unwrap();
        let mut into_buf = Vec::new();
        store.encode_into(&mut into_buf).unwrap();
        assert_eq!(into_buf, owned_bytes, "count={count}");

        let store_ref = ShaderPackStore::decode_ref(&owned_bytes).unwrap();
        let slot75 = store_ref.slot(ShaderSmArch::Sm75);
        assert_eq!(slot75.active_slot, ActivePackSlot::Stable);
        let active_ref = slot75.active_manifest().unwrap();
        assert_eq!(active_ref.entry_count(), count);
        active_ref.verify_against_archive(&pack75).unwrap();
        assert!(
            active_ref
                .find_entry(man75.entries[count - 1].stage_key())
                .is_some()
        );
        assert_eq!(store_ref.to_owned_store(), store);

        // Duplicate stage keys must still fail fail-closed across both small and large hash paths.
        let mut dup_man = man75.clone();
        dup_man.entries[count - 1] = dup_man.entries[0].clone();
        assert!(matches!(
            dup_man.validate_invariants(),
            Err(ShaderPackStoreError::InvalidManifest(_))
        ));

        // Archive digest tamper detection on borrowed manifest matches owned verifier.
        let mut tampered_pack = pack75.clone();
        *tampered_pack.last_mut().unwrap() ^= 0x01;
        assert_eq!(
            active_ref.verify_against_archive(&tampered_pack),
            Err(ShaderPackStoreError::ArchiveDigestMismatch)
        );
        assert_eq!(
            verify_pack_manifest_and_archive(&man75, &tampered_pack),
            Err(ShaderPackStoreError::ArchiveDigestMismatch)
        );
    }

    // Status JSON parity including escaped warning/error characters.
    let (store, m16, p16) = build_populated_store(16);
    let warnings = vec![
        String::from("bank \"1\" had\nline\tbreak"),
        String::from("clean"),
    ];
    let expected_json =
        store.to_status_json(Some(1), 1, 2, Some("ESP \"corrupt\"\tdegraded"), &warnings);
    let mut json_buf = String::with_capacity(expected_json.len() + 256);
    store.write_status_json(
        Some(1),
        1,
        2,
        Some("ESP \"corrupt\"\tdegraded"),
        &warnings,
        &mut json_buf,
    );
    assert_eq!(json_buf, expected_json);

    // decode_into preserves self on CRC corruption and reuses Vec/String capacity on valid updates.
    let raw16 = store.encode().unwrap();
    let (smaller_store, _, _) = build_populated_store(4);
    let raw4 = smaller_store.encode().unwrap();
    let mut reusable_store = ShaderPackStore::new(store.pinned_compiler_id);
    reusable_store.decode_into(&raw16).unwrap();
    assert_eq!(reusable_store, store);
    let mut bad = raw4.clone();
    bad[10] ^= 0xAA;
    assert!(reusable_store.decode_into(&bad).is_err());
    assert_eq!(reusable_store, store);
    reusable_store.decode_into(&raw4).unwrap();
    assert_eq!(reusable_store, smaller_store);
    reusable_store.decode_into(&raw16).unwrap();
    assert_eq!(reusable_store, store);

    // Steady-state 0-allocation proofs.
    let (_, alloc_val, bytes_val) = measure_allocs(|| {
        for _ in 0..1_000 {
            m16.validate_invariants().unwrap();
        }
    });
    assert_eq!(
        (alloc_val, bytes_val),
        (0, 0),
        "validate_invariants allocated"
    );

    let (_, alloc_ver, _) = measure_allocs(|| {
        for _ in 0..250 {
            verify_pack_manifest_and_archive(&m16, &p16).unwrap();
        }
    });
    assert_eq!(alloc_ver, 0, "verify_pack_manifest_and_archive allocated");

    let (_, alloc_ref, _) = measure_allocs(|| {
        for _ in 0..500 {
            let view = ShaderPackStore::decode_ref(&raw16).unwrap();
            let act = view.slot(ShaderSmArch::Sm75).active_manifest().unwrap();
            black_box(act.find_entry(m16.entries[7].stage_key()));
        }
    });
    assert_eq!(alloc_ref, 0, "decode_ref + find_entry allocated");

    let mut enc_buf = Vec::with_capacity(raw16.len() + 64);
    store.encode_into(&mut enc_buf).unwrap();
    let (_, alloc_enc, _) = measure_allocs(|| {
        for _ in 0..500 {
            store.encode_into(&mut enc_buf).unwrap();
        }
    });
    assert_eq!(alloc_enc, 0, "encode_into allocated");

    let (_, alloc_dec_into, _) = measure_allocs(|| {
        for _ in 0..500 {
            reusable_store.decode_into(&raw16).unwrap();
        }
    });
    assert_eq!(alloc_dec_into, 0, "decode_into allocated");

    let (_, alloc_json, _) = measure_allocs(|| {
        for _ in 0..500 {
            store.write_status_json(
                Some(1),
                1,
                2,
                Some("ESP \"corrupt\"\tdegraded"),
                &warnings,
                &mut json_buf,
            );
        }
    });
    assert_eq!(alloc_json, 0, "write_status_json allocated");
}

#[test]
fn intent_parity_overflow_and_zero_alloc_hotpaths() {
    let catalog = parse_catalog(
        b"venus chrome+web+render=venus Chrome\n\
          music audacious Audacious\n\
          office writer Writer\n\
          files ranger Ranger\n\
          code nvim Neovim\n\
          media mpv+audio+render=venus MPV\n\
          vrbs steam+web+render=venus+nvenc+vrbus+openvr=opencomposite Beat Saber\n\
          mail post+web Post\n",
    )
    .unwrap();
    let programs = [
        ProgramTypes::new(
            "venus",
            "chrome",
            Some("x-scheme-handler/https\ntext/html\nimage/png\napplication/pdf\n"),
        ),
        ProgramTypes::new("music", "audacious", Some("audio/x-flac\naudio/mpeg\n")),
        ProgramTypes::new(
            "office",
            "writer",
            Some("application/vnd.oasis.opendocument.text\n"),
        ),
        ProgramTypes::new("media", "mpv", Some("video/mp4\naudio/x-flac\n")),
        ProgramTypes::new("mail", "post", Some("x-scheme-handler/mailto\n")),
    ];

    let mut cfg = SystemConfig::default();
    cfg.set_intent_binding(
        MediaType::ImagePng,
        IntentVerb::View,
        IntentTarget::Container {
            key: String::from("venus/chrome+venus"),
        },
    )
    .unwrap();
    cfg.set_intent_binding(
        MediaType::WebLink,
        IntentVerb::View,
        IntentTarget::Container {
            key: String::from("files/ranger"),
        },
    )
    .unwrap();

    type IntentCase<'a> = (&'a str, bool, Option<&'a [u8]>, Option<IntentVerb>);
    let test_cases: [IntentCase<'_>; 10] = [
        ("/data0/Pictures/shot.PNG", false, None, None),
        ("/ntfs0/song.FLAC", false, None, None),
        ("/ram/main.RS", false, None, Some(IntentVerb::Edit)),
        (
            "vol0:/notes/readme.MD",
            false,
            None,
            Some(IntentVerb::AskAi),
        ),
        ("/data0/letter.ODT", false, None, None),
        ("/data0/Folders", true, None, None),
        ("vol0:/kb/wiki.ZIM", false, None, None),
        ("vol0:/ai/model.GGUF", false, None, None),
        (
            "/ram/unknown",
            false,
            Some(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"),
            None,
        ),
        ("/ram/blob", false, Some(&[0x00, 0xFF, 0x10]), None),
    ];

    let mut scratch = IntentScratch::new();
    let mut pooled = IntentResolution {
        media: MediaType::Binary,
        verb: IntentVerb::View,
        default: IntentTarget::Native(NativeHandler::FilesPreview),
        is_user_override: false,
        candidates: Vec::with_capacity(16),
    };

    let intent_env = IntentCatalog {
        bindings: &cfg.intents,
        catalog: &catalog,
        programs: &programs,
    };
    for (round, &(path, is_dir, magic, verb)) in test_cases.iter().cycle().take(40).enumerate() {
        let expected =
            resolve_intent_for_kind(path, is_dir, magic, verb, &cfg.intents, &catalog, &programs);
        resolve_intent_for_kind_into(
            path,
            is_dir,
            magic,
            verb,
            intent_env,
            &mut scratch,
            &mut pooled,
        );
        assert_eq!(pooled, expected, "round={round} path={path}");

        let def = resolve_default_intent_for_kind(
            path,
            is_dir,
            magic,
            verb,
            &cfg.intents,
            &catalog,
            &programs,
        );
        assert_eq!(def.media, expected.media);
        assert_eq!(def.verb, expected.verb);
        assert_eq!(def.is_user_override, expected.is_user_override);
        match (def.target, &expected.default) {
            (ResolvedDefaultTarget::Native(a), IntentTarget::Native(b)) => assert_eq!(a, *b),
            (
                ResolvedDefaultTarget::Container { catalog_index },
                IntentTarget::Container { key },
            ) => {
                assert!(container_key_eq(&catalog[catalog_index], key));
            }
            (a, b) => panic!("mismatch: {a:?} vs {b:?}"),
        }
    }

    // Overflow catalog (> 32 entries) preserves identical output as well.
    let mut big_catalog: Vec<Entry> = Vec::with_capacity(36);
    for i in 0..36 {
        let line = format!("img{i} prog{i}+web App {i}\n");
        big_catalog.extend(parse_catalog(line.as_bytes()).unwrap());
    }
    let big_expected = resolve_intent_for_kind(
        "/data0/spec.pdf",
        false,
        None,
        None,
        &cfg.intents,
        &big_catalog,
        &programs,
    );
    let big_env = IntentCatalog {
        bindings: &cfg.intents,
        catalog: &big_catalog,
        programs: &programs,
    };
    resolve_intent_for_kind_into(
        "/data0/spec.pdf",
        false,
        None,
        None,
        big_env,
        &mut scratch,
        &mut pooled,
    );
    assert_eq!(pooled, big_expected);

    // sanitize_open_filename_into & describe_binary_preview_into exact parity.
    let mut san_buf = String::with_capacity(128);
    let long_pdf = format!("/ntfs0/{}.pdf", "z".repeat(130));
    let long_dot = format!("/ntfs0/{}..pdf", "a".repeat(93));
    for sample in [
        "/data0/Pictures/Screenshots/my shot (1).png",
        "vol0:/dir/.hidden.txt",
        "/ram/a;rm -rf /.html",
        "/ntfs0/_DSC1234.jpg",
        "/ntfs0/-report.pdf",
        "/ntfs0/(2026) photo.png",
        "/ntfs0/Снимок экрана.png",
        &long_pdf,
        &long_dot,
    ] {
        let expected = sanitize_open_filename(sample).unwrap();
        sanitize_open_filename_into(sample, &mut san_buf).unwrap();
        assert_eq!(san_buf, expected, "sample={sample}");
    }

    let png_ihdr =
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x07\x80\x00\x00\x04\x38\x08\x06\x00\x00\x00";
    let mut preview_buf = String::with_capacity(2048);
    for (p, m, bytes) in [
        ("/data0/shot.png", MediaType::ImagePng, png_ihdr.as_slice()),
        (
            "/ram/app.elf",
            MediaType::ElfBinary,
            b"\x7fELF\x02\x01\x01\x00\0\0\0\0\0\0\0\0\x02\0\x3e\0".as_slice(),
        ),
        (
            "/data0/doc.pdf",
            MediaType::Pdf,
            b"%PDF-1.7\n1 0 obj".as_slice(),
        ),
        (
            "/data0/clip.mp4",
            MediaType::VideoMp4,
            b"\0\0\0\x18ftypisom\0\0\x02\0".as_slice(),
        ),
    ] {
        let expected = describe_binary_preview(p, m, 4096, bytes);
        describe_binary_preview_into(p, m, 4096, bytes, &mut preview_buf);
        assert_eq!(preview_buf, expected);
    }

    // Warm intent pool once across test cases, then verify 0 heap allocs across hot paths.
    for &(path, is_dir, magic, verb) in &test_cases {
        resolve_intent_for_kind_into(
            path,
            is_dir,
            magic,
            verb,
            intent_env,
            &mut scratch,
            &mut pooled,
        );
    }

    let (_, alloc_detect, _) = measure_allocs(|| {
        for i in 0..2_000 {
            let (p, _, magic, _) = test_cases[i % test_cases.len()];
            black_box(MediaType::detect(p, magic));
        }
    });
    assert_eq!(alloc_detect, 0, "MediaType::detect allocated");

    let (_, alloc_def, _) = measure_allocs(|| {
        for i in 0..1_000 {
            let (p, is_dir, magic, verb) = test_cases[i % test_cases.len()];
            black_box(resolve_default_intent_for_kind(
                p,
                is_dir,
                magic,
                verb,
                &cfg.intents,
                &catalog,
                &programs,
            ));
        }
    });
    assert_eq!(alloc_def, 0, "resolve_default_intent_for_kind allocated");

    let (_, alloc_into, _) = measure_allocs(|| {
        for i in 0..500 {
            let (p, is_dir, magic, verb) = test_cases[i % test_cases.len()];
            resolve_intent_for_kind_into(
                p,
                is_dir,
                magic,
                verb,
                intent_env,
                &mut scratch,
                &mut pooled,
            );
        }
    });
    assert_eq!(alloc_into, 0, "resolve_intent_for_kind_into allocated");

    let (_, alloc_san, _) = measure_allocs(|| {
        for _ in 0..1_000 {
            sanitize_open_filename_into("/ntfs0/(2026) Screen Shot Final_v2.PNG", &mut san_buf)
                .unwrap();
        }
    });
    assert_eq!(alloc_san, 0, "sanitize_open_filename_into allocated");

    let (_, alloc_prev, _) = measure_allocs(|| {
        for _ in 0..500 {
            describe_binary_preview_into(
                "/data0/shot.png",
                MediaType::ImagePng,
                4096,
                png_ihdr,
                &mut preview_buf,
            );
        }
    });
    assert_eq!(alloc_prev, 0, "describe_binary_preview_into allocated");
}

#[test]
fn system_config_parity_lookup_reload_and_zero_alloc_hotpaths() {
    for include_profiles in [false, true] {
        let cfg = build_stream_config(include_profiles);
        let enc_owned = cfg.encode().unwrap();
        let mut enc_into = Vec::new();
        cfg.encode_into(&mut enc_into).unwrap();
        assert_eq!(enc_into, enc_owned);

        let mut body = String::new();
        let mut enc_scratch = Vec::new();
        cfg.encode_with_scratch_into(&mut body, &mut enc_scratch)
            .unwrap();
        assert_eq!(enc_scratch, enc_owned);
        assert_eq!(body.as_bytes(), &enc_owned[12..]);

        let decoded = SystemConfig::decode(&enc_owned).unwrap();
        assert_eq!(decoded, cfg);
        assert_eq!(
            SystemConfig::lookup_encoded_value(&enc_owned, "vr.fps").unwrap(),
            Some("120")
        );
        assert_eq!(
            SystemConfig::lookup_encoded_value(&enc_owned, "gpu.mode").unwrap(),
            Some("native")
        );
        assert_eq!(
            SystemConfig::lookup_encoded_value(&enc_owned, "missing.key").unwrap(),
            None
        );
    }

    // Shrinking reload then growing reload preserves exact state and rejects malformed CRC/lines cleanly.
    let small_cfg = SystemConfig {
        dock: DockItems::earlier(),
        ..SystemConfig::default()
    };
    let large_cfg = build_stream_config(false);
    let raw_small = small_cfg.encode().unwrap();
    let raw_large = large_cfg.encode().unwrap();
    let mut target = SystemConfig::default();
    target.decode_into(&raw_large).unwrap();
    assert_eq!(target, large_cfg);

    let mut bad_crc = raw_small.clone();
    bad_crc[10] ^= 0xFF;
    assert!(target.decode_into(&bad_crc).is_err());
    assert_eq!(
        target, large_cfg,
        "failed CRC must preserve target untouched"
    );

    target.decode_into(&raw_small).unwrap();
    assert_eq!(target, small_cfg);
    target.decode_into(&raw_large).unwrap();
    assert_eq!(target, large_cfg);

    // Mid-file parse failure leaves clean default state instead of partial settings.
    let broken_body = b"vr.fps=120\nmalformed_line_without_equals\n";
    let mut broken_file = MAGIC.to_vec();
    broken_file.extend_from_slice(&crc32_ieee(broken_body).to_le_bytes());
    broken_file.extend_from_slice(broken_body);
    assert_eq!(
        target.decode_into(&broken_file),
        Err("malformed system config line")
    );
    assert_eq!(target, SystemConfig::default());
    assert_eq!(
        SystemConfig::lookup_encoded_value(&broken_file, "vr.fps"),
        Err("malformed system config line")
    );

    // Zero-alloc container key equality vs prefix-trap keys.
    let cat = parse_catalog(
        b"venus chrome+web+render=venus+nvenc+vrbus+openvr=opencomposite+home=0123456789abcdef0123456789abcdef ChromeVR\n\
          desktop calc Calculator\n",
    )
    .unwrap();
    let full_key = container_key(&cat[0]);
    let mut streamed_key = String::new();
    write_container_key(&cat[0], &mut streamed_key).unwrap();
    assert_eq!(streamed_key, full_key);
    assert!(container_key_eq(&cat[0], &full_key));
    assert!(!container_key_eq(
        &cat[0],
        "venus/chrome+venus+vrbus+opencomposite2"
    ));
    assert!(!container_key_eq(&cat[0], "venus/chrome"));
    assert!(container_key_eq(&cat[1], "desktop/calc"));

    // Steady-state 0-allocation proofs.
    let cfg_hot = build_stream_config(false);
    let cat_query = parse_catalog(
        b"pkg0 app0+web+render=venus+home=0123456789abcdef0123456789abcdef App0\n\
          desktop calc Calculator\n",
    )
    .unwrap();
    let (_, alloc_queries, _) = measure_allocs(|| {
        for i in 0..2_000 {
            let e = &cat_query[i & 1];
            black_box((
                cfg_hot.default_temporary(e),
                cfg_hot.container_boot_on_start(e),
            ));
        }
    });
    assert_eq!(
        alloc_queries, 0,
        "default_temporary / container_boot_on_start allocated"
    );

    let raw_hot = cfg_hot.encode().unwrap();
    let (_, alloc_lookup, _) = measure_allocs(|| {
        for _ in 0..1_000 {
            black_box(SystemConfig::lookup_encoded_value(&raw_hot, "gpu.mode").unwrap());
        }
    });
    assert_eq!(alloc_lookup, 0, "lookup_encoded_value allocated");

    let mut enc_vec = Vec::with_capacity(4096);
    cfg_hot.encode_into(&mut enc_vec).unwrap();
    let (_, alloc_enc_into, _) = measure_allocs(|| {
        for _ in 0..500 {
            cfg_hot.encode_into(&mut enc_vec).unwrap();
        }
    });
    assert_eq!(alloc_enc_into, 0, "encode_into allocated");

    // Even with profiles & apps, encode_with_scratch_into + decode_into without Zone::find (or
    // with reused dock/profiles) check stream allocations cleanly.
    let mut cfg_no_tz = build_stream_config(true);
    cfg_no_tz.set_zone(None);
    cfg_no_tz.dock = DockItems::earlier();
    cfg_no_tz.hotkeys.clear();
    cfg_no_tz.hotkeys_custom = false;
    let mut scratch_body = String::with_capacity(4096);
    cfg_no_tz
        .encode_with_scratch_into(&mut scratch_body, &mut enc_vec)
        .unwrap();
    let (_, alloc_enc_scratch, _) = measure_allocs(|| {
        for _ in 0..500 {
            cfg_no_tz
                .encode_with_scratch_into(&mut scratch_body, &mut enc_vec)
                .unwrap();
        }
    });
    assert_eq!(alloc_enc_scratch, 0, "encode_with_scratch_into allocated");

    let mut cfg_reused = SystemConfig::default();
    cfg_reused.decode_into(&raw_hot).unwrap();
    let (_, alloc_dec_reused, _) = measure_allocs(|| {
        for _ in 0..500 {
            cfg_reused.decode_into(&raw_hot).unwrap();
        }
    });
    assert_eq!(alloc_dec_reused, 0, "decode_into allocated");
}

#[test]
#[ignore]
fn abab_release_benchmark_shader_intent_config() {
    fn bench<R>(iters: usize, mut f: impl FnMut(usize) -> R) -> (f64, usize, usize) {
        for i in 0..16 {
            black_box(f(i));
        }
        ALLOC_COUNT.with(|c| c.set(0));
        ALLOC_BYTES.with(|b| b.set(0));
        TRACK_ALLOCS.with(|a| a.set(true));
        let start = Instant::now();
        for i in 0..iters {
            black_box(f(i));
        }
        let ns = start.elapsed().as_nanos() as f64 / iters as f64;
        TRACK_ALLOCS.with(|a| a.set(false));
        (ns, ALLOC_COUNT.with(Cell::get), ALLOC_BYTES.with(Cell::get))
    }

    fn report_abab<A, B>(
        label: &str,
        iters: usize,
        mut a_fn: impl FnMut(usize) -> A,
        mut b_fn: impl FnMut(usize) -> B,
    ) {
        let a1 = bench(iters, &mut a_fn);
        let b1 = bench(iters, &mut b_fn);
        let a2 = bench(iters, &mut a_fn);
        let b2 = bench(iters, &mut b_fn);
        let a_ns = a1.0.min(a2.0);
        let b_ns = b1.0.min(b2.0);
        let speedup = a_ns / b_ns.max(0.01);
        println!(
            "{label}: BEFORE={a_ns:.1} ns/op ({} allocs, {} B) | AFTER={b_ns:.1} ns/op ({} allocs, {} B) | speedup={speedup:.2}x",
            a1.1, a1.2, b1.1, b1.2
        );
    }

    // 1. ShaderPackStore
    let (store, m75, p75) = build_populated_store(16);
    let raw_store = store.encode().unwrap();
    let warnings = vec![String::from("bank 1 stale checksum")];
    let mut store_enc_buf = Vec::with_capacity(raw_store.len() + 64);
    let mut store_dec_buf = ShaderPackStore::new(store.pinned_compiler_id);
    store_dec_buf.decode_into(&raw_store).unwrap();
    let mut json_buf = String::with_capacity(4096);

    let (m_ns, m_ac, m_ab) = bench(5_000, |_| m75.validate_invariants().unwrap());
    println!("shader validate_invariants (now in-place): {m_ns:.1} ns/op, {m_ac} allocs, {m_ab} B");
    let (v_ns, v_ac, v_ab) = bench(2_000, |_| {
        verify_pack_manifest_and_archive(&m75, &p75).unwrap()
    });
    println!(
        "shader verify_pack_manifest_and_archive (now in-place): {v_ns:.1} ns/op, {v_ac} allocs, {v_ab} B"
    );

    report_abab(
        "shader store encode vs encode_into",
        2_000,
        |_| store.encode().unwrap(),
        |_| store.encode_into(&mut store_enc_buf).unwrap(),
    );
    report_abab(
        "shader store decode vs decode_ref",
        2_000,
        |_| ShaderPackStore::decode(&raw_store).unwrap(),
        |_| ShaderPackStore::decode_ref(&raw_store).unwrap(),
    );
    report_abab(
        "shader store decode vs decode_into",
        2_000,
        |_| ShaderPackStore::decode(&raw_store).unwrap(),
        |_| store_dec_buf.decode_into(&raw_store).unwrap(),
    );
    report_abab(
        "shader store to_status_json vs write_status_json",
        5_000,
        |_| store.to_status_json(Some(0), 0, 1, Some("bank 1 degraded"), &warnings),
        |_| {
            store.write_status_json(
                Some(0),
                0,
                1,
                Some("bank 1 degraded"),
                &warnings,
                &mut json_buf,
            )
        },
    );

    // 2. Intent
    let paths = [
        "/data0/Pictures/shot.PNG",
        "/ntfs0/song.FLAC",
        "/ram/main.RS",
        "vol0:/notes/readme.MD",
        "/data0/doc.ODT",
        "/ram/noext_png",
        "/ram/noext_txt",
        "/ram/noext_bin",
    ];
    let png_magic: &[u8] =
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x07\x80\x00\x00\x04\x38\x08\x06\x00\x00\x00";
    let (d_ns, d_ac, d_ab) = bench(20_000, |i| {
        let p = paths[i % paths.len()];
        let magic = match i % paths.len() {
            5 => Some(png_magic),
            6 => Some(b"hello world\n".as_slice()),
            7 => Some([0u8, 0xff, 0x01, 0x02].as_slice()),
            _ => None,
        };
        MediaType::detect(p, magic)
    });
    println!("intent MediaType::detect (now in-place): {d_ns:.1} ns/op, {d_ac} allocs, {d_ab} B");

    let catalog = parse_catalog(
        b"venus chrome+web+render=venus Chrome\n\
          music audacious Audacious\n\
          office writer Writer\n\
          files ranger Ranger\n\
          code nvim Neovim\n\
          media mpv+audio+render=venus MPV\n\
          vrbs steam+web+render=venus+nvenc+vrbus+openvr=opencomposite Beat Saber\n\
          calc galculator Calculator\n",
    )
    .unwrap();
    let programs = [
        ProgramTypes::new(
            "venus",
            "chrome",
            Some("x-scheme-handler/https\ntext/html\nimage/png\napplication/pdf\n"),
        ),
        ProgramTypes::new("music", "audacious", Some("audio/x-flac\naudio/mpeg\n")),
        ProgramTypes::new(
            "office",
            "writer",
            Some("application/vnd.oasis.opendocument.text\n"),
        ),
        ProgramTypes::new("media", "mpv", Some("video/mp4\naudio/x-flac\n")),
    ];
    let cfg = build_stream_config(true);
    let mut scratch = IntentScratch::new();
    let mut pooled = IntentResolution {
        media: MediaType::Binary,
        verb: IntentVerb::View,
        default: IntentTarget::Native(NativeHandler::FilesPreview),
        is_user_override: false,
        candidates: Vec::with_capacity(16),
    };
    let resolve_paths = [
        "/data0/Pictures/shot.PNG",
        "/ntfs0/song.FLAC",
        "/data0/report.PDF",
        "/ram/notes.TXT",
    ];
    let intent_env = IntentCatalog {
        bindings: &cfg.intents,
        catalog: &catalog,
        programs: &programs,
    };
    for p in resolve_paths {
        resolve_intent_for_kind_into(p, false, None, None, intent_env, &mut scratch, &mut pooled);
    }

    report_abab(
        "intent resolve_intent_for_kind vs resolve_intent_for_kind_into",
        5_000,
        |i| {
            let p = resolve_paths[i & 3];
            resolve_intent_for_kind(p, false, None, None, &cfg.intents, &catalog, &programs)
        },
        |i| {
            let p = resolve_paths[i & 3];
            resolve_intent_for_kind_into(
                p,
                false,
                None,
                None,
                intent_env,
                &mut scratch,
                &mut pooled,
            );
        },
    );
    report_abab(
        "intent resolve_intent_for_kind vs resolve_default_intent_for_kind",
        5_000,
        |i| {
            let p = resolve_paths[i & 3];
            resolve_intent_for_kind(p, false, None, None, &cfg.intents, &catalog, &programs)
        },
        |i| {
            let p = resolve_paths[i & 3];
            resolve_default_intent_for_kind(p, false, None, None, &cfg.intents, &catalog, &programs)
        },
    );

    let mut san_buf = String::with_capacity(128);
    report_abab(
        "intent sanitize_open_filename vs sanitize_open_filename_into",
        10_000,
        |_| sanitize_open_filename("/ntfs0/(2026) Screen Shot Final_v2.PNG").unwrap(),
        |_| {
            sanitize_open_filename_into("/ntfs0/(2026) Screen Shot Final_v2.PNG", &mut san_buf)
                .unwrap()
        },
    );

    let mut prev_buf = String::with_capacity(2048);
    report_abab(
        "intent describe_binary_preview vs describe_binary_preview_into",
        2_000,
        |_| describe_binary_preview("/data0/shot.png", MediaType::ImagePng, 4096, png_magic),
        |_| {
            describe_binary_preview_into(
                "/data0/shot.png",
                MediaType::ImagePng,
                4096,
                png_magic,
                &mut prev_buf,
            )
        },
    );

    // 3. SystemConfig
    let mut cfg_hot = build_stream_config(false);
    cfg_hot.set_zone(None);
    let raw_hot = cfg_hot.encode().unwrap();
    let mut cfg_enc_buf = Vec::with_capacity(4096);
    let mut cfg_dec_buf = SystemConfig::default();
    cfg_dec_buf.decode_into(&raw_hot).unwrap();
    let mut cfg_body = String::with_capacity(4096);
    let cfg_rich = build_stream_config(true);

    report_abab(
        "sys_cfg encode vs encode_into (main config)",
        5_000,
        |_| cfg_hot.encode().unwrap(),
        |_| cfg_hot.encode_into(&mut cfg_enc_buf).unwrap(),
    );
    report_abab(
        "sys_cfg encode vs encode_with_scratch_into (full w/ profiles+apps)",
        5_000,
        |_| cfg_rich.encode().unwrap(),
        |_| {
            cfg_rich
                .encode_with_scratch_into(&mut cfg_body, &mut cfg_enc_buf)
                .unwrap()
        },
    );
    report_abab(
        "sys_cfg decode vs decode_into",
        5_000,
        |_| SystemConfig::decode(&raw_hot).unwrap(),
        |_| cfg_dec_buf.decode_into(&raw_hot).unwrap(),
    );
    report_abab(
        "sys_cfg decode vs lookup_encoded_value",
        5_000,
        |_| SystemConfig::decode(&raw_hot).unwrap(),
        |_| SystemConfig::lookup_encoded_value(&raw_hot, "gpu.mode").unwrap(),
    );
    let cat_with_home = parse_catalog(
        b"venus chrome+web+render=venus+home=0123456789abcdef0123456789abcdef Chrome\n\
          desktop calc Calculator\n",
    )
    .unwrap();
    let (q_ns, q_ac, q_ab) = bench(20_000, |i| {
        let e = &cat_with_home[i & 1];
        (cfg.default_temporary(e), cfg.container_boot_on_start(e))
    });
    println!("sys_cfg container queries (now in-place): {q_ns:.1} ns/op, {q_ac} allocs, {q_ab} B");
}
