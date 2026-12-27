use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_runtime::app_model::{
    AppBackend, AppRecord, AppSource, CatalogIndex, ContainerProfile, ContainerTarget, LinuxIds,
    MAX_APP_RECORDS, MAX_CONTAINER_PROFILES, ResolvedLinuxPlacement, apply_saved_app_overrides,
    decode_app_field, decode_profile_field, encode_apps, encode_profiles, is_own_tool,
    is_windows_vm_profile, matches_linux_install, resolve_linux_catalog_entry,
    resolve_linux_placement, resolve_windows_placement, resolve_wine_app_launch,
    resolve_wine_placement, sanitize_id, synthesize_linux_catalog,
};
use cranos_runtime::clipboard::ClipboardPolicy;
use cranos_runtime::linux_app::{
    Entry, MAX_ENTRIES, OpenVrRuntime, WineLaunchSpec, format_catalog, format_catalog_into,
    format_entry, format_entry_into, parse, parse_entry_line, parse_into, replace_entry,
    scan_catalog,
};
use cranos_runtime::render::Backend;
use cranos_runtime::system_config::{LaunchPersistence, SystemConfig};

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = ALLOCS.try_with(|a| a.set(a.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = ALLOCS.try_with(|a| a.set(a.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING.try_with(|c| {
            if c.get() {
                let _ = ALLOCS.try_with(|a| a.set(a.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOCS.with(|a| a.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    COUNTING.with(|c| c.set(true));
    let out = f();
    COUNTING.with(|c| c.set(false));
    (out, ALLOCS.with(|a| a.get()), ALLOC_BYTES.with(|b| b.get()))
}

fn ref_encode_profiles(profiles: &[ContainerProfile]) -> String {
    let mut out = String::new();
    for p in profiles {
        out.push_str(&format!("profile.{}.label={}\n", p.id, p.label));
        out.push_str(&format!("profile.{}.image={}\n", p.id, p.image));
        out.push_str(&format!(
            "profile.{}.shared={}\n",
            p.id,
            if p.shared { "on" } else { "off" }
        ));
        if let Some(ref sg) = p.share_group {
            out.push_str(&format!("profile.{}.share_group={sg}\n", p.id));
        }
        out.push_str(&format!(
            "profile.{}.persistence={}\n",
            p.id,
            p.persistence.as_str()
        ));
        if let Some(ref hd) = p.home_dir {
            out.push_str(&format!("profile.{}.home_dir={hd}\n", p.id));
        }
        if let Some(id) = p.home {
            out.push_str(&format!("profile.{}.home={}\n", p.id, id.to_hex()));
        }
        if !p.mounts.is_empty() {
            let list: Vec<String> = p
                .mounts
                .iter()
                .map(|m| format!("{}={}:{}", m.alias, m.host_path, m.mode.as_str()))
                .collect();
            out.push_str(&format!("profile.{}.mounts={}\n", p.id, list.join(",")));
        }
        let mut caps: Vec<&str> = Vec::new();
        if p.web {
            caps.push("web");
        }
        if p.audio {
            caps.push("audio");
        }
        if p.vfs_ro {
            caps.push("vfs_ro");
        }
        if p.allow_grants {
            caps.push("grants");
        }
        if p.clipboard_policy == ClipboardPolicy::Auto {
            caps.push("clip_auto");
        }
        if p.nvenc {
            caps.push("nvenc");
        }
        if p.vrbus {
            caps.push("vrbus");
        }
        out.push_str(&format!("profile.{}.caps={}\n", p.id, caps.join(",")));
        if let Some(r) = p.render {
            let rs = match r {
                Backend::Venus => "venus",
                Backend::DirectGpu => "direct",
                Backend::Hardware => "hardware",
                Backend::Reference => "reference",
            };
            out.push_str(&format!("profile.{}.render={rs}\n", p.id));
        }
        if let Some(ovr) = p.openvr {
            let os = match ovr {
                OpenVrRuntime::OpenComposite => "opencomposite",
                OpenVrRuntime::SteamVr => "steamvr",
            };
            out.push_str(&format!("profile.{}.openvr={os}\n", p.id));
        }
        if p.memory_mib > 0 {
            out.push_str(&format!("profile.{}.ram={}\n", p.id, p.memory_mib));
        }
        if p.vcpus > 0 {
            out.push_str(&format!("profile.{}.vcpus={}\n", p.id, p.vcpus));
        }
        if !p.keep_memory {
            out.push_str(&format!("profile.{}.keep_memory=off\n", p.id));
        }
    }
    out
}

fn ref_encode_apps(apps: &[AppRecord]) -> String {
    let mut out = String::new();
    for a in apps {
        out.push_str(&format!("app.{}.label={}\n", a.id, a.label));
        out.push_str(&format!("app.{}.source={}\n", a.id, a.source.as_str()));
        out.push_str(&format!("app.{}.backend={}\n", a.id, a.backend.as_str()));
        out.push_str(&format!(
            "app.{}.target={}\n",
            a.id,
            a.container_target.encode().unwrap()
        ));
        out.push_str(&format!("app.{}.cmd={}\n", a.id, a.command));
        if let Some(ref sid) = a.steam_app_id {
            out.push_str(&format!("app.{}.steam_appid={sid}\n", a.id));
        }
        if let Some(ref root) = a.library_root {
            out.push_str(&format!("app.{}.lib_root={root}\n", a.id));
        }
    }
    out
}

fn make_rich_catalog_bytes() -> Vec<u8> {
    let mut cfg = String::from("# CranOS catalog comment\r\n");
    for i in 0..MAX_ENTRIES {
        if i % 6 == 2 || i % 6 == 5 {
            cfg.push_str("#keep-memory=off\n");
        }
        if i == 1 || i == 7 {
            cfg.push_str("#group-home\n");
        }
        match i % 6 {
            0 => cfg.push_str(&format!(
                "desktop app{i}+web+audio+clip=auto+share=work+render=venus+mount=docs=/vol0/docs{i}:ro+home=dir:/vol0/homes/work App {i}\n"
            )),
            1 => cfg.push_str(&format!(
                "desktop app{i}+web+audio+clip=auto+share=work+render=venus+mount=docs=/vol0/docs{i}:cow App {i}\n"
            )),
            2 => cfg.push_str(&format!(
                "vr game{i}+web+audio+render=venus+nvenc+vrbus+openvr=opencomposite+ram=4096+vcpus=4 VR Game {i}\n"
            )),
            3 => cfg.push_str(&format!(
                "pkg_media player{i}+audio+vfs=ro+grants=off+ram=auto+vcpus=auto Media {i}\n"
            )),
            4 => {
                let hex = format!("{i:032x}");
                cfg.push_str(&format!(
                    "winbox tool{i}+web+ports=8000-8010+render=gpu+home={hex} Tool {i}\n"
                ));
            }
            _ => cfg.push_str(&format!(
                "directbox vr{i}+web+render=direct+vr=192.168.1.{}:9950:9951-9954+openvr=steamvr Direct {i}\n",
                10 + i
            )),
        }
    }
    cfg.into_bytes()
}

#[test]
fn linux_cfg_parse_scan_format_and_scripts_match_bit_for_bit() {
    let raw = make_rich_catalog_bytes();
    let parsed = parse(&raw).expect("valid 32-entry rich LINUX.CFG");
    assert_eq!(parsed.len(), MAX_ENTRIES);

    // `parse_into` reuses buffer and matches `parse`.
    let mut reused = Vec::new();
    parse_into(&raw, &mut reused).unwrap();
    assert_eq!(reused, parsed);

    // `scan_catalog` visits the exact same entries in order with identical owned projections.
    let mut scanned = Vec::new();
    scan_catalog(&raw, |b| {
        assert_eq!(b.to_owned_entry(), parsed[scanned.len()]);
        scanned.push(b.to_owned_entry());
        Ok(())
    })
    .unwrap();
    assert_eq!(scanned, parsed);

    // `format_catalog` & `format_catalog_into` serialize identically and preserve #keep-memory=off and #group-home.
    let formatted = format_catalog(&parsed).unwrap();
    let mut formatted_into = String::from("stale");
    format_catalog_into(&parsed, &mut formatted_into).unwrap();
    assert_eq!(formatted_into, formatted);
    assert!(formatted.contains("#keep-memory=off\n"));
    assert!(formatted.contains("#group-home\n"));
    assert_eq!(parse(formatted.as_bytes()).unwrap(), parsed);

    for e in &parsed {
        let one = format_entry(e);
        let mut one_into = String::new();
        format_entry_into(e, &mut one_into);
        assert_eq!(one_into, one);

        let mut single_line_script = String::new();
        e.write_script_with_open_file_into(Some("open/doc_1.pdf"), &mut single_line_script);
        assert_eq!(
            single_line_script,
            e.script_with_open_file(Some("open/doc_1.pdf"))
        );

        let mut grant_script = String::new();
        e.write_script_with_open_file_into(Some("/grants/42/it's safe.txt"), &mut grant_script);
        assert_eq!(
            grant_script,
            e.script_with_open_file(Some("/grants/42/it's safe.txt"))
        );
    }

    // `wine_launch` script formatting + `format_catalog` rejection when wine_launch is set.
    let mut wine_entry = parsed[0].clone();
    wine_entry = wine_entry
        .with_wine_launch(WineLaunchSpec {
            exe: String::from("/host/winapp/O'Brien/App.exe"),
            workdir: Some(String::from("/host/winapp/O'Brien")),
            args: vec![String::from("-vr"), String::from("it's")],
        })
        .unwrap();
    let mut wine_script = String::new();
    wine_entry.write_script_with_open_file_into(None, &mut wine_script);
    assert_eq!(wine_script, wine_entry.script_with_open_file(None));
    assert!(wine_script.contains("'/host/winapp/O'\"'\"'Brien/App.exe'"));
    assert!(wine_script.contains("'/host/winapp/O'\"'\"'Brien'"));
    assert_eq!(
        format_catalog(&[wine_entry]),
        Err("Linux catalog round-trip mismatch")
    );

    // `replace_entry` keeps container share-group invariants intact without cloning Entry.
    let mut updated = parsed.clone();
    let mut replacement = updated[1].clone();
    replacement.keep_memory = false;
    replacement.home_dir = Some(String::from("/vol0/homes/work_v2"));
    replace_entry(&mut updated, 1, replacement);
    assert_eq!(updated[0].home_dir.as_deref(), Some("/vol0/homes/work_v2"));
    assert!(!updated[0].keep_memory);

    // Malformed & security lines reject identically on both `parse` and `scan_catalog`.
    for bad in [
        b"desktop a".as_slice(),
        b"desktop a+unknown A",
        b"desktop a+audio+audio A",
        b"desktop a+ram=100 A",
        b"desktop a+vcpus=0 A",
        b"desktop a+nvenc A",
        b"desktop a+home=dir:/vol0 A", // partition root not allowed
        b"desktop a+home=dir:/esp0/EFI/cranos/token A",
        b"desktop a+mount=m=/esp0/WIFI.KEY:ro A",
        b"#group-home\ndesktop a+share=work A",
        b"#group-home\ndesktop a+share=work+home=dir:/vol0/homes/a A",
    ] {
        let e1 = parse(bad).unwrap_err();
        let e2 = scan_catalog(bad, |_| Ok(())).unwrap_err();
        assert_eq!(e1, e2, "error mismatch for {bad:?}");
    }

    // `parse_entry_line` parses single valid lines and rejects bad ones.
    let line = "vr game+web+audio+render=venus+nvenc+vrbus+openvr=opencomposite+ram=4096+vcpus=4 Beat Saber";
    let b = parse_entry_line(line).unwrap();
    assert_eq!(b.image, "vr");
    assert_eq!(b.program, "game");
    assert_eq!(b.label, "Beat Saber");
    assert_eq!(b.memory_mib, 4096);
    assert_eq!(b.vcpus, 4);
    assert!(parse_entry_line("vr game+badopt Beat").is_err());
}

fn make_200_app_dataset() -> (Vec<ContainerProfile>, Vec<AppRecord>, Vec<Entry>) {
    let entries = parse(&make_rich_catalog_bytes()).unwrap();
    let cfg = SystemConfig::default();
    let mut ids = LinuxIds::new(&cfg);
    let (mut profiles, mut apps) = synthesize_linux_catalog(&entries, &mut ids);

    let win_profile = ContainerProfile {
        id: String::from("win11_shared_prof"),
        label: String::from("Windows 11 Shared"),
        image: String::from("Win11_24H2.img"),
        shared: true,
        share_group: None,
        persistence: LaunchPersistence::Saved,
        home: None,
        home_dir: None,
        mounts: Vec::new(),
        web: true,
        audio: true,
        vfs_ro: false,
        allow_grants: true,
        clipboard_policy: ClipboardPolicy::Manual,
        render: None,
        nvenc: false,
        vrbus: false,
        openvr: None,
        memory_mib: 4096,
        vcpus: 4,
        keep_memory: true,
    };
    profiles.push(win_profile);

    // Ensure MAX_CONTAINER_PROFILES <= 32 works cleanly too, and expand apps up to 200 items
    // for CatalogIndex & filter/lookup scale benchmarks (plus test >= 64 char Linux IDs).
    while apps.len() < 200 {
        let idx = apps.len();
        match idx % 3 {
            0 => {
                let target_pid = profiles[idx % (profiles.len() - 1)].id.clone();
                let entry_ref = &entries[idx % entries.len()];
                apps.push(AppRecord {
                    id: format!("linux_extra_{}_{idx}", entry_ref.program()),
                    label: format!("Extra Linux App {idx}"),
                    source: AppSource::Linux,
                    command: String::from(entry_ref.program()),
                    backend: AppBackend::LinuxContainer,
                    container_target: ContainerTarget::Assigned(target_pid),
                    steam_app_id: None,
                    library_root: None,
                });
            }
            1 => apps.push(AppRecord {
                id: format!("win_steam_{}", 620_000 + idx),
                label: format!("VR Rhythm Game {idx}"),
                source: AppSource::Windows,
                command: format!("/ntfs2/steamwin/steamapps/common/Game{idx}/Game.exe"),
                backend: AppBackend::LinuxWine,
                container_target: ContainerTarget::AnyShared,
                steam_app_id: Some(format!("{}", 620_000 + idx)),
                library_root: Some(String::from("/ntfs2/steamwin")),
            }),
            _ => apps.push(AppRecord {
                id: format!("win11_app_{idx}"),
                label: format!("Windows Tool {idx}"),
                source: AppSource::Windows,
                command: format!(r"C:\Apps\Tool{idx}\tool.exe"),
                backend: AppBackend::Windows11Vm,
                container_target: if idx % 6 == 2 {
                    ContainerTarget::Assigned(String::from("win11_shared_prof"))
                } else {
                    ContainerTarget::Dedicated
                },
                steam_app_id: None,
                library_root: None,
            }),
        }
    }

    (profiles, apps, entries)
}

#[test]
fn app_model_encode_decode_catalog_index_and_overrides_parity() {
    let (profiles, mut apps, entries) = make_200_app_dataset();
    assert!(profiles.len() <= MAX_CONTAINER_PROFILES);
    assert_eq!(apps.len(), 200);

    // 1. encode_profiles & encode_apps exact parity vs naive format! oracle (bounded at MAX_APP_RECORDS=128).
    let mut enc_p = String::new();
    encode_profiles(&profiles, &mut enc_p).unwrap();
    assert_eq!(enc_p, ref_encode_profiles(&profiles));

    let mut decoded_p = Vec::new();
    for line in enc_p.lines() {
        let (k, v) = line.split_once('=').unwrap();
        let rest = k.strip_prefix("profile.").unwrap();
        assert!(decode_profile_field(&mut decoded_p, rest, v).unwrap());
    }
    // Every field encoded by `encode_profiles` decodes identically to `origin/main`, and
    // explicit `share_group`/`render` + clearing empty values round-trip cleanly.
    for (got, orig) in decoded_p.iter().zip(profiles.iter()) {
        assert_eq!(got.id, orig.id);
        assert_eq!(got.label, orig.label);
        assert_eq!(got.image, orig.image);
        assert_eq!(got.shared, orig.shared);
        assert_eq!(
            got.share_group,
            orig.share_group
                .clone()
                .or_else(|| Some(String::from("desktop")))
        );
        assert_eq!(got.persistence, orig.persistence);
        assert_eq!(got.home_dir, orig.home_dir);
        assert_eq!(got.home, orig.home);
        assert_eq!(got.mounts, orig.mounts);
        assert_eq!(got.web, orig.web);
        assert_eq!(got.audio, orig.audio);
        assert_eq!(got.vfs_ro, orig.vfs_ro);
        assert_eq!(got.allow_grants, orig.allow_grants);
        assert_eq!(got.clipboard_policy, orig.clipboard_policy);
        assert_eq!(got.render, orig.render.or(Some(Backend::Venus)));
        assert_eq!(got.nvenc, orig.nvenc);
        assert_eq!(got.vrbus, orig.vrbus);
        assert_eq!(got.openvr, orig.openvr);
        assert_eq!(got.memory_mib, orig.memory_mib);
        assert_eq!(got.vcpus, orig.vcpus);
        assert_eq!(got.keep_memory, orig.keep_memory);
    }
    assert_eq!(decoded_p[0], profiles[0]);
    assert!(decode_profile_field(&mut decoded_p, "pkg_media_player3.share_group", "").unwrap());
    assert!(decode_profile_field(&mut decoded_p, "pkg_media_player3.render", "none").unwrap());
    assert_eq!(decoded_p[2], profiles[2]);

    let apps_bounded = &apps[..MAX_APP_RECORDS];
    let mut enc_a = String::new();
    encode_apps(apps_bounded, &mut enc_a).unwrap();
    assert_eq!(enc_a, ref_encode_apps(apps_bounded));

    let mut decoded_a = Vec::new();
    for line in enc_a.lines() {
        let (k, v) = line.split_once('=').unwrap();
        let rest = k.strip_prefix("app.").unwrap();
        assert!(decode_app_field(&mut decoded_a, rest, v).unwrap());
    }
    assert_eq!(decoded_a, apps_bounded);

    // 2. A label never makes a program a tool of CranOS. is_windows_vm_profile parity.
    for e in &entries {
        let mut alt = e.clone();
        alt.label = String::from("Venus CHECK 1");
        assert!(!is_own_tool(alt.program()));
        alt.label = String::from("My App + Helper");
        assert!(!is_own_tool(alt.program()));
        assert!(!is_own_tool(e.program()));
    }
    for p in &profiles {
        let expect = p.image.eq_ignore_ascii_case("Win11_24H2.img");
        assert_eq!(is_windows_vm_profile(p), expect);
    }

    // 3. Long >= 64 char Linux IDs match identically with 0 allocs.
    let long_img = format!("pkg_{}", "a".repeat(44));
    let long_prog = "calculator_scientific";
    let sys_cfg = SystemConfig::default();
    let mut ids = LinuxIds::new(&sys_cfg);
    let long_id = ids.app_id(&long_img, long_prog);
    apps[50].id = long_id.clone();
    apps[50].source = AppSource::Linux;
    apps[50].command = String::from(long_prog);
    assert!(matches_linux_install(&apps[50], &long_img, long_prog));
    assert!(!matches_linux_install(&apps[50], "pkg_other", long_prog));

    // 4. CatalogIndex lookups & placements match scalar baselines 100% across all 200 apps.
    let index = CatalogIndex::build(&profiles, &apps, &entries);
    let empty_disc: Vec<(String, Vec<String>)> = Vec::new();
    for p in &profiles {
        assert_eq!(index.find_profile(&profiles, &p.id), Some(p));
    }
    assert_eq!(index.find_profile(&profiles, "missing_profile"), None);
    assert_eq!(
        index
            .find_linux_app(&apps, &long_img, long_prog)
            .map(|a| &a.id),
        Some(&long_id)
    );

    let mut filter_idx = Vec::new();
    index.filter_apps_into(
        &apps,
        Some(AppBackend::LinuxWine),
        Some(AppSource::Windows),
        "RHYTHM",
        &mut filter_idx,
    );
    let expected_filter: Vec<usize> = apps
        .iter()
        .enumerate()
        .filter(|(_, a)| {
            a.backend == AppBackend::LinuxWine
                && a.source == AppSource::Windows
                && a.label.to_ascii_lowercase().contains("rhythm")
        })
        .map(|(i, _)| i)
        .collect();
    assert_eq!(filter_idx, expected_filter);

    for app in &apps {
        assert_eq!(index.find_app(&apps, &app.id), Some(app));
        if let Some(ref sid) = app.steam_app_id {
            assert_eq!(index.find_app_by_steam_id(&apps, sid), Some(app));
        }
        match app.backend {
            AppBackend::LinuxContainer => {
                let linear = resolve_linux_placement(app, &profiles, &entries, &empty_disc);
                let fast = resolve_linux_catalog_entry(app, &profiles, &entries, &empty_disc);
                let indexed =
                    index.resolve_linux_catalog_entry(app, &profiles, &entries, &empty_disc);
                assert_eq!(
                    fast.as_ref().map(|o| o.map(|(i, p)| (i, p.id.as_str()))),
                    indexed.as_ref().map(|o| o.map(|(i, p)| (i, p.id.as_str())))
                );
                match (linear, indexed) {
                    (
                        Ok(ResolvedLinuxPlacement::CatalogEntry {
                            catalog_index,
                            profile_id,
                            ..
                        }),
                        Ok(Some((fi, fp))),
                    ) => {
                        assert_eq!(fi, catalog_index);
                        assert_eq!(fp.id, profile_id);
                    }
                    (Ok(ResolvedLinuxPlacement::Synthesized { .. }), Ok(None)) => {}
                    (Err(_), Err(_)) => {}
                    (l, r) => panic!("placement mismatch for {}: {l:?} vs {r:?}", app.id),
                }
            }
            AppBackend::Windows11Vm => {
                let full = resolve_windows_placement(app, &profiles).unwrap();
                let fast = index.resolve_windows_target_ref(app, &profiles).unwrap();
                assert_eq!(fast.exe_path, full.exe_path);
                assert_eq!(fast.shared, full.shared);
                assert_eq!(fast.temporary, full.temporary);
                if let Some(prof) = fast.profile {
                    assert_eq!(prof.id, full.profile_id);
                }
            }
            AppBackend::LinuxWine => {
                if app.library_root.is_some() {
                    let wine = resolve_wine_app_launch(app).unwrap();
                    assert!(wine.spec.exe.starts_with("/host/winapp/"));
                    let wine_disc = vec![(
                        String::from("desktop"),
                        vec![String::from("wine"), String::from("steam")],
                    )];
                    assert!(resolve_wine_placement(app, &profiles, &entries, &wine_disc).is_ok());
                }
            }
            AppBackend::Native => {}
        }
    }

    // 5. Large-scale apply_saved_app_overrides (200 discovered + 200 saved w/ duplicates + unmounted + cross-source).
    let mut disc_fast = apps.clone();
    let mut disc_ref = apps.clone();
    let mut saved = Vec::new();
    for (i, app) in apps.iter().enumerate() {
        let mut s = app.clone();
        if i % 4 == 0 {
            s.container_target = ContainerTarget::Dedicated;
        }
        if i % 7 == 0 {
            s.source = AppSource::Native; // cross-source mismatch must be ignored
        }
        saved.push(s);
    }
    saved.push(AppRecord {
        id: sanitize_id("win_custom_unmounted_app"),
        label: String::from("Unmounted Game"),
        source: AppSource::Windows,
        command: String::from("/ntfs9/Game.exe"),
        backend: AppBackend::LinuxWine,
        container_target: ContainerTarget::AnyShared,
        steam_app_id: None,
        library_root: Some(String::from("/ntfs9")),
    });
    // Repeat custom entry with different target to verify duplicate saved item updates appended one!
    saved.push(AppRecord {
        id: sanitize_id("win_custom_unmounted_app"),
        label: String::from("Unmounted Game"),
        source: AppSource::Windows,
        command: String::from("/ntfs9/Game.exe"),
        backend: AppBackend::Windows11Vm,
        container_target: ContainerTarget::Dedicated,
        steam_app_id: None,
        library_root: Some(String::from("/ntfs9")),
    });

    apply_saved_app_overrides(&mut disc_fast, saved.clone());
    for s in saved {
        if let Some(existing) = disc_ref.iter_mut().find(|a| a.id == s.id) {
            if s.source == existing.source {
                match existing.source {
                    AppSource::Native => {}
                    AppSource::Linux => {
                        if matches!(
                            s.backend,
                            AppBackend::LinuxContainer | AppBackend::LinuxWine
                        ) {
                            existing.backend = s.backend;
                        }
                        existing.container_target = s.container_target;
                    }
                    AppSource::Windows => {
                        if matches!(s.backend, AppBackend::LinuxWine | AppBackend::Windows11Vm) {
                            existing.backend = s.backend;
                        }
                        existing.container_target = s.container_target;
                    }
                }
            }
        } else if s.source != AppSource::Native {
            disc_ref.push(s);
        }
    }
    assert_eq!(disc_fast, disc_ref);
}

#[test]
fn steady_state_zero_heap_allocations_across_catalog_lookups_and_cfg_scanning() {
    let (profiles, mut apps, entries) = make_200_app_dataset();
    // Include one >= 64 char Linux ID to prove long-ID lookup is also zero-alloc.
    let long_img = format!("pkg_{}", "z".repeat(44));
    let long_prog = "calculator_scientific";
    let long_id = LinuxIds::new(&SystemConfig::default()).app_id(&long_img, long_prog);
    apps[15].id = long_id.clone();
    apps[15].source = AppSource::Linux;
    apps[15].command = String::from(long_prog);

    let mut index = CatalogIndex::build(&profiles, &apps, &entries);
    // Warm up encode/format/script reusable buffers once outside measured window.
    let mut enc_p_buf = String::with_capacity(8192);
    let mut enc_a_buf = String::with_capacity(24 * 1024);
    let mut cfg_buf = String::with_capacity(8192);
    let mut entry_buf = String::with_capacity(256);
    let mut script_buf = String::with_capacity(1024);
    let mut target_buf = String::with_capacity(64);
    let mut filter_out = Vec::with_capacity(256);

    encode_profiles(&profiles, &mut enc_p_buf).unwrap();
    encode_apps(&apps[..MAX_APP_RECORDS], &mut enc_a_buf).unwrap();
    format_catalog_into(&entries, &mut cfg_buf).unwrap();
    format_entry_into(&entries[4], &mut entry_buf);
    entry_buf.clear();
    format_entry_into(&entries[2], &mut entry_buf);
    entries[2].write_script_with_open_file_into(Some("open/scene.txt"), &mut script_buf);
    let empty_disc: Vec<(String, Vec<String>)> = Vec::new();

    // Non-mount/non-dir-home 32-entry LINUX.CFG for pure 0-alloc scan_catalog verification.
    let mut fast_scan_cfg = String::with_capacity(4096);
    for i in 0..MAX_ENTRIES {
        if i % 4 == 0 {
            fast_scan_cfg.push_str("#keep-memory=off\n");
        }
        fast_scan_cfg.push_str(&format!(
            "vr prog{i}+web+audio+render=venus+nvenc+vrbus+openvr=opencomposite+ram=4096+vcpus=4+home={:032x} VR App {i}\n",
            i + 1
        ));
    }
    let single_line = "desktop firefox+web+audio+share=work+render=venus+ram=2048+vcpus=2 Firefox";

    let linux_app = apps
        .iter()
        .find(|a| a.backend == AppBackend::LinuxContainer && a.id != long_id)
        .unwrap();
    let win_app = apps
        .iter()
        .find(|a| a.backend == AppBackend::Windows11Vm)
        .unwrap();
    let wine_app = apps
        .iter()
        .find(|a| a.backend == AppBackend::LinuxWine && a.steam_app_id.is_some())
        .unwrap();
    let sid = wine_app.steam_app_id.as_deref().unwrap();

    let ((), allocs_lookup, bytes_lookup) = measure_allocs(|| {
        for round in 0..10_000usize {
            assert!(index.find_profile(&profiles, &profiles[0].id).is_some());
            assert!(index.find_app(&apps, &linux_app.id).is_some());
            assert!(index.find_app_by_steam_id(&apps, sid).is_some());
            assert!(index.find_linux_app(&apps, &long_img, long_prog).is_some());
            assert!(matches_linux_install(&apps[15], &long_img, long_prog));
            assert!(!is_own_tool(entries[round % entries.len()].program()));
            let _ = is_windows_vm_profile(profiles.last().unwrap());

            index.filter_apps_into(
                &apps,
                Some(AppBackend::LinuxWine),
                Some(AppSource::Windows),
                "rhythm",
                &mut filter_out,
            );
            assert!(!filter_out.is_empty());

            let _ = index
                .resolve_linux_catalog_entry(linux_app, &profiles, &entries, &empty_disc)
                .unwrap();
            let _ = index
                .resolve_windows_target_ref(win_app, &profiles)
                .unwrap();

            target_buf.clear();
            let _ = win_app.container_target.write_encoded(&mut target_buf);

            assert!(parse_entry_line(single_line).is_ok());
            let mut count = 0usize;
            scan_catalog(fast_scan_cfg.as_bytes(), |_| {
                count += 1;
                Ok(())
            })
            .unwrap();
            assert_eq!(count, MAX_ENTRIES);

            if round % 2_500 == 0 {
                index.rebuild(&profiles, &apps, &entries);
            }
        }
    });
    assert_eq!(
        allocs_lookup, 0,
        "steady-state lookups + scan_catalog performed {allocs_lookup} allocs ({bytes_lookup} B)"
    );

    let ((), allocs_encode, bytes_encode) = measure_allocs(|| {
        for _ in 0..2_000usize {
            enc_p_buf.clear();
            encode_profiles(&profiles, &mut enc_p_buf).unwrap();

            enc_a_buf.clear();
            encode_apps(&apps[..MAX_APP_RECORDS], &mut enc_a_buf).unwrap();

            entry_buf.clear();
            format_entry_into(&entries[2], &mut entry_buf);
            entry_buf.clear();
            format_entry_into(&entries[4], &mut entry_buf);

            script_buf.clear();
            entries[2].write_script_with_open_file_into(Some("open/scene.txt"), &mut script_buf);
        }
    });
    assert_eq!(
        allocs_encode, 0,
        "steady-state encode/script *_into performed {allocs_encode} allocs ({bytes_encode} B)"
    );

    let mut no_mount_entries = parse(fast_scan_cfg.as_bytes()).unwrap();
    cfg_buf.clear();
    format_catalog_into(&no_mount_entries, &mut cfg_buf).unwrap();
    let ((), allocs_cfg, bytes_cfg) = measure_allocs(|| {
        for _ in 0..2_000usize {
            cfg_buf.clear();
            format_catalog_into(&no_mount_entries, &mut cfg_buf).unwrap();
            parse_into(fast_scan_cfg.as_bytes(), &mut no_mount_entries).unwrap();
        }
    });
    assert_eq!(
        allocs_cfg, 0,
        "steady-state format_catalog_into + parse_into reuse performed {allocs_cfg} allocs ({bytes_cfg} B)"
    );
}
