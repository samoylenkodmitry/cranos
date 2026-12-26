// Byte-for-byte parity, 500+ adversarial security/boundary probes, thread-isolated
// `(0, 0, 0)` steady-state zero-allocation proofs (10,000 ops), and paired `--release`
// ABAB benchmarks across `app_model`, `app_catalog_policy`, and `system_tray` (`owner`,
// `hotkeys`, `tray`, `decorations`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrd};
use std::time::Instant;

use cranos_runtime::app_catalog_policy::{
    AppCatalog, AppDescriptorInput, AppOrigin, CanonicalAppId, CatalogPolicySnapshot,
    ContainerGroup, ContainerGroupId, ContainerPlacement, MAX_BOOT_AUTOSTART_APPS,
    MAX_CONTAINER_GROUPS, RuntimeKind, decode_or_default, decode_policy_snapshot,
    decode_policy_snapshot_into,
};
use cranos_runtime::app_model::{
    AppBackend, AppRecord, AppSource, CatalogIndex, ContainerProfile, ContainerTarget, LinuxIds,
    MAX_APP_RECORDS, ResolvedWindowsPlacement, encode_apps, encode_profiles,
    is_demo_or_combo_entry, normalize_windows_image_path_into, resolve_windows_placement,
    shares_home, synthesize_linux_catalog, write_windows_overlay_id_into,
};
use cranos_runtime::focus_contract::{FocusSnapshot, HostWindowId, RunId, WindowKind};
use cranos_runtime::hotkeys::{HotkeyChord, HotkeyModifiers, default_hotkeys};
use cranos_runtime::linux_app::parse as parse_linux_cfg;
use cranos_runtime::system_config::{LaunchPersistence, SystemConfig};
use cranos_runtime::system_tray::{
    AppHotkeyRequest, DecorationCapabilities, DecorationPolicy, DecorationPreference,
    DecorationRegistry, DesktopOwner, GlobalHotkeyBroker, HotkeyConflictDiagnostic,
    HotkeyDispatchTarget, HotkeyError, HotkeySnapshotEntry, MAX_GLOBAL_TRAY_ITEMS,
    MAX_RECENT_INVOCATIONS, MAX_TRAY_MENU_ENTRIES, MAX_USER_OVERRIDES, SystemTrayRegistry,
    TrayIcon, TrayItemSpec, TrayMenuEntry, TrayStatus, UserHotkeyOverride, decode_overrides,
    encode_overrides,
};

struct CountingAlloc;

static COUNT_ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static ALLOC_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    static IN_MEASURE: Cell<bool> = const { Cell::new(false) };
    static IN_HOOK: Cell<bool> = const { Cell::new(false) };
}

fn thread_is_measuring() -> bool {
    if !COUNT_ACTIVE.load(AtomicOrd::Relaxed) {
        return false;
    }
    IN_HOOK
        .try_with(|h| {
            if h.get() {
                return false;
            }
            h.set(true);
            let active = IN_MEASURE.try_with(|m| m.get()).unwrap_or(false);
            h.set(false);
            active
        })
        .unwrap_or(false)
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if thread_is_measuring() {
            ALLOC_CALLS.fetch_add(1, AtomicOrd::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), AtomicOrd::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if thread_is_measuring() {
            ALLOC_CALLS.fetch_add(1, AtomicOrd::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), AtomicOrd::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if thread_is_measuring() {
            ALLOC_CALLS.fetch_add(1, AtomicOrd::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, AtomicOrd::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    IN_HOOK.with(|h| h.set(false));
    IN_MEASURE.with(|m| m.set(true));
    ALLOC_CALLS.store(0, AtomicOrd::SeqCst);
    ALLOC_BYTES.store(0, AtomicOrd::SeqCst);
    COUNT_ACTIVE.store(true, AtomicOrd::SeqCst);
    let res = f();
    COUNT_ACTIVE.store(false, AtomicOrd::SeqCst);
    IN_MEASURE.with(|m| m.set(false));
    (
        res,
        ALLOC_CALLS.load(AtomicOrd::SeqCst),
        ALLOC_BYTES.load(AtomicOrd::SeqCst),
    )
}

fn ref_encode_overrides(overrides: &[UserHotkeyOverride]) -> Result<String, HotkeyError> {
    if overrides.len() > MAX_USER_OVERRIDES {
        return Err(HotkeyError::QuotaExceeded("too many user hotkey overrides"));
    }
    let mut lines = String::new();
    for (i, ov) in overrides.iter().enumerate() {
        let chord = ov.chord.encode().map_err(HotkeyError::InvalidChord)?;
        let guest = match ov.intercept_in_guest {
            Some(true) => "on",
            Some(false) => "off",
            None => "inherit",
        };
        if overrides[..i].iter().any(|prev| {
            prev.stable_owner_key == ov.stable_owner_key && prev.binding_id == ov.binding_id
        }) {
            return Err(HotkeyError::InvalidIdentifier("duplicate override entry"));
        }
        lines.push_str(&format!(
            "{}|{}|{}|{}\n",
            ov.stable_owner_key, ov.binding_id, chord, guest
        ));
    }
    let crc = cranos_runtime::block_volume::crc32_ieee(lines.as_bytes());
    Ok(format!("CRNHKOV1\ncrc32={crc:08x}\n{lines}"))
}

fn ref_encode_policy_simple(catalog: &AppCatalog) -> String {
    catalog.encode_policy()
}

fn make_chord(mods: HotkeyModifiers, key: &str) -> HotkeyChord {
    HotkeyChord::new(mods, key).unwrap()
}

fn make_focus(is_guest: bool) -> FocusSnapshot {
    FocusSnapshot {
        focused_window: Some(HostWindowId(if is_guest { 9 } else { 1 })),
        effective_target: Some(HostWindowId(if is_guest { 9 } else { 1 })),
        owning_run: (!is_guest).then_some(RunId(1)),
        owning_app: Some(String::from(if is_guest { "work" } else { "native" })),
        focused_label: Some(String::from(if is_guest { "guest" } else { "native" })),
        is_guest,
        menu_owner: None,
        focus_gen: 1,
        menu_rev: 1,
        has_host_popover: false,
        capabilities: Default::default(),
    }
}

fn make_tray_fixture() -> (
    SystemTrayRegistry,
    DecorationRegistry,
    GlobalHotkeyBroker,
    Vec<UserHotkeyOverride>,
) {
    let mut trays = SystemTrayRegistry::new();
    let owner_a = DesktopOwner::NativeRun {
        run_id: RunId(7),
        app_id: String::from("org.cranos.mixer"),
    };
    let owner_b = DesktopOwner::GuestSession {
        binding_id: 42,
        launch_id: 3,
        container_key: String::from("work:ns"),
        app_id: String::from("guest:chat:v2"),
    };

    let spec_a = TrayItemSpec {
        item_key: String::from("mixer-main"),
        icon: TrayIcon::Named(String::from("audio-volume-high")),
        tooltip: String::from("Audio Mixer"),
        badge: String::from("80%"),
        status: TrayStatus::Active,
        primary_action_id: Some(String::from("toggle-mute")),
        menu: vec![
            TrayMenuEntry::Toggle {
                action_id: String::from("toggle-mute"),
                label: String::from("Mute Output"),
                checked: false,
                enabled: true,
            },
            TrayMenuEntry::Separator,
            TrayMenuEntry::Submenu {
                label: String::from("Devices"),
                enabled: true,
                entries: vec![
                    TrayMenuEntry::Action {
                        action_id: String::from("dev-speakers"),
                        label: String::from("Speakers"),
                        shortcut_hint: Some(String::from("Ctrl+Alt+S")),
                        enabled: true,
                    },
                    TrayMenuEntry::Action {
                        action_id: String::from("dev-vr"),
                        label: String::from("VR Headset"),
                        shortcut_hint: None,
                        enabled: false,
                    },
                ],
            },
        ],
    };
    let spec_b = TrayItemSpec {
        item_key: String::from("chat-badge"),
        icon: TrayIcon::Glyph(String::from("mail")),
        tooltip: String::from("Messages"),
        badge: String::from("3"),
        status: TrayStatus::Attention,
        primary_action_id: Some(String::from("open-inbox")),
        menu: vec![TrayMenuEntry::Action {
            action_id: String::from("open-inbox"),
            label: String::from("Open Inbox"),
            shortcut_hint: None,
            enabled: true,
        }],
    };
    let _ = trays.register(owner_a.clone(), spec_a).unwrap();
    let _ = trays.register(owner_b.clone(), spec_b).unwrap();

    let mut decorations = DecorationRegistry::new(DecorationPolicy::default());
    decorations
        .negotiate_window(
            HostWindowId(100),
            owner_a.clone(),
            "Mixer Control",
            DecorationCapabilities {
                kind: WindowKind::Normal,
                is_guest: false,
                supports_csd: true,
                preference: DecorationPreference::PreferClientSide,
                wants_frameless_overlay: false,
                has_titlebar_move_resize: true,
                has_close_affordance: true,
                is_fullscreen: false,
            },
        )
        .unwrap();
    decorations
        .negotiate_window(
            HostWindowId(200),
            owner_b.clone(),
            "Guest Chat Window",
            DecorationCapabilities {
                kind: WindowKind::Normal,
                is_guest: true,
                supports_csd: false,
                preference: DecorationPreference::NoPreference,
                wants_frameless_overlay: false,
                has_titlebar_move_resize: false,
                has_close_affordance: true,
                is_fullscreen: false,
            },
        )
        .unwrap();

    let mut broker = GlobalHotkeyBroker::new(default_hotkeys());
    let ctrl_shift = HotkeyModifiers {
        ctrl: true,
        shift: true,
        ..HotkeyModifiers::none()
    };
    let ctrl_alt = HotkeyModifiers {
        ctrl: true,
        alt: true,
        ..HotkeyModifiers::none()
    };
    // 1 non-security system conflict + user override + app-vs-app conflict + active app shortcuts.
    let overrides = vec![
        UserHotkeyOverride {
            stable_owner_key: owner_a.stable_key(),
            binding_id: String::from("grab"),
            chord: make_chord(HotkeyModifiers::none(), "printscreen"),
            intercept_in_guest: Some(true),
        },
        UserHotkeyOverride {
            stable_owner_key: owner_b.stable_key(),
            binding_id: String::from("quick-reply"),
            chord: make_chord(ctrl_alt, "r"),
            intercept_in_guest: Some(false),
        },
    ];
    broker.load_overrides(overrides.clone()).unwrap();
    let _ = broker
        .register_app_hotkey(
            owner_a.clone(),
            AppHotkeyRequest {
                binding_id: String::from("grab"),
                action_id: String::from("mixer:grab"),
                chord: make_chord(ctrl_shift, "g"),
                intercept_in_guest: false,
            },
        )
        .unwrap();
    let _ = broker
        .register_app_hotkey(
            owner_a,
            AppHotkeyRequest {
                binding_id: String::from("mute-mic"),
                action_id: String::from("mixer:mute"),
                chord: make_chord(ctrl_alt, "m"),
                intercept_in_guest: true,
            },
        )
        .unwrap();
    // Contested chord against `mute-mic`.
    let _ = broker
        .register_app_hotkey(
            owner_b.clone(),
            AppHotkeyRequest {
                binding_id: String::from("steal-mute"),
                action_id: String::from("chat:mute"),
                chord: make_chord(ctrl_alt, "m"),
                intercept_in_guest: true,
            },
        )
        .unwrap();
    let _ = broker
        .register_app_hotkey(
            owner_b,
            AppHotkeyRequest {
                binding_id: String::from("quick-reply"),
                action_id: String::from("chat:reply"),
                chord: make_chord(ctrl_shift, "k"),
                intercept_in_guest: true,
            },
        )
        .unwrap();

    (trays, decorations, broker, overrides)
}

fn make_large_catalog(n_apps: usize) -> (AppCatalog, String) {
    let mut catalog = AppCatalog::new();
    for g in 0..8usize {
        let rt = match g % 3 {
            0 => RuntimeKind::LinuxContainer,
            1 => RuntimeKind::Windows11Container,
            _ => RuntimeKind::LinuxWineContainer,
        };
        let gid = ContainerGroupId::new(&format!("Group_{g}")).unwrap();
        catalog
            .upsert_group(ContainerGroup::new(gid, rt, g % 2 == 0, 12).unwrap())
            .unwrap();
    }
    let mut batch = Vec::with_capacity(n_apps);
    for i in 0..n_apps {
        let (origin, exec) = match i % 5 {
            0 => (AppOrigin::BareMetalNative, format!("builtin:native-{i}")),
            1 => (AppOrigin::CranposeApp, format!("cranpose:app-{i}")),
            2 => (AppOrigin::LinuxAurPackage, format!("/bin/aur-tool-{i}")),
            3 => (
                AppOrigin::WindowsSteamApp {
                    app_id: 2000 + i as u32,
                },
                format!("C:/Games/App{i}/run.exe"),
            ),
            _ => (AppOrigin::LinuxDesktopEntry, format!("/bin/desk-{i}")),
        };
        batch.push(AppDescriptorInput {
            app_id: format!("org.cranos.suite.app_{i:03}"),
            origin,
            title: format!("Suite App {:02} Module {i:03}", i % 17),
            version: Some(format!("2.{i}")),
            exec_spec: exec,
            args: vec![String::from("--mode=fast")],
            workdir: Some(String::from("/work")),
            icon_path: None,
            default_show_in_launcher: i % 7 != 0,
        });
    }
    let rep = catalog.ingest_discovered_apps(batch);
    assert_eq!(rep.accepted, n_apps);

    for i in 0..n_apps {
        let id = CanonicalAppId::new(&format!("org.cranos.suite.app_{i:03}")).unwrap();
        match i % 5 {
            2 | 4 => {
                let gidx = ((i / 5) % 3) * 3;
                let gid = ContainerGroupId::new(&format!("Group_{gidx}")).unwrap();
                catalog
                    .set_app_placement(&id, ContainerPlacement::NamedGroup(gid))
                    .unwrap();
            }
            3 => {
                if i % 2 == 0 {
                    catalog
                        .set_app_runtime(&id, RuntimeKind::LinuxWineContainer)
                        .unwrap();
                    let gidx = if (i / 10).is_multiple_of(2) { 2 } else { 5 };
                    let gid = ContainerGroupId::new(&format!("Group_{gidx}")).unwrap();
                    catalog
                        .set_app_placement(&id, ContainerPlacement::NamedGroup(gid))
                        .unwrap();
                } else {
                    let gidx = if ((i - 1) / 10).is_multiple_of(2) {
                        1
                    } else {
                        4
                    };
                    let gid = ContainerGroupId::new(&format!("Group_{gidx}")).unwrap();
                    catalog
                        .set_app_placement(&id, ContainerPlacement::NamedGroup(gid))
                        .unwrap();
                }
            }
            _ => {}
        }
        if i < MAX_BOOT_AUTOSTART_APPS {
            catalog.set_boot_autostart(&id, true).unwrap();
        }
        if i % 13 == 0 {
            catalog.set_dock_pin(&id, true).unwrap();
        }
    }
    let encoded = catalog.encode_policy();
    (catalog, encoded)
}

fn make_app_model_dataset() -> (
    Vec<ContainerProfile>,
    Vec<AppRecord>,
    Vec<cranos_runtime::linux_app::Entry>,
) {
    let mut cfg = String::new();
    for i in 0..24usize {
        if i % 3 == 0 {
            cfg.push_str(&format!(
                "desktop prog{i}+web+audio+share=work+render=venus+home=dir:/vol0/homes/work Prog {i}\n"
            ));
        } else if i % 3 == 1 {
            cfg.push_str(&format!(
                "vr vr{i}+web+audio+render=venus+nvenc+vrbus+openvr=opencomposite+ram=4096+vcpus=4 VR {i}\n"
            ));
        } else {
            cfg.push_str(&format!("pkg_tool tool{i}+audio+vfs=ro Tool {i}\n"));
        }
    }
    let entries = parse_linux_cfg(cfg.as_bytes()).unwrap();
    let saved = SystemConfig::default();
    let (mut profiles, mut apps) = synthesize_linux_catalog(&entries, &mut LinuxIds::new(&saved));

    let mut win_prof = ContainerProfile::new_default(
        String::from("win11_pro"),
        String::from("Windows 11 Pro"),
        String::from("Win11_24H2.img"),
    );
    win_prof.shared = true;
    win_prof.share_group = None;
    win_prof.persistence = LaunchPersistence::Saved;
    profiles.push(win_prof);

    for i in apps.len()..MAX_APP_RECORDS {
        apps.push(AppRecord {
            id: format!("win_vm_app_{i:03}"),
            label: format!("Win CAD Studio {i:03}"),
            source: AppSource::Windows,
            command: format!("C:\\Suite\\CAD_{i:03}\\cad.exe"),
            backend: AppBackend::Windows11Vm,
            container_target: if i % 3 == 0 {
                ContainerTarget::Assigned(String::from("win11_pro"))
            } else if i % 3 == 1 {
                ContainerTarget::AnyShared
            } else {
                ContainerTarget::Dedicated
            },
            steam_app_id: Some(format!("{}", 70_000 + i)),
            library_root: None,
        });
    }
    (profiles, apps, entries)
}

#[test]
fn bit_exact_parity_across_app_model_catalog_and_system_tray() {
    // 1. DesktopOwner keys + edge cases with colons and max lengths.
    let owners = [
        DesktopOwner::NativeRun {
            run_id: RunId(u64::MAX),
            app_id: String::from("a:b:c"),
        },
        DesktopOwner::GuestSession {
            binding_id: 987_654_321,
            launch_id: 42,
            container_key: String::from("c:k:1"),
            app_id: String::from("app:x"),
        },
        DesktopOwner::HostService {
            service_id: String::from("svc:main:0"),
        },
    ];
    let mut kbuf = String::new();
    for owner in &owners {
        kbuf.clear();
        owner.write_owner_key(&mut kbuf);
        assert_eq!(kbuf, owner.owner_key());
        assert!(owner.matches_owner_key(&kbuf));
        assert!(!owner.matches_owner_key("native:0:bad"));

        kbuf.clear();
        owner.write_stable_key(&mut kbuf);
        assert_eq!(kbuf, owner.stable_key());
        assert!(owner.matches_stable_key(&kbuf));
        assert!(!owner.matches_stable_key("guest:c:bad:app:x"));
    }

    // 2. system_tray::hotkeys override codecs, conflicts, snapshots, and dispatch_with parity.
    let (mut trays, mut decorations, broker, overrides) = make_tray_fixture();
    let mut body_buf = String::new();
    let mut ov_out = String::new();
    UserHotkeyOverride::encode_into(&overrides, &mut body_buf, &mut ov_out).unwrap();
    assert_eq!(ov_out, encode_overrides(&overrides).unwrap());
    assert_eq!(ov_out, ref_encode_overrides(&overrides).unwrap());

    let mut decoded_into = Vec::new();
    UserHotkeyOverride::decode_into(&ov_out, &default_hotkeys(), &mut decoded_into).unwrap();
    assert_eq!(
        decoded_into,
        decode_overrides(&ov_out, &default_hotkeys()).unwrap()
    );
    assert_eq!(decoded_into, overrides);

    let mut conflicts_buf: Vec<HotkeyConflictDiagnostic> = Vec::new();
    broker.conflicts_into(&mut conflicts_buf);
    assert_eq!(conflicts_buf, broker.conflicts());
    let mut visited_conflicts = Vec::new();
    broker.visit_conflicts(|kind, id, owner, chord, winner| {
        visited_conflicts.push((
            String::from(kind),
            String::from(id),
            owner.map(DesktopOwner::owner_key),
            chord.clone(),
            winner.clone(),
        ));
    });
    assert_eq!(visited_conflicts.len(), conflicts_buf.len());
    for (v, c) in visited_conflicts.iter().zip(&conflicts_buf) {
        assert_eq!(v.0, c.shadowed_kind);
        assert_eq!(v.1, c.shadowed_id);
        assert_eq!(v.2, c.shadowed_owner_key);
        assert_eq!(&v.3, &c.chord);
        assert_eq!(&v.4, &c.winner);
    }

    let mut snap_buf: Vec<HotkeySnapshotEntry> = Vec::new();
    broker.snapshot_into(&mut snap_buf);
    assert_eq!(snap_buf, broker.snapshot());

    let focus_native = make_focus(false);
    let focus_guest = make_focus(true);
    for snap in [&focus_native, &focus_guest] {
        for mods in [
            HotkeyModifiers::none(),
            HotkeyModifiers {
                ctrl: true,
                alt: true,
                ..HotkeyModifiers::none()
            },
            HotkeyModifiers {
                meta: true,
                ..HotkeyModifiers::none()
            },
        ] {
            for key in ["printscreen", "m", "r", "l", "space", "z"] {
                let d_owned = broker.dispatch(mods, key, snap);
                let d_borrowed = broker.dispatch_with(
                    mods,
                    key,
                    snap,
                    |s| HotkeyDispatchTarget::System(s.clone()),
                    |a| HotkeyDispatchTarget::App {
                        runtime_id: a.id,
                        owner: a.owner.clone(),
                        binding_id: a.binding_id.clone(),
                        action_id: a.action_id.clone(),
                        chord: a.effective_chord.clone(),
                        intercept_in_guest: a.intercept_in_guest,
                    },
                );
                assert_eq!(d_borrowed, d_owned, "mismatch on key={key}");
            }
        }
    }

    // 3. system_tray::tray + decorations parity (menu visit/diff, ring wrap-around, borrowed update).
    let item1 = trays.items()[0].clone();
    assert_eq!(item1.menu_entry_count(), 5);
    let mut visited_depth = Vec::new();
    item1.visit_menu(|depth, _| visited_depth.push(depth));
    assert_eq!(visited_depth, vec![0, 0, 0, 1, 1]);

    let owner_a = DesktopOwner::NativeRun {
        run_id: RunId(7),
        app_id: String::from("org.cranos.mixer"),
    };
    assert_eq!(
        trays
            .find_by_owner_key(&owner_a, "mixer-main")
            .map(|i| i.id),
        Some(item1.id)
    );
    let mut owner_trays = Vec::new();
    trays.items_for_owner_into(&owner_a, &mut owner_trays);
    assert_eq!(owner_trays.len(), 1);
    let mut changed_trays = Vec::new();
    trays.diff_items_since(1, &mut changed_trays);
    assert_eq!(changed_trays.len(), 1);

    let tid = item1.id;
    let inv_owned = trays.invoke_menu_action(tid, "dev-speakers").unwrap();
    let inv_ref = trays
        .invoke_menu_action_ref(tid, "dev-speakers")
        .unwrap()
        .clone();
    assert_eq!(inv_ref, inv_owned);
    let p_owned = trays.invoke_primary_action(tid).unwrap();
    let p_ref = trays.invoke_primary_action_ref(tid).unwrap().clone();
    assert_eq!(p_ref.is_primary, p_owned.is_primary);
    assert_eq!(p_ref.action_id, p_owned.action_id);
    assert_ne!(p_ref.toggled_to, p_owned.toggled_to);

    let mut diff_res = Vec::new();
    trays.items()[0].diff_action_ids(&item1, |id, added| diff_res.push((String::from(id), added)));
    assert!(diff_res.is_empty());
    trays.items()[0].diff_action_ids(&trays.items()[1], |id, added| {
        diff_res.push((String::from(id), added))
    });
    assert!(diff_res.contains(&(String::from("toggle-mute"), true)));
    assert!(diff_res.contains(&(String::from("open-inbox"), false)));

    let caps = decorations.entries()[0].capabilities;
    let neg_owned = decorations
        .negotiate_window(HostWindowId(100), owner_a.clone(), "Mixer Renamed", caps)
        .unwrap();
    let neg_borrowed = decorations
        .negotiate_window_borrowed(HostWindowId(100), &owner_a, "Mixer Renamed 2", caps)
        .unwrap();
    assert_eq!(neg_owned, neg_borrowed);
    assert_eq!(
        decorations.get(HostWindowId(100)).unwrap().title,
        "Mixer Renamed 2"
    );

    // 4. app_catalog_policy 220-app sort/search/policy roundtrip parity.
    let (mut catalog, encoded_cat) = make_large_catalog(220);
    assert_eq!(encoded_cat, ref_encode_policy_simple(&catalog));
    let mut snap_cat = CatalogPolicySnapshot {
        next_autostart_seq: 1,
        groups: Vec::new(),
        overrides: Vec::new(),
    };
    decode_policy_snapshot_into(&encoded_cat, &mut snap_cat).unwrap();
    assert_eq!(snap_cat, decode_policy_snapshot(&encoded_cat).unwrap());

    let mut vis_buf = Vec::new();
    catalog.launcher_visible_apps_into(&mut vis_buf);
    assert_eq!(vis_buf.len(), catalog.launcher_visible_apps().len());
    for pair in vis_buf.windows(2) {
        assert!(
            (
                pair[0].descriptor.title.as_str(),
                pair[0].descriptor.app_id.as_str()
            ) < (
                pair[1].descriptor.title.as_str(),
                pair[1].descriptor.app_id.as_str()
            )
        );
    }
    let mut search_buf = Vec::new();
    catalog.search_apps_into("suite app 03", &mut search_buf);
    assert!(!search_buf.is_empty());
    assert!(
        catalog
            .find_entry_mut("  ORG.CRANOS.SUITE.APP_003 ")
            .is_some()
    );
    catalog.apply_persisted_policy(&encoded_cat).unwrap();
    assert_eq!(catalog.encode_policy(), encoded_cat);

    // Also exercise the unsorted OVERRIDE fallback path in `apply_persisted_policy`.
    let mut header_and_groups = String::new();
    let mut override_lines: Vec<&str> = Vec::new();
    for line in encoded_cat.lines().skip(2) {
        if line.starts_with("OVERRIDE ") {
            override_lines.push(line);
        } else {
            header_and_groups.push_str(line);
            header_and_groups.push('\n');
        }
    }
    for line in override_lines.into_iter().rev() {
        header_and_groups.push_str(line);
        header_and_groups.push('\n');
    }
    let rev_crc = cranos_runtime::block_volume::crc32_ieee(header_and_groups.as_bytes());
    let unsorted_cat = format!("CRNCAT01\ncrc32={rev_crc:08x}\n{header_and_groups}");
    let mut catalog_unsorted = catalog.clone();
    catalog_unsorted
        .apply_persisted_policy(&unsorted_cat)
        .unwrap();
    assert_eq!(catalog_unsorted.encode_policy(), encoded_cat);

    // 5. app_model encode/synthesize/Windows placement/shares_home parity.
    let (profiles, apps, entries) = make_app_model_dataset();
    let mut ep = String::new();
    encode_profiles(&profiles, &mut ep).unwrap();
    let mut ea = String::new();
    encode_apps(&apps, &mut ea).unwrap();
    assert!(ea.contains("app.win_vm_app_127.target="));

    let index = CatalogIndex::build(&profiles, &apps, &entries);
    let mut img_buf = String::new();
    let mut ovl_buf = String::new();
    let mut placed_buf = ResolvedWindowsPlacement {
        exe_path: String::new(),
        profile_id: String::new(),
        image_path: String::new(),
        overlay_id: String::new(),
        shared: false,
        temporary: false,
    };
    for app in &apps {
        if app.backend == AppBackend::Windows11Vm {
            let expected = resolve_windows_placement(app, &profiles).unwrap();
            index
                .resolve_windows_placement_into(app, &profiles, &mut placed_buf)
                .unwrap();
            assert_eq!(placed_buf, expected);
            normalize_windows_image_path_into("Win11_24H2.img", &mut img_buf);
            assert_eq!(img_buf, "vol0:/cranos/Win11_24H2.img");
            write_windows_overlay_id_into("win11_pro", false, &mut ovl_buf);
            assert_eq!(ovl_buf, "win11_pro.overlay");
        }
    }
    for entry in &entries {
        assert_eq!(
            index.shares_home(entry, &profiles, &apps),
            shares_home(entry, &profiles, &apps)
        );
    }
}

#[test]
fn over_600_adversarial_probes_fail_closed_zero_panics() {
    let mut broker = GlobalHotkeyBroker::default();
    let mut trays = SystemTrayRegistry::new();
    let mut decorations = DecorationRegistry::new(DecorationPolicy::default());
    let (mut catalog, good_cat_ledger) = make_large_catalog(32);

    let owner = DesktopOwner::NativeRun {
        run_id: RunId(1),
        app_id: String::from("probe.app"),
    };
    let sys_hotkeys = default_hotkeys();
    let mut probes = 0usize;

    // A. Malformed & adversarial hotkey overrides / chords (200 probes).
    let bad_chords = [
        "",
        "   ",
        "+",
        "ctrl+",
        "ctrl++a",
        "super+l",
        "ctrl+alt+delete",
        "ctrl+alt+backspace",
        "ctrl+shift+escape",
        "ctrl+alt+f4",
        "a",
        "escape",
        "ctrl+unknown_key",
        "ctrl+a+b",
    ];
    for i in 0..200usize {
        let chord_tok = bad_chords[i % bad_chords.len()];
        let body = format!("native:probe.app|bind_{i}|{chord_tok}|on\n");
        let crc = cranos_runtime::block_volume::crc32_ieee(body.as_bytes());
        let raw = format!("CRNHKOV1\ncrc32={crc:08x}\n{body}");
        assert!(decode_overrides(&raw, &sys_hotkeys).is_err());
        let mut reuse = Vec::new();
        assert!(UserHotkeyOverride::decode_into(&raw, &sys_hotkeys, &mut reuse).is_err());
        assert!(reuse.is_empty());

        let tampered = format!("CRNHKOV1\ncrc32={:08x}\n{body}", crc ^ (1u32 << (i % 32)));
        assert!(decode_overrides(&tampered, &sys_hotkeys).is_err());

        assert!(
            broker
                .register_app_hotkey(
                    owner.clone(),
                    AppHotkeyRequest {
                        binding_id: if i % 2 == 0 {
                            String::from("ok")
                        } else {
                            String::from("bad id with spaces\n")
                        },
                        action_id: String::from("act"),
                        chord: HotkeyChord {
                            mods: HotkeyModifiers::none(),
                            key: String::from("a"),
                        },
                        intercept_in_guest: true,
                    },
                )
                .is_err()
        );
        probes += 1;
    }

    // B. Deeply nested/oversized/malformed tray menus & cross-owner probes (150 probes).
    let guest_owner = DesktopOwner::GuestSession {
        binding_id: 2,
        launch_id: 1,
        container_key: String::from("sandbox"),
        app_id: String::from("guest.probe"),
    };
    let mut nested = vec![TrayMenuEntry::Action {
        action_id: String::from("leaf"),
        label: String::from("Leaf"),
        shortcut_hint: None,
        enabled: true,
    }];
    for depth in 0..5 {
        nested = vec![TrayMenuEntry::Submenu {
            label: format!("Level {depth}"),
            enabled: true,
            entries: nested,
        }];
    }
    for i in 0..150usize {
        let mut spec = TrayItemSpec {
            item_key: format!("k-{i}"),
            icon: TrayIcon::Named(String::from("info")),
            tooltip: String::from("Tip"),
            badge: String::new(),
            status: TrayStatus::Active,
            primary_action_id: None,
            menu: Vec::new(),
        };
        match i % 5 {
            0 => spec.menu = nested.clone(), // depth > MAX_TRAY_SUBMENU_DEPTH
            1 => {
                // > MAX_TRAY_MENU_ENTRIES
                spec.menu = (0..=MAX_TRAY_MENU_ENTRIES)
                    .map(|k| TrayMenuEntry::Action {
                        action_id: format!("a{k}"),
                        label: format!("A{k}"),
                        shortcut_hint: None,
                        enabled: true,
                    })
                    .collect();
            }
            2 => {
                // Duplicate action_id across submenu
                spec.menu = vec![
                    TrayMenuEntry::Action {
                        action_id: String::from("dup"),
                        label: String::from("One"),
                        shortcut_hint: None,
                        enabled: true,
                    },
                    TrayMenuEntry::Submenu {
                        label: String::from("Sub"),
                        enabled: true,
                        entries: vec![TrayMenuEntry::Toggle {
                            action_id: String::from("dup"),
                            label: String::from("Two"),
                            checked: true,
                            enabled: true,
                        }],
                    },
                ];
            }
            3 => {
                // Control char in tooltip or badge
                spec.tooltip = String::from("evil\x07tip");
            }
            _ => {
                spec.icon = TrayIcon::PixelHash {
                    width: 0,
                    height: 16,
                    hash: 1,
                    template: false,
                };
            }
        }
        assert!(spec.validate().is_err());
        assert!(trays.register(guest_owner.clone(), spec).is_err());
        assert!(
            decorations
                .negotiate_window_borrowed(
                    HostWindowId(0),
                    &owner,
                    "ZeroWindow",
                    DecorationCapabilities {
                        kind: WindowKind::Normal,
                        is_guest: false,
                        supports_csd: true,
                        preference: DecorationPreference::NoPreference,
                        wants_frameless_overlay: false,
                        has_titlebar_move_resize: true,
                        has_close_affordance: true,
                        is_fullscreen: false,
                    },
                )
                .is_err()
        );
        probes += 1;
    }

    // C. Corrupt / truncated / percent-escape / bidi / traversal CRNCAT01 & app_model probes (280 probes).
    let long_id = "x".repeat(120);
    for i in 0..280usize {
        let bad_ledger_body = match i % 7 {
            0 => String::from("NEXT_AUTOSTART_SEQ 0\n"),
            1 => format!("NEXT_AUTOSTART_SEQ 1\nGROUP {long_id} linux_container 1 4\n"),
            2 => String::from("NEXT_AUTOSTART_SEQ 1\nGROUP g1 linux_container 1 999\n"),
            3 => String::from(
                "NEXT_AUTOSTART_SEQ 1\nGROUP g1 linux_container 1 4\nOVERRIDE a native auto named_group bad%ZZescape 0 0 0 auto\n",
            ),
            4 => String::from(
                "NEXT_AUTOSTART_SEQ 1\nGROUP g1 linux_container 1 4\nOVERRIDE a native auto named_group g1%2 0 0 0 auto\n",
            ),
            5 => String::from(
                "NEXT_AUTOSTART_SEQ 1\nGROUP g1 linux_container 1 4\nOVERRIDE org.cranos.suite.app_002 linux_aur_package auto named_group %41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41%41 0 0 0 auto\n",
            ),
            _ => String::from(
                "NEXT_AUTOSTART_SEQ 1\nOVERRIDE ../evil native auto dedicated - 0 0 0 auto\n",
            ),
        };
        let crc = cranos_runtime::block_volume::crc32_ieee(bad_ledger_body.as_bytes());
        let signed = format!("CRNCAT01\ncrc32={crc:08x}\n{bad_ledger_body}");
        assert!(decode_policy_snapshot(&signed).is_err());
        let mut snap_out = CatalogPolicySnapshot {
            next_autostart_seq: 9,
            groups: Vec::new(),
            overrides: Vec::new(),
        };
        assert!(decode_policy_snapshot_into(&signed, &mut snap_out).is_err());
        assert!(snap_out.groups.is_empty() && snap_out.overrides.is_empty());

        let before = catalog.encode_policy();
        assert!(catalog.apply_persisted_policy(&signed).is_err());
        // Atomic no-partial-mutation invariant.
        assert_eq!(catalog.encode_policy(), before);
        assert!(matches!(
            decode_or_default(&mut catalog, "BAD_MAGIC\n"),
            cranos_runtime::app_catalog_policy::CatalogRecoveryOutcome::ResetToDefault { .. }
        ));
        probes += 1;
    }

    assert!(good_cat_ledger.starts_with("CRNCAT01\n"));
    assert!(
        probes >= 600,
        "expected >=600 adversarial probes, ran {probes}"
    );
}

#[test]
fn zero_alloc_steady_state_10000_ops_all_modules() {
    // Canary: verify global allocator counting is active on this thread.
    let (_, c_calls, c_bytes) = measure_allocs(|| {
        let mut v = Vec::<u8>::with_capacity(64);
        v.push(1);
        black_box(v);
    });
    assert!(
        c_calls > 0 && c_bytes >= 64,
        "canary failed: {c_calls} / {c_bytes}"
    );

    // 1. system_tray (10,000 ops across owner, hotkeys, tray, decorations = 0 allocs).
    let (mut trays, mut decorations, mut broker, overrides) = make_tray_fixture();
    let owner_a = DesktopOwner::NativeRun {
        run_id: RunId(7),
        app_id: String::from("org.cranos.mixer"),
    };
    let owner_stable = owner_a.stable_key();
    let owner_key_s = owner_a.owner_key();
    let mut key_buf = String::with_capacity(128);
    let mut ov_body = String::with_capacity(1024);
    let mut ov_out = String::with_capacity(1024);
    UserHotkeyOverride::encode_into(&overrides, &mut ov_body, &mut ov_out).unwrap();
    let mut ov_decoded = Vec::with_capacity(MAX_USER_OVERRIDES);
    UserHotkeyOverride::decode_into(&ov_out, &default_hotkeys(), &mut ov_decoded).unwrap();
    let sys_hotkeys = default_hotkeys();
    let focus_native = make_focus(false);
    let ctrl_alt = HotkeyModifiers {
        ctrl: true,
        alt: true,
        ..HotkeyModifiers::none()
    };
    let item1 = trays.items()[0].clone();
    let item2 = trays.items()[1].clone();
    let tid = item1.id;
    let validate_spec = TrayItemSpec {
        item_key: String::from("steady-tray"),
        icon: TrayIcon::Named(String::from("audio-volume-high")),
        tooltip: String::from("Steady Audio Mixer"),
        badge: String::from("80%"),
        status: TrayStatus::Active,
        primary_action_id: Some(String::from("toggle-mute")),
        menu: item1.menu.clone(),
    };
    validate_spec.validate().unwrap();
    // Warm up invocation ring past MAX_RECENT_INVOCATIONS so pop_front/push_back recycles existing slots!
    for _ in 0..=MAX_RECENT_INVOCATIONS {
        let _ = trays.invoke_menu_action_ref(tid, "dev-speakers").unwrap();
        let _ = trays.invoke_primary_action_ref(tid).unwrap();
    }
    let mut tray_vec = Vec::with_capacity(MAX_GLOBAL_TRAY_ITEMS);
    let mut dec_vec = Vec::with_capacity(16);
    let caps = decorations.entries()[0].capabilities;
    let wid = HostWindowId(100);
    // Warm up update_window title capacity.
    decorations
        .negotiate_window_borrowed(wid, &owner_a, "Mixer Control Steady Title", caps)
        .unwrap();
    // Pre-reserve badge capacity once.
    trays
        .set_status_and_badge(&owner_a, tid, TrayStatus::Active, "100%")
        .unwrap();
    // Warm up broker recompute scratch.
    let _ = broker.clear_user_override("nonexistent", "none");
    let trays_ro = trays.clone();
    let decorations_ro = decorations.clone();

    let (t_ok, t_calls, t_bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000usize {
            key_buf.clear();
            owner_a.write_owner_key(&mut key_buf);
            owner_a.write_stable_key(&mut key_buf);
            assert!(owner_a.matches_owner_key(&owner_key_s));
            assert!(owner_a.matches_stable_key(&owner_stable));

            let key_tok = if (i & 1) == 0 { "printscreen" } else { "m" };
            let mods = if (i & 1) == 0 {
                HotkeyModifiers::none()
            } else {
                ctrl_alt
            };
            let hit = broker
                .dispatch_with(
                    mods,
                    key_tok,
                    &focus_native,
                    |s| s.id.len(),
                    |a| a.action_id.len(),
                )
                .unwrap();
            acc = acc.wrapping_add(hit);
            broker.visit_conflicts(|_, id, _, _, _| acc = acc.wrapping_add(id.len()));

            if i < 200 {
                UserHotkeyOverride::encode_into(&overrides, &mut ov_body, &mut ov_out).unwrap();
                UserHotkeyOverride::decode_into(&ov_out, &sys_hotkeys, &mut ov_decoded).unwrap();
                // Unregister & clear triggers full `recompute` cleanly without extra allocs after warm.
                let _ = broker.clear_user_override("nonexistent", "none");
            }

            validate_spec.validate().unwrap();
            let inv = if (i & 1) == 0 {
                trays.invoke_menu_action_ref(tid, "dev-speakers").unwrap()
            } else {
                trays.invoke_primary_action_ref(tid).unwrap()
            };
            acc = acc.wrapping_add(inv.action_id.len());
            trays
                .set_status_and_badge(
                    &owner_a,
                    tid,
                    if (i & 1) == 0 {
                        TrayStatus::Active
                    } else {
                        TrayStatus::Attention
                    },
                    if (i & 1) == 0 { "80%" } else { "99%" },
                )
                .unwrap();
            trays_ro.items_for_owner_into(&owner_a, &mut tray_vec);
            trays_ro.diff_items_since(1, &mut tray_vec);
            acc = acc.wrapping_add(item1.menu_entry_count() + tray_vec.len());
            item1.diff_action_ids(&item2, |id, _| acc = acc.wrapping_add(id.len()));

            let _ = decorations
                .negotiate_window_borrowed(wid, &owner_a, "Mixer Steady", caps)
                .unwrap();
            decorations_ro.entries_for_owner_into(&owner_a, &mut dec_vec);
            acc = acc.wrapping_add(dec_vec.len());
        }
        acc
    });
    assert!(t_ok > 0);
    assert_eq!(
        (t_calls, t_bytes),
        (0, 0),
        "system_tray 10k steady-state allocated ({t_calls}, {t_bytes})"
    );

    // 2. app_catalog_policy on 220-app catalog (10,000 ops = 0 allocs, proving sort_unstable_by + apply_persisted_policy).
    let (mut catalog, encoded_cat) = make_large_catalog(220);
    let catalog_ro = catalog.clone();
    let mut vis = Vec::with_capacity(256);
    let mut hits = Vec::with_capacity(256);
    let mut cat_body = String::with_capacity(4096);
    let mut cat_out = String::with_capacity(4096);
    let mut cat_snap = CatalogPolicySnapshot {
        next_autostart_seq: 1,
        groups: Vec::with_capacity(MAX_CONTAINER_GROUPS),
        overrides: Vec::with_capacity(256),
    };
    catalog_ro.encode_policy_into(&mut cat_body, &mut cat_out);
    decode_policy_snapshot_into(&cat_out, &mut cat_snap).unwrap();
    catalog.apply_persisted_policy(&encoded_cat).unwrap();

    let (c_ok, cat_calls, cat_bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000usize {
            let e = catalog_ro
                .find_entry("  ORG.CRANOS.SUITE.APP_007 ")
                .unwrap();
            acc = acc.wrapping_add(e.descriptor.title.len());
            let mut_e = catalog.find_entry_mut("org.cranos.suite.app_012").unwrap();
            acc = acc.wrapping_add(mut_e.descriptor.exec_spec.len());
            if i < 200 {
                catalog_ro.launcher_visible_apps_into(&mut vis);
                catalog_ro.search_apps_into("suite app 04", &mut hits);
                catalog_ro.encode_policy_into(&mut cat_body, &mut cat_out);
                decode_policy_snapshot_into(&cat_out, &mut cat_snap).unwrap();
                catalog.apply_persisted_policy(&cat_out).unwrap();
                acc = acc.wrapping_add(vis.len() + hits.len() + cat_out.len());
            }
        }
        acc
    });
    assert!(c_ok > 0);
    assert_eq!(
        (cat_calls, cat_bytes),
        (0, 0),
        "app_catalog_policy 10k steady-state allocated ({cat_calls}, {cat_bytes})"
    );

    // 3. app_model (10,000 ops across CatalogIndex lookups, Windows placement reuse, shares_home, encode_profiles/encode_apps = 0 allocs).
    let (profiles, apps, entries) = make_app_model_dataset();
    let index = CatalogIndex::build(&profiles, &apps, &entries);
    let mut ep = String::with_capacity(16 * 1024);
    let mut ea = String::with_capacity(32 * 1024);
    let mut filter_out = Vec::with_capacity(MAX_APP_RECORDS);
    let mut placed_out = ResolvedWindowsPlacement {
        exe_path: String::with_capacity(64),
        profile_id: String::with_capacity(64),
        image_path: String::with_capacity(64),
        overlay_id: String::with_capacity(64),
        shared: false,
        temporary: false,
    };
    encode_profiles(&profiles, &mut ep).unwrap();
    encode_apps(&apps, &mut ea).unwrap();
    let win_app = apps
        .iter()
        .find(|a| a.backend == AppBackend::Windows11Vm)
        .unwrap();

    let (m_ok, mod_calls, mod_bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..10_000usize {
            index
                .resolve_windows_placement_into(win_app, &profiles, &mut placed_out)
                .unwrap();
            index.filter_apps_into(
                &apps,
                Some(AppBackend::Windows11Vm),
                Some(AppSource::Windows),
                "cad studio",
                &mut filter_out,
            );
            let shared = index.shares_home(&entries[i % entries.len()], &profiles, &apps);
            let demo = is_demo_or_combo_entry(&entries[i % entries.len()]);
            acc = acc.wrapping_add(
                placed_out.overlay_id.len() + filter_out.len() + usize::from(shared || demo),
            );
            if i < 200 {
                ep.clear();
                encode_profiles(&profiles, &mut ep).unwrap();
                ea.clear();
                encode_apps(&apps, &mut ea).unwrap();
                acc = acc.wrapping_add(ep.len() + ea.len());
            }
        }
        acc
    });
    assert!(m_ok > 0);
    assert_eq!(
        (mod_calls, mod_bytes),
        (0, 0),
        "app_model 10k steady-state allocated ({mod_calls}, {mod_bytes})"
    );
}

#[test]
fn bench_appmodel_catalog_tray_abab() {
    let (mut trays, mut decorations, broker, overrides) = make_tray_fixture();
    let owner_a = DesktopOwner::NativeRun {
        run_id: RunId(7),
        app_id: String::from("org.cranos.mixer"),
    };
    let sys_hotkeys = default_hotkeys();
    let focus_native = make_focus(false);
    let ctrl_alt = HotkeyModifiers {
        ctrl: true,
        alt: true,
        ..HotkeyModifiers::none()
    };
    let mut ov_body = String::with_capacity(1024);
    let mut ov_out = String::with_capacity(1024);
    UserHotkeyOverride::encode_into(&overrides, &mut ov_body, &mut ov_out).unwrap();
    let mut ov_decoded = Vec::with_capacity(MAX_USER_OVERRIDES);
    UserHotkeyOverride::decode_into(&ov_out, &sys_hotkeys, &mut ov_decoded).unwrap();

    let (catalog, encoded_cat) = make_large_catalog(220);
    let catalog_ro = catalog.clone();
    let mut cat_snap = CatalogPolicySnapshot {
        next_autostart_seq: 1,
        groups: Vec::with_capacity(MAX_CONTAINER_GROUPS),
        overrides: Vec::with_capacity(256),
    };
    let mut cat_body = String::with_capacity(4096);
    let mut cat_out = String::with_capacity(4096);
    catalog_ro.encode_policy_into(&mut cat_body, &mut cat_out);
    decode_policy_snapshot_into(&cat_out, &mut cat_snap).unwrap();
    let mut vis = Vec::with_capacity(256);
    catalog_ro.launcher_visible_apps_into(&mut vis);
    let mut hits = Vec::with_capacity(256);
    catalog_ro.search_apps_into("suite app", &mut hits);

    let (profiles, apps, entries) = make_app_model_dataset();
    let index = CatalogIndex::build(&profiles, &apps, &entries);
    let win_app = apps
        .iter()
        .find(|a| a.backend == AppBackend::Windows11Vm)
        .unwrap();
    let mut placed_out = ResolvedWindowsPlacement {
        exe_path: String::with_capacity(64),
        profile_id: String::with_capacity(64),
        image_path: String::with_capacity(64),
        overlay_id: String::with_capacity(64),
        shared: false,
        temporary: false,
    };

    let item1 = trays.items()[0].clone();
    let tid = item1.id;
    let validate_spec = TrayItemSpec {
        item_key: String::from("bench-tray"),
        icon: TrayIcon::Named(String::from("audio-volume-high")),
        tooltip: String::from("Bench Audio Mixer"),
        badge: String::from("80%"),
        status: TrayStatus::Active,
        primary_action_id: Some(String::from("toggle-mute")),
        menu: item1.menu.clone(),
    };
    for _ in 0..=MAX_RECENT_INVOCATIONS {
        let _ = trays.invoke_menu_action_ref(tid, "dev-speakers").unwrap();
    }
    let caps = decorations.entries()[0].capabilities;
    let wid = HostWindowId(100);
    decorations
        .negotiate_window_borrowed(wid, &owner_a, "Mixer Steady Title", caps)
        .unwrap();

    let scale = if cfg!(debug_assertions) { 10 } else { 1 };
    let n_hot = 20_000 / scale;
    let n_cat = 2_000 / scale;
    let n_mod = 10_000 / scale;

    fn run_abab<S, F1, F2>(
        name: &str,
        iters: usize,
        state: &mut S,
        mut base: F1,
        mut opt: F2,
    ) -> (f64, f64, usize, usize)
    where
        F1: FnMut(&mut S, usize) -> usize,
        F2: FnMut(&mut S, usize) -> usize,
    {
        let (_, alloc_a, _) = measure_allocs(|| base(state, 1));
        let (_, alloc_b, _) = measure_allocs(|| opt(state, 1));
        let mut a_sum = 0.0f64;
        let mut b_sum = 0.0f64;
        for _ in 0..2 {
            let t0 = Instant::now();
            black_box(base(state, iters));
            a_sum += t0.elapsed().as_nanos() as f64 / iters as f64;
            let t1 = Instant::now();
            black_box(opt(state, iters));
            b_sum += t1.elapsed().as_nanos() as f64 / iters as f64;
        }
        let a_avg = a_sum * 0.5;
        let b_avg = b_sum * 0.5;
        let speedup = a_avg / b_avg.max(0.01);
        eprintln!(
            "ABAB {name}: base={a_avg:.1} ns ({alloc_a} allocs) -> opt={b_avg:.1} ns ({alloc_b} allocs) [{speedup:.2}x]"
        );
        assert_eq!(alloc_b, 0, "{name} optimized path must perform 0 allocs");
        (a_avg, b_avg, alloc_a, alloc_b)
    }

    let mut summary = String::new();
    let mut hk_state = (&mut ov_body, &mut ov_out, &mut ov_decoded);
    let (ha, hb, hal, hbl) = run_abab(
        "hotkeys_dispatch_and_override",
        n_hot,
        &mut hk_state,
        |_, iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                let d = broker.dispatch(ctrl_alt, "m", &focus_native).unwrap();
                let s = ref_encode_overrides(&overrides).unwrap();
                let dec = decode_overrides(&s, &sys_hotkeys).unwrap();
                acc = acc.wrapping_add(
                    usize::from(matches!(d, HotkeyDispatchTarget::App { .. })) + dec.len() + i,
                );
            }
            acc
        },
        |(body, out, decoded), iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                let d = broker
                    .dispatch_with(
                        ctrl_alt,
                        "m",
                        &focus_native,
                        |s| s.id.len(),
                        |a| a.action_id.len(),
                    )
                    .unwrap();
                UserHotkeyOverride::encode_into(&overrides, body, out).unwrap();
                UserHotkeyOverride::decode_into(out, &sys_hotkeys, decoded).unwrap();
                acc = acc.wrapping_add(d + decoded.len() + i);
            }
            acc
        },
    );
    let _ = write!(summary, "hotkeys={ha:.1}->{hb:.1}ns({hal}->{hbl}); ");

    let mut td_state = (&mut trays, &mut decorations);
    let (ta, tb, tal, tbl) = run_abab(
        "tray_validate_invoke_and_decor",
        n_hot,
        &mut td_state,
        |(tr, dec), iters| {
            let mut acc = 0usize;
            for _ in 0..iters {
                validate_spec.validate().unwrap();
                let inv = tr.invoke_menu_action(tid, "dev-speakers").unwrap();
                let d = dec
                    .negotiate_window(wid, owner_a.clone(), "Mixer Steady Title", caps)
                    .unwrap();
                acc = acc
                    .wrapping_add(inv.action_id.len() + usize::from(d.emergency_close_affordance));
            }
            acc
        },
        |(tr, dec), iters| {
            let mut acc = 0usize;
            for _ in 0..iters {
                validate_spec.validate().unwrap();
                let inv = tr.invoke_menu_action_ref(tid, "dev-speakers").unwrap();
                let d = dec
                    .negotiate_window_borrowed(wid, &owner_a, "Mixer Steady Title", caps)
                    .unwrap();
                acc = acc
                    .wrapping_add(inv.action_id.len() + usize::from(d.emergency_close_affordance));
            }
            acc
        },
    );
    let _ = write!(summary, "tray_decor={ta:.1}->{tb:.1}ns({tal}->{tbl}); ");

    let mut cat_codec_state = (
        &catalog_ro,
        &mut vis,
        &mut cat_body,
        &mut cat_out,
        &mut cat_snap,
    );
    let (ca, cb, cal, cbl) = run_abab(
        "catalog_visible_search_and_crncat01_codec",
        n_cat,
        &mut cat_codec_state,
        |(cat, _, _, _, _), iters| {
            let mut acc = 0usize;
            for _ in 0..iters {
                let v = cat.launcher_visible_apps();
                let enc = cat.encode_policy();
                let snap = decode_policy_snapshot(&enc).unwrap();
                acc = acc.wrapping_add(v.len() + snap.overrides.len());
            }
            acc
        },
        |(cat, v_buf, body, out, snap), iters| {
            let mut acc = 0usize;
            for _ in 0..iters {
                cat.launcher_visible_apps_into(v_buf);
                cat.encode_policy_into(body, out);
                decode_policy_snapshot_into(out, snap).unwrap();
                acc = acc.wrapping_add(v_buf.len() + snap.overrides.len());
            }
            acc
        },
    );
    let _ = write!(summary, "catalog_codec={ca:.1}->{cb:.1}ns({cal}->{cbl}); ");

    let mut cat_apply_base = catalog_ro.clone();
    let mut cat_apply_opt = catalog;
    let mut cat_apply_state = (
        &catalog_ro,
        &mut cat_apply_base,
        &mut cat_apply_opt,
        &mut hits,
    );
    let (sa, sb, sal, sbl) = run_abab(
        "catalog_search_and_apply_persisted",
        n_cat,
        &mut cat_apply_state,
        |(cat_ro, cat_b, _, _), iters| {
            let mut acc = 0usize;
            for _ in 0..iters {
                let mut naive_hits: Vec<_> = cat_ro
                    .entries()
                    .filter(|e| e.show_in_launcher())
                    .filter(|e| {
                        e.descriptor
                            .title
                            .to_ascii_lowercase()
                            .contains("suite app")
                            || e.descriptor.app_id.as_str().contains("suite app")
                    })
                    .collect();
                naive_hits.sort_by(|a, b| {
                    a.descriptor
                        .title
                        .cmp(&b.descriptor.title)
                        .then_with(|| a.descriptor.app_id.cmp(&b.descriptor.app_id))
                });
                let snap = decode_policy_snapshot(&encoded_cat).unwrap();
                let mut autostart_seen = std::collections::BTreeSet::new();
                for e in cat_b.entries() {
                    if e.policy.boot_autostart {
                        autostart_seen.insert(e.descriptor.app_id.clone());
                    }
                }
                for ov in &snap.overrides {
                    if ov.policy.boot_autostart {
                        autostart_seen.insert(ov.app_id.clone());
                    } else {
                        autostart_seen.remove(&ov.app_id);
                    }
                }
                for g in snap.groups {
                    cat_b.upsert_group(g).unwrap();
                }
                for ov in snap.overrides {
                    let _ = cat_b
                        .set_launcher_visibility(&ov.app_id, ov.policy.show_in_launcher_override);
                }
                acc = acc.wrapping_add(naive_hits.len() + autostart_seen.len());
            }
            acc
        },
        |(cat_ro, _, cat_o, h_buf), iters| {
            let mut acc = 0usize;
            for _ in 0..iters {
                cat_ro.search_apps_into("suite app", h_buf);
                cat_o.apply_persisted_policy(&encoded_cat).unwrap();
                acc = acc.wrapping_add(h_buf.len());
            }
            acc
        },
    );
    let _ = write!(
        summary,
        "catalog_search_apply={sa:.1}->{sb:.1}ns({sal}->{sbl}); "
    );

    let (ma, mb, mal, mbl) = run_abab(
        "app_model_win11_placement_and_shares",
        n_mod,
        &mut placed_out,
        |_, iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                let r = resolve_windows_placement(win_app, &profiles).unwrap();
                let sh = shares_home(&entries[i % entries.len()], &profiles, &apps);
                acc = acc.wrapping_add(r.overlay_id.len() + usize::from(sh));
            }
            acc
        },
        |out_buf, iters| {
            let mut acc = 0usize;
            for i in 0..iters {
                index
                    .resolve_windows_placement_into(win_app, &profiles, out_buf)
                    .unwrap();
                let sh = index.shares_home(&entries[i % entries.len()], &profiles, &apps);
                acc = acc.wrapping_add(out_buf.overlay_id.len() + usize::from(sh));
            }
            acc
        },
    );
    let _ = write!(summary, "app_model={ma:.1}->{mb:.1}ns({mal}->{mbl})");
    eprintln!("ABAB SUMMARY: {summary}");
}
