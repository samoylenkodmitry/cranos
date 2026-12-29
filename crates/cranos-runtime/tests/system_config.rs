use cranos_runtime::block_volume::{
    GPT_VOLUME_TYPE_GUID, HEADER, Id, crc32_ieee, discover_all_volumes,
};
use cranos_runtime::desktop_look::{Accent, Appearance, DesktopLook};
use cranos_runtime::hotkeys::{HotkeyChord, KEYBOARD_SWITCH, earlier_binding};
use cranos_runtime::keyboard::Layout;
use cranos_runtime::linux_app;
use cranos_runtime::system_config::{
    BootApp, BuiltinBootApp, DisplayLayout, DisplayOutputPref, LaunchPersistence, MAGIC,
    MAX_BOOT_APPS, MAX_BYTES, MAX_CONTAINER_PREFS, SystemConfig, VrConfig, VrRuntimePref,
    container_key, stream_save_outcome,
};
use cranos_runtime::time_zone::{ClockStyle, Zone};
use cranos_runtime::vr_bus::Codec;
use cranos_runtime::vr_presentation::StreamPreferences;

#[test]
fn system_config_roundtrip_and_corruption_rejection() {
    let mut cfg = SystemConfig {
        vr: VrConfig {
            runtime: VrRuntimePref::SteamVr,
            stream: StreamPreferences {
                scale_pct: 85,
                refresh_hz: 120,
                bitrate_mbps: Some(150),
                preferred_codec: Codec::H264,
                predict_poses: true,
            },
            floor_offset_mm: -140,
        },
        ..SystemConfig::default()
    };
    cfg.set_boot_on_start(BootApp::Builtin(BuiltinBootApp::Files), true)
        .unwrap();
    cfg.set_boot_on_start(BootApp::Container(String::from("venus/chrome+venus")), true)
        .unwrap();
    cfg.set_container_persistence("chrome/chrome", LaunchPersistence::Temporary)
        .unwrap();
    cfg.set_container_persistence(
        "vrsteam/steam+venus+vrbus+opencomposite",
        LaunchPersistence::Saved,
    )
    .unwrap();

    let encoded = cfg.encode().unwrap();
    let decoded = SystemConfig::decode(&encoded).unwrap();
    assert_eq!(decoded, cfg);
    assert!((decoded.vr.apply_floor_offset(-1.60) - (-1.74)).abs() < 1e-5);

    // Hotkeys, separated ContainerProfiles, and AppRecords round-trip cleanly.
    let mut rich = cfg.clone();
    rich.set_hotkey(cranos_runtime::hotkeys::HotkeyBinding {
        id: String::from("custom_shot"),
        chord: cranos_runtime::hotkeys::HotkeyChord::parse("Ctrl+Shift+PrintScreen").unwrap(),
        action: cranos_runtime::hotkeys::HotkeyAction::Screenshot,
        intercept_in_guest: true,
    })
    .unwrap();
    rich.upsert_profile(cranos_runtime::app_model::ContainerProfile::new_default(
        String::from("desktop_shared"),
        String::from("Shared Desktop"),
        String::from("desktop"),
    ))
    .unwrap();
    rich.upsert_app(cranos_runtime::app_model::AppRecord {
        id: String::from("win_beatsaber"),
        label: String::from("Beat Saber"),
        source: cranos_runtime::app_model::AppSource::Windows,
        command: String::from("/ntfs2/steamwin/steamapps/common/Beat Saber/Beat Saber.exe"),
        backend: cranos_runtime::app_model::AppBackend::LinuxWine,
        container_target: cranos_runtime::app_model::ContainerTarget::Assigned(String::from(
            "desktop_shared",
        )),
        steam_app_id: Some(String::from("620980")),
        library_root: Some(String::from("/ntfs2/steamwin")),
    })
    .unwrap();
    let rich_enc = rich.encode().unwrap();
    assert_eq!(SystemConfig::decode(&rich_enc).unwrap(), rich);

    // Flipping any byte in header or payload must fail closed on CRC32 / magic.
    for idx in [0usize, 7, 8, 12, encoded.len() - 1] {
        let mut bad = encoded.clone();
        bad[idx] ^= 0x55;
        assert!(SystemConfig::decode(&bad).is_err(), "byte {idx} must fail");
    }

    // Out-of-range VR knobs are rejected both on encode and decode.
    let mut bad_fps = cfg.clone();
    bad_fps.vr.stream.refresh_hz = 60;
    assert!(bad_fps.encode().is_err());

    let mut bad_scale = cfg.clone();
    bad_scale.vr.stream.scale_pct = 75;
    assert!(bad_scale.encode().is_err());

    let mut bad_floor = cfg.clone();
    bad_floor.vr.floor_offset_mm = 1500;
    assert!(bad_floor.encode().is_err());
}

#[test]
fn container_persistence_defaults_and_vr_runtime_selection() {
    let catalog = linux_app::parse(
        b"chrome chrome+web+home=0123456789abcdef0123456789abcdef Google Chrome\n\
          calc calc Calculator\n\
          vr vr+web+render=venus+nvenc+vrbus+openvr=opencomposite+home=fedcba9876543210fedcba9876543210 Steam Direct\n\
          vr vr+web+render=venus+nvenc+vrbus+openvr=steamvr+home=fedcba9876543210fedcba9876543210 SteamVR\n",
    )
    .unwrap();

    let mut cfg = SystemConfig::default();
    // Bound home defaults to Saved; unbound container always defaults to Temporary.
    assert!(!cfg.default_temporary(&catalog[0]));
    assert!(cfg.default_temporary(&catalog[1]));
    // Default VR runtime prefers OpenComposite/Direct OpenXR entry.
    assert_eq!(cfg.preferred_vr_entry(&catalog), Some(2));

    // User override switches Chrome's default launch to Temporary and VR to SteamVR.
    cfg.set_container_persistence(&container_key(&catalog[0]), LaunchPersistence::Temporary)
        .unwrap();
    cfg.vr.runtime = VrRuntimePref::SteamVr;
    assert!(cfg.default_temporary(&catalog[0]));
    assert_eq!(cfg.preferred_vr_entry(&catalog), Some(3));
}

#[test]
fn container_table_capacity_clear_stale_and_preserve_absent() {
    let mut cfg = SystemConfig::default();
    for i in 0..MAX_CONTAINER_PREFS {
        cfg.set_container_persistence(&format!("pkg{i}/app"), LaunchPersistence::Temporary)
            .unwrap();
    }
    assert_eq!(
        cfg.set_container_persistence("overflow/app", LaunchPersistence::Temporary),
        Err("too many container preferences")
    );

    // Absent/unloaded container keys remain preserved across encode/decode until explicitly cleared.
    let encoded = cfg.encode().unwrap();
    let mut decoded = SystemConfig::decode(&encoded).unwrap();
    assert_eq!(decoded.containers.len(), MAX_CONTAINER_PREFS);
    assert_eq!(
        decoded.container_persistence("pkg7/app"),
        Some(LaunchPersistence::Temporary)
    );

    // Explicitly clearing one stale key frees its slot for a replacement app.
    assert_eq!(decoded.clear_container_persistence("pkg7/app"), Ok(true));
    assert_eq!(decoded.clear_container_persistence("pkg7/app"), Ok(false));
    assert_eq!(decoded.container_persistence("pkg7/app"), None);
    assert!(decoded.clear_container_persistence("bad key").is_err());

    decoded
        .set_container_persistence("replacement/app", LaunchPersistence::Saved)
        .unwrap();
    let reencoded = decoded.encode().unwrap();
    let final_cfg = SystemConfig::decode(&reencoded).unwrap();
    assert_eq!(final_cfg.containers.len(), MAX_CONTAINER_PREFS);
    assert_eq!(final_cfg.container_persistence("pkg7/app"), None);
    assert_eq!(
        final_cfg.container_persistence("replacement/app"),
        Some(LaunchPersistence::Saved)
    );
}

#[test]
fn stream_save_outcome_surfaces_unavailable_store_warning() {
    let ok = stream_save_outcome("Refresh rate 120 Hz.", Ok(()));
    assert!(ok.persisted);
    assert_eq!(ok.warning, None);
    assert_eq!(ok.message, "Refresh rate 120 Hz.");

    let warn = stream_save_outcome(
        "Refresh rate 120 Hz.",
        Err("ESP config write failed: read-only"),
    );
    assert!(!warn.persisted);
    assert_eq!(
        warn.warning.as_deref(),
        Some("ESP config write failed: read-only")
    );
    assert!(warn.message.contains("session only"), "{}", warn.message);
    assert!(warn.message.contains("read-only"), "{}", warn.message);
}

#[test]
fn discover_all_volumes_lists_raw_gpt_and_flags_duplicates() {
    let id_raw = Id::parse("0123456789abcdef0123456789abcdef").unwrap();
    let id_gpt = Id::parse("fedcba9876543210fedcba9876543210").unwrap();
    assert_eq!(id_raw.to_hex(), "0123456789abcdef0123456789abcdef");

    let sector_size = 512usize;
    let total_sectors = (256u64 << 20) / sector_size as u64;
    let part_start_lba = 2048u64;
    let part_sectors = ((64u64 << 20) + HEADER as u64) / sector_size as u64;
    let part_end_lba = part_start_lba + part_sectors - 1;
    let num_entries = 128usize;
    let entry_size = 128usize;
    let table_bytes = num_entries * entry_size;
    let table_sectors = (table_bytes / sector_size) as u64;

    let mut mbr = vec![0u8; sector_size];
    mbr[446 + 4] = 0xEE;
    mbr[446 + 8..446 + 12].copy_from_slice(&1u32.to_le_bytes());
    mbr[446 + 12..446 + 16].copy_from_slice(&((total_sectors - 1) as u32).to_le_bytes());
    mbr[510] = 0x55;
    mbr[511] = 0xAA;

    let mut entries = vec![0u8; table_bytes];
    entries[0..16].copy_from_slice(&GPT_VOLUME_TYPE_GUID);
    entries[16..32].copy_from_slice(&[7u8; 16]);
    entries[32..40].copy_from_slice(&part_start_lba.to_le_bytes());
    entries[40..48].copy_from_slice(&part_end_lba.to_le_bytes());
    let entries_crc = crc32_ieee(&entries);

    let make_hdr = |my_lba: u64, alt_lba: u64, entries_lba: u64| {
        let mut h = vec![0u8; sector_size];
        h[0..8].copy_from_slice(b"EFI PART");
        h[8..12].copy_from_slice(&0x0001_0000u32.to_le_bytes());
        h[12..16].copy_from_slice(&92u32.to_le_bytes());
        h[24..32].copy_from_slice(&my_lba.to_le_bytes());
        h[32..40].copy_from_slice(&alt_lba.to_le_bytes());
        h[40..48].copy_from_slice(&(2 + table_sectors).to_le_bytes());
        h[48..56].copy_from_slice(&(total_sectors - 2 - table_sectors).to_le_bytes());
        h[56..72].copy_from_slice(&[0x42u8; 16]);
        h[72..80].copy_from_slice(&entries_lba.to_le_bytes());
        h[80..84].copy_from_slice(&(num_entries as u32).to_le_bytes());
        h[84..88].copy_from_slice(&(entry_size as u32).to_le_bytes());
        h[88..92].copy_from_slice(&entries_crc.to_le_bytes());
        let crc = crc32_ieee(&h[..92]);
        h[16..20].copy_from_slice(&crc.to_le_bytes());
        h
    };
    let pri_hdr = make_hdr(1, total_sectors - 1, 2);
    let bak_hdr = make_hdr(total_sectors - 1, 1, total_sectors - 1 - table_sectors);

    let raw_hdr = id_raw.header(64 << 20);
    let gpt_hdr = id_gpt.header(64 << 20);

    // Disk 0: raw id_raw; Disk 1: GPT part 1 with id_gpt; Disk 2: duplicate raw id_raw.
    let disks = [
        (sector_size, total_sectors),
        (sector_size, total_sectors),
        (sector_size, total_sectors),
    ];
    let vols = discover_all_volumes(&disks, |disk, off, dst| {
        dst.fill(0);
        match disk {
            0 | 2 => {
                if off == 0 && dst.len() == HEADER {
                    dst.copy_from_slice(&raw_hdr);
                }
            }
            1 => {
                let ss = sector_size as u64;
                if off == 0 && dst.len() == HEADER {
                    dst[..sector_size].copy_from_slice(&mbr);
                } else if off == ss {
                    dst.copy_from_slice(&pri_hdr);
                } else if off == (total_sectors - 1) * ss {
                    dst.copy_from_slice(&bak_hdr);
                } else if off == 2 * ss || off == (total_sectors - 1 - table_sectors) * ss {
                    dst.copy_from_slice(&entries);
                } else if off == part_start_lba * ss && dst.len() == HEADER {
                    dst.copy_from_slice(&gpt_hdr);
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    });

    assert_eq!(vols.len(), 3);
    assert_eq!(vols[0].id, id_raw);
    assert_eq!(vols[0].gpt_part, None);
    assert!(vols[0].duplicate);
    assert_eq!(vols[1].id, id_gpt);
    assert_eq!(vols[1].gpt_part, Some(1));
    assert!(!vols[1].duplicate);
    assert_eq!(vols[2].id, id_raw);
    assert!(vols[2].duplicate);
}

#[test]
fn boot_on_start_roundtrip_limits_and_rejection() {
    let catalog = linux_app::parse(
        b"venus chrome+web+render=venus Google Chrome (Web)\n\
          desktop calc Calculator\n",
    )
    .unwrap();
    let chrome_key = container_key(&catalog[0]);
    assert_eq!(chrome_key, "venus/chrome+venus");

    let mut cfg = SystemConfig::default();
    assert!(!cfg.container_boot_on_start(&catalog[0]));
    assert!(!cfg.boot_on_start(&BootApp::Builtin(BuiltinBootApp::Files)));

    assert_eq!(
        cfg.set_boot_on_start(BootApp::Container(chrome_key.clone()), true),
        Ok(true)
    );
    assert_eq!(
        cfg.set_boot_on_start(BootApp::Container(chrome_key.clone()), true),
        Ok(false)
    );
    assert_eq!(
        cfg.set_boot_on_start(BootApp::Builtin(BuiltinBootApp::Files), true),
        Ok(true)
    );
    assert!(cfg.container_boot_on_start(&catalog[0]));
    assert!(!cfg.container_boot_on_start(&catalog[1]));
    assert!(cfg.boot_on_start(&BootApp::Builtin(BuiltinBootApp::Files)));

    let encoded = cfg.encode().unwrap();
    let mut decoded = SystemConfig::decode(&encoded).unwrap();
    assert_eq!(decoded, cfg);
    assert!(decoded.container_boot_on_start(&catalog[0]));
    assert!(decoded.boot_on_start(&BootApp::Builtin(BuiltinBootApp::Files)));

    // Unchecking removes the entry cleanly and persists empty list.
    assert_eq!(
        decoded.set_boot_on_start(BootApp::Container(chrome_key.clone()), false),
        Ok(true)
    );
    assert_eq!(
        decoded.set_boot_on_start(BootApp::Container(chrome_key.clone()), false),
        Ok(false)
    );
    let redecoded = SystemConfig::decode(&decoded.encode().unwrap()).unwrap();
    assert!(!redecoded.container_boot_on_start(&catalog[0]));
    assert!(redecoded.boot_on_start(&BootApp::Builtin(BuiltinBootApp::Files)));

    // Invalid keys and parse errors fail closed.
    assert!(BootApp::parse("unknown:foo").is_err());
    assert!(BootApp::parse("builtin:nope").is_err());
    assert!(BootApp::parse("container:bad key").is_err());
    assert!(
        cfg.set_boot_on_start(BootApp::Container(String::from("bad key")), true)
            .is_err()
    );

    // Capacity limit MAX_BOOT_APPS is enforced.
    let mut full = SystemConfig::default();
    for i in 0..MAX_BOOT_APPS {
        full.set_boot_on_start(BootApp::Container(format!("pkg{i}/app")), true)
            .unwrap();
    }
    assert_eq!(
        full.set_boot_on_start(BootApp::Builtin(BuiltinBootApp::Chat), true),
        Err("too many boot-on-start apps")
    );
    assert_eq!(SystemConfig::decode(&full.encode().unwrap()).unwrap(), full);
}

#[test]
fn display_output_preferences_roundtrip_and_reject_invalid_connectors() {
    let mut cfg = SystemConfig::default();
    cfg.set_display_pref(DisplayOutputPref {
        name: String::from("HDMI-A-1"),
        enabled: true,
        width: 3840,
        height: 2160,
        millihz: 60000,
        layout: DisplayLayout::ExtendRight,
    })
    .unwrap();
    cfg.set_display_pref(DisplayOutputPref {
        name: String::from("eDP-1"),
        enabled: true,
        width: 1920,
        height: 1080,
        millihz: 144014,
        layout: DisplayLayout::Mirror,
    })
    .unwrap();
    let decoded = SystemConfig::decode(&cfg.encode().unwrap()).unwrap();
    assert_eq!(decoded, cfg);
    assert_eq!(
        decoded.display_pref("HDMI-A-1").unwrap().layout,
        DisplayLayout::ExtendRight
    );
    assert!(
        cfg.set_display_pref(DisplayOutputPref {
            name: String::from("BOGUS-1"),
            enabled: true,
            width: 1920,
            height: 1080,
            millihz: 60000,
            layout: DisplayLayout::Mirror,
        })
        .is_err()
    );
}

#[test]
fn desktop_look_roundtrip_keeps_old_files_readable() {
    let usual = SystemConfig::default().encode().unwrap();
    assert!(!String::from_utf8_lossy(&usual[12..]).contains("desktop."));
    assert_eq!(
        SystemConfig::decode(&usual).unwrap().look,
        DesktopLook::default()
    );

    for appearance in Appearance::ALL {
        for accent in Accent::ALL {
            let cfg = SystemConfig {
                look: DesktopLook { appearance, accent },
                ..SystemConfig::default()
            };
            assert_eq!(
                SystemConfig::decode(&cfg.encode().unwrap()).unwrap().look,
                cfg.look
            );
        }
    }
}

#[test]
fn the_clock_settings_keep_old_files_and_later_zones() {
    // A file from before the clock settings loads. A file without a change has no new key.
    let usual = SystemConfig::default().encode().unwrap();
    assert!(!String::from_utf8_lossy(&usual[12..]).contains("time."));
    assert_eq!(SystemConfig::decode(&usual).unwrap().time.zone, None);

    let mut cfg = SystemConfig::default();
    cfg.set_zone(Zone::find("Asia/Kolkata"));
    cfg.set_clock(ClockStyle::Hours12);
    cfg.set_network_time(false);
    assert_eq!(SystemConfig::decode(&cfg.encode().unwrap()).unwrap(), cfg);
    cfg.set_network_time(true);
    assert_eq!(SystemConfig::decode(&cfg.encode().unwrap()).unwrap(), cfg);

    // A zone that this version does not know leaves the other settings alone and stays in the file.
    let later = "vr.fps=90\ntime.zone=Mars/Base\ntime.clock=decimal\ntime.network=radio\n";
    let mut cfg = SystemConfig::decode(&file(later)).unwrap();
    assert_eq!(
        (cfg.vr.stream.refresh_hz, cfg.time),
        (90, Default::default())
    );
    assert_eq!(
        cfg.unknown,
        [
            "time.zone=Mars/Base",
            "time.clock=decimal",
            "time.network=radio"
        ]
    );
    // Each choice of the user replaces its own line.
    cfg.set_clock(ClockStyle::Hours12);
    assert_eq!(cfg.unknown, ["time.zone=Mars/Base", "time.network=radio"]);
    cfg.set_network_time(false);
    assert_eq!(cfg.unknown, ["time.zone=Mars/Base"]);
    cfg.set_zone(None);
    assert!(cfg.unknown.is_empty());
    let saved = String::from_utf8(cfg.encode().unwrap()[12..].to_vec()).unwrap();
    assert!(
        saved.contains("time.clock=12h\n") && !saved.contains("time.zone"),
        "{saved}"
    );
}

#[test]
fn windows_has_the_chosen_number_of_processors() {
    let mut cfg = SystemConfig::default();
    let usual = cfg.encode().unwrap();
    assert_eq!(cfg.windows_processors(), 2);
    for count in [4, 2, 1] {
        cfg.set_windows_processors(Some(count)).unwrap();
        let bytes = cfg.encode().unwrap();
        // The choice of the default stays in the file, because a later CranOS can have another default.
        assert!(String::from_utf8_lossy(&bytes).contains(&format!("windows.processors={count}\n")));
        cfg = SystemConfig::decode(&bytes).unwrap();
        assert_eq!(
            (cfg.windows_processors, cfg.windows_processors()),
            (Some(count), count.into())
        );
    }
    for wrong in [0, 5, 255] {
        assert!(cfg.set_windows_processors(Some(wrong)).is_err());
    }
    assert_eq!(cfg.windows_processors(), 1);
    cfg.set_windows_processors(None).unwrap();
    assert_eq!(
        (cfg.encode().unwrap(), cfg.windows_processors()),
        (usual, 2)
    );

    // A number of a later version leaves the other settings alone. It stays in the file until the person changes it.
    let mut cfg = SystemConfig::decode(&file("vr.fps=90\nwindows.processors=8\n")).unwrap();
    assert_eq!(
        (cfg.vr.stream.refresh_hz, cfg.windows_processors()),
        (90, 2)
    );
    assert_eq!(cfg.unknown, ["windows.processors=8"]);
    cfg.set_windows_processors(Some(1)).unwrap();
    assert!(cfg.unknown.is_empty());
}

#[test]
fn a_muted_container_stays_muted_until_the_person_changes_it() {
    let mut cfg = SystemConfig::default();
    let usual = cfg.encode().unwrap();
    assert!(!String::from_utf8_lossy(&usual[12..]).contains("notices."));
    cfg.set_muted("desktop/chat", true).unwrap();
    cfg.set_muted("desktop/chat", true).unwrap();
    cfg.set_muted("desktop/mail", true).unwrap();
    let mut cfg = SystemConfig::decode(&cfg.encode().unwrap()).unwrap();
    assert_eq!(cfg.muted, ["desktop/chat", "desktop/mail"]);
    cfg.set_muted("desktop/chat", false).unwrap();
    assert!(!cfg.is_muted("desktop/chat") && cfg.is_muted("desktop/mail"));
    cfg.set_muted("desktop/mail", false).unwrap();
    assert_eq!(cfg.encode().unwrap(), usual);

    assert!(cfg.set_muted("desktop/chat=on\nvr.fps", true).is_err());
    // A value from a later version stays in the file until the person changes it.
    let mut cfg = SystemConfig::decode(&file("notices.desktop/chat=quiet\n")).unwrap();
    assert_eq!(
        (cfg.muted.len(), &cfg.unknown[..]),
        (0, &["notices.desktop/chat=quiet".to_string()][..])
    );
    cfg.set_muted("desktop/chat", false).unwrap();
    assert!(cfg.unknown.is_empty());
    let twice = "notices.desktop/chat=off\nnotices.desktop/chat=off\n";
    assert_eq!(
        SystemConfig::decode(&file(twice)).unwrap().muted,
        ["desktop/chat"]
    );
}

#[test]
fn the_keyboard_settings_keep_old_files_and_later_layouts() {
    let usual = SystemConfig::default();
    assert!(!String::from_utf8_lossy(&usual.encode().unwrap()[12..]).contains("keyboard"));
    assert_eq!(
        usual
            .effective_hotkeys()
            .last()
            .unwrap()
            .chord
            .display_label(),
        "Super+Space"
    );

    let mut cfg = SystemConfig::default();
    cfg.set_keyboard_layouts(Layout::parse_list("us,de").unwrap());
    let mut switch = cfg.effective_hotkeys().pop().unwrap();
    switch.chord = HotkeyChord::parse("ctrl+space").unwrap();
    cfg.set_hotkey(switch.clone()).unwrap();
    // The other shortcuts stay at their defaults. An older desktop refuses a file with an unknown
    // action in the list of shortcuts, so the switch stays out of that list.
    assert!(!cfg.hotkeys_custom);
    let saved = String::from_utf8(cfg.encode().unwrap()[12..].to_vec()).unwrap();
    assert!(
        !saved
            .lines()
            .any(|line| line.starts_with("hotkey") && line.contains("system:keyboard")),
        "{saved}"
    );
    let back = SystemConfig::decode(&cfg.encode().unwrap()).unwrap();
    assert_eq!(back, cfg);
    assert_eq!(back.effective_hotkeys().last(), Some(&switch));

    assert!(cfg.remove_hotkey(KEYBOARD_SWITCH));
    let cfg = SystemConfig::decode(&cfg.encode().unwrap()).unwrap();
    assert!(
        cfg.effective_hotkeys()
            .iter()
            .all(|hotkey| hotkey.id != KEYBOARD_SWITCH)
    );

    // Settings from a later version stay in the file until the person changes them.
    let later = "vr.fps=90\nkeyboard.layouts=us,xx\nkeyboard.switch=fn+globe\n";
    let mut cfg = SystemConfig::decode(&file(later)).unwrap();
    assert_eq!(
        (cfg.vr.stream.refresh_hz, cfg.keyboard_layouts.len()),
        (90, 0)
    );
    assert_eq!(
        cfg.unknown,
        ["keyboard.layouts=us,xx", "keyboard.switch=fn+globe"]
    );
    cfg.set_keyboard_layouts(Layout::parse_list("fr").unwrap());
    cfg.reset_hotkeys();
    assert!(cfg.unknown.is_empty());
}

#[test]
fn an_older_shortcut_keeps_its_keys() {
    let mut cfg = SystemConfig::default();
    let mut clipboard = cfg
        .effective_hotkeys()
        .into_iter()
        .find(|hotkey| hotkey.id == "clipboard")
        .unwrap();
    assert_eq!(
        earlier_binding(&cfg.effective_hotkeys(), KEYBOARD_SWITCH),
        None
    );
    clipboard.chord = HotkeyChord::parse("super+space").unwrap();
    cfg.set_hotkey(clipboard).unwrap();
    let all = cfg.effective_hotkeys();
    let first = all
        .iter()
        .find(|hotkey| hotkey.chord == HotkeyChord::parse("super+space").unwrap());
    assert_eq!(first.unwrap().id, "clipboard");
    assert_eq!(
        earlier_binding(&all, KEYBOARD_SWITCH).unwrap().id,
        "clipboard"
    );
    assert_eq!(earlier_binding(&all, "clipboard"), None);
    // The action belongs to its own binding only.
    let mut other = all.last().unwrap().clone();
    other.id = "other".into();
    assert!(cfg.set_hotkey(other).is_err());
}

fn file(body: &str) -> Vec<u8> {
    let mut file = MAGIC.to_vec();
    file.extend_from_slice(&crc32_ieee(body.as_bytes()).to_le_bytes());
    file.extend_from_slice(body.as_bytes());
    file
}

#[test]
fn an_older_desktop_reads_the_list_with_the_lock_screen() {
    let mut cfg = SystemConfig::default();
    assert!(cfg.remove_hotkey("layout"));
    let saved = String::from_utf8(cfg.encode().unwrap()[12..].to_vec()).unwrap();
    let old: Vec<_> = saved
        .lines()
        .filter(|line| line.starts_with("hotkey."))
        .collect();
    assert_eq!(old.len(), 3, "{saved}");
    assert!(old.iter().all(|line| !line.contains("lock")), "{saved}");
    assert_eq!(SystemConfig::decode(&cfg.encode().unwrap()).unwrap(), cfg);

    let later = "hotkeys.custom=on\nhotkeys.new.sleep=super+s|system:sleep|on\n";
    assert_eq!(
        SystemConfig::decode(&file(later)).unwrap().unknown,
        ["hotkeys.new.sleep=super+s|system:sleep|on"]
    );
}

const LATER: [&str; 7] = [
    "network.proxy = http://10.0.2.2:3128?a=b",
    "vr.foveation=high",
    "profile.work.color=teal",
    "app.notes.icon=pencil",
    "boot_app.builtin.weather=on",
    "boot_app.script.tidy=daily",
    "intent.application/x-later.open=native:files",
];

#[test]
fn keys_of_a_later_version_go_back_into_the_file_unchanged() {
    let known = "vr.fps=90\ndesktop.accent=pink\nprofile.work.label=Work\napp.notes.label=Notes\n";
    let mut cfg = SystemConfig::decode(&file(&format!("{}\n{known}", LATER.join("\n")))).unwrap();
    assert_eq!(cfg.unknown, LATER);
    assert_eq!(cfg.look.accent, Accent::Pink);
    assert_eq!((cfg.profiles.len(), cfg.apps.len()), (1, 1));

    // A change of a known setting keeps every other line.
    cfg.look.appearance = Appearance::Light;
    let saved = String::from_utf8(cfg.encode().unwrap()[12..].to_vec()).unwrap();
    for line in LATER {
        assert_eq!(saved.lines().filter(|l| *l == line).count(), 1, "{line}");
    }
    assert_eq!(SystemConfig::decode(&file(&saved)).unwrap(), cfg);

    // A field alone does not make a record. A removed record takes its fields along.
    let alone =
        SystemConfig::decode(&file("profile.work.color=teal\napp.notes.icon=pencil\n")).unwrap();
    assert!(alone.profiles.is_empty() && alone.apps.is_empty());
    assert!(cfg.remove_profile("work"));
    assert!(cfg.remove_app("notes"));
    assert_eq!(cfg.unknown, [&LATER[..2], &LATER[4..]].concat());
}

#[test]
fn a_known_key_with_a_bad_value_is_an_error() {
    for (line, error) in [
        ("vr.fps=fast", "invalid vr.fps"),
        ("desktop.accent=plaid", "invalid desktop.accent"),
        ("audio.muted=maybe", "invalid audio.muted"),
        ("boot_app.builtin.files=later", "invalid boot_app value"),
        ("profile.work.ram=much", "invalid profile ram"),
        ("app.notes.source=nowhere", "invalid app source"),
        ("a line without a value", "malformed system config line"),
    ] {
        assert_eq!(
            SystemConfig::decode(&file(&format!("{}\n{line}\n", LATER[0]))),
            Err(error),
            "{line}"
        );
    }

    // The lines of a later version count for the size of the file.
    let mut cfg = SystemConfig::default();
    cfg.unknown.push("x".repeat(MAX_BYTES));
    assert_eq!(cfg.encode(), Err("the settings file is full"));
}

#[test]
fn system_config_roundtrips_expanded_vr_presets_and_per_sink_audio() {
    let mut cfg = SystemConfig::default();
    let default_encoded = cfg.encode().unwrap();
    let default_body = core::str::from_utf8(&default_encoded[12..]).unwrap();
    assert!(!default_body.contains("speakers_volume_pct"));
    assert!(!default_body.contains("headset_volume_pct"));

    cfg.vr.stream = StreamPreferences {
        scale_pct: 125,
        refresh_hz: 80,
        bitrate_mbps: Some(250),
        preferred_codec: Codec::Hevc,
        predict_poses: true,
    };
    cfg.audio.speakers_volume_pct = 75;
    cfg.audio.speakers_muted = false;
    cfg.audio.headset_volume_pct = 40;
    cfg.audio.headset_muted = true;
    cfg.audio.output_sink = cranos_runtime::audio::OutputSink::Both;

    let enc = cfg.encode().unwrap();
    let dec = SystemConfig::decode(&enc).unwrap();
    assert_eq!(dec, cfg);

    cfg.vr.stream.scale_pct = 50;
    cfg.vr.stream.bitrate_mbps = Some(300);
    assert_eq!(SystemConfig::decode(&cfg.encode().unwrap()).unwrap(), cfg);

    let mut bad_spk = cfg.clone();
    bad_spk.audio.speakers_volume_pct = 101;
    assert_eq!(bad_spk.encode(), Err("audio volume_pct must be 0..=100"));
    assert_eq!(
        SystemConfig::decode(&file("audio.speakers_volume_pct=101\n")),
        Err("audio volume_pct must be 0..=100")
    );
    assert_eq!(
        SystemConfig::decode(&file("audio.speakers_volume_pct=loud\n")),
        Err("invalid audio.speakers_volume_pct")
    );

    let mut bad_vr = cfg.clone();
    bad_vr.audio.headset_volume_pct = 120;
    assert_eq!(bad_vr.encode(), Err("audio volume_pct must be 0..=100"));
    assert_eq!(
        SystemConfig::decode(&file("audio.headset_volume_pct=120\n")),
        Err("audio volume_pct must be 0..=100")
    );
    assert_eq!(
        SystemConfig::decode(&file("audio.headset_volume_pct=loud\n")),
        Err("invalid audio.headset_volume_pct")
    );
}
