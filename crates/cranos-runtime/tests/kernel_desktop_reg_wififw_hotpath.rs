use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::app_model::{ContainerProfile, DEFAULT_WIN11_IMAGE_PATH};
use cranos_runtime::kernel_desktop_reg_wififw_hotpath::{
    CranposeAsciiKey, CranvrKeySpec, DesktopBridgeStatusView, DesktopGpuLabel,
    DesktopStatePrefixView, IWL_CPU1_CPU2_SEPARATOR_SECTION, IWL_PAGING_SEPARATOR_SECTION,
    IWL_TLV_API_CHANGES_SET, IWL_TLV_CMD_VERSIONS, IWL_TLV_ENABLED_CAPABILITIES,
    IWL_TLV_FW_VERSION, IWL_TLV_N_SCAN_CHANNELS, IWL_TLV_PHY_SKU, IWL_TLV_SEC_RT, IwlTlvScanError,
    PixelBox, TerminalSysInfoView, clamp_window_drag_xy, clip_pixel_box, compute_window_damage_box,
    intersect_pixel_box, map_cranpose_char_key, map_cranvr_keycode_spec,
    parse_steam_manifest_app_id, pick_best_program_files_exe, pick_best_steam_exe,
    probe_windows_vm_images, push_calendar_month_title, push_desktop_gpu_label, push_unique_str,
    scan_iwl_tlv_summary, union_pixel_box, write_app_open_tag_into,
    write_dedicated_windows_label_into, write_desktop_bridge_status_json_into,
    write_desktop_state_prefix_json_into, write_desktop_state_suffix_json_into,
    write_discovered_container_label_into, write_iwl_source_name_into,
    write_iwl_tlv_scan_error_into, write_linux_catalog_id_into, write_lossy_utf8_into,
    write_removed_app_msg_into, write_rust_app_build_detail_into, write_rust_app_window_id_into,
    write_terminal_sys_info_into,
};
use cranos_runtime::time_zone::Month;

struct CountingAlloc;

std::thread_local! {
    static ALLOC_COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_STATS: Cell<(usize, usize, usize)> = const { Cell::new((0, 0, 0)) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = ALLOC_COUNTING.try_with(|active| {
            if active.get() {
                let _ = ALLOC_STATS.try_with(|st| {
                    let (a, r, b) = st.get();
                    st.set((a + 1, r, b + layout.size()));
                });
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = ALLOC_COUNTING.try_with(|active| {
            if active.get() {
                let _ = ALLOC_STATS.try_with(|st| {
                    let (a, r, b) = st.get();
                    st.set((a, r + 1, b + new_size));
                });
            }
        });
        out
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, (usize, usize, usize)) {
    ALLOC_STATS.with(|st| st.set((0, 0, 0)));
    ALLOC_COUNTING.with(|active| active.set(true));
    let res = f();
    ALLOC_COUNTING.with(|active| active.set(false));
    let counts = ALLOC_STATS.with(|st| st.get());
    (res, counts)
}

fn push_tlv(buf: &mut Vec<u8>, tlv_type: u32, payload: &[u8]) {
    buf.extend_from_slice(&tlv_type.to_le_bytes());
    buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    buf.extend_from_slice(payload);
    let pad = (4 - (payload.len() % 4)) % 4;
    buf.extend(std::iter::repeat_n(0u8, pad));
}

fn build_synthetic_iwl_image(lmac_n: usize, umac_n: usize, paging_n: usize) -> Vec<u8> {
    let mut raw = vec![0u8; 88];
    raw[4..8].copy_from_slice(b"IWL\n");
    let human = b"77.12345.0 iwlwifi-cc-a0";
    raw[8..8 + human.len()].copy_from_slice(human);

    push_tlv(&mut raw, IWL_TLV_PHY_SKU, &0x0000_2078u32.to_le_bytes());
    let mut ver = [0u8; 12];
    ver[0..4].copy_from_slice(&77u32.to_le_bytes());
    ver[4..8].copy_from_slice(&0x12AB_CD34u32.to_le_bytes());
    ver[8..12].copy_from_slice(&77u32.to_le_bytes());
    push_tlv(&mut raw, IWL_TLV_FW_VERSION, &ver);
    push_tlv(&mut raw, IWL_TLV_N_SCAN_CHANNELS, &52u32.to_le_bytes());

    let mut api = [0u8; 8];
    api[0..4].copy_from_slice(&1u32.to_le_bytes());
    api[4..8].copy_from_slice(&0x8000_0001u32.to_le_bytes());
    push_tlv(&mut raw, IWL_TLV_API_CHANGES_SET, &api);

    let mut capa = [0u8; 8];
    capa[0..4].copy_from_slice(&2u32.to_le_bytes());
    capa[4..8].copy_from_slice(&0x0040_0100u32.to_le_bytes());
    push_tlv(&mut raw, IWL_TLV_ENABLED_CAPABILITIES, &capa);

    let cmds = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    push_tlv(&mut raw, IWL_TLV_CMD_VERSIONS, &cmds);

    for i in 0..lmac_n {
        let mut sec = Vec::with_capacity(20);
        sec.extend_from_slice(&((0x1000 + i * 64) as u32).to_le_bytes());
        sec.extend(std::iter::repeat_n((i as u8) ^ 0xA5, 64));
        push_tlv(&mut raw, IWL_TLV_SEC_RT, &sec);
    }
    push_tlv(
        &mut raw,
        IWL_TLV_SEC_RT,
        &IWL_CPU1_CPU2_SEPARATOR_SECTION.to_le_bytes(),
    );
    for i in 0..umac_n {
        let mut sec = Vec::with_capacity(20);
        sec.extend_from_slice(&(0x8000_0000u32 + (i * 64) as u32).to_le_bytes());
        sec.extend(std::iter::repeat_n((i as u8) ^ 0x5A, 64));
        push_tlv(&mut raw, IWL_TLV_SEC_RT, &sec);
    }
    if paging_n > 0 {
        push_tlv(
            &mut raw,
            IWL_TLV_SEC_RT,
            &IWL_PAGING_SEPARATOR_SECTION.to_le_bytes(),
        );
        for i in 0..paging_n {
            let mut sec = Vec::with_capacity(16);
            sec.extend_from_slice(&((i * 4096) as u32).to_le_bytes());
            sec.extend(std::iter::repeat_n(0x33u8, 32));
            push_tlv(&mut raw, IWL_TLV_SEC_RT, &sec);
        }
    }
    raw
}

fn ref_map_cranvr_keycode(code: u16, shift: bool) -> Option<CranvrKeySpec> {
    match code {
        0..=25 => {
            let base = if shift { b'A' } else { b'a' };
            Some(CranvrKeySpec::Char((base + code as u8) as char))
        }
        26..=35 => {
            const UNSHIFTED: [char; 10] = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'];
            const SHIFTED: [char; 10] = [')', '!', '@', '#', '$', '%', '^', '&', '*', '('];
            let idx = (code - 26) as usize;
            Some(CranvrKeySpec::Char(if shift {
                SHIFTED[idx]
            } else {
                UNSHIFTED[idx]
            }))
        }
        36 => Some(CranvrKeySpec::Enter),
        37 => Some(CranvrKeySpec::Tab),
        38 => Some(CranvrKeySpec::Char(' ')),
        39 => Some(CranvrKeySpec::Backspace),
        40 => Some(CranvrKeySpec::Delete),
        41 => Some(CranvrKeySpec::Escape),
        42 => Some(CranvrKeySpec::Left),
        43 => Some(CranvrKeySpec::Right),
        44 => Some(CranvrKeySpec::Up),
        45 => Some(CranvrKeySpec::Down),
        46 => Some(CranvrKeySpec::Home),
        47 => Some(CranvrKeySpec::End),
        48 => Some(CranvrKeySpec::PageUp),
        49 => Some(CranvrKeySpec::PageDown),
        50 => Some(CranvrKeySpec::Char(if shift { '_' } else { '-' })),
        51 => Some(CranvrKeySpec::Char(if shift { '+' } else { '=' })),
        52 => Some(CranvrKeySpec::Char(if shift { '{' } else { '[' })),
        53 => Some(CranvrKeySpec::Char(if shift { '}' } else { ']' })),
        54 => Some(CranvrKeySpec::Char(if shift { '|' } else { '\\' })),
        55 => Some(CranvrKeySpec::Char(if shift { ':' } else { ';' })),
        56 => Some(CranvrKeySpec::Char(if shift { '"' } else { '\'' })),
        57 => Some(CranvrKeySpec::Char(if shift { '~' } else { '`' })),
        58 => Some(CranvrKeySpec::Char(if shift { '<' } else { ',' })),
        59 => Some(CranvrKeySpec::Char(if shift { '>' } else { '.' })),
        60 => Some(CranvrKeySpec::Char(if shift { '?' } else { '/' })),
        61..=73 => Some(CranvrKeySpec::Func((code - 60) as u8)),
        74 => Some(CranvrKeySpec::PrintScreen),
        _ => None,
    }
}

fn ref_map_cranpose_char_key(c: char) -> CranposeAsciiKey {
    match c.to_ascii_uppercase() {
        ' ' => CranposeAsciiKey::Spacebar,
        'A' => CranposeAsciiKey::A,
        'B' => CranposeAsciiKey::B,
        'C' => CranposeAsciiKey::C,
        'D' => CranposeAsciiKey::D,
        'E' => CranposeAsciiKey::E,
        'F' => CranposeAsciiKey::F,
        'G' => CranposeAsciiKey::G,
        'H' => CranposeAsciiKey::H,
        'I' => CranposeAsciiKey::I,
        'J' => CranposeAsciiKey::J,
        'K' => CranposeAsciiKey::K,
        'L' => CranposeAsciiKey::L,
        'M' => CranposeAsciiKey::M,
        'N' => CranposeAsciiKey::N,
        'O' => CranposeAsciiKey::O,
        'P' => CranposeAsciiKey::P,
        'Q' => CranposeAsciiKey::Q,
        'R' => CranposeAsciiKey::R,
        'S' => CranposeAsciiKey::S,
        'T' => CranposeAsciiKey::T,
        'U' => CranposeAsciiKey::U,
        'V' => CranposeAsciiKey::V,
        'W' => CranposeAsciiKey::W,
        'X' => CranposeAsciiKey::X,
        'Y' => CranposeAsciiKey::Y,
        'Z' => CranposeAsciiKey::Z,
        '0' => CranposeAsciiKey::Zero,
        '1' => CranposeAsciiKey::One,
        '2' => CranposeAsciiKey::Two,
        '3' => CranposeAsciiKey::Three,
        '4' => CranposeAsciiKey::Four,
        '5' => CranposeAsciiKey::Five,
        '6' => CranposeAsciiKey::Six,
        '7' => CranposeAsciiKey::Seven,
        '8' => CranposeAsciiKey::Eight,
        '9' => CranposeAsciiKey::Nine,
        ',' => CranposeAsciiKey::Comma,
        '.' => CranposeAsciiKey::Period,
        '/' => CranposeAsciiKey::Slash,
        '-' => CranposeAsciiKey::Minus,
        '=' => CranposeAsciiKey::Equals,
        _ => CranposeAsciiKey::Unknown,
    }
}

#[test]
fn parity_firmware_tlv_scanner_and_formatters() {
    let raw = build_synthetic_iwl_image(3, 5, 2);
    let summary = scan_iwl_tlv_summary(&raw).expect("valid synthetic image");
    assert_eq!(summary.phy_sku, 0x0000_2078);
    assert_eq!(summary.n_scan_channels, 52);
    assert_eq!(summary.ucode_api, [0, 0x8000_0001, 0, 0]);
    assert_eq!(summary.enabled_capa, [0, 0, 0x0040_0100, 0]);
    assert_eq!(summary.fw_version_triplet, Some((77, 0x12AB_CD34, 77)));
    assert_eq!(summary.lmac_count, 3);
    assert_eq!(summary.umac_count, 5);
    assert_eq!(summary.paging_count, 2);
    assert_eq!(summary.cmd_ver_count, 2);
    assert_eq!(
        &raw[8..summary.human_version_end],
        b"77.12345.0 iwlwifi-cc-a0"
    );

    let mut buf = String::with_capacity(64);
    write_iwl_source_name_into(&mut buf, "iwlwifi-cc-a0-77.ucode", true);
    assert_eq!(buf, "iwlwifi-cc-a0-77.ucode.zst");
    write_iwl_source_name_into(&mut buf, "iwlwifi-cc-a0-77.ucode", false);
    assert_eq!(buf, "iwlwifi-cc-a0-77.ucode");

    for (err, expected) in [
        (
            IwlTlvScanError::TruncatedBeforeHeader,
            "firmware image truncated before TLV header",
        ),
        (
            IwlTlvScanError::InvalidMagic,
            "invalid Intel TLV firmware magic",
        ),
        (
            IwlTlvScanError::TruncatedTlv {
                tlv_type: 19,
                tlv_len: 9999,
            },
            "truncated TLV type=19 len=9999",
        ),
        (
            IwlTlvScanError::MissingSections,
            "firmware missing LMAC or UMAC image sections",
        ),
    ] {
        write_iwl_tlv_scan_error_into(&mut buf, err);
        assert_eq!(buf, expected);
    }

    let invalid_utf8 = b"fw-77\xFF\xFE-test\x80end";
    write_lossy_utf8_into(&mut buf, invalid_utf8);
    assert_eq!(buf, String::from_utf8_lossy(invalid_utf8).as_ref());
}

#[test]
fn parity_app_registry_helpers() {
    assert_eq!(
        parse_steam_manifest_app_id("appmanifest_1091500.acf"),
        Some("1091500")
    );
    assert_eq!(parse_steam_manifest_app_id("appmanifest_250820.acf"), None);
    assert_eq!(parse_steam_manifest_app_id("appmanifest_228980.acf"), None);
    assert_eq!(parse_steam_manifest_app_id("appmanifest_.acf"), None);
    assert_eq!(parse_steam_manifest_app_id("other.acf"), None);

    let mut roots = Vec::new();
    assert!(push_unique_str(&mut roots, "/ntfs0/steamwin"));
    assert!(!push_unique_str(&mut roots, "/ntfs0/steamwin"));
    assert!(push_unique_str(&mut roots, "/ntfs1/SteamLibrary"));
    assert_eq!(roots.len(), 2);

    let steam_entries = [
        ("CrashHandler.exe", false),
        ("data", true),
        ("helper.exe", false),
        ("CyberGameLauncher.exe", false),
    ];
    assert_eq!(
        pick_best_steam_exe(steam_entries, "CyberGame"),
        Some("CyberGameLauncher.exe")
    );

    let pf_entries = [
        ("unins000.exe", false),
        ("app_updater.exe", false),
        ("Blender.exe", false),
        ("plugins", true),
    ];
    assert_eq!(
        pick_best_program_files_exe(pf_entries, "Blender Foundation"),
        Some("Blender.exe")
    );

    let mut s = String::with_capacity(64);
    write_dedicated_windows_label_into(&mut s, "Notepad++");
    assert_eq!(s, "Dedicated Notepad++");

    write_discovered_container_label_into(&mut s, "firefox");
    assert_eq!(s, "Firefox Container");

    let mut profiles = vec![
        ContainerProfile::new_default("linux_shared".into(), "Debian".into(), "desktop".into()),
        ContainerProfile::new_default("win_a".into(), "WinA".into(), "win11_work.img".into()),
        ContainerProfile::new_default(
            "win_b".into(),
            "WinB".into(),
            "vol0:/cranos/win11_work.img".into(),
        ),
        ContainerProfile::new_default("win_c".into(), "WinC".into(), "win11_alt.img".into()),
    ];
    profiles[1].render = None;
    profiles[2].render = None;
    profiles[3].render = None;
    let mut probed = Vec::new();
    probe_windows_vm_images(
        &profiles,
        |p| p == "vol0:/cranos/win11_work.img" || p == DEFAULT_WIN11_IMAGE_PATH,
        &mut probed,
    );
    assert_eq!(
        probed,
        vec![
            String::from("vol0:/cranos/win11_work.img"),
            String::from(DEFAULT_WIN11_IMAGE_PATH)
        ]
    );
}

#[test]
fn parity_interactive_desktop_bridge_and_desktop_json() {
    let mut out = String::with_capacity(256);

    write_app_open_tag_into(&mut out, 42);
    assert_eq!(out, "app:open:42");
    write_rust_app_window_id_into(&mut out, "Timer Tool");
    assert_eq!(out, "Rust / Timer Tool");
    write_rust_app_build_detail_into(&mut out, 901);
    assert_eq!(out, "Build 901");
    write_removed_app_msg_into(&mut out, "Timer Tool");
    assert_eq!(out, "removed Timer Tool");
    write_linux_catalog_id_into(&mut out, 7);
    assert_eq!(out, "linux:7");

    let bview = DesktopBridgeStatusView {
        granted: true,
        grant_id: 99,
        content_seq: 1234,
        cursor_seq: 55,
        windows: 4,
        snapshots_served: 320,
        snapshots_unchanged: 800,
        denied_calls: 2,
        mouse_packets: 1500,
        mouse_button_downs: 17,
        mouse_button_ups: 16,
        last_buttons: 3,
    };
    write_desktop_bridge_status_json_into(&mut out, &bview);
    assert_eq!(
        out,
        "{\"granted\":true,\"grant_id\":99,\"content_seq\":1234,\"cursor_seq\":55,\"windows\":4,\"snapshots_served\":320,\"snapshots_unchanged\":800,\"denied_calls\":2,\"mouse_packets\":1500,\"mouse_button_downs\":17,\"mouse_button_ups\":16,\"last_buttons\":3}"
    );

    for code in 0..=200u16 {
        for shift in [false, true] {
            assert_eq!(
                map_cranvr_keycode_spec(code, shift),
                ref_map_cranvr_keycode(code, shift),
                "keycode parity mismatch at code={code}, shift={shift}"
            );
        }
    }

    for year in [-10, 0, 1999, 2026] {
        for month in 1..=12u8 {
            out.clear();
            assert!(push_calendar_month_title(&mut out, year, month));
            assert_eq!(out, Month { year, month }.title());
        }
    }
    out.clear();
    assert!(!push_calendar_month_title(&mut out, 2026, 0));
    assert!(!push_calendar_month_title(&mut out, 2026, 13));

    for (gpu, expected) in [
        (DesktopGpuLabel::Idle, "GPU idle"),
        (DesktopGpuLabel::Native, "GPU native"),
        (DesktopGpuLabel::Starting, "GPU starting"),
        (DesktopGpuLabel::Venus(0), "Venus ready"),
        (DesktopGpuLabel::Venus(1), "Venus 1 guest"),
        (DesktopGpuLabel::Venus(7), "Venus 7 guests"),
        (DesktopGpuLabel::Stopping, "GPU releasing"),
        (DesktopGpuLabel::Failed, "GPU service failed"),
        (DesktopGpuLabel::Quarantined, "GPU quarantined"),
    ] {
        out.clear();
        push_desktop_gpu_label(&mut out, gpu);
        assert_eq!(out, expected);
    }

    let prefix = DesktopStatePrefixView {
        layout: "tiled",
        workspace_1based: 2,
        focused: "Files",
        active_input: "files_search",
        wifi_ssid: "Lab\"Net\\",
        wifi_passphrase_len: 12,
        wifi_notice: "Connected\nOK",
        models_scanned: true,
        launcher_open: true,
        launcher_query: "foo\tbar",
        power_menu_open: false,
        clipboard_open: true,
        clock_text: "23:59",
        calendar: Some((2026, 12)),
        keyboard_layout: "us",
        caps_lock: true,
        context_menu: Some((120, 240)),
        gpu: DesktopGpuLabel::Venus(2),
    };
    write_desktop_state_prefix_json_into(&mut out, &prefix);
    let mrows = [String::from("{\"id\":1}")];
    let drows = [String::from("{\"task\":\"chrome\"}")];
    write_desktop_state_suffix_json_into(
        &mut out,
        Some(5),
        false,
        &mrows,
        &drows,
        "gpu",
        410,
        520,
        100,
        2,
        4096,
    );
    assert!(out.contains("\"calendar\":\"December 2026\""));
    assert!(out.contains("\"gpu_label\":\"Venus 2 guests\""));
    assert!(out.contains("\"wifi_form\":{\"ssid\":\"Lab\\\"Net\\\\\",\"passphrase_len\":12,\"notice\":\"Connected\\nOK\"}"));
    assert!(out.ends_with(",\"total_bytes\":4096}}\n"));

    let sys = TerminalSysInfoView {
        release: "CranOS 0.9",
        physical_cores: 16,
        total_bytes: 32 * 1024 * 1024 * 1024,
        allocated_bytes: 4096 * 1024 * 1024,
        model_arena_used: 12 * 1024 * 1024 * 1024,
        model_arena_cap: 16 * 1024 * 1024 * 1024,
        nvme_disks: 2,
        ahci_summary: "2 disks",
        zim_archives: 4,
        cpu_temp_c: Some(58),
        gpu_temp_c: None,
        net_summary: "link up",
    };
    write_terminal_sys_info_into(&mut out, &sys);
    let ref_sys = format!(
        "{} | CPU {}c | RAM {} MiB (used {} MiB, arena {}/{} MiB) | NVMe {} | SATA: {} | Kiwix: {} | temp CPU={:?}C GPU={:?}C | {}",
        sys.release,
        sys.physical_cores,
        sys.total_bytes / (1024 * 1024),
        sys.allocated_bytes / (1024 * 1024),
        sys.model_arena_used / (1024 * 1024),
        sys.model_arena_cap / (1024 * 1024),
        sys.nvme_disks,
        sys.ahci_summary,
        sys.zim_archives,
        sys.cpu_temp_c,
        sys.gpu_temp_c,
        sys.net_summary,
    );
    assert_eq!(out, ref_sys);
}

#[test]
fn parity_cranpose_geometry_and_key_lut() {
    for b in 0..=127u8 {
        let c = b as char;
        assert_eq!(map_cranpose_char_key(c), ref_map_cranpose_char_key(c));
    }
    for non_ascii in ['é', 'Ä', 'ß', 'я', '中', '🦀'] {
        assert_eq!(map_cranpose_char_key(non_ascii), CranposeAsciiKey::Unknown);
    }

    let c1 = clip_pixel_box(-10, -20, 100, 200, 1920, 1080).unwrap();
    assert_eq!(
        c1,
        PixelBox {
            x: 0,
            y: 0,
            width: 100,
            height: 200
        }
    );
    assert_eq!(clip_pixel_box(1920, 10, 2000, 20, 1920, 1080), None);
    let c2 = clip_pixel_box(50, 50, 200, 300, 1920, 1080).unwrap();
    assert_eq!(
        union_pixel_box(Some(c1), c2),
        Some(PixelBox {
            x: 0,
            y: 0,
            width: 200,
            height: 300
        })
    );
    assert_eq!(
        intersect_pixel_box(c1, c2),
        Some(PixelBox {
            x: 50,
            y: 50,
            width: 50,
            height: 150
        })
    );

    let dmg = compute_window_damage_box(
        10.2, 20.4, 300.0, 200.0, true, 16.0, 12.0, 16.0, 24.0, 1.0, 1920, 1080,
    )
    .unwrap();
    assert_eq!(
        dmg,
        PixelBox {
            x: 0,
            y: 8,
            width: 327,
            height: 237
        }
    );

    let (dx, dy) = clamp_window_drag_xy(
        -500.0, -50.0, 200.0, false, true, 30.0, 74.0, 1920.0, 1080.0, 26.0,
    );
    assert!((dx - (-136.0)).abs() < 0.01);
    assert!((dy - 30.0).abs() < 0.01);
}

#[test]
fn canary_zero_steady_state_allocations() {
    let raw_fw = build_synthetic_iwl_image(6, 8, 3);
    let steam_entries = [
        ("CrashHandler.exe", false),
        ("Launcher.exe", false),
        ("game_sub", true),
    ];
    let pf_entries = [
        ("unins000.exe", false),
        ("app.exe", false),
        ("helper.exe", false),
    ];
    let mut s_fw_err = String::with_capacity(128);
    let mut s_fw_src = String::with_capacity(128);
    let mut s_fw_utf8 = String::with_capacity(128);
    let mut s_app_lbl = String::with_capacity(128);
    let mut s_tag = String::with_capacity(64);
    let mut s_win_id = String::with_capacity(64);
    let mut s_detail = String::with_capacity(64);
    let mut s_removed = String::with_capacity(64);
    let mut s_cat_id = String::with_capacity(64);
    let mut s_bridge = String::with_capacity(512);
    let mut s_desktop = String::with_capacity(4096);
    let mut s_sys = String::with_capacity(512);

    let mrows = [String::from("{\"id\":1}")];
    let drows = [String::from("{\"task\":\"ok\"}")];
    let bview = DesktopBridgeStatusView {
        granted: true,
        grant_id: 7,
        content_seq: 11,
        cursor_seq: 12,
        windows: 3,
        snapshots_served: 99,
        snapshots_unchanged: 400,
        denied_calls: 0,
        mouse_packets: 1200,
        mouse_button_downs: 10,
        mouse_button_ups: 10,
        last_buttons: 0,
    };
    let pview = DesktopStatePrefixView {
        layout: "floating",
        workspace_1based: 1,
        focused: "Files",
        active_input: "none",
        wifi_ssid: "CranNet",
        wifi_passphrase_len: 10,
        wifi_notice: "Ready",
        models_scanned: true,
        launcher_open: false,
        launcher_query: "",
        power_menu_open: false,
        clipboard_open: false,
        clock_text: "12:00",
        calendar: Some((2026, 12)),
        keyboard_layout: "us",
        caps_lock: false,
        context_menu: None,
        gpu: DesktopGpuLabel::Venus(3),
    };
    let sys = TerminalSysInfoView {
        release: "CranOS",
        physical_cores: 16,
        total_bytes: 32 * 1024 * 1024 * 1024,
        allocated_bytes: 2 * 1024 * 1024 * 1024,
        model_arena_used: 8 * 1024 * 1024 * 1024,
        model_arena_cap: 12 * 1024 * 1024 * 1024,
        nvme_disks: 1,
        ahci_summary: "none",
        zim_archives: 2,
        cpu_temp_c: Some(50),
        gpu_temp_c: Some(45),
        net_summary: "up",
    };

    // Warm up allocator / TLS cleanly once before measuring.
    let mut dummy = Vec::with_capacity(4);
    dummy.push(String::from("vol0:/cranos/win11.img"));
    black_box(&dummy);

    let (checksum, (allocs, reallocs, bytes)) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..2_500u64 {
            let sum = scan_iwl_tlv_summary(&raw_fw).unwrap();
            acc ^= sum.lmac_count as u64 + sum.umac_count as u64;
            write_iwl_tlv_scan_error_into(
                &mut s_fw_err,
                IwlTlvScanError::TruncatedTlv {
                    tlv_type: 19,
                    tlv_len: 128,
                },
            );
            write_iwl_source_name_into(&mut s_fw_src, "iwlwifi-cc-a0-77.ucode", (i & 1) != 0);
            write_lossy_utf8_into(&mut s_fw_utf8, b"77.12345.0 iwlwifi-cc-a0");

            acc ^=
                parse_steam_manifest_app_id("appmanifest_1091500.acf").map_or(0, str::len) as u64;
            acc ^= pick_best_steam_exe(steam_entries, "Launcher").map_or(0, str::len) as u64;
            acc ^= pick_best_program_files_exe(pf_entries, "App").map_or(0, str::len) as u64;
            write_dedicated_windows_label_into(&mut s_app_lbl, "Notepad");
            write_discovered_container_label_into(&mut s_app_lbl, "firefox");

            write_app_open_tag_into(&mut s_tag, i);
            write_rust_app_window_id_into(&mut s_win_id, "Counter");
            write_rust_app_build_detail_into(&mut s_detail, i);
            write_removed_app_msg_into(&mut s_removed, "Counter");
            write_linux_catalog_id_into(&mut s_cat_id, (i & 31) as usize);

            write_desktop_bridge_status_json_into(&mut s_bridge, &bview);
            acc ^= map_cranvr_keycode_spec((i % 75) as u16, (i & 1) != 0).is_some() as u64;

            write_desktop_state_prefix_json_into(&mut s_desktop, &pview);
            write_desktop_state_suffix_json_into(
                &mut s_desktop,
                Some(1),
                false,
                &mrows,
                &drows,
                "gpu",
                120,
                140,
                50,
                0,
                1024,
            );
            write_terminal_sys_info_into(&mut s_sys, &sys);

            let box_a = clip_pixel_box(-4, 8, 900, 700, 1920, 1080).unwrap();
            let box_b = compute_window_damage_box(
                10.0, 20.0, 500.0, 400.0, true, 16.0, 12.0, 16.0, 24.0, 1.0, 1920, 1080,
            )
            .unwrap();
            let _ = union_pixel_box(Some(box_a), box_b);
            let _ = intersect_pixel_box(box_a, box_b);
            let _ = clamp_window_drag_xy(
                100.0, 80.0, 400.0, true, true, 30.0, 74.0, 1920.0, 1080.0, 26.0,
            );
            acc ^= (map_cranpose_char_key((b'A' + (i % 26) as u8) as char) as u64)
                .wrapping_add(s_desktop.len() as u64);
        }
        acc
    });
    assert_ne!(checksum, 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "expected strict (0, 0, 0) steady-state allocs across 15k ops, got ({allocs}, {reallocs}, {bytes})"
    );
}

#[test]
fn adversarial_probes_fail_closed_zero_panics() {
    let mut probes = 0usize;
    let mut buf = String::with_capacity(128);

    // 1. Corrupt/truncated Intel firmware TLV streams.
    for len in 0..=110usize {
        let mut img = vec![0u8; len];
        if len >= 8 {
            img[4..8].copy_from_slice(b"IWL\n");
        }
        if len > 96 {
            img[88..92].copy_from_slice(&IWL_TLV_SEC_RT.to_le_bytes());
            img[92..96].copy_from_slice(&u32::MAX.to_le_bytes());
        }
        let res = scan_iwl_tlv_summary(&img);
        if let Err(err) = res {
            write_iwl_tlv_scan_error_into(&mut buf, err);
            assert!(!buf.is_empty());
        }
        probes += 1;
    }

    // Wrong magic & missing sections.
    let mut bad_magic = build_synthetic_iwl_image(1, 1, 0);
    bad_magic[0] = 1;
    assert_eq!(
        scan_iwl_tlv_summary(&bad_magic),
        Err(IwlTlvScanError::InvalidMagic)
    );
    probes += 1;

    let mut no_umac = vec![0u8; 88];
    no_umac[4..8].copy_from_slice(b"IWL\n");
    push_tlv(&mut no_umac, IWL_TLV_SEC_RT, &[0, 0, 0, 0, 1, 2, 3, 4]);
    assert_eq!(
        scan_iwl_tlv_summary(&no_umac),
        Err(IwlTlvScanError::MissingSections)
    );
    probes += 1;

    // 2. Arbitrary lossy UTF-8 byte patterns.
    for pat in 0..=120usize {
        let raw = [
            0x80, 0xFF, 0xC3, 0x28, pat as u8, b'a', b'b', 0xED, 0xA0, 0x80,
        ];
        write_lossy_utf8_into(&mut buf, &raw);
        assert_eq!(buf, String::from_utf8_lossy(&raw).as_ref());
        probes += 1;
    }

    // 3. Calendar edge months, Steam manifest probes & CranVR keycodes.
    for m in 0..=255u8 {
        buf.clear();
        let ok = push_calendar_month_title(&mut buf, (m as i32) - 128, m);
        assert_eq!(ok, (1..=12).contains(&m));
        probes += 1;
    }
    for code in 75..=255u16 {
        assert_eq!(map_cranvr_keycode_spec(code, false), None);
        assert_eq!(map_cranvr_keycode_spec(code, true), None);
        probes += 1;
    }

    // 4. Geometry extreme boxes & drag clamp edge cases.
    let coords = [i32::MIN, -1000, -1, 0, 1, 500, 1920, i32::MAX];
    for &x0 in &coords {
        for &y0 in &coords {
            for &x1 in &[i32::MIN, 0, 100, i32::MAX] {
                let b = clip_pixel_box(x0, y0, x1, 200, 1920, 1080);
                if let Some(pb) = b {
                    assert!(pb.x + pb.width <= 1920);
                    assert!(pb.y + pb.height <= 1080);
                    let _ = intersect_pixel_box(
                        pb,
                        PixelBox {
                            x: 100,
                            y: 100,
                            width: u32::MAX,
                            height: u32::MAX,
                        },
                    );
                }
                let _ = clamp_window_drag_xy(
                    x0 as f32, y0 as f32, 0.0, false, true, 30.0, 74.0, 1920.0, 1080.0, 26.0,
                );
                probes += 1;
            }
        }
    }

    assert!(
        probes >= 800,
        "expected >=800 adversarial probes, ran {probes}"
    );
}

#[test]
fn paired_abab_release_benchmarks() {
    let raw_fw = build_synthetic_iwl_image(12, 16, 4);
    let bview = DesktopBridgeStatusView {
        granted: true,
        grant_id: 1,
        content_seq: 42,
        cursor_seq: 17,
        windows: 6,
        snapshots_served: 500,
        snapshots_unchanged: 2000,
        denied_calls: 0,
        mouse_packets: 8000,
        mouse_button_downs: 120,
        mouse_button_ups: 120,
        last_buttons: 1,
    };
    let sys = TerminalSysInfoView {
        release: "CranOS 0.9.4",
        physical_cores: 16,
        total_bytes: 32 * 1024 * 1024 * 1024,
        allocated_bytes: 4096 * 1024 * 1024,
        model_arena_used: 12 * 1024 * 1024 * 1024,
        model_arena_cap: 16 * 1024 * 1024 * 1024,
        nvme_disks: 2,
        ahci_summary: "2 disks",
        zim_archives: 4,
        cpu_temp_c: Some(55),
        gpu_temp_c: Some(48),
        net_summary: "Intel I225-V 1Gbps",
    };

    fn run_abab<F1, F2>(name: &str, iters: usize, mut baseline: F1, mut optimized: F2)
    where
        F1: FnMut(usize) -> u64,
        F2: FnMut(usize) -> u64,
    {
        let mut a1 = 0u64;
        let t0 = Instant::now();
        for i in 0..iters {
            a1 = a1.wrapping_add(baseline(black_box(i)));
        }
        let dt_a1 = t0.elapsed();

        let mut b1 = 0u64;
        let t1 = Instant::now();
        for i in 0..iters {
            b1 = b1.wrapping_add(optimized(black_box(i)));
        }
        let dt_b1 = t1.elapsed();

        let mut a2 = 0u64;
        let t2 = Instant::now();
        for i in 0..iters {
            a2 = a2.wrapping_add(baseline(black_box(i)));
        }
        let dt_a2 = t2.elapsed();

        let mut b2 = 0u64;
        let t3 = Instant::now();
        for i in 0..iters {
            b2 = b2.wrapping_add(optimized(black_box(i)));
        }
        let dt_b2 = t3.elapsed();

        assert_ne!(a1, 0);
        assert_eq!(a1, a2);
        assert_eq!(a1, b1);
        assert_eq!(b1, b2);
        let ns_base = (dt_a1 + dt_a2).as_nanos() as f64 / (2.0 * iters as f64);
        let ns_opt = (dt_b1 + dt_b2).as_nanos() as f64 / (2.0 * iters as f64);
        let ratio = ns_base / ns_opt.max(0.001);
        eprintln!(
            "[ABAB] {name}: base={ns_base:.1} ns/op opt={ns_opt:.1} ns/op ({ratio:.2}x) checksum={b1:#x}"
        );
    }

    // Bench 1: Firmware TLV single-pass pre-sized section allocation + lossy UTF-8 vs naive un-sized Vecs + from_utf8_lossy
    let mut s_fw_opt = String::with_capacity(64);
    let fw_raw = build_synthetic_iwl_image(12, 16, 4);
    run_abab(
        "fw_scan_and_lossy",
        25_000,
        |_| {
            let mut lmac = Vec::new();
            let mut umac = Vec::new();
            let mut paging = Vec::new();
            let mut cmds = Vec::new();
            let sum = scan_iwl_tlv_summary(&fw_raw).unwrap();
            for i in 0..sum.lmac_count {
                lmac.push(i as u64);
            }
            for i in 0..sum.umac_count {
                umac.push(i as u64);
            }
            for i in 0..sum.paging_count {
                paging.push(i as u64);
            }
            for i in 0..sum.cmd_ver_count {
                cmds.push(i as u64);
            }
            let lossy =
                String::from(String::from_utf8_lossy(&fw_raw[8..sum.human_version_end]).as_ref());
            (lossy.len() + lmac.len() + umac.len() + paging.len() + cmds.len()) as u64
        },
        |_| {
            let sum = scan_iwl_tlv_summary(&fw_raw).unwrap();
            let mut lmac = Vec::with_capacity(sum.lmac_count);
            let mut umac = Vec::with_capacity(sum.umac_count);
            let mut paging = Vec::with_capacity(sum.paging_count);
            let mut cmds = Vec::with_capacity(sum.cmd_ver_count);
            for i in 0..sum.lmac_count {
                lmac.push(i as u64);
            }
            for i in 0..sum.umac_count {
                umac.push(i as u64);
            }
            for i in 0..sum.paging_count {
                paging.push(i as u64);
            }
            for i in 0..sum.cmd_ver_count {
                cmds.push(i as u64);
            }
            write_lossy_utf8_into(&mut s_fw_opt, &fw_raw[8..sum.human_version_end]);
            (s_fw_opt.len() + lmac.len() + umac.len() + paging.len() + cmds.len()) as u64
        },
    );
    drop(raw_fw);

    // Bench 2: app_registry unique Windows VM probing & Program Files exe selection
    let mut profs = vec![ContainerProfile::new_default(
        "lin".into(),
        "Linux".into(),
        "desktop".into(),
    )];
    let mut win_prof =
        ContainerProfile::new_default("win".into(), "Win".into(), "win11_work.img".into());
    win_prof.render = None;
    profs.push(win_prof);
    let mut probed_out = Vec::with_capacity(4);
    run_abab(
        "app_registry_probe_and_exe",
        50_000,
        |_| {
            let mut imgs = Vec::new();
            for p in &profs {
                if cranos_runtime::app_model::is_windows_vm_profile(p) {
                    let s = format!("vol0:/cranos/{}", p.image.trim());
                    if !imgs.contains(&s) && s == "vol0:/cranos/win11_work.img" {
                        imgs.push(s);
                    }
                }
            }
            if !imgs.iter().any(|k| k == DEFAULT_WIN11_IMAGE_PATH) {
                imgs.push(String::from(DEFAULT_WIN11_IMAGE_PATH));
            }
            imgs.len() as u64
        },
        |_| {
            probe_windows_vm_images(&profs, |_| true, &mut probed_out);
            probed_out.len() as u64
        },
    );

    // Bench 3: desktop.rs terminal `sys` formatting without alloc::format!
    let mut s_sys_opt = String::with_capacity(256);
    run_abab(
        "desktop_terminal_sys",
        50_000,
        |_| {
            let txt = format!(
                "{} | CPU {}c | RAM {} MiB (used {} MiB, arena {}/{} MiB) | NVMe {} | SATA: {} | Kiwix: {} | temp CPU={:?}C GPU={:?}C | {}",
                sys.release,
                sys.physical_cores,
                sys.total_bytes / (1024 * 1024),
                sys.allocated_bytes / (1024 * 1024),
                sys.model_arena_used / (1024 * 1024),
                sys.model_arena_cap / (1024 * 1024),
                sys.nvme_disks,
                sys.ahci_summary,
                sys.zim_archives,
                sys.cpu_temp_c,
                sys.gpu_temp_c,
                sys.net_summary,
            );
            txt.len() as u64
        },
        |_| {
            write_terminal_sys_info_into(&mut s_sys_opt, &sys);
            s_sys_opt.len() as u64
        },
    );

    // Bench 4: desktop_bridge /vr/desktop/status JSON formatting
    let mut s_bridge_opt = String::with_capacity(320);
    run_abab(
        "desktop_bridge_status_json",
        50_000,
        |_| {
            let txt = format!(
                "{{\"granted\":{},\"grant_id\":{},\"content_seq\":{},\"cursor_seq\":{},\"windows\":{},\"snapshots_served\":{},\"snapshots_unchanged\":{},\"denied_calls\":{},\"mouse_packets\":{},\"mouse_button_downs\":{},\"mouse_button_ups\":{},\"last_buttons\":{}}}",
                bview.granted,
                bview.grant_id,
                bview.content_seq,
                bview.cursor_seq,
                bview.windows,
                bview.snapshots_served,
                bview.snapshots_unchanged,
                bview.denied_calls,
                bview.mouse_packets,
                bview.mouse_button_downs,
                bview.mouse_button_ups,
                bview.last_buttons,
            );
            txt.len() as u64
        },
        |_| {
            write_desktop_bridge_status_json_into(&mut s_bridge_opt, &bview);
            s_bridge_opt.len() as u64
        },
    );

    // Bench 5: interactive.rs tag + window detail formatting
    let mut s_tag_opt = String::with_capacity(64);
    run_abab(
        "interactive_tag_and_id",
        100_000,
        |i| {
            let a = format!("app:open:{i}");
            let b = format!("Build {i}");
            (a.len() + b.len()) as u64
        },
        |i| {
            write_app_open_tag_into(&mut s_tag_opt, i as u64);
            let l1 = s_tag_opt.len();
            write_rust_app_build_detail_into(&mut s_tag_opt, i as u64);
            (l1 + s_tag_opt.len()) as u64
        },
    );

    // Bench 6: cranpose_host ASCII keycode LUT vs char::to_ascii_uppercase + 44-arm match
    run_abab(
        "cranpose_keycode_lut",
        200_000,
        |i| ref_map_cranpose_char_key(((i & 127) as u8) as char) as u64 + 1,
        |i| map_cranpose_char_key(((i & 127) as u8) as char) as u64 + 1,
    );

    // Bench 7: desktop_bridge wire keycode LUT vs 50-arm match
    run_abab(
        "desktop_bridge_keycode_lut",
        200_000,
        |i| {
            let c = (i % 80) as u16;
            let sh = (i & 1) != 0;
            ref_map_cranvr_keycode(c, sh).map_or(1, |_| 2)
        },
        |i| {
            let c = (i % 80) as u16;
            let sh = (i & 1) != 0;
            map_cranvr_keycode_spec(c, sh).map_or(1, |_| 2)
        },
    );
}
