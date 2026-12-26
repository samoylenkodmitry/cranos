use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use cranos_runtime::block_volume::Id;
use cranos_runtime::desktop_look::{Accent, Appearance};
use cranos_runtime::gpu_startup_policy::GpuModePreference;
use cranos_runtime::guest_net::{Ports, VrPeerGrant};
use cranos_runtime::kernel_zim_config_hotpath::{
    BootSlotsStatusView, CargoPipelineProbeView, ConfigPatchError, ConfigPatchScratch,
    ContainerActionKind, ContainerUpsertPatch, FrozenProvenance, JsonNullable, PrepareJobView,
    SysrootLibKind, ToolchainScanView, VerifiedToolchainCatalog, ZimCatalogEntry, ZimQueryScratch,
    ZimSearchMode, append_tool_provenance, classify_sysroot_lib_path,
    contains_ascii_ignore_case_raw, decrement_trial_meta_into,
    entry_changed_beyond_label_and_memory, format_linux_serial_into, is_zim_filename,
    parse_config_patch, parse_container_action_into, parse_toolchain_scan_request_into,
    prepare_entry_settings_hash, resolve_zim_archive_index, select_top_zim_archives,
    write_boot_slot_armed_json, write_boot_slot_cleared_json, write_boot_slot_promoted_json,
    write_boot_slot_tool_reply_json, write_boot_slots_status_json, write_candidate_meta_into,
    write_cargo_pipeline_probe_json, write_error_json_single_quoted, write_frozen_provenance,
    write_hex_lower_32, write_pinned_builds_report, write_prepare_status_json,
    write_toolchain_scan_status_json,
};
use cranos_runtime::keyboard::Layout as KbLayout;
use cranos_runtime::linux_app::{Entry, OpenVrRuntime, format_catalog};
use cranos_runtime::openai_sse::push_json_escape_loose;
use cranos_runtime::render::Backend;
use cranos_runtime::system_config::{BootApp, SystemConfig, VrRuntimePref, parse_codec};
use cranos_runtime::time_zone::{ClockStyle, Zone};
use cranos_runtime::vfs_bridge::{ContainerMount, MountMode};
use cranos_runtime::vr_bus::Codec;
use cranos_runtime::wgsl_pipeline::json_escape;
use cranos_runtime::zim_core;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
}

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static REALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

struct CountingAllocator;

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING.with(|c| {
            if c.get() {
                ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
                ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNTING.with(|c| {
            if c.get() {
                REALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
                ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<F: FnOnce()>(f: F) -> (usize, usize, usize) {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    REALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    COUNTING.with(|c| c.set(true));
    f();
    COUNTING.with(|c| c.set(false));
    (
        ALLOC_COUNT.load(Ordering::SeqCst),
        REALLOC_COUNT.load(Ordering::SeqCst),
        ALLOC_BYTES.load(Ordering::SeqCst),
    )
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn sample_digest(seed: u8) -> [u8; 32] {
    let mut d = [0u8; 32];
    for (i, b) in d.iter_mut().enumerate() {
        *b = seed.wrapping_add((i as u8).wrapping_mul(11));
    }
    d
}

fn legacy_hex(hash: &[u8; 32]) -> String {
    let mut result = String::with_capacity(64);
    for b in hash {
        let _ = write!(result, "{b:02x}");
    }
    result
}

fn sample_zim_catalog() -> Vec<ZimCatalogEntry<'static>> {
    vec![
        ZimCatalogEntry {
            path: "vol0:/kiwix/wikipedia_en_top_maxi_2025-11.zim",
            filename: "wikipedia_en_top_maxi_2025-11.zim",
            title: "Wikipedia Top",
            date: "2025-11",
            size_bytes: 12_000_000_000,
            has_title_xapian: true,
        },
        ZimCatalogEntry {
            path: "vol0:/kiwix/wikipedia_en_all_maxi_2026-01.zim",
            filename: "wikipedia_en_all_maxi_2026-01.zim",
            title: "Wikipedia Full",
            date: "2026-01",
            size_bytes: 108_000_000_000,
            has_title_xapian: true,
        },
        ZimCatalogEntry {
            path: "vol0:/kiwix/wikipedia_en_all_maxi_2025-08.zim",
            filename: "wikipedia_en_all_maxi_2025-08.zim",
            title: "Wikipedia Older Full",
            date: "2025-08",
            size_bytes: 102_000_000_000,
            has_title_xapian: true,
        },
        ZimCatalogEntry {
            path: "vol0:/kiwix/archlinux_en_all_maxi_2026-02.zim",
            filename: "archlinux_en_all_maxi_2026-02.zim",
            title: "ArchWiki",
            date: "2026-02",
            size_bytes: 900_000_000,
            has_title_xapian: true,
        },
        ZimCatalogEntry {
            path: "vol0:/kiwix/stackoverflow_en_all_2026-01.zim",
            filename: "stackoverflow_en_all_2026-01.zim",
            title: "Stack Overflow",
            date: "2026-01",
            size_bytes: 48_000_000_000,
            has_title_xapian: true,
        },
        ZimCatalogEntry {
            path: "vol0:/kiwix/STACKOVERFLOW_EN_ALL_2025-06.zim",
            filename: "STACKOVERFLOW_EN_ALL_2025-06.zim",
            title: "Stack Overflow Old",
            date: "2025-06",
            size_bytes: 45_000_000_000,
            has_title_xapian: false,
        },
        ZimCatalogEntry {
            path: "vol0:/kiwix/mdn_en_all_2026-02.zim",
            filename: "mdn_en_all_2026-02.zim",
            title: "MDN Web Docs",
            date: "2026-02",
            size_bytes: 900_000_000,
            has_title_xapian: false,
        },
        ZimCatalogEntry {
            path: "vol0:/kiwix/rust_docs_2026-03.zim",
            filename: "rust_docs_2026-03.zim",
            title: "Rust Reference",
            date: "2026-03",
            size_bytes: 400_000_000,
            has_title_xapian: true,
        },
        ZimCatalogEntry {
            path: "vol0:/kiwix/gutenberg_en_all_2024-12.zim",
            filename: "gutenberg_en_all_2024-12.zim",
            title: "Project Gutenberg",
            date: "2024-12",
            size_bytes: 64_000_000_000,
            has_title_xapian: true,
        },
        ZimCatalogEntry {
            path: "vol0:/kiwix/math_stackexchange_2026-01.zim",
            filename: "math_stackexchange_2026-01.zim",
            title: "Math StackExchange",
            date: "2026-01",
            size_bytes: 7_200_000_000,
            has_title_xapian: false,
        },
    ]
}

fn legacy_zim_query_variants(q: &str) -> (String, Vec<String>) {
    let q_lower = q.to_ascii_lowercase();
    let mut variants: [String; 3] = [String::from(q), String::new(), String::new()];
    let mut v_count = 1usize;
    let mut chars = q.chars();
    if let Some(first) = chars.next() {
        let rest = chars.as_str();
        let mut tc = String::with_capacity(q.len());
        for uc in first.to_uppercase() {
            tc.push(uc);
        }
        tc.push_str(rest);
        if tc != variants[0] {
            variants[v_count] = tc;
            v_count += 1;
        }
    }
    if variants[..v_count].iter().all(|v| v != &q_lower) {
        variants[v_count] = q_lower.clone();
        v_count += 1;
    }
    (q_lower, variants[..v_count].to_vec())
}

fn legacy_resolve_zim_index(cat: &[ZimCatalogEntry<'_>], selector: &str) -> Option<usize> {
    if cat.is_empty() {
        return None;
    }
    let sel = selector.trim();
    if sel.is_empty() {
        return Some(0);
    }
    if let Some(idx) = cat
        .iter()
        .position(|z| z.path.eq_ignore_ascii_case(sel) || z.filename.eq_ignore_ascii_case(sel))
    {
        return Some(idx);
    }
    let low = sel.to_ascii_lowercase();
    let mut matches: Vec<(usize, &ZimCatalogEntry<'_>)> = cat
        .iter()
        .enumerate()
        .filter(|(_, z)| {
            zim_core::contains_ascii_ignore_case(z.filename, &low)
                || zim_core::contains_ascii_ignore_case(z.title, &low)
        })
        .collect();
    if matches.is_empty() {
        return None;
    }
    matches.sort_by(|(_, a), (_, b)| {
        let a_all = a.filename.contains("_all_");
        let b_all = b.filename.contains("_all_");
        let a_x = a.has_title_xapian;
        let b_x = b.has_title_xapian;
        b_all
            .cmp(&a_all)
            .then_with(|| b.date.cmp(a.date))
            .then_with(|| b_x.cmp(&a_x))
            .then_with(|| b.size_bytes.cmp(&a.size_bytes))
    });
    Some(matches[0].0)
}

fn legacy_select_top_zim(cat: &[ZimCatalogEntry<'_>]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..cat.len()).collect();
    order.sort_by(|&ai, &bi| {
        let a = &cat[ai];
        let b = &cat[bi];
        b.date
            .cmp(a.date)
            .then_with(|| b.size_bytes.cmp(&a.size_bytes))
    });
    let mut picked = Vec::with_capacity(5);
    let mut stems: Vec<String> = Vec::with_capacity(5);
    for idx in order {
        let z = &cat[idx];
        let stem = z
            .filename
            .rsplit_once('_')
            .map(|(a, _)| a)
            .unwrap_or(z.filename);
        if !stems
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(stem))
        {
            stems.push(String::from(stem));
            picked.push(idx);
            if picked.len() >= 5 {
                break;
            }
        }
    }
    picked
}

fn legacy_format_linux_serial(raw: &[u8]) -> String {
    let text = String::from_utf8_lossy(raw);
    let body = text
        .find("CRANOS_BUILDER_INIT")
        .map_or(text.as_ref(), |i| &text[i..]);
    let mut lines = Vec::new();
    for line in body.lines() {
        let trimmed = line.trim_end_matches('\r');
        if trimmed.is_empty() {
            continue;
        }
        let cleaned = if trimmed.starts_with('[')
            && let Some(pos) = trimmed.find("] ")
            && pos <= 15
        {
            &trimmed[pos + 2..]
        } else {
            trimmed
        };
        lines.push(cleaned);
    }
    let joined = lines.join("\n");
    if joined.len() > 3200 {
        let mut start = joined.len() - 3200;
        while !joined.is_char_boundary(start) {
            start += 1;
        }
        format!("...{}", &joined[start..])
    } else {
        joined
    }
}

fn legacy_boot_slots_status_json(v: &BootSlotsStatusView<'_>) -> String {
    let active = v.active_kernel_sha256.map(legacy_hex).unwrap_or_default();
    let stable_hash = v.stable_sha256.map(legacy_hex).unwrap_or_default();
    let sha = v.sha256.map(legacy_hex).unwrap_or_default();
    let hw_bdf = match v.hw_watchdog_bdf {
        Some((b, d, f)) => format!("\"{b:02x}:{d:02x}.{f}\""),
        None => String::from("null"),
    };
    format!(
        concat!(
            "{{\"active_slot\":\"{}\",\"immutable_slot\":\"A\",\"watchdog_secs\":{},",
            "\"explicit_watchdog_secs\":{},\"trial_watchdog_secs\":{},",
            "\"slot_b_present\":{},\"meta_present\":{},\"tries\":{},\"promoted\":{},",
            "\"size\":{},\"sha256\":\"{}\",\"rollback_armed\":{},",
            "\"generation\":{},\"trial_boot\":{},\"healthy_trial\":{},\"active_kernel_sha256\":\"{}\",",
            "\"stable_generation\":{},\"stable_sha256\":\"{}\",",
            "\"hw_watchdog\":\"{}\",\"hw_watchdog_bdf\":{},\"hw_watchdog_armed\":{},",
            "\"hw_watchdog_timeout_secs\":{},\"hw_watchdog_fired_prev\":{},\"hw_watchdog_pets\":{}}}\n"
        ),
        v.active_slot,
        v.watchdog_secs,
        v.explicit_watchdog_secs,
        v.trial_watchdog_secs,
        v.slot_b_present,
        v.meta_present,
        v.tries,
        v.promoted,
        v.size,
        sha,
        v.rollback_armed,
        v.generation,
        v.trial_boot,
        v.healthy_trial,
        active,
        v.stable_generation,
        stable_hash,
        v.hw_watchdog,
        hw_bdf,
        v.hw_watchdog_armed,
        v.hw_watchdog_timeout_secs,
        v.hw_watchdog_fired_prev,
        v.hw_watchdog_pets
    )
}

fn legacy_prepare_settings(entry: &Entry) -> u32 {
    let mut unnamed = entry.clone();
    unnamed.label = String::from("x");
    let text = format_catalog(&[unnamed]).unwrap_or_default();
    text.bytes()
        .fold(0x811c_9dc5u32, |hash, byte| {
            (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193)
        })
        .max(1)
}

fn sample_entries() -> Vec<Entry> {
    let home_id = Id::parse("0123456789abcdef0123456789abcdef").unwrap();
    let ports = Ports::new(8000, 8010).unwrap();
    let vr_grant = VrPeerGrant {
        peer: [192, 168, 1, 42],
        tcp_port: 9943,
        udp_ports: Some(Ports::new(9944, 9945).unwrap()),
    };
    let e1 = Entry::new(
        "firefox".into(),
        "firefox".into(),
        "Firefox Web Browser".into(),
        true,
        true,
        true,
        Some(home_id),
        Some(Backend::Venus),
        true,
        false,
        None,
        Some(ports),
        None,
        4096,
        4,
    )
    .unwrap()
    .with_policy(
        false,
        vec![ContainerMount {
            alias: "docs".into(),
            host_path: "/vol0/home/u".into(),
            mode: MountMode::ReadOnly,
        }],
        Some("webgrp".into()),
    )
    .unwrap()
    .with_keep_memory(false);

    let e2 = Entry::new(
        "vrgame".into(),
        "steam-vr".into(),
        "VR Space".into(),
        true,
        true,
        false,
        None,
        Some(Backend::Venus),
        true,
        true,
        Some(OpenVrRuntime::OpenComposite),
        None,
        None,
        8192,
        6,
    )
    .unwrap()
    .with_home_dir(Some("/vol0/cranos/homes/vr".into()))
    .unwrap()
    .with_keep_memory(true);

    let e3 = Entry::new(
        "vrlegacy".into(),
        "vr-peer".into(),
        "VR Peer App".into(),
        true,
        true,
        false,
        None,
        Some(Backend::Venus),
        true,
        false,
        Some(OpenVrRuntime::SteamVr),
        None,
        Some(vr_grant),
        4096,
        4,
    )
    .unwrap();

    let e4 = Entry::new(
        "term".into(),
        "bash".into(),
        "Terminal".into(),
        false,
        false,
        false,
        None,
        Some(Backend::Reference),
        false,
        false,
        None,
        None,
        None,
        0,
        0,
    )
    .unwrap();

    vec![e1, e2, e3, e4]
}

fn build_legacy_dom_config_patch(body: &str) -> Result<BTreeMap<String, String>, &'static str> {
    let trimmed = body.trim();
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return Err("invalid JSON payload");
    }
    let inner = trimmed[1..trimmed.len() - 1].trim();
    let mut map = BTreeMap::new();
    if inner.is_empty() {
        return Err("empty config patch");
    }
    let mut in_str = false;
    let mut esc = false;
    let mut depth = 0usize;
    let mut start = 0usize;
    let mut parts = Vec::new();
    for (i, b) in inner.bytes().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'[' | b'{' => depth += 1,
            b']' | b'}' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                parts.push(inner[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    parts.push(inner[start..].trim());
    for part in parts {
        let Some((k, v)) = part.split_once(':') else {
            return Err("invalid JSON payload");
        };
        let key = k.trim().trim_matches('"').to_string();
        let val = v.trim().to_string();
        map.insert(key, val);
    }
    Ok(map)
}

fn legacy_toolchain_verified_json(id: u64, target: &str, cat: &VerifiedToolchainCatalog) -> String {
    let mut inner: BTreeMap<String, String> = BTreeMap::new();
    inner.insert("target".into(), format!("\"{}\"", json_escape(target)));
    inner.insert("rustc".into(), format!("\"{}\"", json_escape(&cat.release)));
    inner.insert("commit".into(), format!("\"{}\"", json_escape(&cat.commit)));
    inner.insert("verified_bytes".into(), cat.verified_bytes.to_string());
    inner.insert("files".into(), cat.files.to_string());
    inner.insert("compiler_present".into(), cat.compiler_present.to_string());
    inner.insert("linker_present".into(), cat.linker_present.to_string());

    let mut result_str = String::from("{");
    for (i, (k, v)) in inner.iter().enumerate() {
        if i > 0 {
            result_str.push(',');
        }
        result_str.push_str(&format!("\"{k}\":{v}"));
    }
    result_str.push('}');

    let mut outer: BTreeMap<String, String> = BTreeMap::new();
    outer.insert("id".into(), id.to_string());
    outer.insert("state".into(), String::from("\"verified\""));
    outer.insert("result".into(), result_str);

    let mut out = String::from("{");
    for (i, (k, v)) in outer.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("\"{k}\":{v}"));
    }
    out.push('}');
    out
}

#[test]
fn byte_exact_parity_all_six_modules() {
    let cat = sample_zim_catalog();
    let mut qscratch = ZimQueryScratch::new();
    for query in [
        "rust",
        "Rust",
        "RUST",
        "Rust (programming language)",
        "über",
        "straße",
        "αβγ",
        "x",
        "HTTP/3",
    ] {
        let (leg_lower, leg_vars) = legacy_zim_query_variants(query);
        let qv = qscratch.prepare(query);
        assert_eq!(qv.lower(), leg_lower.as_str(), "lower mismatch for {query}");
        let got_vars: Vec<&str> = qv.variants().to_vec();
        let exp_vars: Vec<&str> = leg_vars.iter().map(String::as_str).collect();
        assert_eq!(got_vars, exp_vars, "variants mismatch for {query}");
    }

    for sel in [
        "",
        "wikipedia",
        "WIKIPEDIA",
        "wikipedia_en_top_maxi_2025-11.zim",
        "vol0:/kiwix/rust_docs_2026-03.zim",
        "stack",
        "arch",
        "mdn",
        "nonexistent",
    ] {
        assert_eq!(
            resolve_zim_archive_index(&cat, sel),
            legacy_resolve_zim_index(&cat, sel),
            "resolve mismatch for selector {sel:?}"
        );
    }
    let mut top = [0usize; 5];
    let n = select_top_zim_archives(&cat, &mut top);
    assert_eq!(&top[..n], legacy_select_top_zim(&cat).as_slice());
    assert_eq!(
        ZimSearchMode::parse(Some(" PREFIX ")),
        ZimSearchMode::Prefix
    );
    assert_eq!(
        ZimSearchMode::parse(Some("FullText")),
        ZimSearchMode::Fulltext
    );
    assert_eq!(ZimSearchMode::parse(None), ZimSearchMode::Auto);
    assert!(is_zim_filename("a.ZIM"));
    assert!(!is_zim_filename(".zim"));
    assert!(contains_ascii_ignore_case_raw("Stack Overflow", "oVeRfLoW"));

    let mut cfg_scratch = ConfigPatchScratch::new();
    let full_patch_json = r#"{
        "vr_runtime": "steamvr",
        "vr_fps": 120,
        "vr_scale_pct": 125,
        "vr_bitrate_mbps": 150,
        "vr_codec": "hevc",
        "vr_predict_poses": false,
        "vr_floor_offset_mm": -125,
        "container_key": "firefox/firefox",
        "persistence": "temporary",
        "boot_app": "builtin:files",
        "boot_on_start": true,
        "appearance": "light",
        "accent": "green",
        "dock": ["builtin:files", "builtin:chat", "builtin:triage"],
        "time_zone": "UTC",
        "clock": "12h",
        "network_time": false,
        "keyboard_layouts": "us,de",
        "gpu_mode": "native",
        "windows_processors": 2
    }"#;
    let parsed = parse_config_patch(full_patch_json, &mut cfg_scratch).unwrap();
    let mut cfg = SystemConfig::default();
    parsed.apply(&cfg_scratch, &mut cfg).unwrap();
    assert_eq!(cfg.vr.runtime, VrRuntimePref::SteamVr);
    assert_eq!(cfg.vr.stream.refresh_hz, 120);
    assert_eq!(cfg.vr.stream.scale_pct, 125);
    assert_eq!(cfg.vr.stream.bitrate_mbps, Some(150));
    assert_eq!(cfg.vr.stream.preferred_codec, Codec::Hevc);
    assert!(!cfg.vr.stream.predict_poses);
    assert_eq!(cfg.vr.floor_offset_mm, -125);
    assert_eq!(cfg.look.appearance, Appearance::Light);
    assert_eq!(cfg.look.accent, Accent::Green);
    assert_eq!(cfg.time.clock, ClockStyle::Hours12);
    assert!(!cfg.time.network);
    assert_eq!(cfg.time.zone, Zone::find("UTC"));
    assert_eq!(cfg.keyboard_layouts, KbLayout::parse_list("us,de").unwrap());
    assert_eq!(cfg.gpu_mode, GpuModePreference::NativeOnly);
    assert_eq!(cfg.windows_processors, Some(2));
    for wrong in ["0", "3"] {
        let body = format!(r#"{{"windows_processors":{wrong}}}"#);
        let patch = parse_config_patch(&body, &mut cfg_scratch).unwrap();
        assert!(patch.apply(&cfg_scratch, &mut cfg).is_err());
        assert_eq!(cfg.windows_processors, Some(2));
    }
    assert_eq!(
        cfg.dock.programs(),
        vec![
            BootApp::parse("builtin:files").unwrap(),
            BootApp::parse("builtin:chat").unwrap(),
            BootApp::parse("builtin:triage").unwrap(),
        ]
    );

    let clear_patch = parse_config_patch(
        r#"{"vr_bitrate_mbps":"auto","container_key":"firefox/firefox","persistence":null,"time_zone":null,"keyboard_layouts":null,"gpu_mode":null,"windows_processors":null}"#,
        &mut cfg_scratch,
    )
    .unwrap();
    clear_patch.apply(&cfg_scratch, &mut cfg).unwrap();
    assert_eq!(cfg.vr.stream.bitrate_mbps, None);
    assert_eq!(cfg.time.zone, None);
    assert!(cfg.keyboard_layouts.is_empty());
    assert_eq!(cfg.gpu_mode, GpuModePreference::Auto);
    assert_eq!(cfg.windows_processors, None);

    let mut up = ContainerUpsertPatch::default();
    let act_rem = parse_container_action_into(r#"{"action":"remove","index":3}"#, &mut up).unwrap();
    assert_eq!(act_rem, ContainerActionKind::Remove { index: 3 });
    let act_up = parse_container_action_into(
        r#"{
            "action": "upsert",
            "index": 1,
            "image": "app.img",
            "program": "run",
            "label": "My App",
            "web": true,
            "audio": false,
            "vfs_ro": true,
            "allow_grants": false,
            "share_group": "grp1",
            "mounts": [{"alias":"home","host_path":"/vol0/home/u","mode":"ro"}],
            "render": "venus",
            "nvenc": true,
            "vrbus": true,
            "openvr": "opencomposite",
            "home_id": "0123456789abcdef0123456789abcdef",
            "home_dir": null,
            "memory_mib": 4096,
            "vcpus": 4,
            "keep_memory": false,
            "ignored_extra": {"nested": [1, 2, true, null]}
        }"#,
        &mut up,
    )
    .unwrap();
    assert_eq!(act_up, ContainerActionKind::Upsert);
    assert_eq!(up.index, Some(1));
    assert_eq!(up.image.as_deref(), Some("app.img"));
    assert_eq!(up.render, JsonNullable::Value(Some(Backend::Venus)));
    assert_eq!(
        up.openvr,
        JsonNullable::Value(Some(OpenVrRuntime::OpenComposite))
    );
    assert_eq!(up.home_dir, JsonNullable::Null);
    assert_eq!(up.mounts.as_ref().unwrap().len(), 1);
    assert_eq!(up.keep_memory, Some(false));

    let tc_cat = VerifiedToolchainCatalog {
        release: String::from("1.95.0-nightly"),
        commit: String::from("deadbeefcafebabe0123456789abcdef01234567"),
        verified_bytes: 123_456_789,
        files: 42,
        compiler_present: true,
        linker_present: true,
    };
    let mut out = String::new();
    write_toolchain_scan_status_json(
        &mut out,
        7,
        "x86_64-unknown-cranos",
        ToolchainScanView::Verified(&tc_cat),
    );
    assert_eq!(
        out,
        legacy_toolchain_verified_json(7, "x86_64-unknown-cranos", &tc_cat)
    );
    out.clear();
    write_toolchain_scan_status_json(
        &mut out,
        8,
        "x86_64-unknown-cranos",
        ToolchainScanView::Running,
    );
    assert_eq!(out, r#"{"id":8,"state":"running"}"#);
    out.clear();
    write_toolchain_scan_status_json(
        &mut out,
        8,
        "x86_64-unknown-cranos",
        ToolchainScanView::Cancelled,
    );
    assert_eq!(out, r#"{"id":8,"state":"cancelled"}"#);
    out.clear();
    write_toolchain_scan_status_json(
        &mut out,
        8,
        "x86_64-unknown-cranos",
        ToolchainScanView::Failed("bad \"quote\"\nline"),
    );
    assert_eq!(
        out,
        r#"{"error":"bad \"quote\"\nline","id":8,"state":"failed"}"#
    );

    let mut sha = String::new();
    let mut commit = String::new();
    let has_c = parse_toolchain_scan_request_into(
        r#"{"sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","commit":"abcd"}"#,
        &mut sha,
        &mut commit,
    )
    .unwrap();
    assert!(has_c);
    assert_eq!(sha.len(), 64);
    assert_eq!(commit, "abcd");

    assert_eq!(
        classify_sysroot_lib_path(
            "lib/rustlib/x86_64-unknown-cranos/lib/libcore-1234.rlib",
            "x86_64-unknown-cranos"
        ),
        Some(SysrootLibKind::Core { is_rlib: true })
    );
    assert_eq!(
        classify_sysroot_lib_path(
            "lib/rustlib/x86_64-unknown-cranos/lib/libcompiler_builtins-99.rmeta",
            "x86_64-unknown-cranos"
        ),
        Some(SysrootLibKind::CompilerBuiltins { is_rlib: false })
    );
    assert_eq!(
        classify_sysroot_lib_path(
            "lib/rustlib/x86_64-unknown-cranos/lib/libcranos_hosted-ab.rlib",
            "x86_64-unknown-cranos"
        ),
        Some(SysrootLibKind::CranosHosted)
    );
    assert_eq!(
        classify_sysroot_lib_path(
            "lib/rustlib/x86_64-unknown-cranos/lib/libcranos_runtime-cd.rlib",
            "x86_64-unknown-cranos"
        ),
        Some(SysrootLibKind::CranosRuntime)
    );
    assert_eq!(
        classify_sysroot_lib_path("bin/rustc", "x86_64-unknown-cranos"),
        None
    );

    let d1 = sample_digest(0x11);
    let d2 = sample_digest(0x22);
    let d3 = sample_digest(0x33);
    let boot_view = BootSlotsStatusView {
        active_slot: "Stable",
        watchdog_secs: 60,
        explicit_watchdog_secs: 45,
        trial_watchdog_secs: 90,
        slot_b_present: true,
        meta_present: true,
        tries: 2,
        promoted: false,
        size: 14_500_000,
        sha256: Some(&d1),
        rollback_armed: true,
        generation: 19,
        trial_boot: true,
        healthy_trial: true,
        active_kernel_sha256: Some(&d2),
        stable_generation: 18,
        stable_sha256: Some(&d3),
        hw_watchdog: "intel-tco",
        hw_watchdog_bdf: Some((0x00, 0x1f, 4)),
        hw_watchdog_armed: true,
        hw_watchdog_timeout_secs: 90,
        hw_watchdog_fired_prev: false,
        hw_watchdog_pets: 420,
    };
    out.clear();
    write_boot_slots_status_json(&mut out, &boot_view);
    assert_eq!(out, legacy_boot_slots_status_json(&boot_view));

    let boot_none = BootSlotsStatusView {
        sha256: None,
        active_kernel_sha256: None,
        stable_sha256: None,
        hw_watchdog_bdf: None,
        ..boot_view
    };
    out.clear();
    write_boot_slots_status_json(&mut out, &boot_none);
    assert_eq!(out, legacy_boot_slots_status_json(&boot_none));

    out.clear();
    write_candidate_meta_into(&mut out, 3, 123456, &d1);
    let exp_meta = format!(
        "tries=3/3\npromoted=0\nsize=123456\nsha256={}\n",
        legacy_hex(&d1)
    );
    assert_eq!(out, exp_meta);

    let mut dec_meta = String::new();
    decrement_trial_meta_into(&exp_meta, 2, &mut dec_meta).unwrap();
    assert_eq!(
        dec_meta,
        format!(
            "tries=2/2\npromoted=0\nsize=123456\nsha256={}\n",
            legacy_hex(&d1)
        )
    );
    let crlf_meta = format!(
        "tries=2\r\npromoted=0\r\nsize=123456\r\nsha256={}\r\n",
        legacy_hex(&d1)
    );
    decrement_trial_meta_into(&crlf_meta, 1, &mut dec_meta).unwrap();
    assert_eq!(
        dec_meta,
        format!(
            "tries=1\r\npromoted=0\r\nsize=123456\r\nsha256={}\r\n",
            legacy_hex(&d1)
        )
    );

    out.clear();
    write_boot_slot_armed_json(&mut out, 3, 900_000, &d1, "wrote \"EFI/cranos/SLOTB.MET\"");
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"slot\":\"B\",\"tries\":3,\"promoted\":false,\"size\":900000,\"sha256\":\"{}\",\"note\":\"wrote 'EFI/cranos/SLOTB.MET'\"}}\n",
            legacy_hex(&d1)
        )
    );
    out.clear();
    write_boot_slot_promoted_json(&mut out, 19, 900_000, &d2);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"slot\":\"B\",\"promoted\":true,\"generation\":19,\"size\":900000,\"sha256\":\"{}\"}}\n",
            legacy_hex(&d2)
        )
    );
    out.clear();
    write_boot_slot_cleared_json(&mut out, "cleared \"B\"");
    assert_eq!(
        out,
        "{\"ok\":true,\"active_next\":\"A\",\"note\":\"cleared 'B'\"}\n"
    );
    out.clear();
    write_error_json_single_quoted(&mut out, "bad \"slot\"");
    assert_eq!(out, "{\"ok\":false,\"error\":\"bad 'slot'\"}\n");
    out.clear();
    write_boot_slot_tool_reply_json(&mut out, "boot_slots", "[ok]\n", "a\x01\"b\\c");
    let mut esc_res = String::new();
    push_json_escape_loose(&mut esc_res, "a\x01\"b\\c");
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"tool\":\"boot_slots\",\"display\":\"[ok]\\n\",\"result\":\"{esc_res}\"}}\n"
        )
    );

    let pinned_data = [
        (
            7u64,
            [
                ("app.elf", 4096usize, false),
                ("kernel.elf", 8_388_608, true),
            ]
            .as_slice(),
        ),
        (9u64, [("tool.elf", 16384usize, false)].as_slice()),
    ];
    out.clear();
    write_pinned_builds_report(
        &mut out,
        pinned_data
            .iter()
            .map(|(id, items)| (*id, items.iter().copied())),
    );
    assert_eq!(
        out,
        "pinned_builds=2\n  build_id=7: app.elf(4096B,kind=elf) kernel.elf(8388608B,kind=kernel)\n  build_id=9: tool.elf(16384B,kind=elf)"
    );
    out.clear();
    write_pinned_builds_report(
        &mut out,
        core::iter::empty::<(u64, core::iter::Empty<(&str, usize, bool)>)>(),
    );
    assert_eq!(out, "pinned_builds=0");

    let mut big_serial = String::from("noise\n[    0.123456] CRANOS_BUILDER_INIT\r\n\n");
    for i in 0..220 {
        let _ = writeln!(
            big_serial,
            "[   {:2}.{:06}] line {i:03} — émoji 🚀 ok\r",
            i / 10,
            i * 13
        );
    }
    big_serial.push_str("[01234567890123456] long-prefix-kept\n");
    out.clear();
    format_linux_serial_into(big_serial.as_bytes(), &mut out);
    assert_eq!(out, legacy_format_linux_serial(big_serial.as_bytes()));

    for pad in 0..24usize {
        let mut boundary_serial = String::from("CRANOS_BUILDER_INIT\n");
        for _ in 0..pad {
            boundary_serial.push('a');
        }
        boundary_serial.push('\n');
        for i in 0..85 {
            let _ = writeln!(boundary_serial, "[  {i:2}.01] row-{i:02} é-🚀-line");
        }
        out.clear();
        format_linux_serial_into(boundary_serial.as_bytes(), &mut out);
        assert_eq!(
            out,
            legacy_format_linux_serial(boundary_serial.as_bytes()),
            "boundary mismatch for pad={pad}"
        );
    }

    let mut invalid_utf8_serial = b"CRANOS_BUILDER_INIT\n[0.1] bad \xFF\xFE bytes\n".to_vec();
    invalid_utf8_serial.extend_from_slice(b"tail\n");
    out.clear();
    format_linux_serial_into(&invalid_utf8_serial, &mut out);
    assert_eq!(out, legacy_format_linux_serial(&invalid_utf8_serial));

    let prov = FrozenProvenance {
        source: &d1,
        snapshot: &d2,
        pin: &d3,
        units: 142,
        macro_count: 3,
        inline_macro_count: 10,
        generated_files: 17,
        peak_live_macro_bytes: 12 * 1024 + 1,
    };
    out.clear();
    write_frozen_provenance(&mut out, &prov);
    assert_eq!(
        out,
        format!(
            " frozen={} snapshot={} toolchain={} units=142 macros=3 proc_macros=10 gen_files=17 macro_peak_kib=13",
            legacy_hex(&d1),
            legacy_hex(&d2),
            legacy_hex(&d3)
        )
    );
    append_tool_provenance(&mut out, "compiler", 55, &d1);
    assert!(out.ends_with(&format!(
        " compiler_build=55 compiler_sha256={}",
        legacy_hex(&d1)
    )));

    let probe_view = CargoPipelineProbeView {
        linux_guest_launches: 0,
        total_units: 3,
        total_waves: 3,
        first_run_compiled_units: 3,
        first_run_cached_units: 0,
        second_run_compiled_units: 0,
        second_run_cached_units: 3,
        archive_members_loaded: 1,
        elf_bytes: 4096,
        elf_sha256: &d1,
        elf_sha256_deterministic: true,
        loader_regions: 5,
        crnart01_bytes: 2048,
        crnart01_entries: 4,
        crnart01_tamper_rejected: true,
        ring3_exit_code: 0,
        ring3_fault_vector: None,
        ring3_syscalls: 3,
        allocated_bytes: 0,
        ring3_stdout: "CRANOS_CARGO_PIPE_RING3_OK tag=v1\n",
    };
    out.clear();
    write_cargo_pipeline_probe_json(&mut out, &probe_view);
    let exp_probe = format!(
        "{{\"ok\":true,\"linux_guest_launches\":0,\"total_units\":3,\"total_waves\":3,\"first_run_compiled_units\":3,\"first_run_cached_units\":0,\"second_run_compiled_units\":0,\"second_run_cached_units\":3,\"archive_members_loaded\":1,\"elf_bytes\":4096,\"elf_sha256\":\"{}\",\"elf_sha256_deterministic\":true,\"loader_regions\":5,\"crnart01_bytes\":2048,\"crnart01_entries\":4,\"crnart01_tamper_rejected\":true,\"ring3_exit_code\":0,\"ring3_fault_vector\":null,\"ring3_syscalls\":3,\"allocated_bytes\":0,\"ring3_stdout\":\"{}\"}}\n",
        legacy_hex(&d1),
        json_escape(probe_view.ring3_stdout)
    );
    assert_eq!(out, exp_probe);

    out.clear();
    write_prepare_status_json(
        &mut out,
        Some(PrepareJobView {
            app_key: "firefox.img:firefox",
            step: "waits",
            surface: 42,
        }),
        ["a\"b", "c\\d"],
    );
    assert_eq!(
        out,
        r#"{"now":{"app_key":"firefox.img:firefox","step":"waits","surface":42},"tried":["a\"b","c\\d"]}"#
    );
    out.clear();
    write_prepare_status_json(&mut out, None, core::iter::empty::<&str>());
    assert_eq!(out, r#"{"now":null,"tried":[]}"#);

    let entries = sample_entries();
    let mut scratch = String::new();
    for entry in &entries {
        assert_eq!(
            prepare_entry_settings_hash(entry, &mut scratch),
            legacy_prepare_settings(entry),
            "settings hash mismatch for {}",
            entry.label
        );
        let mut renamed = entry.clone();
        renamed.label = String::from("Different Display Name");
        renamed.keep_memory = !renamed.keep_memory;
        assert!(!entry_changed_beyond_label_and_memory(entry, &renamed));
        renamed.web = !renamed.web;
        assert!(entry_changed_beyond_label_and_memory(entry, &renamed));
    }
}

#[test]
fn adversarial_probes_500_plus_zero_panics() {
    let mut probes = 0usize;
    let mut cfg_scratch = ConfigPatchScratch::new();
    let mut sha = String::new();
    let mut commit = String::new();
    let mut out = String::new();

    let bad_jsons: &[&str] = &[
        "",
        "   ",
        "null",
        "true",
        "false",
        "123",
        "\"str\"",
        "[]",
        "{}",
        "{",
        "}",
        "{,}",
        "{\"vr_fps\":}",
        "{\"vr_fps\":01}",
        "{\"vr_fps\":+90}",
        "{\"vr_fps\":90,}",
        "{\"vr_fps\":90} trailing",
        "{\"vr_fps\":90.5}",
        "{\"vr_fps\":-1}",
        "{\"vr_fps\":9999999999999999999999999}",
        "{\"vr_fps\":\"90\"}",
        "{\"vr_scale_pct\":256}",
        "{\"vr_floor_offset_mm\":99999}",
        "{\"vr_floor_offset_mm\":-99999}",
        "{\"vr_runtime\":\"unknown_rt\"}",
        "{\"vr_runtime\":123}",
        "{\"vr_codec\":\"vp9\"}",
        "{\"vr_codec\":false}",
        "{\"vr_predict_poses\":\"yes\"}",
        "{\"vr_bitrate_mbps\":\"fast\"}",
        "{\"vr_bitrate_mbps\":-10}",
        "{\"container_key\":\"only_key\"}",
        "{\"persistence\":\"temporary\"}",
        "{\"container_key\":5,\"persistence\":\"temporary\"}",
        "{\"container_key\":\"k\",\"persistence\":\"bogus\"}",
        "{\"boot_app\":\"builtin:files\"}",
        "{\"boot_on_start\":true}",
        "{\"boot_app\":\"builtin:files\",\"boot_on_start\":\"yes\"}",
        "{\"appearance\":\"neon\"}",
        "{\"accent\":\"magenta\"}",
        "{\"dock\":\"not_array\"}",
        "{\"dock\":[123]}",
        "{\"time_zone\":\"Mars/Olympus\"}",
        "{\"time_zone\":42}",
        "{\"clock\":\"48h\"}",
        "{\"network_time\":1}",
        "{\"keyboard_layouts\":\"zz_invalid\"}",
        "{\"keyboard_layouts\":99}",
        "{\"gpu_mode\":\"quantum\"}",
        "{\"gpu_mode\":[]}",
        "{\"windows_processors\":\"two\"}",
        "{\"windows_processors\":258}",
        "{\"unknown_key\":123}",
        "{\"vr_fps\":90,\"bad_extra\":true}",
        "{\"vr_fps\":\"bad\",\"broken",
        "{\"vr_runtime\":\"\\uD800\"}",
        "{\"vr_runtime\":\"\\uDC00\"}",
        "{\"vr_runtime\":\"\\uD800\\u0041\"}",
        "{\"vr_runtime\":\"\\u123\"}",
        "{\"vr_runtime\":\"\\x20\"}",
        "{\"vr_runtime\":\"raw\nnewline\"}",
        "{\"vr_runtime\":\"raw\x00nul\"}",
        "{\"vr_runtime\":\"unterminated",
    ];
    let mut container_up = ContainerUpsertPatch::default();
    for &bad in bad_jsons {
        assert!(
            parse_config_patch(bad, &mut cfg_scratch).is_err(),
            "config accepted: {bad:?}"
        );
        assert!(
            parse_container_action_into(bad, &mut container_up).is_err(),
            "container accepted: {bad:?}"
        );
        assert!(
            parse_toolchain_scan_request_into(bad, &mut sha, &mut commit).is_err(),
            "toolchain accepted: {bad:?}"
        );
        probes += 3;
    }

    for depth in [1usize, 8, 31, 32, 33, 64, 128] {
        let mut nested = String::from("{\"unknown\":");
        for _ in 0..depth {
            nested.push('[');
        }
        nested.push('0');
        for _ in 0..depth {
            nested.push(']');
        }
        nested.push('}');
        let res = parse_config_patch(&nested, &mut cfg_scratch);
        if depth >= 32 {
            assert_eq!(res.unwrap_err(), ConfigPatchError::InvalidJson);
        } else {
            assert!(matches!(res, Err(ConfigPatchError::UnknownField(_))));
        }
        assert!(parse_container_action_into(&nested, &mut container_up).is_err());
        assert!(parse_toolchain_scan_request_into(&nested, &mut sha, &mut commit).is_err());
        probes += 3;
    }

    for byte in 0u8..=0x1F {
        let mut s = String::from("{\"vr_runtime\":\"a");
        s.push(byte as char);
        s.push_str("\"}");
        assert_eq!(
            parse_config_patch(&s, &mut cfg_scratch).unwrap_err(),
            ConfigPatchError::InvalidJson
        );
        probes += 1;
    }

    let bad_container_payloads = [
        r#"{"action":"delete","index":0}"#,
        r#"{"action":"remove"}"#,
        r#"{"action":"remove","index":"0"}"#,
        r#"{"action":"remove","index":-1}"#,
        r#"{"action":"upsert","index":"bad"}"#,
        r#"{"action":"upsert","share_group":123}"#,
        r#"{"action":"upsert","mounts":"bad"}"#,
        r#"{"action":"upsert","mounts":[123]}"#,
        r#"{"action":"upsert","mounts":[{"host_path":"/vol0"}]}"#,
        r#"{"action":"upsert","mounts":[{"alias":"a"}]}"#,
        r#"{"action":"upsert","mounts":[{"alias":"a","host_path":"/vol0","mode":"rw_bad"}]}"#,
        r#"{"action":"upsert","render":"vulkan"}"#,
        r#"{"action":"upsert","render":9}"#,
        r#"{"action":"upsert","openvr":"oculus"}"#,
        r#"{"action":"upsert","home_id":"nothex"}"#,
        r#"{"action":"upsert","home_dir":42}"#,
        r#"{"action":"upsert","memory_mib":-5}"#,
        r#"{"action":"upsert","vcpus":"two"}"#,
        r#"{"action":"upsert","keep_memory":"yes"}"#,
    ];
    for &p in &bad_container_payloads {
        assert!(
            parse_container_action_into(p, &mut container_up).is_err(),
            "expected err for {p}"
        );
        probes += 1;
    }

    let mut qscratch = ZimQueryScratch::new();
    let cat = sample_zim_catalog();
    for len in 0..80 {
        let s: String = (0..len)
            .map(|i| char::from(b'a' + (i % 26) as u8))
            .collect();
        let _ = qscratch.prepare(&s);
        let _ = resolve_zim_archive_index(&cat, &s);
        let _ = is_zim_filename(&s);
        probes += 3;
    }
    let mut top = [0usize; 5];
    assert_eq!(select_top_zim_archives(&[], &mut top), 0);
    assert_eq!(resolve_zim_archive_index(&[], "anything"), None);
    probes += 2;

    for i in 0..80usize {
        let mut raw = vec![b'['; i % 20];
        raw.extend_from_slice(b"1.23] ");
        raw.push(if i % 3 == 0 { 0xFF } else { b'x' });
        raw.extend_from_slice("é".as_bytes());
        raw.push(b'\r');
        raw.push(b'\n');
        format_linux_serial_into(&raw, &mut out);
        assert_eq!(out, legacy_format_linux_serial(&raw));
        probes += 1;
    }

    for i in 0..64usize {
        let bad_meta = if i % 2 == 0 {
            "promoted=0\nsize=100\n"
        } else {
            ""
        };
        assert!(decrement_trial_meta_into(bad_meta, 1, &mut out).is_err());
        let good_meta = format!("tries={}/5\npromoted=0\n", (i % 5) + 1);
        decrement_trial_meta_into(&good_meta, (i % 5) as u8, &mut out).unwrap();
        assert!(out.starts_with("tries="));
        probes += 2;
    }

    for i in 0..40usize {
        let p = format!("lib/rustlib/x86_64-unknown-cranos/lib/crate_{i}.rlib");
        assert_eq!(
            classify_sysroot_lib_path(&p, "x86_64-unknown-cranos"),
            Some(SysrootLibKind::Other)
        );
        assert_eq!(classify_sysroot_lib_path(&p, "aarch64-unknown-none"), None);
        probes += 2;
    }

    assert!(
        probes >= 500,
        "expected >= 500 adversarial probes, got {probes}"
    );
    eprintln!("[adversarial] {probes} probes passed with 0 panics");
}

#[test]
fn zero_alloc_canary_10000_steady_state_iterations() {
    let cat = sample_zim_catalog();
    let entries = sample_entries();
    let d1 = sample_digest(0x41);
    let d2 = sample_digest(0x42);
    let d3 = sample_digest(0x43);
    let tc_cat = VerifiedToolchainCatalog {
        release: String::from("1.95.0-nightly"),
        commit: String::from("0123456789abcdef0123456789abcdef01234567"),
        verified_bytes: 98_765_432,
        files: 29,
        compiler_present: true,
        linker_present: true,
    };
    let boot_view = BootSlotsStatusView {
        active_slot: "Stable",
        watchdog_secs: 60,
        explicit_watchdog_secs: 60,
        trial_watchdog_secs: 90,
        slot_b_present: true,
        meta_present: true,
        tries: 2,
        promoted: false,
        size: 14_000_000,
        sha256: Some(&d1),
        rollback_armed: false,
        generation: 12,
        trial_boot: false,
        healthy_trial: false,
        active_kernel_sha256: Some(&d2),
        stable_generation: 12,
        stable_sha256: Some(&d3),
        hw_watchdog: "intel-tco",
        hw_watchdog_bdf: Some((0, 0x1f, 4)),
        hw_watchdog_armed: true,
        hw_watchdog_timeout_secs: 90,
        hw_watchdog_fired_prev: false,
        hw_watchdog_pets: 1200,
    };
    let prov = FrozenProvenance {
        source: &d1,
        snapshot: &d2,
        pin: &d3,
        units: 142,
        macro_count: 2,
        inline_macro_count: 10,
        generated_files: 12,
        peak_live_macro_bytes: 28 * 1024 * 1024,
    };
    let probe_view = CargoPipelineProbeView {
        linux_guest_launches: 0,
        total_units: 3,
        total_waves: 3,
        first_run_compiled_units: 3,
        first_run_cached_units: 0,
        second_run_compiled_units: 0,
        second_run_cached_units: 3,
        archive_members_loaded: 1,
        elf_bytes: 4096,
        elf_sha256: &d1,
        elf_sha256_deterministic: true,
        loader_regions: 5,
        crnart01_bytes: 2048,
        crnart01_entries: 4,
        crnart01_tamper_rejected: true,
        ring3_exit_code: 0,
        ring3_fault_vector: None,
        ring3_syscalls: 3,
        allocated_bytes: 0,
        ring3_stdout: "CRANOS_CARGO_PIPE_RING3_OK tag=v1\n",
    };
    let pinned_items = [(
        7u64,
        [("app.elf", 4096usize, false), ("k.elf", 1_048_576, true)].as_slice(),
    )];
    let patch_body = r#"{"vr_runtime":"openxr","vr_fps":90,"vr_scale_pct":100,"vr_bitrate_mbps":150,"vr_codec":"hevc","vr_predict_poses":true,"vr_floor_offset_mm":0,"appearance":"dark","accent":"blue","dock":["builtin:files","builtin:chat"],"time_zone":"UTC","clock":"24h","network_time":true,"gpu_mode":"auto"}"#;
    let tc_req = r#"{"sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","commit":"0123456789abcdef0123456789abcdef01234567"}"#;
    let serial_raw = b"boot\n[ 0.10] CRANOS_BUILDER_INIT\n[ 0.12] build ok\n[ 0.14] done\n";
    let slot_meta = "tries=3/3\npromoted=0\nsize=14000000\nsha256=0000000000000000000000000000000000000000000000000000000000000000\n";

    let mut qscratch = ZimQueryScratch::new();
    let mut cfg_scratch = ConfigPatchScratch::new();
    let mut out = String::with_capacity(4096);
    let mut scratch = String::with_capacity(256);
    let mut sha = String::with_capacity(64);
    let mut commit = String::with_capacity(64);
    let mut top = [0usize; 5];

    // Warm up every reusable buffer once.
    let _ = qscratch.prepare("Rust (programming language)");
    let _ = parse_config_patch(patch_body, &mut cfg_scratch).unwrap();
    let _ = parse_toolchain_scan_request_into(tc_req, &mut sha, &mut commit).unwrap();
    let _ = prepare_entry_settings_hash(&entries[0], &mut scratch);

    let mut acc = 0usize;
    let (allocs, reallocs, bytes) = measure_allocs(|| {
        for _ in 0..10_000 {
            let qv = qscratch.prepare("Rust (programming language)");
            acc ^= qv.variants().len();
            acc ^= resolve_zim_archive_index(&cat, "wikipedia").unwrap_or(0);
            acc ^= select_top_zim_archives(&cat, &mut top);
            acc ^= ZimSearchMode::parse(Some("fulltext")) as usize;

            let p = parse_config_patch(patch_body, &mut cfg_scratch).unwrap();
            acc ^= core::mem::size_of_val(&p);

            let has_c = parse_toolchain_scan_request_into(tc_req, &mut sha, &mut commit).unwrap();
            acc ^= usize::from(has_c);
            acc ^= usize::from(
                classify_sysroot_lib_path(
                    "lib/rustlib/x86_64-unknown-cranos/lib/libcore-abcd.rlib",
                    "x86_64-unknown-cranos",
                )
                .is_some(),
            );

            out.clear();
            write_toolchain_scan_status_json(
                &mut out,
                42,
                "x86_64-unknown-cranos",
                ToolchainScanView::Verified(&tc_cat),
            );
            acc ^= out.len();

            out.clear();
            write_boot_slots_status_json(&mut out, &boot_view);
            acc ^= out.len();

            out.clear();
            write_candidate_meta_into(&mut out, 3, 14_000_000, &d1);
            acc ^= out.len();

            decrement_trial_meta_into(slot_meta, 2, &mut out).unwrap();
            acc ^= out.len();

            out.clear();
            write_boot_slot_armed_json(&mut out, 3, 14_000_000, &d1, "wrote 'SLOTB.MET'");
            write_boot_slot_promoted_json(&mut out, 12, 14_000_000, &d2);
            write_boot_slot_cleared_json(&mut out, "cleared");
            write_error_json_single_quoted(&mut out, "err");
            write_boot_slot_tool_reply_json(&mut out, "boot_slots", "ok", "res");
            acc ^= out.len();

            out.clear();
            write_pinned_builds_report(
                &mut out,
                pinned_items
                    .iter()
                    .map(|(id, items)| (*id, items.iter().copied())),
            );
            acc ^= out.len();

            format_linux_serial_into(serial_raw, &mut out);
            acc ^= out.len();

            out.clear();
            write_frozen_provenance(&mut out, &prov);
            append_tool_provenance(&mut out, "linker", 9, &d2);
            acc ^= out.len();

            out.clear();
            write_cargo_pipeline_probe_json(&mut out, &probe_view);
            acc ^= out.len();

            out.clear();
            write_prepare_status_json(
                &mut out,
                Some(PrepareJobView {
                    app_key: "firefox.img:firefox",
                    step: "starts",
                    surface: 7,
                }),
                ["a", "b"],
            );
            acc ^= out.len();

            acc ^= prepare_entry_settings_hash(&entries[0], &mut scratch) as usize;
            acc ^= usize::from(entry_changed_beyond_label_and_memory(
                &entries[0],
                &entries[1],
            ));
            out.clear();
            write_hex_lower_32(&mut out, &d1);
            acc ^= out.len();
        }
    });
    black_box(acc);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state 10,000-iteration canary must allocate 0 bytes"
    );
    eprintln!("[canary] 10,000 steady-state iterations across all 6 modules: allocs=(0, 0, 0)");
}

fn run_abab_pair<FA, FB>(name: &str, iters: usize, mut run_a: FA, mut run_b: FB)
where
    FA: FnMut() -> u64,
    FB: FnMut() -> u64,
{
    let _ = black_box(run_a());
    let _ = black_box(run_b());

    let mut a_ns = [0u128; 2];
    let mut b_ns = [0u128; 2];
    let mut a_chk = 0u64;

    for leg in 0..2 {
        let t0 = Instant::now();
        let mut h = 0u64;
        for _ in 0..iters {
            h = h.rotate_left(1) ^ black_box(run_a());
        }
        a_ns[leg] = t0.elapsed().as_nanos();
        a_chk = h;

        let t1 = Instant::now();
        let mut h2 = 0u64;
        for _ in 0..iters {
            h2 = h2.rotate_left(1) ^ black_box(run_b());
        }
        b_ns[leg] = t1.elapsed().as_nanos();

        assert_eq!(a_chk, h2, "{name} checksum mismatch on leg {leg}");
    }

    let a_alloc = measure_allocs(|| {
        for _ in 0..100 {
            black_box(run_a());
        }
    });
    let b_alloc = measure_allocs(|| {
        for _ in 0..100 {
            black_box(run_b());
        }
    });

    let a_total = a_ns[0] + a_ns[1];
    let b_total = b_ns[0] + b_ns[1];
    let speedup = (a_total as f64) / (b_total.max(1) as f64);
    eprintln!(
        "[ABAB] {name:34} A1={:6.2}ms B1={:6.2}ms A2={:6.2}ms B2={:6.2}ms | speedup={speedup:5.2}x | allocs/100: A=({},{},{}B) -> B=({},{},{}B) | chk={a_chk:#018x}",
        a_ns[0] as f64 / 1e6,
        b_ns[0] as f64 / 1e6,
        a_ns[1] as f64 / 1e6,
        b_ns[1] as f64 / 1e6,
        a_alloc.0,
        a_alloc.1,
        a_alloc.2,
        b_alloc.0,
        b_alloc.1,
        b_alloc.2,
    );
}

#[test]
fn paired_abab_benchmarks_all_six_modules() {
    let cat = sample_zim_catalog();
    let entries = sample_entries();
    let d1 = sample_digest(0x10);
    let d2 = sample_digest(0x20);
    let d3 = sample_digest(0x30);

    let mut qscratch = ZimQueryScratch::new();
    let mut top = [0usize; 5];
    run_abab_pair(
        "1. zim resolve+top5+variants",
        5_000,
        || {
            let idx = legacy_resolve_zim_index(&cat, "wikipedia").unwrap_or(0);
            let t = legacy_select_top_zim(&cat);
            let (low, vars) = legacy_zim_query_variants("Rust (programming language)");
            let mut h = (idx as u64).wrapping_mul(31) ^ (t.len() as u64);
            for x in t {
                h = h.rotate_left(5) ^ (x as u64);
            }
            h ^ fnv1a_64(low.as_bytes()) ^ (vars.len() as u64)
        },
        || {
            let idx = resolve_zim_archive_index(&cat, "wikipedia").unwrap_or(0);
            let n = select_top_zim_archives(&cat, &mut top);
            let qv = qscratch.prepare("Rust (programming language)");
            let mut h = (idx as u64).wrapping_mul(31) ^ (n as u64);
            for &x in &top[..n] {
                h = h.rotate_left(5) ^ (x as u64);
            }
            h ^ fnv1a_64(qv.lower().as_bytes()) ^ (qv.variants().len() as u64)
        },
    );

    let patch_body = r#"{"vr_runtime":"openxr","vr_fps":90,"vr_scale_pct":100,"vr_bitrate_mbps":150,"vr_codec":"hevc","vr_predict_poses":true,"vr_floor_offset_mm":-50,"appearance":"dark","accent":"blue","time_zone":"UTC","clock":"24h","network_time":true,"gpu_mode":"native"}"#;
    let mut cfg_scratch = ConfigPatchScratch::new();
    run_abab_pair(
        "2. system_config patch parse",
        5_000,
        || {
            let dom = build_legacy_dom_config_patch(patch_body).unwrap();
            let fps: u64 = dom["vr_fps"].parse().unwrap();
            let scale: u64 = dom["vr_scale_pct"].parse().unwrap();
            let codec = parse_codec(dom["vr_codec"].trim_matches('"')).unwrap() as u64;
            let mode = GpuModePreference::parse(dom["gpu_mode"].trim_matches('"'))
                .unwrap()
                .to_u8() as u64;
            fps ^ (scale << 8) ^ (codec << 16) ^ (mode << 24)
        },
        || {
            let p = parse_config_patch(patch_body, &mut cfg_scratch).unwrap();
            let mut cfg = SystemConfig::default();
            p.apply(&cfg_scratch, &mut cfg).unwrap();
            (cfg.vr.stream.refresh_hz as u64)
                ^ ((cfg.vr.stream.scale_pct as u64) << 8)
                ^ ((cfg.vr.stream.preferred_codec as u64) << 16)
                ^ ((cfg.gpu_mode.to_u8() as u64) << 24)
        },
    );

    let mut serial_input = String::from("boot\n[0.01] CRANOS_BUILDER_INIT\n");
    for i in 0..160 {
        let _ = writeln!(
            serial_input,
            "[  {i:2}.001234] compiling unit {i} -> target/lib{i}.rlib"
        );
    }
    let serial_bytes = serial_input.as_bytes();
    let prov = FrozenProvenance {
        source: &d1,
        snapshot: &d2,
        pin: &d3,
        units: 142,
        macro_count: 3,
        inline_macro_count: 10,
        generated_files: 17,
        peak_live_macro_bytes: 20_480_000,
    };
    let mut buf = String::with_capacity(4096);
    run_abab_pair(
        "3. build_service serial+prov",
        2_000,
        || {
            let s = legacy_format_linux_serial(serial_bytes);
            let hex = |id: [u8; 32]| id.iter().map(|b| format!("{b:02x}")).collect::<String>();
            let mut macro_tag = String::new();
            macro_tag.push_str(&format!(" macros={}", prov.macro_count));
            macro_tag.push_str(&format!(" proc_macros={}", prov.inline_macro_count));
            macro_tag.push_str(&format!(" gen_files={}", prov.generated_files));
            macro_tag.push_str(&format!(
                " macro_peak_kib={}",
                prov.peak_live_macro_bytes.div_ceil(1024)
            ));
            let info = format!(
                " frozen={} snapshot={} toolchain={} units={}{macro_tag}",
                hex(d1),
                hex(d2),
                hex(d3),
                prov.units
            );
            fnv1a_64(s.as_bytes()) ^ fnv1a_64(info.as_bytes())
        },
        || {
            format_linux_serial_into(serial_bytes, &mut buf);
            let h1 = fnv1a_64(buf.as_bytes());
            buf.clear();
            write_frozen_provenance(&mut buf, &prov);
            h1 ^ fnv1a_64(buf.as_bytes())
        },
    );

    let tc_cat = VerifiedToolchainCatalog {
        release: String::from("1.95.0-nightly"),
        commit: String::from("0123456789abcdef0123456789abcdef01234567"),
        verified_bytes: 120_000_000,
        files: 48,
        compiler_present: true,
        linker_present: true,
    };
    let sysroot_paths = [
        "bin/rustc",
        "bin/ld",
        "lib/rustlib/x86_64-unknown-cranos/lib/libcore-111.rlib",
        "lib/rustlib/x86_64-unknown-cranos/lib/libcompiler_builtins-222.rlib",
        "lib/rustlib/x86_64-unknown-cranos/lib/libcranos_hosted-333.rlib",
        "lib/rustlib/x86_64-unknown-cranos/lib/libcranos_runtime-444.rlib",
        "lib/rustlib/x86_64-unknown-cranos/lib/liballoc-555.rlib",
    ];
    let target = "x86_64-unknown-cranos";
    run_abab_pair(
        "4. toolchain status+sysroot",
        5_000,
        || {
            let js = legacy_toolchain_verified_json(7, target, &tc_cat);
            let lib_prefix = format!("lib/rustlib/{target}/lib/");
            let core_prefix = format!("{lib_prefix}libcore-");
            let builtins_prefix = format!("{lib_prefix}libcompiler_builtins-");
            let hosted_prefix = format!("{lib_prefix}libcranos_hosted-");
            let runtime_prefix = format!("{lib_prefix}libcranos_runtime-");
            let mut mask = 0u64;
            for (i, p) in sysroot_paths.iter().enumerate() {
                if p.starts_with(&core_prefix)
                    || p.starts_with(&builtins_prefix)
                    || p.starts_with(&hosted_prefix)
                    || p.starts_with(&runtime_prefix)
                {
                    mask |= 1u64 << i;
                }
            }
            fnv1a_64(js.as_bytes()) ^ mask
        },
        || {
            buf.clear();
            write_toolchain_scan_status_json(
                &mut buf,
                7,
                target,
                ToolchainScanView::Verified(&tc_cat),
            );
            let mut mask = 0u64;
            for (i, p) in sysroot_paths.iter().enumerate() {
                if matches!(
                    classify_sysroot_lib_path(p, target),
                    Some(
                        SysrootLibKind::Core { .. }
                            | SysrootLibKind::CompilerBuiltins { .. }
                            | SysrootLibKind::CranosHosted
                            | SysrootLibKind::CranosRuntime
                    )
                ) {
                    mask |= 1u64 << i;
                }
            }
            fnv1a_64(buf.as_bytes()) ^ mask
        },
    );

    let boot_view = BootSlotsStatusView {
        active_slot: "Stable",
        watchdog_secs: 60,
        explicit_watchdog_secs: 60,
        trial_watchdog_secs: 90,
        slot_b_present: true,
        meta_present: true,
        tries: 2,
        promoted: false,
        size: 14_500_000,
        sha256: Some(&d1),
        rollback_armed: true,
        generation: 24,
        trial_boot: true,
        healthy_trial: true,
        active_kernel_sha256: Some(&d2),
        stable_generation: 23,
        stable_sha256: Some(&d3),
        hw_watchdog: "intel-tco",
        hw_watchdog_bdf: Some((0, 0x1f, 4)),
        hw_watchdog_armed: true,
        hw_watchdog_timeout_secs: 90,
        hw_watchdog_fired_prev: false,
        hw_watchdog_pets: 1234,
    };
    run_abab_pair(
        "5. boot_slots /boot/status JSON",
        5_000,
        || {
            let js = legacy_boot_slots_status_json(&boot_view);
            fnv1a_64(js.as_bytes())
        },
        || {
            buf.clear();
            write_boot_slots_status_json(&mut buf, &boot_view);
            fnv1a_64(buf.as_bytes())
        },
    );

    let tried = ["firefox.img:firefox", "steam.img:steam", "code.img:code"];
    let mut hash_scratch = String::with_capacity(256);
    run_abab_pair(
        "6. prepare status+settings hash",
        5_000,
        || {
            let now = format!(
                "{{\"app_key\":{:?},\"step\":\"waits\",\"surface\":42}}",
                "firefox.img:firefox"
            );
            let t: Vec<_> = tried.iter().map(|key| format!("{key:?}")).collect();
            let js = format!("{{\"now\":{now},\"tried\":[{}]}}", t.join(","));
            let h = legacy_prepare_settings(&entries[0]);
            fnv1a_64(js.as_bytes()) ^ u64::from(h)
        },
        || {
            buf.clear();
            write_prepare_status_json(
                &mut buf,
                Some(PrepareJobView {
                    app_key: "firefox.img:firefox",
                    step: "waits",
                    surface: 42,
                }),
                tried,
            );
            let h = prepare_entry_settings_hash(&entries[0], &mut hash_scratch);
            fnv1a_64(buf.as_bytes()) ^ u64::from(h)
        },
    );
}
