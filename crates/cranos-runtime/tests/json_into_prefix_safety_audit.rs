// Regression suite locking prefix-preservation (`append_*_into` and embedded `write_*_into`) vs
// clean-overwrite (`out.clear()` + full document write) contracts across `cranos-runtime` string
// writers so composite JSON builders never silently wipe preceding bytes (like `#900` caught on
// `DisplayInventory::write_json_into`).

use cranos_boot_info::slots::LoaderTiming;
use cranos_runtime::app_catalog_policy::AppCatalogSelftestSummary;
use cranos_runtime::battery_power_policy::run_selftest as run_battery_selftest;
use cranos_runtime::boot_budget::{
    BootBudgetProfile, BootHistoryRing, RegressionThresholds, compare_boot_traces,
    evaluate_boot_budget,
};
use cranos_runtime::boot_profile::{ColdBootTrace, RawBootTrace};
use cranos_runtime::compose_shell_files_hotpath::{
    S3PolicyJsonScratch, write_app_catalog_selftest_json_into, write_app_catalog_status_json_into,
    write_quoted_field_error_into, write_s3_policy_json_into,
};
use cranos_runtime::compositor::CompositorScene;
use cranos_runtime::gpu_protocol::displays::{Connector, DisplayInventory, Mode};
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::{
    write_file_ops_unknown_change_err_into, write_file_ops_vol_path_into, write_utf8_lossy_into,
};
use cranos_runtime::kernel_policy_endpoints_hotpath::{
    write_resource_quota_selftest_json_into, write_resource_quota_status_json_into,
};
use cranos_runtime::kernel_policy_tail_hotpath::{
    WarmQuiesceReadinessView, write_battery_policy_selftest_json,
    write_warm_handoff_quiesce_readiness_json, write_warm_handoff_quiesce_selftest_json,
};
use cranos_runtime::openai_sse::{
    SseToolCall, SseUsage, write_completion_json_into, write_desktop_window_json_into,
    write_sse_content_chunk_into, write_sse_done_into, write_sse_tool_call_chunk_into,
    write_usage_json_into,
};
use cranos_runtime::resource_quota::{HostCapacity, QuotaSelftestSummary, ResourceArbiter};
use cranos_runtime::s3_device_policy::{S3HistoryRing, S3TargetProfile, SuspendDag, WakePolicy};
use cranos_runtime::stick::Volume;
use cranos_runtime::sticks::Sticks;
use cranos_runtime::storage_service::FsKind;
use cranos_runtime::vram_layout::{UiVramPoolStats, VramLayout, VramLayoutRequest};
use cranos_runtime::warm_handoff_quiesce::{WarmHandoffLedger, WarmQuiesceSelftestReport};
use cranos_runtime::win_lifecycle::TempDiskUsage;

// Minimal RFC 8259 recursive-descent syntax validator (no external deps in `cranos-runtime`)
// ensuring every generated composite or standalone JSON payload is balanced and complete.
fn validate_json(input: &str) -> Result<(), String> {
    let b = input.as_bytes();
    let end = parse_json_val(b, skip_ws(b, 0))?;
    let tail = skip_ws(b, end);
    if tail != b.len() {
        return Err(format!(
            "trailing bytes at offset {tail}: {:?}",
            &input[tail..]
        ));
    }
    Ok(())
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

fn parse_json_val(b: &[u8], i: usize) -> Result<usize, String> {
    let &ch = b.get(i).ok_or_else(|| String::from("unexpected EOF"))?;
    match ch {
        b'{' => parse_json_obj(b, i),
        b'[' => parse_json_arr(b, i),
        b'"' => parse_json_str(b, i),
        b't' => expect_lit(b, i, b"true"),
        b'f' => expect_lit(b, i, b"false"),
        b'n' => expect_lit(b, i, b"null"),
        b'-' | b'0'..=b'9' => parse_json_num(b, i),
        other => Err(format!("unexpected byte 0x{other:02x} at offset {i}")),
    }
}

fn expect_lit(b: &[u8], i: usize, lit: &[u8]) -> Result<usize, String> {
    if b.get(i..i + lit.len()) == Some(lit) {
        Ok(i + lit.len())
    } else {
        Err(format!("invalid literal at offset {i}"))
    }
}

fn parse_json_str(b: &[u8], mut i: usize) -> Result<usize, String> {
    if b.get(i) != Some(&b'"') {
        return Err(format!("expected '\"' at offset {i}"));
    }
    i += 1;
    while i < b.len() {
        match b[i] {
            b'"' => return Ok(i + 1),
            b'\\' => {
                i += 1;
                let &esc = b
                    .get(i)
                    .ok_or_else(|| String::from("unterminated escape"))?;
                if esc == b'u' {
                    if i + 4 >= b.len() || !b[i + 1..i + 5].iter().all(u8::is_ascii_hexdigit) {
                        return Err(format!("invalid unicode escape at offset {i}"));
                    }
                    i += 5;
                } else if matches!(esc, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                    i += 1;
                } else {
                    return Err(format!("invalid escape '\\x{esc:02x}' at offset {i}"));
                }
            }
            0..=0x1f => return Err(format!("unescaped control char at offset {i}")),
            _ => i += 1,
        }
    }
    Err(String::from("unterminated string"))
}

fn parse_json_num(b: &[u8], mut i: usize) -> Result<usize, String> {
    if b.get(i) == Some(&b'-') {
        i += 1;
    }
    if b.get(i) == Some(&b'0') {
        i += 1;
    } else if matches!(b.get(i), Some(b'1'..=b'9')) {
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
    } else {
        return Err(format!("invalid number at offset {i}"));
    }
    if b.get(i) == Some(&b'.') {
        i += 1;
        if !matches!(b.get(i), Some(b'0'..=b'9')) {
            return Err(format!("invalid fraction at offset {i}"));
        }
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
    }
    if matches!(b.get(i), Some(b'e' | b'E')) {
        i += 1;
        if matches!(b.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        if !matches!(b.get(i), Some(b'0'..=b'9')) {
            return Err(format!("invalid exponent at offset {i}"));
        }
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
    }
    Ok(i)
}

fn parse_json_arr(b: &[u8], start: usize) -> Result<usize, String> {
    let mut i = skip_ws(b, start + 1);
    if b.get(i) == Some(&b']') {
        return Ok(i + 1);
    }
    loop {
        i = parse_json_val(b, i)?;
        i = skip_ws(b, i);
        match b.get(i) {
            Some(b',') => i = skip_ws(b, i + 1),
            Some(b']') => return Ok(i + 1),
            _ => return Err(format!("expected ',' or ']' in array at offset {i}")),
        }
    }
}

fn parse_json_obj(b: &[u8], start: usize) -> Result<usize, String> {
    let mut i = skip_ws(b, start + 1);
    if b.get(i) == Some(&b'}') {
        return Ok(i + 1);
    }
    loop {
        i = parse_json_str(b, i)?;
        i = skip_ws(b, i);
        if b.get(i) != Some(&b':') {
            return Err(format!("expected ':' after object key at offset {i}"));
        }
        i = skip_ws(b, i + 1);
        i = parse_json_val(b, i)?;
        i = skip_ws(b, i);
        match b.get(i) {
            Some(b',') => i = skip_ws(b, i + 1),
            Some(b'}') => return Ok(i + 1),
            _ => return Err(format!("expected ',' or '}}' in object at offset {i}")),
        }
    }
}

fn sample_inventory() -> DisplayInventory {
    DisplayInventory {
        total: 2,
        items: vec![
            Connector {
                id: 8,
                kind: 14,
                index: 1,
                connected: Some(true),
                crtc: 7,
                current: Some(Mode {
                    width: 1920,
                    height: 1080,
                    millihz: 59_940,
                    flags: 1,
                }),
                mode_count: 1,
                modes: vec![Mode {
                    width: 1920,
                    height: 1080,
                    millihz: 59_940,
                    flags: 1,
                }],
            },
            Connector {
                id: 11,
                kind: 11,
                index: 2,
                connected: Some(false),
                crtc: 0,
                current: None,
                mode_count: 0,
                modes: Vec::new(),
            },
        ],
    }
}

fn sample_raw_boot_trace(ready_ticks_mult: u64) -> RawBootTrace {
    let hz = 2_000_000_000u64;
    let base = 1_000_000u64;
    let us = |v: u64| base + v * (hz / 1_000_000);
    let loader = LoaderTiming::new(
        base,
        us(30_000),
        us(80_000),
        us(120_000),
        us(150_000),
        us(180_000),
    );
    RawBootTrace {
        clock_source: String::from("tsc"),
        tsc_hz: hz,
        has_efi_handoff: true,
        base_tsc: base,
        kernel_entry_tsc: us(185_000),
        uefi_timing: Some(loader),
        phases: vec![
            ("smp", us(200_000)),
            ("frame", us(240_000)),
            ("ready", us(320_000 * ready_ticks_mult)),
        ],
        nic_link_tsc: Some(us(260_000)),
        ipv4_ready_tsc: Some(us(300_000)),
        dhcp_ready_tsc: Some(us(310_000)),
        dns_configured_tsc: Some(us(315_000)),
        dns_resolved_tsc: Some(us(330_000)),
        snapshot_store_ready_tsc: Some(us(340_000)),
        snapshot_ready_tsc: Some(us(400_000)),
        snapshot_label: Some(String::from("warm-desktop")),
        zygote_ready_tsc: Some(us(450_000)),
        first_app_pixel_tsc: Some(us(600_000 * ready_ticks_mult)),
    }
}

#[test]
fn display_inventory_append_preserves_prefix_while_write_clears_stale_buffer() {
    let inv = sample_inventory();

    // Regression guard for #900: `append_json_into` MUST preserve any preceding JSON prefix.
    let mut composite = String::from(r#"{"ok":true,"ready":true,"displays":"#);
    let prefix = composite.clone();
    inv.append_json_into(&mut composite);
    composite.push_str("}\n");

    assert!(
        composite.starts_with(&prefix),
        "DisplayInventory::append_json_into wiped existing prefix!"
    );
    assert_eq!(
        validate_json(&composite),
        Ok(()),
        "composite JSON invalid: {composite}"
    );

    // Top-level `write_json_into` explicitly clears dirty caller buffers before writing.
    let mut dirty = String::from("STALE_PREFIX_MUST_BE_CLEARED_LONG_GARBAGE_BUFFER_DATA");
    inv.write_json_into(&mut dirty);
    assert!(!dirty.contains("STALE_PREFIX"));
    assert_eq!(dirty, inv.json());
    assert_eq!(validate_json(&dirty), Ok(()));
}

#[test]
fn openai_sse_and_stick_append_writers_preserve_existing_prefixes() {
    let mut sse = String::from("event: message\n");
    write_sse_content_chunk_into(&mut sse, "chat-1", 42, "qwen4", "hi");
    assert!(sse.starts_with("event: message\ndata: "));
    let after_content_len = sse.len();

    write_sse_tool_call_chunk_into(
        &mut sse,
        "chat-1",
        42,
        "qwen4",
        0,
        SseToolCall {
            id: "call_0",
            name: "read_file",
            arguments_json: r#"{"path":"/doc.txt"}"#,
        },
    );
    assert!(sse.len() > after_content_len);
    assert!(sse[after_content_len..].starts_with("data: "));

    let usage = SseUsage {
        prompt_tokens: 12,
        completion_tokens: 8,
        cached_tokens: 2,
    };
    write_sse_done_into(&mut sse, "chat-1", 42, "qwen4", "stop", Some(usage));
    assert!(sse.ends_with("data: [DONE]\n\n"));

    let mut wrapped_usage = String::from(r#"{"kind":"stats","usage":"#);
    write_usage_json_into(&mut wrapped_usage, usage);
    wrapped_usage.push('}');
    assert!(wrapped_usage.starts_with(r#"{"kind":"stats","usage":{"prompt_tokens":12"#));
    assert_eq!(validate_json(&wrapped_usage), Ok(()));

    let mut wrapped_completion = String::from(r#"{"envelope":true,"payload":"#);
    write_completion_json_into(
        &mut wrapped_completion,
        "chat-2",
        99,
        "qwen4",
        "done",
        &[],
        "stop",
        usage,
        Some(&[1, 2, 3]),
    );
    wrapped_completion.push('}');
    assert!(wrapped_completion.starts_with(r#"{"envelope":true,"payload":{"id":"chat-2""#));
    assert_eq!(validate_json(&wrapped_completion), Ok(()));

    let mut desktop_arr = String::from(r#"{"windows":["#);
    write_desktop_window_json_into(
        &mut desktop_arr,
        "files",
        1,
        true,
        false,
        false,
        10,
        20,
        800,
        600,
    );
    desktop_arr.push(',');
    write_desktop_window_json_into(
        &mut desktop_arr,
        "chat",
        2,
        true,
        false,
        true,
        0,
        0,
        1920,
        1080,
    );
    desktop_arr.push_str("]}");
    assert_eq!(validate_json(&desktop_arr), Ok(()));

    let mut sticks = Sticks::new();
    let _ = sticks.add(
        1,
        vec![
            Volume {
                part: 0,
                start: 0,
                len: 1_000_000,
                fs: FsKind::Exfat,
                id: vec![1, 2, 3, 4],
                label: String::from("BACKUP"),
            },
            Volume {
                part: 1,
                start: 1_000_000,
                len: 2_000_000,
                fs: FsKind::Ntfs,
                id: vec![5, 6, 7, 8],
                label: String::from("MEDIA"),
            },
        ],
    );
    let stick = sticks.find("usb1").expect("usb1 present");

    let mut title_msg = String::from("The file service of ");
    stick.write_title_into(&mut title_msg);
    title_msg.push_str(" ended.");
    assert_eq!(title_msg, "The file service of BACKUP and MEDIA ended.");

    let mut ro_msg = String::from("Notice: ");
    assert!(stick.read_only_into("usb1", &mut ro_msg));
    assert!(ro_msg.starts_with("Notice: CranOS cannot change files on BACKUP"));
}

#[test]
fn embedded_policy_and_boot_budget_writers_compose_valid_json_with_prefix() {
    // BootBudgetVerdict, BootHistoryRing, and BootTraceComparison all append into outer JSON.
    let base_raw = sample_raw_boot_trace(1);
    let cand_raw = sample_raw_boot_trace(2);
    let base_trace = ColdBootTrace::from_raw(&base_raw);
    let cand_trace = ColdBootTrace::from_raw(&cand_raw);

    let verdict = evaluate_boot_budget(&base_trace, BootBudgetProfile::BareMetalDailyDriver);
    let mut ring = BootHistoryRing::new();
    let _ = ring.record(
        0xDEAD_BEEF,
        &base_trace,
        BootBudgetProfile::BareMetalDailyDriver,
    );
    let cmp = compare_boot_traces(&base_trace, &cand_trace, RegressionThresholds::default());

    let mut wrapper = String::from(r#"{"ok":true,"budget":"#);
    verdict.append_json_into(Some(&ring), Some((true, "saved")), &mut wrapper);
    wrapper.push_str(r#","history_standalone":"#);
    ring.append_json_into(&mut wrapper);
    wrapper.push_str(r#","comparison":"#);
    cmp.append_json_into(&mut wrapper);
    wrapper.push('}');
    assert!(wrapper.starts_with(r#"{"ok":true,"budget":{"profile":"#));
    assert_eq!(
        validate_json(&wrapper),
        Ok(()),
        "invalid wrapper JSON: {wrapper}"
    );
    // Standalone clearing write_json_into discards stale buffers cleanly.
    let mut dirty_budget = String::from("STALE_PREFIX");
    verdict.write_json_into(Some(&ring), Some((true, "saved")), &mut dirty_budget);
    assert!(dirty_budget.starts_with(r#"{"profile":"#));
    assert_eq!(validate_json(&dirty_budget), Ok(()));
    dirty_budget.insert_str(0, "STALE_PREFIX");
    ring.write_json_into(&mut dirty_budget);
    assert!(!dirty_budget.starts_with("STALE_PREFIX"));
    assert_eq!(validate_json(&dirty_budget), Ok(()));
    dirty_budget.insert_str(0, "STALE_PREFIX");
    cmp.write_json_into(&mut dirty_budget);
    assert!(!dirty_budget.starts_with("STALE_PREFIX"));
    assert_eq!(validate_json(&dirty_budget), Ok(()));

    // WarmHandoffLedger & WarmQuiesceSelftestReport embedded inside readiness JSON.
    let ledger = WarmHandoffLedger::new();
    let report = WarmQuiesceSelftestReport {
        passed: true,
        phases_verified: 6,
        expected_aps: 7,
        parked_aps: 7,
        pci_devices_halted: 3,
        receipt_crc_verified: true,
        rollback_verified: true,
        negative_checks_passed: 4,
        detail: String::from("ok"),
    };
    let view = WarmQuiesceReadinessView {
        ready: true,
        queries: 5,
        online_cores: 8,
        physical_cores: 8,
        expected_aps_to_park: 7,
        dedicated_aps_busy: false,
        handoff_pending: false,
        iommu_hw_present: true,
        iommu_busy: false,
        iommu_quarantined: false,
        msi_active_slots: 2,
        msi_quarantined_slots: 0,
        watchdog_kind: "iTCO",
        watchdog_bdf: Some((0, 0x1f, 4)),
        watchdog_armed: false,
        watchdog_fired_prev: false,
        watchdog_timeout_secs: 60,
        pci_dma_devices: &[],
        active_bus_masters: 0,
        ledger: &ledger,
        last_selftest: Some(&report),
    };
    let mut readiness = String::new();
    write_warm_handoff_quiesce_readiness_json(&mut readiness, &view);
    assert!(readiness.contains(r#""ledger":{"#));
    assert!(readiness.contains(r#""last_selftest":{"ok":true"#));
    assert_eq!(validate_json(&readiness), Ok(()));

    let mut embedded_selftest = String::from(r#"{"wrapped":true,"report":"#);
    write_warm_handoff_quiesce_selftest_json(&mut embedded_selftest, &report);
    embedded_selftest.push('}');
    assert!(embedded_selftest.starts_with(r#"{"wrapped":true,"report":{"ok":true"#));
    assert_eq!(validate_json(&embedded_selftest), Ok(()));
}

#[test]
fn top_level_clearing_writers_discard_dirty_buffers_and_compose_clean_json() {
    let mut buf = String::with_capacity(4096);
    let dirty = "CORRUPT_STALE_BUFFER_PREFIX_THAT_MUST_BE_CLEARED_BEFORE_STREAMING_JSON";

    // S3 policy composite writer clears dirty caller buffer while preserving embedded WakePolicy/S3HistoryRing.
    buf.push_str(dirty);
    let mut scratch = S3PolicyJsonScratch::new();
    let dag = SuspendDag::cranos_default();
    let wake = WakePolicy::safe_default();
    let s3_ring = S3HistoryRing::new();
    write_s3_policy_json_into(
        S3TargetProfile::BareMetalTarget,
        &dag,
        wake,
        &s3_ring,
        Some((true, "persisted")),
        &mut scratch,
        &mut buf,
    );
    assert!(!buf.starts_with("CORRUPT_STALE"));
    assert!(buf.contains(r#""wake_policy":{"#));
    assert!(buf.contains(r#""history":{"#));
    assert_eq!(validate_json(&buf), Ok(()));

    // BootTrace writers clear stale buffers cleanly.
    let raw = sample_raw_boot_trace(1);
    let cold = ColdBootTrace::from_raw(&raw);
    buf.clear();
    buf.push_str(dirty);
    raw.write_json_into(&mut buf);
    assert!(!buf.contains("CORRUPT_STALE"));
    assert_eq!(validate_json(&buf), Ok(()));

    buf.clear();
    buf.push_str(dirty);
    cold.write_json_into(&mut buf);
    assert!(!buf.contains("CORRUPT_STALE"));
    assert_eq!(validate_json(&buf), Ok(()));

    // CompositorScene, VramLayout, UiVramPoolStats, ResourceArbiter + write_resource_quota_status_json_into.
    let scene = CompositorScene::new(1920, 1080);
    buf.clear();
    buf.push_str(dirty);
    scene.write_status_json_into(&mut buf);
    assert!(!buf.contains("CORRUPT_STALE"));
    assert_eq!(validate_json(&buf), Ok(()));

    let layout = VramLayout::compute(VramLayoutRequest {
        fb_off: 4096,
        pitch_bytes: 1920 * 4,
        scanout_rows: 1080,
        total_vram_bytes: 512 << 20,
        pt_bytes: 32 << 20,
        min_ui_pool_bytes: 64 << 20,
        swap_slots: 3,
        swap_include_block_linear: false,
    })
    .expect("valid vram layout");
    buf.clear();
    buf.push_str(dirty);
    layout.write_status_json_into(&mut buf);
    assert!(!buf.contains("CORRUPT_STALE"));
    assert_eq!(validate_json(&buf), Ok(()));

    let pool_stats = UiVramPoolStats {
        generation: 1,
        base: layout.ui_pool_base,
        capacity: layout.ui_pool_bytes(),
        free_bytes: layout.ui_pool_bytes(),
        live_bytes: 0,
        pending_retire_bytes: 0,
        live_count: 0,
        pending_retire_count: 0,
        free_fragment_count: 1,
    };
    buf.clear();
    buf.push_str(dirty);
    pool_stats.write_json_into(&mut buf);
    assert!(!buf.contains("CORRUPT_STALE"));
    assert_eq!(validate_json(&buf), Ok(()));

    let cap = HostCapacity::from_hardware(16_384, 8);
    let arbiter = ResourceArbiter::new(cap);
    buf.clear();
    buf.push_str(dirty);
    arbiter.last_report().write_json_into(&mut buf);
    assert!(!buf.contains("CORRUPT_STALE"));
    assert_eq!(validate_json(&buf), Ok(()));

    // Composite `write_resource_quota_status_json_into` calls `RebalanceReport::write_json_into`,
    // clears any stale caller bytes cleanly, AND merges `class_budgets` + `selftest`.
    buf.clear();
    buf.push_str(dirty);
    let quota_sum = QuotaSelftestSummary {
        hosts_verified: 3,
        balloon_rebalances: 5,
        oom_evictions: 1,
        protected_survivals: 2,
        leaked_ram_mib: 0,
        leaked_vcpu_shares: 0,
    };
    write_resource_quota_status_json_into(
        &mut buf,
        arbiter.last_report(),
        &cap,
        1,
        Some(quota_sum),
    );
    assert!(!buf.contains("CORRUPT_STALE"));
    assert!(buf.contains(r#""class_budgets":["#));
    assert!(buf.contains(r#""selftest":{"runs":1"#));
    assert_eq!(validate_json(&buf), Ok(()));

    // Fresh output for `write_resource_quota_selftest_json_into` produces valid JSON too.
    buf.clear();
    write_resource_quota_selftest_json_into(&mut buf, 2, quota_sum);
    assert_eq!(validate_json(&buf), Ok(()));

    // AppCatalog status/selftest and Battery selftest clear dirty caller buffers cleanly.
    let cat_sum = AppCatalogSelftestSummary {
        ingested_apps: 6,
        rejected_unsafe_entries: 3,
        multi_window_attachments: 2,
        preserved_overrides_on_rediscovery: 1,
        ledger_roundtrips: 2,
        zero_hardcoded_app_names: true,
    };
    buf.clear();
    buf.push_str(dirty);
    write_app_catalog_status_json_into(4, Some(&cat_sum), &mut buf);
    assert!(!buf.contains("CORRUPT_STALE"));
    assert_eq!(validate_json(&buf), Ok(()));

    buf.clear();
    buf.push_str(dirty);
    write_app_catalog_selftest_json_into(4, &cat_sum, &mut buf);
    assert!(!buf.contains("CORRUPT_STALE"));
    assert_eq!(validate_json(&buf), Ok(()));

    let bat_report = run_battery_selftest();
    buf.clear();
    buf.push_str(dirty);
    write_battery_policy_selftest_json(&mut buf, &bat_report);
    assert!(!buf.contains("CORRUPT_STALE"));
    assert_eq!(validate_json(&buf), Ok(()));

    // Scalar clearing helpers overwrite dirty buffers cleanly.
    buf.clear();
    buf.push_str(dirty);
    let conn = &sample_inventory().items[0];
    conn.write_name_into(&mut buf);
    assert_eq!(buf, "eDP-1");

    buf.clear();
    buf.push_str(dirty);
    TempDiskUsage::format_bytes_human_into(2 * 1024 * 1024, &mut buf);
    assert_eq!(buf, "2 MiB");

    buf.clear();
    buf.push_str(dirty);
    write_utf8_lossy_into(b"hello\xffworld", &mut buf);
    assert_eq!(buf, "hello\u{fffd}world");

    buf.clear();
    buf.push_str(dirty);
    write_file_ops_vol_path_into(&mut buf, "vol0", "/notes.txt");
    assert_eq!(buf, "/vol0/notes.txt");

    buf.clear();
    buf.push_str(dirty);
    write_file_ops_unknown_change_err_into(&mut buf, 77);
    assert_eq!(buf, "CranOS does not know the change 77");

    buf.clear();
    buf.push_str(dirty);
    write_quoted_field_error_into("bad field '", "mode", "'", &mut buf);
    assert_eq!(buf, "bad field 'mode'");
}
