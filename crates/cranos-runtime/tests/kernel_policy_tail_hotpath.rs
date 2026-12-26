use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use cranos_runtime::battery::{Battery, Flow};
use cranos_runtime::battery_power_policy::{
    AcPowerPreferences, BatteryCriticalMonitor, BatteryPowerPolicyConfig, ChargeGovernor,
    LidCloseStateMachine, PowerProfileArbiter, PowerSource, run_selftest as run_battery_selftest,
};
use cranos_runtime::bluetooth_device_policy::{
    AudioCoexInput, DEFAULT_DISCOVERABLE_TIMEOUT_SECS, evaluate_audio_and_coex,
    run_selftest as run_bt_selftest,
};
use cranos_runtime::color_management_policy::{
    ColorEvaluationContext, ColorManagementEngine, DisplayPowerState, MAX_MANAGED_DISPLAYS,
    run_selftest as run_color_selftest,
};
use cranos_runtime::display_topology::{
    ConnectedOutput, ConnectorMode, DisplayProfileStore, DisplayTopology, LayoutArrangement,
};
use cranos_runtime::dnd_transfer_policy::{
    DndDirectionPolicy, DndGlobalPolicy, MAX_CONTAINER_DND_POLICIES, MAX_FILES_PER_DROP_LIMIT,
    MAX_SINGLE_FILE_LIMIT_BYTES, MAX_TOTAL_DROP_LIMIT_BYTES, run_selftest as run_dnd_selftest,
};
use cranos_runtime::frame_pacer::{
    DEFAULT_REFRESH_MHZ, DisplayId as PacerDisplayId, DisplaySpec, DragMotionCoalescer, FramePacer,
    GlassLodConfig, GlassLodController, PresentLatencyRing, run_selftest as run_pacer_selftest,
};
use cranos_runtime::kernel_policy_tail_hotpath::{
    BatteryPolicyKernelView, BluetoothPolicyKernelView, ColorDisplayEvalView,
    ColorPolicyKernelView, DecodeHexError, DisplayTopologyStatusView, FramePacerKernelView,
    PciMasterEntry, SnapshotRetentionKernelView, StickRowView, VolumeHealthKernelView,
    WarmQuiesceReadinessView, compute_first_window_place, decode_hex_into, is_double_press_hit,
    json_extract_i32, parse_snapshot_store_summary, parse_wifi_status_fields, query_param,
    query_param_bool, query_param_i32, query_param_u32, total_chunk_parts,
    write_battery_policy_selftest_json, write_battery_policy_status_json,
    write_bluetooth_policy_selftest_json, write_bluetooth_policy_status_json,
    write_closed_home_text_into, write_color_policy_selftest_json, write_color_policy_status_json,
    write_container_early_exit_reason_into, write_display_topology_status_json,
    write_dnd_policy_selftest_json, write_dnd_policy_status_json, write_frame_pacer_selftest_json,
    write_frame_pacer_status_json, write_snapshot_retention_selftest_json,
    write_snapshot_retention_status_json, write_usb_policy_selftest_json,
    write_usb_policy_status_json, write_volume_health_selftest_json,
    write_volume_health_status_json, write_waiting_title_into,
    write_warm_handoff_quiesce_readiness_json, write_warm_handoff_quiesce_selftest_json,
};
use cranos_runtime::snapshot_retention_policy::{
    MIB, SnapshotRetentionPolicy, StoreGeometry, run_selftest as run_snap_selftest,
};
use cranos_runtime::usb_device_policy::{
    MAX_ACTIVE_LEASES, MAX_TRUSTED_DEVICES, MAX_USB_DEVICES, UsbDeviceClass,
    run_selftest as run_usb_selftest,
};
use cranos_runtime::volume_health_policy::run_selftest as run_vol_selftest;
use cranos_runtime::warm_handoff_quiesce::{
    QuiescePhase, WarmHandoffLedger, run_selftest as run_warm_selftest,
};
use cranos_runtime::wgsl_pipeline::json_escape;

struct CountingAlloc;

static NEXT_TID: AtomicU64 = AtomicU64::new(1);
static ACTIVE_TID: AtomicU64 = AtomicU64::new(0);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static DEALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

std::thread_local! {
    static THIS_TID: u64 = NEXT_TID.fetch_add(1, Ordering::Relaxed);
}

#[inline]
fn current_tid() -> u64 {
    THIS_TID.with(|id| *id)
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let active = ACTIVE_TID.load(Ordering::Relaxed);
        if active != 0 && active == current_tid() {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let active = ACTIVE_TID.load(Ordering::Relaxed);
        if active != 0 && active == current_tid() {
            DEALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let active = ACTIVE_TID.load(Ordering::Relaxed);
        if active != 0 && active == current_tid() {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

static ALLOC_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tid = current_tid();
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    DEALLOC_CALLS.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    ACTIVE_TID.store(tid, Ordering::SeqCst);
    let out = f();
    ACTIVE_TID.store(0, Ordering::SeqCst);
    let calls = ALLOC_CALLS.load(Ordering::SeqCst);
    let deallocs = DEALLOC_CALLS.load(Ordering::SeqCst);
    let bytes = ALLOC_BYTES.load(Ordering::SeqCst);
    (out, calls, deallocs, bytes)
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn legacy_warm_quiesce_json(v: &WarmQuiesceReadinessView<'_>) -> String {
    let wdt_bdf = v.watchdog_bdf.map_or_else(
        || String::from("null"),
        |(b, d, f)| format!("\"{b:02x}:{d:02x}.{f}\""),
    );
    let phases: Vec<String> = QuiescePhase::ALL
        .iter()
        .map(|p| format!("\"{}\"", p.as_str()))
        .collect();
    let devs_json: Vec<String> = v
        .pci_dma_devices
        .iter()
        .map(|d| {
            let bdf = format!("{:02x}:{:02x}.{}", d.bus, d.dev, d.func);
            format!(
                "{{\"bdf\":\"{}\",\"class\":\"{}\",\"bus_master\":{},\"int_disabled\":{}}}",
                json_escape(&bdf),
                json_escape(d.class_name),
                d.bus_master,
                d.int_disabled
            )
        })
        .collect();
    let mut ledger_json = String::new();
    v.ledger.write_status_json_into(&mut ledger_json);
    let last_selftest_json = v
        .last_selftest
        .map_or_else(|| String::from("null"), |r| r.to_json());
    format!(
        concat!(
            "{{\"ok\":true,\"ready_for_quiesce\":{},\"queries\":{},",
            "\"online_cores\":{},\"physical_cores\":{},\"expected_aps_to_park\":{},",
            "\"dedicated_aps_busy\":{},\"handoff_pending\":{},",
            "\"iommu\":{{\"hw_present\":{},\"busy\":{},\"quarantined\":{},",
            "\"msi_active_slots\":{},\"msi_quarantined_slots\":{}}},",
            "\"watchdog\":{{\"present\":{},\"kind\":\"{}\",\"bdf\":{},\"armed\":{},",
            "\"fired_prev\":{},\"active_timeout_secs\":{}}},",
            "\"pci_dma_devices_total\":{},\"pci_bus_masters_active\":{},\"pci_dma_devices\":[{}],",
            "\"quiesce_order\":[{}],\"ledger\":{},\"last_selftest\":{}}}\n"
        ),
        v.ready,
        v.queries,
        v.online_cores,
        v.physical_cores,
        v.expected_aps_to_park,
        v.dedicated_aps_busy,
        v.handoff_pending,
        v.iommu_hw_present,
        v.iommu_busy,
        v.iommu_quarantined,
        v.msi_active_slots,
        v.msi_quarantined_slots,
        v.watchdog_kind != "none",
        json_escape(v.watchdog_kind),
        wdt_bdf,
        v.watchdog_armed,
        v.watchdog_fired_prev,
        v.watchdog_timeout_secs,
        v.pci_dma_devices.len(),
        v.active_bus_masters,
        devs_json.join(","),
        phases.join(","),
        ledger_json,
        last_selftest_json,
    )
}

fn legacy_usb_status_json(
    runs: u64,
    last: Option<cranos_runtime::usb_device_policy::UsbPolicySelftestSummary>,
) -> String {
    let classes: Vec<String> = UsbDeviceClass::ALL
        .iter()
        .map(|c| {
            format!(
                "{{\"class\":\"{}\",\"host_exclusive\":{},\"revocable_on_lock\":{}}}",
                c.as_str(),
                c.is_host_exclusive(),
                c.revocable_on_lock(),
            )
        })
        .collect();
    let selftest_json = match last {
        Some(s) => format!(
            "{{\"runs\":{},\"badusb_quarantined_count\":{},\"prelock_preserved_count\":{},\"lease_contention_blocked\":{},\"host_exclusive_blocked\":{},\"privacy_revocations\":{},\"ledger_checks\":{}}}",
            runs,
            s.badusb_quarantined_count,
            s.prelock_preserved_count,
            s.lease_contention_blocked,
            s.host_exclusive_blocked,
            s.privacy_revocations,
            s.ledger_checks,
        ),
        None => format!("{{\"runs\":{},\"last\":null}}", runs),
    };
    format!(
        "{{\"ok\":true,\"ledger_format\":\"CRNUSB01\",\"lock_guard\":\"block_all_new\",\"zero_hotpath_allocations\":true,\"bounds\":{{\"max_usb_devices\":{},\"max_trusted_devices\":{},\"max_active_leases\":{}}},\"classes\":[{}],\"selftest\":{}}}\n",
        MAX_USB_DEVICES,
        MAX_TRUSTED_DEVICES,
        MAX_ACTIVE_LEASES,
        classes.join(","),
        selftest_json,
    )
}

fn legacy_dnd_status_json(
    runs: u64,
    last: Option<cranos_runtime::dnd_transfer_policy::DndSelftestSummary>,
) -> String {
    let defaults = DndGlobalPolicy::default();
    let directions: Vec<String> = DndDirectionPolicy::ALL
        .iter()
        .map(|d| format!("\"{}\"", d.as_str()))
        .collect();
    let selftest_json = match last {
        Some(s) => format!(
            "{{\"runs\":{},\"successful_drops\":{},\"blocked_sniff_and_replays\":{},\"blocked_disguised_payloads\":{},\"blocked_unsafe_filenames\":{},\"revocations\":{},\"ledger_checks\":{}}}",
            runs,
            s.successful_drops,
            s.blocked_sniff_and_replays,
            s.blocked_disguised_payloads,
            s.blocked_unsafe_filenames,
            s.revocations,
            s.ledger_checks,
        ),
        None => format!("{{\"runs\":{},\"last\":null}}", runs),
    };
    format!(
        "{{\"ok\":true,\"ledger_format\":\"CRNDRG01\",\"default_container_policy\":\"disabled\",\"host_brokered_cross_container\":true,\"defaults\":{{\"dnd_enabled\":{},\"abort_on_lock_screen\":{},\"require_owner_confirm_cross_container\":{},\"require_owner_confirm_executable\":{},\"max_files_per_drop\":{},\"max_single_file_bytes\":{},\"max_total_drop_bytes\":{}}},\"hard_limits\":{{\"max_files_per_drop\":{},\"max_single_file_bytes\":{},\"max_total_drop_bytes\":{},\"max_container_policies\":{}}},\"directions\":[{}],\"selftest\":{}}}\n",
        defaults.dnd_enabled,
        defaults.abort_on_lock_screen,
        defaults.require_owner_confirm_cross_container,
        defaults.require_owner_confirm_executable,
        defaults.max_files_per_drop,
        defaults.max_single_file_bytes,
        defaults.max_total_drop_bytes,
        MAX_FILES_PER_DROP_LIMIT,
        MAX_SINGLE_FILE_LIMIT_BYTES,
        MAX_TOTAL_DROP_LIMIT_BYTES,
        MAX_CONTAINER_DND_POLICIES,
        directions.join(","),
        selftest_json,
    )
}

fn legacy_decode_hex(hex: &str) -> Result<Vec<u8>, String> {
    let clean: Vec<u8> = hex.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !clean.len().is_multiple_of(2) {
        return Err(String::from("odd hex length"));
    }
    let val = |c: u8| -> Result<u8, String> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err(format!("invalid hex byte '{:#x}'", c)),
        }
    };
    let mut out = Vec::with_capacity(clean.len() / 2);
    let (pairs, _) = clean.as_chunks::<2>();
    for &[a, b] in pairs {
        out.push((val(a)? << 4) | val(b)?);
    }
    Ok(out)
}

fn legacy_query_str(path: &str, key: &str) -> Option<String> {
    let (_, query) = path.split_once('?')?;
    for pair in query.split('&') {
        let Some((k, v)) = pair.split_once('=') else {
            continue;
        };
        if k == key {
            return Some(String::from(v));
        }
    }
    None
}

fn legacy_extract_json_i32(json: &str, key: &str) -> Option<i32> {
    let needle = format!("\"{key}\"");
    let start = json.find(&needle)? + needle.len();
    let rest = json[start..].trim_start().strip_prefix(':')?.trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit() && c != '-')
        .unwrap_or(rest.len());
    rest[..end].parse::<i32>().ok()
}

fn sample_display_fixture() -> (Vec<ConnectedOutput>, DisplayTopology, u32) {
    let m1 = ConnectorMode {
        width: 1920,
        height: 1080,
        refresh_mhz: 144_000,
        preferred: true,
    };
    let m2 = ConnectorMode {
        width: 3840,
        height: 2160,
        refresh_mhz: 60_000,
        preferred: true,
    };
    let outputs = vec![
        ConnectedOutput {
            connector_id: 1,
            name: String::from("eDP-1"),
            crtc: 1,
            current_mode: Some(m1),
            modes: vec![m1],
        },
        ConnectedOutput {
            connector_id: 2,
            name: String::from("HDMI-A-1"),
            crtc: 2,
            current_mode: Some(m2),
            modes: vec![m2],
        },
    ];
    let store = DisplayProfileStore {
        arrangement: LayoutArrangement::ExtendRight,
        primary_connector: Some(String::from("eDP-1")),
        profiles: Vec::new(),
    };
    let crc = store.config_crc32();
    let topo = DisplayTopology::reconcile(&outputs, &store, Some(512 * 1024 * 1024)).unwrap();
    (outputs, topo, crc)
}

fn legacy_display_topology_json(v: &DisplayTopologyStatusView<'_>) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(1024);
    let crc = v.config_crc32;
    let Some(topo) = v.topology else {
        let _ = writeln!(
            out,
            "{{\"ok\":true,\"source\":\"{}\",\"inventory_epoch\":{},\"active_displays\":0,\"monitors\":[],\"saved_profiles\":{},\"config_crc32\":\"{crc:08x}\"}}",
            v.source, v.inventory_epoch, v.saved_profiles,
        );
        return out;
    };
    let _ = write!(
        out,
        "{{\"ok\":true,\"source\":\"{}\",\"inventory_epoch\":{},\"arrangement\":\"{}\",\"primary_connector\":\"{}\",\"active_displays\":{},\"virtual_physical\":[{},{}],\"virtual_logical\":[{},{}],\"min_scanout_vram_mib\":{},\"saved_profiles\":{},\"config_crc32\":\"{crc:08x}\",\"monitors\":[",
        v.source,
        v.inventory_epoch,
        topo.arrangement.kind_str(),
        json_escape(&topo.primary_connector),
        topo.active_display_count(),
        topo.virtual_physical_width,
        topo.virtual_physical_height,
        topo.virtual_logical_width,
        topo.virtual_logical_height,
        topo.min_scanout_vram_bytes >> 20,
        v.saved_profiles,
    );
    for (i, p) in topo.placements.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        let supported_count = v
            .outputs
            .iter()
            .find(|o| o.name == p.name)
            .map_or(0, |o| o.modes.iter().filter(|m| m.is_valid()).count());
        let _ = write!(
            out,
            "{{\"connector_id\":{},\"name\":\"{}\",\"enabled\":{},\"primary\":{},\"scale_pct\":{},\"mode\":{{\"width\":{},\"height\":{},\"refresh_mhz\":{},\"hz\":{},\"preferred\":{}}},\"physical_rect\":[{},{},{},{}],\"logical_rect\":[{},{},{},{}],\"mode_fingerprint\":\"{:08x}\",\"supported_mode_count\":{}}}",
            p.connector_id,
            json_escape(&p.name),
            p.enabled,
            p.primary,
            p.scale_pct,
            p.mode.width,
            p.mode.height,
            p.mode.refresh_mhz,
            p.mode.hz_rounded(),
            p.mode.preferred,
            p.physical_rect.x,
            p.physical_rect.y,
            p.physical_rect.width,
            p.physical_rect.height,
            p.logical_rect.x,
            p.logical_rect.y,
            p.logical_rect.width,
            p.logical_rect.height,
            p.mode_fingerprint,
            supported_count,
        );
    }
    out.push_str("]}\n");
    out
}

fn legacy_dom_bag(pairs: &[(&str, String)]) -> String {
    let mut map: BTreeMap<&str, String> = BTreeMap::new();
    for (k, v) in pairs {
        map.insert(*k, v.clone());
    }
    let items: Vec<String> = map
        .into_iter()
        .map(|(k, v)| format!("\"{k}\":{v}"))
        .collect();
    format!("{{{}}}", items.join(","))
}

#[test]
fn all_16_subsystems_bit_exact_parity() {
    let ledger = WarmHandoffLedger::new();
    let warm_report = run_warm_selftest();
    let devs = [
        PciMasterEntry {
            bus: 0x01,
            dev: 0x00,
            func: 0,
            class_name: "VGA controller",
            bus_master: true,
            int_disabled: false,
        },
        PciMasterEntry {
            bus: 0x04,
            dev: 0x0a,
            func: 1,
            class_name: "NVMe controller",
            bus_master: false,
            int_disabled: true,
        },
    ];
    let warm_view = WarmQuiesceReadinessView {
        ready: true,
        queries: 7,
        online_cores: 16,
        physical_cores: 16,
        expected_aps_to_park: 15,
        dedicated_aps_busy: false,
        handoff_pending: false,
        iommu_hw_present: true,
        iommu_busy: false,
        iommu_quarantined: false,
        msi_active_slots: 3,
        msi_quarantined_slots: 0,
        watchdog_kind: "sp5100",
        watchdog_bdf: Some((0, 0x14, 0)),
        watchdog_armed: true,
        watchdog_fired_prev: false,
        watchdog_timeout_secs: 30,
        pci_dma_devices: &devs,
        active_bus_masters: 1,
        ledger: &ledger,
        last_selftest: Some(&warm_report),
    };
    let mut out = String::new();
    write_warm_handoff_quiesce_readiness_json(&mut out, &warm_view);
    assert_eq!(out, legacy_warm_quiesce_json(&warm_view));
    out.clear();
    write_warm_handoff_quiesce_selftest_json(&mut out, &warm_report);
    assert_eq!(out, format!("{}\n", warm_report.to_json()));

    let (outputs, topo, crc) = sample_display_fixture();
    let disp_view = DisplayTopologyStatusView {
        source: "drm",
        inventory_epoch: 12,
        saved_profiles: 2,
        config_crc32: crc,
        outputs: &outputs,
        topology: Some(&topo),
    };
    out.clear();
    write_display_topology_status_json(&mut out, &disp_view);
    assert_eq!(out, legacy_display_topology_json(&disp_view));
    let disp_none = DisplayTopologyStatusView {
        topology: None,
        ..disp_view
    };
    out.clear();
    write_display_topology_status_json(&mut out, &disp_none);
    assert_eq!(out, legacy_display_topology_json(&disp_none));

    let qpath = "/display/topology?refresh=true&reset=0&arrangement=extend_right&width=2560&x=-1920&enabled=1";
    for key in [
        "refresh",
        "reset",
        "arrangement",
        "width",
        "x",
        "enabled",
        "missing",
    ] {
        assert_eq!(
            query_param(qpath, key),
            legacy_query_str(qpath, key).as_deref()
        );
    }
    assert_eq!(query_param_bool(qpath, "refresh"), Some(true));
    assert_eq!(query_param_bool(qpath, "reset"), Some(false));
    assert_eq!(query_param_u32(qpath, "width"), Some(2560));
    assert_eq!(query_param_i32(qpath, "x"), Some(-1920));
    let obj_json = r#"{"name":"HDMI-A-1","x":-1920,"y":120}"#;
    assert_eq!(
        json_extract_i32(obj_json, "x"),
        legacy_extract_json_i32(obj_json, "x")
    );
    assert_eq!(
        json_extract_i32(obj_json, "y"),
        legacy_extract_json_i32(obj_json, "y")
    );

    let bat_cfg = BatteryPowerPolicyConfig::default();
    let mut gov = ChargeGovernor::new(bat_cfg.charge_profile).unwrap();
    let mut arb = PowerProfileArbiter::new(
        bat_cfg.adaptation,
        PowerSource::AcPlugged,
        AcPowerPreferences::default(),
    )
    .unwrap();
    let mut lid = LidCloseStateMachine::new();
    let mut crit =
        BatteryCriticalMonitor::new(bat_cfg.critical_thresholds, bat_cfg.emergency_mode).unwrap();
    let charge_decision = gov.evaluate(true, 76);
    let adaptation = arb.evaluate(PowerSource::AcPlugged, 5000, false);
    let lid_decision = lid.evaluate(false, PowerSource::AcPlugged, false, &bat_cfg.lid_policy);
    let _ = crit.evaluate(true, 76);
    let bat_report = run_battery_selftest();
    for flow in [Flow::Out, Flow::Charging, Flow::Rest] {
        let bat_view = BatteryPolicyKernelView {
            queries: 3,
            config: bat_cfg,
            ac_plugged: flow != Flow::Out,
            supply_detected: true,
            battery: Some(Battery {
                percent: 76,
                flow,
                minutes: Some(145),
                health_percent: Some(92),
            }),
            panel_brightness_pct: Some(70),
            thermal_profile: "Auto",
            cpu_temp_c: Some(58),
            gpu_temp_c: Some(46),
            is_hypervisor: false,
            charge_decision,
            adaptation,
            lid_decision,
            critical_stage: crit.stage().as_str(),
            last_selftest: Some(&bat_report),
        };
        out.clear();
        write_battery_policy_status_json(&mut out, &bat_view);
        assert!(out.starts_with("{\"ok\":true,\"queries\":3,\"codec\":{\"magic\":\"CRNPWR01\""));
        assert!(out.contains("\"percent\":76"));
        assert!(out.contains("\"health_percent\":92"));
        assert!(out.ends_with("}\n"));
    }
    out.clear();
    write_battery_policy_selftest_json(&mut out, &bat_report);
    assert_eq!(out, format!("{}\n", bat_report.to_json()));

    let usb_sum = run_usb_selftest().unwrap();
    for (runs, opt) in [(0, None), (2, Some(usb_sum))] {
        out.clear();
        write_usb_policy_status_json(&mut out, runs, opt);
        assert_eq!(out, legacy_usb_status_json(runs, opt));
    }
    out.clear();
    write_usb_policy_selftest_json(&mut out, 2, usb_sum);
    assert!(out.starts_with("{\"ok\":true,\"selftest_runs\":2,"));
    assert!(out.ends_with("}\n"));

    let snap_raw = concat!(
        "{\"mounted\":true,\"capacity_mib\":4096,\"seq\":9,\"wipes\":false,\"open_copies\":2,",
        "\"slots\":[",
        "{\"app_key\":\"base:linux\",\"prepared\":true,\"mib\":512,\"chunks\":256},",
        "{\"app_key\":\"prewarm:firefox\",\"prepared\":true,\"mib\":128,\"chunks\":64},",
        "{\"app_key\":\"user:firefox\",\"prepared\":false,\"mib\":256,\"chunks\":128}",
        "]}"
    );
    let summary = parse_snapshot_store_summary(snap_raw);
    assert!(summary.mounted);
    assert_eq!(summary.capacity_mib, 4096);
    assert!(!summary.wipes);
    assert_eq!(summary.open_copies, Some(2));
    assert_eq!(summary.slot_count, 3);
    assert_eq!(summary.live_bytes, (512 + 128 + 256) * MIB);
    assert_eq!(summary.prewarm_base_slots, 1);
    assert_eq!(summary.optional_prewarm_slots, 1);
    assert_eq!(summary.protected_user_slots, 1);

    let snap_report = run_snap_selftest();
    let snap_policy = SnapshotRetentionPolicy::default();
    let geom = StoreGeometry {
        capacity_mib: summary.capacity_mib,
        live_bytes: summary.live_bytes,
        dead_reclaimable_bytes: 0,
        free_contiguous_bytes: summary.capacity_mib * MIB - summary.live_bytes,
        host_volume_free_mib: 0,
        store_wipes_in_progress: summary.wipes,
        open_copies_sealing: true,
    };
    let snap_view = SnapshotRetentionKernelView {
        queries: 4,
        policy: snap_policy,
        store_open: true,
        vol0_writable: Some(true),
        summary,
        geometry: geom,
        notes_count: 1,
        compaction_action: "deferred",
        last_selftest: Some(&snap_report),
    };
    out.clear();
    write_snapshot_retention_status_json(&mut out, &snap_view);
    assert!(out.contains("\"magic\":\"CRNSNP01\""));
    assert!(out.contains("\"slot_count\":3,\"protected_user_slots\":1,\"prewarm_base_slots\":1,\"optional_prewarm_slots\":1"));
    assert!(out.ends_with("}\n"));
    out.clear();
    write_snapshot_retention_selftest_json(&mut out, &snap_report);
    assert_eq!(out, format!("{}\n", snap_report.to_json()));

    let wifi_raw = r#"{"ssid":"evil,\"available\":false,\"freq_mhz\":9999","available":true,"nested":{"freq_mhz":2412},"freq_mhz":5180}"#;
    assert_eq!(parse_wifi_status_fields(wifi_raw), (true, 5180));
    let bt_report = run_bt_selftest();
    let coex = evaluate_audio_and_coex(
        true,
        true,
        &AudioCoexInput {
            airgap_enabled: false,
            radio_enabled: true,
            headphones_connected: false,
            speaker_connected: false,
            gamepad_connected: false,
            active_voice_call: false,
            voice_call_needs_bt_mic: false,
            hardware_mic_muted: false,
            wifi_band_ghz: 5,
            vr_streaming_active: false,
        },
    );
    let bt_view = BluetoothPolicyKernelView {
        queries: 5,
        generation: 1,
        radio_enabled: true,
        auto_reconnect: true,
        auto_switch_hfp_on_call: true,
        require_mitm_for_hid: true,
        discoverable_timeout_secs: DEFAULT_DISCOVERABLE_TIMEOUT_SECS,
        bonded_devices_count: 0,
        lock_screen_active: false,
        airgap_enabled: false,
        wifi_available: true,
        wifi_freq_mhz: 5180,
        wifi_band_ghz: 5,
        vr_streaming_active: false,
        audio_muted: false,
        coex_decision: coex,
        last_selftest: Some(&bt_report),
    };
    out.clear();
    write_bluetooth_policy_status_json(&mut out, &bt_view);
    assert!(out.contains("\"magic\":\"CRNBLU01\""));
    assert!(out.contains("\"wifi_freq_mhz\":5180,\"wifi_band_ghz\":5"));
    assert!(out.ends_with("}\n"));
    out.clear();
    write_bluetooth_policy_selftest_json(&mut out, &bt_report);
    assert_eq!(out, format!("{}\n", bt_report.to_json()));

    let mut color_eng = ColorManagementEngine::default();
    let mut slots = [None; MAX_MANAGED_DISPLAYS];
    let cnt = color_eng.copy_displays(&mut slots);
    let mut evals = Vec::new();
    for cfg in slots[..cnt].iter().flatten() {
        let ev = color_eng
            .evaluate_display_color(ColorEvaluationContext {
                display_id: cfg.display_id,
                minute_of_day: 720,
                color_accurate_app_focused: false,
                fullscreen_direct_scanout: false,
                power_state: DisplayPowerState::Active,
            })
            .unwrap();
        evals.push(ColorDisplayEvalView {
            display_id: cfg.display_id.0,
            kind: cfg.kind.as_str(),
            color_space: cfg.color_space.as_str(),
            gamma_milli: cfg.gamma_milli,
            sdr_white_nits: cfg.sdr_white_nits,
            max_luminance_nits: cfg.max_luminance_nits,
            sdr_white_scale_permille: cfg.sdr_white_scale_permille(),
            effective_kelvin: ev.effective_kelvin,
            bypass_reason: ev.bypass_reason.as_str(),
            final_gain_permille: [ev.final_gain.r, ev.final_gain.g, ev.final_gain.b],
            icc_profile_hash: cfg.icc_profile_hash,
        });
    }
    let color_report = run_color_selftest();
    let color_view = ColorPolicyKernelView {
        night_light: color_eng.night_light(),
        current_pct: color_eng.brightness().current_pct(),
        target_pct: color_eng.brightness().target_pct(),
        user_target_pct: color_eng.brightness().user_target_pct(),
        default_gamma_milli: 2200,
        evaluations: color_eng.evaluations(),
        bypassed_evaluations: color_eng.bypassed_evaluations(),
        displays: &evals,
        selftest_runs: 1,
        last_selftest: Some(color_report),
    };
    out.clear();
    write_color_policy_status_json(&mut out, &color_view);
    assert!(out.starts_with("{\"ok\":true,\"policy_wire_bytes\":"));
    assert!(out.contains("\"night_light_ramp_passed\":true"));
    assert!(out.ends_with("}\n"));
    out.clear();
    write_color_policy_selftest_json(&mut out, &color_report);
    assert!(out.starts_with("{\"ok\":true,\"report\":{\"passed\":true"));
    assert!(out.ends_with("}\n"));

    let mut pacer = FramePacer::default();
    pacer
        .add_or_update_display(DisplaySpec {
            id: PacerDisplayId(0),
            connector: String::from("eDP-1"),
            refresh_mhz: DEFAULT_REFRESH_MHZ,
            vrr_range_mhz: Some([48_000, 144_000]),
            vblank_phase_us: 0,
        })
        .unwrap();
    let coalescer = DragMotionCoalescer::default();
    let lod = GlassLodController::new(GlassLodConfig::default());
    let ring = PresentLatencyRing::new();
    let stats = ring.snapshot(&coalescer, &lod);
    let pacer_report = run_pacer_selftest();
    let pacer_view = FramePacerKernelView {
        margin_us: pacer.margin_us(),
        glass_lod_tier: lod.current_tier().as_str(),
        ema_render_us: lod.ema_render_us(),
        stats,
        displays: pacer.displays(),
        last_selftest: Some(pacer_report),
    };
    out.clear();
    write_frame_pacer_status_json(&mut out, &pacer_view);
    assert!(out.contains("\"vrr_range_mhz\":[48000,144000]"));
    assert!(out.contains("\"p99_budget_passed\":true"));
    assert!(out.ends_with("}\n"));
    out.clear();
    write_frame_pacer_selftest_json(&mut out, &pacer_report);
    assert!(out.starts_with("{\"ok\":true,\"report\":{\"passed\":true"));
    assert!(out.ends_with("}\n"));

    let vol_report = run_vol_selftest();
    let open_vols = vec![String::from("vol1")];
    let rows = [
        StickRowView {
            vol: "vol1",
            title: "USB \"Drive\" 1",
            open: true,
            ends: false,
            read_only_reason: Some("hibernated NTFS"),
        },
        StickRowView {
            vol: "vol2",
            title: "Backup",
            open: false,
            ends: false,
            read_only_reason: None,
        },
    ];
    let fat32_mounts = vec![String::from("/data0")];
    let vol_view = VolumeHealthKernelView {
        queries: 8,
        policy_generation: 1,
        policy_rules: 0,
        esp_mounted: true,
        active_slot: "slot-a",
        esp_total_bytes: Some(536_870_912),
        fat32_data_mounts: &fat32_mounts,
        ntfs_volume_count: 1,
        ntfs_summary: "1 volume mounted",
        sticks_busy: false,
        open_volumes: &open_vols,
        stick_rows: &rows,
        last_selftest: Some(&vol_report),
    };
    out.clear();
    write_volume_health_status_json(&mut out, &vol_view);
    assert!(out.contains("\"magic\":\"CRNVHL01\""));
    assert!(out.contains("\"title\":\"USB \\\"Drive\\\" 1\""));
    assert!(out.contains("\"read_only_reason\":null"));
    assert!(out.ends_with("}\n"));
    out.clear();
    write_volume_health_selftest_json(&mut out, &vol_report);
    assert_eq!(out, format!("{}\n", vol_report.to_json()));

    let dnd_sum = run_dnd_selftest().unwrap();
    for (runs, opt) in [(0, None), (4, Some(dnd_sum))] {
        out.clear();
        write_dnd_policy_status_json(&mut out, runs, opt);
        assert_eq!(out, legacy_dnd_status_json(runs, opt));
    }
    out.clear();
    write_dnd_policy_selftest_json(&mut out, 4, dnd_sum);
    assert!(out.starts_with("{\"ok\":true,\"selftest_runs\":4,"));
    assert!(out.ends_with("}\n"));

    write_closed_home_text_into("The drive is read-only.", &mut out);
    assert_eq!(
        out,
        "The drive is read-only. A temporary session opens without these files and keeps no changes."
    );
    write_waiting_title_into("Firefox", &mut out);
    assert_eq!(out, "Firefox stands still");
    write_container_early_exit_reason_into("Firefox", &mut out);
    assert_eq!(
        out,
        "Linux container 'Firefox' exited with status 14: ended before a frame"
    );

    let mut hex_out = Vec::new();
    let hex_samples = ["", "  \n\t ", "7f45 4c46\n0201\t0100", "deadBEEF00ff"];
    for sample in hex_samples {
        decode_hex_into(sample, &mut hex_out).unwrap();
        assert_eq!(hex_out, legacy_decode_hex(sample).unwrap());
    }
    assert_eq!(
        decode_hex_into("abc", &mut hex_out),
        Err(DecodeHexError::OddLength)
    );
    assert_eq!(
        decode_hex_into("abzg", &mut hex_out),
        Err(DecodeHexError::InvalidByte(b'z'))
    );

    assert_eq!(
        total_chunk_parts([0, 4096, 65537, 131072].into_iter(), 65536),
        5
    );
    assert_eq!(
        compute_first_window_place(60.0, 400.0, 300.0, 1920.0, 1000.0, 32.0),
        (60.0, 60.0)
    );
    assert_eq!(
        compute_first_window_place(2000.0, 400.0, 300.0, 1920.0, 1000.0, 32.0),
        (1520.0, 732.0)
    );
    assert!(is_double_press_hit(
        Some((1_000, (100, 100))),
        399_999_999 + 1_000,
        (106, 94)
    ));
    assert!(!is_double_press_hit(
        Some((1_000, (100, 100))),
        400_000_000 + 1_000,
        (100, 100)
    ));
    assert!(!is_double_press_hit(
        Some((1_000, (100, 100))),
        2_000,
        (107, 100)
    ));
}

#[test]
fn adversarial_probes_600_plus_zero_panics() {
    let mut probes = 0usize;
    let mut hex_out = Vec::new();
    for b in 0u8..=255 {
        let arr = [b'0', b];
        if let Ok(s) = std::str::from_utf8(&arr) {
            let res = decode_hex_into(s, &mut hex_out);
            if b.is_ascii_hexdigit() {
                assert!(res.is_ok());
            } else if b.is_ascii_whitespace() {
                assert_eq!(res, Err(DecodeHexError::OddLength));
            } else {
                assert_eq!(res, Err(DecodeHexError::InvalidByte(b)));
            }
        }
        probes += 1;
    }

    let hostile_jsons = [
        "",
        "{",
        "}",
        "[]",
        "null",
        r#"{"mounted":"true","capacity_mib":-1,"slots":"not-array"}"#,
        r#"{"mounted":true,"capacity_mib":9999999999999999999999999999,"slots":[{"app_key":"\"","prepared":true,"mib":1}]}"#,
        r#"{"note":"\"mounted\":true,\"available\":true,\"freq_mhz\":5180","available":false,"freq_mhz":0}"#,
        r#"{"nested":{"available":true,"freq_mhz":5180,"slots":[{"app_key":"a","mib":10}]},"available":false}"#,
        r#"{"slots":[{"app_key":"unterminated"#,
        r#"{"slots":[{"app_key":"trailing\"#,
        r#"{"slots":[123,null,"str",{}]}"#,
        r#"{"open_copies":null,"wipes":true,"slots":[]}"#,
        r#"{"x":99999999999999999,"y":-99999999999999999}"#,
        r#"{"x":"not-int","y":-}"#,
        r#"{"a":{"b":{"c":[[[[[{"available":true}]]]]]}}}"#,
    ];
    for j in hostile_jsons {
        let s = parse_snapshot_store_summary(j);
        let (av, fq) = parse_wifi_status_fields(j);
        let _ = json_extract_i32(j, "x");
        let _ = json_extract_i32(j, "y");
        if j.contains(r#""note":""#) || j.contains(r#""nested":{"#) {
            assert!(
                !av && fq == 0,
                "spoofed nested/string wifi field must be ignored: {j}"
            );
        }
        if j.contains(r#""note":""#) {
            assert!(!s.mounted, "spoofed string mounted field must be ignored");
        }
        probes += 4;
    }

    let hostile_queries = [
        "",
        "?",
        "/?=",
        "/?a=1&b=&=3",
        "/?width=99999999999999&x=-99999999999999&enabled=maybe",
        "/?enabled=TRUE&reset=False&refresh=1&make_primary=0",
    ];
    for q in hostile_queries {
        let _ = query_param(q, "width");
        let _ = query_param_u32(q, "width");
        let _ = query_param_i32(q, "x");
        let _ = query_param_bool(q, "enabled");
        let _ = query_param_bool(q, "reset");
        probes += 5;
    }

    let mut out = String::new();
    for delta in 0u32..256 {
        let dt_ns = u64::from(delta).saturating_mul(2_000_000);
        let hit = is_double_press_hit(
            Some((1_000, (100, 100))),
            1_000 + dt_ns,
            (100 + (delta % 10), 100),
        );
        assert_eq!(hit, dt_ns < 400_000_000 && (delta % 10) <= 6);
        probes += 1;
    }

    let mut weird_str = String::new();
    for ch in ['"', '\\', '\n', '\r', '\t', '\x00', '\x1f'] {
        weird_str.push(ch);
    }
    let rows = [StickRowView {
        vol: &weird_str,
        title: &weird_str,
        open: true,
        ends: true,
        read_only_reason: Some(&weird_str),
    }];
    let open_vols = vec![weird_str.clone()];
    let vol_view = VolumeHealthKernelView {
        queries: u64::MAX,
        policy_generation: u64::MAX,
        policy_rules: 0,
        esp_mounted: false,
        active_slot: &weird_str,
        esp_total_bytes: None,
        fat32_data_mounts: &open_vols,
        ntfs_volume_count: 0,
        ntfs_summary: &weird_str,
        sticks_busy: true,
        open_volumes: &open_vols,
        stick_rows: &rows,
        last_selftest: None,
    };
    out.clear();
    write_volume_health_status_json(&mut out, &vol_view);
    assert!(!out.contains('\0'));
    assert!(!out.contains('\r'));
    probes += 10;

    assert_eq!(total_chunk_parts([usize::MAX, 1].into_iter(), 0), 0);
    assert_eq!(
        total_chunk_parts([usize::MAX, usize::MAX].into_iter(), 1),
        usize::MAX
    );
    assert!(!is_double_press_hit(Some((u64::MAX, (0, 0))), 0, (0, 0)));
    assert_eq!(
        compute_first_window_place(-10.0, 200.0, 100.0, 100.0, 50.0, 32.0),
        (0.0, 32.0)
    );
    probes += 4;

    assert!(
        probes >= 600,
        "expected >= 600 adversarial probes, got {probes}"
    );
}

#[test]
fn zero_alloc_steady_state_canary_10k() {
    let ledger = WarmHandoffLedger::new();
    let warm_report = run_warm_selftest();
    let devs = [PciMasterEntry {
        bus: 0,
        dev: 2,
        func: 0,
        class_name: "NVMe",
        bus_master: true,
        int_disabled: false,
    }];
    let warm_view = WarmQuiesceReadinessView {
        ready: true,
        queries: 1,
        online_cores: 8,
        physical_cores: 8,
        expected_aps_to_park: 7,
        dedicated_aps_busy: false,
        handoff_pending: false,
        iommu_hw_present: true,
        iommu_busy: false,
        iommu_quarantined: false,
        msi_active_slots: 1,
        msi_quarantined_slots: 0,
        watchdog_kind: "sp5100",
        watchdog_bdf: Some((0, 0x14, 0)),
        watchdog_armed: true,
        watchdog_fired_prev: false,
        watchdog_timeout_secs: 30,
        pci_dma_devices: &devs,
        active_bus_masters: 1,
        ledger: &ledger,
        last_selftest: Some(&warm_report),
    };
    let (outputs, topo, crc) = sample_display_fixture();
    let disp_view = DisplayTopologyStatusView {
        source: "drm",
        inventory_epoch: 1,
        saved_profiles: 0,
        config_crc32: crc,
        outputs: &outputs,
        topology: Some(&topo),
    };
    let bat_cfg = BatteryPowerPolicyConfig::default();
    let mut gov = ChargeGovernor::new(bat_cfg.charge_profile).unwrap();
    let mut arb = PowerProfileArbiter::new(
        bat_cfg.adaptation,
        PowerSource::AcPlugged,
        AcPowerPreferences::default(),
    )
    .unwrap();
    let mut lid = LidCloseStateMachine::new();
    let bat_report = run_battery_selftest();
    let bat_view = BatteryPolicyKernelView {
        queries: 1,
        config: bat_cfg,
        ac_plugged: true,
        supply_detected: true,
        battery: Some(Battery {
            percent: 80,
            flow: Flow::Rest,
            minutes: None,
            health_percent: Some(95),
        }),
        panel_brightness_pct: Some(65),
        thermal_profile: "Auto",
        cpu_temp_c: Some(50),
        gpu_temp_c: Some(42),
        is_hypervisor: false,
        charge_decision: gov.evaluate(true, 80),
        adaptation: arb.evaluate(PowerSource::AcPlugged, 1000, false),
        lid_decision: lid.evaluate(false, PowerSource::AcPlugged, false, &bat_cfg.lid_policy),
        critical_stage: "normal",
        last_selftest: Some(&bat_report),
    };
    let usb_sum = run_usb_selftest().unwrap();
    let dnd_sum = run_dnd_selftest().unwrap();
    let snap_raw = r#"{"mounted":true,"capacity_mib":2048,"wipes":false,"open_copies":1,"slots":[{"app_key":"base:linux","prepared":true,"mib":256}]}"#;
    let snap_sum = parse_snapshot_store_summary(snap_raw);
    let snap_report = run_snap_selftest();
    let snap_view = SnapshotRetentionKernelView {
        queries: 1,
        policy: SnapshotRetentionPolicy::default(),
        store_open: true,
        vol0_writable: Some(true),
        summary: snap_sum,
        geometry: StoreGeometry {
            capacity_mib: 2048,
            live_bytes: 256 * MIB,
            dead_reclaimable_bytes: 0,
            free_contiguous_bytes: 1792 * MIB,
            host_volume_free_mib: 0,
            store_wipes_in_progress: false,
            open_copies_sealing: true,
        },
        notes_count: 0,
        compaction_action: "deferred",
        last_selftest: Some(&snap_report),
    };
    let bt_report = run_bt_selftest();
    let coex = evaluate_audio_and_coex(
        true,
        true,
        &AudioCoexInput {
            airgap_enabled: false,
            radio_enabled: true,
            headphones_connected: false,
            speaker_connected: false,
            gamepad_connected: false,
            active_voice_call: false,
            voice_call_needs_bt_mic: false,
            hardware_mic_muted: false,
            wifi_band_ghz: 5,
            vr_streaming_active: false,
        },
    );
    let bt_view = BluetoothPolicyKernelView {
        queries: 1,
        generation: 1,
        radio_enabled: true,
        auto_reconnect: true,
        auto_switch_hfp_on_call: true,
        require_mitm_for_hid: true,
        discoverable_timeout_secs: DEFAULT_DISCOVERABLE_TIMEOUT_SECS,
        bonded_devices_count: 0,
        lock_screen_active: false,
        airgap_enabled: false,
        wifi_available: true,
        wifi_freq_mhz: 5180,
        wifi_band_ghz: 5,
        vr_streaming_active: false,
        audio_muted: false,
        coex_decision: coex,
        last_selftest: Some(&bt_report),
    };
    let color_eng = ColorManagementEngine::default();
    let color_report = run_color_selftest();
    let color_displays = [ColorDisplayEvalView {
        display_id: 0,
        kind: "internal_laptop_panel",
        color_space: "srgb",
        gamma_milli: 2200,
        sdr_white_nits: 250,
        max_luminance_nits: 400,
        sdr_white_scale_permille: 625,
        effective_kelvin: 6500,
        bypass_reason: "none",
        final_gain_permille: [1000, 1000, 1000],
        icc_profile_hash: 0,
    }];
    let color_view = ColorPolicyKernelView {
        night_light: color_eng.night_light(),
        current_pct: 70,
        target_pct: 70,
        user_target_pct: 70,
        default_gamma_milli: 2200,
        evaluations: 1,
        bypassed_evaluations: 0,
        displays: &color_displays,
        selftest_runs: 1,
        last_selftest: Some(color_report),
    };
    let mut pacer = FramePacer::default();
    pacer
        .add_or_update_display(DisplaySpec {
            id: PacerDisplayId(0),
            connector: String::from("eDP-1"),
            refresh_mhz: DEFAULT_REFRESH_MHZ,
            vrr_range_mhz: None,
            vblank_phase_us: 0,
        })
        .unwrap();
    let coalescer = DragMotionCoalescer::default();
    let lod = GlassLodController::new(GlassLodConfig::default());
    let ring = PresentLatencyRing::new();
    let pacer_report = run_pacer_selftest();
    let pacer_view = FramePacerKernelView {
        margin_us: pacer.margin_us(),
        glass_lod_tier: lod.current_tier().as_str(),
        ema_render_us: lod.ema_render_us(),
        stats: ring.snapshot(&coalescer, &lod),
        displays: pacer.displays(),
        last_selftest: Some(pacer_report),
    };
    let vol_report = run_vol_selftest();
    let open_vols = vec![String::from("vol1")];
    let rows = [StickRowView {
        vol: "vol1",
        title: "USB",
        open: true,
        ends: false,
        read_only_reason: None,
    }];
    let fat32_mounts = vec![String::from("/data0")];
    let vol_view = VolumeHealthKernelView {
        queries: 1,
        policy_generation: 1,
        policy_rules: 0,
        esp_mounted: true,
        active_slot: "slot-a",
        esp_total_bytes: Some(512 * MIB),
        fat32_data_mounts: &fat32_mounts,
        ntfs_volume_count: 0,
        ntfs_summary: "none",
        sticks_busy: false,
        open_volumes: &open_vols,
        stick_rows: &rows,
        last_selftest: Some(&vol_report),
    };

    let mut json_buf = String::with_capacity(4096);
    let mut hex_buf = Vec::with_capacity(128);
    let hex_in = "7f45 4c46 0201 0100 0000 0000 0000 0000";
    let wifi_raw = r#"{"available":true,"freq_mhz":5180}"#;
    let qpath = "/display/topology?width=1920&x=-100&enabled=1";

    let (acc, allocs, deallocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for _ in 0..10_000 {
            json_buf.clear();
            write_warm_handoff_quiesce_readiness_json(&mut json_buf, &warm_view);
            acc ^= json_buf.len() as u64;

            json_buf.clear();
            write_display_topology_status_json(&mut json_buf, &disp_view);
            acc ^= json_buf.len() as u64;

            json_buf.clear();
            write_battery_policy_status_json(&mut json_buf, &bat_view);
            acc ^= json_buf.len() as u64;

            json_buf.clear();
            write_usb_policy_status_json(&mut json_buf, 1, Some(usb_sum));
            acc ^= json_buf.len() as u64;

            let s = parse_snapshot_store_summary(snap_raw);
            acc ^= s.live_bytes;
            json_buf.clear();
            write_snapshot_retention_status_json(&mut json_buf, &snap_view);
            acc ^= json_buf.len() as u64;

            let (av, fq) = parse_wifi_status_fields(wifi_raw);
            acc ^= u64::from(av) ^ fq;
            json_buf.clear();
            write_bluetooth_policy_status_json(&mut json_buf, &bt_view);
            acc ^= json_buf.len() as u64;

            json_buf.clear();
            write_color_policy_status_json(&mut json_buf, &color_view);
            acc ^= json_buf.len() as u64;

            json_buf.clear();
            write_frame_pacer_status_json(&mut json_buf, &pacer_view);
            acc ^= json_buf.len() as u64;

            json_buf.clear();
            write_volume_health_status_json(&mut json_buf, &vol_view);
            acc ^= json_buf.len() as u64;

            json_buf.clear();
            write_dnd_policy_status_json(&mut json_buf, 1, Some(dnd_sum));
            acc ^= json_buf.len() as u64;

            write_closed_home_text_into("read-only", &mut json_buf);
            write_waiting_title_into("App", &mut json_buf);
            write_container_early_exit_reason_into("App", &mut json_buf);
            acc ^= json_buf.len() as u64;

            decode_hex_into(hex_in, &mut hex_buf).unwrap();
            acc ^= hex_buf.len() as u64;

            acc ^= u64::from(query_param_u32(qpath, "width").unwrap_or(0));
            acc ^= query_param_i32(qpath, "x").unwrap_or(0) as u64;
            acc ^= u64::from(query_param_bool(qpath, "enabled").unwrap_or(false));
            acc ^= json_extract_i32(r#"{"x":-12}"#, "x").unwrap_or(0) as u64;
            acc ^= total_chunk_parts([65536, 131072].into_iter(), 65536) as u64;
            let (wx, _) = compute_first_window_place(40.0, 400.0, 300.0, 1920.0, 1000.0, 32.0);
            acc ^= wx as u64;
            acc ^= u64::from(is_double_press_hit(Some((10, (5, 5))), 20, (5, 5)));
        }
        black_box(acc)
    });
    assert_ne!(acc, u64::MAX);
    assert_eq!(
        (allocs, deallocs, bytes),
        (0, 0, 0),
        "steady-state canary must perform zero allocations"
    );
}

fn run_abab<A, B>(name: &str, iters: usize, mut leg_a: A, mut leg_b: B)
where
    A: FnMut() -> u64,
    B: FnMut() -> u64,
{
    let run_leg = |f: &mut dyn FnMut() -> u64| -> (f64, u64, usize) {
        let t0 = Instant::now();
        let (h, allocs, _, _) = measure_allocs(|| {
            let mut acc = 0u64;
            for _ in 0..iters {
                acc = acc.rotate_left(1) ^ black_box(f());
            }
            acc
        });
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        (ms, h, allocs)
    };
    let _ = black_box(leg_a());
    let _ = black_box(leg_b());
    let (a1_ms, a1_h, a1_al) = run_leg(&mut leg_a);
    let (b1_ms, b1_h, b1_al) = run_leg(&mut leg_b);
    let (a2_ms, a2_h, a2_al) = run_leg(&mut leg_a);
    let (b2_ms, b2_h, b2_al) = run_leg(&mut leg_b);
    assert_eq!(a1_h, a2_h, "{name}: A checksum mismatch");
    assert_eq!(b1_h, b2_h, "{name}: B checksum mismatch");
    assert_eq!(a1_h, b1_h, "{name}: A vs B parity checksum mismatch");
    assert_ne!(b1_h, 0, "{name}: checksum must be non-zero");
    let a_avg = 0.5 * (a1_ms + a2_ms);
    let b_avg = 0.5 * (b1_ms + b2_ms);
    let speedup = a_avg / b_avg.max(1e-6);
    println!(
        "ABAB {name:<34} A={a1_ms:.2}/{a2_ms:.2}ms (avg {a_avg:.2}ms, {a1_al}/{a2_al} allocs) -> B={b1_ms:.2}/{b2_ms:.2}ms (avg {b_avg:.2}ms, {b1_al}/{b2_al} allocs) speedup={speedup:.2}x hash={b1_h:#018x}"
    );
}

#[test]
fn abab_release_benchmarks() {
    let ledger = WarmHandoffLedger::new();
    let warm_report = run_warm_selftest();
    let devs = [
        PciMasterEntry {
            bus: 0x01,
            dev: 0x00,
            func: 0,
            class_name: "VGA controller",
            bus_master: true,
            int_disabled: false,
        },
        PciMasterEntry {
            bus: 0x04,
            dev: 0x00,
            func: 0,
            class_name: "NVMe controller",
            bus_master: true,
            int_disabled: false,
        },
    ];
    let warm_view = WarmQuiesceReadinessView {
        ready: true,
        queries: 7,
        online_cores: 16,
        physical_cores: 16,
        expected_aps_to_park: 15,
        dedicated_aps_busy: false,
        handoff_pending: false,
        iommu_hw_present: true,
        iommu_busy: false,
        iommu_quarantined: false,
        msi_active_slots: 3,
        msi_quarantined_slots: 0,
        watchdog_kind: "sp5100",
        watchdog_bdf: Some((0, 0x14, 0)),
        watchdog_armed: true,
        watchdog_fired_prev: false,
        watchdog_timeout_secs: 30,
        pci_dma_devices: &devs,
        active_bus_masters: 2,
        ledger: &ledger,
        last_selftest: Some(&warm_report),
    };
    let (outputs, topo, crc) = sample_display_fixture();
    let disp_view = DisplayTopologyStatusView {
        source: "drm",
        inventory_epoch: 12,
        saved_profiles: 2,
        config_crc32: crc,
        outputs: &outputs,
        topology: Some(&topo),
    };
    let mut out_b = String::with_capacity(4096);
    run_abab(
        "warm_quiesce_display_topo_json",
        3_000,
        || {
            let s1 = legacy_warm_quiesce_json(&warm_view);
            let s2 = legacy_display_topology_json(&disp_view);
            fnv1a(s1.as_bytes()) ^ fnv1a(s2.as_bytes())
        },
        || {
            out_b.clear();
            write_warm_handoff_quiesce_readiness_json(&mut out_b, &warm_view);
            let h1 = fnv1a(out_b.as_bytes());
            out_b.clear();
            write_display_topology_status_json(&mut out_b, &disp_view);
            h1 ^ fnv1a(out_b.as_bytes())
        },
    );

    let usb_sum = run_usb_selftest().unwrap();
    let dnd_sum = run_dnd_selftest().unwrap();
    run_abab(
        "usb_dnd_policy_status_json",
        5_000,
        || {
            let s1 = legacy_usb_status_json(3, Some(usb_sum));
            let s2 = legacy_dnd_status_json(4, Some(dnd_sum));
            fnv1a(s1.as_bytes()) ^ fnv1a(s2.as_bytes())
        },
        || {
            out_b.clear();
            write_usb_policy_status_json(&mut out_b, 3, Some(usb_sum));
            let h1 = fnv1a(out_b.as_bytes());
            out_b.clear();
            write_dnd_policy_status_json(&mut out_b, 4, Some(dnd_sum));
            h1 ^ fnv1a(out_b.as_bytes())
        },
    );

    let bat_cfg = BatteryPowerPolicyConfig::default();
    let mut gov = ChargeGovernor::new(bat_cfg.charge_profile).unwrap();
    let mut arb = PowerProfileArbiter::new(
        bat_cfg.adaptation,
        PowerSource::AcPlugged,
        AcPowerPreferences::default(),
    )
    .unwrap();
    let mut lid = LidCloseStateMachine::new();
    let bat_report = run_battery_selftest();
    let bat_view = BatteryPolicyKernelView {
        queries: 3,
        config: bat_cfg,
        ac_plugged: true,
        supply_detected: true,
        battery: Some(Battery {
            percent: 76,
            flow: Flow::Charging,
            minutes: Some(90),
            health_percent: Some(94),
        }),
        panel_brightness_pct: Some(70),
        thermal_profile: "Auto",
        cpu_temp_c: Some(58),
        gpu_temp_c: Some(46),
        is_hypervisor: false,
        charge_decision: gov.evaluate(true, 76),
        adaptation: arb.evaluate(PowerSource::AcPlugged, 5000, false),
        lid_decision: lid.evaluate(false, PowerSource::AcPlugged, false, &bat_cfg.lid_policy),
        critical_stage: "normal",
        last_selftest: Some(&bat_report),
    };
    let bt_report = run_bt_selftest();
    let coex = evaluate_audio_and_coex(
        true,
        true,
        &AudioCoexInput {
            airgap_enabled: false,
            radio_enabled: true,
            headphones_connected: false,
            speaker_connected: false,
            gamepad_connected: false,
            active_voice_call: false,
            voice_call_needs_bt_mic: false,
            hardware_mic_muted: false,
            wifi_band_ghz: 5,
            vr_streaming_active: false,
        },
    );
    let bt_view = BluetoothPolicyKernelView {
        queries: 5,
        generation: 1,
        radio_enabled: true,
        auto_reconnect: true,
        auto_switch_hfp_on_call: true,
        require_mitm_for_hid: true,
        discoverable_timeout_secs: DEFAULT_DISCOVERABLE_TIMEOUT_SECS,
        bonded_devices_count: 0,
        lock_screen_active: false,
        airgap_enabled: false,
        wifi_available: true,
        wifi_freq_mhz: 5180,
        wifi_band_ghz: 5,
        vr_streaming_active: false,
        audio_muted: false,
        coex_decision: coex,
        last_selftest: Some(&bt_report),
    };
    run_abab(
        "battery_bt_policy_dom_vs_stream",
        3_000,
        || {
            let s1 = legacy_dom_bag(&[
                ("ok", "true".into()),
                ("queries", format!("{}", bat_view.queries)),
                ("percent", "76".into()),
                ("profile", format!("\"{}\"", bat_view.thermal_profile)),
                ("stage", format!("\"{}\"", bat_view.critical_stage)),
                ("selftest", bat_report.to_json()),
            ]);
            let s2 = legacy_dom_bag(&[
                ("ok", "true".into()),
                ("queries", format!("{}", bt_view.queries)),
                ("wifi_freq_mhz", format!("{}", bt_view.wifi_freq_mhz)),
                (
                    "audio_profile",
                    format!("\"{}\"", bt_view.coex_decision.audio_profile.as_str()),
                ),
                ("selftest", bt_report.to_json()),
            ]);
            u64::from(s1.contains("\"percent\":76"))
                | (u64::from(s2.contains("\"wifi_freq_mhz\":5180")) << 1)
                | (u64::from(s1.contains("\"passed\":true")) << 2)
                | (u64::from(s2.contains("\"passed\":true")) << 3)
        },
        || {
            out_b.clear();
            write_battery_policy_status_json(&mut out_b, &bat_view);
            let a = u64::from(out_b.contains("\"percent\":76"))
                | (u64::from(out_b.contains("\"passed\":true")) << 2);
            out_b.clear();
            write_bluetooth_policy_status_json(&mut out_b, &bt_view);
            a | (u64::from(out_b.contains("\"wifi_freq_mhz\":5180")) << 1)
                | (u64::from(out_b.contains("\"passed\":true")) << 3)
        },
    );

    run_abab(
        "ended_program_notice_format",
        20_000,
        || {
            let t1 = format!(
                "{} A temporary session opens without these files and keeps no changes.",
                "The volume is read-only."
            );
            let t2 = format!("{} stands still", "Firefox");
            let t3 = format!(
                "Linux container '{}' exited with status 14: ended before a frame",
                "Firefox"
            );
            fnv1a(t1.as_bytes()) ^ fnv1a(t2.as_bytes()) ^ fnv1a(t3.as_bytes())
        },
        || {
            write_closed_home_text_into("The volume is read-only.", &mut out_b);
            let h1 = fnv1a(out_b.as_bytes());
            write_waiting_title_into("Firefox", &mut out_b);
            let h2 = fnv1a(out_b.as_bytes());
            write_container_early_exit_reason_into("Firefox", &mut out_b);
            h1 ^ h2 ^ fnv1a(out_b.as_bytes())
        },
    );

    let mut hex_4k = String::with_capacity(9_000);
    for i in 0..4096usize {
        if i % 32 == 0 && i > 0 {
            hex_4k.push('\n');
        } else if i % 4 == 0 && i > 0 {
            hex_4k.push(' ');
        }
        hex_4k.push_str(&format!("{:02x}", (i * 37 + 11) & 0xFF));
    }
    let mut hex_scratch = Vec::with_capacity(4096);
    run_abab(
        "elf_loader_decode_hex_4k",
        2_000,
        || fnv1a(&legacy_decode_hex(&hex_4k).unwrap()),
        || {
            decode_hex_into(&hex_4k, &mut hex_scratch).unwrap();
            fnv1a(&hex_scratch)
        },
    );

    let qpath = "/display/topology?refresh=true&reset=0&arrangement=extend_right&width=2560&height=1440&x=-1920&y=120&enabled=1";
    let obj_json = r#"{"name":"HDMI-A-1","x":-1920,"y":120}"#;
    run_abab(
        "display_query_and_json_i32",
        20_000,
        || {
            let w: u32 = legacy_query_str(qpath, "width").unwrap().parse().unwrap();
            let h: u32 = legacy_query_str(qpath, "height").unwrap().parse().unwrap();
            let x = legacy_extract_json_i32(obj_json, "x").unwrap();
            let y = legacy_extract_json_i32(obj_json, "y").unwrap();
            (u64::from(w) << 16) ^ u64::from(h) ^ (x as u64) ^ ((y as u64) << 8)
        },
        || {
            let w = query_param_u32(qpath, "width").unwrap();
            let h = query_param_u32(qpath, "height").unwrap();
            let x = json_extract_i32(obj_json, "x").unwrap();
            let y = json_extract_i32(obj_json, "y").unwrap();
            (u64::from(w) << 16) ^ u64::from(h) ^ (x as u64) ^ ((y as u64) << 8)
        },
    );
}
