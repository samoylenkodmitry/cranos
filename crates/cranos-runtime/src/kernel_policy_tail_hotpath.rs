#![forbid(unsafe_code)]
//! Pure-safe, zero-allocation hot-path streamers and parsers for CranOS's remaining bare-metal
//! policy endpoints and subsystems: warm-handoff quiesce, display topology, battery/power policy,
//! USB device policy, snapshot retention, Bluetooth policy, color management, frame pacer, volume
//! health, ended-program notices, ELF hex decoding, DND transfer policy, chunk-reader sizing, and
//! window placement/double-press geometry.

use alloc::string::String;
use alloc::vec::Vec;

use crate::battery::{Battery, Flow};
use crate::battery_power_policy::{
    BATTERY_POLICY_VERSION, BatteryPowerPolicyConfig, BatteryPowerSelftestReport,
    ChargeControlDecision, LidCloseDecision, SystemPowerAdaptation,
};
use crate::bluetooth_device_policy::{
    AudioCoexDecision, BT_POLICY_VERSION, BtAudioProfile, BtPolicySelftestReport,
    MAX_DISCOVERABLE_TIMEOUT_SECS,
};
use crate::color_management_policy::{
    COLOR_POLICY_WIRE_BYTES, ColorManagementSelftestReport, NightLightConfig,
};
use crate::display_topology::{ConnectedOutput, DisplayTopology};
use crate::dnd_transfer_policy::{
    DndDirectionPolicy, DndGlobalPolicy, DndSelftestSummary, MAX_CONTAINER_DND_POLICIES,
    MAX_FILES_PER_DROP_LIMIT, MAX_SINGLE_FILE_LIMIT_BYTES, MAX_TOTAL_DROP_LIMIT_BYTES,
};
use crate::frame_pacer::{
    DisplayCadence, FramePacerSelftestReport, P99_INPUT_TO_PRESENT_BUDGET_US, PresentLatencyStats,
    TELEMETRY_WINDOW_FRAMES,
};
use crate::openai_sse::{push_i32_dec, push_json_escape_strict, push_u64_dec};
use crate::snapshot_retention_policy::{
    MIB, SNAPSHOT_RETENTION_VERSION, SnapshotClass, SnapshotRetentionPolicy,
    SnapshotRetentionSelftestReport, StoreGeometry,
};
use crate::usb_device_policy::{
    MAX_ACTIVE_LEASES, MAX_TRUSTED_DEVICES, MAX_USB_DEVICES, UsbDeviceClass,
    UsbPolicySelftestSummary,
};
use crate::volume_health_policy::{VOLUME_POLICY_VERSION, VolumeHealthSelftestReport};
use crate::warm_handoff_quiesce::{QuiescePhase, WarmHandoffLedger, WarmQuiesceSelftestReport};

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

#[inline]
fn push_bool(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

#[inline]
fn push_opt_u64(out: &mut String, v: Option<u64>) {
    match v {
        Some(n) => push_u64_dec(out, n),
        None => out.push_str("null"),
    }
}

#[inline]
fn push_opt_bool(out: &mut String, v: Option<bool>) {
    match v {
        Some(b) => push_bool(out, b),
        None => out.push_str("null"),
    }
}

#[inline]
fn push_opt_json_str(out: &mut String, v: Option<&str>) {
    match v {
        Some(s) => {
            out.push('"');
            push_json_escape_strict(out, s);
            out.push('"');
        }
        None => out.push_str("null"),
    }
}

#[inline]
fn push_hex_u8(out: &mut String, v: u8) {
    let buf = [HEX_LOWER[(v >> 4) as usize], HEX_LOWER[(v & 0x0F) as usize]];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u32_fixed8(out: &mut String, v: u32) {
    let mut buf = [0u8; 8];
    for (i, slot) in buf.iter_mut().enumerate() {
        let shift = (7 - i) * 4;
        *slot = HEX_LOWER[((v >> shift) & 0xF) as usize];
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

#[inline]
fn push_bdf(out: &mut String, bus: u8, dev: u8, func: u8) {
    push_hex_u8(out, bus);
    out.push(':');
    push_hex_u8(out, dev);
    out.push('.');
    push_u64_dec(out, u64::from(func));
}

/// Compact stack snapshot of one DMA-capable PCI device for warm-handoff readiness JSON.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciMasterEntry {
    /// PCI bus number.
    pub bus: u8,
    /// PCI device number.
    pub dev: u8,
    /// PCI function number.
    pub func: u8,
    /// Static PCI class label.
    pub class_name: &'static str,
    /// True when PCI Command bit 2 (Bus Master) is set.
    pub bus_master: bool,
    /// True when PCI Command bit 10 (Interrupt Disable) is set.
    pub int_disabled: bool,
}

/// Borrowed view of all fields emitted by `warm_handoff_quiesce::readiness_json`.
#[derive(Clone, Copy, Debug)]
pub struct WarmQuiesceReadinessView<'a> {
    /// Whether the platform is ready for warm-handoff quiesce.
    pub ready: bool,
    /// Cumulative readiness query count.
    pub queries: u64,
    /// Online logical/physical cores.
    pub online_cores: usize,
    /// Physical CPU core count.
    pub physical_cores: usize,
    /// Expected AP count to park (`online_cores.saturating_sub(1)`).
    pub expected_aps_to_park: usize,
    /// True when dedicated APs are currently reserved.
    pub dedicated_aps_busy: bool,
    /// True when a warm handoff is already pending.
    pub handoff_pending: bool,
    /// True when an IOMMU hardware unit is present.
    pub iommu_hw_present: bool,
    /// True when IOMMU work is active.
    pub iommu_busy: bool,
    /// True when IOMMU quarantine is active.
    pub iommu_quarantined: bool,
    /// Active driver MSI slots.
    pub msi_active_slots: usize,
    /// Quarantined driver MSI slots.
    pub msi_quarantined_slots: usize,
    /// Hardware watchdog driver kind (`"none"` when absent).
    pub watchdog_kind: &'a str,
    /// Optional PCI BDF of the hardware watchdog.
    pub watchdog_bdf: Option<(u8, u8, u8)>,
    /// True when hardware watchdog is armed.
    pub watchdog_armed: bool,
    /// True when the previous boot ended via watchdog reset.
    pub watchdog_fired_prev: bool,
    /// Active watchdog timeout in seconds.
    pub watchdog_timeout_secs: u64,
    /// DMA-capable PCI device inventory.
    pub pci_dma_devices: &'a [PciMasterEntry],
    /// Count of DMA-capable devices with Bus Master enabled.
    pub active_bus_masters: usize,
    /// Warm-handoff receipt ledger.
    pub ledger: &'a WarmHandoffLedger,
    /// Latest self-test report if executed.
    pub last_selftest: Option<&'a WarmQuiesceSelftestReport>,
}

/// Streams `warm_handoff_quiesce::readiness_json` + trailing newline directly into `out`.
pub fn write_warm_handoff_quiesce_readiness_json(
    out: &mut String,
    v: &WarmQuiesceReadinessView<'_>,
) {
    out.reserve(768 + v.pci_dma_devices.len().saturating_mul(96));
    out.push_str("{\"ok\":true,\"ready_for_quiesce\":");
    push_bool(out, v.ready);
    out.push_str(",\"queries\":");
    push_u64_dec(out, v.queries);
    out.push_str(",\"online_cores\":");
    push_u64_dec(out, v.online_cores as u64);
    out.push_str(",\"physical_cores\":");
    push_u64_dec(out, v.physical_cores as u64);
    out.push_str(",\"expected_aps_to_park\":");
    push_u64_dec(out, v.expected_aps_to_park as u64);
    out.push_str(",\"dedicated_aps_busy\":");
    push_bool(out, v.dedicated_aps_busy);
    out.push_str(",\"handoff_pending\":");
    push_bool(out, v.handoff_pending);
    out.push_str(",\"iommu\":{\"hw_present\":");
    push_bool(out, v.iommu_hw_present);
    out.push_str(",\"busy\":");
    push_bool(out, v.iommu_busy);
    out.push_str(",\"quarantined\":");
    push_bool(out, v.iommu_quarantined);
    out.push_str(",\"msi_active_slots\":");
    push_u64_dec(out, v.msi_active_slots as u64);
    out.push_str(",\"msi_quarantined_slots\":");
    push_u64_dec(out, v.msi_quarantined_slots as u64);
    out.push_str("},\"watchdog\":{\"present\":");
    push_bool(out, v.watchdog_kind != "none");
    out.push_str(",\"kind\":\"");
    push_json_escape_strict(out, v.watchdog_kind);
    out.push_str("\",\"bdf\":");
    match v.watchdog_bdf {
        Some((b, d, f)) => {
            out.push('"');
            push_bdf(out, b, d, f);
            out.push('"');
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"armed\":");
    push_bool(out, v.watchdog_armed);
    out.push_str(",\"fired_prev\":");
    push_bool(out, v.watchdog_fired_prev);
    out.push_str(",\"active_timeout_secs\":");
    push_u64_dec(out, v.watchdog_timeout_secs);
    out.push_str("},\"pci_dma_devices_total\":");
    push_u64_dec(out, v.pci_dma_devices.len() as u64);
    out.push_str(",\"pci_bus_masters_active\":");
    push_u64_dec(out, v.active_bus_masters as u64);
    out.push_str(",\"pci_dma_devices\":[");
    for (i, d) in v.pci_dma_devices.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        out.push_str("{\"bdf\":\"");
        push_bdf(out, d.bus, d.dev, d.func);
        out.push_str("\",\"class\":\"");
        push_json_escape_strict(out, d.class_name);
        out.push_str("\",\"bus_master\":");
        push_bool(out, d.bus_master);
        out.push_str(",\"int_disabled\":");
        push_bool(out, d.int_disabled);
        out.push('}');
    }
    out.push_str("],\"quiesce_order\":[");
    for (i, phase) in QuiescePhase::ALL.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(phase.as_str());
        out.push('"');
    }
    out.push_str("],\"ledger\":");
    v.ledger.write_status_json_into(out);
    out.push_str(",\"last_selftest\":");
    match v.last_selftest {
        Some(report) => report.write_json_into(out),
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

/// Streams `warm_handoff_quiesce::selftest_json` + trailing newline directly into `out`.
pub fn write_warm_handoff_quiesce_selftest_json(
    out: &mut String,
    report: &WarmQuiesceSelftestReport,
) {
    out.reserve(320);
    report.write_json_into(out);
    out.push('\n');
}

/// Borrowed view of all fields emitted by `display_topology::status_json`.
#[derive(Clone, Copy, Debug)]
pub struct DisplayTopologyStatusView<'a> {
    /// Active inventory source (`"drm"` or `"gop"`).
    pub source: &'a str,
    /// Last applied GPU display inventory epoch.
    pub inventory_epoch: u64,
    /// Number of persisted monitor profiles.
    pub saved_profiles: usize,
    /// CRC32 of persisted profile store.
    pub config_crc32: u32,
    /// Connected physical display outputs.
    pub outputs: &'a [ConnectedOutput],
    /// Reconciled display topology if available.
    pub topology: Option<&'a DisplayTopology>,
}

/// Streams `display_topology::status_json` + trailing newline directly into `out`.
pub fn write_display_topology_status_json(out: &mut String, v: &DisplayTopologyStatusView<'_>) {
    let Some(topo) = v.topology else {
        out.reserve(192);
        out.push_str("{\"ok\":true,\"source\":\"");
        push_json_escape_strict(out, v.source);
        out.push_str("\",\"inventory_epoch\":");
        push_u64_dec(out, v.inventory_epoch);
        out.push_str(",\"active_displays\":0,\"monitors\":[],\"saved_profiles\":");
        push_u64_dec(out, v.saved_profiles as u64);
        out.push_str(",\"config_crc32\":\"");
        push_hex_u32_fixed8(out, v.config_crc32);
        out.push_str("\"}\n");
        return;
    };

    out.reserve(384 + topo.placements.len().saturating_mul(256));
    out.push_str("{\"ok\":true,\"source\":\"");
    push_json_escape_strict(out, v.source);
    out.push_str("\",\"inventory_epoch\":");
    push_u64_dec(out, v.inventory_epoch);
    out.push_str(",\"arrangement\":\"");
    out.push_str(topo.arrangement.kind_str());
    out.push_str("\",\"primary_connector\":\"");
    push_json_escape_strict(out, &topo.primary_connector);
    out.push_str("\",\"active_displays\":");
    push_u64_dec(out, topo.active_display_count() as u64);
    out.push_str(",\"virtual_physical\":[");
    push_u64_dec(out, u64::from(topo.virtual_physical_width));
    out.push(',');
    push_u64_dec(out, u64::from(topo.virtual_physical_height));
    out.push_str("],\"virtual_logical\":[");
    push_u64_dec(out, u64::from(topo.virtual_logical_width));
    out.push(',');
    push_u64_dec(out, u64::from(topo.virtual_logical_height));
    out.push_str("],\"min_scanout_vram_mib\":");
    push_u64_dec(out, topo.min_scanout_vram_bytes >> 20);
    out.push_str(",\"saved_profiles\":");
    push_u64_dec(out, v.saved_profiles as u64);
    out.push_str(",\"config_crc32\":\"");
    push_hex_u32_fixed8(out, v.config_crc32);
    out.push_str("\",\"monitors\":[");
    for (i, p) in topo.placements.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        let supported_count = v
            .outputs
            .iter()
            .find(|o| o.name == p.name)
            .map_or(0, |o| o.modes.iter().filter(|m| m.is_valid()).count());
        out.push_str("{\"connector_id\":");
        push_u64_dec(out, u64::from(p.connector_id));
        out.push_str(",\"name\":\"");
        push_json_escape_strict(out, &p.name);
        out.push_str("\",\"enabled\":");
        push_bool(out, p.enabled);
        out.push_str(",\"primary\":");
        push_bool(out, p.primary);
        out.push_str(",\"scale_pct\":");
        push_u64_dec(out, u64::from(p.scale_pct));
        out.push_str(",\"mode\":{\"width\":");
        push_u64_dec(out, u64::from(p.mode.width));
        out.push_str(",\"height\":");
        push_u64_dec(out, u64::from(p.mode.height));
        out.push_str(",\"refresh_mhz\":");
        push_u64_dec(out, u64::from(p.mode.refresh_mhz));
        out.push_str(",\"hz\":");
        push_u64_dec(out, u64::from(p.mode.hz_rounded()));
        out.push_str(",\"preferred\":");
        push_bool(out, p.mode.preferred);
        out.push_str("},\"physical_rect\":[");
        push_i32_dec(out, p.physical_rect.x);
        out.push(',');
        push_i32_dec(out, p.physical_rect.y);
        out.push(',');
        push_u64_dec(out, u64::from(p.physical_rect.width));
        out.push(',');
        push_u64_dec(out, u64::from(p.physical_rect.height));
        out.push_str("],\"logical_rect\":[");
        push_i32_dec(out, p.logical_rect.x);
        out.push(',');
        push_i32_dec(out, p.logical_rect.y);
        out.push(',');
        push_u64_dec(out, u64::from(p.logical_rect.width));
        out.push(',');
        push_u64_dec(out, u64::from(p.logical_rect.height));
        out.push_str("],\"mode_fingerprint\":\"");
        push_hex_u32_fixed8(out, p.mode_fingerprint);
        out.push_str("\",\"supported_mode_count\":");
        push_u64_dec(out, supported_count as u64);
        out.push('}');
    }
    out.push_str("]}\n");
}

/// Extracts a URL query parameter value slice without heap allocation.
#[inline]
pub fn query_param<'a>(path: &'a str, key: &str) -> Option<&'a str> {
    let (_, query) = path.split_once('?')?;
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
        {
            return Some(v);
        }
    }
    None
}

/// Parses a `u32` URL query parameter without heap allocation.
#[inline]
pub fn query_param_u32(path: &str, key: &str) -> Option<u32> {
    query_param(path, key)?.parse().ok()
}

/// Parses an `i32` URL query parameter without heap allocation.
#[inline]
pub fn query_param_i32(path: &str, key: &str) -> Option<i32> {
    query_param(path, key)?.parse().ok()
}

/// Parses a boolean URL query parameter (`"1"`/`"true"` vs `"0"`/`"false"`) without allocating.
#[inline]
pub fn query_param_bool(path: &str, key: &str) -> Option<bool> {
    let val = query_param(path, key)?;
    if val == "1" || val.eq_ignore_ascii_case("true") {
        Some(true)
    } else if val == "0" || val.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}

/// Extracts a signed `i32` JSON property without allocating a search needle.
pub fn json_extract_i32(json: &str, key: &str) -> Option<i32> {
    let hb = json.as_bytes();
    let kb = key.as_bytes();
    let needle_len = kb.len() + 2;
    if hb.len() < needle_len {
        return None;
    }
    let last = hb.len() - needle_len;
    let mut i = 0usize;
    while i <= last {
        if hb[i] == b'"' && hb[i + needle_len - 1] == b'"' && &hb[i + 1..i + 1 + kb.len()] == kb {
            let rest = json[i + needle_len..].trim_start();
            if let Some(after_colon) = rest.strip_prefix(':') {
                let num = after_colon.trim_start();
                let bytes = num.as_bytes();
                let mut end = 0usize;
                for (j, &b) in bytes.iter().enumerate() {
                    if (j == 0 && b == b'-') || b.is_ascii_digit() {
                        end = j + 1;
                    } else {
                        break;
                    }
                }
                if end > 0 {
                    return num[..end].parse::<i32>().ok();
                }
                return None;
            }
        }
        i += 1;
    }
    None
}

#[inline]
fn battery_flow_str(flow: Flow) -> &'static str {
    match flow {
        Flow::Out => "discharging",
        Flow::Charging => "charging",
        Flow::Rest => "idle_on_ac",
    }
}

/// Borrowed view of all fields emitted by `battery_power_policy::policy_json`.
#[derive(Clone, Copy, Debug)]
pub struct BatteryPolicyKernelView<'a> {
    /// Cumulative policy query count.
    pub queries: u64,
    /// Active battery/power policy config.
    pub config: BatteryPowerPolicyConfig,
    /// True when AC power is plugged in.
    pub ac_plugged: bool,
    /// True when an ACPI supply was detected.
    pub supply_detected: bool,
    /// Optional live battery reading.
    pub battery: Option<Battery>,
    /// Optional panel brightness percent.
    pub panel_brightness_pct: Option<u8>,
    /// Active thermal profile label.
    pub thermal_profile: &'a str,
    /// Live CPU temperature in °C when available.
    pub cpu_temp_c: Option<u8>,
    /// Live GPU temperature in °C when available.
    pub gpu_temp_c: Option<u8>,
    /// True when running inside a hypervisor.
    pub is_hypervisor: bool,
    /// Latest charge governor decision.
    pub charge_decision: ChargeControlDecision,
    /// Latest AC/DC adaptation decision.
    pub adaptation: SystemPowerAdaptation,
    /// Latest lid close decision.
    pub lid_decision: LidCloseDecision,
    /// Active critical-battery stage label.
    pub critical_stage: &'a str,
    /// Most recent selftest report if executed.
    pub last_selftest: Option<&'a BatteryPowerSelftestReport>,
}

/// Streams `battery_power_policy::policy_json` + trailing newline directly into `out`.
pub fn write_battery_policy_status_json(out: &mut String, v: &BatteryPolicyKernelView<'_>) {
    out.reserve(1024);
    out.push_str("{\"ok\":true,\"queries\":");
    push_u64_dec(out, v.queries);
    out.push_str(",\"codec\":{\"magic\":\"CRNPWR01\",\"version\":");
    push_u64_dec(out, u64::from(BATTERY_POLICY_VERSION));
    out.push_str(",\"generation\":");
    push_u64_dec(out, v.config.generation);
    out.push_str("},\"hardware\":{\"ac_plugged\":");
    push_bool(out, v.ac_plugged);
    out.push_str(",\"supply_detected\":");
    push_bool(out, v.supply_detected);
    out.push_str(",\"battery\":");
    match v.battery {
        Some(b) => {
            out.push_str("{\"percent\":");
            push_u64_dec(out, u64::from(b.percent));
            out.push_str(",\"flow\":\"");
            out.push_str(battery_flow_str(b.flow));
            out.push_str("\",\"minutes_remaining\":");
            push_opt_u64(out, b.minutes.map(u64::from));
            out.push_str(",\"health_percent\":");
            push_opt_u64(out, b.health_percent.map(u64::from));
            out.push('}');
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"panel_brightness_pct\":");
    push_opt_u64(out, v.panel_brightness_pct.map(u64::from));
    out.push_str(",\"thermal_profile\":\"");
    push_json_escape_strict(out, v.thermal_profile);
    out.push_str("\",\"cpu_temp_c\":");
    push_opt_u64(out, v.cpu_temp_c.map(u64::from));
    out.push_str(",\"gpu_temp_c\":");
    push_opt_u64(out, v.gpu_temp_c.map(u64::from));
    out.push_str(",\"is_hypervisor\":");
    push_bool(out, v.is_hypervisor);
    out.push_str("},\"charge_governor\":{\"base_profile\":\"");
    out.push_str(v.config.charge_profile.as_str());
    out.push_str("\",\"active_profile\":\"");
    out.push_str(v.charge_decision.active_profile.as_str());
    out.push_str("\",\"start_pct\":");
    push_u64_dec(out, u64::from(v.charge_decision.thresholds.start_pct));
    out.push_str(",\"stop_pct\":");
    push_u64_dec(out, u64::from(v.charge_decision.thresholds.stop_pct));
    out.push_str(",\"charge_enabled\":");
    push_bool(out, v.charge_decision.charge_enabled);
    out.push_str(",\"action\":\"");
    out.push_str(v.charge_decision.action.as_str());
    out.push_str("\",\"boost_active\":");
    push_bool(out, v.charge_decision.boost_active);
    out.push_str("},\"ac_dc_adaptation\":{\"committed_source\":\"");
    out.push_str(v.adaptation.committed_source.as_str());
    out.push_str("\",\"display_refresh_hz\":");
    push_u64_dec(out, u64::from(v.adaptation.display_refresh_hz));
    out.push_str(",\"brightness_pct\":");
    push_u64_dec(out, u64::from(v.adaptation.brightness_pct));
    out.push_str(",\"pause_background_jobs\":");
    push_bool(out, v.adaptation.pause_background_jobs);
    out.push_str(",\"gpu_power_cap_watts\":");
    push_u64_dec(out, u64::from(v.adaptation.gpu_power_cap_watts));
    out.push_str(",\"llm_power_cap_watts\":");
    push_u64_dec(out, u64::from(v.adaptation.llm_power_cap_watts));
    out.push_str(",\"ac_debounce_ms\":");
    push_u64_dec(out, v.config.adaptation.ac_debounce_ms);
    out.push_str("},\"lid_policy\":{\"on_battery\":\"");
    out.push_str(v.config.lid_policy.on_battery.as_str());
    out.push_str("\",\"on_ac_no_external_display\":\"");
    out.push_str(v.config.lid_policy.on_ac_no_external_display.as_str());
    out.push_str("\",\"on_ac_with_external_display\":\"");
    out.push_str(v.config.lid_policy.on_ac_with_external_display.as_str());
    out.push_str("\",\"external_unplug_fallback\":\"");
    out.push_str(v.config.lid_policy.external_unplug_fallback.as_str());
    out.push_str("\",\"clamshell_active\":");
    push_bool(out, v.lid_decision.clamshell_active);
    out.push_str("},\"critical_battery\":{\"stage\":\"");
    push_json_escape_strict(out, v.critical_stage);
    out.push_str("\",\"warn_pct\":");
    push_u64_dec(out, u64::from(v.config.critical_thresholds.warn_pct));
    out.push_str(",\"flush_snapshots_pct\":");
    push_u64_dec(
        out,
        u64::from(v.config.critical_thresholds.flush_snapshots_pct),
    );
    out.push_str(",\"emergency_action_pct\":");
    push_u64_dec(
        out,
        u64::from(v.config.critical_thresholds.emergency_action_pct),
    );
    out.push_str(",\"emergency_mode\":\"");
    out.push_str(v.config.emergency_mode.as_str());
    out.push_str("\"},\"last_selftest\":");
    match v.last_selftest {
        Some(r) => {
            out.push_str("{\"passed\":");
            push_bool(out, r.passed);
            out.push_str(",\"charge_hysteresis_verified\":");
            push_bool(out, r.charge_hysteresis_verified);
            out.push_str(",\"boost_once_revert_verified\":");
            push_bool(out, r.boost_once_revert_verified);
            out.push_str(",\"ac_dc_adaptation_verified\":");
            push_bool(out, r.ac_dc_adaptation_verified);
            out.push_str(",\"clamshell_unplug_suspend_verified\":");
            push_bool(out, r.clamshell_unplug_suspend_verified);
            out.push_str(",\"critical_flush_ladder_verified\":");
            push_bool(out, r.critical_flush_ladder_verified);
            out.push_str(",\"codec_crc_verified\":");
            push_bool(out, r.codec_crc_verified);
            out.push_str(",\"detail\":\"");
            push_json_escape_strict(out, &r.detail);
            out.push_str("\"}");
        }
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

/// Streams `battery_power_policy::selftest_json` + trailing newline directly into `out`.
pub fn write_battery_policy_selftest_json(out: &mut String, report: &BatteryPowerSelftestReport) {
    report.write_json_into(out);
    out.push('\n');
}

/// Streams `usb_device_policy::status_json` + trailing newline directly into `out`.
pub fn write_usb_policy_status_json(
    out: &mut String,
    selftest_runs: u64,
    last_summary: Option<UsbPolicySelftestSummary>,
) {
    out.reserve(768);
    out.push_str(
        "{\"ok\":true,\"ledger_format\":\"CRNUSB01\",\"lock_guard\":\"block_all_new\",\"zero_hotpath_allocations\":true,\"bounds\":{\"max_usb_devices\":",
    );
    push_u64_dec(out, MAX_USB_DEVICES as u64);
    out.push_str(",\"max_trusted_devices\":");
    push_u64_dec(out, MAX_TRUSTED_DEVICES as u64);
    out.push_str(",\"max_active_leases\":");
    push_u64_dec(out, MAX_ACTIVE_LEASES as u64);
    out.push_str("},\"classes\":[");
    for (i, c) in UsbDeviceClass::ALL.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        out.push_str("{\"class\":\"");
        out.push_str(c.as_str());
        out.push_str("\",\"host_exclusive\":");
        push_bool(out, c.is_host_exclusive());
        out.push_str(",\"revocable_on_lock\":");
        push_bool(out, c.revocable_on_lock());
        out.push('}');
    }
    out.push_str("],\"selftest\":{\"runs\":");
    push_u64_dec(out, selftest_runs);
    match last_summary {
        Some(s) => {
            out.push_str(",\"badusb_quarantined_count\":");
            push_u64_dec(out, u64::from(s.badusb_quarantined_count));
            out.push_str(",\"prelock_preserved_count\":");
            push_u64_dec(out, u64::from(s.prelock_preserved_count));
            out.push_str(",\"lease_contention_blocked\":");
            push_u64_dec(out, u64::from(s.lease_contention_blocked));
            out.push_str(",\"host_exclusive_blocked\":");
            push_u64_dec(out, u64::from(s.host_exclusive_blocked));
            out.push_str(",\"privacy_revocations\":");
            push_u64_dec(out, u64::from(s.privacy_revocations));
            out.push_str(",\"ledger_checks\":");
            push_u64_dec(out, u64::from(s.ledger_checks));
            out.push_str("}}\n");
        }
        None => out.push_str(",\"last\":null}}\n"),
    }
}

/// Streams `usb_device_policy::selftest_json` + trailing newline directly into `out`.
pub fn write_usb_policy_selftest_json(
    out: &mut String,
    runs: u64,
    summary: UsbPolicySelftestSummary,
) {
    out.reserve(256);
    out.push_str("{\"ok\":true,\"selftest_runs\":");
    push_u64_dec(out, runs);
    out.push_str(",\"badusb_quarantined_count\":");
    push_u64_dec(out, u64::from(summary.badusb_quarantined_count));
    out.push_str(",\"prelock_preserved_count\":");
    push_u64_dec(out, u64::from(summary.prelock_preserved_count));
    out.push_str(",\"lease_contention_blocked\":");
    push_u64_dec(out, u64::from(summary.lease_contention_blocked));
    out.push_str(",\"host_exclusive_blocked\":");
    push_u64_dec(out, u64::from(summary.host_exclusive_blocked));
    out.push_str(",\"privacy_revocations\":");
    push_u64_dec(out, u64::from(summary.privacy_revocations));
    out.push_str(",\"ledger_checks\":");
    push_u64_dec(out, u64::from(summary.ledger_checks));
    out.push_str("}\n");
}

#[inline]
fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

#[inline]
fn parse_json_str_span(b: &[u8], start: usize) -> Option<(usize, usize, usize)> {
    if b.get(start) != Some(&b'"') {
        return None;
    }
    let mut i = start + 1;
    let content_start = i;
    while i < b.len() {
        match b[i] {
            b'"' => return Some((content_start, i, i + 1)),
            b'\\' => {
                i += 2;
            }
            _ => i += 1,
        }
    }
    None
}

#[inline]
fn parse_json_u64_at(b: &[u8], start: usize) -> Option<(u64, usize)> {
    let mut i = start;
    if i >= b.len() || !b[i].is_ascii_digit() {
        return None;
    }
    let mut val = 0u64;
    while i < b.len() && b[i].is_ascii_digit() {
        val = val.checked_mul(10)?.checked_add(u64::from(b[i] - b'0'))?;
        i += 1;
    }
    Some((val, i))
}

#[inline]
fn parse_json_bool_at(b: &[u8], start: usize) -> Option<(bool, usize)> {
    if b.get(start..start + 4) == Some(b"true") {
        Some((true, start + 4))
    } else if b.get(start..start + 5) == Some(b"false") {
        Some((false, start + 5))
    } else {
        None
    }
}

fn skip_json_value(b: &[u8], start: usize) -> usize {
    let mut i = skip_ws(b, start);
    if i >= b.len() {
        return i;
    }
    match b[i] {
        b'"' => parse_json_str_span(b, i).map_or(b.len(), |(_, _, end)| end),
        b'{' | b'[' => {
            let mut depth = 0usize;
            while i < b.len() {
                match b[i] {
                    b'"' => {
                        i = parse_json_str_span(b, i).map_or(b.len(), |(_, _, end)| end);
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        i += 1;
                    }
                    b'}' | b']' => {
                        depth = depth.saturating_sub(1);
                        i += 1;
                        if depth == 0 {
                            return i;
                        }
                    }
                    _ => i += 1,
                }
            }
            b.len()
        }
        _ => {
            while i < b.len() && !matches!(b[i], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t')
            {
                i += 1;
            }
            i
        }
    }
}

/// Zero-allocation summary extracted from `vm_snapshot_store::status_json()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SnapshotStoreSummary {
    /// True when the snapshot store is mounted.
    pub mounted: bool,
    /// Store capacity in MiB.
    pub capacity_mib: u64,
    /// True when wipe jobs are active.
    pub wipes: bool,
    /// Active sealing copy count if reported.
    pub open_copies: Option<u64>,
    /// Total snapshot slot count.
    pub slot_count: usize,
    /// Total live slot bytes (`sum(mib * MIB)`).
    pub live_bytes: u64,
    /// Protected user/recovery slot count.
    pub protected_user_slots: usize,
    /// Pinned prewarm base slot count.
    pub prewarm_base_slots: usize,
    /// Optional prewarm cache slot count.
    pub optional_prewarm_slots: usize,
}

fn parse_snapshot_slot_obj(raw: &str, start: usize, summary: &mut SnapshotStoreSummary) -> usize {
    let b = raw.as_bytes();
    let mut i = start + 1;
    let mut app_key = "";
    let mut prepared = false;
    let mut mib = 0u64;
    loop {
        i = skip_ws(b, i);
        if i >= b.len() {
            return b.len();
        }
        if b[i] == b'}' {
            i += 1;
            break;
        }
        if b[i] == b',' {
            i += 1;
            continue;
        }
        let Some((ks, ke, after_k)) = parse_json_str_span(b, i) else {
            return skip_json_value(b, start);
        };
        let key = &b[ks..ke];
        i = skip_ws(b, after_k);
        if b.get(i) != Some(&b':') {
            return skip_json_value(b, start);
        }
        i = skip_ws(b, i + 1);
        if key == b"app_key" {
            if let Some((vs, ve, next)) = parse_json_str_span(b, i) {
                app_key = &raw[vs..ve];
                i = next;
            } else {
                i = skip_json_value(b, i);
            }
        } else if key == b"prepared" {
            if let Some((val, next)) = parse_json_bool_at(b, i) {
                prepared = val;
                i = next;
            } else {
                i = skip_json_value(b, i);
            }
        } else if key == b"mib" {
            if let Some((val, next)) = parse_json_u64_at(b, i) {
                mib = val;
                i = next;
            } else {
                i = skip_json_value(b, i);
            }
        } else {
            i = skip_json_value(b, i);
        }
    }
    summary.slot_count += 1;
    summary.live_bytes = summary.live_bytes.saturating_add(mib.saturating_mul(MIB));
    let class = if prepared {
        if app_key.starts_with("base:") {
            SnapshotClass::PinnedPrewarmBase
        } else {
            SnapshotClass::OptionalPrewarmCache
        }
    } else {
        SnapshotClass::classify_slot_key(app_key, false, false, false)
    };
    match class {
        SnapshotClass::FactoryRecovery
        | SnapshotClass::EncryptedLockedUserMemory
        | SnapshotClass::UserSavedAppState => summary.protected_user_slots += 1,
        SnapshotClass::PinnedPrewarmBase => summary.prewarm_base_slots += 1,
        _ => summary.optional_prewarm_slots += 1,
    }
    i
}

/// Parses `vm_snapshot_store::status_json()` in a single zero-allocation pass, respecting JSON
/// string quoting and object nesting so embedded strings cannot spoof top-level fields.
pub fn parse_snapshot_store_summary(raw_json: &str) -> SnapshotStoreSummary {
    let mut summary = SnapshotStoreSummary::default();
    let b = raw_json.as_bytes();
    let mut i = skip_ws(b, 0);
    if b.get(i) != Some(&b'{') {
        return summary;
    }
    i += 1;
    while i < b.len() {
        i = skip_ws(b, i);
        if i >= b.len() || b[i] == b'}' {
            break;
        }
        if b[i] == b',' {
            i += 1;
            continue;
        }
        let Some((ks, ke, after_k)) = parse_json_str_span(b, i) else {
            break;
        };
        let key = &b[ks..ke];
        i = skip_ws(b, after_k);
        if b.get(i) != Some(&b':') {
            break;
        }
        i = skip_ws(b, i + 1);
        if key == b"mounted" {
            if let Some((val, next)) = parse_json_bool_at(b, i) {
                summary.mounted = val;
                i = next;
            } else {
                i = skip_json_value(b, i);
            }
        } else if key == b"capacity_mib" {
            if let Some((val, next)) = parse_json_u64_at(b, i) {
                summary.capacity_mib = val;
                i = next;
            } else {
                i = skip_json_value(b, i);
            }
        } else if key == b"wipes" {
            if let Some((val, next)) = parse_json_bool_at(b, i) {
                summary.wipes = val;
                i = next;
            } else {
                i = skip_json_value(b, i);
            }
        } else if key == b"open_copies" {
            if let Some((val, next)) = parse_json_u64_at(b, i) {
                summary.open_copies = Some(val);
                i = next;
            } else {
                summary.open_copies = None;
                i = skip_json_value(b, i);
            }
        } else if key == b"slots" && b.get(i) == Some(&b'[') {
            i += 1;
            while i < b.len() {
                i = skip_ws(b, i);
                if i >= b.len() || b[i] == b']' {
                    if i < b.len() {
                        i += 1;
                    }
                    break;
                }
                if b[i] == b',' {
                    i += 1;
                    continue;
                }
                if b[i] == b'{' {
                    i = parse_snapshot_slot_obj(raw_json, i, &mut summary);
                } else {
                    i = skip_json_value(b, i);
                }
            }
        } else {
            i = skip_json_value(b, i);
        }
    }
    summary
}

/// Borrowed view of all fields emitted by `snapshot_retention_policy::status_json`.
#[derive(Clone, Copy, Debug)]
pub struct SnapshotRetentionKernelView<'a> {
    /// Cumulative query count.
    pub queries: u64,
    /// Active retention policy.
    pub policy: SnapshotRetentionPolicy,
    /// True when snapshot store handle is open.
    pub store_open: bool,
    /// Optional `vol0` writability flag.
    pub vol0_writable: Option<bool>,
    /// Parsed snapshot store summary.
    pub summary: SnapshotStoreSummary,
    /// Computed store geometry.
    pub geometry: StoreGeometry,
    /// Snapshot store note count.
    pub notes_count: usize,
    /// Planned compaction action string.
    pub compaction_action: &'a str,
    /// Most recent selftest report if executed.
    pub last_selftest: Option<&'a SnapshotRetentionSelftestReport>,
}

/// Streams `snapshot_retention_policy::status_json` + trailing newline directly into `out`.
pub fn write_snapshot_retention_status_json(out: &mut String, v: &SnapshotRetentionKernelView<'_>) {
    out.reserve(960);
    out.push_str("{\"ok\":true,\"queries\":");
    push_u64_dec(out, v.queries);
    out.push_str(",\"codec\":{\"magic\":\"CRNSNP01\",\"version\":");
    push_u64_dec(out, u64::from(SNAPSHOT_RETENTION_VERSION));
    out.push_str(",\"generation\":");
    push_u64_dec(out, v.policy.generation);
    out.push_str("},\"policy\":{\"keep_revisions_per_app\":");
    push_u64_dec(out, u64::from(v.policy.keep_revisions_per_app));
    out.push_str(",\"compaction_threshold_ppm\":");
    push_u64_dec(out, u64::from(v.policy.compaction_threshold_ppm));
    out.push_str(",\"max_compaction_chunks_per_tick\":");
    push_u64_dec(out, u64::from(v.policy.max_compaction_chunks_per_tick));
    out.push_str(",\"grow_step_mib\":");
    push_u64_dec(out, v.policy.grow_step_mib);
    out.push_str(",\"max_store_capacity_mib\":");
    push_u64_dec(out, v.policy.max_store_capacity_mib);
    out.push_str(",\"min_host_free_reserve_mib\":");
    push_u64_dec(out, v.policy.min_host_free_reserve_mib);
    out.push_str(",\"auto_evict_optional_prewarm\":");
    push_bool(out, v.policy.auto_evict_optional_prewarm);
    out.push_str("},\"store\":{\"open\":");
    push_bool(out, v.store_open);
    out.push_str(",\"mounted\":");
    push_bool(out, v.summary.mounted);
    out.push_str(",\"vol0_writable\":");
    push_opt_bool(out, v.vol0_writable);
    out.push_str(",\"capacity_mib\":");
    push_u64_dec(out, v.summary.capacity_mib);
    out.push_str(",\"live_bytes\":");
    push_u64_dec(out, v.summary.live_bytes);
    out.push_str(",\"dead_ratio_ppm\":");
    push_u64_dec(out, u64::from(v.geometry.dead_ratio_ppm()));
    out.push_str(",\"wipes_in_progress\":");
    push_bool(out, v.summary.wipes);
    out.push_str(",\"open_copies_sealing\":");
    push_opt_u64(out, v.summary.open_copies);
    out.push_str(",\"slot_count\":");
    push_u64_dec(out, v.summary.slot_count as u64);
    out.push_str(",\"protected_user_slots\":");
    push_u64_dec(out, v.summary.protected_user_slots as u64);
    out.push_str(",\"prewarm_base_slots\":");
    push_u64_dec(out, v.summary.prewarm_base_slots as u64);
    out.push_str(",\"optional_prewarm_slots\":");
    push_u64_dec(out, v.summary.optional_prewarm_slots as u64);
    out.push_str(",\"notes_count\":");
    push_u64_dec(out, v.notes_count as u64);
    out.push_str(",\"compaction_action\":\"");
    push_json_escape_strict(out, v.compaction_action);
    out.push_str("\"},\"last_selftest\":");
    match v.last_selftest {
        Some(r) => {
            out.push_str("{\"passed\":");
            push_bool(out, r.passed);
            out.push_str(",\"reclaim_priority_order_verified\":");
            push_bool(out, r.reclaim_priority_order_verified);
            out.push_str(",\"user_memory_protection_verified\":");
            push_bool(out, r.user_memory_protection_verified);
            out.push_str(",\"compaction_budget_verified\":");
            push_bool(out, r.compaction_budget_verified);
            out.push_str(",\"safe_growth_guard_verified\":");
            push_bool(out, r.safe_growth_guard_verified);
            out.push_str(",\"promotion_integrity_verified\":");
            push_bool(out, r.promotion_integrity_verified);
            out.push_str(",\"codec_crc_verified\":");
            push_bool(out, r.codec_crc_verified);
            out.push_str(",\"detail\":\"");
            push_json_escape_strict(out, &r.detail);
            out.push_str("\"}");
        }
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

/// Streams `snapshot_retention_policy::selftest_json` + trailing newline directly into `out`.
pub fn write_snapshot_retention_selftest_json(
    out: &mut String,
    report: &SnapshotRetentionSelftestReport,
) {
    report.write_json_into(out);
    out.push('\n');
}

/// Extracts top-level `("available", "freq_mhz")` from `wifi::status_json()` with zero heap
/// allocation, skipping nested values and string literals so embedded strings cannot spoof keys.
pub fn parse_wifi_status_fields(raw_json: &str) -> (bool, u64) {
    let b = raw_json.as_bytes();
    let mut i = skip_ws(b, 0);
    if b.get(i) != Some(&b'{') {
        return (false, 0);
    }
    i += 1;
    let mut available = false;
    let mut freq_mhz = 0u64;
    while i < b.len() {
        i = skip_ws(b, i);
        if i >= b.len() || b[i] == b'}' {
            break;
        }
        if b[i] == b',' {
            i += 1;
            continue;
        }
        let Some((ks, ke, after_k)) = parse_json_str_span(b, i) else {
            break;
        };
        let key = &b[ks..ke];
        i = skip_ws(b, after_k);
        if b.get(i) != Some(&b':') {
            break;
        }
        i = skip_ws(b, i + 1);
        if key == b"available" {
            if let Some((val, next)) = parse_json_bool_at(b, i) {
                available = val;
                i = next;
            } else {
                i = skip_json_value(b, i);
            }
        } else if key == b"freq_mhz" {
            if let Some((val, next)) = parse_json_u64_at(b, i) {
                freq_mhz = val;
                i = next;
            } else {
                i = skip_json_value(b, i);
            }
        } else {
            i = skip_json_value(b, i);
        }
    }
    (available, freq_mhz)
}

/// Borrowed view of all fields emitted by `bluetooth_device_policy::status_json`.
#[derive(Clone, Copy, Debug)]
pub struct BluetoothPolicyKernelView<'a> {
    /// Cumulative query count.
    pub queries: u64,
    /// Policy generation counter.
    pub generation: u64,
    /// Radio enabled flag.
    pub radio_enabled: bool,
    /// Auto-reconnect flag.
    pub auto_reconnect: bool,
    /// Auto-switch to HFP on active voice calls.
    pub auto_switch_hfp_on_call: bool,
    /// Require MITM authentication for HID devices.
    pub require_mitm_for_hid: bool,
    /// Discoverable timeout ceiling in seconds.
    pub discoverable_timeout_secs: u16,
    /// Bonded device count.
    pub bonded_devices_count: usize,
    /// True when the lock screen is active.
    pub lock_screen_active: bool,
    /// True when global airgap mode is active.
    pub airgap_enabled: bool,
    /// True when Wi-Fi hardware is available.
    pub wifi_available: bool,
    /// Active Wi-Fi frequency in MHz.
    pub wifi_freq_mhz: u64,
    /// Active Wi-Fi band in GHz (`0`, `2`, `5`, or `6`).
    pub wifi_band_ghz: u8,
    /// True when VR streaming is active.
    pub vr_streaming_active: bool,
    /// True when hardware audio is muted.
    pub audio_muted: bool,
    /// Evaluated audio/coexistence decision.
    pub coex_decision: AudioCoexDecision,
    /// Most recent selftest report if executed.
    pub last_selftest: Option<&'a BtPolicySelftestReport>,
}

/// Streams `bluetooth_device_policy::status_json` + trailing newline directly into `out`.
pub fn write_bluetooth_policy_status_json(out: &mut String, v: &BluetoothPolicyKernelView<'_>) {
    out.reserve(1024);
    out.push_str("{\"ok\":true,\"queries\":");
    push_u64_dec(out, v.queries);
    out.push_str(",\"codec\":{\"magic\":\"CRNBLU01\",\"version\":");
    push_u64_dec(out, u64::from(BT_POLICY_VERSION));
    out.push_str(",\"generation\":");
    push_u64_dec(out, v.generation);
    out.push_str(
        "},\"security_invariants\":{\"lock_screen_pairing_blocked\":true,\"hid_keyboard_mitm_required\":true,\"zero_broadcast_bd_addr_rejected\":true,\"max_discoverable_timeout_secs\":",
    );
    push_u64_dec(out, u64::from(MAX_DISCOVERABLE_TIMEOUT_SECS));
    out.push_str(",\"plaintext_link_keys_persisted\":false},\"policy\":{\"radio_enabled\":");
    push_bool(out, v.radio_enabled);
    out.push_str(",\"auto_reconnect\":");
    push_bool(out, v.auto_reconnect);
    out.push_str(",\"auto_switch_hfp_on_call\":");
    push_bool(out, v.auto_switch_hfp_on_call);
    out.push_str(",\"require_mitm_for_hid\":");
    push_bool(out, v.require_mitm_for_hid);
    out.push_str(",\"discoverable_timeout_secs\":");
    push_u64_dec(out, u64::from(v.discoverable_timeout_secs));
    out.push_str(",\"bonded_devices_count\":");
    push_u64_dec(out, v.bonded_devices_count as u64);
    out.push_str("},\"live_environment\":{\"lock_screen_active\":");
    push_bool(out, v.lock_screen_active);
    out.push_str(",\"airgap_enabled\":");
    push_bool(out, v.airgap_enabled);
    out.push_str(",\"pairing_currently_permitted\":");
    push_bool(
        out,
        v.radio_enabled && !v.lock_screen_active && !v.airgap_enabled,
    );
    out.push_str(",\"wifi_available\":");
    push_bool(out, v.wifi_available);
    out.push_str(",\"wifi_freq_mhz\":");
    push_u64_dec(out, v.wifi_freq_mhz);
    out.push_str(",\"wifi_band_ghz\":");
    push_u64_dec(out, u64::from(v.wifi_band_ghz));
    out.push_str(",\"vr_streaming_active\":");
    push_bool(out, v.vr_streaming_active);
    out.push_str(",\"audio_muted\":");
    push_bool(out, v.audio_muted);
    out.push_str(",\"audio_profile\":\"");
    out.push_str(v.coex_decision.audio_profile.as_str());
    out.push_str("\",\"default_idle_audio_profile\":\"");
    out.push_str(BtAudioProfile::A2dpHighQuality.as_str());
    out.push_str("\",\"latency_mode\":\"");
    out.push_str(v.coex_decision.latency_mode.as_str());
    out.push_str("\",\"coex_warning\":\"");
    out.push_str(v.coex_decision.coex_warning.as_str());
    out.push_str("\"},\"last_selftest\":");
    match v.last_selftest {
        Some(r) => {
            out.push_str("{\"passed\":");
            push_bool(out, r.passed);
            out.push_str(",\"discoverable_lock_airgap_verified\":");
            push_bool(out, r.discoverable_lock_airgap_verified);
            out.push_str(",\"hid_keyboard_mitm_verified\":");
            push_bool(out, r.hid_keyboard_mitm_verified);
            out.push_str(",\"a2dp_hfp_lifecycle_verified\":");
            push_bool(out, r.a2dp_hfp_lifecycle_verified);
            out.push_str(",\"gamepad_coex_verified\":");
            push_bool(out, r.gamepad_coex_verified);
            out.push_str(",\"codec_crc_verified\":");
            push_bool(out, r.codec_crc_verified);
            out.push_str(",\"detail\":\"");
            push_json_escape_strict(out, &r.detail);
            out.push_str("\"}");
        }
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

/// Streams `bluetooth_device_policy::selftest_json` + trailing newline directly into `out`.
pub fn write_bluetooth_policy_selftest_json(out: &mut String, r: &BtPolicySelftestReport) {
    out.reserve(288 + r.detail.len());
    out.push_str("{\"ok\":");
    push_bool(out, r.passed);
    out.push_str(",\"passed\":");
    push_bool(out, r.passed);
    out.push_str(",\"discoverable_lock_airgap_verified\":");
    push_bool(out, r.discoverable_lock_airgap_verified);
    out.push_str(",\"hid_keyboard_mitm_verified\":");
    push_bool(out, r.hid_keyboard_mitm_verified);
    out.push_str(",\"a2dp_hfp_lifecycle_verified\":");
    push_bool(out, r.a2dp_hfp_lifecycle_verified);
    out.push_str(",\"gamepad_coex_verified\":");
    push_bool(out, r.gamepad_coex_verified);
    out.push_str(",\"codec_crc_verified\":");
    push_bool(out, r.codec_crc_verified);
    out.push_str(",\"detail\":\"");
    push_json_escape_strict(out, &r.detail);
    out.push_str("\"}\n");
}

/// Stack snapshot of one evaluated display for `color_management_policy::policy_json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorDisplayEvalView {
    /// Display numeric ID.
    pub display_id: u32,
    /// Display kind string.
    pub kind: &'static str,
    /// Active color space string.
    pub color_space: &'static str,
    /// Gamma in milligamma units.
    pub gamma_milli: u16,
    /// SDR white point in nits.
    pub sdr_white_nits: u16,
    /// Panel max luminance in nits.
    pub max_luminance_nits: u16,
    /// SDR white scale in permille.
    pub sdr_white_scale_permille: u16,
    /// Effective correlated color temperature in Kelvin.
    pub effective_kelvin: u16,
    /// Night-Light bypass reason label.
    pub bypass_reason: &'static str,
    /// Final RGB gain in permille.
    pub final_gain_permille: [u16; 3],
    /// Associated ICC profile hash.
    pub icc_profile_hash: u64,
}

/// Borrowed view of all fields emitted by `color_management_policy::policy_json`.
#[derive(Clone, Copy, Debug)]
pub struct ColorPolicyKernelView<'a> {
    /// Active Night-Light configuration.
    pub night_light: NightLightConfig,
    /// Current smoothed brightness percent.
    pub current_pct: u8,
    /// Current target brightness percent.
    pub target_pct: u8,
    /// User-selected target brightness percent.
    pub user_target_pct: u8,
    /// Default gamma in milligamma units.
    pub default_gamma_milli: u16,
    /// Total color policy evaluations.
    pub evaluations: u64,
    /// Evaluations that bypassed Night-Light.
    pub bypassed_evaluations: u64,
    /// Evaluated display slice.
    pub displays: &'a [ColorDisplayEvalView],
    /// Completed selftest runs.
    pub selftest_runs: u64,
    /// Most recent selftest report if executed.
    pub last_selftest: Option<ColorManagementSelftestReport>,
}

fn push_color_selftest_obj(out: &mut String, r: &ColorManagementSelftestReport) {
    out.push_str("{\"passed\":");
    push_bool(out, r.passed);
    out.push_str(",\"night_light_ramp_passed\":");
    push_bool(out, r.night_light_ramp_passed);
    out.push_str(",\"smart_bypass_passed\":");
    push_bool(out, r.smart_bypass_passed);
    out.push_str(",\"blackout_guard_passed\":");
    push_bool(out, r.blackout_guard_passed);
    out.push_str(",\"brightness_smoother_passed\":");
    push_bool(out, r.brightness_smoother_passed);
    out.push_str(",\"persistence_passed\":");
    push_bool(out, r.persistence_passed);
    out.push('}');
}

/// Streams `color_management_policy::policy_json` + trailing newline directly into `out`.
pub fn write_color_policy_status_json(out: &mut String, v: &ColorPolicyKernelView<'_>) {
    out.reserve(512 + v.displays.len().saturating_mul(256));
    out.push_str("{\"ok\":true,\"policy_wire_bytes\":");
    push_u64_dec(out, COLOR_POLICY_WIRE_BYTES as u64);
    out.push_str(",\"night_light\":{\"enabled\":");
    push_bool(out, v.night_light.enabled);
    out.push_str(",\"sunset_minute_of_day\":");
    push_u64_dec(out, u64::from(v.night_light.sunset_minute_of_day));
    out.push_str(",\"sunrise_minute_of_day\":");
    push_u64_dec(out, u64::from(v.night_light.sunrise_minute_of_day));
    out.push_str(",\"ramp_mins\":");
    push_u64_dec(out, u64::from(v.night_light.ramp_mins));
    out.push_str(",\"target_kelvin\":");
    push_u64_dec(out, u64::from(v.night_light.target_kelvin));
    out.push_str(",\"bypass_on_fullscreen_game\":");
    push_bool(out, v.night_light.bypass_on_fullscreen_game);
    out.push_str("},\"brightness\":{\"current_pct\":");
    push_u64_dec(out, u64::from(v.current_pct));
    out.push_str(",\"target_pct\":");
    push_u64_dec(out, u64::from(v.target_pct));
    out.push_str(",\"user_target_pct\":");
    push_u64_dec(out, u64::from(v.user_target_pct));
    out.push_str("},\"default_gamma_milli\":");
    push_u64_dec(out, u64::from(v.default_gamma_milli));
    out.push_str(",\"evaluations\":");
    push_u64_dec(out, v.evaluations);
    out.push_str(",\"bypassed_evaluations\":");
    push_u64_dec(out, v.bypassed_evaluations);
    out.push_str(",\"displays\":[");
    for (i, d) in v.displays.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        out.push_str("{\"display_id\":");
        push_u64_dec(out, u64::from(d.display_id));
        out.push_str(",\"kind\":\"");
        out.push_str(d.kind);
        out.push_str("\",\"color_space\":\"");
        out.push_str(d.color_space);
        out.push_str("\",\"gamma_milli\":");
        push_u64_dec(out, u64::from(d.gamma_milli));
        out.push_str(",\"sdr_white_nits\":");
        push_u64_dec(out, u64::from(d.sdr_white_nits));
        out.push_str(",\"max_luminance_nits\":");
        push_u64_dec(out, u64::from(d.max_luminance_nits));
        out.push_str(",\"sdr_white_scale_permille\":");
        push_u64_dec(out, u64::from(d.sdr_white_scale_permille));
        out.push_str(",\"effective_kelvin\":");
        push_u64_dec(out, u64::from(d.effective_kelvin));
        out.push_str(",\"bypass_reason\":\"");
        out.push_str(d.bypass_reason);
        out.push_str("\",\"final_gain_permille\":[");
        push_u64_dec(out, u64::from(d.final_gain_permille[0]));
        out.push(',');
        push_u64_dec(out, u64::from(d.final_gain_permille[1]));
        out.push(',');
        push_u64_dec(out, u64::from(d.final_gain_permille[2]));
        out.push_str("],\"icc_profile_hash\":");
        push_u64_dec(out, d.icc_profile_hash);
        out.push('}');
    }
    out.push_str("],\"selftest_runs\":");
    push_u64_dec(out, v.selftest_runs);
    out.push_str(",\"last_selftest\":");
    match &v.last_selftest {
        Some(r) => push_color_selftest_obj(out, r),
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

/// Streams `color_management_policy::selftest_json` + trailing newline directly into `out`.
pub fn write_color_policy_selftest_json(out: &mut String, report: &ColorManagementSelftestReport) {
    out.reserve(256);
    out.push_str("{\"ok\":");
    push_bool(out, report.passed);
    out.push_str(",\"report\":");
    push_color_selftest_obj(out, report);
    out.push_str("}\n");
}

/// Borrowed view of all fields emitted by `frame_pacer::status_json`.
#[derive(Clone, Copy, Debug)]
pub struct FramePacerKernelView<'a> {
    /// Safety margin in microseconds before vblank.
    pub margin_us: u64,
    /// Current glass LOD tier string.
    pub glass_lod_tier: &'a str,
    /// EMA render duration in microseconds.
    pub ema_render_us: u64,
    /// Rolling present latency statistics.
    pub stats: PresentLatencyStats,
    /// Active paced displays slice.
    pub displays: &'a [DisplayCadence],
    /// Most recent selftest report if executed.
    pub last_selftest: Option<FramePacerSelftestReport>,
}

fn push_frame_pacer_selftest_obj(out: &mut String, r: &FramePacerSelftestReport) {
    out.push_str("{\"passed\":");
    push_bool(out, r.passed);
    out.push_str(",\"edp_frames_in_1s\":");
    push_u64_dec(out, r.edp_frames_in_1s);
    out.push_str(",\"hdmi_frames_in_1s\":");
    push_u64_dec(out, r.hdmi_frames_in_1s);
    out.push_str(",\"raw_drag_samples\":");
    push_u64_dec(out, r.raw_drag_samples);
    out.push_str(",\"coalesced_drag_frames\":");
    push_u64_dec(out, r.coalesced_drag_frames);
    out.push_str(",\"lod_stepped_down\":");
    push_bool(out, r.lod_stepped_down);
    out.push_str(",\"lod_recovered_to_full\":");
    push_bool(out, r.lod_recovered_to_full);
    out.push_str(",\"p99_input_to_present_us\":");
    push_u64_dec(out, r.p99_input_to_present_us);
    out.push_str(",\"p99_budget_passed\":");
    push_bool(out, r.p99_budget_passed);
    out.push('}');
}

/// Streams `frame_pacer::status_json` + trailing newline directly into `out`.
pub fn write_frame_pacer_status_json(out: &mut String, v: &FramePacerKernelView<'_>) {
    out.reserve(640 + v.displays.len().saturating_mul(224));
    out.push_str("{\"ok\":true,\"margin_us\":");
    push_u64_dec(out, v.margin_us);
    out.push_str(",\"glass_lod_tier\":\"");
    push_json_escape_strict(out, v.glass_lod_tier);
    out.push_str("\",\"ema_render_us\":");
    push_u64_dec(out, v.ema_render_us);
    out.push_str(",\"p99_budget_us\":");
    push_u64_dec(out, P99_INPUT_TO_PRESENT_BUDGET_US);
    out.push_str(",\"telemetry_window_frames\":");
    push_u64_dec(out, TELEMETRY_WINDOW_FRAMES as u64);
    out.push_str(",\"telemetry\":{\"sample_count\":");
    push_u64_dec(out, v.stats.sample_count as u64);
    out.push_str(",\"p50_us\":");
    push_u64_dec(out, v.stats.p50_us);
    out.push_str(",\"p95_us\":");
    push_u64_dec(out, v.stats.p95_us);
    out.push_str(",\"p99_us\":");
    push_u64_dec(out, v.stats.p99_us);
    out.push_str(",\"max_us\":");
    push_u64_dec(out, v.stats.max_us);
    out.push_str(",\"mean_us\":");
    push_u64_dec(out, v.stats.mean_us);
    out.push_str(",\"total_frames\":");
    push_u64_dec(out, v.stats.total_frames);
    out.push_str(",\"missed_vblanks\":");
    push_u64_dec(out, v.stats.missed_vblanks);
    out.push_str(",\"raw_input_events\":");
    push_u64_dec(out, v.stats.raw_input_events);
    out.push_str(",\"coalesced_frames\":");
    push_u64_dec(out, v.stats.coalesced_frames);
    out.push_str(",\"lod_downgrades\":");
    push_u64_dec(out, v.stats.lod_downgrades);
    out.push_str(",\"lod_upgrades\":");
    push_u64_dec(out, v.stats.lod_upgrades);
    out.push_str(",\"p99_budget_passed\":");
    push_bool(out, v.stats.p99_budget_passed);
    out.push_str("},\"displays\":[");
    for (i, d) in v.displays.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        let spec = d.spec();
        out.push_str("{\"display_id\":");
        push_u64_dec(out, u64::from(spec.id.0));
        out.push_str(",\"connector\":\"");
        push_json_escape_strict(out, &spec.connector);
        out.push_str("\",\"refresh_mhz\":");
        push_u64_dec(out, u64::from(spec.refresh_mhz));
        out.push_str(",\"vrr_range_mhz\":");
        match spec.vrr_range_mhz {
            Some([lo, hi]) => {
                out.push('[');
                push_u64_dec(out, u64::from(lo));
                out.push(',');
                push_u64_dec(out, u64::from(hi));
                out.push(']');
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"frame_budget_us\":");
        push_u64_dec(out, d.frame_budget_us());
        out.push_str(",\"presented_frames\":");
        push_u64_dec(out, d.presented_frames());
        out.push_str(",\"missed_vblanks\":");
        push_u64_dec(out, d.missed_vblanks());
        out.push_str(",\"last_present_us\":");
        push_opt_u64(out, d.last_present_us());
        out.push_str(",\"next_vblank_us\":");
        push_u64_dec(out, d.next_vblank_us());
        out.push('}');
    }
    out.push_str("],\"last_selftest\":");
    match &v.last_selftest {
        Some(r) => push_frame_pacer_selftest_obj(out, r),
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

/// Streams `frame_pacer::selftest_json` + trailing newline directly into `out`.
pub fn write_frame_pacer_selftest_json(out: &mut String, report: &FramePacerSelftestReport) {
    out.reserve(288);
    out.push_str("{\"ok\":");
    push_bool(out, report.passed);
    out.push_str(",\"report\":");
    push_frame_pacer_selftest_obj(out, report);
    out.push_str("}\n");
}

/// Borrowed view of one removable stick row for `volume_health_status::health_json`.
#[derive(Clone, Copy, Debug)]
pub struct StickRowView<'a> {
    /// Volume identifier (e.g. `"vol1"`).
    pub vol: &'a str,
    /// Human-readable stick title.
    pub title: &'a str,
    /// True when mounted/open.
    pub open: bool,
    /// True when eject/close is in progress.
    pub ends: bool,
    /// Optional read-only downgrade reason.
    pub read_only_reason: Option<&'a str>,
}

/// Borrowed view of all fields emitted by `volume_health_status::health_json`.
#[derive(Clone, Copy, Debug)]
pub struct VolumeHealthKernelView<'a> {
    /// Cumulative health query count.
    pub queries: u64,
    /// Policy generation counter.
    pub policy_generation: u64,
    /// Number of policy rules.
    pub policy_rules: usize,
    /// True when ESP is mounted.
    pub esp_mounted: bool,
    /// Active UEFI boot slot label.
    pub active_slot: &'a str,
    /// Total ESP capacity in bytes when mounted.
    pub esp_total_bytes: Option<u64>,
    /// Mounted FAT32 data volume mount labels.
    pub fat32_data_mounts: &'a [String],
    /// Mounted NTFS volume count.
    pub ntfs_volume_count: usize,
    /// NTFS summary line.
    pub ntfs_summary: &'a str,
    /// True when removable stick controller is busy.
    pub sticks_busy: bool,
    /// Open removable stick volume names.
    pub open_volumes: &'a [String],
    /// Removable stick rows.
    pub stick_rows: &'a [StickRowView<'a>],
    /// Most recent selftest report if executed.
    pub last_selftest: Option<&'a VolumeHealthSelftestReport>,
}

/// Streams `volume_health_status::health_json` + trailing newline directly into `out`.
pub fn write_volume_health_status_json(out: &mut String, v: &VolumeHealthKernelView<'_>) {
    out.reserve(
        512 + v.ntfs_summary.len()
            + v.fat32_data_mounts.len().saturating_mul(24)
            + v.open_volumes.len().saturating_mul(16)
            + v.stick_rows.len().saturating_mul(128),
    );
    out.push_str("{\"ok\":true,\"queries\":");
    push_u64_dec(out, v.queries);
    out.push_str(",\"policy\":{\"magic\":\"CRNVHL01\",\"version\":");
    push_u64_dec(out, u64::from(VOLUME_POLICY_VERSION));
    out.push_str(",\"generation\":");
    push_u64_dec(out, v.policy_generation);
    out.push_str(",\"rules\":");
    push_u64_dec(out, v.policy_rules as u64);
    out.push_str("},\"esp\":{\"mounted\":");
    push_bool(out, v.esp_mounted);
    out.push_str(",\"active_slot\":\"");
    push_json_escape_strict(out, v.active_slot);
    out.push_str("\",\"total_bytes\":");
    push_opt_u64(out, v.esp_total_bytes);
    out.push_str(",\"requires_system_update_for_rw\":true},\"fat32_data_mounts\":[");
    for (i, mount) in v.fat32_data_mounts.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        out.push('"');
        push_json_escape_strict(out, mount);
        out.push('"');
    }
    out.push_str("],\"ntfs\":{\"volume_count\":");
    push_u64_dec(out, v.ntfs_volume_count as u64);
    out.push_str(",\"summary\":\"");
    push_json_escape_strict(out, v.ntfs_summary);
    out.push_str("\"},\"removable_sticks\":{\"busy\":");
    push_bool(out, v.sticks_busy);
    out.push_str(",\"open_volumes\":[");
    for (i, vol) in v.open_volumes.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        out.push('"');
        push_json_escape_strict(out, vol);
        out.push('"');
    }
    out.push_str("],\"rows\":[");
    for (i, row) in v.stick_rows.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        out.push_str("{\"vol\":\"");
        push_json_escape_strict(out, row.vol);
        out.push_str("\",\"title\":\"");
        push_json_escape_strict(out, row.title);
        out.push_str("\",\"open\":");
        push_bool(out, row.open);
        out.push_str(",\"ends\":");
        push_bool(out, row.ends);
        out.push_str(",\"read_only_reason\":");
        push_opt_json_str(out, row.read_only_reason);
        out.push('}');
    }
    out.push_str("]},\"last_selftest\":");
    match v.last_selftest {
        Some(r) => {
            out.push_str("{\"passed\":");
            push_bool(out, r.passed);
            out.push_str(",\"ntfs_hibernated_downgraded\":");
            push_bool(out, r.ntfs_hibernated_downgraded);
            out.push_str(",\"esp_privilege_enforced\":");
            push_bool(out, r.esp_privilege_enforced);
            out.push_str(",\"safe_eject_verified\":");
            push_bool(out, r.safe_eject_verified);
            out.push_str(",\"surprise_removal_dirty_verified\":");
            push_bool(out, r.surprise_removal_dirty_verified);
            out.push_str(",\"io_degrade_verified\":");
            push_bool(out, r.io_degrade_verified);
            out.push_str(",\"codec_crc_verified\":");
            push_bool(out, r.codec_crc_verified);
            out.push_str(",\"probes_denied\":");
            push_u64_dec(out, r.probes_denied as u64);
            out.push_str(",\"detail\":\"");
            push_json_escape_strict(out, &r.detail);
            out.push_str("\"}");
        }
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

/// Streams `volume_health_status::selftest_json` + trailing newline directly into `out`.
pub fn write_volume_health_selftest_json(out: &mut String, report: &VolumeHealthSelftestReport) {
    report.write_json_into(out);
    out.push('\n');
}

/// Streams `dnd_transfer_policy::status_json` + trailing newline directly into `out`.
pub fn write_dnd_policy_status_json(
    out: &mut String,
    selftest_runs: u64,
    last_summary: Option<DndSelftestSummary>,
) {
    let defaults = DndGlobalPolicy::default();
    out.reserve(768);
    out.push_str(
        "{\"ok\":true,\"ledger_format\":\"CRNDRG01\",\"default_container_policy\":\"disabled\",\"host_brokered_cross_container\":true,\"defaults\":{\"dnd_enabled\":",
    );
    push_bool(out, defaults.dnd_enabled);
    out.push_str(",\"abort_on_lock_screen\":");
    push_bool(out, defaults.abort_on_lock_screen);
    out.push_str(",\"require_owner_confirm_cross_container\":");
    push_bool(out, defaults.require_owner_confirm_cross_container);
    out.push_str(",\"require_owner_confirm_executable\":");
    push_bool(out, defaults.require_owner_confirm_executable);
    out.push_str(",\"max_files_per_drop\":");
    push_u64_dec(out, defaults.max_files_per_drop as u64);
    out.push_str(",\"max_single_file_bytes\":");
    push_u64_dec(out, defaults.max_single_file_bytes);
    out.push_str(",\"max_total_drop_bytes\":");
    push_u64_dec(out, defaults.max_total_drop_bytes);
    out.push_str("},\"hard_limits\":{\"max_files_per_drop\":");
    push_u64_dec(out, MAX_FILES_PER_DROP_LIMIT as u64);
    out.push_str(",\"max_single_file_bytes\":");
    push_u64_dec(out, MAX_SINGLE_FILE_LIMIT_BYTES);
    out.push_str(",\"max_total_drop_bytes\":");
    push_u64_dec(out, MAX_TOTAL_DROP_LIMIT_BYTES);
    out.push_str(",\"max_container_policies\":");
    push_u64_dec(out, MAX_CONTAINER_DND_POLICIES as u64);
    out.push_str("},\"directions\":[");
    for (i, d) in DndDirectionPolicy::ALL.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(d.as_str());
        out.push('"');
    }
    out.push_str("],\"selftest\":{\"runs\":");
    push_u64_dec(out, selftest_runs);
    match last_summary {
        Some(s) => {
            out.push_str(",\"successful_drops\":");
            push_u64_dec(out, u64::from(s.successful_drops));
            out.push_str(",\"blocked_sniff_and_replays\":");
            push_u64_dec(out, u64::from(s.blocked_sniff_and_replays));
            out.push_str(",\"blocked_disguised_payloads\":");
            push_u64_dec(out, u64::from(s.blocked_disguised_payloads));
            out.push_str(",\"blocked_unsafe_filenames\":");
            push_u64_dec(out, u64::from(s.blocked_unsafe_filenames));
            out.push_str(",\"revocations\":");
            push_u64_dec(out, u64::from(s.revocations));
            out.push_str(",\"ledger_checks\":");
            push_u64_dec(out, u64::from(s.ledger_checks));
            out.push_str("}}\n");
        }
        None => out.push_str(",\"last\":null}}\n"),
    }
}

/// Streams `dnd_transfer_policy::selftest_json` + trailing newline directly into `out`.
pub fn write_dnd_policy_selftest_json(out: &mut String, runs: u64, summary: DndSelftestSummary) {
    out.reserve(256);
    out.push_str("{\"ok\":true,\"selftest_runs\":");
    push_u64_dec(out, runs);
    out.push_str(",\"successful_drops\":");
    push_u64_dec(out, u64::from(summary.successful_drops));
    out.push_str(",\"blocked_sniff_and_replays\":");
    push_u64_dec(out, u64::from(summary.blocked_sniff_and_replays));
    out.push_str(",\"blocked_disguised_payloads\":");
    push_u64_dec(out, u64::from(summary.blocked_disguised_payloads));
    out.push_str(",\"blocked_unsafe_filenames\":");
    push_u64_dec(out, u64::from(summary.blocked_unsafe_filenames));
    out.push_str(",\"revocations\":");
    push_u64_dec(out, u64::from(summary.revocations));
    out.push_str(",\"ledger_checks\":");
    push_u64_dec(out, u64::from(summary.ledger_checks));
    out.push_str("}\n");
}

/// Appends the closed-home notice body for `ended_programs::panels` without clearing `out`.
pub fn append_closed_home_text_into(why: &str, out: &mut String) {
    const SUFFIX: &str = " A temporary session opens without these files and keeps no changes.";
    out.reserve(why.len() + SUFFIX.len());
    out.push_str(why);
    out.push_str(SUFFIX);
}

/// Formats the closed-home notice body for `ended_programs::panels` without `core::fmt`.
pub fn write_closed_home_text_into(why: &str, out: &mut String) {
    out.clear();
    append_closed_home_text_into(why, out);
}

/// Appends the waiting-for-memory title for `ended_programs::panels` without clearing `out`.
pub fn append_waiting_title_into(name: &str, out: &mut String) {
    const SUFFIX: &str = " stands still";
    out.reserve(name.len() + SUFFIX.len());
    out.push_str(name);
    out.push_str(SUFFIX);
}

/// Formats the waiting-for-memory title for `ended_programs::panels` without `core::fmt`.
pub fn write_waiting_title_into(name: &str, out: &mut String) {
    out.clear();
    append_waiting_title_into(name, out);
}

/// Appends the early-exit container reason for `ended_programs::launch_ended` without clearing
/// `out`.
pub fn append_container_early_exit_reason_into(name: &str, out: &mut String) {
    const PREFIX: &str = "Linux container '";
    const SUFFIX: &str = "' exited with status 14: ended before a frame";
    out.reserve(PREFIX.len() + name.len() + SUFFIX.len());
    out.push_str(PREFIX);
    out.push_str(name);
    out.push_str(SUFFIX);
}

/// Formats the early-exit container reason for `ended_programs::launch_ended` without `core::fmt`.
pub fn write_container_early_exit_reason_into(name: &str, out: &mut String) {
    out.clear();
    append_container_early_exit_reason_into(name, out);
}

/// Failure returned by [`decode_hex_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeHexError {
    /// Non-whitespace input contained an odd number of hex nibbles.
    OddLength,
    /// Encountered a non-hex ASCII byte.
    InvalidByte(u8),
}

#[inline]
fn hex_nibble(c: u8) -> Result<u8, DecodeHexError> {
    match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        b'A'..=b'F' => Ok(c - b'A' + 10),
        other => Err(DecodeHexError::InvalidByte(other)),
    }
}

/// Decodes ASCII hexadecimal characters (ignoring ASCII whitespace) directly into `out` in a
/// single streaming pass with zero intermediate whitespace-stripped buffer.
pub fn decode_hex_into(hex: &str, out: &mut Vec<u8>) -> Result<(), DecodeHexError> {
    out.clear();
    out.reserve(hex.len() / 2);
    let mut hi: u8 = 0;
    let mut has_hi = false;
    for b in hex.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        let nib = hex_nibble(b)?;
        if has_hi {
            out.push((hi << 4) | nib);
            has_hi = false;
        } else {
            hi = nib;
            has_hi = true;
        }
    }
    if has_hi {
        out.clear();
        return Err(DecodeHexError::OddLength);
    }
    Ok(())
}

/// Computes the exact number of `Part` slices a `ChunkReader` will enqueue for `lengths` given
/// NVMe piece size `piece`, avoiding repeated `Vec` reallocations during multi-GiB restores.
#[inline]
pub fn total_chunk_parts(lengths: impl Iterator<Item = usize>, piece: usize) -> usize {
    if piece == 0 {
        return 0;
    }
    let mut total = 0usize;
    for len in lengths {
        if len > 0 {
            total = total.saturating_add(len.div_ceil(piece));
        }
    }
    total
}

/// Computes the initial top-left window placement clamped inside the desktop work area.
#[inline]
pub fn compute_first_window_place(
    step: f32,
    width: f32,
    height: f32,
    area_w: f32,
    area_h: f32,
    top_bar_h: f32,
) -> (f32, f32) {
    (
        step.min(area_w - width).max(0.0),
        step.min(top_bar_h + area_h - height).max(top_bar_h),
    )
}

/// Evaluates whether two primary button presses qualify as a title-bar double-press (`< 400 ms`
/// and `<= 6 px` Chebyshev drift).
#[inline]
pub fn is_double_press_hit(last: Option<(u64, (u32, u32))>, now_ns: u64, pos: (u32, u32)) -> bool {
    last.is_some_and(|(at, (old_x, old_y))| {
        now_ns.checked_sub(at).is_some_and(|dt| dt < 400_000_000)
            && pos.0.abs_diff(old_x).max(pos.1.abs_diff(old_y)) <= 6
    })
}
