#![forbid(unsafe_code)]
//! Pure-safe, zero-allocation hot-path formatters, validators, and JSON streamers for CranOS
//! bare-metal kernel policy/arbiter endpoints (`boot_driver_guard`, `measured_boot_policy`,
//! `llm_runtime_policy`, `gpu_queue_arbiter`, `io_qos_scheduler`, `media_codec_arbiter`,
//! `resource_quota`, `perf_profiler_policy`), ACPI table auditing (`acpi.rs`), NVMe controller &
//! bulk helpers (`nvme/controller.rs`, `nvme/bulk.rs`), and snapshot store creation status
//! (`vm_snapshot_store/create.rs`).

use alloc::string::String;
use core::fmt::Write as _;

use crate::boot_driver_guard::{
    AdmissionOperation, AutonomousDevPolicy, BOOT_DRIVER_GUARD_ABI_VERSION,
    BootGuardSelftestReport, DeviceClassification, GuardDenial, GuardStats, PolicyAuditReceipt,
};
use crate::gpu_queue_arbiter::{
    DESKTOP_SLICE_US, GPU_ARBITER_VERSION, GpuArbiterPolicy, GpuArbiterSelftestReport,
};
use crate::io_qos_scheduler::{IO_QOS_VERSION, IoQosPolicy, IoQosSelftestReport, QosTelemetry};
use crate::llm_runtime_policy::{
    ComputeSliceBudget, IDLE_MAX_STEP_BUDGET_US, LLM_POLICY_VERSION, LlmPolicySelftestReport,
    MAX_DRAFT_DEPTH, MIN_DRAFT_DEPTH, THERMAL_BACKOFF_START_C, THERMAL_HARD_PAUSE_C,
    THERMAL_RESUME_BELOW_C, VENUS_MAX_STEP_BUDGET_US, VR_MAX_STEP_BUDGET_US,
};
use crate::measured_boot_policy::{
    DIGEST_LEN, MAX_BOOT_EVENTS, MEASURED_BOOT_VERSION, MeasuredBootSelftestReport,
    MeasurementEvent, PCR_COUNT, PcrBank, PcrSlot,
};
use crate::media_codec_arbiter::{
    EngineDirection, MEDIA_CODEC_VERSION, MediaArbiterSelftestReport, MediaCodecPolicy,
    MediaSiliconProfile, VideoCodec,
};
use crate::openai_sse::{push_json_escape_loose, push_json_escape_strict};
use crate::perf_profiler_policy::{
    PERF_POLICY_VERSION, PerfProfilerSelftestReport, SPAN_RING_CAPACITY, SpanSample, SubsystemStats,
};
use crate::resource_quota::{HostCapacity, QuotaSelftestSummary, RebalanceReport, WorkloadClass};
use crate::snapshot_store_init::{CreateActivity, StoreInitPhase};

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

#[inline]
fn push_hex_u8(out: &mut String, v: u8) {
    let bytes = [HEX_LOWER[(v >> 4) as usize], HEX_LOWER[(v & 0x0F) as usize]];
    if let Ok(s) = core::str::from_utf8(&bytes) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u32(out: &mut String, v: u32) {
    let bytes = [
        HEX_LOWER[((v >> 28) & 0x0F) as usize],
        HEX_LOWER[((v >> 24) & 0x0F) as usize],
        HEX_LOWER[((v >> 20) & 0x0F) as usize],
        HEX_LOWER[((v >> 16) & 0x0F) as usize],
        HEX_LOWER[((v >> 12) & 0x0F) as usize],
        HEX_LOWER[((v >> 8) & 0x0F) as usize],
        HEX_LOWER[((v >> 4) & 0x0F) as usize],
        HEX_LOWER[(v & 0x0F) as usize],
    ];
    if let Ok(s) = core::str::from_utf8(&bytes) {
        out.push_str(s);
    }
}

#[inline]
fn push_hex_u64(out: &mut String, v: u64) {
    push_hex_u32(out, (v >> 32) as u32);
    push_hex_u32(out, v as u32);
}

/// Appends 64 lowercase hexadecimal characters for a 32-byte digest directly into `out`.
#[inline]
pub fn push_hex_32(out: &mut String, bytes: &[u8; 32]) {
    let mut buf = [0u8; 64];
    for (i, &b) in bytes.iter().enumerate() {
        buf[i * 2] = HEX_LOWER[(b >> 4) as usize];
        buf[i * 2 + 1] = HEX_LOWER[(b & 0x0F) as usize];
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

/// Parses a 64-character hex string (with optional `0x` prefix and surrounding whitespace) into
/// `[u8; 32]` with zero heap allocations.
pub fn parse_hex_32(text: &str) -> Option<[u8; 32]> {
    let trimmed = text.trim();
    let hex = trimmed.strip_prefix("0x").unwrap_or(trimmed).as_bytes();
    if hex.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    let (pairs, _) = hex.as_chunks::<2>();
    for (slot, &[hi_b, lo_b]) in out.iter_mut().zip(pairs.iter()) {
        let hi = decode_hex_nibble(hi_b)?;
        let lo = decode_hex_nibble(lo_b)?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

#[inline]
const fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[inline]
fn push_opt_u8(out: &mut String, val: Option<u8>) {
    match val {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
}

#[inline]
fn push_slice_u16_json(out: &mut String, vals: &[u16]) {
    out.push('[');
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push(']');
}

#[inline]
fn push_slice_usize_json(out: &mut String, vals: &[usize]) {
    out.push('[');
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push(']');
}

#[inline]
fn push_slice_u64_json(out: &mut String, vals: &[u64]) {
    out.push('[');
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{v}");
    }
    out.push(']');
}

// ---------------------------------------------------------------------------
// 1. ACPI table auditing (`acpi.rs`)
// ---------------------------------------------------------------------------

/// Filters raw ACPI header bytes to printable ASCII (`0x20..=0x7E`) and trims surrounding spaces
/// directly inside caller-owned `buf`, matching `acpi.rs::audit_tables_report` byte-for-byte with
/// zero heap allocations.
pub fn clean_acpi_ascii_into<'a>(raw: &[u8], buf: &'a mut [u8; 16]) -> &'a str {
    let mut len = 0usize;
    for &b in raw {
        if (0x20..=0x7E).contains(&b) && len < buf.len() {
            buf[len] = b;
            len += 1;
        }
    }
    let s = core::str::from_utf8(&buf[..len]).unwrap_or("");
    s.trim()
}

/// Borrowed ACPI SDT table entry audited by [`write_acpi_audit_row_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcpiTableAuditRow {
    pub signature: [u8; 4],
    pub revision: u8,
    pub length: u32,
    pub phys_addr: u64,
    pub oem_id: [u8; 6],
    pub oem_table_id: [u8; 8],
    pub checksum_ok: bool,
}

/// Streams the header line of `acpi::audit_tables_report()` directly into `out`.
pub fn write_acpi_audit_header_into(
    out: &mut String,
    revision: u8,
    oem_id: &[u8; 6],
    rsdp_addr: u64,
) {
    let mut oem_buf = [0u8; 16];
    let oem = clean_acpi_ascii_into(oem_id, &mut oem_buf);
    let _ = writeln!(
        out,
        "ACPI RSDP rev={revision} oem='{oem}' @ {rsdp_addr:#x}:"
    );
}

/// Streams a single ACPI table audit row directly into `out`, tracking `ssdt_idx` identically to
/// `acpi::audit_tables_report()`.
pub fn write_acpi_audit_row_into(out: &mut String, row: &AcpiTableAuditRow, ssdt_idx: &mut usize) {
    let mut sig_buf = [0u8; 16];
    let mut oem_buf = [0u8; 16];
    let mut tid_buf = [0u8; 16];
    let raw_sig = clean_acpi_ascii_into(&row.signature, &mut sig_buf);
    let t_oem = clean_acpi_ascii_into(&row.oem_id, &mut oem_buf);
    let tid = clean_acpi_ascii_into(&row.oem_table_id, &mut tid_buf);

    let mut ssdt_label = [0u8; 16];
    let sig_str = if raw_sig == "SSDT" {
        let idx = *ssdt_idx;
        *ssdt_idx += 1;
        format_ssdt_label_into(idx, &mut ssdt_label)
    } else {
        raw_sig
    };

    let _ = writeln!(
        out,
        "  {sig_str:<8} rev={} len={:<6} @ {:#x} oem='{t_oem}/{tid}' csum={}",
        row.revision,
        row.length,
        row.phys_addr,
        if row.checksum_ok { "OK" } else { "BAD" },
    );
}

fn format_ssdt_label_into(idx: usize, buf: &mut [u8; 16]) -> &str {
    buf[0..5].copy_from_slice(b"SSDT[");
    let mut pos = 5usize;
    let mut digits = [0u8; 10];
    let mut n = idx;
    let mut dlen = 0usize;
    if n == 0 {
        digits[0] = b'0';
        dlen = 1;
    } else {
        while n > 0 && dlen < digits.len() {
            digits[dlen] = b'0' + (n % 10) as u8;
            n /= 10;
            dlen += 1;
        }
    }
    for i in (0..dlen).rev() {
        if pos < buf.len() - 1 {
            buf[pos] = digits[i];
            pos += 1;
        }
    }
    if pos < buf.len() {
        buf[pos] = b']';
        pos += 1;
    }
    core::str::from_utf8(&buf[..pos]).unwrap_or("SSDT[?]")
}

/// Streams the summary footer line of `acpi::audit_tables_report()` directly into `out`.
pub fn write_acpi_audit_summary_into(out: &mut String, total_tables: usize, bad_csum: usize) {
    let _ = writeln!(
        out,
        "  Summary: {total_tables} tables audited, {bad_csum} checksum errors"
    );
}

// ---------------------------------------------------------------------------
// 2. NVMe controller identity/geometry & bulk helpers (`nvme/controller.rs`, `nvme/bulk.rs`)
// ---------------------------------------------------------------------------

/// Extracts borrowed `(serial, model)` slices from an NVMe Identify Controller reply with zero
/// heap allocations, matching `nvme::controller::identity()` identically (`"NVMe SSD"` fallback).
pub fn nvme_identity_slices(reply: &[u8]) -> (&str, &str) {
    let serial = reply
        .get(4..24)
        .and_then(|s| core::str::from_utf8(s).ok())
        .map_or("", str::trim);
    let raw_model = reply
        .get(24..64)
        .and_then(|s| core::str::from_utf8(s).ok())
        .map_or("", str::trim);
    let model = if raw_model.is_empty() {
        "NVMe SSD"
    } else {
        raw_model
    };
    (serial, model)
}

/// Checks whether an NVMe Identify Controller reply matches expected `(serial, model)` without
/// allocating temporary `String`s.
#[inline]
pub fn nvme_identity_matches(reply: &[u8], expected_serial: &str, expected_model: &str) -> bool {
    let (serial, model) = nvme_identity_slices(reply);
    serial == expected_serial && model == expected_model
}

/// Parses `(sector_size, total_sectors)` from an NVMe Identify Namespace reply fail-closed.
pub fn nvme_namespace_geometry(reply: &[u8]) -> Option<(usize, u64)> {
    let head: [u8; 8] = reply.get(..8)?.try_into().ok()?;
    let sectors = u64::from_le_bytes(head);
    let format = usize::from(*reply.get(26)? & 0x0F);
    let shift = *reply.get(128 + format * 4 + 2)?;
    (sectors != 0 && (9..=12).contains(&shift)).then(|| (1usize << shift, sectors))
}

/// Computes the page-aligned bulk transfer piece size for `nvme/bulk.rs`.
#[inline]
pub const fn nvme_bulk_piece_bytes(
    max_xfer_bytes: usize,
    piece_limit: usize,
    page_size: usize,
) -> usize {
    if page_size == 0 {
        return 0;
    }
    let bounded = if max_xfer_bytes < piece_limit {
        max_xfer_bytes
    } else {
        piece_limit
    };
    (bounded / page_size) * page_size
}

/// Validates sector alignment and piece bounds for a bulk NVMe transfer.
#[inline]
pub const fn nvme_bulk_transfer_valid(at: u64, len: usize, sector: usize, piece: usize) -> bool {
    sector != 0
        && len != 0
        && len <= piece
        && at.is_multiple_of(sector as u64)
        && len.is_multiple_of(sector)
}

/// Computes the concurrency share for the second NVMe queue given urgency and foreground activity.
#[inline]
pub const fn nvme_bulk_share(
    urgent: bool,
    others_working: bool,
    places: usize,
    places_later: usize,
) -> usize {
    if urgent {
        places
    } else if others_working {
        1
    } else {
        places_later
    }
}

// ---------------------------------------------------------------------------
// 3. Snapshot store creation unmounted status JSON (`vm_snapshot_store/create.rs`)
// ---------------------------------------------------------------------------

/// Streams `/vm/snapshots` unmounted JSON status directly into `out`, matching
/// `vm_snapshot_store::create::unmounted_status_json()` byte-for-byte.
pub fn write_snapshot_unmounted_status_json_into(
    out: &mut String,
    phase: &StoreInitPhase,
    activity: CreateActivity,
) {
    match phase {
        StoreInitPhase::Idle => {
            out.push_str("{\"mounted\":false,\"state\":\"idle\",\"slots\":[]}");
        }
        StoreInitPhase::Creating {
            done_bytes,
            total_bytes,
            paused,
        } => {
            let _ = write!(
                out,
                "{{\"mounted\":false,\"state\":\"creating\",\"done_mib\":{},\"total_mib\":{},\"paused\":{},\"activity\":\"{}\",\"slots\":[]}}",
                done_bytes >> 20,
                total_bytes >> 20,
                paused,
                activity.as_str(),
            );
        }
        StoreInitPhase::Ready { capacity_bytes } => {
            let _ = write!(
                out,
                "{{\"mounted\":false,\"state\":\"opening\",\"capacity_mib\":{},\"slots\":[]}}",
                capacity_bytes >> 20,
            );
        }
        StoreInitPhase::Unavailable { message } => {
            let _ = write!(
                out,
                "{{\"mounted\":false,\"state\":\"unavailable\",\"message\":{message:?},\"slots\":[]}}",
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Boot driver guard endpoints (`boot_driver_guard.rs`)
// ---------------------------------------------------------------------------

/// Hardware environment snapshot for `GET /drivers/policy/status`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootGuardHardwareView<'a> {
    pub iommu_hw_present: bool,
    pub iommu_pci_isolatable: bool,
    pub iommu_quarantined: bool,
    pub watchdog_kind: &'a str,
    pub watchdog_bdf: Option<(u8, u8, u8)>,
    pub watchdog_armed: bool,
    pub boot_slots_mounted: bool,
    pub active_slot: &'a str,
}

impl BootGuardHardwareView<'_> {
    /// Returns `true` when either a PCI-backed (`watchdog_bdf`) or platform ACPI/MMIO
    /// (`watchdog_kind` other than `""` / `"none"`) hardware watchdog is present.
    #[inline]
    pub const fn watchdog_present(&self) -> bool {
        self.watchdog_bdf.is_some() || !matches!(self.watchdog_kind.as_bytes(), b"" | b"none")
    }
}

fn append_boot_guard_selftest_report(out: &mut String, report: &BootGuardSelftestReport) {
    let _ = write!(
        out,
        "{{\"passed\":{},\"classifications_verified\":{},\"adversarial_probes_tested\":{},\"adversarial_probes_denied\":{},\"unauthorized_admissions\":{},\"policy_corruptions\":{},\"ledger_roundtrip_verified\":{},\"audit_chain_verified\":{},\"audit_receipts_recorded\":{}}}",
        report.passed,
        report.classifications_verified,
        report.adversarial_probes_tested,
        report.adversarial_probes_denied,
        report.unauthorized_admissions,
        report.policy_corruptions,
        report.ledger_roundtrip_verified,
        report.audit_chain_verified,
        report.audit_receipts_recorded,
    );
}

/// Streams `GET /drivers/policy/status` directly into `out` byte-for-byte with zero intermediate
/// allocations.
pub fn write_boot_driver_guard_status_json_into(
    out: &mut String,
    policy: &AutonomousDevPolicy,
    hw: &BootGuardHardwareView<'_>,
    stats: &GuardStats,
    audit_head_hash: &[u8; 32],
    selftest_runs: u64,
    last_selftest: Option<&BootGuardSelftestReport>,
) {
    let ledger_crc32 = policy.ledger_crc32().unwrap_or(0);
    out.push_str("{\"ok\":true,\"abi_version\":\"0x");
    push_hex_u64(out, BOOT_DRIVER_GUARD_ABI_VERSION);
    let _ = write!(
        out,
        "\",\"policy\":{{\"version\":{},\"ledger_magic\":\"CRNPOL01\",\"ledger_crc32\":\"0x",
        policy.policy_version,
    );
    push_hex_u32(out, ledger_crc32);
    let _ = write!(
        out,
        "\",\"peripheral_mode\":\"{}\",\"managed_device_mode\":\"{}\",\"boot_critical_mode\":\"{}\",\"max_concurrent_trials\":{},\"min_adversarial_probes\":{},\"min_fault_recovery_cycles\":{},\"receipt_max_age_secs\":{},\"require_iommu_for_dma\":{},\"require_hw_watchdog_when_present\":{},\"block_immutable_recovery_writes\":{}}},\"hardware\":{{\"iommu_hw_present\":{},\"iommu_pci_isolatable\":{},\"iommu_quarantined\":{},\"watchdog_kind\":\"",
        policy.peripheral_mode.as_str(),
        policy.managed_device_mode.as_str(),
        policy.boot_critical_mode.as_str(),
        policy.max_concurrent_trials,
        policy.min_adversarial_probes,
        policy.min_fault_recovery_cycles,
        policy.receipt_max_age_secs,
        policy.require_iommu_for_dma,
        policy.require_hw_watchdog_when_present,
        policy.block_immutable_recovery_writes,
        hw.iommu_hw_present,
        hw.iommu_pci_isolatable,
        hw.iommu_quarantined,
    );
    push_json_escape_loose(out, hw.watchdog_kind);
    let _ = write!(
        out,
        "\",\"watchdog_present\":{},\"watchdog_armed\":{},\"watchdog_bdf\":",
        hw.watchdog_present(),
        hw.watchdog_armed,
    );
    match hw.watchdog_bdf {
        Some((bus, dev, func)) => {
            out.push('"');
            push_hex_u8(out, bus);
            out.push(':');
            push_hex_u8(out, dev);
            let _ = write!(out, ".{func}\"");
        }
        None => out.push_str("null"),
    }
    let _ = write!(
        out,
        ",\"boot_slots_mounted\":{},\"active_slot\":\"",
        hw.boot_slots_mounted,
    );
    push_json_escape_loose(out, hw.active_slot);
    let _ = write!(
        out,
        "\"}},\"stats\":{{\"admitted_count\":{},\"denied_count\":{},\"policy_updates_applied\":{},\"policy_updates_denied\":{},\"recovery_writes_blocked\":{},\"active_trials\":{},\"total_audit_receipts\":{},\"audit_head_hash\":\"",
        stats.admitted_count,
        stats.denied_count,
        stats.policy_updates_applied,
        stats.policy_updates_denied,
        stats.recovery_writes_blocked,
        stats.active_trials,
        stats.total_audit_receipts,
    );
    push_hex_32(out, audit_head_hash);
    let _ = write!(
        out,
        "\"}},\"selftest_runs\":{selftest_runs},\"last_selftest\":",
    );
    match last_selftest {
        Some(report) => append_boot_guard_selftest_report(out, report),
        None => out.push_str("null"),
    }
    out.push_str("}\n");
}

/// Streams `POST /drivers/policy/evaluate` JSON response directly into `out` byte-for-byte.
pub fn write_boot_driver_guard_eval_json_into(
    out: &mut String,
    operation: AdmissionOperation,
    classification: &DeviceClassification,
    outcome: Result<&PolicyAuditReceipt, GuardDenial>,
    audit_seq: u64,
    audit_head_hash: &[u8; 32],
) {
    match outcome {
        Ok(audit) => {
            let _ = write!(
                out,
                "{{\"ok\":true,\"admitted\":true,\"operation\":\"{}\",\"criticality\":\"{}\",\"device_kind\":\"{}\",\"allows_ring3_dynamic_driver\":{},\"requires_iommu\":{},\"requires_kernel_3gen_pipeline\":{},\"owner_authorized\":{},\"audit_seq\":{},\"audit_chain_hash\":\"",
                operation.as_str(),
                classification.criticality.as_str(),
                classification.kind.as_str(),
                classification.allows_ring3_dynamic_driver,
                classification.requires_iommu,
                classification.requires_kernel_3gen_pipeline,
                audit.owner_authorized,
                audit.seq,
            );
            push_hex_32(out, &audit.chain_hash);
            out.push_str("\"}\n");
        }
        Err(denial) => {
            let _ = write!(
                out,
                "{{\"ok\":true,\"admitted\":false,\"operation\":\"{}\",\"criticality\":\"{}\",\"device_kind\":\"{}\",\"allows_ring3_dynamic_driver\":{},\"requires_iommu\":{},\"requires_kernel_3gen_pipeline\":{},\"denial\":\"{}\",\"audit_seq\":{audit_seq},\"audit_chain_hash\":\"",
                operation.as_str(),
                classification.criticality.as_str(),
                classification.kind.as_str(),
                classification.allows_ring3_dynamic_driver,
                classification.requires_iommu,
                classification.requires_kernel_3gen_pipeline,
                denial.as_str(),
            );
            push_hex_32(out, audit_head_hash);
            out.push_str("\"}\n");
        }
    }
}

/// Streams `POST /drivers/policy/selftest` JSON response directly into `out` byte-for-byte.
pub fn write_boot_driver_guard_selftest_json_into(
    out: &mut String,
    report: &BootGuardSelftestReport,
    selftest_runs: u64,
    hw: &BootGuardHardwareView<'_>,
) {
    let _ = write!(
        out,
        "{{\"ok\":{},\"selftest_runs\":{selftest_runs},\"iommu_hw_present\":{},\"iommu_pci_isolatable\":{},\"watchdog_present\":{},\"watchdog_armed\":{},\"report\":",
        report.passed,
        hw.iommu_hw_present,
        hw.iommu_pci_isolatable,
        hw.watchdog_present(),
        hw.watchdog_armed,
    );
    append_boot_guard_selftest_report(out, report);
    out.push_str("}\n");
}

// ---------------------------------------------------------------------------
// 5. Measured boot attestation endpoints (`measured_boot_policy.rs`)
// ---------------------------------------------------------------------------

/// Borrowed status snapshot for `GET /security/attestation/status`.
#[derive(Clone, Copy, Debug)]
pub struct MeasuredBootStatusView<'a> {
    pub bank: &'a PcrBank,
    pub events: &'a [MeasurementEvent],
    pub log_replay_verified: bool,
    pub auto_unseal_granted: bool,
    pub policy_generation: u64,
    pub required_pcr_mask: u8,
    pub selftest_runs: u64,
    pub last_report: Option<MeasuredBootSelftestReport>,
}

fn append_measured_boot_report(out: &mut String, r: &MeasuredBootSelftestReport) {
    // Alphabetical key order matching `serde_json::Value` serialization byte-for-byte.
    let _ = write!(
        out,
        "{{\"boot_events_measured\":{},\"codec_verified\":{},\"kernel_promotion_verified\":{},\"order_swap_detected\":{},\"replay_verified\":{},\"unseal_gate_verified\":{}}}",
        r.boot_events_measured,
        r.codec_verified,
        r.kernel_promotion_verified,
        r.order_swap_detected,
        r.replay_verified,
        r.unseal_gate_verified,
    );
}

/// Streams `GET /security/attestation/status` directly into `out` in strict `serde_json`
/// alphabetical key order with zero `serde_json::Value` or per-PCR allocations.
pub fn write_measured_boot_status_json_into(out: &mut String, view: &MeasuredBootStatusView<'_>) {
    let _ = write!(
        out,
        "{{\"auto_unseal_granted\":{},\"boot_finalized\":{},\"events\":[",
        view.auto_unseal_granted,
        view.bank.is_boot_finalized(),
    );
    for (i, ev) in view.events.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"component\":\"");
        push_json_escape_strict(out, ev.component_id());
        let _ = write!(
            out,
            "\",\"pcr\":\"{}\",\"seq\":{},\"timestamp_us\":{}}}",
            ev.pcr_slot.as_str(),
            ev.seq,
            ev.timestamp_us,
        );
    }
    let _ = write!(
        out,
        "],\"log_replay_verified\":{},\"max_boot_events\":{},\"ok\":true,\"pcr_count\":{},\"pcrs\":[",
        view.log_replay_verified, MAX_BOOT_EVENTS, PCR_COUNT,
    );
    for (i, &slot) in PcrSlot::ALL.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let digest: [u8; DIGEST_LEN] = view.bank.value(slot);
        let _ = write!(
            out,
            "{{\"extends\":{},\"name\":\"{}\",\"sealed\":{},\"sha256\":\"",
            view.bank.extend_count(slot),
            slot.as_str(),
            view.bank.is_pcr_sealed(slot),
        );
        push_hex_32(out, &digest);
        let _ = write!(out, "\",\"slot\":{}}}", slot.index());
    }
    let _ = write!(
        out,
        "],\"policy\":{{\"generation\":{},\"required_pcr_mask\":{}}},\"sealed_mask\":{},\"selftest\":{{\"last\":",
        view.policy_generation,
        view.required_pcr_mask,
        view.bank.sealed_mask(),
    );
    match view.last_report {
        Some(ref r) => append_measured_boot_report(out, r),
        None => out.push_str("null"),
    }
    let _ = writeln!(
        out,
        ",\"runs\":{}}},\"version\":{}}}",
        view.selftest_runs, MEASURED_BOOT_VERSION,
    );
}

/// Streams `POST /security/attestation/selftest` directly into `out` in strict alphabetical key
/// order.
pub fn write_measured_boot_selftest_json_into(
    out: &mut String,
    runs: u64,
    report: &MeasuredBootSelftestReport,
) {
    out.push_str("{\"ok\":true,\"report\":");
    append_measured_boot_report(out, report);
    let _ = writeln!(out, ",\"runs\":{runs}}}");
}

// ---------------------------------------------------------------------------
// 6. Local LLM runtime policy endpoints (`llm_runtime_policy.rs`)
// ---------------------------------------------------------------------------

/// Borrowed status snapshot for `GET /llm/policy/status`.
#[derive(Clone, Copy, Debug)]
pub struct LlmPolicyStatusView {
    pub gpu_temp_c: Option<u8>,
    pub cpu_temp_c: Option<u8>,
    pub active_venus_clients: u16,
    pub vr_streaming_active: bool,
    pub budget: ComputeSliceBudget,
    pub evaluations: u64,
    pub backoff_entries: u64,
    pub hard_pause_entries: u64,
    pub selftest_runs: u64,
    pub last_report: Option<LlmPolicySelftestReport>,
}

fn append_llm_policy_report(out: &mut String, r: &LlmPolicySelftestReport) {
    let _ = write!(
        out,
        "{{\"kv_invalidations_verified\":{},\"kv_queries_verified\":{},\"max_graphics_step_budget_us\":{},\"pacer_checks_passed\":{},\"parity_fault_fail_closed_verified\":{},\"peak_draft_depth_reached\":{},\"speculative_rounds_verified\":{},\"thermal_hysteresis_verified\":{}}}",
        r.kv_invalidations_verified,
        r.kv_queries_verified,
        r.max_graphics_step_budget_us,
        r.pacer_checks_passed,
        r.parity_fault_fail_closed_verified,
        r.peak_draft_depth_reached,
        r.speculative_rounds_verified,
        r.thermal_hysteresis_verified,
    );
}

/// Streams `GET /llm/policy/status` directly into `out` in strict `serde_json` alphabetical order.
pub fn write_llm_policy_status_json_into(out: &mut String, view: &LlmPolicyStatusView) {
    let b = &view.budget;
    let _ = write!(
        out,
        "{{\"active_budget\":{{\"allow_speculative_draft\":{},\"cooling_pause_ms\":{},\"expert_cache_target_mib\":{},\"max_prefill_chunk\":{},\"preserve_model_weights\":{},\"preserve_venus_windows\":{},\"step_budget_us\":{},\"thermal_zone\":\"{}\"}},\"live_sensors\":{{\"active_venus_clients\":{},\"cpu_temp_c\":",
        b.allow_speculative_draft,
        b.cooling_pause_ms,
        b.expert_cache_target_mib,
        b.max_prefill_chunk,
        b.preserve_model_weights,
        b.preserve_venus_windows,
        b.step_budget_us,
        b.thermal_zone.as_str(),
        view.active_venus_clients,
    );
    push_opt_u8(out, view.cpu_temp_c);
    out.push_str(",\"gpu_temp_c\":");
    push_opt_u8(out, view.gpu_temp_c);
    let _ = write!(
        out,
        ",\"vr_streaming_active\":{}}},\"ok\":true,\"pacer_stats\":{{\"backoff_entries\":{},\"evaluations\":{},\"hard_pause_entries\":{}}},\"selftest\":{{\"last\":",
        view.vr_streaming_active, view.backoff_entries, view.evaluations, view.hard_pause_entries,
    );
    match view.last_report {
        Some(ref r) => append_llm_policy_report(out, r),
        None => out.push_str("null"),
    }
    let _ = writeln!(
        out,
        ",\"runs\":{}}},\"thresholds\":{{\"idle_max_step_budget_us\":{},\"max_draft_depth\":{},\"min_draft_depth\":{},\"thermal_backoff_start_c\":{},\"thermal_hard_pause_c\":{},\"thermal_resume_below_c\":{},\"venus_max_step_budget_us\":{},\"vr_max_step_budget_us\":{}}},\"version\":{}}}",
        view.selftest_runs,
        IDLE_MAX_STEP_BUDGET_US,
        MAX_DRAFT_DEPTH,
        MIN_DRAFT_DEPTH,
        THERMAL_BACKOFF_START_C,
        THERMAL_HARD_PAUSE_C,
        THERMAL_RESUME_BELOW_C,
        VENUS_MAX_STEP_BUDGET_US,
        VR_MAX_STEP_BUDGET_US,
        LLM_POLICY_VERSION,
    );
}

/// Streams `POST /llm/policy/selftest` directly into `out` in strict alphabetical key order.
pub fn write_llm_policy_selftest_json_into(
    out: &mut String,
    selftest_runs: u64,
    report: &LlmPolicySelftestReport,
) {
    out.push_str("{\"ok\":true,\"report\":");
    append_llm_policy_report(out, report);
    let _ = writeln!(
        out,
        ",\"selftest_runs\":{selftest_runs},\"version\":{LLM_POLICY_VERSION}}}"
    );
}

// ---------------------------------------------------------------------------
// 7. GPU queue & VRAM arbiter endpoints (`gpu_queue_arbiter.rs`)
// ---------------------------------------------------------------------------

/// Borrowed status snapshot for `GET /gpu/arbiter/status`.
#[derive(Clone, Copy, Debug)]
pub struct GpuArbiterStatusView {
    pub policy: GpuArbiterPolicy,
    pub total_vram_mib: u32,
    pub desktop_pinned_mib: u32,
    pub compositor_active: bool,
    pub free_vram_mib: u32,
    pub selftest_runs: u64,
    pub last_report: Option<GpuArbiterSelftestReport>,
}

fn append_gpu_arbiter_report(out: &mut String, r: &GpuArbiterSelftestReport) {
    let _ = write!(
        out,
        "{{\"anti_starvation_verified\":{},\"codec_verified\":{},\"queue_flood_contained\":{},\"realtime_preemption_verified\":{},\"regrown_llm_cache_mib\":{},\"shrunk_llm_cache_mib\":{},\"solo_llm_cache_mib\":{},\"vram_conservation_verified\":{}}}",
        r.anti_starvation_verified,
        r.codec_verified,
        r.queue_flood_contained,
        r.realtime_preemption_verified,
        r.regrown_llm_cache_mib,
        r.shrunk_llm_cache_mib,
        r.solo_llm_cache_mib,
        r.vram_conservation_verified,
    );
}

/// Streams `GET /gpu/arbiter/status` directly into `out` in strict `serde_json` alphabetical order.
pub fn write_gpu_arbiter_status_json_into(out: &mut String, view: &GpuArbiterStatusView) {
    let p = &view.policy;
    let _ = write!(
        out,
        "{{\"live\":{{\"compositor_active\":{},\"desktop_pinned_mib\":{},\"free_vram_mib\":{},\"total_vram_mib\":{}}},\"ok\":true,\"policy\":{{\"desktop_slice_us\":{},\"driver_gsp_reserve_mib\":{},\"idle_llm_slice_us\":{},\"max_queued_jobs_per_tenant\":{},\"safety_headroom_mib\":{},\"starvation_age_us\":{},\"venus_slice_us\":{},\"vr_slice_us\":{}}},\"selftest\":{{\"last\":",
        view.compositor_active,
        view.desktop_pinned_mib,
        view.free_vram_mib,
        view.total_vram_mib,
        DESKTOP_SLICE_US,
        p.driver_gsp_reserve_mib,
        p.idle_llm_slice_us,
        p.max_queued_jobs_per_tenant,
        p.safety_headroom_mib,
        p.starvation_age_us,
        p.venus_slice_us,
        p.vr_slice_us,
    );
    match view.last_report {
        Some(ref r) => append_gpu_arbiter_report(out, r),
        None => out.push_str("null"),
    }
    let _ = writeln!(
        out,
        ",\"runs\":{}}},\"version\":{}}}",
        view.selftest_runs, GPU_ARBITER_VERSION,
    );
}

/// Streams `POST /gpu/arbiter/selftest` directly into `out` in strict alphabetical key order.
pub fn write_gpu_arbiter_selftest_json_into(
    out: &mut String,
    selftest_runs: u64,
    report: &GpuArbiterSelftestReport,
) {
    out.push_str("{\"ok\":true,\"report\":");
    append_gpu_arbiter_report(out, report);
    let _ = writeln!(
        out,
        ",\"selftest_runs\":{selftest_runs},\"version\":{GPU_ARBITER_VERSION}}}"
    );
}

// ---------------------------------------------------------------------------
// 8. Storage I/O QoS scheduler endpoints (`io_qos_scheduler.rs`)
// ---------------------------------------------------------------------------

fn append_io_qos_report(out: &mut String, r: &IoQosSelftestReport) {
    let _ = write!(
        out,
        "{{\"aged_promotions\":{},\"codec_verified\":{},\"leaked_inflight_slots\":{},\"peak_readahead_bytes\":{},\"random_collapse_verified\":{},\"reserved_slot_dispatches\":{},\"snapshot_p99_us\":{},\"snapshot_p99_within_budget\":{},\"suppressed_prefetches\":{}}}",
        r.aged_promotions,
        r.codec_verified,
        r.leaked_inflight_slots,
        r.peak_readahead_bytes,
        r.random_collapse_verified,
        r.reserved_slot_dispatches,
        r.snapshot_p99_us,
        r.snapshot_p99_within_budget,
        r.suppressed_prefetches,
    );
}

/// Streams `GET /storage/qos/status` directly into `out` in strict `serde_json` alphabetical order.
pub fn write_io_qos_status_json_into(
    out: &mut String,
    policy: &IoQosPolicy,
    tel: &QosTelemetry,
    selftest_runs: u64,
    last_report: Option<&IoQosSelftestReport>,
) {
    let _ = write!(
        out,
        "{{\"ok\":true,\"policy\":{{\"aged_burst_limit\":{},\"elevated_latency_us\":{},\"max_inflight_cmds\":{},\"readahead_max_bytes\":{},\"readahead_min_bytes\":{},\"reserved_snapshot_slots\":{},\"saturated_latency_us\":{},\"snapshot_p99_budget_us\":{},\"starvation_age_us\":{},\"tier_inflight_caps\":",
        policy.aged_burst_limit,
        policy.elevated_latency_us,
        policy.max_inflight_cmds,
        policy.readahead_max_bytes,
        policy.readahead_min_bytes,
        policy.reserved_snapshot_slots,
        policy.saturated_latency_us,
        policy.snapshot_p99_budget_us,
        policy.starvation_age_us,
    );
    push_slice_u16_json(out, &policy.tier_inflight_caps);
    out.push_str("},\"selftest\":{\"last\":");
    match last_report {
        Some(r) => append_io_qos_report(out, r),
        None => out.push_str("null"),
    }
    let _ = write!(
        out,
        ",\"runs\":{selftest_runs}}},\"telemetry\":{{\"aged_promotions\":{},\"congestion\":\"{}\",\"reserved_slot_dispatches\":{},\"snapshot_p99_within_budget\":{},\"suppressed_prefetches\":{},\"throttle_background\":{},\"tier_completed\":",
        tel.aged_promotions,
        tel.congestion.as_str(),
        tel.reserved_slot_dispatches,
        tel.snapshot_p99_within_budget,
        tel.suppressed_prefetches,
        tel.throttle_background,
    );
    push_slice_u64_json(out, &tel.tier_completed);
    out.push_str(",\"tier_dispatched\":");
    push_slice_u64_json(out, &tel.tier_dispatched);
    out.push_str(",\"tier_inflight\":");
    push_slice_u16_json(out, &tel.tier_inflight);
    out.push_str(",\"tier_pending\":");
    push_slice_usize_json(out, &tel.tier_pending);
    let _ = writeln!(
        out,
        ",\"total_inflight\":{}}},\"version\":{}}}",
        tel.total_inflight, IO_QOS_VERSION,
    );
}

/// Streams `POST /storage/qos/selftest` directly into `out` in strict alphabetical key order.
pub fn write_io_qos_selftest_json_into(
    out: &mut String,
    selftest_runs: u64,
    report: &IoQosSelftestReport,
) {
    out.push_str("{\"ok\":true,\"report\":");
    append_io_qos_report(out, report);
    let _ = writeln!(
        out,
        ",\"selftest_runs\":{selftest_runs},\"version\":{IO_QOS_VERSION}}}"
    );
}

// ---------------------------------------------------------------------------
// 9. Hardware video codec arbiter endpoints (`media_codec_arbiter.rs`)
// ---------------------------------------------------------------------------

/// Borrowed status snapshot for `GET /media/codec/status`.
#[derive(Clone, Copy, Debug)]
pub struct MediaCodecStatusView {
    pub profile: MediaSiliconProfile,
    pub has_supported_gpu: bool,
    pub gpu_temp_c: Option<u8>,
    pub policy: MediaCodecPolicy,
    pub selftest_runs: u64,
    pub last_report: Option<MediaArbiterSelftestReport>,
}

fn append_media_codec_report(out: &mut String, r: &MediaArbiterSelftestReport) {
    let _ = write!(
        out,
        "{{\"codec_verified\":{},\"conservation_verified\":{},\"container_quota_verified\":{},\"turing_av1_fallback_verified\":{},\"vr_120hz_admission_verified\":{}}}",
        r.codec_verified,
        r.conservation_verified,
        r.container_quota_verified,
        r.turing_av1_fallback_verified,
        r.vr_120hz_admission_verified,
    );
}

/// Streams `GET /media/codec/status` directly into `out` in strict `serde_json` alphabetical order.
pub fn write_media_codec_status_json_into(out: &mut String, view: &MediaCodecStatusView) {
    let p = &view.policy;
    let s = &view.profile;
    let preferred_vr = s
        .preferred_vr_hardware_codec(p.prefer_hevc_over_h264)
        .map(VideoCodec::as_str);

    let _ = write!(
        out,
        "{{\"ok\":true,\"policy\":{{\"allow_software_fallback\":{},\"max_sessions_per_container\":{},\"prefer_hevc_over_h264\":{},\"thermal_throttle_c\":{},\"vr_reserved_mpps\":{}}},\"selftest\":{{\"last\":",
        p.allow_software_fallback,
        p.max_sessions_per_container,
        p.prefer_hevc_over_h264,
        p.thermal_throttle_c,
        p.vr_reserved_mpps,
    );
    match view.last_report {
        Some(ref r) => append_media_codec_report(out, r),
        None => out.push_str("null"),
    }
    let _ = write!(
        out,
        ",\"runs\":{}}},\"silicon\":{{\"arch\":\"{}\",\"gpu_temp_c\":",
        view.selftest_runs,
        s.arch.as_str(),
    );
    push_opt_u8(out, view.gpu_temp_c);
    let _ = write!(
        out,
        ",\"has_supported_gpu\":{},\"max_dec_mpps\":{},\"max_enc_mpps\":{},\"max_nvdec_sessions\":{},\"max_nvenc_sessions\":{},\"preferred_vr_codec\":",
        view.has_supported_gpu,
        s.max_dec_mpps,
        s.max_enc_mpps,
        s.max_nvdec_sessions,
        s.max_nvenc_sessions,
    );
    match preferred_vr {
        Some(codec) => {
            let _ = write!(out, "\"{codec}\"");
        }
        None => out.push_str("null"),
    }
    let _ = writeln!(
        out,
        ",\"supports_av1_decode\":{},\"supports_av1_encode\":{}}},\"version\":{}}}",
        s.supports(VideoCodec::Av1, EngineDirection::Decode),
        s.supports(VideoCodec::Av1, EngineDirection::Encode),
        MEDIA_CODEC_VERSION,
    );
}

/// Streams `POST /media/codec/selftest` directly into `out` in strict alphabetical key order.
pub fn write_media_codec_selftest_json_into(
    out: &mut String,
    selftest_runs: u64,
    report: &MediaArbiterSelftestReport,
) {
    out.push_str("{\"ok\":true,\"report\":");
    append_media_codec_report(out, report);
    let _ = writeln!(
        out,
        ",\"selftest_runs\":{selftest_runs},\"version\":{MEDIA_CODEC_VERSION}}}"
    );
}

// ---------------------------------------------------------------------------
// 10. System resource quota endpoints (`resource_quota.rs`)
// ---------------------------------------------------------------------------

/// Streams `GET /system/quotas` directly into `out` reusing `RebalanceReport::write_json_into`
/// with zero intermediate `budgets_json` / `selftest_json` / `live_trimmed` allocations.
pub fn write_resource_quota_status_json_into(
    out: &mut String,
    live: &RebalanceReport,
    cap: &HostCapacity,
    selftest_runs: u64,
    last_selftest: Option<QuotaSelftestSummary>,
) {
    live.write_json_into(out);
    let trimmed_len = out.trim_end().len();
    out.truncate(trimmed_len);
    if out.ends_with('}') {
        out.pop();
        out.push_str(",\"class_budgets\":[");
    } else {
        out.clear();
        out.push_str("{\"ok\":true,\"class_budgets\":[");
    }
    for (idx, cls) in WorkloadClass::ALL.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let b = cap.default_budget(*cls);
        let _ = write!(
            out,
            "{{\"class\":\"{}\",\"min_floor_mib\":{},\"soft_cap_mib\":{},\"hard_cap_mib\":{},\"max_vcpus\":{},\"cpu_weight\":{}}}",
            b.class.as_str(),
            b.min_floor_mib,
            b.soft_cap_mib,
            b.hard_cap_mib,
            b.max_vcpus,
            b.cpu_weight,
        );
    }
    out.push_str("],\"selftest\":");
    match last_selftest {
        Some(s) => {
            let _ = write!(
                out,
                "{{\"runs\":{},\"hosts_verified\":{},\"balloon_rebalances\":{},\"oom_evictions\":{},\"protected_survivals\":{},\"leaked_ram_mib\":{},\"leaked_vcpu_shares\":{}}}",
                selftest_runs,
                s.hosts_verified,
                s.balloon_rebalances,
                s.oom_evictions,
                s.protected_survivals,
                s.leaked_ram_mib,
                s.leaked_vcpu_shares,
            );
        }
        None => {
            let _ = write!(out, "{{\"runs\":{selftest_runs},\"last\":null}}");
        }
    }
    out.push_str("}\n");
}

/// Streams `POST /system/quotas/selftest` directly into `out` byte-for-byte.
pub fn write_resource_quota_selftest_json_into(
    out: &mut String,
    runs: u64,
    summary: QuotaSelftestSummary,
) {
    let _ = writeln!(
        out,
        "{{\"ok\":true,\"runs\":{},\"hosts_verified\":{},\"balloon_rebalances\":{},\"oom_evictions\":{},\"protected_survivals\":{},\"leaked_ram_mib\":{},\"leaked_vcpu_shares\":{}}}",
        runs,
        summary.hosts_verified,
        summary.balloon_rebalances,
        summary.oom_evictions,
        summary.protected_survivals,
        summary.leaked_ram_mib,
        summary.leaked_vcpu_shares,
    );
}

// ---------------------------------------------------------------------------
// 11. Performance profiler endpoints (`perf_profiler_policy.rs`)
// ---------------------------------------------------------------------------

/// Borrowed policy scalars and ring snapshot for `GET /diagnostics/profiler/status`.
#[derive(Clone, Copy, Debug)]
pub struct PerfProfilerStatusView<'a> {
    pub policy_generation: u64,
    pub frame_budget_us: u64,
    pub severe_jank_us: u64,
    pub abab_min_effect_ppm: u64,
    pub abab_noise_floor_ppm: u64,
    pub ledger_rows: usize,
    pub total_recorded: u64,
    pub retained: usize,
    pub dropped_before_wrap: u64,
    pub subsystems: &'a [SubsystemStats],
    pub recent_spans: &'a [SpanSample],
    pub selftest_runs: u64,
    pub last_report: Option<PerfProfilerSelftestReport>,
}

fn append_perf_profiler_report(out: &mut String, r: &PerfProfilerSelftestReport) {
    let _ = write!(
        out,
        "{{\"abab_verdicts_verified\":{},\"codec_verified\":{},\"jank_attribution_verified\":{},\"ledger_gate_verified\":{},\"percentiles_verified\":{},\"ring_dropped\":{},\"ring_retained\":{},\"ring_spans_recorded\":{}}}",
        r.abab_verdicts_verified,
        r.codec_verified,
        r.jank_attribution_verified,
        r.ledger_gate_verified,
        r.percentiles_verified,
        r.ring_dropped,
        r.ring_retained,
        r.ring_spans_recorded,
    );
}

/// Streams `GET /diagnostics/profiler/status` directly into `out` in strict `serde_json`
/// alphabetical key order with zero `serde_json::Value` allocations or policy cloning.
pub fn write_perf_profiler_status_json_into(out: &mut String, view: &PerfProfilerStatusView<'_>) {
    let _ = write!(
        out,
        "{{\"ok\":true,\"policy\":{{\"abab_min_effect_ppm\":{},\"abab_noise_floor_ppm\":{},\"frame_budget_us\":{},\"generation\":{},\"ledger_rows\":{},\"severe_jank_us\":{}}},\"recent_spans\":[",
        view.abab_min_effect_ppm,
        view.abab_noise_floor_ppm,
        view.frame_budget_us,
        view.policy_generation,
        view.ledger_rows,
        view.severe_jank_us,
    );
    for (i, e) in view.recent_spans.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"cpu_id\":{},\"duration_us\":{},\"seq\":{},\"site_hash\":{},\"start_us\":{},\"subsystem\":\"{}\"}}",
            e.cpu_id,
            e.duration_us,
            e.seq,
            e.site_hash,
            e.start_us,
            e.subsystem.as_str(),
        );
    }
    let _ = write!(
        out,
        "],\"ring\":{{\"dropped_before_wrap\":{},\"retained\":{},\"total_recorded\":{}}},\"ring_capacity\":{},\"selftest\":{{\"last\":",
        view.dropped_before_wrap, view.retained, view.total_recorded, SPAN_RING_CAPACITY,
    );
    match view.last_report {
        Some(ref r) => append_perf_profiler_report(out, r),
        None => out.push_str("null"),
    }
    let _ = write!(out, ",\"runs\":{}}},\"subsystems\":[", view.selftest_runs);
    let mut emitted = 0usize;
    for s in view.subsystems {
        if s.count == 0 {
            continue;
        }
        if emitted > 0 {
            out.push(',');
        }
        emitted += 1;
        let _ = write!(
            out,
            "{{\"count\":{},\"max_us\":{},\"p50_us\":{},\"p95_us\":{},\"p99_us\":{},\"subsystem\":\"{}\",\"total_us\":{}}}",
            s.count,
            s.max_us,
            s.p50_us,
            s.p95_us,
            s.p99_us,
            s.subsystem.as_str(),
            s.total_us,
        );
    }
    let _ = writeln!(out, "],\"version\":{PERF_POLICY_VERSION}}}");
}

/// Streams `POST /diagnostics/profiler/selftest` directly into `out` in strict alphabetical order.
pub fn write_perf_profiler_selftest_json_into(
    out: &mut String,
    runs: u64,
    report: &PerfProfilerSelftestReport,
) {
    out.push_str("{\"ok\":true,\"report\":");
    append_perf_profiler_report(out, report);
    let _ = writeln!(out, ",\"runs\":{runs}}}");
}
