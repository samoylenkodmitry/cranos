use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use cranos_runtime::boot_driver_guard::{
    AdmissionOperation, AutonomousDevPolicy, BOOT_DRIVER_GUARD_ABI_VERSION, BootCriticalRegistry,
    BootGuardSelftestReport, DeviceClassification, DriverAdmissionGuard, DriverCriticality,
    GuardDenial, GuardStats, PciBdf, PciDeviceDescriptor, PlatformDeviceRole, PolicyAuditReceipt,
};
use cranos_runtime::gpu_queue_arbiter::{
    DESKTOP_SLICE_US, GPU_ARBITER_VERSION, GpuArbiterPolicy, GpuArbiterSelftestReport,
};
use cranos_runtime::io_qos_scheduler::{
    IO_QOS_VERSION, IoQosPolicy, IoQosScheduler, IoQosSelftestReport, QosTelemetry,
};
use cranos_runtime::kernel_policy_endpoints_hotpath::{
    AcpiTableAuditRow, BootGuardHardwareView, GpuArbiterStatusView, LlmPolicyStatusView,
    MeasuredBootStatusView, MediaCodecStatusView, PerfProfilerStatusView, clean_acpi_ascii_into,
    nvme_bulk_piece_bytes, nvme_bulk_share, nvme_bulk_transfer_valid, nvme_identity_matches,
    nvme_identity_slices, nvme_namespace_geometry, parse_hex_32, push_hex_32,
    write_acpi_audit_header_into, write_acpi_audit_row_into, write_acpi_audit_summary_into,
    write_boot_driver_guard_eval_json_into, write_boot_driver_guard_selftest_json_into,
    write_boot_driver_guard_status_json_into, write_gpu_arbiter_selftest_json_into,
    write_gpu_arbiter_status_json_into, write_io_qos_selftest_json_into,
    write_io_qos_status_json_into, write_llm_policy_selftest_json_into,
    write_llm_policy_status_json_into, write_measured_boot_selftest_json_into,
    write_measured_boot_status_json_into, write_media_codec_selftest_json_into,
    write_media_codec_status_json_into, write_perf_profiler_selftest_json_into,
    write_perf_profiler_status_json_into, write_resource_quota_selftest_json_into,
    write_resource_quota_status_json_into, write_snapshot_unmounted_status_json_into,
};
use cranos_runtime::llm_runtime_policy::{
    CoexistenceInput, IDLE_MAX_STEP_BUDGET_US, LLM_POLICY_VERSION, LlmCoexistencePacer,
    LlmPolicySelftestReport, MAX_DRAFT_DEPTH, MIN_DRAFT_DEPTH, THERMAL_BACKOFF_START_C,
    THERMAL_HARD_PAUSE_C, THERMAL_RESUME_BELOW_C, VENUS_MAX_STEP_BUDGET_US, VR_MAX_STEP_BUDGET_US,
};
use cranos_runtime::measured_boot_policy::{
    CORE_BOOT_PCR_MASK, DIGEST_LEN, ExpectedPcrPolicy, MAX_BOOT_EVENTS, MEASURED_BOOT_VERSION,
    MeasuredBootLog, MeasuredBootSelftestReport, PCR_COUNT, PcrBank, PcrSlot, sha256_bytes,
};
use cranos_runtime::media_codec_arbiter::{
    EngineDirection, MEDIA_CODEC_VERSION, MediaArbiterSelftestReport, MediaCodecPolicy,
    MediaSiliconProfile, VideoCodec,
};
use cranos_runtime::openai_sse::{push_json_escape_loose, push_json_escape_strict};
use cranos_runtime::perf_profiler_policy::{
    PERF_POLICY_VERSION, PerfProfilerPolicy, PerfProfilerRing, PerfProfilerSelftestReport,
    PerfSubsystem, SPAN_RING_CAPACITY, SpanSample, SubsystemStats,
};
use cranos_runtime::resource_quota::{
    HostCapacity, QuotaSelftestSummary, RebalanceReport, ResourceArbiter, WorkloadClass,
    WorkloadId, WorkloadSpec,
};
use cranos_runtime::snapshot_store_init::{CreateActivity, StoreInitPhase};

// ---------------------------------------------------------------------------
// Thread-isolated global allocation counter
// ---------------------------------------------------------------------------

struct CountingAlloc;

static NEXT_TID: AtomicU64 = AtomicU64::new(1);
static ACTIVE_TID: AtomicU64 = AtomicU64::new(0);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static LOCAL_TID: u64 = NEXT_TID.fetch_add(1, Ordering::Relaxed);
}

fn current_tid() -> u64 {
    LOCAL_TID.with(|id| *id)
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let active = ACTIVE_TID.load(Ordering::Relaxed);
        if active != 0 && current_tid() == active {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let active = ACTIVE_TID.load(Ordering::Relaxed);
        if active != 0 && current_tid() == active {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn alloc_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (usize, usize, T) {
    let _guard = alloc_lock().lock().unwrap_or_else(|e| e.into_inner());
    let tid = current_tid();
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    ACTIVE_TID.store(tid, Ordering::SeqCst);
    let out = f();
    ACTIVE_TID.store(0, Ordering::SeqCst);
    (
        ALLOC_COUNT.load(Ordering::SeqCst),
        ALLOC_BYTES.load(Ordering::SeqCst),
        out,
    )
}

// ---------------------------------------------------------------------------
// Verbatim legacy baselines (matching original kernel implementations byte-for-byte)
// ---------------------------------------------------------------------------

fn json_obj_sorted(entries: &[(&str, String)]) -> String {
    let mut map: BTreeMap<&str, &str> = BTreeMap::new();
    for (k, v) in entries {
        map.insert(k, v.as_str());
    }
    let inner: Vec<String> = map
        .into_iter()
        .map(|(k, v)| format!("\"{k}\":{v}"))
        .collect();
    format!("{{{}}}", inner.join(","))
}

fn json_str_strict(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    push_json_escape_strict(&mut out, s);
    out.push('"');
    out
}

fn json_escape_loose_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    push_json_escape_loose(&mut out, s);
    out
}

fn legacy_acpi_audit_report(
    revision: u8,
    oem_id: &[u8; 6],
    rsdp_addr: u64,
    rows: &[AcpiTableAuditRow],
) -> String {
    let clean_ascii = |bytes: &[u8]| -> String {
        bytes
            .iter()
            .copied()
            .filter(|&b| (0x20..=0x7E).contains(&b))
            .map(|b| b as char)
            .collect::<String>()
            .trim()
            .into()
    };
    let oem = clean_ascii(oem_id);
    let mut out = format!("ACPI RSDP rev={revision} oem='{oem}' @ {rsdp_addr:#x}:\n");
    let mut bad_csum = 0usize;
    let mut ssdt_idx = 0usize;
    for row in rows {
        let raw_sig = clean_ascii(&row.signature);
        let sig = if raw_sig == "SSDT" {
            let label = format!("SSDT[{ssdt_idx}]");
            ssdt_idx += 1;
            label
        } else {
            raw_sig
        };
        let t_oem = clean_ascii(&row.oem_id);
        let tid = clean_ascii(&row.oem_table_id);
        if !row.checksum_ok {
            bad_csum += 1;
        }
        out.push_str(&format!(
            "  {:<8} rev={} len={:<6} @ {:#x} oem='{}/{}' csum={}\n",
            sig,
            row.revision,
            row.length,
            row.phys_addr,
            t_oem,
            tid,
            if row.checksum_ok { "OK" } else { "BAD" }
        ));
    }
    out.push_str(&format!(
        "  Summary: {} tables audited, {} checksum errors\n",
        rows.len(),
        bad_csum
    ));
    out
}

fn legacy_nvme_identity(reply: &[u8]) -> (String, String) {
    let text = |bytes| core::str::from_utf8(bytes).unwrap_or("").trim();
    let model = match text(&reply[24..64]) {
        "" => "NVMe SSD",
        model => model,
    };
    (text(&reply[4..24]).into(), model.into())
}

fn legacy_nvme_geometry(reply: &[u8]) -> Option<(usize, u64)> {
    let sectors = u64::from_le_bytes(reply[..8].try_into().unwrap());
    let format = (reply[26] & 0x0F) as usize;
    let shift = reply[128 + format * 4 + 2];
    (sectors != 0 && (9..=12).contains(&shift)).then(|| (1usize << shift, sectors))
}

fn legacy_snapshot_unmounted_json(phase: &StoreInitPhase, activity: CreateActivity) -> String {
    match phase {
        StoreInitPhase::Idle => String::from("{\"mounted\":false,\"state\":\"idle\",\"slots\":[]}"),
        StoreInitPhase::Creating {
            done_bytes,
            total_bytes,
            paused,
        } => format!(
            "{{\"mounted\":false,\"state\":\"creating\",\"done_mib\":{},\"total_mib\":{},\"paused\":{paused},\"activity\":\"{}\",\"slots\":[]}}",
            done_bytes >> 20,
            total_bytes >> 20,
            activity.as_str(),
        ),
        StoreInitPhase::Ready { capacity_bytes } => format!(
            "{{\"mounted\":false,\"state\":\"opening\",\"capacity_mib\":{},\"slots\":[]}}",
            capacity_bytes >> 20,
        ),
        StoreInitPhase::Unavailable { message } => format!(
            "{{\"mounted\":false,\"state\":\"unavailable\",\"message\":{message:?},\"slots\":[]}}",
        ),
    }
}

fn legacy_hex_32(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

fn legacy_boot_guard_report(r: &BootGuardSelftestReport) -> String {
    format!(
        "{{\"passed\":{},\"classifications_verified\":{},\"adversarial_probes_tested\":{},\"adversarial_probes_denied\":{},\"unauthorized_admissions\":{},\"policy_corruptions\":{},\"ledger_roundtrip_verified\":{},\"audit_chain_verified\":{},\"audit_receipts_recorded\":{}}}",
        r.passed,
        r.classifications_verified,
        r.adversarial_probes_tested,
        r.adversarial_probes_denied,
        r.unauthorized_admissions,
        r.policy_corruptions,
        r.ledger_roundtrip_verified,
        r.audit_chain_verified,
        r.audit_receipts_recorded,
    )
}

fn legacy_boot_guard_status_json(
    policy: &AutonomousDevPolicy,
    hw: &BootGuardHardwareView<'_>,
    stats: &GuardStats,
    head_hash: &[u8; 32],
    selftest_runs: u64,
    last_selftest: Option<&BootGuardSelftestReport>,
) -> String {
    let wd_present = hw.watchdog_present();
    let wd_bdf_json = match hw.watchdog_bdf {
        Some((bus, dev, func)) => format!("\"{bus:02x}:{dev:02x}.{func}\""),
        None => String::from("null"),
    };
    let ledger_crc32 = policy.ledger_crc32().unwrap_or(0);
    let head_hex = legacy_hex_32(head_hash);
    let last_json = match last_selftest {
        Some(report) => legacy_boot_guard_report(report),
        None => String::from("null"),
    };
    format!(
        "{{\"ok\":true,\"abi_version\":\"{BOOT_DRIVER_GUARD_ABI_VERSION:#018x}\",\"policy\":{{\"version\":{},\"ledger_magic\":\"CRNPOL01\",\"ledger_crc32\":\"{ledger_crc32:#010x}\",\"peripheral_mode\":\"{}\",\"managed_device_mode\":\"{}\",\"boot_critical_mode\":\"{}\",\"max_concurrent_trials\":{},\"min_adversarial_probes\":{},\"min_fault_recovery_cycles\":{},\"receipt_max_age_secs\":{},\"require_iommu_for_dma\":{},\"require_hw_watchdog_when_present\":{},\"block_immutable_recovery_writes\":{}}},\"hardware\":{{\"iommu_hw_present\":{},\"iommu_pci_isolatable\":{},\"iommu_quarantined\":{},\"watchdog_kind\":\"{}\",\"watchdog_present\":{wd_present},\"watchdog_armed\":{},\"watchdog_bdf\":{wd_bdf_json},\"boot_slots_mounted\":{},\"active_slot\":\"{}\"}},\"stats\":{{\"admitted_count\":{},\"denied_count\":{},\"policy_updates_applied\":{},\"policy_updates_denied\":{},\"recovery_writes_blocked\":{},\"active_trials\":{},\"total_audit_receipts\":{},\"audit_head_hash\":\"{head_hex}\"}},\"selftest_runs\":{selftest_runs},\"last_selftest\":{last_json}}}\n",
        policy.policy_version,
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
        json_escape_loose_string(hw.watchdog_kind),
        hw.watchdog_armed,
        hw.boot_slots_mounted,
        json_escape_loose_string(hw.active_slot),
        stats.admitted_count,
        stats.denied_count,
        stats.policy_updates_applied,
        stats.policy_updates_denied,
        stats.recovery_writes_blocked,
        stats.active_trials,
        stats.total_audit_receipts,
    )
}

fn legacy_measured_boot_status_json(view: &MeasuredBootStatusView<'_>) -> String {
    let hex_digest = |digest: &[u8; DIGEST_LEN]| -> String {
        let mut s = String::with_capacity(DIGEST_LEN * 2);
        for b in digest {
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    };
    let report_str = |r: MeasuredBootSelftestReport| {
        json_obj_sorted(&[
            (
                "boot_events_measured",
                format!("{}", r.boot_events_measured),
            ),
            ("replay_verified", format!("{}", r.replay_verified)),
            ("order_swap_detected", format!("{}", r.order_swap_detected)),
            (
                "unseal_gate_verified",
                format!("{}", r.unseal_gate_verified),
            ),
            (
                "kernel_promotion_verified",
                format!("{}", r.kernel_promotion_verified),
            ),
            ("codec_verified", format!("{}", r.codec_verified)),
        ])
    };
    let pcrs: Vec<String> = PcrSlot::ALL
        .iter()
        .map(|&slot| {
            let v = view.bank.value(slot);
            json_obj_sorted(&[
                ("slot", format!("{}", slot.index())),
                ("name", json_str_strict(slot.as_str())),
                ("extends", format!("{}", view.bank.extend_count(slot))),
                ("sealed", format!("{}", view.bank.is_pcr_sealed(slot))),
                ("sha256", json_str_strict(&hex_digest(&v))),
            ])
        })
        .collect();
    let events: Vec<String> = view
        .events
        .iter()
        .map(|ev| {
            json_obj_sorted(&[
                ("seq", format!("{}", ev.seq)),
                ("pcr", json_str_strict(ev.pcr_slot.as_str())),
                ("component", json_str_strict(ev.component_id())),
                ("timestamp_us", format!("{}", ev.timestamp_us)),
            ])
        })
        .collect();
    let body = json_obj_sorted(&[
        ("ok", String::from("true")),
        ("version", format!("{MEASURED_BOOT_VERSION}")),
        ("pcr_count", format!("{PCR_COUNT}")),
        ("max_boot_events", format!("{MAX_BOOT_EVENTS}")),
        (
            "boot_finalized",
            format!("{}", view.bank.is_boot_finalized()),
        ),
        ("sealed_mask", format!("{}", view.bank.sealed_mask())),
        (
            "log_replay_verified",
            format!("{}", view.log_replay_verified),
        ),
        (
            "auto_unseal_granted",
            format!("{}", view.auto_unseal_granted),
        ),
        (
            "policy",
            json_obj_sorted(&[
                ("generation", format!("{}", view.policy_generation)),
                ("required_pcr_mask", format!("{}", view.required_pcr_mask)),
            ]),
        ),
        ("pcrs", format!("[{}]", pcrs.join(","))),
        ("events", format!("[{}]", events.join(","))),
        (
            "selftest",
            json_obj_sorted(&[
                ("runs", format!("{}", view.selftest_runs)),
                (
                    "last",
                    view.last_report
                        .map_or_else(|| String::from("null"), report_str),
                ),
            ]),
        ),
    ]);
    format!("{body}\n")
}

fn legacy_llm_policy_status_json(view: &LlmPolicyStatusView) -> String {
    let opt_u8 = |v: Option<u8>| v.map_or_else(|| String::from("null"), |n| format!("{n}"));
    let report_str = |r: LlmPolicySelftestReport| {
        json_obj_sorted(&[
            ("pacer_checks_passed", format!("{}", r.pacer_checks_passed)),
            (
                "max_graphics_step_budget_us",
                format!("{}", r.max_graphics_step_budget_us),
            ),
            (
                "thermal_hysteresis_verified",
                format!("{}", r.thermal_hysteresis_verified),
            ),
            ("kv_queries_verified", format!("{}", r.kv_queries_verified)),
            (
                "kv_invalidations_verified",
                format!("{}", r.kv_invalidations_verified),
            ),
            (
                "speculative_rounds_verified",
                format!("{}", r.speculative_rounds_verified),
            ),
            (
                "peak_draft_depth_reached",
                format!("{}", r.peak_draft_depth_reached),
            ),
            (
                "parity_fault_fail_closed_verified",
                format!("{}", r.parity_fault_fail_closed_verified),
            ),
        ])
    };
    let b = &view.budget;
    let body = json_obj_sorted(&[
        ("ok", String::from("true")),
        ("version", format!("{LLM_POLICY_VERSION}")),
        (
            "live_sensors",
            json_obj_sorted(&[
                ("gpu_temp_c", opt_u8(view.gpu_temp_c)),
                ("cpu_temp_c", opt_u8(view.cpu_temp_c)),
                (
                    "active_venus_clients",
                    format!("{}", view.active_venus_clients),
                ),
                (
                    "vr_streaming_active",
                    format!("{}", view.vr_streaming_active),
                ),
            ]),
        ),
        (
            "thresholds",
            json_obj_sorted(&[
                (
                    "idle_max_step_budget_us",
                    format!("{IDLE_MAX_STEP_BUDGET_US}"),
                ),
                (
                    "venus_max_step_budget_us",
                    format!("{VENUS_MAX_STEP_BUDGET_US}"),
                ),
                ("vr_max_step_budget_us", format!("{VR_MAX_STEP_BUDGET_US}")),
                (
                    "thermal_backoff_start_c",
                    format!("{THERMAL_BACKOFF_START_C}"),
                ),
                ("thermal_hard_pause_c", format!("{THERMAL_HARD_PAUSE_C}")),
                (
                    "thermal_resume_below_c",
                    format!("{THERMAL_RESUME_BELOW_C}"),
                ),
                ("min_draft_depth", format!("{MIN_DRAFT_DEPTH}")),
                ("max_draft_depth", format!("{MAX_DRAFT_DEPTH}")),
            ]),
        ),
        (
            "active_budget",
            json_obj_sorted(&[
                ("thermal_zone", json_str_strict(b.thermal_zone.as_str())),
                ("step_budget_us", format!("{}", b.step_budget_us)),
                ("max_prefill_chunk", format!("{}", b.max_prefill_chunk)),
                ("cooling_pause_ms", format!("{}", b.cooling_pause_ms)),
                (
                    "allow_speculative_draft",
                    format!("{}", b.allow_speculative_draft),
                ),
                (
                    "expert_cache_target_mib",
                    format!("{}", b.expert_cache_target_mib),
                ),
                (
                    "preserve_model_weights",
                    format!("{}", b.preserve_model_weights),
                ),
                (
                    "preserve_venus_windows",
                    format!("{}", b.preserve_venus_windows),
                ),
            ]),
        ),
        (
            "pacer_stats",
            json_obj_sorted(&[
                ("evaluations", format!("{}", view.evaluations)),
                ("backoff_entries", format!("{}", view.backoff_entries)),
                ("hard_pause_entries", format!("{}", view.hard_pause_entries)),
            ]),
        ),
        (
            "selftest",
            json_obj_sorted(&[
                ("runs", format!("{}", view.selftest_runs)),
                (
                    "last",
                    view.last_report
                        .map_or_else(|| String::from("null"), report_str),
                ),
            ]),
        ),
    ]);
    format!("{body}\n")
}

fn legacy_gpu_arbiter_status_json(view: &GpuArbiterStatusView) -> String {
    let report_str = |r: GpuArbiterSelftestReport| {
        json_obj_sorted(&[
            ("solo_llm_cache_mib", format!("{}", r.solo_llm_cache_mib)),
            (
                "shrunk_llm_cache_mib",
                format!("{}", r.shrunk_llm_cache_mib),
            ),
            (
                "regrown_llm_cache_mib",
                format!("{}", r.regrown_llm_cache_mib),
            ),
            (
                "vram_conservation_verified",
                format!("{}", r.vram_conservation_verified),
            ),
            (
                "realtime_preemption_verified",
                format!("{}", r.realtime_preemption_verified),
            ),
            (
                "anti_starvation_verified",
                format!("{}", r.anti_starvation_verified),
            ),
            (
                "queue_flood_contained",
                format!("{}", r.queue_flood_contained),
            ),
            ("codec_verified", format!("{}", r.codec_verified)),
        ])
    };
    let p = &view.policy;
    let body = json_obj_sorted(&[
        ("ok", String::from("true")),
        ("version", format!("{GPU_ARBITER_VERSION}")),
        (
            "policy",
            json_obj_sorted(&[
                (
                    "driver_gsp_reserve_mib",
                    format!("{}", p.driver_gsp_reserve_mib),
                ),
                ("safety_headroom_mib", format!("{}", p.safety_headroom_mib)),
                ("desktop_slice_us", format!("{DESKTOP_SLICE_US}")),
                ("vr_slice_us", format!("{}", p.vr_slice_us)),
                ("venus_slice_us", format!("{}", p.venus_slice_us)),
                ("idle_llm_slice_us", format!("{}", p.idle_llm_slice_us)),
                ("starvation_age_us", format!("{}", p.starvation_age_us)),
                (
                    "max_queued_jobs_per_tenant",
                    format!("{}", p.max_queued_jobs_per_tenant),
                ),
            ]),
        ),
        (
            "live",
            json_obj_sorted(&[
                ("total_vram_mib", format!("{}", view.total_vram_mib)),
                ("desktop_pinned_mib", format!("{}", view.desktop_pinned_mib)),
                ("compositor_active", format!("{}", view.compositor_active)),
                ("free_vram_mib", format!("{}", view.free_vram_mib)),
            ]),
        ),
        (
            "selftest",
            json_obj_sorted(&[
                ("runs", format!("{}", view.selftest_runs)),
                (
                    "last",
                    view.last_report
                        .map_or_else(|| String::from("null"), report_str),
                ),
            ]),
        ),
    ]);
    format!("{body}\n")
}

fn legacy_io_qos_status_json(
    policy: &IoQosPolicy,
    tel: &QosTelemetry,
    runs: u64,
    last: Option<&IoQosSelftestReport>,
) -> String {
    let arr = |items: Vec<String>| format!("[{}]", items.join(","));
    let report_str = |r: &IoQosSelftestReport| {
        json_obj_sorted(&[
            (
                "reserved_slot_dispatches",
                format!("{}", r.reserved_slot_dispatches),
            ),
            ("snapshot_p99_us", format!("{}", r.snapshot_p99_us)),
            (
                "snapshot_p99_within_budget",
                format!("{}", r.snapshot_p99_within_budget),
            ),
            ("aged_promotions", format!("{}", r.aged_promotions)),
            (
                "peak_readahead_bytes",
                format!("{}", r.peak_readahead_bytes),
            ),
            (
                "random_collapse_verified",
                format!("{}", r.random_collapse_verified),
            ),
            (
                "suppressed_prefetches",
                format!("{}", r.suppressed_prefetches),
            ),
            ("codec_verified", format!("{}", r.codec_verified)),
            (
                "leaked_inflight_slots",
                format!("{}", r.leaked_inflight_slots),
            ),
        ])
    };
    let body = json_obj_sorted(&[
        ("ok", String::from("true")),
        ("version", format!("{IO_QOS_VERSION}")),
        (
            "policy",
            json_obj_sorted(&[
                ("max_inflight_cmds", format!("{}", policy.max_inflight_cmds)),
                (
                    "reserved_snapshot_slots",
                    format!("{}", policy.reserved_snapshot_slots),
                ),
                (
                    "tier_inflight_caps",
                    arr(policy
                        .tier_inflight_caps
                        .iter()
                        .map(|v| format!("{v}"))
                        .collect()),
                ),
                ("starvation_age_us", format!("{}", policy.starvation_age_us)),
                ("aged_burst_limit", format!("{}", policy.aged_burst_limit)),
                (
                    "readahead_min_bytes",
                    format!("{}", policy.readahead_min_bytes),
                ),
                (
                    "readahead_max_bytes",
                    format!("{}", policy.readahead_max_bytes),
                ),
                (
                    "snapshot_p99_budget_us",
                    format!("{}", policy.snapshot_p99_budget_us),
                ),
                (
                    "elevated_latency_us",
                    format!("{}", policy.elevated_latency_us),
                ),
                (
                    "saturated_latency_us",
                    format!("{}", policy.saturated_latency_us),
                ),
            ]),
        ),
        (
            "telemetry",
            json_obj_sorted(&[
                ("congestion", json_str_strict(tel.congestion.as_str())),
                (
                    "throttle_background",
                    format!("{}", tel.throttle_background),
                ),
                ("total_inflight", format!("{}", tel.total_inflight)),
                (
                    "tier_inflight",
                    arr(tel.tier_inflight.iter().map(|v| format!("{v}")).collect()),
                ),
                (
                    "tier_pending",
                    arr(tel.tier_pending.iter().map(|v| format!("{v}")).collect()),
                ),
                (
                    "tier_dispatched",
                    arr(tel.tier_dispatched.iter().map(|v| format!("{v}")).collect()),
                ),
                (
                    "tier_completed",
                    arr(tel.tier_completed.iter().map(|v| format!("{v}")).collect()),
                ),
                (
                    "reserved_slot_dispatches",
                    format!("{}", tel.reserved_slot_dispatches),
                ),
                ("aged_promotions", format!("{}", tel.aged_promotions)),
                (
                    "suppressed_prefetches",
                    format!("{}", tel.suppressed_prefetches),
                ),
                (
                    "snapshot_p99_within_budget",
                    format!("{}", tel.snapshot_p99_within_budget),
                ),
            ]),
        ),
        (
            "selftest",
            json_obj_sorted(&[
                ("runs", format!("{runs}")),
                (
                    "last",
                    last.map_or_else(|| String::from("null"), report_str),
                ),
            ]),
        ),
    ]);
    format!("{body}\n")
}

fn legacy_media_codec_status_json(view: &MediaCodecStatusView) -> String {
    let report_str = |r: MediaArbiterSelftestReport| {
        json_obj_sorted(&[
            (
                "turing_av1_fallback_verified",
                format!("{}", r.turing_av1_fallback_verified),
            ),
            (
                "vr_120hz_admission_verified",
                format!("{}", r.vr_120hz_admission_verified),
            ),
            (
                "container_quota_verified",
                format!("{}", r.container_quota_verified),
            ),
            (
                "conservation_verified",
                format!("{}", r.conservation_verified),
            ),
            ("codec_verified", format!("{}", r.codec_verified)),
        ])
    };
    let s = &view.profile;
    let p = &view.policy;
    let preferred_vr = s
        .preferred_vr_hardware_codec(p.prefer_hevc_over_h264)
        .map(VideoCodec::as_str);
    let body = json_obj_sorted(&[
        ("ok", String::from("true")),
        ("version", format!("{MEDIA_CODEC_VERSION}")),
        (
            "silicon",
            json_obj_sorted(&[
                ("arch", json_str_strict(s.arch.as_str())),
                ("has_supported_gpu", format!("{}", view.has_supported_gpu)),
                (
                    "gpu_temp_c",
                    view.gpu_temp_c
                        .map_or_else(|| String::from("null"), |v| format!("{v}")),
                ),
                ("max_nvenc_sessions", format!("{}", s.max_nvenc_sessions)),
                ("max_nvdec_sessions", format!("{}", s.max_nvdec_sessions)),
                ("max_enc_mpps", format!("{}", s.max_enc_mpps)),
                ("max_dec_mpps", format!("{}", s.max_dec_mpps)),
                (
                    "supports_av1_encode",
                    format!("{}", s.supports(VideoCodec::Av1, EngineDirection::Encode)),
                ),
                (
                    "supports_av1_decode",
                    format!("{}", s.supports(VideoCodec::Av1, EngineDirection::Decode)),
                ),
                (
                    "preferred_vr_codec",
                    preferred_vr.map_or_else(|| String::from("null"), json_str_strict),
                ),
            ]),
        ),
        (
            "policy",
            json_obj_sorted(&[
                ("vr_reserved_mpps", format!("{}", p.vr_reserved_mpps)),
                (
                    "max_sessions_per_container",
                    format!("{}", p.max_sessions_per_container),
                ),
                (
                    "prefer_hevc_over_h264",
                    format!("{}", p.prefer_hevc_over_h264),
                ),
                (
                    "allow_software_fallback",
                    format!("{}", p.allow_software_fallback),
                ),
                ("thermal_throttle_c", format!("{}", p.thermal_throttle_c)),
            ]),
        ),
        (
            "selftest",
            json_obj_sorted(&[
                ("runs", format!("{}", view.selftest_runs)),
                (
                    "last",
                    view.last_report
                        .map_or_else(|| String::from("null"), report_str),
                ),
            ]),
        ),
    ]);
    format!("{body}\n")
}

fn legacy_resource_quota_status_json(
    live: &RebalanceReport,
    cap: &HostCapacity,
    runs: u64,
    last: Option<QuotaSelftestSummary>,
) -> String {
    let mut budgets_json = String::new();
    for (idx, cls) in WorkloadClass::ALL.iter().enumerate() {
        if idx > 0 {
            budgets_json.push(',');
        }
        let b = cap.default_budget(*cls);
        budgets_json.push_str(&format!(
            "{{\"class\":\"{}\",\"min_floor_mib\":{},\"soft_cap_mib\":{},\"hard_cap_mib\":{},\"max_vcpus\":{},\"cpu_weight\":{}}}",
            b.class.as_str(),
            b.min_floor_mib,
            b.soft_cap_mib,
            b.hard_cap_mib,
            b.max_vcpus,
            b.cpu_weight
        ));
    }
    let selftest_json = match last {
        Some(s) => format!(
            "{{\"runs\":{},\"hosts_verified\":{},\"balloon_rebalances\":{},\"oom_evictions\":{},\"protected_survivals\":{},\"leaked_ram_mib\":{},\"leaked_vcpu_shares\":{}}}",
            runs,
            s.hosts_verified,
            s.balloon_rebalances,
            s.oom_evictions,
            s.protected_survivals,
            s.leaked_ram_mib,
            s.leaked_vcpu_shares
        ),
        None => format!("{{\"runs\":{runs},\"last\":null}}"),
    };
    let live_trimmed = live.to_json();
    let live_body = live_trimmed.trim_end();
    if let Some(prefix) = live_body.strip_suffix('}') {
        format!("{prefix},\"class_budgets\":[{budgets_json}],\"selftest\":{selftest_json}}}\n")
    } else {
        format!("{{\"ok\":true,\"class_budgets\":[{budgets_json}],\"selftest\":{selftest_json}}}\n")
    }
}

fn legacy_perf_profiler_status_json(
    policy: &PerfProfilerPolicy,
    ring: &PerfProfilerRing,
    runs: u64,
    last: Option<PerfProfilerSelftestReport>,
) -> String {
    let policy_clone = policy.clone();
    let all = ring.all_subsystem_stats();
    let sub_vals: Vec<String> = all
        .iter()
        .filter(|s| s.count > 0)
        .map(|s| {
            json_obj_sorted(&[
                ("subsystem", json_str_strict(s.subsystem.as_str())),
                ("count", format!("{}", s.count)),
                ("total_us", format!("{}", s.total_us)),
                ("p50_us", format!("{}", s.p50_us)),
                ("p95_us", format!("{}", s.p95_us)),
                ("p99_us", format!("{}", s.p99_us)),
                ("max_us", format!("{}", s.max_us)),
            ])
        })
        .collect();
    let recent_vals: Vec<String> = ring
        .latest_spans(8)
        .into_iter()
        .map(|e| {
            json_obj_sorted(&[
                ("seq", format!("{}", e.seq)),
                ("cpu_id", format!("{}", e.cpu_id)),
                ("subsystem", json_str_strict(e.subsystem.as_str())),
                ("site_hash", format!("{}", e.site_hash)),
                ("start_us", format!("{}", e.start_us)),
                ("duration_us", format!("{}", e.duration_us)),
            ])
        })
        .collect();
    let report_str = |r: PerfProfilerSelftestReport| {
        json_obj_sorted(&[
            ("ring_spans_recorded", format!("{}", r.ring_spans_recorded)),
            ("ring_retained", format!("{}", r.ring_retained)),
            ("ring_dropped", format!("{}", r.ring_dropped)),
            (
                "percentiles_verified",
                format!("{}", r.percentiles_verified),
            ),
            (
                "jank_attribution_verified",
                format!("{}", r.jank_attribution_verified),
            ),
            (
                "ledger_gate_verified",
                format!("{}", r.ledger_gate_verified),
            ),
            (
                "abab_verdicts_verified",
                format!("{}", r.abab_verdicts_verified),
            ),
            ("codec_verified", format!("{}", r.codec_verified)),
        ])
    };
    let body = json_obj_sorted(&[
        ("ok", String::from("true")),
        ("version", format!("{PERF_POLICY_VERSION}")),
        ("ring_capacity", format!("{SPAN_RING_CAPACITY}")),
        (
            "ring",
            json_obj_sorted(&[
                ("total_recorded", format!("{}", ring.total_recorded())),
                ("retained", format!("{}", ring.len())),
                (
                    "dropped_before_wrap",
                    format!("{}", ring.dropped_before_wrap()),
                ),
            ]),
        ),
        (
            "policy",
            json_obj_sorted(&[
                ("generation", format!("{}", policy_clone.generation)),
                (
                    "frame_budget_us",
                    format!("{}", policy_clone.frame_budget_us),
                ),
                ("severe_jank_us", format!("{}", policy_clone.severe_jank_us)),
                (
                    "abab_min_effect_ppm",
                    format!("{}", policy_clone.abab_min_effect_ppm),
                ),
                (
                    "abab_noise_floor_ppm",
                    format!("{}", policy_clone.abab_noise_floor_ppm),
                ),
                ("ledger_rows", format!("{}", policy_clone.ledger_rows.len())),
            ]),
        ),
        ("subsystems", format!("[{}]", sub_vals.join(","))),
        ("recent_spans", format!("[{}]", recent_vals.join(","))),
        (
            "selftest",
            json_obj_sorted(&[
                ("runs", format!("{runs}")),
                (
                    "last",
                    last.map_or_else(|| String::from("null"), report_str),
                ),
            ]),
        ),
    ]);
    format!("{body}\n")
}

// ---------------------------------------------------------------------------
// Fixture builder
// ---------------------------------------------------------------------------

struct PolicyFixtures {
    acpi_rows: Vec<AcpiTableAuditRow>,
    nvme_identify: [u8; 256],
    nvme_ns: [u8; 256],
    boot_policy: AutonomousDevPolicy,
    boot_hw: BootGuardHardwareView<'static>,
    boot_stats: GuardStats,
    boot_head: [u8; 32],
    boot_report: BootGuardSelftestReport,
    boot_class: DeviceClassification,
    boot_receipt: PolicyAuditReceipt,
    pcr_bank: PcrBank,
    boot_log: MeasuredBootLog,
    mb_policy: ExpectedPcrPolicy,
    mb_report: MeasuredBootSelftestReport,
    llm_view: LlmPolicyStatusView,
    gpu_view: GpuArbiterStatusView,
    io_policy: IoQosPolicy,
    io_tel: QosTelemetry,
    io_report: IoQosSelftestReport,
    media_view: MediaCodecStatusView,
    quota_cap: HostCapacity,
    quota_report: RebalanceReport,
    quota_selftest: QuotaSelftestSummary,
    prof_policy: PerfProfilerPolicy,
    prof_ring: PerfProfilerRing,
    prof_subsystems: Vec<SubsystemStats>,
    prof_recent: Vec<SpanSample>,
    prof_report: PerfProfilerSelftestReport,
}

fn build_fixtures() -> PolicyFixtures {
    let acpi_rows = vec![
        AcpiTableAuditRow {
            signature: *b"FACP",
            revision: 6,
            length: 276,
            phys_addr: 0x7ffe_1000,
            oem_id: *b"AMD   ",
            oem_table_id: *b"CRANOS01",
            checksum_ok: true,
        },
        AcpiTableAuditRow {
            signature: *b"APIC",
            revision: 4,
            length: 184,
            phys_addr: 0x7ffe_2000,
            oem_id: *b"AMD\0  ",
            oem_table_id: *b"APIC00\0 ",
            checksum_ok: true,
        },
        AcpiTableAuditRow {
            signature: *b"SSDT",
            revision: 2,
            length: 8192,
            phys_addr: 0x7ffe_4000,
            oem_id: *b"OEMID ",
            oem_table_id: *b"CPU0IST ",
            checksum_ok: true,
        },
        AcpiTableAuditRow {
            signature: *b"SSDT",
            revision: 2,
            length: 4096,
            phys_addr: 0x7ffe_6000,
            oem_id: *b"OEMID ",
            oem_table_id: *b"GPU0PWR ",
            checksum_ok: false,
        },
        AcpiTableAuditRow {
            signature: *b"DSDT",
            revision: 2,
            length: 65536,
            phys_addr: 0x7ff0_0000,
            oem_id: *b"CRANOS",
            oem_table_id: *b"DSDTMAIN",
            checksum_ok: true,
        },
    ];

    let mut nvme_identify = [b' '; 256];
    nvme_identify[4..16].copy_from_slice(b"S64GNX0R1234");
    nvme_identify[24..46].copy_from_slice(b"Samsung SSD 980 PRO 2T");

    let mut nvme_ns = [0u8; 256];
    nvme_ns[..8].copy_from_slice(&3_907_029_168u64.to_le_bytes());
    nvme_ns[26] = 1; // LBA format 1
    nvme_ns[128 + 4 + 2] = 12; // 4096-byte sectors

    let guard = DriverAdmissionGuard::new([0x63; 32], [0x36; 32], BootCriticalRegistry::new());
    let dev = PciDeviceDescriptor {
        bdf: PciBdf::new(4, 0, 0).unwrap(),
        vendor_id: 0x10de,
        device_id: 0x1f07,
        class_code: 0x03,
        subclass: 0x00,
        prog_if: 0x00,
        dma_capable: true,
        platform_role: PlatformDeviceRole::DiscreteAccelerator,
    };
    let boot_class = guard.classify(&dev);
    let boot_policy = *guard.policy();
    let boot_stats = guard.stats();
    let boot_head = guard.audit_head_hash();
    let boot_report = BootGuardSelftestReport {
        passed: true,
        classifications_verified: 14,
        adversarial_probes_tested: 1000,
        adversarial_probes_denied: 1000,
        unauthorized_admissions: 0,
        policy_corruptions: 0,
        ledger_roundtrip_verified: true,
        audit_chain_verified: true,
        audit_receipts_recorded: 18,
    };
    let boot_hw = BootGuardHardwareView {
        iommu_hw_present: true,
        iommu_pci_isolatable: true,
        iommu_quarantined: false,
        watchdog_kind: "amd-fch \"wdt\"\\0",
        watchdog_bdf: Some((0x00, 0x14, 3)),
        watchdog_armed: true,
        boot_slots_mounted: true,
        active_slot: "stable-A",
    };
    let boot_receipt = PolicyAuditReceipt {
        seq: 7,
        prev_chain_hash: [0u8; 32],
        operation: AdmissionOperation::DriverTrial,
        criticality: DriverCriticality::ManagedAcceleratorsAndSecondaryStorage,
        target_device_id: dev.canonical_device_id(),
        artifact_sha256: [0x11; 32],
        test_receipt_hash: [0x22; 32],
        admitted: true,
        denial: None,
        owner_authorized: true,
        timestamp_secs: 42,
        chain_hash: [0xab; 32],
    };

    let mut pcr_bank = PcrBank::new();
    let mut boot_log = MeasuredBootLog::new();
    let _ = boot_log.append_and_extend(
        &mut pcr_bank,
        PcrSlot::Pcr0FirmwareAcpi,
        "uefi-acpi-rsdp",
        sha256_bytes(b"fw"),
        100,
    );
    let _ = boot_log.append_and_extend(
        &mut pcr_bank,
        PcrSlot::Pcr1BootloaderSlots,
        "cranos.efi",
        sha256_bytes(b"efi"),
        200,
    );
    let _ = boot_log.append_and_extend(
        &mut pcr_bank,
        PcrSlot::Pcr2KernelElf,
        "cranos-kernel \"v22\"\\x\t\n",
        sha256_bytes(b"elf"),
        300,
    );
    let _ = boot_log.append_and_extend(
        &mut pcr_bank,
        PcrSlot::Pcr3SystemPayloads,
        "system-payloads",
        sha256_bytes(b"sys"),
        400,
    );
    pcr_bank.finalize_boot();
    let mb_policy =
        ExpectedPcrPolicy::from_verified_bank(1, CORE_BOOT_PCR_MASK, &pcr_bank).unwrap_or_default();
    let mb_report = MeasuredBootSelftestReport {
        boot_events_measured: 4,
        replay_verified: true,
        order_swap_detected: true,
        unseal_gate_verified: true,
        kernel_promotion_verified: true,
        codec_verified: true,
    };

    let mut pacer = LlmCoexistencePacer::default();
    let budget = pacer.evaluate(CoexistenceInput {
        gpu_temp_c: 78,
        cpu_temp_c: 74,
        gpu_power_mw: 95_000,
        active_venus_clients: 2,
        vr_streaming_active: false,
        vram_total_mib: 8192,
        vram_model_base_mib: 4096,
    });
    let llm_view = LlmPolicyStatusView {
        gpu_temp_c: Some(78),
        cpu_temp_c: Some(74),
        active_venus_clients: 2,
        vr_streaming_active: false,
        budget,
        evaluations: pacer.evaluations(),
        backoff_entries: pacer.backoff_entries(),
        hard_pause_entries: pacer.hard_pause_entries(),
        selftest_runs: 2,
        last_report: Some(LlmPolicySelftestReport {
            pacer_checks_passed: 8,
            max_graphics_step_budget_us: 8_000,
            thermal_hysteresis_verified: true,
            kv_queries_verified: 12,
            kv_invalidations_verified: 3,
            speculative_rounds_verified: 10,
            peak_draft_depth_reached: 4,
            parity_fault_fail_closed_verified: true,
        }),
    };

    let gpu_view = GpuArbiterStatusView {
        policy: GpuArbiterPolicy {
            driver_gsp_reserve_mib: 512,
            safety_headroom_mib: 128,
            vr_slice_us: 4_000,
            venus_slice_us: 8_000,
            idle_llm_slice_us: 16_000,
            starvation_age_us: 32_000,
            max_queued_jobs_per_tenant: 16,
        },
        total_vram_mib: 8192,
        desktop_pinned_mib: 96,
        compositor_active: true,
        free_vram_mib: 7456,
        selftest_runs: 1,
        last_report: Some(GpuArbiterSelftestReport {
            solo_llm_cache_mib: 3500,
            shrunk_llm_cache_mib: 2316,
            regrown_llm_cache_mib: 3500,
            vram_conservation_verified: true,
            realtime_preemption_verified: true,
            anti_starvation_verified: true,
            queue_flood_contained: true,
            codec_verified: true,
        }),
    };

    let io_policy = IoQosPolicy::default();
    let io_sched = IoQosScheduler::new(io_policy).unwrap();
    let io_tel = io_sched.telemetry();
    let io_report = IoQosSelftestReport {
        reserved_slot_dispatches: 12,
        snapshot_p99_us: 320,
        snapshot_p99_within_budget: true,
        aged_promotions: 3,
        peak_readahead_bytes: 524_288,
        random_collapse_verified: true,
        suppressed_prefetches: 5,
        codec_verified: true,
        leaked_inflight_slots: 0,
    };

    let media_view = MediaCodecStatusView {
        profile: MediaSiliconProfile::turing_sm75(),
        has_supported_gpu: true,
        gpu_temp_c: Some(67),
        policy: MediaCodecPolicy {
            vr_reserved_mpps: 300,
            max_sessions_per_container: 4,
            prefer_hevc_over_h264: true,
            allow_software_fallback: true,
            thermal_throttle_c: 86,
        },
        selftest_runs: 1,
        last_report: Some(MediaArbiterSelftestReport {
            turing_av1_fallback_verified: true,
            vr_120hz_admission_verified: true,
            container_quota_verified: true,
            conservation_verified: true,
            codec_verified: true,
        }),
    };

    let quota_cap = HostCapacity::from_hardware(65_536, 16);
    let mut arb = ResourceArbiter::new(quota_cap);
    let _ = arb.register(
        WorkloadSpec::from_host(
            WorkloadId(1),
            "desktop",
            WorkloadClass::ProtectedHost,
            &quota_cap,
        )
        .with_resident_mib(2048),
    );
    let _ = arb.register(WorkloadSpec::from_host(
        WorkloadId(2),
        "core_services",
        WorkloadClass::CoreService,
        &quota_cap,
    ));
    let _ = arb.register(
        WorkloadSpec::from_host(
            WorkloadId(4),
            "loaded_llm",
            WorkloadClass::LlmModel,
            &quota_cap,
        )
        .with_resident_mib(24_576),
    );
    let quota_report = arb.rebalance();
    let quota_selftest = QuotaSelftestSummary {
        hosts_verified: 4,
        balloon_rebalances: 6,
        oom_evictions: 2,
        protected_survivals: 8,
        leaked_ram_mib: 0,
        leaked_vcpu_shares: 0,
    };

    let prof_policy = PerfProfilerPolicy::default();
    let mut prof_ring = PerfProfilerRing::new();
    for i in 0..10u64 {
        let sub = match i % 3 {
            0 => PerfSubsystem::DesktopCompositor,
            1 => PerfSubsystem::LlmPrefillDecode,
            _ => PerfSubsystem::StorageServiceRpc,
        };
        prof_ring.record_span((i % 4) as u16, sub, 0x100 + i, 1000 + i * 50, 120 + i * 15);
    }
    let prof_subsystems = prof_ring.all_subsystem_stats().to_vec();
    let prof_recent = prof_ring.latest_spans(8);
    let prof_report = PerfProfilerSelftestReport {
        ring_spans_recorded: 512,
        ring_retained: 256,
        ring_dropped: 256,
        percentiles_verified: true,
        jank_attribution_verified: true,
        ledger_gate_verified: true,
        abab_verdicts_verified: true,
        codec_verified: true,
    };

    PolicyFixtures {
        acpi_rows,
        nvme_identify,
        nvme_ns,
        boot_policy,
        boot_hw,
        boot_stats,
        boot_head,
        boot_report,
        boot_class,
        boot_receipt,
        pcr_bank,
        boot_log,
        mb_policy,
        mb_report,
        llm_view,
        gpu_view,
        io_policy,
        io_tel,
        io_report,
        media_view,
        quota_cap,
        quota_report,
        quota_selftest,
        prof_policy,
        prof_ring,
        prof_subsystems,
        prof_recent,
        prof_report,
    }
}

// ---------------------------------------------------------------------------
// 1. 100% Byte-for-Byte Parity Tests across ALL 12 target kernel modules
// ---------------------------------------------------------------------------

#[test]
fn parity_acpi_nvme_and_snapshot_create() {
    let fx = build_fixtures();

    // ACPI audit report
    let oem = *b"CRAN\x00 ";
    let legacy_acpi = legacy_acpi_audit_report(2, &oem, 0x7ffe_0000, &fx.acpi_rows);
    let mut opt_acpi = String::new();
    write_acpi_audit_header_into(&mut opt_acpi, 2, &oem, 0x7ffe_0000);
    let mut ssdt_idx = 0usize;
    let mut bad = 0usize;
    for row in &fx.acpi_rows {
        if !row.checksum_ok {
            bad += 1;
        }
        write_acpi_audit_row_into(&mut opt_acpi, row, &mut ssdt_idx);
    }
    write_acpi_audit_summary_into(&mut opt_acpi, fx.acpi_rows.len(), bad);
    assert_eq!(opt_acpi, legacy_acpi);

    // NVMe controller identity & geometry
    let (leg_serial, leg_model) = legacy_nvme_identity(&fx.nvme_identify);
    let (opt_serial, opt_model) = nvme_identity_slices(&fx.nvme_identify);
    assert_eq!(opt_serial, leg_serial);
    assert_eq!(opt_model, leg_model);
    assert!(nvme_identity_matches(
        &fx.nvme_identify,
        &leg_serial,
        &leg_model
    ));
    assert!(!nvme_identity_matches(
        &fx.nvme_identify,
        "WRONG",
        &leg_model
    ));

    // Empty model falls back to "NVMe SSD"
    let blank_id = [b' '; 64];
    assert_eq!(nvme_identity_slices(&blank_id), ("", "NVMe SSD"));
    assert_eq!(
        nvme_namespace_geometry(&fx.nvme_ns),
        legacy_nvme_geometry(&fx.nvme_ns)
    );
    assert_eq!(
        nvme_namespace_geometry(&fx.nvme_ns),
        Some((4096, 3_907_029_168))
    );

    // NVMe bulk pure math
    assert_eq!(
        nvme_bulk_piece_bytes(1024 * 1024, 512 * 1024, 4096),
        512 * 1024
    );
    assert_eq!(nvme_bulk_piece_bytes(10_000, 512 * 1024, 4096), 8192);
    assert!(nvme_bulk_transfer_valid(4096, 8192, 4096, 512 * 1024));
    assert!(!nvme_bulk_transfer_valid(512, 4096, 4096, 512 * 1024));
    assert_eq!(nvme_bulk_share(true, true, 16, 12), 16);
    assert_eq!(nvme_bulk_share(false, true, 16, 12), 1);
    assert_eq!(nvme_bulk_share(false, false, 16, 12), 12);
    assert_eq!(nvme_bulk_share(false, false, 16, 4), 4);

    // Snapshot store unmounted JSON across all 4 phases
    let phases = [
        StoreInitPhase::Idle,
        StoreInitPhase::Creating {
            done_bytes: 256 << 20,
            total_bytes: 4096 << 20,
            paused: true,
        },
        StoreInitPhase::Ready {
            capacity_bytes: 8192 << 20,
        },
        StoreInitPhase::Unavailable {
            message: String::from("disk \"vol0\"\\full\nplease free space"),
        },
    ];
    let mut out = String::new();
    for phase in &phases {
        for act in [
            CreateActivity::IdleOrEnding,
            CreateActivity::ProgramRunning,
            CreateActivity::ProgramStarting,
        ] {
            out.clear();
            write_snapshot_unmounted_status_json_into(&mut out, phase, act);
            assert_eq!(out, legacy_snapshot_unmounted_json(phase, act));
        }
    }
}

#[test]
fn parity_all_eight_kernel_policy_endpoints() {
    let fx = build_fixtures();
    let mut out = String::new();

    // 1. boot_driver_guard (status with Some/None, evaluate Ok/Err, selftest, parse_hex_32)
    let mut hex_out = String::new();
    push_hex_32(&mut hex_out, &fx.boot_head);
    assert_eq!(hex_out, legacy_hex_32(&fx.boot_head));
    assert_eq!(parse_hex_32(&hex_out), Some(fx.boot_head));
    assert_eq!(
        parse_hex_32(&format!("  0x{}  ", hex_out.to_ascii_uppercase())),
        Some(fx.boot_head)
    );

    // Verify BootGuardSelftestReport::write_json_into parity too
    let mut runtime_rep = String::new();
    fx.boot_report.write_json_into(&mut runtime_rep);
    assert_eq!(runtime_rep, legacy_boot_guard_report(&fx.boot_report));

    write_boot_driver_guard_status_json_into(
        &mut out,
        &fx.boot_policy,
        &fx.boot_hw,
        &fx.boot_stats,
        &fx.boot_head,
        3,
        Some(&fx.boot_report),
    );
    assert_eq!(
        out,
        legacy_boot_guard_status_json(
            &fx.boot_policy,
            &fx.boot_hw,
            &fx.boot_stats,
            &fx.boot_head,
            3,
            Some(&fx.boot_report),
        )
    );

    let hw_no_wd = BootGuardHardwareView {
        watchdog_bdf: None,
        watchdog_armed: false,
        ..fx.boot_hw
    };
    out.clear();
    write_boot_driver_guard_status_json_into(
        &mut out,
        &fx.boot_policy,
        &hw_no_wd,
        &fx.boot_stats,
        &fx.boot_head,
        0,
        None,
    );
    assert_eq!(
        out,
        legacy_boot_guard_status_json(
            &fx.boot_policy,
            &hw_no_wd,
            &fx.boot_stats,
            &fx.boot_head,
            0,
            None,
        )
    );

    out.clear();
    write_boot_driver_guard_eval_json_into(
        &mut out,
        AdmissionOperation::DriverTrial,
        &fx.boot_class,
        Ok(&fx.boot_receipt),
        7,
        &fx.boot_head,
    );
    assert!(out.contains("\"admitted\":true"));
    assert!(out.contains(&legacy_hex_32(&fx.boot_receipt.chain_hash)));

    out.clear();
    write_boot_driver_guard_eval_json_into(
        &mut out,
        AdmissionOperation::DriverInstall,
        &fx.boot_class,
        Err(GuardDenial::MissingTestReceipt),
        7,
        &fx.boot_head,
    );
    assert!(out.contains("\"admitted\":false"));
    assert!(out.contains(GuardDenial::MissingTestReceipt.as_str()));

    out.clear();
    write_boot_driver_guard_selftest_json_into(&mut out, &fx.boot_report, 4, &fx.boot_hw);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"selftest_runs\":4,\"iommu_hw_present\":true,\"iommu_pci_isolatable\":true,\"watchdog_present\":true,\"watchdog_armed\":true,\"report\":{}}}\n",
            legacy_boot_guard_report(&fx.boot_report),
        )
    );
    let wdat_hw = BootGuardHardwareView {
        watchdog_kind: "acpi-wdat",
        watchdog_bdf: None,
        watchdog_armed: true,
        ..fx.boot_hw
    };
    assert!(wdat_hw.watchdog_present());
    out.clear();
    write_boot_driver_guard_selftest_json_into(&mut out, &fx.boot_report, 4, &wdat_hw);
    assert!(out.contains("\"watchdog_present\":true,\"watchdog_armed\":true"));

    // 2. measured_boot_policy
    let mb_view = MeasuredBootStatusView {
        bank: &fx.pcr_bank,
        events: fx.boot_log.events(),
        log_replay_verified: true,
        auto_unseal_granted: true,
        policy_generation: fx.mb_policy.policy_generation,
        required_pcr_mask: fx.mb_policy.required_pcr_mask,
        selftest_runs: 2,
        last_report: Some(fx.mb_report),
    };
    out.clear();
    write_measured_boot_status_json_into(&mut out, &mb_view);
    assert_eq!(out, legacy_measured_boot_status_json(&mb_view));

    let mb_none = MeasuredBootStatusView {
        last_report: None,
        ..mb_view
    };
    out.clear();
    write_measured_boot_status_json_into(&mut out, &mb_none);
    assert_eq!(out, legacy_measured_boot_status_json(&mb_none));

    out.clear();
    write_measured_boot_selftest_json_into(&mut out, 2, &fx.mb_report);
    assert!(out.starts_with("{\"ok\":true,\"report\":{\"boot_events_measured\":4,"));
    assert!(out.ends_with(",\"runs\":2}\n"));

    // 3. llm_runtime_policy
    out.clear();
    write_llm_policy_status_json_into(&mut out, &fx.llm_view);
    assert_eq!(out, legacy_llm_policy_status_json(&fx.llm_view));

    let llm_null = LlmPolicyStatusView {
        gpu_temp_c: None,
        cpu_temp_c: None,
        last_report: None,
        ..fx.llm_view
    };
    out.clear();
    write_llm_policy_status_json_into(&mut out, &llm_null);
    assert_eq!(out, legacy_llm_policy_status_json(&llm_null));

    out.clear();
    write_llm_policy_selftest_json_into(&mut out, 2, fx.llm_view.last_report.as_ref().unwrap());
    assert!(out.starts_with("{\"ok\":true,\"report\":{\"kv_invalidations_verified\":3,"));
    assert!(out.ends_with(&format!(
        ",\"selftest_runs\":2,\"version\":{LLM_POLICY_VERSION}}}\n"
    )));

    // 4. gpu_queue_arbiter
    out.clear();
    write_gpu_arbiter_status_json_into(&mut out, &fx.gpu_view);
    assert_eq!(out, legacy_gpu_arbiter_status_json(&fx.gpu_view));

    let gpu_none = GpuArbiterStatusView {
        last_report: None,
        ..fx.gpu_view
    };
    out.clear();
    write_gpu_arbiter_status_json_into(&mut out, &gpu_none);
    assert_eq!(out, legacy_gpu_arbiter_status_json(&gpu_none));

    out.clear();
    write_gpu_arbiter_selftest_json_into(&mut out, 1, fx.gpu_view.last_report.as_ref().unwrap());
    assert!(out.starts_with("{\"ok\":true,\"report\":{\"anti_starvation_verified\":true,"));
    assert!(out.ends_with(&format!(
        ",\"selftest_runs\":1,\"version\":{GPU_ARBITER_VERSION}}}\n"
    )));

    // 5. io_qos_scheduler
    out.clear();
    write_io_qos_status_json_into(&mut out, &fx.io_policy, &fx.io_tel, 3, Some(&fx.io_report));
    assert_eq!(
        out,
        legacy_io_qos_status_json(&fx.io_policy, &fx.io_tel, 3, Some(&fx.io_report))
    );

    out.clear();
    write_io_qos_status_json_into(&mut out, &fx.io_policy, &fx.io_tel, 0, None);
    assert_eq!(
        out,
        legacy_io_qos_status_json(&fx.io_policy, &fx.io_tel, 0, None)
    );

    out.clear();
    write_io_qos_selftest_json_into(&mut out, 3, &fx.io_report);
    assert!(out.starts_with("{\"ok\":true,\"report\":{\"aged_promotions\":3,"));
    assert!(out.ends_with(&format!(
        ",\"selftest_runs\":3,\"version\":{IO_QOS_VERSION}}}\n"
    )));

    // 6. media_codec_arbiter (Turing + software-only null codec/temp)
    out.clear();
    write_media_codec_status_json_into(&mut out, &fx.media_view);
    assert_eq!(out, legacy_media_codec_status_json(&fx.media_view));

    let media_sw = MediaCodecStatusView {
        profile: MediaSiliconProfile::software_only(),
        has_supported_gpu: false,
        gpu_temp_c: None,
        last_report: None,
        ..fx.media_view
    };
    out.clear();
    write_media_codec_status_json_into(&mut out, &media_sw);
    assert_eq!(out, legacy_media_codec_status_json(&media_sw));

    out.clear();
    write_media_codec_selftest_json_into(&mut out, 1, fx.media_view.last_report.as_ref().unwrap());
    assert!(out.starts_with("{\"ok\":true,\"report\":{\"codec_verified\":true,"));
    assert!(out.ends_with(&format!(
        ",\"selftest_runs\":1,\"version\":{MEDIA_CODEC_VERSION}}}\n"
    )));

    // 7. resource_quota (Some & None selftest)
    out.clear();
    write_resource_quota_status_json_into(
        &mut out,
        &fx.quota_report,
        &fx.quota_cap,
        2,
        Some(fx.quota_selftest),
    );
    assert_eq!(
        out,
        legacy_resource_quota_status_json(
            &fx.quota_report,
            &fx.quota_cap,
            2,
            Some(fx.quota_selftest)
        )
    );

    out.clear();
    write_resource_quota_status_json_into(&mut out, &fx.quota_report, &fx.quota_cap, 0, None);
    assert_eq!(
        out,
        legacy_resource_quota_status_json(&fx.quota_report, &fx.quota_cap, 0, None)
    );

    out.clear();
    write_resource_quota_selftest_json_into(&mut out, 2, fx.quota_selftest);
    assert_eq!(
        out,
        "{\"ok\":true,\"runs\":2,\"hosts_verified\":4,\"balloon_rebalances\":6,\"oom_evictions\":2,\"protected_survivals\":8,\"leaked_ram_mib\":0,\"leaked_vcpu_shares\":0}\n"
    );

    // 8. perf_profiler_policy
    let prof_view = PerfProfilerStatusView {
        policy_generation: fx.prof_policy.generation,
        frame_budget_us: fx.prof_policy.frame_budget_us,
        severe_jank_us: fx.prof_policy.severe_jank_us,
        abab_min_effect_ppm: fx.prof_policy.abab_min_effect_ppm,
        abab_noise_floor_ppm: fx.prof_policy.abab_noise_floor_ppm,
        ledger_rows: fx.prof_policy.ledger_rows.len(),
        total_recorded: fx.prof_ring.total_recorded(),
        retained: fx.prof_ring.len(),
        dropped_before_wrap: fx.prof_ring.dropped_before_wrap(),
        subsystems: &fx.prof_subsystems,
        recent_spans: &fx.prof_recent,
        selftest_runs: 1,
        last_report: Some(fx.prof_report),
    };
    out.clear();
    write_perf_profiler_status_json_into(&mut out, &prof_view);
    assert_eq!(
        out,
        legacy_perf_profiler_status_json(&fx.prof_policy, &fx.prof_ring, 1, Some(fx.prof_report))
    );

    out.clear();
    write_perf_profiler_selftest_json_into(&mut out, 1, &fx.prof_report);
    assert!(out.starts_with("{\"ok\":true,\"report\":{\"abab_verdicts_verified\":true,"));
    assert!(out.ends_with(",\"runs\":1}\n"));
}

// ---------------------------------------------------------------------------
// 2. 10,000-Cycle Steady-State (0, 0) Zero-Allocation Canary across ALL 12 Modules
// ---------------------------------------------------------------------------

#[test]
fn zero_alloc_canary_10k_cycles_all_twelve_modules() {
    let fx = build_fixtures();
    let oem = *b"CRANOS";
    let phase_creating = StoreInitPhase::Creating {
        done_bytes: 512 << 20,
        total_bytes: 4096 << 20,
        paused: false,
    };
    let mb_view = MeasuredBootStatusView {
        bank: &fx.pcr_bank,
        events: fx.boot_log.events(),
        log_replay_verified: true,
        auto_unseal_granted: true,
        policy_generation: fx.mb_policy.policy_generation,
        required_pcr_mask: fx.mb_policy.required_pcr_mask,
        selftest_runs: 2,
        last_report: Some(fx.mb_report),
    };
    let mut recent_scratch = Vec::with_capacity(8);
    fx.prof_ring.latest_spans_into(8, &mut recent_scratch);
    let mut out = String::with_capacity(8192);
    let mut hex_str = String::with_capacity(64);
    push_hex_32(&mut hex_str, &fx.boot_head);

    // Warm up buffer once.
    write_measured_boot_status_json_into(&mut out, &mb_view);
    assert!(out.capacity() >= 4096);

    let (allocs, bytes, checksum) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..10_000usize {
            // 1. ACPI audit report
            out.clear();
            write_acpi_audit_header_into(&mut out, 2, &oem, 0x7ffe_0000);
            let mut ssdt = 0usize;
            for r in &fx.acpi_rows {
                write_acpi_audit_row_into(&mut out, r, &mut ssdt);
            }
            write_acpi_audit_summary_into(&mut out, fx.acpi_rows.len(), 1);
            acc = acc.wrapping_add(out.len());

            // 2 & 3. NVMe controller & bulk
            let matched = nvme_identity_matches(
                black_box(&fx.nvme_identify),
                "S64GNX0R1234",
                "Samsung SSD 980 PRO 2T",
            );
            let geom = nvme_namespace_geometry(black_box(&fx.nvme_ns)).unwrap();
            let piece = nvme_bulk_piece_bytes(1024 * 1024, 512 * 1024, 4096);
            let valid = nvme_bulk_transfer_valid(4096, 8192, geom.0, piece);
            acc = acc.wrapping_add(usize::from(matched) + usize::from(valid) + geom.0);

            // 4. Snapshot store create unmounted JSON
            out.clear();
            write_snapshot_unmounted_status_json_into(
                &mut out,
                &phase_creating,
                CreateActivity::ProgramRunning,
            );
            acc = acc.wrapping_add(out.len());

            // 5. boot_driver_guard (parse_hex_32 + status + eval + selftest)
            let parsed = parse_hex_32(black_box(&hex_str)).unwrap();
            out.clear();
            write_boot_driver_guard_status_json_into(
                &mut out,
                &fx.boot_policy,
                &fx.boot_hw,
                &fx.boot_stats,
                &parsed,
                3,
                Some(&fx.boot_report),
            );
            acc = acc.wrapping_add(out.len());
            out.clear();
            write_boot_driver_guard_eval_json_into(
                &mut out,
                AdmissionOperation::DriverTrial,
                &fx.boot_class,
                Ok(&fx.boot_receipt),
                7,
                &parsed,
            );
            acc = acc.wrapping_add(out.len());

            // 6. measured_boot_policy
            out.clear();
            write_measured_boot_status_json_into(&mut out, &mb_view);
            acc = acc.wrapping_add(out.len());

            // 7. llm_runtime_policy
            out.clear();
            write_llm_policy_status_json_into(&mut out, &fx.llm_view);
            acc = acc.wrapping_add(out.len());

            // 8. gpu_queue_arbiter
            out.clear();
            write_gpu_arbiter_status_json_into(&mut out, &fx.gpu_view);
            acc = acc.wrapping_add(out.len());

            // 9. io_qos_scheduler
            out.clear();
            write_io_qos_status_json_into(
                &mut out,
                &fx.io_policy,
                &fx.io_tel,
                3,
                Some(&fx.io_report),
            );
            acc = acc.wrapping_add(out.len());

            // 10. media_codec_arbiter
            out.clear();
            write_media_codec_status_json_into(&mut out, &fx.media_view);
            acc = acc.wrapping_add(out.len());

            // 11. resource_quota
            out.clear();
            write_resource_quota_status_json_into(
                &mut out,
                &fx.quota_report,
                &fx.quota_cap,
                2,
                Some(fx.quota_selftest),
            );
            acc = acc.wrapping_add(out.len());

            // 12. perf_profiler_policy (including latest_spans_into!)
            let subs = fx.prof_ring.all_subsystem_stats();
            fx.prof_ring.latest_spans_into(8, &mut recent_scratch);
            let prof_view = PerfProfilerStatusView {
                policy_generation: fx.prof_policy.generation,
                frame_budget_us: fx.prof_policy.frame_budget_us,
                severe_jank_us: fx.prof_policy.severe_jank_us,
                abab_min_effect_ppm: fx.prof_policy.abab_min_effect_ppm,
                abab_noise_floor_ppm: fx.prof_policy.abab_noise_floor_ppm,
                ledger_rows: fx.prof_policy.ledger_rows.len(),
                total_recorded: fx.prof_ring.total_recorded(),
                retained: fx.prof_ring.len(),
                dropped_before_wrap: fx.prof_ring.dropped_before_wrap(),
                subsystems: &subs,
                recent_spans: &recent_scratch,
                selftest_runs: 1,
                last_report: Some(fx.prof_report),
            };
            out.clear();
            write_perf_profiler_status_json_into(&mut out, &prof_view);
            acc = acc.wrapping_add(out.len());
        }
        black_box(acc)
    });

    assert!(checksum > 0);
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "steady-state 10,000-cycle policy/ACPI/NVMe/snapshot canary must allocate 0 bytes"
    );
}

// ---------------------------------------------------------------------------
// 3. 600+ Adversarial Malformed / Boundary Probes (0 Panics, Fail-Closed)
// ---------------------------------------------------------------------------

struct Xorshift64(u64);

impl Xorshift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn fill(&mut self, buf: &mut [u8]) {
        for b in buf.iter_mut() {
            *b = (self.next() & 0xFF) as u8;
        }
    }
}

#[test]
fn adversarial_600_malformed_probes_fail_closed_zero_panics() {
    let fx = build_fixtures();
    let mut rng = Xorshift64(0x2140_CAFE_BABE_1337);
    let mut probes = 0usize;
    let mut out = String::with_capacity(4096);

    // 120 adversarial ACPI ASCII & SSDT index probes
    for case in 0..120usize {
        let mut raw = [0u8; 8];
        rng.fill(&mut raw);
        let mut buf = [0u8; 16];
        let got = clean_acpi_ascii_into(&raw, &mut buf);
        let expected: String = raw
            .iter()
            .copied()
            .filter(|&b| (0x20..=0x7E).contains(&b))
            .map(|b| b as char)
            .collect::<String>()
            .trim()
            .into();
        assert_eq!(got, expected);

        let row = AcpiTableAuditRow {
            signature: if case % 3 == 0 {
                *b"SSDT"
            } else {
                [raw[0], raw[1], raw[2], raw[3]]
            },
            revision: raw[4],
            length: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            phys_addr: rng.next(),
            oem_id: [raw[0], raw[1], raw[2], raw[3], raw[4], raw[5]],
            oem_table_id: raw,
            checksum_ok: (case & 1) == 0,
        };
        let mut ssdt = case * 7;
        out.clear();
        write_acpi_audit_row_into(&mut out, &row, &mut ssdt);
        assert!(out.ends_with('\n'));
        probes += 1;
    }

    // 120 adversarial NVMe Identify Controller & Identify Namespace buffers
    for case in 0..120usize {
        let len = (case * 5) % 210;
        let mut buf = vec![0u8; len];
        rng.fill(&mut buf);
        let (serial, model) = nvme_identity_slices(&buf);
        assert!(!model.is_empty());
        if len >= 64 {
            let (ls, lm) = legacy_nvme_identity(&buf);
            assert_eq!((serial, model), (ls.as_str(), lm.as_str()));
        }
        let geom = nvme_namespace_geometry(&buf);
        if len >= 192 {
            assert_eq!(geom, legacy_nvme_geometry(&buf));
        }
        let _ = nvme_bulk_piece_bytes(len * 1024, 512 * 1024, if case == 0 { 0 } else { 4096 });
        let _ = nvme_bulk_transfer_valid(rng.next(), len, if case == 0 { 0 } else { 512 }, 4096);
        probes += 1;
    }

    // 120 adversarial parse_hex_32 probes
    for case in 0..120usize {
        let len = case % 80;
        let mut s = String::new();
        for _ in 0..len {
            let c = match rng.next() % 24 {
                0..=9 => (b'0' + (rng.next() % 10) as u8) as char,
                10..=15 => (b'a' + (rng.next() % 6) as u8) as char,
                16..=19 => (b'A' + (rng.next() % 6) as u8) as char,
                20 => 'x',
                21 => ' ',
                22 => 'z',
                _ => 'Я',
            };
            s.push(c);
        }
        let parsed = parse_hex_32(&s);
        if let Some(bytes) = parsed {
            let mut back = String::new();
            push_hex_32(&mut back, &bytes);
            assert_eq!(parse_hex_32(&back), Some(bytes));
        }
        probes += 1;
    }

    // 120 adversarial hostile JSON strings & boundary PCI BDFs in boot_driver_guard + snapshot
    for case in 0..120usize {
        let mut hostile = String::new();
        for _ in 0..(case % 48) {
            let v = (rng.next() % 133) as u32;
            match v {
                0..=127 => hostile.push(char::from_u32(v).unwrap()),
                128 => hostile.push('"'),
                129 => hostile.push('\\'),
                130 => hostile.push('\x08'),
                131 => hostile.push('\x0c'),
                _ => hostile.push('🚀'),
            }
        }
        let hw = BootGuardHardwareView {
            watchdog_kind: &hostile,
            watchdog_bdf: (case % 2 == 0).then_some((
                (case & 0xFF) as u8,
                (case & 0x1F) as u8,
                (case & 0x07) as u8,
            )),
            active_slot: &hostile,
            ..fx.boot_hw
        };
        out.clear();
        write_boot_driver_guard_status_json_into(
            &mut out,
            &fx.boot_policy,
            &hw,
            &fx.boot_stats,
            &fx.boot_head,
            u64::MAX - case as u64,
            Some(&fx.boot_report),
        );
        assert_eq!(
            out,
            legacy_boot_guard_status_json(
                &fx.boot_policy,
                &hw,
                &fx.boot_stats,
                &fx.boot_head,
                u64::MAX - case as u64,
                Some(&fx.boot_report),
            )
        );

        let phase = StoreInitPhase::Unavailable {
            message: hostile.clone(),
        };
        out.clear();
        write_snapshot_unmounted_status_json_into(&mut out, &phase, CreateActivity::IdleOrEnding);
        assert_eq!(
            out,
            legacy_snapshot_unmounted_json(&phase, CreateActivity::IdleOrEnding)
        );
        probes += 1;
    }

    // 120 adversarial boundary counter/sensor probes across remaining 6 policy endpoints
    for case in 0..120usize {
        let temp_opt = (case % 3 != 0).then_some((case * 3) as u8);
        let llm = LlmPolicyStatusView {
            gpu_temp_c: temp_opt,
            cpu_temp_c: (case % 4 != 0).then_some(u8::MAX),
            active_venus_clients: if case == 0 { u16::MAX } else { case as u16 },
            vr_streaming_active: (case & 1) != 0,
            evaluations: rng.next(),
            backoff_entries: rng.next(),
            hard_pause_entries: rng.next(),
            selftest_runs: rng.next(),
            last_report: (case & 2 != 0).then_some(fx.llm_view.last_report.unwrap()),
            ..fx.llm_view
        };
        out.clear();
        write_llm_policy_status_json_into(&mut out, &llm);
        assert_eq!(out, legacy_llm_policy_status_json(&llm));

        let gpu = GpuArbiterStatusView {
            total_vram_mib: if case == 0 { u32::MAX } else { 8192 },
            desktop_pinned_mib: case as u32,
            compositor_active: (case & 1) == 0,
            free_vram_mib: (rng.next() & 0xFFFF) as u32,
            selftest_runs: rng.next(),
            last_report: (case & 4 != 0).then_some(fx.gpu_view.last_report.unwrap()),
            ..fx.gpu_view
        };
        out.clear();
        write_gpu_arbiter_status_json_into(&mut out, &gpu);
        assert_eq!(out, legacy_gpu_arbiter_status_json(&gpu));

        let media = MediaCodecStatusView {
            profile: if case % 2 == 0 {
                MediaSiliconProfile::turing_sm75()
            } else {
                MediaSiliconProfile::software_only()
            },
            has_supported_gpu: case % 2 == 0,
            gpu_temp_c: temp_opt,
            selftest_runs: rng.next(),
            last_report: (case & 1 != 0).then_some(fx.media_view.last_report.unwrap()),
            ..fx.media_view
        };
        out.clear();
        write_media_codec_status_json_into(&mut out, &media);
        assert_eq!(out, legacy_media_codec_status_json(&media));
        probes += 1;
    }

    assert!(probes >= 600, "expected >= 600 probes, ran {probes}");
}

// ---------------------------------------------------------------------------
// 4. Paired ABAB (--release) Benchmarks across ALL Hot-Path Groups
// ---------------------------------------------------------------------------

fn run_abab<A, B>(name: &str, iters: usize, mut legacy: A, mut opt: B)
where
    A: FnMut() -> usize,
    B: FnMut() -> usize,
{
    let iters = if cfg!(debug_assertions) {
        iters.min(32)
    } else {
        iters
    };
    let _ = black_box(legacy());
    let _ = black_box(opt());

    let (a_allocs, a_bytes, _) = measure_allocs(&mut legacy);
    let (b_allocs, b_bytes, _) = measure_allocs(&mut opt);

    let time_it = |f: &mut dyn FnMut() -> usize| -> (u128, usize) {
        let t0 = Instant::now();
        let mut sum = 0usize;
        for _ in 0..iters {
            sum = sum.wrapping_add(black_box(f()));
        }
        (t0.elapsed().as_nanos(), black_box(sum))
    };

    let (a1, s_a1) = time_it(&mut legacy);
    let (b1, s_b1) = time_it(&mut opt);
    let (a2, s_a2) = time_it(&mut legacy);
    let (b2, s_b2) = time_it(&mut opt);
    assert_eq!(s_a1, s_a2);
    assert_eq!(s_b1, s_b2);
    assert_eq!(s_a1, s_b1, "checksum mismatch in benchmark {name}");

    let a_avg = (a1 + a2) as f64 / 2.0;
    let b_avg = (b1 + b2) as f64 / 2.0;
    let speedup = a_avg / b_avg.max(1.0);
    println!(
        "ABAB [{name}] iters={iters}: A1={:.2}ms B1={:.2}ms A2={:.2}ms B2={:.2}ms | speedup={speedup:.2}x | allocs/op: {a_allocs} ({a_bytes}B) -> {b_allocs} ({b_bytes}B)",
        a1 as f64 / 1e6,
        b1 as f64 / 1e6,
        a2 as f64 / 1e6,
        b2 as f64 / 1e6,
    );
}

#[test]
fn abab_bench_kernel_policy_acpi_nvme_hotpaths() {
    let fx = build_fixtures();
    let oem = *b"CRAN\x00 ";
    let mut out = String::with_capacity(8192);

    // 1. ACPI audit report + NVMe identity match
    let expected_serial = String::from("S64GNX0R1234");
    let expected_model = String::from("Samsung SSD 980 PRO 2T");
    run_abab(
        "acpi_audit_and_nvme_identity",
        15_000,
        || {
            let r = legacy_acpi_audit_report(2, &oem, 0x7ffe_0000, black_box(&fx.acpi_rows));
            let same = legacy_nvme_identity(black_box(&fx.nvme_identify))
                == (expected_serial.clone(), expected_model.clone());
            r.len() + usize::from(same)
        },
        || {
            out.clear();
            write_acpi_audit_header_into(&mut out, 2, &oem, 0x7ffe_0000);
            let mut ssdt = 0usize;
            let mut bad = 0usize;
            for row in black_box(&fx.acpi_rows) {
                if !row.checksum_ok {
                    bad += 1;
                }
                write_acpi_audit_row_into(&mut out, row, &mut ssdt);
            }
            write_acpi_audit_summary_into(&mut out, fx.acpi_rows.len(), bad);
            let same = nvme_identity_matches(
                black_box(&fx.nvme_identify),
                &expected_serial,
                &expected_model,
            );
            out.len() + usize::from(same)
        },
    );

    // 2. boot_driver_guard status + snapshot unmounted JSON
    let snap_phase = StoreInitPhase::Creating {
        done_bytes: 512 << 20,
        total_bytes: 4096 << 20,
        paused: false,
    };
    run_abab(
        "boot_guard_and_snapshot_json",
        15_000,
        || {
            let a = legacy_boot_guard_status_json(
                black_box(&fx.boot_policy),
                black_box(&fx.boot_hw),
                black_box(&fx.boot_stats),
                black_box(&fx.boot_head),
                3,
                Some(&fx.boot_report),
            );
            let b = legacy_snapshot_unmounted_json(
                black_box(&snap_phase),
                CreateActivity::ProgramRunning,
            );
            a.len() + b.len()
        },
        || {
            out.clear();
            write_boot_driver_guard_status_json_into(
                &mut out,
                black_box(&fx.boot_policy),
                black_box(&fx.boot_hw),
                black_box(&fx.boot_stats),
                black_box(&fx.boot_head),
                3,
                Some(&fx.boot_report),
            );
            let a_len = out.len();
            out.clear();
            write_snapshot_unmounted_status_json_into(
                &mut out,
                black_box(&snap_phase),
                CreateActivity::ProgramRunning,
            );
            a_len + out.len()
        },
    );

    // 3. measured_boot_policy attestation JSON (8 PCRs + 4 events + report)
    let mb_view = MeasuredBootStatusView {
        bank: &fx.pcr_bank,
        events: fx.boot_log.events(),
        log_replay_verified: true,
        auto_unseal_granted: true,
        policy_generation: fx.mb_policy.policy_generation,
        required_pcr_mask: fx.mb_policy.required_pcr_mask,
        selftest_runs: 2,
        last_report: Some(fx.mb_report),
    };
    run_abab(
        "measured_boot_attestation_json",
        10_000,
        || legacy_measured_boot_status_json(black_box(&mb_view)).len(),
        || {
            out.clear();
            write_measured_boot_status_json_into(&mut out, black_box(&mb_view));
            out.len()
        },
    );

    // 4. llm_runtime_policy + gpu_queue_arbiter JSON
    run_abab(
        "llm_and_gpu_arbiter_json",
        10_000,
        || {
            let a = legacy_llm_policy_status_json(black_box(&fx.llm_view));
            let b = legacy_gpu_arbiter_status_json(black_box(&fx.gpu_view));
            a.len() + b.len()
        },
        || {
            out.clear();
            write_llm_policy_status_json_into(&mut out, black_box(&fx.llm_view));
            let a_len = out.len();
            out.clear();
            write_gpu_arbiter_status_json_into(&mut out, black_box(&fx.gpu_view));
            a_len + out.len()
        },
    );

    // 5. io_qos_scheduler + media_codec_arbiter JSON
    run_abab(
        "io_qos_and_media_codec_json",
        10_000,
        || {
            let a = legacy_io_qos_status_json(
                black_box(&fx.io_policy),
                black_box(&fx.io_tel),
                3,
                Some(&fx.io_report),
            );
            let b = legacy_media_codec_status_json(black_box(&fx.media_view));
            a.len() + b.len()
        },
        || {
            out.clear();
            write_io_qos_status_json_into(
                &mut out,
                black_box(&fx.io_policy),
                black_box(&fx.io_tel),
                3,
                Some(&fx.io_report),
            );
            let a_len = out.len();
            out.clear();
            write_media_codec_status_json_into(&mut out, black_box(&fx.media_view));
            a_len + out.len()
        },
    );

    // 6. resource_quota + perf_profiler_policy JSON
    let mut recent_scratch = Vec::with_capacity(8);
    run_abab(
        "quota_and_perf_profiler_json",
        10_000,
        || {
            let a = legacy_resource_quota_status_json(
                black_box(&fx.quota_report),
                black_box(&fx.quota_cap),
                2,
                Some(fx.quota_selftest),
            );
            let b = legacy_perf_profiler_status_json(
                black_box(&fx.prof_policy),
                black_box(&fx.prof_ring),
                1,
                Some(fx.prof_report),
            );
            a.len() + b.len()
        },
        || {
            out.clear();
            write_resource_quota_status_json_into(
                &mut out,
                black_box(&fx.quota_report),
                black_box(&fx.quota_cap),
                2,
                Some(fx.quota_selftest),
            );
            let a_len = out.len();
            let subs = fx.prof_ring.all_subsystem_stats();
            fx.prof_ring.latest_spans_into(8, &mut recent_scratch);
            let prof_view = PerfProfilerStatusView {
                policy_generation: fx.prof_policy.generation,
                frame_budget_us: fx.prof_policy.frame_budget_us,
                severe_jank_us: fx.prof_policy.severe_jank_us,
                abab_min_effect_ppm: fx.prof_policy.abab_min_effect_ppm,
                abab_noise_floor_ppm: fx.prof_policy.abab_noise_floor_ppm,
                ledger_rows: fx.prof_policy.ledger_rows.len(),
                total_recorded: fx.prof_ring.total_recorded(),
                retained: fx.prof_ring.len(),
                dropped_before_wrap: fx.prof_ring.dropped_before_wrap(),
                subsystems: &subs,
                recent_spans: &recent_scratch,
                selftest_runs: 1,
                last_report: Some(fx.prof_report),
            };
            out.clear();
            write_perf_profiler_status_json_into(&mut out, &prof_view);
            a_len + out.len()
        },
    );
}
