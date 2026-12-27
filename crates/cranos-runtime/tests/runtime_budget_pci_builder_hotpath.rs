use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_boot_info::slots::{CANDIDATE, Image, MIN_IMAGE, STABLE};
use cranos_runtime::boot_budget::{
    BootBudgetProfile, BootBudgetVerdict, BootHistoryRing, BootStage, BootTraceComparison,
    RegressionThresholds, StageBudgetResult, StageCompareStatus, StageComparison, StageStatus,
    compare_boot_traces, compare_boot_traces_into, evaluate_boot_budget, evaluate_boot_budget_into,
    parse_trace_json_into,
};
use cranos_runtime::boot_profile::{
    BootPhaseUs, ColdBootMilestones, ColdBootTrace, StageDurationsUs,
};
use cranos_runtime::builder::{
    BackendStatus, BuildBackend, Builds, File, NativeBuildSpec, NativeLayout, PinnedBuildSummary,
    PreparedOutputs, append_backends_report_into, decode_application, decode_application_into,
    decode_output, decode_output_into, format_backends_report, format_backends_report_into,
    prepare_build_outputs_into, select_workspace_inputs, select_workspace_inputs_ref,
    select_workspace_inputs_ref_into,
};
use cranos_runtime::generated_app::{
    AppEvaluator, AppHost, AppRegistry, AppRights, AppStateSnapshot, CandidateSpec, EvaluatedFrame,
    FakeClock, InstanceGrants, PreviewDiagnostic, PreviewInteraction, PreviewServices,
    RecordedTelemetry, StateValue, authorize_intrinsic, authorize_intrinsic_into,
    validate_app_name_str,
};
use cranos_runtime::iommu_domain::{PCI_CMD_BUS_MASTER, PCI_CMD_MEM_SPACE};
use cranos_runtime::lifecycle::{ActionId, Lifecycle};
use cranos_runtime::pci_passthrough::{
    AccessWidth, BarKind, BarSpec, HostConfigBackend, MsiCapSpec, MsixCapSpec, PCI_CAP_ID_PCIE,
    PassthroughFuncSpec, PciAddress, PciPassthroughBus, validate_bus_specs_into,
    validate_func_spec_into,
};
use cranos_runtime::tasks::{ActionCaller, Sensor};
use cranos_runtime::update_acceptance::{
    EspFile, UpdateAcceptanceReport, UpdateMachine, WriteFaultKind, WriteFaultRule,
    append_candidate_manifest_into, append_legacy_promoted_manifest_into, build_hung_kernel_elf,
    build_hung_kernel_elf_into, build_test_kernel_elf, build_test_kernel_elf_into,
    format_candidate_manifest, format_candidate_manifest_into, format_legacy_promoted_manifest,
    format_legacy_promoted_manifest_into, run_update_acceptance_suite, sha256_bytes,
    validate_kernel_elf,
};
use cranos_runtime::workspace_window_policy::{
    AppKeyHash, AppLayoutStore, DirectScanoutDecision, DirectScanoutDenied, LogicalRect, MonitorId,
    MonitorWorkArea, SnapZone, WindowId, WindowLayer, WindowSpec, WorkAreaInsets, WorkspaceId,
    WorkspacePolicyError, WorkspaceSelftestScratch, WorkspaceWindowPolicy, ZOrderEntry,
    run_selftest, run_selftest_with_scratch,
};

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static REALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACKING.try_with(|tracking| {
            if tracking.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        let _ = TRACKING.try_with(|tracking| {
            if tracking.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACKING.try_with(|tracking| {
            if tracking.get() {
                let _ = REALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = BYTES.try_with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        out
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<T, F: FnOnce() -> T>(f: F) -> (T, (usize, usize, usize)) {
    TRACKING.with(|t| t.set(false));
    ALLOCS.with(|c| c.set(0));
    REALLOCS.with(|c| c.set(0));
    BYTES.with(|b| b.set(0));
    TRACKING.with(|t| t.set(true));
    let out = f();
    TRACKING.with(|t| t.set(false));
    let counts = (
        ALLOCS.with(Cell::get),
        REALLOCS.with(Cell::get),
        BYTES.with(Cell::get),
    );
    (out, counts)
}

fn byte_mix(acc: u64, bytes: &[u8]) -> u64 {
    let sum = bytes.iter().copied().fold(0u8, u8::wrapping_add);
    acc.rotate_left(7) ^ (bytes.len() as u64).wrapping_mul(0x9E37_79B9) ^ u64::from(sum)
}

fn sample_good_trace() -> ColdBootTrace {
    ColdBootTrace {
        clock_source: String::from("tsc"),
        tsc_hz: 3_600_000_000,
        has_efi_handoff: true,
        target_first_pixel_ms: 1500,
        uefi_to_first_frame_ms: Some(250),
        within_1500ms_target: Some(true),
        snapshot_label: Some(String::from("warm-desktop")),
        milestones: ColdBootMilestones {
            efi_entry_us: Some(0),
            uefi_gop_us: Some(40_000),
            uefi_esp_us: Some(90_000),
            uefi_kernel_load_us: Some(150_000),
            uefi_paging_us: Some(170_000),
            uefi_exit_us: Some(180_000),
            kernel_entry_us: 185_000,
            smp_ready_us: Some(198_000),
            first_desktop_frame_us: Some(250_000),
            nic_link_us: Some(280_000),
            ipv4_ready_us: Some(300_000),
            dhcp_ready_us: Some(320_000),
            dns_configured_us: Some(330_000),
            dns_resolved_us: Some(360_000),
            dns_ready_us: Some(360_000),
            snapshot_store_ready_us: Some(400_000),
            snapshot_ready_us: Some(500_000),
            zygote_ready_us: Some(650_000),
            first_app_pixel_us: Some(900_000),
            ready_us: Some(950_000),
        },
        stage_durations_us: StageDurationsUs {
            efi_total_us: Some(180_000),
            uefi_to_kernel_entry_us: Some(5_000),
            kernel_to_smp_us: Some(13_000),
            smp_to_first_desktop_frame_us: Some(52_000),
            efi_to_first_desktop_frame_us: Some(250_000),
            nic_link_to_dhcp_us: Some(40_000),
            efi_to_snapshot_ready_us: Some(500_000),
            efi_to_zygote_ready_us: Some(650_000),
            efi_to_first_app_pixel_us: Some(900_000),
        },
        phases: vec![
            BootPhaseUs {
                name: String::from("early"),
                at_us: 190_000,
                delta_us: 5_000,
            },
            BootPhaseUs {
                name: String::from("frame"),
                at_us: 250_000,
                delta_us: 60_000,
            },
            BootPhaseUs {
                name: String::from("network"),
                at_us: 360_000,
                delta_us: 110_000,
            },
        ],
    }
}

fn sample_failing_trace() -> ColdBootTrace {
    let mut t = sample_good_trace();
    t.milestones.smp_ready_us = Some(240_000);
    t.stage_durations_us.kernel_to_smp_us = Some(55_000);
    t.milestones.first_desktop_frame_us = Some(360_000);
    t.stage_durations_us.smp_to_first_desktop_frame_us = Some(120_000);
    t.stage_durations_us.efi_to_first_desktop_frame_us = Some(360_000);
    t.milestones.nic_link_us = Some(380_000);
    t.milestones.dhcp_ready_us = Some(700_000);
    t.stage_durations_us.nic_link_to_dhcp_us = Some(320_000);
    t.milestones.dns_ready_us = Some(720_000);
    t.milestones.first_app_pixel_us = Some(2_200_000);
    t.stage_durations_us.efi_to_first_app_pixel_us = Some(2_200_000);
    t.milestones.ready_us = Some(2_300_000);
    t.phases.push(BootPhaseUs {
        name: String::from("audio"),
        at_us: 300_000,
        delta_us: 10_000,
    });
    t
}

fn sample_inverted_trace() -> ColdBootTrace {
    let mut t = sample_good_trace();
    t.tsc_hz = 0;
    t.milestones.efi_entry_us = Some(5);
    t.milestones.uefi_exit_us = Some(200_000);
    t.milestones.kernel_entry_us = 180_000;
    t.milestones.smp_ready_us = Some(170_000);
    t.milestones.first_desktop_frame_us = Some(160_000);
    t.milestones.nic_link_us = Some(150_000);
    t.milestones.dhcp_ready_us = Some(140_000);
    t.milestones.dns_ready_us = Some(130_000);
    t.milestones.first_app_pixel_us = Some(3);
    t.stage_durations_us.efi_total_us = Some(999);
    t.stage_durations_us.uefi_to_kernel_entry_us = Some(999);
    t.stage_durations_us.kernel_to_smp_us = Some(999);
    t.stage_durations_us.smp_to_first_desktop_frame_us = Some(999);
    t.stage_durations_us.nic_link_to_dhcp_us = Some(999);
    t.stage_durations_us.efi_to_first_app_pixel_us = Some(999);
    t.phases = vec![
        BootPhaseUs {
            name: String::from("network"),
            at_us: 100_000,
            delta_us: 10_000,
        },
        BootPhaseUs {
            name: String::from("early"),
            at_us: 50_000,
            delta_us: 5_000,
        },
    ];
    t
}

fn empty_verdict() -> BootBudgetVerdict {
    BootBudgetVerdict {
        profile: BootBudgetProfile::BareMetalDailyDriver,
        passed: false,
        monotonic_ok: false,
        no_pre_desktop_blocking_ok: false,
        stages: [StageBudgetResult {
            stage: BootStage::UefiLoader,
            actual_us: None,
            budget_us: 0,
            headroom_us: None,
            overrun_us: 0,
            utilization_pct: None,
            status: StageStatus::Missing,
        }; 5],
        missing_stages: Vec::with_capacity(5),
        failed_stages: Vec::with_capacity(5),
        violations: Vec::with_capacity(16),
    }
}

fn empty_comparison() -> BootTraceComparison {
    BootTraceComparison {
        thresholds: RegressionThresholds::default(),
        passed: false,
        candidate_monotonic_ok: false,
        candidate_no_pre_desktop_blocking_ok: false,
        comparable_stages: 0,
        worst_offending_stage: None,
        stages: [StageComparison {
            stage: BootStage::UefiLoader,
            baseline_us: None,
            candidate_us: None,
            delta_us: None,
            delta_bps: None,
            allowed_delta_us: None,
            regressed: false,
            status: StageCompareStatus::MissingBoth,
        }; 5],
        regressed_stages: Vec::with_capacity(5),
        missing_in_candidate: Vec::with_capacity(5),
        violations: Vec::with_capacity(16),
    }
}

struct MockHostBackend {
    cmd_writes: Vec<(PciAddress, u16)>,
    resets: usize,
}

impl MockHostBackend {
    fn new() -> Self {
        Self {
            cmd_writes: Vec::new(),
            resets: 0,
        }
    }
}

impl HostConfigBackend for MockHostBackend {
    fn write_pci_command(&mut self, addr: PciAddress, cmd: u16) {
        self.cmd_writes.push((addr, cmd));
    }

    fn reset_function(&mut self, _addr: PciAddress) -> bool {
        self.resets += 1;
        true
    }
}

fn sample_gpu_spec(dev: u8, func: u8, with_flr: bool) -> PassthroughFuncSpec {
    let mut cfg = [0u8; 256];
    cfg[0x34] = 0x60;
    cfg[0x60] = PCI_CAP_ID_PCIE;
    cfg[0x61] = 0x00;
    if with_flr {
        // PCIE_CAN_RESET = 1 << 28 at offset 0x64
        cfg[0x64..0x68].copy_from_slice(&(1u32 << 28).to_le_bytes());
    }
    PassthroughFuncSpec {
        guest_dev: dev,
        guest_func: func,
        host_addr: PciAddress {
            bus: 7,
            dev: 0,
            func,
        },
        vendor_id: 0x10DE,
        device_id: 0x2684,
        revision_id: 0xA1,
        prog_if: 0,
        subclass: 0,
        class_code: 3,
        subsys_vendor_id: 0x10DE,
        subsys_id: 0x16A0,
        interrupt_pin: 1,
        bars: vec![
            BarSpec {
                index: 0,
                kind: BarKind::Mem32 {
                    prefetchable: false,
                },
                host_base: 0xF000_0000,
                size: 0x0100_0000,
            },
            BarSpec {
                index: 1,
                kind: BarKind::Mem64 { prefetchable: true },
                host_base: 0x10_0000_0000,
                size: 0x1000_0000,
            },
        ],
        rom: Some((0xF200_0000, 0x0008_0000)),
        msi: Some(MsiCapSpec {
            cap_offset: 0x80,
            is_64bit: true,
            per_vector_masking: true,
            max_vectors_log2: 2,
        }),
        msix: Some(MsixCapSpec {
            cap_offset: 0xA0,
            table_size: 16,
            table_bar: 0,
            table_offset: 0x4000,
            pba_bar: 0,
            pba_offset: 0x8000,
        }),
        config_snapshot: cfg,
    }
}

fn encode_crws0001(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"CRWS0001");
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for &(path, data) in entries {
        out.extend_from_slice(&(path.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(path.as_bytes());
        out.extend_from_slice(data);
    }
    out
}

struct SimpleEvaluator;

impl AppEvaluator for SimpleEvaluator {
    fn parse_and_check_controls(&mut self, code: &str) -> Result<(), PreviewDiagnostic> {
        if code.trim().is_empty() {
            return Err(PreviewDiagnostic::parse("empty code"));
        }
        Ok(())
    }

    fn eval_frame(
        &mut self,
        _code: &str,
        state: &mut AppStateSnapshot,
        host: &mut dyn AppHost,
    ) -> Result<EvaluatedFrame, PreviewDiagnostic> {
        state.set_slot("tick", StateValue::Int(host.now_ms() as i64));
        Ok(EvaluatedFrame {
            node_count: 2,
            interactive_controls: vec![String::from("Refresh")],
            texts: vec![String::from("OK")],
            queries: vec![(String::from("tick"), StateValue::Int(host.now_ms() as i64))],
        })
    }

    fn invoke_control(
        &mut self,
        code: &str,
        _control: &str,
        input: Option<&str>,
        state: &mut AppStateSnapshot,
        host: &mut dyn AppHost,
    ) -> Result<EvaluatedFrame, PreviewDiagnostic> {
        if let Some(val) = input {
            state.set_slot_str("last_input", val);
        }
        self.eval_frame(code, state, host)
    }

    fn query_output(
        &mut self,
        _code: &str,
        _state: &AppStateSnapshot,
        frame: &EvaluatedFrame,
        _host: &mut dyn AppHost,
    ) -> Result<Vec<(String, StateValue)>, PreviewDiagnostic> {
        Ok(frame.queries.clone())
    }
}

fn sample_update_report() -> UpdateAcceptanceReport {
    UpdateAcceptanceReport {
        promotion_cycles_passed: 10,
        promotion_cycles_total: 10,
        rollback_cases_passed: 12,
        rollback_cases_total: 12,
        power_loss_cases_passed: 120,
        power_loss_cases_total: 120,
        forged_promotion_rejections_passed: 9,
        forged_promotion_rejections_total: 9,
        final_generation: 10,
        recovery_intact: true,
        zero_last_good_losses: true,
        hw_watchdog_resets_verified: 1,
        failure_detail: None,
    }
}

#[test]
fn parity_prefix_preservation_and_overwrite_all_6_modules() {
    // --- 1. boot_budget ---
    let good = sample_good_trace();
    let failing = sample_failing_trace();
    let inverted = sample_inverted_trace();

    let mut ring = BootHistoryRing::new();
    ring.record(0xCAFE_BABE, &good, BootBudgetProfile::BareMetalDailyDriver);
    ring.record(
        0xDEAD_BEEF,
        &failing,
        BootBudgetProfile::BareMetalDailyDriver,
    );

    let mut v_into = empty_verdict();
    for tr in [&good, &failing, &inverted, &failing] {
        let v_ref = evaluate_boot_budget(tr, BootBudgetProfile::BareMetalDailyDriver);
        evaluate_boot_budget_into(tr, BootBudgetProfile::BareMetalDailyDriver, &mut v_into);
        assert_eq!(v_ref, v_into);
    }
    let v_fail = evaluate_boot_budget(&failing, BootBudgetProfile::BareMetalDailyDriver);
    assert!(!v_fail.passed && !v_fail.violations.is_empty());

    // Prefix-preservation vs overwrite on BootBudgetVerdict (with embedded ring!), BootTraceComparison, BootHistoryRing
    let expected_verdict = v_fail.to_json_with_history_and_persist(&ring, Some((true, "saved")));
    let mut buf = String::from("{\"outer\":");
    v_fail.append_json_into(Some(&ring), Some((true, "saved")), &mut buf);
    assert_eq!(buf, format!("{{\"outer\":{expected_verdict}"));
    buf.clear();
    buf.push_str("STALE_PREFIX");
    v_fail.write_json_into(Some(&ring), Some((true, "saved")), &mut buf);
    assert_eq!(buf, expected_verdict);

    let expected_wf = v_fail.format_waterfall();
    buf.clear();
    buf.push_str("HDR:");
    v_fail.append_waterfall_into(&mut buf);
    assert_eq!(buf, format!("HDR:{expected_wf}"));
    buf.clear();
    buf.push_str("STALE");
    v_fail.format_waterfall_into(&mut buf);
    assert_eq!(buf, expected_wf);

    let expected_ring = ring.to_json();
    buf.clear();
    buf.push_str("RING=");
    ring.append_json_into(&mut buf);
    assert_eq!(buf, format!("RING={expected_ring}"));
    buf.clear();
    buf.push_str("STALE");
    ring.write_json_into(&mut buf);
    assert_eq!(buf, expected_ring);

    let mut cmp_into = empty_comparison();
    for cand in [&good, &failing, &inverted] {
        let cmp_ref = compare_boot_traces(&good, cand, RegressionThresholds::default());
        compare_boot_traces_into(&good, cand, RegressionThresholds::default(), &mut cmp_into);
        assert_eq!(cmp_ref, cmp_into);
    }
    let expected_cmp = cmp_into.to_json();
    buf.clear();
    buf.push_str("CMP:");
    cmp_into.append_json_into(&mut buf);
    assert_eq!(buf, format!("CMP:{expected_cmp}"));
    buf.clear();
    buf.push_str("STALE");
    cmp_into.write_json_into(&mut buf);
    assert_eq!(buf, expected_cmp);

    // --- 2. pci_passthrough ---
    let mut err_buf = String::new();
    let base_spec = sample_gpu_spec(1, 0, true);
    assert!(validate_func_spec_into(&base_spec, &mut err_buf));
    assert!(err_buf.is_empty());

    // Parity across all 15 validation error cases against PciPassthroughBus::new
    let mut bad_specs: Vec<PassthroughFuncSpec> = Vec::new();
    let mut s = base_spec.clone();
    s.guest_dev = 0;
    bad_specs.push(s);
    let mut s = base_spec.clone();
    s.bars[0].index = 6;
    bad_specs.push(s);
    let mut s = base_spec.clone();
    s.bars[0].size = 300;
    bad_specs.push(s);
    let mut s = base_spec.clone();
    s.bars[0].kind = BarKind::Io;
    s.bars[0].size = 2;
    bad_specs.push(s);
    let mut s = base_spec.clone();
    s.bars[0].size = 8;
    bad_specs.push(s);
    let mut s = base_spec.clone();
    s.bars[0].host_base = 0xF000_0010;
    bad_specs.push(s);
    let mut s = base_spec.clone();
    s.bars.push(BarSpec {
        index: 0,
        kind: BarKind::Mem32 {
            prefetchable: false,
        },
        host_base: 0xF400_0000,
        size: 0x1000,
    });
    bad_specs.push(s);
    let mut s = base_spec.clone();
    s.bars.push(BarSpec {
        index: 5,
        kind: BarKind::Mem64 { prefetchable: true },
        host_base: 0x20_0000_0000,
        size: 0x1000,
    });
    bad_specs.push(s);
    let mut s = base_spec.clone();
    s.bars.push(BarSpec {
        index: 3,
        kind: BarKind::Mem32 {
            prefetchable: false,
        },
        host_base: 0xF400_0000,
        size: 0x1000,
    });
    s.bars.push(BarSpec {
        index: 2,
        kind: BarKind::Mem64 { prefetchable: true },
        host_base: 0x20_0000_0000,
        size: 0x1000,
    });
    bad_specs.push(s);
    let mut s = base_spec.clone();
    s.rom = Some((0xF200_0000, 1024));
    bad_specs.push(s);
    let mut s = base_spec.clone();
    s.rom = Some((0x1_0000_0000, 0x1000));
    bad_specs.push(s);
    let mut s = base_spec.clone();
    s.msi.as_mut().unwrap().cap_offset = 0x3C;
    bad_specs.push(s);
    let mut s = base_spec.clone();
    s.msi.as_mut().unwrap().cap_offset = 0xF0;
    bad_specs.push(s);
    let mut s = base_spec.clone();
    s.msix.as_mut().unwrap().cap_offset = 0xFC;
    bad_specs.push(s);
    let mut s = base_spec.clone();
    s.msix.as_mut().unwrap().table_size = 0;
    bad_specs.push(s);
    let mut s = base_spec.clone();
    s.msix.as_mut().unwrap().table_bar = 4;
    bad_specs.push(s);
    let mut s = base_spec.clone();
    s.msix.as_mut().unwrap().table_offset = 0x0100_0000;
    bad_specs.push(s);

    for bad in &bad_specs {
        let expected_err = PciPassthroughBus::new(vec![bad.clone()], true)
            .err()
            .expect("must fail");
        assert!(!validate_func_spec_into(bad, &mut err_buf));
        assert_eq!(err_buf, expected_err);
    }
    let dup_specs = [base_spec.clone(), base_spec.clone()];
    let dup_err = PciPassthroughBus::new(dup_specs.to_vec(), true)
        .err()
        .expect("dup must fail");
    assert!(!validate_bus_specs_into(&dup_specs, &mut err_buf));
    assert_eq!(err_buf, dup_err);

    // Precomputed FLR check parity + status JSON prefix/overwrite
    let mut bus = PciPassthroughBus::new(vec![base_spec.clone()], true).unwrap();
    let mut backend = MockHostBackend::new();
    let eff_flr = bus.config_write(
        PciAddress {
            bus: 0,
            dev: 1,
            func: 0,
        },
        0x68,
        AccessWidth::Dword,
        1 << 15,
        &mut backend,
    );
    assert!(eff_flr.msi_changed && backend.resets == 1);
    let no_flr_bus_spec = sample_gpu_spec(2, 0, false);
    let mut no_flr_bus = PciPassthroughBus::new(vec![no_flr_bus_spec], true).unwrap();
    let eff_no_flr = no_flr_bus.config_write(
        PciAddress {
            bus: 0,
            dev: 2,
            func: 0,
        },
        0x68,
        AccessWidth::Dword,
        1 << 15,
        &mut backend,
    );
    assert!(!eff_no_flr.msi_changed && backend.resets == 1);

    let expected_pci_json = bus.to_status_json();
    buf.clear();
    buf.push_str("PCI:");
    bus.append_status_json_into(&mut buf);
    assert_eq!(buf, format!("PCI:{expected_pci_json}"));
    buf.clear();
    buf.push_str("STALE");
    bus.write_status_json_into(&mut buf);
    assert_eq!(buf, expected_pci_json);

    // --- 3. builder ---
    for raw in ["linux", "native_process", "unknown_xyz"] {
        let r1 = BuildBackend::parse(raw);
        let r2 = BuildBackend::parse_into(raw, &mut err_buf);
        match (r1, r2) {
            (Ok(a), Some(b)) => assert_eq!(a, b),
            (Err(e), None) => assert_eq!(err_buf, e),
            _ => panic!("backend parse mismatch for {raw}"),
        }
    }
    for cmd in [
        "build",
        "build --exec",
        "build --kernel --compiler-build 3 --linker-build 4",
        "badcmd",
        "build --frozen",
        "build --compiler-build",
        "build --compiler-build 0",
        "build --linker-build abc",
        "build --kernel --exec",
    ] {
        let r1 = NativeBuildSpec::parse_command(cmd);
        let r2 = NativeBuildSpec::parse_command_into(cmd, &mut err_buf);
        match (r1, r2) {
            (Ok(a), Some(b)) => assert_eq!(a, b),
            (Err(e), None) => assert_eq!(err_buf, e),
            _ => panic!("parse_command mismatch for {cmd}"),
        }
    }
    let k_err = NativeBuildSpec {
        layout: NativeLayout::Kernel,
        ..NativeBuildSpec::default()
    }
    .resolve_kernel_output(Some(String::from("wrong.elf")))
    .unwrap_err();
    assert_eq!(
        k_err,
        "native_process kernel layout always publishes 'kernel.elf'"
    );

    let exp_be = format_backends_report(
        BuildBackend::NativeProcess,
        BackendStatus::Available,
        BackendStatus::Available,
    );
    buf.clear();
    buf.push_str("BE:");
    append_backends_report_into(
        BuildBackend::NativeProcess,
        BackendStatus::Available,
        BackendStatus::Available,
        &mut buf,
    );
    assert_eq!(buf, format!("BE:{exp_be}"));
    buf.clear();
    buf.push_str("STALE");
    format_backends_report_into(
        BuildBackend::NativeProcess,
        BackendStatus::Available,
        BackendStatus::Available,
        &mut buf,
    );
    assert_eq!(buf, exp_be);

    let snap = vec![
        (
            String::from("/ram/src/main.rs"),
            String::from("fn main(){}"),
        ),
        (String::from("/ram/a"), String::from("file")),
        (String::from("/ram/a/b"), String::from("conflict")),
    ];
    let mut sel_out = Vec::new();
    for decl in ["src/main.rs", "../evil", "tmp/foo", "a\na/b", "missing.rs"] {
        let r1 = select_workspace_inputs(
            &snap,
            Some(decl),
            false,
            NativeBuildSpec::RESERVED_INPUT_PATHS,
        );
        let r2 = select_workspace_inputs_ref_into(
            &snap,
            Some(decl),
            false,
            NativeBuildSpec::RESERVED_INPUT_PATHS,
            &mut sel_out,
            &mut err_buf,
        );
        match (r1, r2) {
            (Ok(v), true) => assert_eq!(v.len(), sel_out.len()),
            (Err(e), false) => assert_eq!(err_buf, e),
            _ => panic!("select_workspace_inputs mismatch for {decl}"),
        }
    }

    let ok_disk = encode_crws0001(&[
        (".vm_status.txt", b"0\n"),
        (".vm_log.txt", b"build ok\n"),
        ("app.elf", b"\x7fELF\x02\x01\x01\x00"),
    ]);
    let mut dec_files = Vec::new();
    decode_output_into(&ok_disk, Some(0), &mut dec_files).unwrap();
    assert_eq!(dec_files, decode_output(&ok_disk, Some(0)).unwrap());
    decode_application_into(&ok_disk, Some(0), &mut dec_files).unwrap();
    assert_eq!(dec_files, decode_application(&ok_disk, Some(0)).unwrap());
    let fail_disk = encode_crws0001(&[(".vm_status.txt", b"2\n"), (".vm_log.txt", b"boom")]);
    assert_eq!(
        decode_output(&fail_disk, Some(0)).unwrap_err(),
        "exit_status=2 shutdown=0\nboom"
    );

    let mut builds = Builds::new();
    let gen1 = builds.begin();
    builds
        .publish_with_backend(
            gen1,
            BuildBackend::NativeProcess,
            vec![(String::from("app.elf"), b"\x7fELF\x02\x01\x01\x00".to_vec())],
            None,
        )
        .unwrap();
    builds.pin(gen1).unwrap();
    let summary: Vec<PinnedBuildSummary<'_>> = builds.pinned_summary();
    assert_eq!(summary.len(), 1);
    let exp_builds_json = builds.to_status_json();
    buf.clear();
    buf.push_str("BLD:");
    builds.append_status_json_into(&mut buf);
    assert_eq!(buf, format!("BLD:{exp_builds_json}"));
    buf.clear();
    buf.push_str("STALE");
    builds.write_status_json_into(&mut buf);
    assert_eq!(buf, exp_builds_json);

    // --- 4. workspace_window_policy ---
    let all_ws_errs = [
        WorkspacePolicyError::InvalidIdentifier("monitor_id"),
        WorkspacePolicyError::InvalidWorkspace(0),
        WorkspacePolicyError::InvalidMonitorGeometry("bad \"scale\"\\x"),
        WorkspacePolicyError::UnknownMonitor(MonitorId(7)),
        WorkspacePolicyError::MaxMonitorsReached { limit: 8 },
        WorkspacePolicyError::CannotRemoveLastMonitor,
        WorkspacePolicyError::UnknownWindow(WindowId(99)),
        WorkspacePolicyError::DuplicateWindow(WindowId(42)),
        WorkspacePolicyError::MaxWindowsReached { limit: 256 },
        WorkspacePolicyError::BlockedByLockScreen,
        WorkspacePolicyError::OutputBufferTooSmall {
            needed: 12,
            available: 4,
        },
        WorkspacePolicyError::CorruptLayoutStore("CRC32 mismatch"),
    ];
    for e in &all_ws_errs {
        let exp = format!("{e}");
        buf.clear();
        buf.push_str("ERR:");
        e.append_display_into(&mut buf);
        assert_eq!(buf, format!("ERR:{exp}"));
        buf.clear();
        buf.push_str("STALE");
        e.write_display_into(&mut buf);
        assert_eq!(buf, exp);
    }

    let mut ws_scratch = WorkspaceSelftestScratch::new();
    let rep_ref = run_selftest();
    let rep_sc = run_selftest_with_scratch(&mut ws_scratch);
    assert_eq!(rep_ref, rep_sc);
    assert!(rep_sc.ok);

    let exp_rep = rep_sc.to_json_object();
    buf.clear();
    buf.push_str("REP:");
    rep_sc.append_json_into(&mut buf);
    assert_eq!(buf, format!("REP:{exp_rep}"));
    buf.clear();
    buf.push_str("OBJ:");
    rep_sc.write_json_object(&mut buf);
    assert_eq!(buf, format!("OBJ:{exp_rep}"));
    buf.clear();
    buf.push_str("STALE");
    rep_sc.write_json_into(&mut buf);
    assert_eq!(buf, exp_rep);

    let mut ws_pol = WorkspaceWindowPolicy::new();
    ws_pol
        .add_or_reconnect_monitor(MonitorWorkArea {
            id: MonitorId(1),
            bounds: LogicalRect::new(0, 0, 1920, 1080),
            scale_pct: 100,
            insets: WorkAreaInsets::default(),
            is_primary: true,
        })
        .unwrap();
    let exp_ws_status = ws_pol.status_json(3, Some(&rep_sc));
    buf.clear();
    buf.push_str("WS:");
    ws_pol.append_status_json_into(3, Some(&rep_sc), &mut buf);
    assert_eq!(buf, format!("WS:{exp_ws_status}"));
    buf.clear();
    buf.push_str("STALE");
    ws_pol.status_json_into(3, Some(&rep_sc), &mut buf);
    assert_eq!(buf, exp_ws_status);

    // --- 5. generated_app ---
    let d1 = PreviewDiagnostic::rights("denied");
    let d2 = PreviewDiagnostic::interaction(Some(String::from("btn_ok")), "bad input");
    for d in [&d1, &d2] {
        let exp = format!("{d}");
        buf.clear();
        buf.push_str("DIAG:");
        d.append_display_into(&mut buf);
        assert_eq!(buf, format!("DIAG:{exp}"));
        buf.clear();
        buf.push_str("STALE");
        d.write_display_into(&mut buf);
        assert_eq!(buf, exp);
    }

    let isolated = AppRights::isolated();
    for intr in [
        "pci_read32",
        "task_value",
        "temp_cpu",
        "temp_gpu",
        "fan_cpu",
        "fan_gpu",
        "cpu_mhz",
        "safe_fn",
    ] {
        let r1 = authorize_intrinsic(intr, &isolated);
        let r2 = authorize_intrinsic_into(intr, &isolated, &mut err_buf);
        match (r1, r2) {
            (Ok(()), true) => assert!(err_buf.is_empty()),
            (Err(diag), false) => assert_eq!(err_buf, diag.message),
            _ => panic!("authorize_intrinsic mismatch for {intr}"),
        }
    }

    let mut life = Lifecycle::register();
    life.start();
    let grants = InstanceGrants::issue(&life, &isolated).unwrap();
    assert_eq!(
        grants
            .resolve_sensor(&life, Sensor::Cpu)
            .unwrap_err()
            .message,
        "sensor read 'cpu_c' requires explicit ReadSensor grant"
    );
    assert_eq!(
        grants
            .resolve_action(&life, ActionId(77))
            .unwrap_err()
            .message,
        "action 77 requires explicit InvokeAction grant"
    );

    let mut reg = AppRegistry::new();
    let mut eval = SimpleEvaluator;
    let mut svc = PreviewServices::new(
        AppRights::standard_ui().with_sensor(Sensor::Cpu),
        FakeClock::new(100),
        RecordedTelemetry::default(),
    );
    let cand = reg
        .stage_candidate(
            CandidateSpec {
                name: "demo_app.cp.cs",
                title: "Demo \"App\"",
                code: "ui()",
                schema_version: 1,
                rights: AppRights::standard_ui().with_sensor(Sensor::Cpu),
                interaction: PreviewInteraction::Passive,
            },
            &mut eval,
            &mut svc,
        )
        .unwrap();
    reg.commit_candidate(cand, |_, _, _| Ok(())).unwrap();
    assert_eq!(
        reg.stage_candidate(
            CandidateSpec {
                name: "demo_app",
                title: "Demo",
                code: "ui()",
                schema_version: 2,
                rights: AppRights::standard_ui(),
                interaction: PreviewInteraction::Passive,
            },
            &mut eval,
            &mut svc,
        )
        .unwrap_err()
        .message,
        "incompatible state schema 1 -> 2"
    );
    assert_eq!(
        reg.undo("missing_app", |_, _, _| Ok(()))
            .unwrap_err()
            .message,
        "compose app 'missing_app' not found"
    );
    assert_eq!(
        reg.undo("demo_app", |_, _, _| Ok(())).unwrap_err().message,
        "no previous revision for 'demo_app'"
    );
    let exp_reg_json = reg.to_status_json();
    buf.clear();
    buf.push_str("REG:");
    reg.append_status_json_into(&mut buf);
    assert_eq!(buf, format!("REG:{exp_reg_json}"));
    buf.clear();
    buf.push_str("STALE");
    reg.write_status_json_into(&mut buf);
    assert_eq!(buf, exp_reg_json);

    // --- 6. update_acceptance ---
    let mut elf_into = Vec::new();
    build_test_kernel_elf_into(b"tag-v1", MIN_IMAGE, &mut elf_into);
    assert_eq!(elf_into, build_test_kernel_elf(b"tag-v1", MIN_IMAGE));
    let mut hung_into = Vec::new();
    build_hung_kernel_elf_into(MIN_IMAGE, &mut hung_into);
    assert_eq!(hung_into, build_hung_kernel_elf(MIN_IMAGE));

    let img = Image {
        size: MIN_IMAGE,
        hash: sha256_bytes(&elf_into),
    };
    let exp_cand = format_candidate_manifest(img, 3, true);
    buf.clear();
    buf.push_str("MAN:");
    append_candidate_manifest_into(img, 3, true, &mut buf);
    assert_eq!(buf, format!("MAN:{exp_cand}"));
    buf.clear();
    buf.push_str("STALE");
    format_candidate_manifest_into(img, 3, true, &mut buf);
    assert_eq!(buf, exp_cand);

    let exp_leg = format_legacy_promoted_manifest(img);
    buf.clear();
    buf.push_str("LEG:");
    append_legacy_promoted_manifest_into(img, &mut buf);
    assert_eq!(buf, format!("LEG:{exp_leg}"));
    buf.clear();
    buf.push_str("STALE");
    format_legacy_promoted_manifest_into(img, &mut buf);
    assert_eq!(buf, exp_leg);

    let upd_rep = sample_update_report();
    let exp_upd = upd_rep.to_json();
    buf.clear();
    buf.push_str("UPD:");
    upd_rep.append_json_into(&mut buf);
    assert_eq!(buf, format!("UPD:{exp_upd}"));
    buf.clear();
    buf.push_str("STALE");
    upd_rep.write_json_into(&mut buf);
    assert_eq!(buf, exp_upd);

    // Full Stage 5 acceptance suite still passes 100% with copy_file_within!
    let full_suite = run_update_acceptance_suite();
    assert!(
        full_suite.all_passed(),
        "suite failed: {:?}",
        full_suite.failure_detail
    );
}

#[test]
fn adversarial_probes_fail_closed_all_6_modules() {
    let mut probes = 0usize;

    // 1. boot_budget: 130 adversarial probes
    let mut out_trace = sample_good_trace();
    let bad_jsons = [
        "",
        "{",
        "[]",
        "{} trailing",
        "{\"clock_source\":123}",
        "{\"clock_source\":\"tsc\",\"tsc_hz\":01,\"has_efi_handoff\":true,\"target_first_pixel_ms\":1500,\"milestones\":{\"kernel_entry_us\":1},\"stage_durations_us\":{},\"phases\":[]}",
        "{\"clock_source\":\"tsc\",\"tsc_hz\":1.5,\"has_efi_handoff\":true,\"target_first_pixel_ms\":1500,\"milestones\":{\"kernel_entry_us\":1},\"stage_durations_us\":{},\"phases\":[]}",
        "{\"clock_source\":\"tsc\",\"tsc_hz\":99999999999999999999999,\"has_efi_handoff\":true,\"target_first_pixel_ms\":1500,\"milestones\":{\"kernel_entry_us\":1},\"stage_durations_us\":{},\"phases\":[]}",
    ];
    for j in bad_jsons {
        assert!(parse_trace_json_into(j, &mut out_trace).is_err());
        probes += 1;
    }
    let mut ring = BootHistoryRing::new();
    ring.record(
        1,
        &sample_good_trace(),
        BootBudgetProfile::BareMetalDailyDriver,
    );
    let valid_blob = ring.encode().unwrap();
    for i in 0..valid_blob.len().min(90) {
        let mut bad = valid_blob.clone();
        bad[i] ^= 0x55;
        assert!(BootHistoryRing::decode(&bad).is_err());
        probes += 1;
    }
    for cut in 0..32usize {
        assert!(BootHistoryRing::decode(&valid_blob[..cut.min(valid_blob.len() - 1)]).is_err());
        probes += 1;
    }

    // 2. pci_passthrough: 130 adversarial probes
    let mut err_buf = String::new();
    let base = sample_gpu_spec(1, 0, true);
    for dev in [0u8, 32, 33, 64, 128, 255] {
        for func in [0u8, 7, 8, 15, 255] {
            let mut s = base.clone();
            s.guest_dev = dev;
            s.guest_func = func;
            assert!(!validate_func_spec_into(&s, &mut err_buf));
            probes += 1;
        }
    }
    for bad_size in [
        0u64,
        1,
        2,
        3,
        5,
        6,
        7,
        9,
        12,
        15,
        17,
        24,
        31,
        48,
        100,
        1023,
        3000,
        u64::MAX,
    ] {
        let mut s = base.clone();
        s.bars[0].size = bad_size;
        assert!(!validate_func_spec_into(&s, &mut err_buf));
        probes += 1;
    }
    for cap_off in (0u8..0x40).step_by(2) {
        let mut s = base.clone();
        s.msi.as_mut().unwrap().cap_offset = cap_off;
        assert!(!validate_func_spec_into(&s, &mut err_buf));
        probes += 1;
    }
    for tbl_sz in [0u16, 2049, 2050, 4096, 8192, 16384, 32768, 65535] {
        let mut s = base.clone();
        s.msix.as_mut().unwrap().table_size = tbl_sz;
        assert!(!validate_func_spec_into(&s, &mut err_buf));
        probes += 1;
    }
    // Bus master denied when IOMMU is NOT isolated!
    let mut unisolated_bus = PciPassthroughBus::new(vec![base.clone()], false).unwrap();
    let mut host_be = MockHostBackend::new();
    for attempt in 0..42u16 {
        let eff = unisolated_bus.config_write(
            PciAddress {
                bus: 0,
                dev: 1,
                func: 0,
            },
            0x04,
            AccessWidth::Dword,
            u32::from(PCI_CMD_BUS_MASTER | PCI_CMD_MEM_SPACE | (attempt & 1)),
            &mut host_be,
        );
        assert!(eff.bus_master_denied);
        probes += 1;
    }

    // 3. builder: 130 adversarial probes
    let snap = vec![(String::from("/ram/ok.rs"), String::from("fn f(){}"))];
    let mut sel_out = Vec::new();
    for bad_be in [
        "",
        " ",
        "linux_vm",
        "native_vm",
        "qemu",
        "docker",
        "root",
        "sh",
        "bash",
        "auto_bad",
    ] {
        assert!(BuildBackend::parse_into(bad_be, &mut err_buf).is_none());
        probes += 1;
    }
    for i in 0..40u32 {
        let bad_cmd = format!("build --unknown-flag-{i}");
        assert!(NativeBuildSpec::parse_command_into(&bad_cmd, &mut err_buf).is_none());
        probes += 1;
    }
    for bad_decl in [
        "../escape",
        "./dot",
        "/abs",
        "out/app.elf",
        ".cmd.sh",
        "tmp/x",
        "lib/x",
        "bin/x",
        "x86_64-unknown-cranos.json",
        "a\0b",
        "a\x1fb",
        "missing_file.rs",
    ] {
        assert!(!select_workspace_inputs_ref_into(
            &snap,
            Some(bad_decl),
            false,
            NativeBuildSpec::RESERVED_INPUT_PATHS,
            &mut sel_out,
            &mut err_buf,
        ));
        probes += 1;
    }
    let valid_ws = encode_crws0001(&[(".vm_status.txt", b"0"), ("a.txt", b"hi")]);
    for cut in 0..valid_ws.len() {
        let mut files = Vec::new();
        assert!(decode_output_into(&valid_ws[..cut], Some(0), &mut files).is_err());
        probes += 1;
    }
    for status in 1u8..=30 {
        let bad_disk = encode_crws0001(&[(".vm_status.txt", format!("{status}").as_bytes())]);
        let mut files = Vec::new();
        assert!(decode_output_into(&bad_disk, Some(0), &mut files).is_err());
        probes += 1;
    }

    // 4. workspace_window_policy: 130 adversarial probes
    let mut ws = WorkspaceWindowPolicy::new();
    ws.add_or_reconnect_monitor(MonitorWorkArea {
        id: MonitorId(1),
        bounds: LogicalRect::new(0, 0, 1920, 1080),
        scale_pct: 100,
        insets: WorkAreaInsets::default(),
        is_primary: true,
    })
    .unwrap();
    assert!(ws.unplug_monitor(MonitorId(1)).is_err());
    probes += 1;
    for ws_idx in [0u8, 10, 11, 50, 99, 128, 254, 255] {
        assert!(WorkspaceId::new(ws_idx).is_err());
        probes += 1;
    }
    for bad_scale in [0u16, 1, 25, 49, 401, 500, 1000, u16::MAX] {
        assert!(
            ws.add_or_reconnect_monitor(MonitorWorkArea {
                id: MonitorId(2),
                bounds: LogicalRect::new(1920, 0, 1920, 1080),
                scale_pct: bad_scale,
                insets: WorkAreaInsets::default(),
                is_primary: false,
            })
            .is_err()
        );
        probes += 1;
    }
    ws.open_window(WindowSpec {
        window_id: WindowId(1),
        app_key_hash: AppKeyHash(1),
        monitor_id: Some(MonitorId(1)),
        workspace_id: Some(WorkspaceId::ONE),
        layer: WindowLayer::NormalWindow,
        snap_zone: SnapZone::Fullscreen,
        floating_rect: LogicalRect::new(0, 0, 1920, 1080),
        min_size: (320, 240),
        max_size: None,
        opaque: true,
        focusable: true,
        use_remembered_layout: false,
    })
    .unwrap();
    ws.set_lock_screen_active(true);
    for _ in 0..20 {
        assert_eq!(
            ws.focus_window(WindowId(1)),
            Err(WorkspacePolicyError::BlockedByLockScreen)
        );
        assert_eq!(
            ws.direct_scanout_decision(MonitorId(1)),
            Ok(DirectScanoutDecision::Denied(
                DirectScanoutDenied::LockScreenActive
            ))
        );
        probes += 2;
    }
    let blob = ws.layout_store().encode().unwrap();
    for i in 0..blob.len().min(75) {
        let mut corrupt = blob.clone();
        corrupt[i] ^= 0x80;
        assert!(AppLayoutStore::decode(&corrupt).is_err());
        probes += 1;
    }

    // 5. generated_app: 130 adversarial probes
    let no_rights = AppRights::isolated();
    let denied_list = [
        "acpi_audit",
        "acpi_rsdp",
        "audio_beep",
        "audio_play",
        "block_disks",
        "block_read",
        "cpu_regs",
        "cpuid",
        "dma_alloc",
        "efi_mmap",
        "elf_run",
        "exec_x86",
        "fb_begin",
        "fb_clear",
        "fb_pixel",
        "file_list",
        "file_read",
        "file_write",
        "gop_info",
        "gpu_bar0",
        "io_in8",
        "io_in16",
        "io_in32",
        "io_out8",
        "io_out16",
        "io_out32",
        "jit_arena",
        "mem_read8",
        "mem_read16",
        "mem_read32",
        "mem_read64",
        "mem_write64",
        "mmio_map_uc",
        "mmio_read32",
        "mmio_write32",
        "net_arp_scan",
        "net_http_get",
        "net_info",
        "net_ip",
        "net_ping",
        "net_sniff",
        "nvme_smart",
        "pci_ecam",
        "pci_read32",
        "pci_write32",
        "rdmsr",
        "ring0_unlocked",
        "sleep_ms",
        "smbios_addr",
        "ssd_list",
        "ssd_read",
        "ssd_read_range",
        "usb_control_in",
        "usb_control_out",
        "usb_controllers",
        "usb_disks",
        "ventoy_info",
        "wrmsr",
        "task_value",
        "temp_cpu",
        "temp_gpu",
        "fan_cpu",
        "fan_gpu",
        "cpu_mhz",
    ];
    for name in denied_list {
        assert!(!authorize_intrinsic_into(name, &no_rights, &mut err_buf));
        assert!(!err_buf.is_empty());
        probes += 1;
    }
    let bad_names = [
        "",
        "   ",
        ".cp.cs",
        "../evil",
        "foo/bar",
        "bad name",
        "a;b",
        "a\0b",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    ];
    for n in bad_names {
        assert!(validate_app_name_str(n).is_err());
        probes += 1;
    }
    let mut svc = PreviewServices::new(
        no_rights.clone(),
        FakeClock::new(1),
        RecordedTelemetry::default(),
    );
    for i in 0..60u64 {
        assert!(svc.stage_write("/etc/passwd", "x").is_err());
        assert!(svc.schedule_timer(0).is_err());
        assert!(
            svc.invoke_action(ActionId(i + 1), ActionCaller::Chat)
                .is_err()
        );
        probes += 1;
    }

    // 6. update_acceptance: 130 adversarial probes
    let good_elf = build_test_kernel_elf(b"probe-ok", MIN_IMAGE);
    for bad_size in [0usize, 1, 63, 64, 4096, MIN_IMAGE - 1] {
        assert!(validate_kernel_elf(&good_elf[..bad_size]).is_err());
        probes += 1;
    }
    for byte_idx in [0usize, 1, 2, 3, 4, 5, 18, 19, 26, 32, 35, 57] {
        let mut bad = good_elf.clone();
        bad[byte_idx] ^= 0xFF;
        assert!(
            validate_kernel_elf(&bad).is_err(),
            "corrupted ELF header byte {byte_idx} must fail validation"
        );
        probes += 1;
    }
    {
        let mut bad = good_elf.clone();
        bad[54] = 8;
        bad[55] = 0;
        assert!(validate_kernel_elf(&bad).is_err());
        let mut bad2 = good_elf.clone();
        bad2[56] = 0;
        bad2[57] = 0;
        assert!(validate_kernel_elf(&bad2).is_err());
        probes += 2;
    }
    let rec_elf = build_test_kernel_elf(b"probe-rec", MIN_IMAGE);
    let mut mach = UpdateMachine::new(rec_elf).unwrap();
    let cand1 = build_test_kernel_elf(b"probe-g1", MIN_IMAGE);
    let img1 = mach.stage_and_arm_candidate(&cand1, 1).unwrap();
    let _ = mach.boot();
    assert!(mach.record_health(true));
    let _ = mach.promote_trial().unwrap();
    let cand2 = build_test_kernel_elf(b"probe-g2", MIN_IMAGE);
    let fault_kinds = [
        WriteFaultKind::PowerCutUncommitted,
        WriteFaultKind::PowerCutTruncate { keep_bytes: 0 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 512 },
        WriteFaultKind::PowerCutCorruptPrefix {
            corrupt_bytes: 64,
            xor_mask: 0xA5,
        },
        WriteFaultKind::ReadOnlyMedia,
        WriteFaultKind::OutOfSpace { free_bytes: 128 },
    ];
    for rep in 0..20usize {
        let kind = fault_kinds[rep % fault_kinds.len()];
        let _ = mach.stage_and_arm_candidate(&cand2, 1).unwrap();
        let _ = mach.boot();
        assert!(mach.record_health(true));
        mach.store.arm_write_fault(WriteFaultRule {
            target: Some(EspFile::Stable1Image),
            on_write_index: None,
            kind,
        });
        assert!(mach.promote_trial().is_err());
        let reboot = mach.boot();
        assert_eq!(reboot.slot, STABLE);
        assert_eq!(reboot.generation, 1);
        assert_eq!(reboot.active_kernel_sha256, img1.hash);
        mach.clear_history();
        probes += 6;
    }

    assert!(
        probes >= 700,
        "expected >= 700 adversarial probes, got {probes}"
    );
}

#[test]
fn zero_alloc_steady_state_canary_all_6_modules() {
    // Warm up all 6 modules completely.
    // 1. boot_budget
    let good = sample_good_trace();
    let failing = sample_failing_trace();
    let failing_json = failing.to_json();
    let mut ring = BootHistoryRing::new();
    ring.record(1, &good, BootBudgetProfile::BareMetalDailyDriver);
    ring.record(2, &failing, BootBudgetProfile::BareMetalDailyDriver);
    let mut verdict_buf = empty_verdict();
    evaluate_boot_budget_into(
        &failing,
        BootBudgetProfile::BareMetalDailyDriver,
        &mut verdict_buf,
    );
    let mut cmp_buf = empty_comparison();
    compare_boot_traces_into(
        &good,
        &failing,
        RegressionThresholds::default(),
        &mut cmp_buf,
    );
    let mut bb_json = String::with_capacity(4096);
    let mut bb_wf = String::with_capacity(1024);
    let mut parsed_trace = failing.clone();
    verdict_buf.write_json_into(Some(&ring), Some((true, "ok")), &mut bb_json);
    verdict_buf.format_waterfall_into(&mut bb_wf);
    parse_trace_json_into(&failing_json, &mut parsed_trace).unwrap();

    // 2. pci_passthrough
    let good_spec = sample_gpu_spec(1, 0, true);
    let mut bad_spec = sample_gpu_spec(1, 0, true);
    bad_spec.bars[0].size = 300;
    let valid_specs = [good_spec.clone()];
    let bad_specs = [bad_spec];
    let mut bus = PciPassthroughBus::new(vec![good_spec], true).unwrap();
    let mut backend = MockHostBackend::new();
    backend.cmd_writes.reserve(16);
    bus.config_write(
        PciAddress {
            bus: 0,
            dev: 1,
            func: 0,
        },
        0x04,
        AccessWidth::Dword,
        u32::from(PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER),
        &mut backend,
    );
    let mut pci_err = String::with_capacity(128);
    let mut pci_json = String::with_capacity(512);
    let mut bar_maps = Vec::with_capacity(8);
    let mut claimed = Vec::with_capacity(8);
    let _ = validate_bus_specs_into(&bad_specs, &mut pci_err);
    bus.write_status_json_into(&mut pci_json);
    bus.active_mmio_mappings_into(4 * 1024 * 1024 * 1024, &mut bar_maps, &mut claimed);

    // 3. builder
    let snap = vec![
        (
            String::from("/ram/src/main.rs"),
            String::from("fn main() {}"),
        ),
        (
            String::from("/ram/src/lib.rs"),
            String::from("pub fn x() {}"),
        ),
    ];
    let mut bld_err = String::with_capacity(256);
    let mut bld_rep = String::with_capacity(128);
    let mut bld_json = String::with_capacity(256);
    let mut sel_out: Vec<(&str, &[u8])> = Vec::with_capacity(8);
    let mut prep_out = PreparedOutputs::default();
    let sample_files: Vec<File> = vec![
        (String::from(".vm_status.txt"), b"0\n".to_vec()),
        (String::from(".vm_log.txt"), b"compiled ok\n".to_vec()),
        (String::from("app.elf"), b"\x7fELF\x02\x01\x01\x00".to_vec()),
        (String::from("out.txt"), b"hello".to_vec()),
    ];
    prepare_build_outputs_into(&sample_files, None, &mut prep_out);
    let mut builds = Builds::new();
    let g1 = builds.begin();
    builds
        .publish_with_backend(
            g1,
            BuildBackend::NativeProcess,
            vec![(String::from("app.elf"), b"\x7fELF\x02\x01\x01\x00".to_vec())],
            None,
        )
        .unwrap();
    builds.pin(g1).unwrap();
    builds.write_status_json_into(&mut bld_json);
    let _ = BuildBackend::parse_into("unknown", &mut bld_err);
    let _ = NativeBuildSpec::parse_command_into("bad", &mut bld_err);
    format_backends_report_into(
        BuildBackend::NativeProcess,
        BackendStatus::Available,
        BackendStatus::Available,
        &mut bld_rep,
    );
    let _ = select_workspace_inputs_ref_into(
        &snap,
        Some("src/main.rs\nsrc/lib.rs"),
        false,
        NativeBuildSpec::RESERVED_INPUT_PATHS,
        &mut sel_out,
        &mut bld_err,
    );

    // 4. workspace_window_policy
    let mut ws_scratch = WorkspaceSelftestScratch::new();
    let ws_rep = run_selftest_with_scratch(&mut ws_scratch);
    assert!(ws_rep.ok);
    let mut ws_pol = WorkspaceWindowPolicy::new();
    ws_pol
        .add_or_reconnect_monitor(MonitorWorkArea {
            id: MonitorId(1),
            bounds: LogicalRect::new(0, 0, 1920, 1080),
            scale_pct: 100,
            insets: WorkAreaInsets::default(),
            is_primary: true,
        })
        .unwrap();
    ws_pol
        .open_window(WindowSpec {
            window_id: WindowId(1),
            app_key_hash: AppKeyHash(7),
            monitor_id: Some(MonitorId(1)),
            workspace_id: Some(WorkspaceId::ONE),
            layer: WindowLayer::NormalWindow,
            snap_zone: SnapZone::LeftHalf,
            floating_rect: LogicalRect::new(10, 40, 800, 600),
            min_size: (320, 240),
            max_size: None,
            opaque: true,
            focusable: true,
            use_remembered_layout: false,
        })
        .unwrap();
    let mut ws_json = String::with_capacity(1024);
    let mut ws_err_str = String::with_capacity(128);
    let mut zbuf = [ZOrderEntry::default(); 8];
    ws_pol.status_json_into(1, Some(&ws_rep), &mut ws_json);
    WorkspacePolicyError::OutputBufferTooSmall {
        needed: 9,
        available: 4,
    }
    .write_display_into(&mut ws_err_str);
    let _ = ws_pol.compute_z_order_into(MonitorId(1), &mut zbuf);

    // 5. generated_app
    let mut rights = AppRights::standard_ui().with_sensor(Sensor::Cpu);
    rights = rights.with_action(ActionId(10));
    let mut reg = AppRegistry::new();
    let mut eval = SimpleEvaluator;
    let mut svc = PreviewServices::new(
        rights.clone(),
        FakeClock::new(1),
        RecordedTelemetry::default(),
    );
    let cand = reg
        .stage_candidate(
            CandidateSpec {
                name: "canary_app",
                title: "Canary",
                code: "ui()",
                schema_version: 1,
                rights: rights.clone(),
                interaction: PreviewInteraction::Passive,
            },
            &mut eval,
            &mut svc,
        )
        .unwrap();
    reg.commit_candidate(cand, |_, _, _| Ok(())).unwrap();
    let st = reg.spawn_instance("canary_app", None, true).unwrap();
    let inst_id = st.instance_id().unwrap();
    let mut snap_state = AppStateSnapshot::new(1);
    snap_state.set_slot_str("status", "ready-warmed-buffer-00000000");
    snap_state.set_text("notes", "steady-state-text-buffer");
    assert!(reg.update_live_state_reusing("canary_app", &snap_state));
    assert!(reg.update_instance_state_reusing(inst_id, &snap_state));
    let mut ga_err = String::with_capacity(128);
    let mut ga_diag_buf = String::with_capacity(128);
    let mut ga_json = String::with_capacity(512);
    let sample_diag = PreviewDiagnostic::interaction(Some(String::from("btn")), "ok");
    let _ = authorize_intrinsic_into("pci_read32", &rights, &mut ga_err);
    sample_diag.write_display_into(&mut ga_diag_buf);
    reg.write_status_json_into(&mut ga_json);
    svc.set_rights_ref(&rights);

    // 6. update_acceptance (warm BOTH Stable banks so promote_trial copies in-place with 0 allocs!)
    let mut rec_elf = Vec::with_capacity(MIN_IMAGE);
    build_test_kernel_elf_into(b"canary-rec", MIN_IMAGE, &mut rec_elf);
    let mut upd_machine = UpdateMachine::new(rec_elf).unwrap();
    let mut cand_elf = Vec::with_capacity(MIN_IMAGE);
    for warm_gen in 0..2u8 {
        let tag = [b'w', b'a', b'r', b'm', b'0' + warm_gen];
        build_test_kernel_elf_into(&tag, MIN_IMAGE, &mut cand_elf);
        let _ = upd_machine.stage_and_arm_candidate(&cand_elf, 2).unwrap();
        let _ = upd_machine.boot();
        assert!(upd_machine.record_health(true));
        let _ = upd_machine.promote_trial().unwrap();
        let _ = upd_machine.boot();
    }
    upd_machine.clear_history();
    let img = Image {
        size: MIN_IMAGE,
        hash: sha256_bytes(&cand_elf),
    };
    let mut man_buf = String::with_capacity(128);
    let mut upd_json = String::with_capacity(512);
    let upd_rep = sample_update_report();
    format_candidate_manifest_into(img, 2, true, &mut man_buf);
    upd_rep.write_json_into(&mut upd_json);

    // Execute 12,000+ steady-state operations across all 6 modules and assert (0, 0, 0) allocs!
    let (acc, counts) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..2_000usize {
            // 1. boot_budget
            evaluate_boot_budget_into(
                &failing,
                BootBudgetProfile::BareMetalDailyDriver,
                &mut verdict_buf,
            );
            compare_boot_traces_into(
                &good,
                &failing,
                RegressionThresholds::default(),
                &mut cmp_buf,
            );
            verdict_buf.write_json_into(Some(&ring), Some((true, "ok")), &mut bb_json);
            verdict_buf.format_waterfall_into(&mut bb_wf);
            parse_trace_json_into(&failing_json, &mut parsed_trace).unwrap();
            acc = byte_mix(acc, bb_json.as_bytes());
            acc ^= bb_wf.len() as u64 + parsed_trace.phases.len() as u64;

            // 2. pci_passthrough
            let _ = validate_bus_specs_into(
                if i % 2 == 0 { &valid_specs } else { &bad_specs },
                &mut pci_err,
            );
            let rd = bus.config_read(
                PciAddress {
                    bus: 0,
                    dev: 1,
                    func: 0,
                },
                0x00,
                AccessWidth::Dword,
            );
            bus.write_status_json_into(&mut pci_json);
            bus.active_mmio_mappings_into(4 * 1024 * 1024 * 1024, &mut bar_maps, &mut claimed);
            acc = byte_mix(acc, pci_json.as_bytes());
            acc ^= u64::from(rd) + bar_maps.len() as u64 + pci_err.len() as u64;

            // 3. builder
            let _ =
                BuildBackend::parse_into(if i % 2 == 0 { "native" } else { "bogus" }, &mut bld_err);
            let _ = NativeBuildSpec::parse_command_into(
                if i % 2 == 0 {
                    "build --kernel --compiler-build 3"
                } else {
                    "build --compiler-build 0"
                },
                &mut bld_err,
            );
            format_backends_report_into(
                BuildBackend::NativeProcess,
                BackendStatus::Available,
                BackendStatus::Available,
                &mut bld_rep,
            );
            let _ = select_workspace_inputs_ref_into(
                &snap,
                Some(if i % 2 == 0 {
                    "src/main.rs\nsrc/lib.rs"
                } else {
                    "../bad"
                }),
                false,
                NativeBuildSpec::RESERVED_INPUT_PATHS,
                &mut sel_out,
                &mut bld_err,
            );
            builds.write_status_json_into(&mut bld_json);
            acc = byte_mix(acc, bld_json.as_bytes());
            acc ^= (bld_rep.len() + sel_out.len() + bld_err.len()) as u64;

            // 4. workspace_window_policy
            if i < 200 {
                let r = run_selftest_with_scratch(&mut ws_scratch);
                acc ^= u64::from(r.checks_passed);
            }
            ws_pol.status_json_into(i as u64, Some(&ws_rep), &mut ws_json);
            WorkspacePolicyError::OutputBufferTooSmall {
                needed: i,
                available: 4,
            }
            .write_display_into(&mut ws_err_str);
            let zn = ws_pol
                .compute_z_order_into(MonitorId(1), &mut zbuf)
                .unwrap();
            acc = byte_mix(acc, ws_json.as_bytes());
            acc ^= (zn + ws_err_str.len()) as u64;

            // 5. generated_app
            let _ = authorize_intrinsic_into(
                if i % 2 == 0 { "temp_cpu" } else { "pci_read32" },
                &rights,
                &mut ga_err,
            );
            sample_diag.write_display_into(&mut ga_diag_buf);
            reg.write_status_json_into(&mut ga_json);
            svc.set_rights_ref(&rights);
            snap_state.set_slot_str("status", if i % 2 == 0 { "ready-a" } else { "ready-b" });
            assert!(reg.update_live_state_reusing("canary_app", &snap_state));
            assert!(reg.update_instance_state_reusing(inst_id, &snap_state));
            acc = byte_mix(acc, ga_json.as_bytes());
            acc ^= (ga_err.len() + ga_diag_buf.len()) as u64;

            // 6. update_acceptance
            format_candidate_manifest_into(img, (i % 4) as u8, true, &mut man_buf);
            format_legacy_promoted_manifest_into(img, &mut man_buf);
            upd_rep.write_json_into(&mut upd_json);
            if i < 20 {
                let tag = [
                    b'c',
                    b'y',
                    b'c',
                    b'0' + ((i / 10) % 10) as u8,
                    b'0' + (i % 10) as u8,
                ];
                build_test_kernel_elf_into(&tag, MIN_IMAGE, &mut cand_elf);
                let _ = upd_machine.stage_and_arm_candidate(&cand_elf, 2).unwrap();
                let b1 = upd_machine.boot();
                assert_eq!(b1.slot, CANDIDATE);
                assert!(upd_machine.record_health(true));
                let promoted = upd_machine.promote_trial().unwrap();
                let b2 = upd_machine.boot();
                assert_eq!(b2.slot, STABLE);
                assert_eq!(b2.generation, promoted.generation);
                upd_machine.clear_history();
                acc ^= promoted.generation;
            }
            acc = byte_mix(acc, upd_json.as_bytes());
            acc ^= man_buf.len() as u64;
        }
        acc
    });
    assert_ne!(acc, 0);
    assert_eq!(
        counts,
        (0, 0, 0),
        "steady-state 6-module canary must perform 0 heap allocations, got {counts:?}"
    );
}

type AllocCounts = (usize, usize, usize);

fn run_paired_abab<FA, FB>(name: &str, iters: usize, mut run_a: FA, mut run_b: FB) -> AllocCounts
where
    FA: FnMut(usize) -> u64,
    FB: FnMut(usize) -> u64,
{
    let (chk_a_once, alloc_a) = measure_allocs(|| {
        let mut s = 0x517C_C1B7_2722_0A95u64;
        for i in 0..iters {
            s = s.rotate_left(5) ^ run_a(i);
        }
        s
    });
    let (chk_b_once, alloc_b) = measure_allocs(|| {
        let mut s = 0x517C_C1B7_2722_0A95u64;
        for i in 0..iters {
            s = s.rotate_left(5) ^ run_b(i);
        }
        s
    });
    assert_ne!(chk_a_once, 0, "{name}: checksum must be non-zero");
    assert_eq!(
        chk_a_once, chk_b_once,
        "{name}: A and B checksums must match bit-for-bit"
    );
    assert_eq!(
        alloc_b,
        (0, 0, 0),
        "{name}: optimized B path must perform 0 heap allocations, got {alloc_b:?}"
    );

    let mut a_ns_total = 0u128;
    let mut b_ns_total = 0u128;
    for round in 0..2 {
        let order_a_first = round % 2 == 0;
        if order_a_first {
            let t0 = Instant::now();
            let mut s = 0u64;
            for i in 0..iters {
                s ^= black_box(run_a(i));
            }
            black_box(s);
            a_ns_total += t0.elapsed().as_nanos();

            let t1 = Instant::now();
            let mut s2 = 0u64;
            for i in 0..iters {
                s2 ^= black_box(run_b(i));
            }
            black_box(s2);
            b_ns_total += t1.elapsed().as_nanos();
        } else {
            let t1 = Instant::now();
            let mut s2 = 0u64;
            for i in 0..iters {
                s2 ^= black_box(run_b(i));
            }
            black_box(s2);
            b_ns_total += t1.elapsed().as_nanos();

            let t0 = Instant::now();
            let mut s = 0u64;
            for i in 0..iters {
                s ^= black_box(run_a(i));
            }
            black_box(s);
            a_ns_total += t0.elapsed().as_nanos();
        }
    }

    let a_us = a_ns_total as f64 / 2_000.0;
    let b_us = b_ns_total as f64 / 2_000.0;
    let speedup = a_us / b_us.max(0.001);
    println!(
        "[ABAB] {name:<42} A={a_us:>9.1}us B={b_us:>9.1}us speedup={speedup:>5.2}x allocs_A={alloc_a:?} allocs_B={alloc_b:?}"
    );
    alloc_a
}

#[test]
fn paired_abab_microbenchmarks_all_6_modules() {
    // 1. boot_budget: failing trace evaluation + JSON with ring + waterfall
    let good = sample_good_trace();
    let failing = sample_failing_trace();
    let mut ring = BootHistoryRing::new();
    ring.record(1, &good, BootBudgetProfile::BareMetalDailyDriver);
    ring.record(2, &failing, BootBudgetProfile::BareMetalDailyDriver);
    let mut v_buf = empty_verdict();
    evaluate_boot_budget_into(
        &failing,
        BootBudgetProfile::BareMetalDailyDriver,
        &mut v_buf,
    );
    let mut json_buf = String::with_capacity(4096);
    let mut wf_buf = String::with_capacity(1024);
    v_buf.write_json_into(Some(&ring), Some((true, "ok")), &mut json_buf);
    v_buf.format_waterfall_into(&mut wf_buf);
    let a1 = run_paired_abab(
        "1_boot_budget_fail_eval_json_wf",
        3_000,
        |_| {
            let v = evaluate_boot_budget(&failing, BootBudgetProfile::BareMetalDailyDriver);
            let j = v.to_json_with_history_and_persist(&ring, Some((true, "ok")));
            let w = v.format_waterfall();
            byte_mix(byte_mix(0x11, j.as_bytes()), w.as_bytes())
        },
        |_| {
            evaluate_boot_budget_into(
                &failing,
                BootBudgetProfile::BareMetalDailyDriver,
                &mut v_buf,
            );
            v_buf.write_json_into(Some(&ring), Some((true, "ok")), &mut json_buf);
            v_buf.format_waterfall_into(&mut wf_buf);
            byte_mix(byte_mix(0x11, json_buf.as_bytes()), wf_buf.as_bytes())
        },
    );
    assert!(a1.0 > 0);

    // 2. pci_passthrough: invalid spec validation + status JSON + active MMIO mappings
    let good_spec = sample_gpu_spec(1, 0, true);
    let mut bad_spec = sample_gpu_spec(1, 0, true);
    bad_spec.bars[0].size = 300;
    let bad_specs = [bad_spec.clone()];
    let mut bus = PciPassthroughBus::new(vec![good_spec], true).unwrap();
    let mut backend = MockHostBackend::new();
    bus.config_write(
        PciAddress {
            bus: 0,
            dev: 1,
            func: 0,
        },
        0x04,
        AccessWidth::Dword,
        u32::from(PCI_CMD_MEM_SPACE | PCI_CMD_BUS_MASTER),
        &mut backend,
    );
    let mut pci_err = String::with_capacity(128);
    let mut pci_json = String::with_capacity(512);
    let mut maps = Vec::with_capacity(8);
    let mut claimed = Vec::with_capacity(8);
    let _ = validate_bus_specs_into(&bad_specs, &mut pci_err);
    bus.write_status_json_into(&mut pci_json);
    bus.active_mmio_mappings_into(4 * 1024 * 1024 * 1024, &mut maps, &mut claimed);
    let a2 = run_paired_abab(
        "2_pci_validate_status_and_mmio",
        4_000,
        |_| {
            let err = PciPassthroughBus::new(vec![bad_spec.clone()], true)
                .err()
                .unwrap();
            let j = bus.to_status_json();
            let m = bus.active_mmio_mappings(4 * 1024 * 1024 * 1024);
            byte_mix(byte_mix(m.len() as u64, err.as_bytes()), j.as_bytes())
        },
        |_| {
            let _ = validate_bus_specs_into(&bad_specs, &mut pci_err);
            bus.write_status_json_into(&mut pci_json);
            bus.active_mmio_mappings_into(4 * 1024 * 1024 * 1024, &mut maps, &mut claimed);
            byte_mix(
                byte_mix(maps.len() as u64, pci_err.as_bytes()),
                pci_json.as_bytes(),
            )
        },
    );
    assert!(a2.0 > 0);

    // 3. builder: parse_command err + format_backends_report + select_workspace_inputs + Builds status JSON
    let snap = vec![
        (
            String::from("/ram/src/main.rs"),
            String::from("fn main() { println!(\"hi\"); }"),
        ),
        (
            String::from("/ram/src/lib.rs"),
            String::from("pub fn v() -> u64 { 42 }"),
        ),
    ];
    let mut builds = Builds::new();
    let g1 = builds.begin();
    builds
        .publish_with_backend(
            g1,
            BuildBackend::NativeProcess,
            vec![(String::from("app.elf"), b"\x7fELF\x02\x01\x01\x00".to_vec())],
            None,
        )
        .unwrap();
    builds.pin(g1).unwrap();
    let mut bld_err = String::with_capacity(256);
    let mut bld_sel_err = String::with_capacity(256);
    let mut bld_rep = String::with_capacity(128);
    let mut bld_json = String::with_capacity(256);
    let mut sel_out = Vec::with_capacity(8);
    let _ = NativeBuildSpec::parse_command_into("build --compiler-build 0", &mut bld_err);
    format_backends_report_into(
        BuildBackend::NativeProcess,
        BackendStatus::Available,
        BackendStatus::Available,
        &mut bld_rep,
    );
    builds.write_status_json_into(&mut bld_json);
    select_workspace_inputs_ref(
        &snap,
        Some("src/main.rs\nsrc/lib.rs"),
        false,
        NativeBuildSpec::RESERVED_INPUT_PATHS,
        &mut sel_out,
    )
    .unwrap();
    let a3 = run_paired_abab(
        "3_builder_cmd_report_select_json",
        4_000,
        |_| {
            let e = NativeBuildSpec::parse_command("build --compiler-build 0").unwrap_err();
            let r = format_backends_report(
                BuildBackend::NativeProcess,
                BackendStatus::Available,
                BackendStatus::Available,
            );
            let files = select_workspace_inputs(
                &snap,
                Some("src/main.rs\nsrc/lib.rs"),
                false,
                NativeBuildSpec::RESERVED_INPUT_PATHS,
            )
            .unwrap();
            let j = builds.to_status_json();
            let mut h = byte_mix(files.len() as u64, e.as_bytes());
            h = byte_mix(h, r.as_bytes());
            byte_mix(h, j.as_bytes())
        },
        |_| {
            let _ = NativeBuildSpec::parse_command_into("build --compiler-build 0", &mut bld_err);
            format_backends_report_into(
                BuildBackend::NativeProcess,
                BackendStatus::Available,
                BackendStatus::Available,
                &mut bld_rep,
            );
            assert!(select_workspace_inputs_ref_into(
                &snap,
                Some("src/main.rs\nsrc/lib.rs"),
                false,
                NativeBuildSpec::RESERVED_INPUT_PATHS,
                &mut sel_out,
                &mut bld_sel_err,
            ));
            builds.write_status_json_into(&mut bld_json);
            let mut h = byte_mix(sel_out.len() as u64, bld_err.as_bytes());
            h = byte_mix(h, bld_rep.as_bytes());
            byte_mix(h, bld_json.as_bytes())
        },
    );
    assert!(a3.0 > 0);

    // 4. workspace_window_policy: selftest + status JSON
    let mut ws_scratch = WorkspaceSelftestScratch::new();
    let ws_rep = run_selftest_with_scratch(&mut ws_scratch);
    let mut ws_pol = WorkspaceWindowPolicy::new();
    ws_pol
        .add_or_reconnect_monitor(MonitorWorkArea {
            id: MonitorId(1),
            bounds: LogicalRect::new(0, 0, 1920, 1080),
            scale_pct: 100,
            insets: WorkAreaInsets::default(),
            is_primary: true,
        })
        .unwrap();
    let mut ws_json = String::with_capacity(1024);
    ws_pol.status_json_into(5, Some(&ws_rep), &mut ws_json);
    let a4 = run_paired_abab(
        "4_workspace_selftest_and_status",
        1_500,
        |_| {
            let r = run_selftest();
            let j = ws_pol.status_json(5, Some(&r));
            byte_mix(u64::from(r.checks_passed), j.as_bytes())
        },
        |_| {
            let r = run_selftest_with_scratch(&mut ws_scratch);
            ws_pol.status_json_into(5, Some(&r), &mut ws_json);
            byte_mix(u64::from(r.checks_passed), ws_json.as_bytes())
        },
    );
    assert!(a4.0 > 0);

    // 5. generated_app: authorize_intrinsic denial + PreviewDiagnostic display + state update + status JSON
    let rights = AppRights::standard_ui().with_sensor(Sensor::Cpu);
    let mut reg_a = AppRegistry::new();
    let mut eval = SimpleEvaluator;
    let mut svc = PreviewServices::new(
        rights.clone(),
        FakeClock::new(1),
        RecordedTelemetry::default(),
    );
    let cand = reg_a
        .stage_candidate(
            CandidateSpec {
                name: "bench_app",
                title: "Bench App",
                code: "ui()",
                schema_version: 1,
                rights: rights.clone(),
                interaction: PreviewInteraction::Passive,
            },
            &mut eval,
            &mut svc,
        )
        .unwrap();
    reg_a.commit_candidate(cand, |_, _, _| Ok(())).unwrap();
    let mut reg_b = reg_a.clone();
    let mut snap_state = AppStateSnapshot::new(1);
    snap_state.set_slot_str("status", "active-bench-slot");
    snap_state.set_text("notes", "bench-notes-payload");
    reg_a.update_live_state_reusing("bench_app", &snap_state);
    reg_b.update_live_state_reusing("bench_app", &snap_state);
    let diag = PreviewDiagnostic::interaction(Some(String::from("btn_save")), "denied");
    let mut ga_err = String::with_capacity(128);
    let mut ga_diag = String::with_capacity(128);
    let mut ga_json = String::with_capacity(512);
    let _ = authorize_intrinsic_into("pci_read32", &rights, &mut ga_err);
    diag.write_display_into(&mut ga_diag);
    reg_b.write_status_json_into(&mut ga_json);
    let a5 = run_paired_abab(
        "5_generated_app_auth_diag_state_json",
        4_000,
        |_| {
            let e = authorize_intrinsic("pci_read32", &rights).unwrap_err();
            let d = format!("{diag}");
            reg_a.update_live_state("bench_app", snap_state.clone());
            let j = reg_a.to_status_json();
            let mut h = byte_mix(0x55, e.message.as_bytes());
            h = byte_mix(h, d.as_bytes());
            byte_mix(h, j.as_bytes())
        },
        |_| {
            let _ = authorize_intrinsic_into("pci_read32", &rights, &mut ga_err);
            diag.write_display_into(&mut ga_diag);
            reg_b.update_live_state_reusing("bench_app", &snap_state);
            reg_b.write_status_json_into(&mut ga_json);
            let mut h = byte_mix(0x55, ga_err.as_bytes());
            h = byte_mix(h, ga_diag.as_bytes());
            byte_mix(h, ga_json.as_bytes())
        },
    );
    assert!(a5.0 > 0);

    // 6. update_acceptance: kernel ELF build + manifest format + report JSON
    let mut elf_buf = Vec::with_capacity(MIN_IMAGE);
    build_test_kernel_elf_into(b"bench-gen", MIN_IMAGE, &mut elf_buf);
    let img = Image {
        size: MIN_IMAGE,
        hash: sha256_bytes(&elf_buf),
    };
    let upd_rep = sample_update_report();
    let mut man_buf = String::with_capacity(128);
    let mut upd_json = String::with_capacity(512);
    format_candidate_manifest_into(img, 3, true, &mut man_buf);
    upd_rep.write_json_into(&mut upd_json);
    let a6 = run_paired_abab(
        "6_update_elf_manifest_and_json",
        400,
        |_| {
            let elf = build_test_kernel_elf(b"bench-gen", MIN_IMAGE);
            let m = format_candidate_manifest(img, 3, true);
            let j = upd_rep.to_json();
            let mut h = byte_mix(elf.len() as u64, &elf[..64]);
            h = byte_mix(h, m.as_bytes());
            byte_mix(h, j.as_bytes())
        },
        |_| {
            build_test_kernel_elf_into(b"bench-gen", MIN_IMAGE, &mut elf_buf);
            format_candidate_manifest_into(img, 3, true, &mut man_buf);
            upd_rep.write_json_into(&mut upd_json);
            let mut h = byte_mix(elf_buf.len() as u64, &elf_buf[..64]);
            h = byte_mix(h, man_buf.as_bytes());
            byte_mix(h, upd_json.as_bytes())
        },
    );
    assert!(a6.0 > 0);
}
