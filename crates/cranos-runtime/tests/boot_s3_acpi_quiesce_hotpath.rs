use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_boot_info::slots::LoaderTiming;
use cranos_runtime::boot_budget::{
    BootBudgetProfile, BootHistoryRing, RegressionThresholds, compare_boot_traces,
    evaluate_boot_budget, hash_kernel_tag, parse_trace_json, parse_trace_json_into,
};
use cranos_runtime::boot_profile::{ColdBootTrace, RawBootTrace};
use cranos_runtime::guest_acpi::{
    GuestAcpiBundle, GuestAcpiConfig, build_fw_cfg_e820, build_fw_cfg_e820_into, build_guest_acpi,
    build_guest_acpi_into,
};
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::s3_device_policy::{
    DagError, DeviceClass, DeviceNodeId, DevicePowerState, S3DagScratch, S3HistoryRing,
    S3ResumeTrace, S3TargetProfile, S3WakeSecurity, SuspendDag, WakePolicy, WakeSource,
    run_selftest as s3_run_selftest,
};
use cranos_runtime::warm_handoff::PhysRange;
use cranos_runtime::warm_handoff_quiesce::{
    ApParkState, BareMetalHandoffRegions, BareMetalQuiesceSpec, GuestWorkloadState, PciDeviceKind,
    PciDeviceQuiesceRecord, PersistentFlushReceipt, QuiesceBackend, QuiesceError,
    WARM_LEDGER_RING_CAPACITY, WarmHandoffLedger, WarmHandoffOutcome, WarmHandoffQuiescePlan,
    WarmHandoffReceipt, run_selftest as quiesce_run_selftest,
};

struct CountingAlloc;

thread_local! {
    static COUNTING_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING_ACTIVE.with(|active| {
            if active.get() {
                THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNTING_ACTIVE.with(|active| {
            if active.get() {
                THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    THREAD_ALLOCS.with(|c| c.set(0));
    THREAD_ALLOC_BYTES.with(|b| b.set(0));
    COUNTING_ACTIVE.with(|a| a.set(true));
    let res = f();
    COUNTING_ACTIVE.with(|a| a.set(false));
    let count = THREAD_ALLOCS.with(|c| c.get());
    let bytes = THREAD_ALLOC_BYTES.with(|b| b.get());
    (res, count, bytes)
}

fn sample_raw_boot_trace(with_snapshot: bool, slow_first_pixel: bool) -> RawBootTrace {
    const HZ: u64 = 3_000_000_000;
    const MS: u64 = 3_000_000;
    const US: u64 = 3_000;
    let base = 12_000_000u64;
    let ms = |m: u64| base + m * MS;
    let first_pixel_ms = if slow_first_pixel { 1950 } else { 1080 };
    RawBootTrace {
        clock_source: String::from("TSC_DEADLINE+ART\t\"v1\""),
        tsc_hz: HZ,
        has_efi_handoff: true,
        base_tsc: base,
        kernel_entry_tsc: ms(220),
        uefi_timing: Some(LoaderTiming::new(
            base,
            base + 30 * MS,
            base + 70 * MS,
            base + 140 * MS,
            base + 185 * MS,
            ms(215),
        )),
        phases: vec![
            ("cpu", ms(220) + 400 * US),
            ("memory", ms(220) + 1_800 * US),
            ("nvme", ms(220) + 7_500 * US),
            ("smp", ms(238)),
            ("ui", ms(295)),
            ("frame", ms(305)),
            ("usb", ms(325)),
            ("discovery", ms(340)),
            ("archives", ms(355)),
            ("ready", ms(365)),
        ],
        nic_link_tsc: Some(ms(330)),
        ipv4_ready_tsc: Some(ms(375)),
        dhcp_ready_tsc: Some(ms(380)),
        dns_configured_tsc: Some(ms(382)),
        dns_resolved_tsc: Some(ms(418)),
        snapshot_store_ready_tsc: Some(ms(315)),
        snapshot_ready_tsc: Some(ms(515)),
        snapshot_label: if with_snapshot {
            Some(String::from("base:@linux/dev\\slot"))
        } else {
            None
        },
        zygote_ready_tsc: Some(ms(560)),
        first_app_pixel_tsc: Some(ms(first_pixel_ms)),
    }
}

fn sample_s3_trace(input_us: u64) -> S3ResumeTrace {
    S3ResumeTrace {
        wake_source: Some(WakeSource::PowerButton),
        firmware_wake_us: 175_000,
        platform_iommu_us: 42_000,
        i8042_restore_us: 9_500,
        nvme_ready_us: 118_000,
        display_cover_us: 205_000,
        input_ready_us: input_us,
        security: S3WakeSecurity {
            locked_before_sleep: true,
            shadow_blanked_before_sleep: true,
            cover_painted_before_input_unmask: true,
            i8042_xlate_restored: true,
        },
    }
}

fn sample_regions(acpi_nvs_count: usize) -> BareMetalHandoffRegions {
    let mut acpi_nvs = Vec::with_capacity(acpi_nvs_count);
    for i in 0..acpi_nvs_count {
        acpi_nvs.push(PhysRange::new(
            0x2000_0000 + (i as u64) * 0x2_0000,
            0x1_0000,
        ));
    }
    BareMetalHandoffRegions {
        trampoline: PhysRange::new(0x0010_0000, 0x0002_0000),
        staged_elf: PhysRange::new(0x0200_0000, 0x0100_0000),
        boot_info: PhysRange::new(0x0400_0000, 0x0010_0000),
        framebuffer: Some(PhysRange::new(0xE000_0000, 0x0100_0000)),
        acpi_nvs,
    }
}

fn sample_quiesce_spec(device_count: usize, ap_count: usize) -> BareMetalQuiesceSpec {
    let mut devices = Vec::with_capacity(device_count);
    for i in 0..device_count {
        let bus = (i / 32) as u8;
        let dev = ((i / 4) % 8) as u8;
        let func = (i % 4) as u8;
        let kind = match i % 5 {
            0 => PciDeviceKind::Gpu,
            1 => PciDeviceKind::Nvme,
            2 => PciDeviceKind::Xhci,
            3 => PciDeviceKind::Nic,
            _ => PciDeviceKind::Hda,
        };
        devices.push(PciDeviceQuiesceRecord::new_active(
            bus,
            dev,
            func,
            0x10DE,
            0x2000 + i as u16,
            kind,
        ));
    }
    BareMetalQuiesceSpec {
        handoff_id: 42,
        source_kernel_sha256: [0x12; 32],
        target_kernel_sha256: [0x34; 32],
        target_slot: String::from("slot-b\"test\x07"),
        online_cpus: 1 + ap_count,
        iommu_present: true,
        watchdog_present: true,
        watchdog_timeout_secs: 15,
        ap_park_timeout_us: 25_000,
        guests: vec![GuestWorkloadState {
            guest_id: 1,
            label: String::from("linux-main"),
            is_gpu_service: false,
            dma_in_flight: true,
            dirty_writes_pending: true,
            paused: false,
        }],
        devices,
        regions: sample_regions(6),
    }
}

fn sample_receipt(id: u64, outcome: WarmHandoffOutcome) -> WarmHandoffReceipt {
    WarmHandoffReceipt {
        handoff_id: id,
        source_kernel_sha256: [0xAA ^ (id as u8); 32],
        target_kernel_sha256: [0x55 ^ (id as u8); 32],
        target_slot: format!("slot-{}\x01\"q\"", id % 2),
        quiesce_us: 1_200 + id * 13,
        trampoline_to_entry_us: if outcome == WarmHandoffOutcome::Completed {
            420 + id
        } else {
            0
        },
        watchdog_armed: true,
        outcome,
    }
}

struct StubPersistFailBackend {
    fail_persist: bool,
    persisted: Vec<u8>,
}

impl QuiesceBackend for StubPersistFailBackend {
    fn drain_guests(
        &mut self,
        guests: &[GuestWorkloadState],
    ) -> Result<Vec<GuestWorkloadState>, String> {
        Ok(guests
            .iter()
            .map(|g| {
                let mut c = g.clone();
                c.dma_in_flight = false;
                c.dirty_writes_pending = false;
                c.paused = true;
                c
            })
            .collect())
    }

    fn resume_guests(&mut self, _paused: &[GuestWorkloadState]) -> Result<(), String> {
        Ok(())
    }

    fn flush_persistent_state(&mut self) -> Result<PersistentFlushReceipt, String> {
        Ok(PersistentFlushReceipt {
            snapshot_clean: true,
            home_volume_clean: true,
            esp_metadata_clean: true,
            durable_epoch: 77,
        })
    }

    fn halt_pci_device(
        &mut self,
        mut dev: PciDeviceQuiesceRecord,
    ) -> Result<PciDeviceQuiesceRecord, String> {
        dev.ring_quiesced = true;
        dev.bus_master_enabled = false;
        Ok(dev)
    }

    fn restore_pci_device(
        &mut self,
        mut dev: PciDeviceQuiesceRecord,
    ) -> Result<PciDeviceQuiesceRecord, String> {
        dev.ring_quiesced = false;
        dev.bus_master_enabled = true;
        Ok(dev)
    }

    fn teardown_iommu(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn park_aps(
        &mut self,
        online_cpus: usize,
        _timeout_us: u64,
    ) -> Result<Vec<ApParkState>, String> {
        Ok(vec![ApParkState::Parked; online_cpus.saturating_sub(1)])
    }

    fn arm_watchdog(&mut self, watchdog_present: bool, _timeout_secs: u32) -> Result<bool, String> {
        Ok(watchdog_present)
    }

    fn persist_ledger(&mut self, encoded_ledger: &[u8]) -> Result<(), String> {
        if self.fail_persist {
            return Err(String::from("simulated ESP write I/O error"));
        }
        self.persisted.clear();
        self.persisted.extend_from_slice(encoded_ledger);
        Ok(())
    }
}

#[test]
fn guest_acpi_build_into_matches_owned_bit_for_bit_across_topologies() {
    let mut reusable = GuestAcpiBundle::default();
    let mut e820_buf = Vec::new();
    let ram_sizes = [512 << 20, 2 << 30, 4 << 30, 8 << 30];
    let vcpu_counts = [0u8, 1, 2, 4, 8, 16, 64];

    for &ram_bytes in &ram_sizes {
        let ram = GuestRamLayout::new(ram_bytes);
        let owned_e820 = build_fw_cfg_e820(ram);
        build_fw_cfg_e820_into(ram, &mut e820_buf);
        assert_eq!(e820_buf, owned_e820);

        for &vcpus in &vcpu_counts {
            let mut cfg = GuestAcpiConfig::new(vcpus, ram);
            if vcpus == 16 {
                cfg.pci_mmio32_start = 0xC800_0000;
                cfg.pci_mmio32_end = 0xDBFF_FFFF;
                cfg.pci_mmio64_start = 0x8_0000_0000;
                cfg.pci_mmio64_end = 0xF_FFFF_FFFF;
            }
            let owned = build_guest_acpi(&cfg);
            build_guest_acpi_into(&cfg, &mut reusable);
            assert_eq!(reusable, owned);
            assert_eq!(reusable.rsdp.len(), 36);
            assert_eq!(reusable.table_loader.len(), 21 * 128);
            assert_eq!(&reusable.tables[0..4], b"FACS");
            assert_eq!(&reusable.rsdp[0..8], b"RSD PTR ");
        }
    }
}

#[test]
fn boot_budget_json_streaming_parser_and_writers_match_exact_edge_cases() {
    let fast_trace = ColdBootTrace::from_raw(&sample_raw_boot_trace(true, false));
    let fast_json = fast_trace.to_json();
    let no_snap_trace = ColdBootTrace::from_raw(&sample_raw_boot_trace(false, true));
    let no_snap_json = no_snap_trace.to_json();

    assert_eq!(parse_trace_json(&fast_json).unwrap(), fast_trace);
    assert_eq!(parse_trace_json(&no_snap_json).unwrap(), no_snap_trace);

    // Crucial regression guard: omitting `snapshot_label` in reused `out` must clear prior `Some(...)`.
    let mut reused = parse_trace_json(&fast_json).unwrap();
    assert!(reused.snapshot_label.is_some());
    let json_without_snapshot_key =
        fast_json.replace("\"snapshot_label\":\"base:@linux/dev\\\\slot\",", "");
    parse_trace_json_into(&json_without_snapshot_key, &mut reused).unwrap();
    assert_eq!(reused.snapshot_label, None);

    // Escaped keys + unicode escapes + unknown deeply nested fields (<= depth 16).
    let injected = fast_json.replacen(
        "{",
        "{\"extra_obj\":{\"nested\":[1,-2,{\"deep\":true}]},\"\\u0074sc_hz\":",
        1,
    );
    // Replace only the first `{` -> invalidates if duplicate without value; test valid escaped key instead:
    let _ = injected;
    let escaped_doc = fast_json.replace(
        "\"tsc_hz\":",
        "\"unknown_arr\":[1,-42,null,false,\"hi\\n\\t\\u0041\"],\"\\u0074sc_hz\":",
    );
    assert_eq!(parse_trace_json(&escaped_doc).unwrap(), fast_trace);

    // Reject float, leading zero, overflow, trailing chars, missing field, and depth > 16.
    assert!(parse_trace_json(&fast_json.replace("3000000000", "03000000000")).is_err());
    assert!(parse_trace_json(&fast_json.replace("3000000000", "3000.5")).is_err());
    assert!(parse_trace_json(&fast_json.replace("3000000000", "99999999999999999999999")).is_err());
    assert!(parse_trace_json(&format!("{fast_json} garbage")).is_err());

    let mut deep_nested = String::from("{\"unknown\":");
    for _ in 0..17 {
        deep_nested.push('[');
    }
    deep_nested.push('1');
    for _ in 0..17 {
        deep_nested.push(']');
    }
    deep_nested.push(',');
    deep_nested.push_str(&fast_json[1..]);
    assert!(parse_trace_json(&deep_nested).is_err());

    // Exact serializer parity across verdict, ring, and comparison.
    let mut ring = BootHistoryRing::new();
    for i in 0..20 {
        let mut t = if i % 2 == 0 {
            fast_trace.clone()
        } else {
            no_snap_trace.clone()
        };
        t.milestones.ready_us = t.milestones.ready_us.map(|v| v + i * 50);
        ring.record(
            hash_kernel_tag("k6.14"),
            &t,
            BootBudgetProfile::BareMetalDailyDriver,
        );
    }
    assert_eq!(ring.encode_into_vec_check(), ring.encode().unwrap());

    let verdict_pass = evaluate_boot_budget(&fast_trace, BootBudgetProfile::BareMetalDailyDriver);
    let verdict_fail =
        evaluate_boot_budget(&no_snap_trace, BootBudgetProfile::BareMetalDailyDriver);
    assert!(verdict_pass.passed);
    assert!(!verdict_fail.passed);

    for v in [&verdict_pass, &verdict_fail] {
        assert_eq!(v.format_waterfall(), v.waterfall_lines().join("\n"));
        let mut buf = String::new();
        v.write_json_into(None, None, &mut buf);
        assert_eq!(buf, v.to_json());
        buf.clear();
        v.write_json_into(Some(&ring), None, &mut buf);
        assert_eq!(buf, v.to_json_with_history(&ring));
        buf.clear();
        v.write_json_into(Some(&ring), Some((true, "nvme\t\"ok\"")), &mut buf);
        assert_eq!(
            buf,
            v.to_json_with_history_and_persist(&ring, Some((true, "nvme\t\"ok\"")))
        );
    }

    let cmp = compare_boot_traces(&fast_trace, &no_snap_trace, RegressionThresholds::default());
    let mut cmp_buf = String::new();
    cmp.write_json_into(&mut cmp_buf);
    assert_eq!(cmp_buf, cmp.to_json());

    let mut ring_buf = String::new();
    ring.write_json_into(&mut ring_buf);
    assert_eq!(ring_buf, ring.to_json());
}

trait RingExt {
    fn encode_into_vec_check(&self) -> Vec<u8>;
}

impl RingExt for BootHistoryRing {
    fn encode_into_vec_check(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.encode_into(&mut out).unwrap();
        out
    }
}

#[test]
fn s3_dag_scratch_and_serializers_preserve_exact_semantics() {
    let mut dag = SuspendDag::cranos_default();
    let mut scratch = S3DagScratch::new();
    let mut sus_into = Vec::new();
    let mut res_into = Vec::new();
    dag.suspend_order_into(&mut sus_into, &mut scratch).unwrap();
    dag.resume_order_into(&mut res_into, &mut scratch).unwrap();
    assert_eq!(sus_into, dag.suspend_order().unwrap());
    assert_eq!(res_into, dag.resume_order().unwrap());

    // Custom tie-breaker nodes also match suspend_order / resume_order cleanly.
    let mut custom_dag = SuspendDag::cranos_default();
    custom_dag
        .add_node(
            DeviceNodeId::Custom(42),
            DeviceClass::Platform,
            DevicePowerState::D3Hot,
            25,
        )
        .unwrap();
    custom_dag
        .add_dependency(DeviceNodeId::GuestVms, DeviceNodeId::Custom(42))
        .unwrap();
    custom_dag
        .suspend_order_into(&mut sus_into, &mut scratch)
        .unwrap();
    assert_eq!(sus_into, custom_dag.suspend_order().unwrap());

    // Cycle fails cleanly even with S3DagScratch.
    let mut cyclic = SuspendDag::new();
    cyclic
        .add_node(
            DeviceNodeId::Custom(1),
            DeviceClass::Platform,
            DevicePowerState::D3Hot,
            1,
        )
        .unwrap();
    cyclic
        .add_node(
            DeviceNodeId::Custom(2),
            DeviceClass::Storage,
            DevicePowerState::D3Hot,
            2,
        )
        .unwrap();
    cyclic
        .add_dependency(DeviceNodeId::Custom(1), DeviceNodeId::Custom(2))
        .unwrap();
    cyclic
        .add_dependency(DeviceNodeId::Custom(2), DeviceNodeId::Custom(1))
        .unwrap();
    assert!(matches!(
        cyclic.suspend_order_into(&mut sus_into, &mut scratch),
        Err(DagError::CycleDetected { .. })
    ));

    // Mid-suspend veto via `execute_suspend_with_rollback_into` leaves zero stranded D3 nodes.
    let mut rolled_back = Vec::new();
    let err = dag
        .execute_suspend_with_rollback_into(
            |id, _| {
                if id == DeviceNodeId::DiscreteGpu {
                    Err(String::from("vram busy"))
                } else {
                    Ok(())
                }
            },
            |id| rolled_back.push(id),
            &mut scratch,
        )
        .unwrap_err();
    assert_eq!(err.vetoed_by, Some(DeviceNodeId::DiscreteGpu));
    assert_eq!(err.rolled_back, rolled_back);
    assert_eq!(err.stranded_suspended_count, 0);
    assert_eq!(dag.suspended_count(), 0);

    //Serializer parity.
    let pol = WakePolicy::safe_default();
    let mut pol_json = String::new();
    pol.write_json_into(&mut pol_json);
    assert_eq!(pol_json, pol.to_json());

    let mut ring = S3HistoryRing::new();
    for i in 0..24 {
        let mut t = sample_s3_trace(80_000 + i * 500);
        if i % 5 == 0 {
            t.wake_source = Some(WakeSource::UsbMouse);
        }
        ring.record(&t, S3TargetProfile::BareMetalTarget, Some(pol));
    }
    let mut enc = Vec::new();
    ring.encode_into(&mut enc).unwrap();
    assert_eq!(enc, ring.encode().unwrap());

    let mut ring_json = String::new();
    ring.write_json_into(&mut ring_json);
    assert_eq!(ring_json, ring.to_json());

    let rep = s3_run_selftest();
    assert!(rep.passed);
    let mut rep_json = String::new();
    rep.write_json_into(&mut rep_json);
    assert_eq!(rep_json, rep.to_json());
}

#[test]
fn warm_handoff_quiesce_validation_ledger_codec_and_transactional_persist() {
    // 1. Disjoint regions above stack threshold (> 12 acpi_nvs regions) must still catch overlaps.
    let mut many_regions = sample_regions(16);
    assert!(many_regions.validate_disjoint().is_ok());
    many_regions
        .acpi_nvs
        .push(PhysRange::new(0x201E_0000, 0x2000));
    assert!(matches!(
        many_regions.validate_disjoint(),
        Err(QuiesceError::RegionOverlap { .. })
    ));

    // 2. BDF open-addressed detector across 128 devices catches duplicate on tail.
    let mut max_spec = sample_quiesce_spec(128, 31);
    assert!(max_spec.validate().is_ok());
    max_spec.devices[127].bus = max_spec.devices[0].bus;
    max_spec.devices[127].dev = max_spec.devices[0].dev;
    max_spec.devices[127].func = max_spec.devices[0].func;
    assert!(matches!(
        max_spec.validate(),
        Err(QuiesceError::InvalidSpec(_))
    ));

    // 3. `CRNWRM01` `encode_into` / `decode_into` shrinking & growing ring + CRC fail-closed.
    let mut large = WarmHandoffLedger::new();
    for i in 1..=16u64 {
        large
            .record_aborted(sample_receipt(i, WarmHandoffOutcome::Completed))
            .unwrap();
    }
    large
        .commit_pending(sample_receipt(17, WarmHandoffOutcome::Pending))
        .unwrap();
    let large_wire = large.encode().unwrap();

    let mut small = WarmHandoffLedger::new();
    for i in 1..=3u64 {
        small
            .record_aborted(sample_receipt(i, WarmHandoffOutcome::Aborted))
            .unwrap();
    }
    let small_wire = small.encode().unwrap();

    let mut scratch_ledger = WarmHandoffLedger::new();
    scratch_ledger.decode_into(&small_wire).unwrap();
    assert_eq!(scratch_ledger, small);
    scratch_ledger.decode_into(&large_wire).unwrap();
    assert_eq!(scratch_ledger, large);
    scratch_ledger.decode_into(&small_wire).unwrap();
    assert_eq!(scratch_ledger, small);

    let mut tampered = large_wire.clone();
    tampered[12] ^= 0x5A;
    assert_eq!(
        scratch_ledger.decode_into(&tampered),
        Err(QuiesceError::CorruptReceiptCrc)
    );
    assert_eq!(scratch_ledger, small);

    // 4. JSON serializer parity (including control/quote escaping).
    let mut status_json = String::new();
    large.write_status_json_into(&mut status_json);
    assert_eq!(status_json, large.to_status_json());

    let selftest = quiesce_run_selftest();
    assert!(selftest.passed);
    let mut selftest_json = String::new();
    selftest.write_json_into(&mut selftest_json);
    assert_eq!(selftest_json, selftest.to_json());

    // 5. Phase 5 transactional rollback when persist fails leaves `pending_receipt == None`.
    let spec = sample_quiesce_spec(8, 7);
    let mut plan = WarmHandoffQuiescePlan::new(spec).unwrap();
    let mut backend = StubPersistFailBackend {
        fail_persist: true,
        persisted: Vec::new(),
    };
    plan.step_drain_guests(&mut backend).unwrap();
    plan.step_flush_persistent_state(&mut backend).unwrap();
    plan.step_halt_pci_bus_masters(&mut backend).unwrap();
    plan.step_teardown_iommu(&mut backend).unwrap();
    plan.step_park_aps(&mut backend).unwrap();

    let before_gen = small.generation;
    let before_next = small.next_handoff_id;
    let mut encode_buf = Vec::with_capacity(WARM_LEDGER_RING_CAPACITY * 128 + 256);
    assert!(matches!(
        plan.step_arm_watchdog_and_commit_receipt_with_buf(
            &mut backend,
            &mut small,
            900,
            &mut encode_buf,
        ),
        Err(QuiesceError::ReceiptPersistFailed(_))
    ));
    assert_eq!(small.pending_receipt, None);
    assert_eq!(small.generation, before_gen);
    assert_eq!(small.next_handoff_id, before_next);

    backend.fail_persist = false;
    let committed = plan
        .step_arm_watchdog_and_commit_receipt_with_buf(
            &mut backend,
            &mut small,
            900,
            &mut encode_buf,
        )
        .unwrap();
    assert_eq!(committed.handoff_id, 42);
    assert_eq!(small.pending_receipt, Some(committed));
    assert_eq!(backend.persisted, small.encode().unwrap());
}

#[test]
fn steady_state_zero_allocations_across_all_four_modules() {
    // 1. guest_acpi
    let cfg = GuestAcpiConfig::new(16, GuestRamLayout::new(8 << 30));
    let mut acpi_bundle = GuestAcpiBundle::default();
    let mut e820_buf = Vec::with_capacity(64);
    build_guest_acpi_into(&cfg, &mut acpi_bundle);
    build_fw_cfg_e820_into(cfg.ram, &mut e820_buf);
    let (_, acpi_allocs, acpi_bytes) = measure_allocs(|| {
        for i in 0..500u64 {
            let ram = GuestRamLayout::new(if i & 1 == 0 { 8 << 30 } else { 2 << 30 });
            let c = GuestAcpiConfig::new(if i % 3 == 0 { 16 } else { 4 }, ram);
            build_guest_acpi_into(&c, &mut acpi_bundle);
            build_fw_cfg_e820_into(c.ram, &mut e820_buf);
        }
    });
    assert_eq!(acpi_allocs, 0, "guest_acpi allocated {acpi_bytes} bytes");

    // 2. boot_budget
    let t_snap = ColdBootTrace::from_raw(&sample_raw_boot_trace(true, false));
    let t_plain = ColdBootTrace::from_raw(&sample_raw_boot_trace(false, false));
    let json_snap = t_snap.to_json();
    let json_plain = t_plain.to_json();
    let mut parsed = ColdBootTrace::from_raw(&sample_raw_boot_trace(true, false));
    let mut ring = BootHistoryRing::new();
    for _ in 0..16 {
        ring.record(
            hash_kernel_tag("k"),
            &t_snap,
            BootBudgetProfile::BareMetalDailyDriver,
        );
    }
    let verdict = evaluate_boot_budget(&t_snap, BootBudgetProfile::BareMetalDailyDriver);
    let cmp = compare_boot_traces(&t_snap, &t_plain, RegressionThresholds::default());
    let mut json_buf = String::with_capacity(8192);
    let mut bin_buf = Vec::with_capacity(2048);
    parse_trace_json_into(&json_snap, &mut parsed).unwrap();
    verdict.write_json_into(Some(&ring), Some((true, "ok")), &mut json_buf);
    cmp.write_json_into(&mut json_buf);
    ring.write_json_into(&mut json_buf);
    ring.encode_into(&mut bin_buf).unwrap();

    let (_, bb_allocs, bb_bytes) = measure_allocs(|| {
        for _ in 0..250 {
            parse_trace_json_into(&json_snap, &mut parsed).unwrap();
            json_buf.clear();
            verdict.write_json_into(Some(&ring), Some((true, "ok")), &mut json_buf);
            json_buf.clear();
            cmp.write_json_into(&mut json_buf);
            json_buf.clear();
            ring.write_json_into(&mut json_buf);
            ring.encode_into(&mut bin_buf).unwrap();
        }
        parse_trace_json_into(&json_plain, &mut parsed).unwrap();
        for _ in 0..250 {
            parse_trace_json_into(&json_plain, &mut parsed).unwrap();
            json_buf.clear();
            verdict.write_json_into(Some(&ring), None, &mut json_buf);
        }
    });
    assert_eq!(bb_allocs, 0, "boot_budget allocated {bb_bytes} bytes");

    // 3. s3_device_policy
    let mut dag = SuspendDag::cranos_default();
    let mut dag_scratch = S3DagScratch::new();
    let mut order = Vec::with_capacity(16);
    dag.suspend_order_into(&mut order, &mut dag_scratch)
        .unwrap();
    dag.resume_order_into(&mut order, &mut dag_scratch).unwrap();
    dag.execute_suspend_with_rollback_into(|_, _| Ok(()), |_| {}, &mut dag_scratch)
        .unwrap();
    dag.execute_resume_into(|_| Ok(()), &mut dag_scratch)
        .unwrap();

    let pol = WakePolicy::safe_default();
    let mut s3_ring = S3HistoryRing::new();
    for _ in 0..16 {
        s3_ring.record(
            &sample_s3_trace(80_000),
            S3TargetProfile::BareMetalTarget,
            Some(pol),
        );
    }
    let s3_selftest = s3_run_selftest();
    let mut s3_json = String::with_capacity(4096);
    let mut s3_bin = Vec::with_capacity(2048);
    pol.write_json_into(&mut s3_json);
    s3_ring.write_json_into(&mut s3_json);
    s3_selftest.write_json_into(&mut s3_json);
    s3_ring.encode_into(&mut s3_bin).unwrap();

    let (_, s3_allocs, s3_bytes) = measure_allocs(|| {
        for _ in 0..500 {
            dag.suspend_order_into(&mut order, &mut dag_scratch)
                .unwrap();
            dag.resume_order_into(&mut order, &mut dag_scratch).unwrap();
            dag.execute_suspend_with_rollback_into(|_, _| Ok(()), |_| {}, &mut dag_scratch)
                .unwrap();
            dag.execute_resume_into(|_| Ok(()), &mut dag_scratch)
                .unwrap();
            s3_json.clear();
            pol.write_json_into(&mut s3_json);
            s3_json.clear();
            s3_ring.write_json_into(&mut s3_json);
            s3_json.clear();
            s3_selftest.write_json_into(&mut s3_json);
            s3_ring.encode_into(&mut s3_bin).unwrap();
        }
    });
    assert_eq!(s3_allocs, 0, "s3_device_policy allocated {s3_bytes} bytes");

    // 4. warm_handoff_quiesce
    let spec = sample_quiesce_spec(64, 31);
    spec.validate().unwrap();
    let mut ledger_a = WarmHandoffLedger::new();
    for i in 1..=16u64 {
        ledger_a
            .record_aborted(sample_receipt(i, WarmHandoffOutcome::Completed))
            .unwrap();
    }
    ledger_a
        .commit_pending(sample_receipt(17, WarmHandoffOutcome::Pending))
        .unwrap();
    let mut ledger_b = WarmHandoffLedger::new();
    for rec in &ledger_a.history {
        ledger_b.record_aborted(rec.clone()).unwrap();
    }
    ledger_b
        .commit_pending(sample_receipt(17, WarmHandoffOutcome::Pending))
        .unwrap();

    let wq_selftest = quiesce_run_selftest();
    let mut wq_bin = Vec::with_capacity(4096);
    let mut wq_json = String::with_capacity(4096);
    ledger_a.encode_into(&mut wq_bin).unwrap();
    ledger_b.decode_into(&wq_bin).unwrap();
    ledger_a.write_status_json_into(&mut wq_json);
    wq_selftest.write_json_into(&mut wq_json);

    let (_, wq_allocs, wq_bytes) = measure_allocs(|| {
        for _ in 0..500 {
            spec.validate().unwrap();
            spec.regions.validate_disjoint().unwrap();
            ledger_a.encode_into(&mut wq_bin).unwrap();
            ledger_b.decode_into(&wq_bin).unwrap();
            wq_json.clear();
            ledger_a.write_status_json_into(&mut wq_json);
            wq_json.clear();
            wq_selftest.write_json_into(&mut wq_json);
        }
    });
    assert_eq!(
        wq_allocs, 0,
        "warm_handoff_quiesce allocated {wq_bytes} bytes"
    );
}
