use cranos_boot_info::slots::LoaderTiming;
use cranos_runtime::block_volume::crc32_ieee;
use cranos_runtime::boot_budget::{
    BootBudgetProfile, BootHistoryEntry, BootHistoryRing, BootStage, HISTORY_CAPACITY,
    HISTORY_MAGIC, RegressionThresholds, StageCompareStatus, StageStatus, compare_boot_traces,
    evaluate_boot_budget, hash_kernel_tag, parse_trace_json,
};
use cranos_runtime::boot_profile::{ColdBootTrace, RawBootTrace};

const HZ: u64 = 3_000_000_000; // 3 GHz => 3_000 ticks = 1 us
const MS: u64 = 3_000_000;
const US: u64 = 3_000;

struct TraceSpec {
    uefi_ms: u64,
    kernel_entry_ms: u64,
    smp_ms: u64,
    frame_ms: u64,
    nic_ms: u64,
    dhcp_ms: u64,
    dns_ms: u64,
    snapshot_ms: u64,
    zygote_ms: u64,
    first_pixel_ms: u64,
}

impl TraceSpec {
    fn fast_bare_metal() -> Self {
        Self {
            uefi_ms: 215,
            kernel_entry_ms: 220,
            smp_ms: 238,   // kernel_early = 18 ms <= 25 ms
            frame_ms: 305, // desktop_interactive = 85 ms <= 100 ms
            nic_ms: 330,
            dhcp_ms: 380,
            dns_ms: 420, // network_ready = 420 ms <= 450 ms
            snapshot_ms: 520,
            zygote_ms: 560,
            first_pixel_ms: 1100, // first_guest_pixel = 1100 ms <= 1500 ms
        }
    }

    fn build(&self) -> ColdBootTrace {
        let base = 10_000_000u64;
        let ms = |m: u64| base + m * MS;
        let raw = RawBootTrace {
            clock_source: String::from("CPUID"),
            tsc_hz: HZ,
            has_efi_handoff: true,
            base_tsc: base,
            kernel_entry_tsc: ms(self.kernel_entry_ms),
            uefi_timing: Some(LoaderTiming::new(
                base,
                base + (self.uefi_ms * MS) / 6,
                base + (self.uefi_ms * MS) / 3,
                base + (self.uefi_ms * MS) * 2 / 3,
                base + (self.uefi_ms * MS) * 5 / 6,
                ms(self.uefi_ms),
            )),
            phases: vec![
                ("cpu", ms(self.kernel_entry_ms) + 500 * US),
                ("memory", ms(self.kernel_entry_ms) + 2_000 * US),
                ("nvme", ms(self.kernel_entry_ms) + 8_000 * US),
                ("smp", ms(self.smp_ms)),
                ("ui", ms(self.frame_ms) - 10_000 * US),
                ("frame", ms(self.frame_ms)),
                ("usb", ms(self.frame_ms) + 15_000 * US),
                ("discovery", ms(self.frame_ms) + 30_000 * US),
                ("archives", ms(self.frame_ms) + 40_000 * US),
                ("ready", ms(self.frame_ms) + 45_000 * US),
            ],
            nic_link_tsc: Some(ms(self.nic_ms)),
            ipv4_ready_tsc: Some(ms(self.dhcp_ms)),
            dhcp_ready_tsc: Some(ms(self.dhcp_ms)),
            dns_configured_tsc: Some(ms(self.dhcp_ms)),
            dns_resolved_tsc: Some(ms(self.dns_ms)),
            snapshot_store_ready_tsc: Some(ms(self.frame_ms) + 5_000 * US),
            snapshot_ready_tsc: Some(ms(self.snapshot_ms)),
            snapshot_label: Some(String::from("base:@linux")),
            zygote_ready_tsc: Some(ms(self.zygote_ms)),
            first_app_pixel_tsc: Some(ms(self.first_pixel_ms)),
        };
        ColdBootTrace::from_raw(&raw)
    }
}

#[test]
fn budget_profiles_pass_fast_traces_and_fail_closed_on_each_stage_overrun() {
    assert_eq!(
        BootBudgetProfile::parse("bare_metal_daily_driver"),
        Ok(BootBudgetProfile::BareMetalDailyDriver)
    );
    assert_eq!(
        BootBudgetProfile::parse("QemuKvmCi"),
        Ok(BootBudgetProfile::QemuKvmCi)
    );
    assert!(BootBudgetProfile::parse("unknown_profile").is_err());

    let fast = TraceSpec::fast_bare_metal().build();
    let verdict = evaluate_boot_budget(&fast, BootBudgetProfile::BareMetalDailyDriver);
    assert!(
        verdict.passed,
        "expected pass, violations: {:?}",
        verdict.violations
    );
    assert!(verdict.monotonic_ok);
    assert!(verdict.no_pre_desktop_blocking_ok);
    assert!(verdict.missing_stages.is_empty());
    assert!(verdict.failed_stages.is_empty());
    assert_eq!(
        verdict.stage(BootStage::UefiLoader).actual_us,
        Some(215_000)
    );
    assert_eq!(
        verdict.stage(BootStage::UefiLoader).headroom_us,
        Some(135_000)
    );
    assert_eq!(
        verdict.stage(BootStage::KernelEarly).actual_us,
        Some(18_000)
    );
    assert_eq!(
        verdict.stage(BootStage::DesktopInteractive).actual_us,
        Some(85_000)
    );
    assert_eq!(
        verdict.stage(BootStage::NetworkReady).actual_us,
        Some(420_000)
    );
    assert_eq!(
        verdict.stage(BootStage::FirstGuestPixel).actual_us,
        Some(1_100_000)
    );
    assert_eq!(
        verdict.stage(BootStage::FirstGuestPixel).headroom_us,
        Some(400_000)
    );

    let waterfall = verdict.format_waterfall();
    assert!(waterfall.contains("verdict=PASS"));
    assert!(waterfall.contains("desktop_interactive"));
    let json = verdict.to_json();
    assert!(json.contains("\"passed\":true"));
    assert!(json.contains("\"stage\":\"first_guest_pixel\""));
    assert!(json.contains("\"waterfall\":["));

    // Exact ceiling values pass (`<= budget`).
    let exact_limit = TraceSpec {
        uefi_ms: 350,
        kernel_entry_ms: 350,
        smp_ms: 375,
        frame_ms: 450,
        nic_ms: 450,
        dhcp_ms: 450,
        dns_ms: 450,
        snapshot_ms: 900,
        zygote_ms: 1000,
        first_pixel_ms: 1500,
    }
    .build();
    let exact_verdict = evaluate_boot_budget(&exact_limit, BootBudgetProfile::BareMetalDailyDriver);
    assert!(exact_verdict.passed, "{:?}", exact_verdict.violations);

    // Individual overrun cases for every single tracked stage must fail closed.
    let cases = [
        (
            BootStage::UefiLoader,
            TraceSpec {
                uefi_ms: 360,
                kernel_entry_ms: 365,
                smp_ms: 380,
                frame_ms: 450,
                nic_ms: 450,
                dhcp_ms: 450,
                dns_ms: 450,
                snapshot_ms: 700,
                zygote_ms: 750,
                first_pixel_ms: 1200,
            },
            10_000u64,
        ),
        (
            BootStage::KernelEarly,
            TraceSpec {
                smp_ms: 250, // 30 ms > 25 ms
                ..TraceSpec::fast_bare_metal()
            },
            5_000,
        ),
        (
            BootStage::DesktopInteractive,
            TraceSpec {
                frame_ms: 325, // 105 ms > 100 ms
                ..TraceSpec::fast_bare_metal()
            },
            5_000,
        ),
        (
            BootStage::NetworkReady,
            TraceSpec {
                dns_ms: 480, // 480 ms > 450 ms
                ..TraceSpec::fast_bare_metal()
            },
            30_000,
        ),
        (
            BootStage::FirstGuestPixel,
            TraceSpec {
                first_pixel_ms: 1501, // 1501 ms > 1500 ms
                ..TraceSpec::fast_bare_metal()
            },
            1_000,
        ),
    ];

    for (expected_stage, spec, expected_overrun) in cases {
        let trace = spec.build();
        let res = evaluate_boot_budget(&trace, BootBudgetProfile::BareMetalDailyDriver);
        assert!(!res.passed, "expected fail for {}", expected_stage.as_str());
        assert_eq!(res.failed_stages, vec![expected_stage]);
        let st = res.stage(expected_stage);
        assert_eq!(st.status, StageStatus::OverBudget);
        assert_eq!(st.overrun_us, expected_overrun);
        assert_eq!(st.headroom_us, Some(-(expected_overrun as i64)));
    }

    // Calibrated QEMU/KVM CI trace fails strict bare-metal profile but passes QemuKvmCi.
    let qemu_trace = TraceSpec {
        uefi_ms: 750,
        kernel_entry_ms: 770,
        smp_ms: 920,    // 150 ms kernel_early
        frame_ms: 1320, // 550 ms desktop_interactive
        nic_ms: 1400,
        dhcp_ms: 1700,
        dns_ms: 1950, // 1950 ms network_ready
        snapshot_ms: 3100,
        zygote_ms: 3500,
        first_pixel_ms: 4800, // 4800 ms first_guest_pixel
    }
    .build();
    let bm = evaluate_boot_budget(&qemu_trace, BootBudgetProfile::BareMetalDailyDriver);
    assert!(!bm.passed);
    assert_eq!(bm.failed_stages.len(), 5);
    let ci = evaluate_boot_budget(&qemu_trace, BootBudgetProfile::QemuKvmCi);
    assert!(
        ci.passed,
        "QemuKvmCi should pass calibrated trace: {:?}",
        ci.violations
    );
}

#[test]
fn budget_gate_rejects_missing_non_monotonic_and_pre_desktop_blocking_traces() {
    let base_trace = TraceSpec::fast_bare_metal().build();

    // Missing EFI handoff fails closed.
    let mut no_efi = base_trace.clone();
    no_efi.has_efi_handoff = false;
    no_efi.milestones.efi_entry_us = None;
    let v_no_efi = evaluate_boot_budget(&no_efi, BootBudgetProfile::BareMetalDailyDriver);
    assert!(!v_no_efi.passed);
    assert!(v_no_efi.missing_stages.contains(&BootStage::UefiLoader));
    assert!(
        v_no_efi
            .missing_stages
            .contains(&BootStage::FirstGuestPixel)
    );

    // Missing any single required milestone fails closed.
    let mut no_pixel = base_trace.clone();
    no_pixel.milestones.first_app_pixel_us = None;
    no_pixel.stage_durations_us.efi_to_first_app_pixel_us = None;
    let v_no_pixel = evaluate_boot_budget(&no_pixel, BootBudgetProfile::BareMetalDailyDriver);
    assert!(!v_no_pixel.passed);
    assert_eq!(v_no_pixel.missing_stages, vec![BootStage::FirstGuestPixel]);
    assert_eq!(
        v_no_pixel.stage(BootStage::FirstGuestPixel).status,
        StageStatus::Missing
    );

    // Missing network readiness fails closed even when desktop and app pixel succeeded.
    let mut no_net = base_trace.clone();
    no_net.milestones.ipv4_ready_us = None;
    no_net.milestones.dhcp_ready_us = None;
    no_net.milestones.dns_configured_us = None;
    no_net.milestones.dns_resolved_us = None;
    no_net.milestones.dns_ready_us = None;
    no_net.stage_durations_us.nic_link_to_dhcp_us = None;
    let v_no_net = evaluate_boot_budget(&no_net, BootBudgetProfile::BareMetalDailyDriver);
    assert!(!v_no_net.passed);
    assert_eq!(v_no_net.missing_stages, vec![BootStage::NetworkReady]);

    // Inverted milestone (`smp_ready < kernel_entry`) rejected as non-monotonic.
    let mut inv_smp = base_trace.clone();
    inv_smp.milestones.smp_ready_us = Some(inv_smp.milestones.kernel_entry_us - 5_000);
    inv_smp.stage_durations_us.kernel_to_smp_us = None;
    inv_smp.stage_durations_us.smp_to_first_desktop_frame_us = None;
    let v_inv = evaluate_boot_budget(&inv_smp, BootBudgetProfile::BareMetalDailyDriver);
    assert!(!v_inv.passed);
    assert!(!v_inv.monotonic_ok);
    assert_eq!(
        v_inv.stage(BootStage::KernelEarly).status,
        StageStatus::Missing
    );

    // Inverted UEFI/kernel raw TSC (`kernel_entry_tsc < uefi_exit_tsc`) fails monotonic check.
    let mut raw_inverted = RawBootTrace {
        clock_source: String::from("CPUID"),
        tsc_hz: HZ,
        has_efi_handoff: true,
        base_tsc: 10_000_000,
        kernel_entry_tsc: 10_000_000 + 200 * MS,
        uefi_timing: Some(LoaderTiming::new(
            10_000_000,
            10_000_000 + 30 * MS,
            10_000_000 + 60 * MS,
            10_000_000 + 120 * MS,
            10_000_000 + 150 * MS,
            10_000_000 + 215 * MS,
        )),
        phases: vec![
            ("smp", 10_000_000 + 225 * MS),
            ("frame", 10_000_000 + 280 * MS),
        ],
        nic_link_tsc: Some(10_000_000 + 300 * MS),
        ipv4_ready_tsc: Some(10_000_000 + 350 * MS),
        dhcp_ready_tsc: Some(10_000_000 + 350 * MS),
        dns_configured_tsc: Some(10_000_000 + 350 * MS),
        dns_resolved_tsc: Some(10_000_000 + 390 * MS),
        snapshot_store_ready_tsc: Some(10_000_000 + 310 * MS),
        snapshot_ready_tsc: Some(10_000_000 + 500 * MS),
        snapshot_label: None,
        zygote_ready_tsc: Some(10_000_000 + 540 * MS),
        first_app_pixel_tsc: Some(10_000_000 + 900 * MS),
    };
    let inv_trace = ColdBootTrace::from_raw(&raw_inverted);
    let v_raw_inv = evaluate_boot_budget(&inv_trace, BootBudgetProfile::BareMetalDailyDriver);
    assert!(!v_raw_inv.passed);
    assert!(!v_raw_inv.monotonic_ok);

    // Inverted phases timeline rejected.
    let mut inv_phases = base_trace.clone();
    inv_phases.phases.swap(2, 4);
    let v_phases = evaluate_boot_budget(&inv_phases, BootBudgetProfile::BareMetalDailyDriver);
    assert!(!v_phases.passed);
    assert!(!v_phases.monotonic_ok);

    // Zero TSC clock rejected.
    raw_inverted.tsc_hz = 0;
    let v_zero_hz = evaluate_boot_budget(
        &ColdBootTrace::from_raw(&raw_inverted),
        BootBudgetProfile::BareMetalDailyDriver,
    );
    assert!(!v_zero_hz.passed);
    assert!(!v_zero_hz.monotonic_ok);

    // Unexpected deferred blocking work before `desktop_interactive` rejected.
    let mut blocking_usb = base_trace.clone();
    let usb_phase = blocking_usb
        .phases
        .iter_mut()
        .find(|p| p.name == "usb")
        .expect("usb phase");
    usb_phase.at_us = blocking_usb.milestones.first_desktop_frame_us.unwrap() - 15_000;
    let v_block = evaluate_boot_budget(&blocking_usb, BootBudgetProfile::BareMetalDailyDriver);
    assert!(!v_block.passed);
    assert!(!v_block.no_pre_desktop_blocking_ok);
    assert!(v_block.violations.iter().any(|v| v.contains("phase 'usb'")));

    // Post-desktop milestone firing before `first_desktop_frame_us` rejected.
    let mut blocking_snap = base_trace;
    blocking_snap.milestones.snapshot_ready_us =
        Some(blocking_snap.milestones.first_desktop_frame_us.unwrap() - 1_000);
    let v_snap = evaluate_boot_budget(&blocking_snap, BootBudgetProfile::BareMetalDailyDriver);
    assert!(!v_snap.passed);
    assert!(!v_snap.no_pre_desktop_blocking_ok);
    assert!(
        v_snap
            .violations
            .iter()
            .any(|v| v.contains("snapshot_ready_us"))
    );
}

#[test]
fn baseline_vs_candidate_comparator_detects_regressions_and_ignores_jitter() {
    let baseline = TraceSpec::fast_bare_metal().build();
    let thresholds = RegressionThresholds::new(5, 5_000); // >5% AND >5ms

    // Candidate with minor sub-threshold jitter and an improvement passes.
    let mut jitter_spec = TraceSpec::fast_bare_metal();
    jitter_spec.uefi_ms = 210; // -5 ms improvement
    jitter_spec.smp_ms = 242; // kernel_early: 18 ms -> 22 ms (+4 ms < 5 ms jitter floor!)
    jitter_spec.frame_ms = 307; // desktop: 85 ms -> 87 ms (+2 ms)
    jitter_spec.first_pixel_ms = 1_130; // pixel: 1100 ms -> 1130 ms (+30 ms = +2.72% < 5%!)
    let jitter_cand = jitter_spec.build();

    let ok_cmp = compare_boot_traces(&baseline, &jitter_cand, thresholds);
    assert!(ok_cmp.passed, "jitter should pass: {:?}", ok_cmp.violations);
    assert_eq!(ok_cmp.worst_offending_stage, None);
    assert_eq!(
        ok_cmp.stage(BootStage::UefiLoader).status,
        StageCompareStatus::Improved
    );
    assert_eq!(ok_cmp.stage(BootStage::UefiLoader).delta_us, Some(-5_000));
    assert_eq!(
        ok_cmp.stage(BootStage::KernelEarly).status,
        StageCompareStatus::WithinTolerance
    );
    assert_eq!(ok_cmp.stage(BootStage::KernelEarly).delta_us, Some(4_000));
    assert_eq!(
        ok_cmp.stage(BootStage::FirstGuestPixel).delta_us,
        Some(30_000)
    );
    assert!(ok_cmp.stage(BootStage::FirstGuestPixel).delta_bps.unwrap() > 200);

    // Single-stage regression caught cleanly with exact worst_offending_stage.
    let mut reg_spec = TraceSpec::fast_bare_metal();
    reg_spec.first_pixel_ms = 1_240; // +140 ms (+12.7% > 5%, > 5 ms)
    let reg_cand = reg_spec.build();
    let bad_cmp = compare_boot_traces(&baseline, &reg_cand, thresholds);
    assert!(!bad_cmp.passed);
    assert_eq!(
        bad_cmp.worst_offending_stage,
        Some(BootStage::FirstGuestPixel)
    );
    assert_eq!(bad_cmp.regressed_stages, vec![BootStage::FirstGuestPixel]);
    assert_eq!(
        bad_cmp.stage(BootStage::FirstGuestPixel).status,
        StageCompareStatus::Regressed
    );
    assert_eq!(
        bad_cmp.stage(BootStage::FirstGuestPixel).delta_us,
        Some(140_000)
    );
    let cmp_json = bad_cmp.to_json();
    assert!(cmp_json.contains("\"passed\":false"));
    assert!(cmp_json.contains("\"worst_offending_stage\":\"first_guest_pixel\""));

    // Multi-stage regression reports the largest overrun stage as worst_offending_stage.
    let mut multi_spec = TraceSpec::fast_bare_metal();
    multi_spec.dns_ms = 490; // +70 ms over 420 ms (allowed 21 ms, excess 49 ms)
    multi_spec.first_pixel_ms = 1400; // +300 ms over 1100 ms (allowed 55 ms, excess 245 ms)
    let multi_cmp = compare_boot_traces(&baseline, &multi_spec.build(), thresholds);
    assert!(!multi_cmp.passed);
    assert_eq!(multi_cmp.regressed_stages.len(), 2);
    assert_eq!(
        multi_cmp.worst_offending_stage,
        Some(BootStage::FirstGuestPixel)
    );

    // Candidate missing a baseline stage fails closed.
    let mut missing_cand = TraceSpec::fast_bare_metal().build();
    missing_cand.milestones.first_app_pixel_us = None;
    missing_cand.stage_durations_us.efi_to_first_app_pixel_us = None;
    let miss_cmp = compare_boot_traces(&baseline, &missing_cand, thresholds);
    assert!(!miss_cmp.passed);
    assert_eq!(
        miss_cmp.missing_in_candidate,
        vec![BootStage::FirstGuestPixel]
    );
    assert_eq!(
        miss_cmp.worst_offending_stage,
        Some(BootStage::FirstGuestPixel)
    );
    assert_eq!(
        miss_cmp.stage(BootStage::FirstGuestPixel).status,
        StageCompareStatus::MissingInCandidate
    );
}

#[test]
fn rolling_history_ring_wraparound_percentiles_crc32_and_json_roundtrip() {
    let mut ring = BootHistoryRing::new();
    assert_eq!(ring.capacity(), HISTORY_CAPACITY);
    assert!(ring.is_empty());

    // Push 20 entries so entries 1..=4 wrap out cleanly leaving 5..=20.
    let tag_hash = hash_kernel_tag("0.22.0:1766620800");
    assert_ne!(tag_hash, 0);
    for seq in 1u64..=20 {
        let mut spec = TraceSpec::fast_bare_metal();
        // Vary desktop_interactive from 51ms..=70ms cleanly (base frame - kernel = 85ms; scale per seq).
        spec.frame_ms = spec.kernel_entry_ms + 50 + seq;
        // Skip first_app_pixel on boot 17 to check sparse stats (`sample_count = 15`).
        let mut trace = spec.build();
        if seq == 17 {
            trace.milestones.first_app_pixel_us = None;
            trace.stage_durations_us.efi_to_first_app_pixel_us = None;
        }
        ring.record(tag_hash, &trace, BootBudgetProfile::BareMetalDailyDriver);
    }

    assert_eq!(ring.len(), 16);
    assert_eq!(ring.last_boot_seq(), 20);
    assert_eq!(ring.entries().first().unwrap().boot_seq, 5);
    assert_eq!(ring.entries().last().unwrap().boot_seq, 20);
    assert!(ring.entries().first().unwrap().passed);
    assert!(
        !ring
            .entries()
            .iter()
            .find(|e| e.boot_seq == 17)
            .unwrap()
            .passed
    );

    // Retained desktop_interactive values are 55..=70 ms (16 sorted samples):
    // p50 index = (16 * 50).div_ceil(100) - 1 = 7 -> 55 + 7 = 62 ms (62_000 us)
    // p95 index = (16 * 95).div_ceil(100) - 1 = 15 -> 70 ms (70_000 us)
    // max = 70_000 us
    let desk_stats = ring.stage_stats(BootStage::DesktopInteractive);
    assert_eq!(desk_stats.sample_count, 16);
    assert_eq!(desk_stats.p50_us, Some(62_000));
    assert_eq!(desk_stats.p95_us, Some(70_000));
    assert_eq!(desk_stats.max_us, Some(70_000));

    let pixel_stats = ring.stage_stats(BootStage::FirstGuestPixel);
    assert_eq!(pixel_stats.sample_count, 15);
    assert_eq!(pixel_stats.p50_us, Some(1_100_000));

    // Upsert updates the latest sequence entry in place rather than overflowing/evicting.
    let updated_trace = TraceSpec {
        uefi_ms: 199,
        ..TraceSpec::fast_bare_metal()
    }
    .build();
    let updated_verdict =
        evaluate_boot_budget(&updated_trace, BootBudgetProfile::BareMetalDailyDriver);
    ring.upsert_latest(BootHistoryEntry::from_verdict(
        20,
        tag_hash,
        &updated_trace,
        &updated_verdict,
    ));
    assert_eq!(ring.len(), 16);
    assert_eq!(ring.latest().unwrap().boot_seq, 20);
    assert_eq!(
        ring.latest().unwrap().stage(BootStage::UefiLoader),
        Some(199_000)
    );

    // Binary CRNBTR01 serialization round-trip preserves exact ring state.
    let wire = ring.encode().expect("encode CRNBTR01");
    assert_eq!(&wire[..8], &HISTORY_MAGIC);
    let decoded = BootHistoryRing::decode(&wire).expect("decode CRNBTR01");
    assert_eq!(decoded, ring);
    let hist_json = ring.to_json();
    assert!(hist_json.contains("\"magic\":\"CRNBTR01\""));
    assert!(hist_json.contains("\"count\":16"));

    let combined_json = updated_verdict.to_json_with_history(&ring);
    assert!(combined_json.contains("\"history\":{\"magic\":\"CRNBTR01\""));
    assert!(combined_json.ends_with("}\n"));
    let persisted_json =
        updated_verdict.to_json_with_history_and_persist(&ring, Some((true, "saved")));
    assert!(persisted_json.contains("\"persisted\":true"));
    assert!(persisted_json.contains("\"persist_note\":\"saved\""));

    let empty_stats = BootHistoryRing::new().stage_stats(BootStage::UefiLoader);
    assert_eq!(empty_stats.sample_count, 0);
    assert_eq!(empty_stats.p50_us, None);
    assert_eq!(empty_stats.p95_us, None);
    assert_eq!(empty_stats.max_us, None);

    // Corruption in magic, outer CRC32, payload byte (even with outer CRC32 updated!), and truncation all fail closed.
    let mut bad_magic = wire.clone();
    bad_magic[0] ^= 0xFF;
    assert!(BootHistoryRing::decode(&bad_magic).is_err());

    let mut bad_outer_crc = wire.clone();
    let last = bad_outer_crc.len() - 1;
    bad_outer_crc[last] ^= 0x01;
    assert!(BootHistoryRing::decode(&bad_outer_crc).is_err());
    let (recovered, reason) = BootHistoryRing::decode_recover(&bad_outer_crc);
    assert!(recovered.is_empty());
    assert!(reason.is_some());

    // Tampering inside record while updating outer CRC32 must still fail on per-record CRC32!
    let mut bad_inner = wire.clone();
    bad_inner[24] ^= 0x40;
    let body_len = bad_inner.len() - 4;
    let new_outer = crc32_ieee(&bad_inner[..body_len]).to_le_bytes();
    bad_inner[body_len..].copy_from_slice(&new_outer);
    assert_eq!(
        BootHistoryRing::decode(&bad_inner),
        Err("boot history entry CRC32 mismatch")
    );

    assert!(BootHistoryRing::decode(&wire[..wire.len() - 1]).is_err());
    assert!(BootHistoryRing::decode(&[]).is_err());

    // Lossless JSON round-trip with ColdBootTrace::to_json() -> parse_trace_json().
    let fast_trace = TraceSpec::fast_bare_metal().build();
    let trace_json = fast_trace.to_json();
    let reparsed = parse_trace_json(&trace_json).expect("reparse ColdBootTrace JSON");
    assert_eq!(reparsed, fast_trace);
    assert!(parse_trace_json("{\"broken\":1}").is_err());
    assert!(parse_trace_json(&format!("{trace_json} trailing")).is_err());
}
