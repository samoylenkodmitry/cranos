#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::vtx_halted_sleep_start_pages_gate::{
    CRNVTX40_RECEIPT_BYTES, CrnVtx40ReceiptSealer, CrnVtx40Telemetry, DoorbellTrialSample,
    DualPolicyAudit, DualPolicyError, DualPolicyScenario, FirstStartCowAudit, HaltedSleepError,
    HaltedSleepSample, Receipt40Error, StartPagesCaptureAudit, StartPagesGateError,
    StartPagesSidecarError, StartPagesSidecarPayload, StartPagesTrigger, VTX_HALTED_SLEEP_MS,
    VTX_LEGACY_HALTED_SLEEP_MS, VTX_MAX_IDLE_WAKE_HZ, VTX_MAX_WAKE_LATENCY_US,
    VTX_MISSED_WAKE_TRIAL_MS, VTX_START_PAGES_GUI_TRIGGER_MS, VTX_START_PAGES_HEADLESS_TRIGGER_MS,
    VTX_START_PAGES_MAX_FIRST_START_COW_FAULTS, VTX_START_PAGES_MAX_INLINE_GPAS,
    VTX_START_PAGES_MAX_LOCK_WAIT_US, VTX_START_PAGES_SIDECAR_BYTES, VtxDualPolicyResilienceGate,
    VtxHaltedApSleepGate, VtxHaltedApSleepSummary, VtxHaltedSleepStartPagesSummary,
    VtxStartPagesPersistenceGate, VtxStartPagesSidecarSealer, VtxStartPagesSidecarSummary,
    select_vtx_halted_sleep_ms, should_rewrite_start_pages, verify_crnvtx40_receipt_noalloc,
    verify_start_pages_sidecar_cold_noalloc,
};

struct CountingAlloc;

thread_local! {
    static TLS_ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static TLS_DEALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static TLS_REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
}

#[expect(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TLS_ALLOC_CALLS.with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        TLS_DEALLOC_CALLS.with(|c| c.set(c.get() + 1));
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TLS_REALLOC_CALLS.with(|c| c.set(c.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn reset_tls_alloc_counts() {
    TLS_ALLOC_CALLS.with(|c| c.set(0));
    TLS_DEALLOC_CALLS.with(|c| c.set(0));
    TLS_REALLOC_CALLS.with(|c| c.set(0));
}

fn tls_alloc_counts() -> (usize, usize, usize) {
    (
        TLS_ALLOC_CALLS.with(Cell::get),
        TLS_DEALLOC_CALLS.with(Cell::get),
        TLS_REALLOC_CALLS.with(Cell::get),
    )
}

fn test_key(seed: u8) -> [u8; 32] {
    let mut k = [0u8; 32];
    for (i, b) in k.iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(151)) ^ seed;
    }
    k
}

fn test_image_sha(seed: u8) -> [u8; 32] {
    let mut s = [0u8; 32];
    for (i, b) in s.iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(83)).wrapping_add(seed);
    }
    s
}

fn sample_sidecar_payload(
    image_sha: [u8; 32],
    generation: u64,
    trigger: StartPagesTrigger,
) -> StartPagesSidecarPayload {
    let mut gpas = [0u64; VTX_START_PAGES_MAX_INLINE_GPAS];
    for (i, slot) in gpas.iter_mut().take(16).enumerate() {
        *slot = 0x0010_0000 + (i as u64) * 4096;
    }
    StartPagesSidecarPayload {
        image_sha256: image_sha,
        image_generation: generation,
        total_pages_captured: 4_096,
        inline_page_count: 16,
        trigger,
        inline_page_gpas: gpas,
    }
}

#[test]
fn vtx_halted_sleep_start_pages_end_to_end() {
    // Part A: Pure halted-AP sleep selection & exact > 1/8 delta-rewrite hysteresis
    assert_eq!(select_vtx_halted_sleep_ms(None, false), VTX_HALTED_SLEEP_MS);
    assert_eq!(
        select_vtx_halted_sleep_ms(Some(250), false),
        VTX_HALTED_SLEEP_MS
    );
    assert_eq!(select_vtx_halted_sleep_ms(Some(12), false), 12);
    assert_eq!(select_vtx_halted_sleep_ms(Some(12), true), 0);
    assert_eq!(select_vtx_halted_sleep_ms(None, true), 0);

    // Exact > 1/8 (12.5%) boundary: 100/800 = 1/8 (false), 101/800 > 1/8 (true)
    assert!(!should_rewrite_start_pages(0, 0));
    assert!(should_rewrite_start_pages(0, 1));
    assert!(!should_rewrite_start_pages(800, 100));
    assert!(should_rewrite_start_pages(800, 101));
    assert!(!should_rewrite_start_pages(4_096, 512));
    assert!(should_rewrite_start_pages(4_096, 513));

    // Part A live summaries & prefix-safe JSON
    let sleep_sum = VtxHaltedApSleepSummary {
        halted_sleep_cap_ms: VTX_HALTED_SLEEP_MS,
        idle_wake_hz: 11,
        trial_window_ms: VTX_MISSED_WAKE_TRIAL_MS,
        missed_doorbells: 0,
        max_wake_latency_us: 320,
        s3_quiesce_wake_honored: true,
    };
    assert!(sleep_sum.is_within_budgets());
    let mut sbuf = [0u8; 320];
    let spref = b"{\"halted_sleep\":";
    sbuf[..spref.len()].copy_from_slice(spref);
    let send = sleep_sum.append_json_into(&mut sbuf, spref.len()).unwrap();
    sbuf[send] = b'}';
    let sstr = core::str::from_utf8(&sbuf[..=send]).unwrap();
    assert!(sstr.starts_with("{\"halted_sleep\":{\"halted_sleep_cap_ms\":100,"));
    assert!(sstr.ends_with(",\"s3_quiesce_wake_honored\":true}}"));

    let board_key = test_key(0x40);
    let img_sha = test_image_sha(0x21);
    let payload = sample_sidecar_payload(img_sha, 7, StartPagesTrigger::GuiAfterFirstPicture1000ms);
    let mut sc_sealer = VtxStartPagesSidecarSealer::new(board_key).unwrap();
    let mut sc_wire = [0u8; VTX_START_PAGES_SIDECAR_BYTES];
    assert_eq!(
        sc_sealer.seal_into(&payload, &mut sc_wire).unwrap(),
        VTX_START_PAGES_SIDECAR_BYTES
    );
    assert_eq!(
        sc_sealer.verify_noalloc(&sc_wire, &img_sha, 7).unwrap(),
        payload
    );
    assert_eq!(
        verify_start_pages_sidecar_cold_noalloc(&board_key, &sc_wire, &img_sha, 7).unwrap(),
        payload
    );
    let mut sc_bad = sc_wire;
    sc_bad[345] ^= 0x01;
    assert_eq!(
        sc_sealer.verify_noalloc(&sc_bad, &img_sha, 7),
        Err(StartPagesSidecarError::AuthFailed)
    );
    let wrong_sha = test_image_sha(0x99);
    assert_eq!(
        sc_sealer.verify_noalloc(&sc_wire, &wrong_sha, 7),
        Err(StartPagesSidecarError::ImageHashMismatch)
    );
    assert_eq!(
        sc_sealer.verify_noalloc(&sc_wire, &img_sha, 8),
        Err(StartPagesSidecarError::ImageHashMismatch)
    );

    let sc_sum = VtxStartPagesSidecarSummary {
        sidecar_bytes: VTX_START_PAGES_SIDECAR_BYTES as u32,
        pages_captured: payload.total_pages_captured,
        sidecar_aead_verified: true,
        sidecar_tamper_rejected: true,
        first_start_cow_faults: 3_120,
        cold_baseline_cow_faults: 42_600,
        lock_wait_us: 6_400,
        leaked_guest_ram_bytes: 0,
    };
    assert!(sc_sum.is_within_budgets());
    let mut scbuf = [0u8; 320];
    let scpref = b"{\"start_pages\":";
    scbuf[..scpref.len()].copy_from_slice(scpref);
    let scend = sc_sum.append_json_into(&mut scbuf, scpref.len()).unwrap();
    scbuf[scend] = b'}';
    let scstr = core::str::from_utf8(&scbuf[..=scend]).unwrap();
    assert!(scstr.starts_with("{\"start_pages\":{\"sidecar_bytes\":352,"));
    assert!(scstr.ends_with(",\"leaked_guest_ram_bytes\":0}}"));

    // Core 0: Halted-AP 100 ms idle-sleep & missed-doorbell gate
    let mut c0 = VtxHaltedApSleepGate::new();
    for i in 1..=80u32 {
        assert_eq!(
            c0.audit_sleep_decision(HaltedSleepSample {
                sample_id: i,
                next_deadline_ms: None,
                pending_interrupt: false,
                chosen_sleep_ms: VTX_HALTED_SLEEP_MS,
                measured_idle_wake_hz: 10 + (i % 12),
            })
            .unwrap(),
            VTX_HALTED_SLEEP_MS
        );
    }
    for i in 1..=80u32 {
        let dl = 5 + (i % 50);
        assert_eq!(
            c0.audit_sleep_decision(HaltedSleepSample {
                sample_id: 200 + i,
                next_deadline_ms: Some(dl),
                pending_interrupt: false,
                chosen_sleep_ms: dl,
                measured_idle_wake_hz: 14 + (i % 14),
            })
            .unwrap(),
            dl
        );
    }
    for i in 1..=60u32 {
        assert_eq!(
            c0.audit_doorbell_trial(DoorbellTrialSample {
                trial_id: i,
                trial_window_ms: VTX_MISSED_WAKE_TRIAL_MS,
                injected_doorbells: 100,
                delivered_doorbells: 100,
                injected_lapic_timers: 50,
                delivered_lapic_timers: 50,
                max_wake_latency_us: 240 + u64::from(i % 20) * 25,
                cancel_wake_honored: true,
            })
            .unwrap(),
            100
        );
    }
    assert_eq!(c0.sleep_decisions_ok, 160);
    assert_eq!(c0.clamped_deadline_ok, 80);
    assert_eq!(c0.doorbell_trials_ok, 60);
    assert_eq!(c0.total_doorbells_delivered, 6_000);
    assert_eq!(c0.missed_doorbells, 0);

    // Core 1: Encrypted start_pages persistence gate
    let mut c1 = VtxStartPagesPersistenceGate::new();
    for i in 1..=60u32 {
        assert!(
            c1.audit_capture(StartPagesCaptureAudit {
                trigger: StartPagesTrigger::GuiAfterFirstPicture1000ms,
                elapsed_ms: VTX_START_PAGES_GUI_TRIGGER_MS + (i % 500),
                prev_page_count: 4_000,
                changed_page_count: 600,
                disk_write_performed: true,
                sidecar_aead_ok: true,
            })
            .unwrap()
        );
        assert!(
            !c1.audit_capture(StartPagesCaptureAudit {
                trigger: StartPagesTrigger::HeadlessAfterStart30000ms,
                elapsed_ms: VTX_START_PAGES_HEADLESS_TRIGGER_MS + (i % 1_000),
                prev_page_count: 4_000,
                changed_page_count: 500,
                disk_write_performed: false,
                sidecar_aead_ok: true,
            })
            .unwrap()
        );
        assert!(
            c1.audit_capture(StartPagesCaptureAudit {
                trigger: StartPagesTrigger::EarlyCloseImmediate,
                elapsed_ms: 420 + (i % 200),
                prev_page_count: 0,
                changed_page_count: 2_800,
                disk_write_performed: true,
                sidecar_aead_ok: true,
            })
            .unwrap()
        );
    }
    for i in 1..=100u32 {
        assert!(
            c1.audit_first_start_cow(FirstStartCowAudit {
                cold_unassisted_cow_faults: 41_000 + (i % 20) * 200,
                assisted_first_start_cow_faults: 3_200 + (i % 30) * 40,
                cold_lock_wait_us: 92_000 + u64::from(i % 20) * 500,
                assisted_lock_wait_us: 6_500 + u64::from(i % 25) * 150,
                leaked_guest_ram_bytes: 0,
            })
            .unwrap()
                >= 35_000
        );
    }
    assert_eq!(c1.gui_captures_ok, 60);
    assert_eq!(c1.headless_captures_ok, 60);
    assert_eq!(c1.early_close_captures_ok, 60);
    assert_eq!(c1.hysteresis_skips_ok, 60);
    assert_eq!(c1.hysteresis_rewrites_ok, 120);
    assert_eq!(c1.cow_audits_ok, 100);

    // Core 2: Multi-boot dual-policy resilience gate
    let mut c2 = VtxDualPolicyResilienceGate::new();
    for _ in 0..80 {
        c2.audit_resilience(DualPolicyAudit {
            scenario: DualPolicyScenario::CorruptOrMissingSidecarFallback,
            launch_succeeded: true,
            used_stale_sidecar: false,
            storage_write_failed_closed: true,
            fell_back_to_cold_capture: true,
            s3_or_shutdown_wake_honored: true,
            leaked_pages_or_grants: 0,
        })
        .unwrap();
        c2.audit_resilience(DualPolicyAudit {
            scenario: DualPolicyScenario::ReadOnlyOrFullStorageNoBlock,
            launch_succeeded: true,
            used_stale_sidecar: false,
            storage_write_failed_closed: true,
            fell_back_to_cold_capture: false,
            s3_or_shutdown_wake_honored: true,
            leaked_pages_or_grants: 0,
        })
        .unwrap();
        c2.audit_resilience(DualPolicyAudit {
            scenario: DualPolicyScenario::ImageReplacedSidecarInvalidated,
            launch_succeeded: true,
            used_stale_sidecar: false,
            storage_write_failed_closed: true,
            fell_back_to_cold_capture: true,
            s3_or_shutdown_wake_honored: true,
            leaked_pages_or_grants: 0,
        })
        .unwrap();
        c2.audit_resilience(DualPolicyAudit {
            scenario: DualPolicyScenario::HaltedApS3ShutdownWakeHonored,
            launch_succeeded: true,
            used_stale_sidecar: false,
            storage_write_failed_closed: true,
            fell_back_to_cold_capture: false,
            s3_or_shutdown_wake_honored: true,
            leaked_pages_or_grants: 0,
        })
        .unwrap();
    }

    // CRNVTX40 AEAD receipt round-trip & tamper rejection
    let rkey = test_key(0x41);
    let mut rsealer = CrnVtx40ReceiptSealer::new(rkey).unwrap();
    let telem = CrnVtx40Telemetry {
        all_4_simultaneous: true,
        vtx_phase40_parity_ok: true,
        prefix_json_preserved_ok: true,
        zero_wake_and_ram_leaks: true,
        sleep_decisions_ok: c0.sleep_decisions_ok,
        doorbell_trials_ok: c0.doorbell_trials_ok,
        max_idle_wake_hz: c0.max_idle_wake_hz,
        max_wake_latency_us: c0.max_wake_latency_us as u32,
        start_pages_captures_ok: c1.gui_captures_ok
            + c1.headless_captures_ok
            + c1.early_close_captures_ok,
        hysteresis_skips_ok: c1.hysteresis_skips_ok,
        max_first_start_cow_faults: c1.max_first_start_cow_faults,
        max_assisted_lock_wait_us: c1.max_assisted_lock_wait_us as u32,
        resilience_cycles_ok: c2.corrupt_sidecar_fallbacks_ok
            + c2.ro_storage_nonblocking_ok
            + c2.image_replaced_invalidations_ok
            + c2.s3_shutdown_wakes_ok,
        interactive_p99_us: 640,
        total_invalid_probes_rejected: 1_360,
        base_identity_sha256: img_sha,
        peer_digest_lo: [0x40; 16],
    };
    let mut rcpt = [0u8; CRNVTX40_RECEIPT_BYTES];
    assert_eq!(
        rsealer.encode_receipt_into(&telem, &mut rcpt).unwrap(),
        CRNVTX40_RECEIPT_BYTES
    );
    assert_eq!(rsealer.verify_receipt_noalloc(&rcpt).unwrap(), telem);
    assert_eq!(
        verify_crnvtx40_receipt_noalloc(&rkey, &rcpt).unwrap(),
        telem
    );
    let mut bad_rcpt = rcpt;
    bad_rcpt[152] ^= 0x01;
    assert_eq!(
        verify_crnvtx40_receipt_noalloc(&rkey, &bad_rcpt),
        Err(Receipt40Error::AuthFailed)
    );

    // End-to-end summary verify + clearing & prefix-safe JSON
    let summary = VtxHaltedSleepStartPagesSummary {
        real_linux_present: true,
        ovmf_present: true,
        vtx_phase40_parity_ok: true,
        arena_bytes_mid: 0,
        all_4_simultaneous: true,
        halted_sleep_host_apic: 0,
        ovmf_start_pages_host_apic: 1,
        resilience_host_apic: 2,
        linux_interactive_host_apic: 3,
        interactive_vpid: 201,
        ovmf_vpid: 202,
        interactive_ok: true,
        ovmf_ok: true,
        ovmf_pid: 4001,
        interactive_p99_us: 640,
        interactive_budget_violations: 0,
        sleep_decisions_ok: c0.sleep_decisions_ok,
        clamped_deadline_ok: c0.clamped_deadline_ok,
        doorbell_trials_ok: c0.doorbell_trials_ok,
        total_doorbells_delivered: c0.total_doorbells_delivered,
        max_idle_wake_hz: c0.max_idle_wake_hz,
        max_wake_latency_us: c0.max_wake_latency_us,
        missed_doorbells: c0.missed_doorbells,
        legacy_16ms_rejects: 80,
        missed_deadline_rejects: 80,
        wake_hz_rejects: 80,
        missed_doorbell_rejects: 160,
        gui_captures_ok: c1.gui_captures_ok,
        headless_captures_ok: c1.headless_captures_ok,
        early_close_captures_ok: c1.early_close_captures_ok,
        hysteresis_skips_ok: c1.hysteresis_skips_ok,
        hysteresis_rewrites_ok: c1.hysteresis_rewrites_ok,
        sidecar_aead_ok: true,
        sidecar_tamper_rejected: true,
        cow_audits_ok: c1.cow_audits_ok,
        max_first_start_cow_faults: c1.max_first_start_cow_faults,
        min_cold_cow_faults: c1.min_cold_cow_faults,
        max_assisted_lock_wait_us: c1.max_assisted_lock_wait_us,
        min_cold_lock_wait_us: c1.min_cold_lock_wait_us,
        leaked_guest_ram_bytes: 0,
        trigger_timing_rejects: 160,
        hysteresis_rejects: 160,
        cow_or_lock_rejects: 160,
        corrupt_sidecar_fallbacks_ok: c2.corrupt_sidecar_fallbacks_ok,
        ro_storage_nonblocking_ok: c2.ro_storage_nonblocking_ok,
        image_replaced_invalidations_ok: c2.image_replaced_invalidations_ok,
        s3_shutdown_wakes_ok: c2.s3_shutdown_wakes_ok,
        leaked_pages_or_grants: 0,
        launch_blocked_rejects: 160,
        stale_sidecar_rejects: 80,
        s3_masked_wake_rejects: 80,
        leak_rejects: 80,
        total_invalid_probes_rejected: 1_360,
        prefix_json_preserved_ok: true,
        crnvtx40_receipt_ok: true,
        crnvtx40_tamper_rejected: true,
        arena_bytes_after: 0,
    };
    assert!(summary.verify());

    let mut jbuf = [0u8; 3072];
    let jn = summary.write_json_into(&mut jbuf).unwrap();
    let jstr = core::str::from_utf8(&jbuf[..jn]).unwrap();
    assert!(jstr.starts_with("{\"supported\": true, \"ok\": true,"));
    assert!(jstr.ends_with(", \"error\": null}\n"));

    let mut pbuf = [0u8; 3072];
    let pref = b"{\"phase40\":";
    pbuf[..pref.len()].copy_from_slice(pref);
    let pend = summary.append_json_into(&mut pbuf, pref.len()).unwrap();
    assert_eq!(&pbuf[..pref.len()], pref);
    assert_eq!(&pbuf[pref.len()..pend], &jbuf[..jn]);
}

#[test]
fn vtx_halted_sleep_start_pages_zero_alloc_canary_13k() {
    // Hardened 64-byte Box canary proving CountingAlloc traps real heap traffic!
    reset_tls_alloc_counts();
    {
        let canary = black_box(Box::new([0xA5u8; 64]));
        assert_eq!(canary[0], 0xA5);
    }
    let (ca, cd, _) = tls_alloc_counts();
    assert!(ca >= 1 && cd >= 1, "CountingAlloc canary must fire");

    let mut c0 = VtxHaltedApSleepGate::new();
    let mut c1 = VtxStartPagesPersistenceGate::new();
    let mut c2 = VtxDualPolicyResilienceGate::new();
    let board_key = test_key(0x42);
    let rkey = test_key(0x43);
    let img_sha = test_image_sha(0x55);
    let sc_payload =
        sample_sidecar_payload(img_sha, 11, StartPagesTrigger::GuiAfterFirstPicture1000ms);
    let mut sc_sealer = VtxStartPagesSidecarSealer::new(board_key).unwrap();
    let mut rsealer = CrnVtx40ReceiptSealer::new(rkey).unwrap();
    let mut sc_buf = [0u8; VTX_START_PAGES_SIDECAR_BYTES];
    let mut rcpt = [0u8; CRNVTX40_RECEIPT_BYTES];
    let mut jbuf = [0u8; 512];
    let pref = b"{\"p40\":";
    jbuf[..pref.len()].copy_from_slice(pref);

    reset_tls_alloc_counts();
    let mut sink = 0u64;
    for i in 1..=1_500u32 {
        // 9 steady-state ops per iteration = 13,500 ops total with (0, 0, 0) allocs!
        let sl = c0
            .audit_sleep_decision(HaltedSleepSample {
                sample_id: i,
                next_deadline_ms: if (i & 1) == 0 { None } else { Some(24) },
                pending_interrupt: false,
                chosen_sleep_ms: if (i & 1) == 0 {
                    VTX_HALTED_SLEEP_MS
                } else {
                    24
                },
                measured_idle_wake_hz: 15,
            })
            .unwrap();
        let db = c0
            .audit_doorbell_trial(DoorbellTrialSample {
                trial_id: i,
                trial_window_ms: VTX_MISSED_WAKE_TRIAL_MS,
                injected_doorbells: 80,
                delivered_doorbells: 80,
                injected_lapic_timers: 40,
                delivered_lapic_timers: 40,
                max_wake_latency_us: 400,
                cancel_wake_honored: true,
            })
            .unwrap();
        let _ = c1
            .audit_capture(StartPagesCaptureAudit {
                trigger: StartPagesTrigger::GuiAfterFirstPicture1000ms,
                elapsed_ms: 1_100,
                prev_page_count: 4_000,
                changed_page_count: if (i & 1) == 0 { 600 } else { 400 },
                disk_write_performed: (i & 1) == 0,
                sidecar_aead_ok: true,
            })
            .unwrap();
        let cow_saved = c1
            .audit_first_start_cow(FirstStartCowAudit {
                cold_unassisted_cow_faults: 42_000,
                assisted_first_start_cow_faults: 3_400,
                cold_lock_wait_us: 95_000,
                assisted_lock_wait_us: 7_200,
                leaked_guest_ram_bytes: 0,
            })
            .unwrap();
        sc_sealer.seal_into(&sc_payload, &mut sc_buf).unwrap();
        let dec_sc = sc_sealer.verify_noalloc(&sc_buf, &img_sha, 11).unwrap();
        c2.audit_resilience(DualPolicyAudit {
            scenario: DualPolicyScenario::HaltedApS3ShutdownWakeHonored,
            launch_succeeded: true,
            used_stale_sidecar: false,
            storage_write_failed_closed: true,
            fell_back_to_cold_capture: false,
            s3_or_shutdown_wake_honored: true,
            leaked_pages_or_grants: 0,
        })
        .unwrap();
        let telem = CrnVtx40Telemetry {
            all_4_simultaneous: true,
            vtx_phase40_parity_ok: true,
            prefix_json_preserved_ok: true,
            zero_wake_and_ram_leaks: true,
            sleep_decisions_ok: c0.sleep_decisions_ok,
            doorbell_trials_ok: c0.doorbell_trials_ok,
            max_idle_wake_hz: c0.max_idle_wake_hz,
            max_wake_latency_us: c0.max_wake_latency_us as u32,
            start_pages_captures_ok: c1.gui_captures_ok,
            hysteresis_skips_ok: c1.hysteresis_skips_ok,
            max_first_start_cow_faults: c1.max_first_start_cow_faults,
            max_assisted_lock_wait_us: c1.max_assisted_lock_wait_us as u32,
            resilience_cycles_ok: c2.s3_shutdown_wakes_ok,
            interactive_p99_us: 600,
            total_invalid_probes_rejected: 0,
            base_identity_sha256: img_sha,
            peer_digest_lo: [0x40; 16],
        };
        rsealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
        let dec_r = rsealer.verify_receipt_noalloc(&rcpt).unwrap();
        let end = c0.append_status_json_into(&mut jbuf, pref.len()).unwrap();
        sink = sink
            .wrapping_add(u64::from(sl))
            .wrapping_add(u64::from(db))
            .wrapping_add(u64::from(cow_saved))
            .wrapping_add(u64::from(dec_sc.total_pages_captured))
            .wrapping_add(u64::from(dec_r.sleep_decisions_ok))
            .wrapping_add(end as u64);
    }
    let counts = tls_alloc_counts();
    assert_eq!(counts, (0, 0, 0), "Phase 40 steady-state must do 0 allocs");
    assert_eq!(&jbuf[..pref.len()], pref);
    assert!(black_box(sink) > 0);
}

#[test]
fn vtx_halted_sleep_start_pages_adversarial_1360_plus_probes() {
    let mut c0 = VtxHaltedApSleepGate::new();
    let mut c1 = VtxStartPagesPersistenceGate::new();
    let mut c2 = VtxDualPolicyResilienceGate::new();

    // Core 0: 80 * 6 = 480 adversarial probes
    for i in 1..=80u32 {
        assert_eq!(
            c0.audit_sleep_decision(HaltedSleepSample {
                sample_id: i,
                next_deadline_ms: None,
                pending_interrupt: false,
                chosen_sleep_ms: VTX_LEGACY_HALTED_SLEEP_MS,
                measured_idle_wake_hz: 12,
            }),
            Err(HaltedSleepError::Legacy16MsCeilingRegression)
        );
        assert_eq!(
            c0.audit_sleep_decision(HaltedSleepSample {
                sample_id: 200 + i,
                next_deadline_ms: Some(10),
                pending_interrupt: false,
                chosen_sleep_ms: VTX_HALTED_SLEEP_MS,
                measured_idle_wake_hz: 12,
            }),
            Err(HaltedSleepError::MissedEarlierDeadline)
        );
        assert_eq!(
            c0.audit_sleep_decision(HaltedSleepSample {
                sample_id: 400 + i,
                next_deadline_ms: None,
                pending_interrupt: false,
                chosen_sleep_ms: VTX_HALTED_SLEEP_MS,
                measured_idle_wake_hz: VTX_MAX_IDLE_WAKE_HZ + 37,
            }),
            Err(HaltedSleepError::IdleWakeHzBudgetExceeded)
        );
        assert_eq!(
            c0.audit_doorbell_trial(DoorbellTrialSample {
                trial_id: i,
                trial_window_ms: VTX_MISSED_WAKE_TRIAL_MS,
                injected_doorbells: 100,
                delivered_doorbells: 99,
                injected_lapic_timers: 50,
                delivered_lapic_timers: 50,
                max_wake_latency_us: 300,
                cancel_wake_honored: true,
            }),
            Err(HaltedSleepError::MissedDoorbellOrTimerWake)
        );
        assert_eq!(
            c0.audit_doorbell_trial(DoorbellTrialSample {
                trial_id: 200 + i,
                trial_window_ms: VTX_MISSED_WAKE_TRIAL_MS,
                injected_doorbells: 100,
                delivered_doorbells: 100,
                injected_lapic_timers: 50,
                delivered_lapic_timers: 49,
                max_wake_latency_us: 300,
                cancel_wake_honored: true,
            }),
            Err(HaltedSleepError::MissedDoorbellOrTimerWake)
        );
        assert_eq!(
            c0.audit_doorbell_trial(DoorbellTrialSample {
                trial_id: 400 + i,
                trial_window_ms: VTX_MISSED_WAKE_TRIAL_MS,
                injected_doorbells: 100,
                delivered_doorbells: 100,
                injected_lapic_timers: 50,
                delivered_lapic_timers: 50,
                max_wake_latency_us: VTX_MAX_WAKE_LATENCY_US + 500,
                cancel_wake_honored: true,
            }),
            Err(HaltedSleepError::WakeLatencyBudgetExceeded)
        );
    }

    // Core 1: 80 * 6 = 480 adversarial probes
    for _ in 0..80 {
        assert_eq!(
            c1.audit_capture(StartPagesCaptureAudit {
                trigger: StartPagesTrigger::GuiAfterFirstPicture1000ms,
                elapsed_ms: VTX_START_PAGES_GUI_TRIGGER_MS - 100,
                prev_page_count: 4_000,
                changed_page_count: 600,
                disk_write_performed: true,
                sidecar_aead_ok: true,
            }),
            Err(StartPagesGateError::TriggerTimingViolation)
        );
        assert_eq!(
            c1.audit_capture(StartPagesCaptureAudit {
                trigger: StartPagesTrigger::HeadlessAfterStart30000ms,
                elapsed_ms: VTX_START_PAGES_HEADLESS_TRIGGER_MS - 1_000,
                prev_page_count: 4_000,
                changed_page_count: 600,
                disk_write_performed: true,
                sidecar_aead_ok: true,
            }),
            Err(StartPagesGateError::TriggerTimingViolation)
        );
        assert_eq!(
            c1.audit_capture(StartPagesCaptureAudit {
                trigger: StartPagesTrigger::GuiAfterFirstPicture1000ms,
                elapsed_ms: 1_200,
                prev_page_count: 4_000,
                changed_page_count: 500,
                disk_write_performed: true,
                sidecar_aead_ok: true,
            }),
            Err(StartPagesGateError::RedundantRewriteViolation)
        );
        assert_eq!(
            c1.audit_capture(StartPagesCaptureAudit {
                trigger: StartPagesTrigger::GuiAfterFirstPicture1000ms,
                elapsed_ms: 1_200,
                prev_page_count: 4_000,
                changed_page_count: 501,
                disk_write_performed: false,
                sidecar_aead_ok: true,
            }),
            Err(StartPagesGateError::MissedRequiredRewriteViolation)
        );
        assert_eq!(
            c1.audit_first_start_cow(FirstStartCowAudit {
                cold_unassisted_cow_faults: 42_000,
                assisted_first_start_cow_faults: VTX_START_PAGES_MAX_FIRST_START_COW_FAULTS + 1_200,
                cold_lock_wait_us: 92_000,
                assisted_lock_wait_us: 7_000,
                leaked_guest_ram_bytes: 0,
            }),
            Err(StartPagesGateError::CowFaultBudgetExceeded)
        );
        assert_eq!(
            c1.audit_first_start_cow(FirstStartCowAudit {
                cold_unassisted_cow_faults: 42_000,
                assisted_first_start_cow_faults: 3_500,
                cold_lock_wait_us: 92_000,
                assisted_lock_wait_us: VTX_START_PAGES_MAX_LOCK_WAIT_US + 5_000,
                leaked_guest_ram_bytes: 0,
            }),
            Err(StartPagesGateError::LockWaitRegression)
        );
    }

    // Core 2: 80 * 5 = 400 adversarial probes
    for _ in 0..80 {
        assert_eq!(
            c2.audit_resilience(DualPolicyAudit {
                scenario: DualPolicyScenario::CorruptOrMissingSidecarFallback,
                launch_succeeded: false,
                used_stale_sidecar: false,
                storage_write_failed_closed: true,
                fell_back_to_cold_capture: false,
                s3_or_shutdown_wake_honored: true,
                leaked_pages_or_grants: 0,
            }),
            Err(DualPolicyError::LaunchBlockedBySidecarOrStorage)
        );
        assert_eq!(
            c2.audit_resilience(DualPolicyAudit {
                scenario: DualPolicyScenario::ReadOnlyOrFullStorageNoBlock,
                launch_succeeded: true,
                used_stale_sidecar: false,
                storage_write_failed_closed: false,
                fell_back_to_cold_capture: false,
                s3_or_shutdown_wake_honored: true,
                leaked_pages_or_grants: 0,
            }),
            Err(DualPolicyError::StorageErrorNotFailClosed)
        );
        assert_eq!(
            c2.audit_resilience(DualPolicyAudit {
                scenario: DualPolicyScenario::ImageReplacedSidecarInvalidated,
                launch_succeeded: true,
                used_stale_sidecar: true,
                storage_write_failed_closed: true,
                fell_back_to_cold_capture: false,
                s3_or_shutdown_wake_honored: true,
                leaked_pages_or_grants: 0,
            }),
            Err(DualPolicyError::StaleSidecarPoisoning)
        );
        assert_eq!(
            c2.audit_resilience(DualPolicyAudit {
                scenario: DualPolicyScenario::HaltedApS3ShutdownWakeHonored,
                launch_succeeded: true,
                used_stale_sidecar: false,
                storage_write_failed_closed: true,
                fell_back_to_cold_capture: false,
                s3_or_shutdown_wake_honored: false,
                leaked_pages_or_grants: 0,
            }),
            Err(DualPolicyError::HaltedApMaskedS3ShutdownWake)
        );
        assert_eq!(
            c2.audit_resilience(DualPolicyAudit {
                scenario: DualPolicyScenario::CorruptOrMissingSidecarFallback,
                launch_succeeded: true,
                used_stale_sidecar: false,
                storage_write_failed_closed: true,
                fell_back_to_cold_capture: true,
                s3_or_shutdown_wake_honored: true,
                leaked_pages_or_grants: 2,
            }),
            Err(DualPolicyError::LeakedPagesOrGrants)
        );
    }

    // Also verify zero-key & bad-magic/truncation sidecar + receipt rejections
    assert_eq!(
        VtxStartPagesSidecarSealer::new([0u8; 32]).err(),
        Some(StartPagesSidecarError::InvalidKey)
    );
    assert_eq!(
        CrnVtx40ReceiptSealer::new([0u8; 32]).err(),
        Some(Receipt40Error::InvalidKey)
    );
    let total =
        c0.invalid_probes_rejected + c1.invalid_probes_rejected + c2.invalid_probes_rejected;
    assert_eq!(total, 1_360);
    assert!(total >= 1_280);
}

#[test]
#[ignore = "paired release ABAB throughput benchmark; run with --release -- --ignored --test-threads=1 --nocapture"]
fn bench_vtx_halted_sleep_start_pages_gate_abab_throughput() {
    const CYCLES: u32 = 15_000;
    let board_key = test_key(0x44);
    let rkey = test_key(0x45);
    let img_sha = test_image_sha(0x77);
    let sc_payload =
        sample_sidecar_payload(img_sha, 19, StartPagesTrigger::GuiAfterFirstPicture1000ms);

    let run_zero_alloc = || -> (u64, u64, usize) {
        let mut c0 = VtxHaltedApSleepGate::new();
        let mut c1 = VtxStartPagesPersistenceGate::new();
        let mut c2 = VtxDualPolicyResilienceGate::new();
        let mut sc_sealer = VtxStartPagesSidecarSealer::new(board_key).unwrap();
        let mut rsealer = CrnVtx40ReceiptSealer::new(rkey).unwrap();
        let mut sc_buf = [0u8; VTX_START_PAGES_SIDECAR_BYTES];
        let mut rcpt = [0u8; CRNVTX40_RECEIPT_BYTES];
        let mut jbuf = [0u8; 512];

        reset_tls_alloc_counts();
        let t0 = Instant::now();
        let mut ck = 0xcbf2_9ce4_8422_2325u64;
        for i in 1..=CYCLES {
            let sl = c0
                .audit_sleep_decision(HaltedSleepSample {
                    sample_id: i,
                    next_deadline_ms: if (i & 1) == 0 { None } else { Some(25) },
                    pending_interrupt: false,
                    chosen_sleep_ms: if (i & 1) == 0 {
                        VTX_HALTED_SLEEP_MS
                    } else {
                        25
                    },
                    measured_idle_wake_hz: 12,
                })
                .unwrap();
            let _ = c1
                .audit_capture(StartPagesCaptureAudit {
                    trigger: StartPagesTrigger::GuiAfterFirstPicture1000ms,
                    elapsed_ms: 1_050,
                    prev_page_count: 4_000,
                    changed_page_count: 600,
                    disk_write_performed: true,
                    sidecar_aead_ok: true,
                })
                .unwrap();
            sc_sealer.seal_into(&sc_payload, &mut sc_buf).unwrap();
            let dec_sc = sc_sealer.verify_noalloc(&sc_buf, &img_sha, 19).unwrap();
            c2.audit_resilience(DualPolicyAudit {
                scenario: DualPolicyScenario::HaltedApS3ShutdownWakeHonored,
                launch_succeeded: true,
                used_stale_sidecar: false,
                storage_write_failed_closed: true,
                fell_back_to_cold_capture: false,
                s3_or_shutdown_wake_honored: true,
                leaked_pages_or_grants: 0,
            })
            .unwrap();
            let telem = CrnVtx40Telemetry {
                all_4_simultaneous: true,
                vtx_phase40_parity_ok: true,
                prefix_json_preserved_ok: true,
                zero_wake_and_ram_leaks: true,
                sleep_decisions_ok: c0.sleep_decisions_ok,
                doorbell_trials_ok: 0,
                max_idle_wake_hz: c0.max_idle_wake_hz,
                max_wake_latency_us: 300,
                start_pages_captures_ok: c1.gui_captures_ok,
                hysteresis_skips_ok: 0,
                max_first_start_cow_faults: 3_200,
                max_assisted_lock_wait_us: 6_400,
                resilience_cycles_ok: c2.s3_shutdown_wakes_ok,
                interactive_p99_us: 600,
                total_invalid_probes_rejected: 0,
                base_identity_sha256: img_sha,
                peer_digest_lo: [0x40; 16],
            };
            rsealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
            let dec_r = rsealer.verify_receipt_noalloc(&rcpt).unwrap();
            let jn = c0.write_status_json_into(&mut jbuf).unwrap();
            ck = (ck ^ u64::from(sl) ^ u64::from(dec_sc.total_pages_captured))
                .wrapping_mul(0x100_0000_01b3)
                ^ u64::from(dec_r.sleep_decisions_ok)
                ^ (jn as u64);
        }
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        let (allocs, _, _) = tls_alloc_counts();
        (elapsed_ns, black_box(ck), allocs)
    };

    let run_naive_alloc = || -> (u64, u64, usize) {
        let mut c0 = VtxHaltedApSleepGate::new();
        let mut c1 = VtxStartPagesPersistenceGate::new();
        let mut c2 = VtxDualPolicyResilienceGate::new();
        let mut sc_sealer = VtxStartPagesSidecarSealer::new(board_key).unwrap();
        let mut rsealer = CrnVtx40ReceiptSealer::new(rkey).unwrap();

        reset_tls_alloc_counts();
        let t0 = Instant::now();
        let mut ck = 0xcbf2_9ce4_8422_2325u64;
        for i in 1..=CYCLES {
            let sl = c0
                .audit_sleep_decision(HaltedSleepSample {
                    sample_id: i,
                    next_deadline_ms: if (i & 1) == 0 { None } else { Some(25) },
                    pending_interrupt: false,
                    chosen_sleep_ms: if (i & 1) == 0 {
                        VTX_HALTED_SLEEP_MS
                    } else {
                        25
                    },
                    measured_idle_wake_hz: 12,
                })
                .unwrap();
            let _ = c1
                .audit_capture(StartPagesCaptureAudit {
                    trigger: StartPagesTrigger::GuiAfterFirstPicture1000ms,
                    elapsed_ms: 1_050,
                    prev_page_count: 4_000,
                    changed_page_count: 600,
                    disk_write_performed: true,
                    sidecar_aead_ok: true,
                })
                .unwrap();
            let mut sc_vec = vec![0u8; VTX_START_PAGES_SIDECAR_BYTES];
            sc_sealer.seal_into(&sc_payload, &mut sc_vec).unwrap();
            let dec_sc =
                verify_start_pages_sidecar_cold_noalloc(&board_key, &sc_vec, &img_sha, 19).unwrap();
            c2.audit_resilience(DualPolicyAudit {
                scenario: DualPolicyScenario::HaltedApS3ShutdownWakeHonored,
                launch_succeeded: true,
                used_stale_sidecar: false,
                storage_write_failed_closed: true,
                fell_back_to_cold_capture: false,
                s3_or_shutdown_wake_honored: true,
                leaked_pages_or_grants: 0,
            })
            .unwrap();
            let telem = CrnVtx40Telemetry {
                all_4_simultaneous: true,
                vtx_phase40_parity_ok: true,
                prefix_json_preserved_ok: true,
                zero_wake_and_ram_leaks: true,
                sleep_decisions_ok: c0.sleep_decisions_ok,
                doorbell_trials_ok: 0,
                max_idle_wake_hz: c0.max_idle_wake_hz,
                max_wake_latency_us: 300,
                start_pages_captures_ok: c1.gui_captures_ok,
                hysteresis_skips_ok: 0,
                max_first_start_cow_faults: 3_200,
                max_assisted_lock_wait_us: 6_400,
                resilience_cycles_ok: c2.s3_shutdown_wakes_ok,
                interactive_p99_us: 600,
                total_invalid_probes_rejected: 0,
                base_identity_sha256: img_sha,
                peer_digest_lo: [0x40; 16],
            };
            let mut rcpt_vec = vec![0u8; CRNVTX40_RECEIPT_BYTES];
            rsealer.encode_receipt_into(&telem, &mut rcpt_vec).unwrap();
            let dec_r = verify_crnvtx40_receipt_noalloc(&rkey, &rcpt_vec).unwrap();
            let json_s = format!(
                "{{\"sleep_ok\":{},\"trials\":{},\"max_hz\":{},\"missed\":{}}}",
                c0.sleep_decisions_ok,
                c0.doorbell_trials_ok,
                c0.max_idle_wake_hz,
                c0.missed_doorbells
            );
            ck = (ck ^ u64::from(sl) ^ u64::from(dec_sc.total_pages_captured))
                .wrapping_mul(0x100_0000_01b3)
                ^ u64::from(dec_r.sleep_decisions_ok)
                ^ (json_s.len() as u64);
        }
        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        let (allocs, _, _) = tls_alloc_counts();
        (elapsed_ns, black_box(ck), allocs)
    };

    let (a1_ns, ck_a1, a1_allocs) = run_zero_alloc();
    let (b1_ns, ck_b1, b1_allocs) = run_naive_alloc();
    let (a2_ns, ck_a2, a2_allocs) = run_zero_alloc();
    let (b2_ns, ck_b2, b2_allocs) = run_naive_alloc();

    assert_eq!(ck_a1, ck_b1);
    assert_eq!(ck_a1, ck_a2);
    assert_eq!(ck_a1, ck_b2);
    assert_eq!((a1_allocs, a2_allocs), (0, 0));
    assert!(b1_allocs >= (CYCLES as usize) * 3 && b2_allocs >= (CYCLES as usize) * 3);

    let mean_a = (a1_ns + a2_ns) as f64 / (2.0 * f64::from(CYCLES));
    let mean_b = (b1_ns + b2_ns) as f64 / (2.0 * f64::from(CYCLES));
    let speedup = mean_b / mean_a;
    println!(
        "Phase 40 ABAB ({CYCLES} cycles x 8 ops [HaltedSleep+StartPages+SidecarAEAD+Resilience+CRNVTX40+JSON], checksum=0x{ck_a1:016x}): zero-alloc A=({a1_ns}ns/{a2_ns}ns, {mean_a:.1}ns/cycle, allocs={a1_allocs}/{a2_allocs}) vs naive-alloc B=({b1_ns}ns/{b2_ns}ns, {mean_b:.1}ns/cycle, allocs={b1_allocs}/{b2_allocs}), speedup={speedup:.2}x"
    );
}
