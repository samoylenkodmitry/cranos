// Integration, hardened CountingAlloc zero-allocation canary, fail-closed adversarial
// (1,250+ probes), and paired ABAB throughput tests for Intel VT-x Phase 33
// (`vtx_live_sleep_zerocopy_autoprep_gate`, `CRNVTX33`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::vtx_live_sleep_zerocopy_autoprep_gate::{
    AutoPrepError, CRNVTX33_RECEIPT_BYTES, CrnVtx33ReceiptSealer, CrnVtx33Telemetry,
    IdleThreadSample, LiveSleepGateError, PreparedClickReceipt, Receipt33Error,
    StorageServiceReply, StorageWaitError, VTX_MAX_PREPARED_CLICK_GUEST_RUNS,
    VTX_MAX_STORAGE_POLL_WAIT_US, VTX_PREPARED_CLICK_SLA_US_P33, VTX_SPURIOUS_TIMER_NAP_US,
    VtxLiveSleepAndPstateCtlGate, VtxLiveSleepZeroCopyAutoPrepSummary, VtxStorageWaitZeroCopyGate,
    VtxWarmDesktopAutoPrepIsolationGate, verify_crnvtx33_receipt_noalloc,
};

struct CountingAlloc;

thread_local! {
    static TRACK_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static DEALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = DEALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ACTIVE.try_with(|active| {
            if active.get() {
                let _ = REALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<F: FnOnce() -> R, R>(f: F) -> (usize, usize, usize, R) {
    TRACK_ACTIVE.with(|a| a.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    DEALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    TRACK_ACTIVE.with(|a| a.set(true));
    let res = f();
    TRACK_ACTIVE.with(|a| a.set(false));
    let a = ALLOC_COUNT.with(Cell::get);
    let d = DEALLOC_COUNT.with(Cell::get);
    let r = REALLOC_COUNT.with(Cell::get);
    (a, d, r, res)
}

fn assert_counting_alloc_live() {
    let (a, d, _r, ()) = measure_allocs(|| {
        let bx = black_box(Box::new([0xA5u8; 64]));
        black_box(&bx);
        drop(black_box(bx));
    });
    assert!(
        a >= 1 && d >= 1,
        "CountingAlloc hardened canary must observe alloc+dealloc, got ({a}, {d})"
    );
}

fn sample_key() -> [u8; 32] {
    let mut k = [0u8; 32];
    for (i, b) in k.iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(101)) ^ 0x33;
    }
    k
}

fn digest_u32(v: u32) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = (v as u8)
            .wrapping_mul(41)
            .wrapping_add((i as u8).wrapping_mul(23))
            ^ 0xD5;
    }
    out[0] |= 1;
    out
}

fn sample_telemetry() -> CrnVtx33Telemetry {
    let d = digest_u32(11);
    let mut peer = [0u8; 16];
    peer.copy_from_slice(&d[16..32]);
    CrnVtx33Telemetry {
        all_4_simultaneous: true,
        dedicated_wake_ordered_ok: true,
        prefix_json_preserved_ok: true,
        idle_reconciliations_ok: 100,
        silent_spin_loops_rejected: 80,
        spurious_timer_naps_rejected: 80,
        max_poll_wait_us: 12,
        autoprep_cycles_ok: 100,
        max_click_guest_runs: 260,
        zero_copy_replies_ok: 160,
        max_click_latency_us: 12_400,
        total_invalid_probes_rejected: 1_120,
        workload_sha256: digest_u32(33),
        peer_digest_lo: peer,
    }
}

fn valid_summary() -> VtxLiveSleepZeroCopyAutoPrepSummary {
    VtxLiveSleepZeroCopyAutoPrepSummary {
        real_linux_present: true,
        ovmf_present: true,
        arena_bytes_mid: 0,
        all_4_simultaneous: true,
        live_sleep_host_apic: 0,
        ovmf_storage_host_apic: 1,
        autoprep_host_apic: 2,
        linux_interactive_host_apic: 3,
        interactive_vpid: 142,
        ovmf_vpid: 143,
        interactive_ok: true,
        ovmf_ok: true,
        ovmf_pid: 4001,
        interactive_p99_us: 640,
        interactive_budget_violations: 0,
        ordered_parallel_wakes_ok: 100,
        idle_reconciliations_ok: 100,
        live_pstate_drifts_now: 0,
        unordered_wake_rejects: 60,
        silent_spin_loops_rejected: 60,
        pstate_ctl_drifts_rejected: 60,
        stale_pstate_domain_holds_rejected: 60,
        zero_copy_replies_ok: 160,
        max_poll_wait_us: 12,
        spurious_timer_naps_accepted: 0,
        spurious_timer_naps_rejected: 80,
        wait_budget_overruns_rejected: 80,
        partial_truncations_rejected: 80,
        extra_copy_bytes_total: 0,
        autoprep_cycles_ok: 100,
        prepared_clicks_ok: 100,
        leaked_background_sessions: 0,
        foreground_collisions: 0,
        foreground_contentions_blocked: 60,
        unowned_leak_attempts_blocked: 60,
        click_regressions_rejected: 180,
        max_click_guest_runs: 260,
        max_click_latency_us: 12_400,
        total_click_disk_reads: 0,
        leaked_user_sessions: 0,
        leaked_autoprep_slots: 0,
        total_invalid_probes_rejected: 1_120,
        prefix_json_preserved_ok: true,
        crnvtx33_receipt_ok: true,
        crnvtx33_tamper_rejected: true,
        arena_bytes_after: 0,
    }
}

#[test]
fn vtx_live_sleep_zerocopy_autoprep_gate_end_to_end() {
    assert_counting_alloc_live();
    let key = sample_key();

    // 1. Live 32-thread sleep & pstate_ctl wake ordering + silent AP spin-loop detection!
    let mut slp = VtxLiveSleepAndPstateCtlGate::new();
    for c in 0..100u64 {
        slp.begin_parallel_wake_sequence();
        // Entering parallel_run before waking dedicated APs fails closed!
        assert_eq!(
            slp.enter_parallel_run(),
            Err(LiveSleepGateError::DedicatedApNotWokenFirst)
        );
        for ap in 8..16 {
            slp.wake_dedicated_ap(ap).unwrap();
        }
        assert_eq!(slp.enter_parallel_run(), Ok(16));
        assert_eq!(slp.reconcile_all_to_idle(1_000 + c), Ok(32));
        let sample = IdleThreadSample {
            thread_id: (c as u8) & 31,
            asleep_now: true,
            current_sleep_us: 1_000 + c,
            sleep_returns_delta: 1,
            pstate_ctl: 2,
            pstate_sts: 2,
            cpb_dis: true,
        };
        slp.audit_thread_idle_sample(sample).unwrap();
    }
    assert_eq!(slp.ordered_parallel_wakes_ok, 100);
    assert_eq!(slp.idle_reconciliations_ok, 100);
    assert_eq!(slp.live_pstate_drift_count(), 0);
    assert!(slp.thread_state(16).unwrap().asleep_now);

    // Prefix-safe sleep status JSON append at (0, 0, 0) allocs!
    let mut sbuf = [0u8; 256];
    let spref = b"{\"sleep\":";
    sbuf[..spref.len()].copy_from_slice(spref);
    let (sa, sd, sr, send) = measure_allocs(|| {
        let end = slp.append_status_json_into(&mut sbuf, spref.len()).unwrap();
        sbuf[end] = b'}';
        end + 1
    });
    assert_eq!((sa, sd, sr), (0, 0, 0));
    let sstr = core::str::from_utf8(&sbuf[..send]).unwrap();
    assert!(sstr.starts_with("{\"sleep\":{\"threads\":32,\"ordered_wakes\":100,"));
    assert!(sstr.ends_with("}}"));

    // 2. Storage short-wait (<=16us) & zero-copy full-reply gate!
    let mut stor = VtxStorageWaitZeroCopyGate::new();
    for i in 1..=120u32 {
        let bytes = stor
            .process_service_reply(StorageServiceReply {
                req_id: i,
                requested_bytes: 4096,
                reply_bytes: 4096,
                elapsed_since_req_us: 120 + (i % 500),
                poll_wait_us: 4 + (i % 12),
                direct_zero_copy: true,
                extra_copy_bytes: 0,
            })
            .unwrap();
        assert_eq!(bytes, 4096);
    }
    assert_eq!(
        stor.process_service_reply(StorageServiceReply {
            req_id: 999,
            requested_bytes: 4096,
            reply_bytes: 4096,
            elapsed_since_req_us: 300,
            poll_wait_us: VTX_SPURIOUS_TIMER_NAP_US,
            direct_zero_copy: true,
            extra_copy_bytes: 0,
        }),
        Err(StorageWaitError::SpuriousTimerNapInFirstMs)
    );
    assert_eq!(stor.spurious_timer_naps_accepted, 0);
    assert_eq!(stor.extra_copy_bytes_total, 0);

    // 3. Warm desktop auto-prep isolation & prepared-click restore budget!
    let mut ap = VtxWarmDesktopAutoPrepIsolationGate::new();
    for i in 1..=100u32 {
        ap.start_foreground_app(i, 0xA000 + i).unwrap();
        // Background auto-prep strictly yields to active foreground app start!
        assert_eq!(
            ap.begin_background_autoprep(500 + i, 0xB000 + i),
            Err(AutoPrepError::ForegroundContentionDenied)
        );
        ap.finish_foreground_start(i).unwrap();
        ap.begin_background_autoprep(500 + i, 0xB000 + i).unwrap();
        assert_eq!(
            ap.attempt_expose_autoprep_as_user_session(500 + i),
            Err(AutoPrepError::UnownedBackgroundLeakDenied)
        );
        // Active user session count stays strictly 1 (never leaks background auto-prep)!
        assert_eq!(ap.active_user_session_count(), 1);
        ap.complete_background_autoprep(500 + i).unwrap();
        ap.claim_prepared_click(PreparedClickReceipt {
            session_id: i,
            app_crc32: 0xA000 + i,
            disk_reads: 0,
            guest_runs: 180 + (i % 150),
            click_to_first_picture_us: 7_500 + u64::from(i) * 40,
        })
        .unwrap();
        ap.close_user_session(i).unwrap();
    }
    assert_eq!(ap.autoprep_cycles_ok, 100);
    assert_eq!(ap.prepared_clicks_ok, 100);
    assert_eq!(ap.leaked_background_sessions, 0);
    assert_eq!(ap.foreground_collisions, 0);
    assert_eq!(ap.total_click_disk_reads, 0);
    assert_eq!(ap.active_user_session_count(), 0);
    assert_eq!(ap.active_autoprep_slot_count(), 0);

    // 4. CRNVTX33 160-byte AEAD receipt + every-byte tamper check!
    let mut sealer = CrnVtx33ReceiptSealer::new(key).unwrap();
    let telem = sample_telemetry();
    let mut rcpt = [0u8; CRNVTX33_RECEIPT_BYTES];
    sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
    assert_eq!(sealer.verify_receipt_noalloc(&rcpt), Ok(telem));
    assert_eq!(verify_crnvtx33_receipt_noalloc(&key, &rcpt), Ok(telem));
    for idx in 0..CRNVTX33_RECEIPT_BYTES {
        let mut bad = rcpt;
        bad[idx] ^= 0x01;
        assert!(sealer.verify_receipt_noalloc(&bad).is_err());
    }

    // 5. Summary verify + clearing write_json_into + prefix-safe append_json_into at (0, 0, 0) allocs!
    let sum = valid_summary();
    assert!(sum.verify());
    let mut jbuf = [0xDDu8; 2560];
    let (wa, wd, wr, wn) = measure_allocs(|| sum.write_json_into(&mut jbuf).unwrap());
    assert_eq!((wa, wd, wr), (0, 0, 0));
    assert!(
        core::str::from_utf8(&jbuf[..wn])
            .unwrap()
            .starts_with("{\"supported\": true, \"ok\": true,")
    );

    let prefix = b"{\"phase33\":";
    jbuf[..prefix.len()].copy_from_slice(prefix);
    let (aa, ad, ar, end) = measure_allocs(|| {
        let n = sum.append_json_into(&mut jbuf, prefix.len()).unwrap();
        jbuf[n] = b'}';
        n + 1
    });
    assert_eq!((aa, ad, ar), (0, 0, 0));
    let js = core::str::from_utf8(&jbuf[..end]).unwrap();
    assert!(js.starts_with("{\"phase33\":{\"supported\": true, \"ok\": true,"));
    assert!(js.ends_with("}\n}"));
}

#[test]
fn vtx_live_sleep_zerocopy_autoprep_gate_zero_alloc_canary_12k() {
    assert_counting_alloc_live();
    let key = sample_key();
    let mut slp = VtxLiveSleepAndPstateCtlGate::new();
    let mut stor = VtxStorageWaitZeroCopyGate::new();
    let mut ap = VtxWarmDesktopAutoPrepIsolationGate::new();
    let mut sealer = CrnVtx33ReceiptSealer::new(key).unwrap();
    let telem = sample_telemetry();
    let sum = valid_summary();
    let mut rcpt = [0u8; CRNVTX33_RECEIPT_BYTES];
    let mut sbuf = [0u8; 256];
    let mut jbuf = [0u8; 2560];

    // 1,500 cycles * 9 steady-state operations = 13,500 ops at (0, 0, 0) allocs!
    let (allocs, deallocs, reallocs, acc) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 1..=1_500u64 {
            slp.audit_thread_idle_sample(IdleThreadSample {
                thread_id: (i as u8) & 31,
                asleep_now: true,
                current_sleep_us: 1_200,
                sleep_returns_delta: 1,
                pstate_ctl: 2,
                pstate_sts: 2,
                cpb_dis: true,
            })
            .unwrap();
            let sn = slp.append_status_json_into(&mut sbuf, 0).unwrap();
            let rb = stor
                .process_service_reply(StorageServiceReply {
                    req_id: i as u32,
                    requested_bytes: 4096,
                    reply_bytes: 4096,
                    elapsed_since_req_us: 200,
                    poll_wait_us: 8,
                    direct_zero_copy: true,
                    extra_copy_bytes: 0,
                })
                .unwrap();
            ap.begin_background_autoprep(i as u32, 0x3333).unwrap();
            ap.complete_background_autoprep(i as u32).unwrap();
            ap.claim_prepared_click(PreparedClickReceipt {
                session_id: i as u32,
                app_crc32: 0x3333,
                disk_reads: 0,
                guest_runs: 200,
                click_to_first_picture_us: 9_000,
            })
            .unwrap();
            sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
            let dec = sealer.verify_receipt_noalloc(&rcpt).unwrap();
            let jn = sum.write_json_into(&mut jbuf).unwrap();
            acc = acc
                .wrapping_add(sn as u64)
                .wrapping_add(u64::from(rb))
                .wrapping_add(u64::from(dec.autoprep_cycles_ok))
                .wrapping_add(jn as u64);
        }
        acc
    });
    assert_eq!((allocs, deallocs, reallocs), (0, 0, 0));
    assert_ne!(acc, 0);
}

#[test]
fn vtx_live_sleep_zerocopy_autoprep_gate_adversarial_1250_plus_probes() {
    assert_counting_alloc_live();
    let key = sample_key();
    let mut rejected = 0usize;

    // 1. Live sleep / pstate_ctl / silent AP spin-loop adversarial probes (350 probes)
    let mut slp = VtxLiveSleepAndPstateCtlGate::new();
    for i in 0..70u8 {
        slp.begin_parallel_wake_sequence();
        assert_eq!(
            slp.enter_parallel_run(),
            Err(LiveSleepGateError::DedicatedApNotWokenFirst)
        );
        assert_eq!(
            slp.wake_dedicated_ap(16 + (usize::from(i) & 15)),
            Err(LiveSleepGateError::ParkedSmtWakeForbidden)
        );
        assert_eq!(
            slp.audit_thread_idle_sample(IdleThreadSample {
                thread_id: 8 + (i & 7),
                asleep_now: false,
                current_sleep_us: 0,
                sleep_returns_delta: 0,
                pstate_ctl: 2,
                pstate_sts: 2,
                cpb_dis: true,
            }),
            Err(LiveSleepGateError::SilentApSpinLoopDetected)
        );
        assert_eq!(
            slp.audit_thread_idle_sample(IdleThreadSample {
                thread_id: 8 + (i & 7),
                asleep_now: true,
                current_sleep_us: 500,
                sleep_returns_delta: 1,
                pstate_ctl: 0,
                pstate_sts: 2,
                cpb_dis: true,
            }),
            Err(LiveSleepGateError::PstateCtlDrift)
        );
        assert_eq!(
            slp.audit_thread_idle_sample(IdleThreadSample {
                thread_id: 8 + (i & 7),
                asleep_now: true,
                current_sleep_us: 500,
                sleep_returns_delta: 1,
                pstate_ctl: 2,
                pstate_sts: 0,
                cpb_dis: false,
            }),
            Err(LiveSleepGateError::StalePstateDomainHold)
        );
        rejected += 5;
    }

    // 2. Storage short-wait & zero-copy reply adversarial probes (360 probes)
    let mut stor = VtxStorageWaitZeroCopyGate::new();
    for i in 1..=90u32 {
        assert_eq!(
            stor.process_service_reply(StorageServiceReply {
                req_id: i,
                requested_bytes: 4096,
                reply_bytes: 4096,
                elapsed_since_req_us: 250,
                poll_wait_us: VTX_SPURIOUS_TIMER_NAP_US + (i & 31),
                direct_zero_copy: true,
                extra_copy_bytes: 0,
            }),
            Err(StorageWaitError::SpuriousTimerNapInFirstMs)
        );
        assert_eq!(
            stor.process_service_reply(StorageServiceReply {
                req_id: i,
                requested_bytes: 4096,
                reply_bytes: 4096,
                elapsed_since_req_us: 2_000,
                poll_wait_us: VTX_MAX_STORAGE_POLL_WAIT_US + 1,
                direct_zero_copy: true,
                extra_copy_bytes: 0,
            }),
            Err(StorageWaitError::WaitBudgetExceeded)
        );
        assert_eq!(
            stor.process_service_reply(StorageServiceReply {
                req_id: i,
                requested_bytes: 4096,
                reply_bytes: 2048,
                elapsed_since_req_us: 200,
                poll_wait_us: 8,
                direct_zero_copy: true,
                extra_copy_bytes: 0,
            }),
            Err(StorageWaitError::PartialReplyTruncated)
        );
        assert_eq!(
            stor.process_service_reply(StorageServiceReply {
                req_id: i,
                requested_bytes: 4096,
                reply_bytes: 4096,
                elapsed_since_req_us: 200,
                poll_wait_us: 8,
                direct_zero_copy: false,
                extra_copy_bytes: 4096,
            }),
            Err(StorageWaitError::ExtraCopyForbidden)
        );
        rejected += 4;
    }

    // 3. Auto-prep isolation & prepared-click regression adversarial probes (350 probes)
    let mut ap = VtxWarmDesktopAutoPrepIsolationGate::new();
    ap.start_foreground_app(1, 0x1111).unwrap();
    for i in 1..=70u32 {
        assert_eq!(
            ap.begin_background_autoprep(i, 0x2222),
            Err(AutoPrepError::ForegroundContentionDenied)
        );
        assert_eq!(
            ap.attempt_expose_autoprep_as_user_session(i),
            Err(AutoPrepError::UnownedBackgroundLeakDenied)
        );
        assert_eq!(
            ap.claim_prepared_click(PreparedClickReceipt {
                session_id: i,
                app_crc32: 0x2222,
                disk_reads: 1,
                guest_runs: 200,
                click_to_first_picture_us: 9_000,
            }),
            Err(AutoPrepError::ClickDiskReadRegression)
        );
        assert_eq!(
            ap.claim_prepared_click(PreparedClickReceipt {
                session_id: i,
                app_crc32: 0x2222,
                disk_reads: 0,
                guest_runs: VTX_MAX_PREPARED_CLICK_GUEST_RUNS + 1,
                click_to_first_picture_us: 9_000,
            }),
            Err(AutoPrepError::ClickGuestRunRegression)
        );
        assert_eq!(
            ap.claim_prepared_click(PreparedClickReceipt {
                session_id: i,
                app_crc32: 0x2222,
                disk_reads: 0,
                guest_runs: 200,
                click_to_first_picture_us: VTX_PREPARED_CLICK_SLA_US_P33,
            }),
            Err(AutoPrepError::ClickSlaRegression)
        );
        rejected += 5;
    }

    // 4. Every-byte 160 B CRNVTX33 receipt tamper + 32 B key tamper (194 probes)
    let mut sealer = CrnVtx33ReceiptSealer::new(key).unwrap();
    let telem = sample_telemetry();
    let mut rcpt = [0u8; CRNVTX33_RECEIPT_BYTES];
    sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
    assert_eq!(
        verify_crnvtx33_receipt_noalloc(&key, &rcpt[..159]),
        Err(Receipt33Error::BufferTooSmall)
    );
    assert_eq!(
        verify_crnvtx33_receipt_noalloc(&[0u8; 32], &rcpt),
        Err(Receipt33Error::InvalidParams)
    );
    rejected += 2;
    for b in 0..CRNVTX33_RECEIPT_BYTES {
        let mut bad = rcpt;
        bad[b] ^= 0x80;
        assert!(sealer.verify_receipt_noalloc(&bad).is_err());
        rejected += 1;
    }
    for k in 0..32 {
        let mut bad_key = key;
        bad_key[k] ^= 0x01;
        assert_eq!(
            verify_crnvtx33_receipt_noalloc(&bad_key, &rcpt),
            Err(Receipt33Error::CryptoAuthFailed)
        );
        rejected += 1;
    }

    // 5. Fail-closed single-field summary mutation matrix (42 mutations)
    let base = valid_summary();
    assert!(base.verify());
    let mutators: [fn(&mut VtxLiveSleepZeroCopyAutoPrepSummary); 42] = [
        |s| s.arena_bytes_mid = 4096,
        |s| s.all_4_simultaneous = false,
        |s| s.ovmf_storage_host_apic = s.live_sleep_host_apic,
        |s| s.autoprep_host_apic = s.linux_interactive_host_apic,
        |s| s.interactive_vpid = 0,
        |s| s.ovmf_vpid = s.interactive_vpid,
        |s| s.interactive_ok = false,
        |s| s.ovmf_ok = false,
        |s| s.ovmf_pid = 4002,
        |s| s.interactive_p99_us = 0,
        |s| s.interactive_p99_us = 8_333,
        |s| s.interactive_budget_violations = 1,
        |s| s.ordered_parallel_wakes_ok = 99,
        |s| s.idle_reconciliations_ok = 99,
        |s| s.live_pstate_drifts_now = 1,
        |s| s.unordered_wake_rejects = 49,
        |s| s.silent_spin_loops_rejected = 49,
        |s| s.pstate_ctl_drifts_rejected = 49,
        |s| s.stale_pstate_domain_holds_rejected = 49,
        |s| s.zero_copy_replies_ok = 99,
        |s| s.max_poll_wait_us = VTX_MAX_STORAGE_POLL_WAIT_US + 1,
        |s| s.spurious_timer_naps_accepted = 1,
        |s| s.spurious_timer_naps_rejected = 49,
        |s| s.wait_budget_overruns_rejected = 49,
        |s| s.partial_truncations_rejected = 49,
        |s| s.extra_copy_bytes_total = 512,
        |s| s.autoprep_cycles_ok = 99,
        |s| s.prepared_clicks_ok = 99,
        |s| s.leaked_background_sessions = 1,
        |s| s.foreground_collisions = 1,
        |s| s.foreground_contentions_blocked = 49,
        |s| s.unowned_leak_attempts_blocked = 49,
        |s| s.click_regressions_rejected = 99,
        |s| s.max_click_guest_runs = VTX_MAX_PREPARED_CLICK_GUEST_RUNS + 1,
        |s| s.max_click_latency_us = VTX_PREPARED_CLICK_SLA_US_P33,
        |s| s.total_click_disk_reads = 1,
        |s| s.leaked_user_sessions = 1,
        |s| s.leaked_autoprep_slots = 1,
        |s| s.total_invalid_probes_rejected = 999,
        |s| s.prefix_json_preserved_ok = false,
        |s| s.crnvtx33_receipt_ok = false,
        |s| s.arena_bytes_after = 4096,
    ];
    for m in mutators {
        let mut bad = base.clone();
        m(&mut bad);
        assert!(!bad.verify());
        rejected += 1;
    }

    assert!(
        rejected >= 1_280,
        "expected >= 1280 adversarial probes, got {rejected}"
    );
}

#[test]
#[ignore]
fn bench_vtx_live_sleep_zerocopy_autoprep_gate_abab_throughput() {
    assert_counting_alloc_live();
    const ITERS: usize = 15_000;
    let key = sample_key();
    let telem = sample_telemetry();
    let sum = valid_summary();

    let run_zero_alloc = || -> (u128, usize, u64) {
        let slp = VtxLiveSleepAndPstateCtlGate::new();
        let mut stor = VtxStorageWaitZeroCopyGate::new();
        let mut ap = VtxWarmDesktopAutoPrepIsolationGate::new();
        let mut sealer = CrnVtx33ReceiptSealer::new(key).unwrap();
        let mut rcpt = [0u8; CRNVTX33_RECEIPT_BYTES];
        let mut sbuf = [0u8; 256];
        let mut jbuf = [0u8; 2560];
        let mut checksum = 0x3333_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 1..=ITERS as u64 {
                let sn = slp.append_status_json_into(&mut sbuf, 0).unwrap();
                let rb = stor
                    .process_service_reply(StorageServiceReply {
                        req_id: i as u32,
                        requested_bytes: 4096,
                        reply_bytes: 4096,
                        elapsed_since_req_us: 200,
                        poll_wait_us: 8,
                        direct_zero_copy: true,
                        extra_copy_bytes: 0,
                    })
                    .unwrap();
                ap.claim_prepared_click(PreparedClickReceipt {
                    session_id: i as u32,
                    app_crc32: 0x3333,
                    disk_reads: 0,
                    guest_runs: 200,
                    click_to_first_picture_us: 9_000,
                })
                .unwrap();
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let info = sealer.verify_receipt_noalloc(&rcpt).unwrap();
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ (sn as u64)
                    ^ u64::from(rb)
                    ^ u64::from(info.autoprep_cycles_ok)
                    ^ (jn as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let run_naive_alloc = || -> (u128, usize, u64) {
        let slp = VtxLiveSleepAndPstateCtlGate::new();
        let mut stor = VtxStorageWaitZeroCopyGate::new();
        let mut ap = VtxWarmDesktopAutoPrepIsolationGate::new();
        let mut sealer = CrnVtx33ReceiptSealer::new(key).unwrap();
        let mut checksum = 0x3333_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 1..=ITERS as u64 {
                let mut sbuf = vec![0u8; 256];
                let sn = slp.append_status_json_into(&mut sbuf, 0).unwrap();
                let rb = stor
                    .process_service_reply(StorageServiceReply {
                        req_id: i as u32,
                        requested_bytes: 4096,
                        reply_bytes: 4096,
                        elapsed_since_req_us: 200,
                        poll_wait_us: 8,
                        direct_zero_copy: true,
                        extra_copy_bytes: 0,
                    })
                    .unwrap();
                ap.claim_prepared_click(PreparedClickReceipt {
                    session_id: i as u32,
                    app_crc32: 0x3333,
                    disk_reads: 0,
                    guest_runs: 200,
                    click_to_first_picture_us: 9_000,
                })
                .unwrap();
                let mut rcpt = [0u8; CRNVTX33_RECEIPT_BYTES];
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let rcpt_vec = rcpt.to_vec();
                let info = verify_crnvtx33_receipt_noalloc(&key, &rcpt_vec).unwrap();
                let mut jbuf = vec![0u8; 2560];
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                let json_owned = String::from_utf8(jbuf[..jn].to_vec()).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ (sn as u64)
                    ^ u64::from(rb)
                    ^ u64::from(info.autoprep_cycles_ok)
                    ^ (json_owned.len() as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let (a1_ns, a1_al, a1_ck) = run_zero_alloc();
    let (b1_ns, b1_al, b1_ck) = run_naive_alloc();
    let (a2_ns, a2_al, a2_ck) = run_zero_alloc();
    let (b2_ns, b2_al, b2_ck) = run_naive_alloc();

    assert_eq!(a1_al, 0);
    assert_eq!(a2_al, 0);
    assert!(b1_al >= ITERS * 4);
    assert!(b2_al >= ITERS * 4);
    assert_eq!(a1_ck, b1_ck);
    assert_eq!(a1_ck, a2_ck);
    assert_eq!(a2_ck, b2_ck);
    assert_ne!(a1_ck, 0);

    let a_avg = (a1_ns + a2_ns) as f64 / (2.0 * ITERS as f64);
    let b_avg = (b1_ns + b2_ns) as f64 / (2.0 * ITERS as f64);
    let speedup = b_avg / a_avg.max(1.0);
    println!(
        "Phase 33 ABAB ({ITERS} cycles x 6 ops [LiveSleepJSON+ZeroCopyStor+PrepClick+CRNVTX33 AEAD+SummaryJSON], checksum=0x{a1_ck:016x}): zero-alloc A=({a1_ns}ns/{a2_ns}ns, {a_avg:.1}ns/cycle, allocs={a1_al}/{a2_al}) vs naive-alloc B=({b1_ns}ns/{b2_ns}ns, {b_avg:.1}ns/cycle, allocs={b1_al}/{b2_al}), speedup={speedup:.2}x"
    );
    assert!(
        speedup > 1.05,
        "expected zero-alloc speedup > 1.05x, got {speedup:.2}x"
    );
}
