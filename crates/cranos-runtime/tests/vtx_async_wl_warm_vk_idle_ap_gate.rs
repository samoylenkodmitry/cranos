// Integration, hardened CountingAlloc zero-allocation canary, fail-closed adversarial
// (1,280+ probes), and paired ABAB throughput tests for Intel VT-x Phase 38
// (`vtx_async_wl_warm_vk_idle_ap_gate`, `CRNVTX38`).

#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::vtx_async_wl_warm_vk_idle_ap_gate::{
    AsyncWlError, AsyncWlSessionSpec, CRNVTX38_RECEIPT_BYTES, CardBgInitState,
    CrnVtx38ReceiptSealer, CrnVtx38Telemetry, GpuFormatQuerySpec, LastClientCloseEvent,
    RcuIdleApAudit, RcuIdleApError, Receipt38Error, VTX_COLD_CARD_BG_INIT_MIN_MS,
    VTX_MAX_FIRST_READ_US, VTX_MAX_RCU_MOUNT_WAIT_US, VTX_MAX_STANDBY_RSS_KIB,
    VTX_MAX_WARM_VK_INSTANCE_US, VTX_MAX_WL_SOCKET_OPEN_US, VTX_MIN_COLD_VK_INSTANCE_US,
    VTX_P38_INTERACTIVE_P99_BUDGET_US, VTX_POST_WORKLOAD_IDLE_PSTATE_P2, VtxAsyncWlSocketGate,
    VtxAsyncWlWarmVkIdleApSummary, VtxRcuCmdlinePostWorkloadApGate, VtxStartWaitSummary,
    VtxWarmVkStandbyGate, WarmVkInstanceSample, WarmVkStandbyError,
    verify_crnvtx38_receipt_noalloc,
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

#[expect(unsafe_code)]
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
        *b = ((i as u8).wrapping_mul(137)) ^ 0x38;
    }
    k
}

fn digest_u32(v: u32) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = (v as u8)
            .wrapping_mul(59)
            .wrapping_add((i as u8).wrapping_mul(41))
            ^ 0xB8;
    }
    out[0] |= 1;
    out
}

fn sample_telemetry() -> CrnVtx38Telemetry {
    let d = digest_u32(31);
    let mut peer = [0u8; 16];
    peer.copy_from_slice(&d[16..32]);
    CrnVtx38Telemetry {
        all_4_simultaneous: true,
        vtx_start_wait_parity_ok: true,
        prefix_json_preserved_ok: true,
        zero_rest_leaks_verified: true,
        async_sessions_opened_ok: 160,
        max_wl_socket_open_us: 1_250,
        warm_vk_instances_ok: 160,
        max_warm_vk_instance_us: 9_600,
        max_standby_rss_kib: 18_432,
        post_workload_ap_audits_ok: 200,
        auto_recaptures_ok: 100,
        max_first_read_us: 7_200,
        max_rcu_mount_wait_us: 5_400,
        interactive_p99_us: 710,
        total_invalid_probes_rejected: 1_280,
        base_identity_sha256: d,
        peer_digest_lo: peer,
    }
}

fn valid_summary() -> VtxAsyncWlWarmVkIdleApSummary {
    VtxAsyncWlWarmVkIdleApSummary {
        real_linux_present: true,
        ovmf_present: true,
        vtx_start_wait_parity_ok: true,
        arena_bytes_mid: 0,
        all_4_simultaneous: true,
        async_wl_host_apic: 0,
        ovmf_warm_vk_host_apic: 1,
        rcu_idle_ap_host_apic: 2,
        linux_interactive_host_apic: 3,
        interactive_vpid: 191,
        ovmf_vpid: 192,
        interactive_ok: true,
        ovmf_ok: true,
        ovmf_pid: 4001,
        interactive_p99_us: 690,
        interactive_budget_violations: 0,
        async_sessions_opened_ok: 160,
        shm_fast_paints_ok: 160,
        gpu_queries_synchronized_ok: 160,
        failed_card_exit1_ok: 60,
        max_wl_socket_open_us: 1_350,
        shm_blocked_rejects: 80,
        premature_gpu_format_rejects: 160,
        leaked_socket_or_thread_rejects: 80,
        leaked_async_sockets: 0,
        warm_vk_instances_ok: 160,
        last_client_teardowns_ok: 100,
        max_warm_vk_instance_us: 11_200,
        min_cold_vk_instance_us: 165_000,
        max_standby_rss_kib: 21_504,
        standby_procs_at_rest: 0,
        warm_cold_regression_rejects: 160,
        standby_rss_overrun_rejects: 80,
        leaked_standby_proc_rejects: 80,
        post_workload_ap_audits_ok: 200,
        auto_recaptures_ok: 100,
        max_first_read_us: 8_100,
        max_rcu_mount_wait_us: 5_900,
        awake_idle_aps_after_exit: 0,
        pstate_ctl_mismatch_count: 0,
        stale_cmdline_reuse_rejects: 80,
        awake_ap_rejects: 160,
        p0_stuck_rejects: 160,
        total_invalid_probes_rejected: 1_280,
        prefix_json_preserved_ok: true,
        crnvtx38_receipt_ok: true,
        crnvtx38_tamper_rejected: true,
        arena_bytes_after: 0,
    }
}

#[test]
fn vtx_async_wl_warm_vk_idle_ap_end_to_end() {
    assert_counting_alloc_live();

    // Part A: Intel vtx.rs VtxStartWaitSummary attribution & prefix-safe JSON
    let sw = VtxStartWaitSummary {
        first_read_us: 6_400,
        rcu_mount_wait_us: 4_800,
        vk_instance_wait_us: 8_900,
        vk_device_wait_us: 48_000,
        wl_socket_open_us: 850,
        warm_vk_standby_active: true,
        awake_idle_aps_after_exit: 0,
        pstate_ctl_mismatch_count: 0,
    };
    assert!(sw.is_within_budgets());
    let mut swbuf = [0u8; 320];
    let swpref = b"{\"start_wait\":";
    swbuf[..swpref.len()].copy_from_slice(swpref);
    let swend = sw.append_json_into(&mut swbuf, swpref.len()).unwrap();
    swbuf[swend] = b'}';
    let swstr = core::str::from_utf8(&swbuf[..=swend]).unwrap();
    assert!(swstr.starts_with("{\"start_wait\":{\"first_read_us\":6400,"));
    assert!(swstr.ends_with(",\"pstate_ctl_mismatch_count\":0}}"));

    // 1. Core 0: Async Wayland socket + parallel background Vulkan init gate
    let mut wl = VtxAsyncWlSocketGate::new();
    for i in 1..=160u32 {
        wl.open_async_session(AsyncWlSessionSpec {
            session_id: i,
            wl_socket_open_us: 450 + u64::from(i % 40) * 20,
            bg_vk_init_ms: VTX_COLD_CARD_BG_INIT_MIN_MS + 45,
            shm_client_painted_while_vk_pending: true,
            shm_blocked_on_vk_init: false,
        })
        .unwrap();
        wl.handle_gpu_format_query(GpuFormatQuerySpec {
            session_id: i,
            card_state: CardBgInitState::Ready,
            waited_for_card_ready: true,
            exposed_gpu_formats_early: false,
            failed_card_exit_code: 0,
        })
        .unwrap();
        wl.close_async_session(i, true, true).unwrap();
    }
    for f in 1..=60u32 {
        let sid = 1_000 + f;
        wl.open_async_session(AsyncWlSessionSpec {
            session_id: sid,
            wl_socket_open_us: 600,
            bg_vk_init_ms: 220,
            shm_client_painted_while_vk_pending: true,
            shm_blocked_on_vk_init: false,
        })
        .unwrap();
        wl.handle_gpu_format_query(GpuFormatQuerySpec {
            session_id: sid,
            card_state: CardBgInitState::FailedExit1,
            waited_for_card_ready: true,
            exposed_gpu_formats_early: false,
            failed_card_exit_code: 1,
        })
        .unwrap();
        wl.close_async_session(sid, true, true).unwrap();
    }
    assert_eq!(wl.async_sessions_opened_ok, 220);
    assert_eq!(wl.shm_fast_paints_ok, 220);
    assert_eq!(wl.gpu_queries_synchronized_ok, 160);
    assert_eq!(wl.failed_card_exit1_ok, 60);
    assert_eq!(wl.active_sockets(), 0);
    assert!(wl.max_wl_socket_open_us <= VTX_MAX_WL_SOCKET_OPEN_US);

    // 2. Core 1: Warm Vulkan instance standby & last-client teardown gate
    let mut warm = VtxWarmVkStandbyGate::new();
    for i in 1..=160u32 {
        let saved = warm
            .audit_warm_instance(WarmVkInstanceSample {
                client_id: i,
                cold_vk_instance_us: 168_000 + u64::from(i % 20) * 1_000,
                warm_vk_instance_us: 7_200 + u64::from(i % 30) * 150,
                standby_rss_kib: 16_384 + (i % 64) * 64,
            })
            .unwrap();
        assert!(saved >= 150_000);
    }
    for _ in 0..100 {
        warm.audit_last_client_close(LastClientCloseEvent {
            remaining_clients: 0,
            standby_procs_remaining: 0,
        })
        .unwrap();
    }
    assert_eq!(warm.warm_vk_instances_ok, 160);
    assert_eq!(warm.last_client_teardowns_ok, 100);
    assert_eq!(warm.standby_procs_at_rest, 0);
    assert!(warm.max_warm_vk_instance_us <= VTX_MAX_WARM_VK_INSTANCE_US);
    assert!(warm.min_cold_vk_instance_us >= VTX_MIN_COLD_VK_INSTANCE_US);
    assert!(warm.max_standby_rss_kib <= VTX_MAX_STANDBY_RSS_KIB);

    // 3. Core 2: Expedited RCU + stored-base auto-recapture + post-workload zero-awake-AP gate
    let mut rcu_ap = VtxRcuCmdlinePostWorkloadApGate::new();
    for i in 1..=100u32 {
        let rec1 = rcu_ap
            .audit_post_workload_cycle(RcuIdleApAudit {
                session_id: i,
                first_read_us: 5_400 + u64::from(i % 40) * 80,
                rcu_mount_wait_us: 3_600 + u64::from(i % 30) * 70,
                cmdline_digest_matches: true,
                reused_stale_cmdline: false,
                dekker_handback_sleep_ok: true,
                awake_idle_aps: 0,
                pstate_ctl_after: VTX_POST_WORKLOAD_IDLE_PSTATE_P2,
                cpb_dis_after: true,
                pstate_ctl_mismatch_count: 0,
            })
            .unwrap();
        assert!(!rec1);

        let rec2 = rcu_ap
            .audit_post_workload_cycle(RcuIdleApAudit {
                session_id: 500 + i,
                first_read_us: 6_200 + u64::from(i % 30) * 90,
                rcu_mount_wait_us: 4_100 + u64::from(i % 25) * 80,
                cmdline_digest_matches: false,
                reused_stale_cmdline: false,
                dekker_handback_sleep_ok: true,
                awake_idle_aps: 0,
                pstate_ctl_after: VTX_POST_WORKLOAD_IDLE_PSTATE_P2,
                cpb_dis_after: true,
                pstate_ctl_mismatch_count: 0,
            })
            .unwrap();
        assert!(rec2);
    }
    assert_eq!(rcu_ap.post_workload_ap_audits_ok, 200);
    assert_eq!(rcu_ap.auto_recaptures_ok, 100);
    assert_eq!(rcu_ap.max_awake_idle_aps_accepted, 0);
    assert_eq!(rcu_ap.max_pstate_mismatch_accepted, 0);

    // 4. CRNVTX38 160-byte AEAD receipt round-trip & 1-bit tamper rejection
    let key = sample_key();
    let telem = sample_telemetry();
    let mut sealer = CrnVtx38ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX38_RECEIPT_BYTES];
    assert_eq!(
        sealer.encode_receipt_into(&telem, &mut rcpt).unwrap(),
        CRNVTX38_RECEIPT_BYTES
    );
    assert_eq!(sealer.verify_receipt_noalloc(&rcpt).unwrap(), telem);
    assert_eq!(verify_crnvtx38_receipt_noalloc(&key, &rcpt).unwrap(), telem);
    for byte_idx in [0usize, 8, 12, 32, 96, 144, 159] {
        let mut bad = rcpt;
        bad[byte_idx] ^= 0x01;
        assert!(sealer.verify_receipt_noalloc(&bad).is_err());
    }

    // 5. Summary verify + clearing & prefix-safe JSON writers
    let sum = valid_summary();
    assert!(sum.verify());
    let mut jbuf = [0u8; 3072];
    let jn = sum.write_json_into(&mut jbuf).unwrap();
    let jstr = core::str::from_utf8(&jbuf[..jn]).unwrap();
    assert!(jstr.starts_with("{\"supported\": true, \"ok\": true,"));
    assert!(jstr.contains("\"vtx_start_wait_parity_ok\": true"));
    assert!(jstr.contains("\"standby_procs_at_rest\": 0"));
    assert!(jstr.contains("\"awake_idle_aps_after_exit\": 0"));
    assert!(jstr.contains("\"crnvtx38_receipt_ok\": true"));
    assert!(jstr.ends_with(", \"error\": null}\n"));

    let mut pbuf = [0u8; 3072];
    let pref = b"{\"p38\":";
    pbuf[..pref.len()].copy_from_slice(pref);
    let pend = sum.append_json_into(&mut pbuf, pref.len()).unwrap();
    assert_eq!(&pbuf[..pref.len()], pref);
    assert_eq!(pend - pref.len(), jn);
}

#[test]
fn vtx_async_wl_warm_vk_idle_ap_zero_alloc_canary_12k() {
    assert_counting_alloc_live();

    let mut wl = VtxAsyncWlSocketGate::new();
    let mut warm = VtxWarmVkStandbyGate::new();
    let mut rcu_ap = VtxRcuCmdlinePostWorkloadApGate::new();
    let mut sealer = CrnVtx38ReceiptSealer::new(sample_key()).unwrap();
    let telem = sample_telemetry();
    let sum = valid_summary();

    let mut rcpt = [0u8; CRNVTX38_RECEIPT_BYTES];
    let mut wbuf = [0u8; 256];
    let mut vbuf = [0u8; 256];
    let mut rbuf = [0u8; 256];
    let mut jbuf = [0u8; 3072];

    let (a, d, r, total_ops) = measure_allocs(|| {
        let mut ops = 0u64;
        for i in 1..=1_500u32 {
            wl.open_async_session(AsyncWlSessionSpec {
                session_id: i,
                wl_socket_open_us: 750,
                bg_vk_init_ms: 230,
                shm_client_painted_while_vk_pending: true,
                shm_blocked_on_vk_init: false,
            })
            .unwrap();
            wl.handle_gpu_format_query(GpuFormatQuerySpec {
                session_id: i,
                card_state: CardBgInitState::Ready,
                waited_for_card_ready: true,
                exposed_gpu_formats_early: false,
                failed_card_exit_code: 0,
            })
            .unwrap();
            wl.close_async_session(i, true, true).unwrap();

            let _ = warm
                .audit_warm_instance(WarmVkInstanceSample {
                    client_id: i,
                    cold_vk_instance_us: 175_000,
                    warm_vk_instance_us: 8_400,
                    standby_rss_kib: 18_432,
                })
                .unwrap();
            warm.audit_last_client_close(LastClientCloseEvent {
                remaining_clients: 0,
                standby_procs_remaining: 0,
            })
            .unwrap();

            let _ = rcu_ap
                .audit_post_workload_cycle(RcuIdleApAudit {
                    session_id: i,
                    first_read_us: 6_500,
                    rcu_mount_wait_us: 4_200,
                    cmdline_digest_matches: true,
                    reused_stale_cmdline: false,
                    dekker_handback_sleep_ok: true,
                    awake_idle_aps: 0,
                    pstate_ctl_after: VTX_POST_WORKLOAD_IDLE_PSTATE_P2,
                    cpb_dis_after: true,
                    pstate_ctl_mismatch_count: 0,
                })
                .unwrap();

            let _ = sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
            let decoded = sealer.verify_receipt_noalloc(&rcpt).unwrap();
            black_box(decoded.warm_vk_instances_ok);
            let _ = wl.append_status_json_into(&mut wbuf, 0).unwrap();
            let _ = warm.append_status_json_into(&mut vbuf, 0).unwrap();
            let _ = rcu_ap.append_status_json_into(&mut rbuf, 0).unwrap();
            let _ = sum.write_json_into(&mut jbuf).unwrap();
            ops += 9;
        }
        ops
    });

    assert_eq!(total_ops, 13_500);
    assert_eq!(
        (a, d, r),
        (0, 0, 0),
        "Phase 38 hot path must perform (0, 0, 0) allocs across 13,500 ops, got ({a}, {d}, {r})"
    );
    assert_eq!(wl.active_sockets(), 0);
    assert_eq!(warm.standby_procs_at_rest, 0);
}

#[test]
fn vtx_async_wl_warm_vk_idle_ap_adversarial_1280_plus_probes() {
    assert_counting_alloc_live();
    let mut rejected = 0u64;

    // 1. Core 0 Async Wayland socket adversarial matrix: 80 * 6 = 480 probes
    let mut wl = VtxAsyncWlSocketGate::new();
    for i in 1..=80u32 {
        // Slow socket open > 2 ms rejected
        assert_eq!(
            wl.open_async_session(AsyncWlSessionSpec {
                session_id: i,
                wl_socket_open_us: VTX_MAX_WL_SOCKET_OPEN_US + 500,
                bg_vk_init_ms: 220,
                shm_client_painted_while_vk_pending: true,
                shm_blocked_on_vk_init: false,
            }),
            Err(AsyncWlError::SocketOpenBudgetExceeded)
        );
        rejected += 1;

        // SHM blocked behind 200+ ms card init rejected
        assert_eq!(
            wl.open_async_session(AsyncWlSessionSpec {
                session_id: i,
                wl_socket_open_us: 700,
                bg_vk_init_ms: 240,
                shm_client_painted_while_vk_pending: false,
                shm_blocked_on_vk_init: true,
            }),
            Err(AsyncWlError::ShmBlockedBehindCardInit)
        );
        rejected += 1;

        // Open fixture cleanly
        wl.open_async_session(AsyncWlSessionSpec {
            session_id: i,
            wl_socket_open_us: 700,
            bg_vk_init_ms: 220,
            shm_client_painted_while_vk_pending: true,
            shm_blocked_on_vk_init: false,
        })
        .unwrap();

        // Premature GPU format exposure rejected
        assert_eq!(
            wl.handle_gpu_format_query(GpuFormatQuerySpec {
                session_id: i,
                card_state: CardBgInitState::Pending,
                waited_for_card_ready: false,
                exposed_gpu_formats_early: true,
                failed_card_exit_code: 0,
            }),
            Err(AsyncWlError::PrematureGpuFormatExposure)
        );
        rejected += 1;

        // Pending GPU query skipping card-ready wait rejected
        assert_eq!(
            wl.handle_gpu_format_query(GpuFormatQuerySpec {
                session_id: i,
                card_state: CardBgInitState::Pending,
                waited_for_card_ready: false,
                exposed_gpu_formats_early: false,
                failed_card_exit_code: 0,
            }),
            Err(AsyncWlError::PrematureGpuFormatExposure)
        );
        rejected += 1;

        // Failed card exiting with code 0 (instead of 1) rejected
        assert_eq!(
            wl.handle_gpu_format_query(GpuFormatQuerySpec {
                session_id: i,
                card_state: CardBgInitState::FailedExit1,
                waited_for_card_ready: true,
                exposed_gpu_formats_early: false,
                failed_card_exit_code: 0,
            }),
            Err(AsyncWlError::FailedCardBadExitStatus)
        );
        rejected += 1;

        // Teardown with leaked socket / orphaned init thread rejected
        assert_eq!(
            wl.close_async_session(i, false, true),
            Err(AsyncWlError::OrphanedInitThreadOrSocketLeak)
        );
        rejected += 1;

        wl.close_async_session(i, true, true).unwrap();
    }
    assert_eq!(wl.active_sockets(), 0);

    // 2. Core 1 Warm Vulkan standby adversarial matrix: 80 * 4 = 320 probes
    let mut warm = VtxWarmVkStandbyGate::new();
    for i in 1..=80u32 {
        // Warm vkCreateInstance regression (> 15 ms) rejected
        assert_eq!(
            warm.audit_warm_instance(WarmVkInstanceSample {
                client_id: i,
                cold_vk_instance_us: 170_000,
                warm_vk_instance_us: VTX_MAX_WARM_VK_INSTANCE_US + 5_000,
                standby_rss_kib: 18_000,
            }),
            Err(WarmVkStandbyError::WarmInstanceColdRegression)
        );
        rejected += 1;

        // Cold baseline too low (< 140 ms) rejected
        assert_eq!(
            warm.audit_warm_instance(WarmVkInstanceSample {
                client_id: i,
                cold_vk_instance_us: VTX_MIN_COLD_VK_INSTANCE_US - 10_000,
                warm_vk_instance_us: 8_000,
                standby_rss_kib: 18_000,
            }),
            Err(WarmVkStandbyError::WarmInstanceColdRegression)
        );
        rejected += 1;

        // Standby RSS overrun (> 32 MiB) rejected
        assert_eq!(
            warm.audit_warm_instance(WarmVkInstanceSample {
                client_id: i,
                cold_vk_instance_us: 175_000,
                warm_vk_instance_us: 8_500,
                standby_rss_kib: VTX_MAX_STANDBY_RSS_KIB + 4_096,
            }),
            Err(WarmVkStandbyError::StandbyRssBudgetExceeded)
        );
        rejected += 1;

        // Leaked standby render-server process alive after last client close rejected
        assert_eq!(
            warm.audit_last_client_close(LastClientCloseEvent {
                remaining_clients: 0,
                standby_procs_remaining: 1,
            }),
            Err(WarmVkStandbyError::LeakedStandbyProcessAtRest)
        );
        rejected += 1;
    }

    // 3. Core 2 Expedited RCU + post-workload idle-AP adversarial matrix: 80 * 6 = 480 probes
    let mut rcu_ap = VtxRcuCmdlinePostWorkloadApGate::new();
    for i in 1..=80u32 {
        // Stale cmdline reuse rejected
        assert_eq!(
            rcu_ap.audit_post_workload_cycle(RcuIdleApAudit {
                session_id: i,
                first_read_us: 6_000,
                rcu_mount_wait_us: 4_000,
                cmdline_digest_matches: false,
                reused_stale_cmdline: true,
                dekker_handback_sleep_ok: true,
                awake_idle_aps: 0,
                pstate_ctl_after: VTX_POST_WORKLOAD_IDLE_PSTATE_P2,
                cpb_dis_after: true,
                pstate_ctl_mismatch_count: 0,
            }),
            Err(RcuIdleApError::StaleCmdlineReuseForbidden)
        );
        rejected += 1;

        // first_read_us > 12 ms rejected
        assert_eq!(
            rcu_ap.audit_post_workload_cycle(RcuIdleApAudit {
                session_id: i,
                first_read_us: VTX_MAX_FIRST_READ_US + 2_000,
                rcu_mount_wait_us: 4_000,
                cmdline_digest_matches: true,
                reused_stale_cmdline: false,
                dekker_handback_sleep_ok: true,
                awake_idle_aps: 0,
                pstate_ctl_after: VTX_POST_WORKLOAD_IDLE_PSTATE_P2,
                cpb_dis_after: true,
                pstate_ctl_mismatch_count: 0,
            }),
            Err(RcuIdleApError::FirstReadBudgetExceeded)
        );
        rejected += 1;

        // rcu_mount_wait_us > 8 ms rejected
        assert_eq!(
            rcu_ap.audit_post_workload_cycle(RcuIdleApAudit {
                session_id: i,
                first_read_us: 6_000,
                rcu_mount_wait_us: VTX_MAX_RCU_MOUNT_WAIT_US + 4_000,
                cmdline_digest_matches: true,
                reused_stale_cmdline: false,
                dekker_handback_sleep_ok: true,
                awake_idle_aps: 0,
                pstate_ctl_after: VTX_POST_WORKLOAD_IDLE_PSTATE_P2,
                cpb_dis_after: true,
                pstate_ctl_mismatch_count: 0,
            }),
            Err(RcuIdleApError::RcuMountWaitExceeded)
        );
        rejected += 1;

        // Post-workload awake/spun AP rejected
        assert_eq!(
            rcu_ap.audit_post_workload_cycle(RcuIdleApAudit {
                session_id: i,
                first_read_us: 6_000,
                rcu_mount_wait_us: 4_000,
                cmdline_digest_matches: true,
                reused_stale_cmdline: false,
                dekker_handback_sleep_ok: true,
                awake_idle_aps: 2,
                pstate_ctl_after: VTX_POST_WORKLOAD_IDLE_PSTATE_P2,
                cpb_dis_after: true,
                pstate_ctl_mismatch_count: 0,
            }),
            Err(RcuIdleApError::AwakeSpunIdleApForbidden)
        );
        rejected += 1;

        // Missing Dekker handback sleep rejected
        assert_eq!(
            rcu_ap.audit_post_workload_cycle(RcuIdleApAudit {
                session_id: i,
                first_read_us: 6_000,
                rcu_mount_wait_us: 4_000,
                cmdline_digest_matches: true,
                reused_stale_cmdline: false,
                dekker_handback_sleep_ok: false,
                awake_idle_aps: 0,
                pstate_ctl_after: VTX_POST_WORKLOAD_IDLE_PSTATE_P2,
                cpb_dis_after: true,
                pstate_ctl_mismatch_count: 0,
            }),
            Err(RcuIdleApError::AwakeSpunIdleApForbidden)
        );
        rejected += 1;

        // P0-stuck idle thread rejected
        assert_eq!(
            rcu_ap.audit_post_workload_cycle(RcuIdleApAudit {
                session_id: i,
                first_read_us: 6_000,
                rcu_mount_wait_us: 4_000,
                cmdline_digest_matches: true,
                reused_stale_cmdline: false,
                dekker_handback_sleep_ok: true,
                awake_idle_aps: 0,
                pstate_ctl_after: 0,
                cpb_dis_after: false,
                pstate_ctl_mismatch_count: 1,
            }),
            Err(RcuIdleApError::P0StuckIdleThreadForbidden)
        );
        rejected += 1;
    }

    // 4. CRNVTX38 receipt tamper & summary negative mutators
    assert!(matches!(
        CrnVtx38ReceiptSealer::new([0u8; 32]),
        Err(Receipt38Error::InvalidKey)
    ));
    rejected += 1;
    let key = sample_key();
    let mut sealer = CrnVtx38ReceiptSealer::new(key).unwrap();
    let mut rcpt = [0u8; CRNVTX38_RECEIPT_BYTES];
    sealer
        .encode_receipt_into(&sample_telemetry(), &mut rcpt)
        .unwrap();
    let mut bad_magic = rcpt;
    bad_magic[0] ^= 0xFF;
    assert_eq!(
        sealer.verify_receipt_noalloc(&bad_magic),
        Err(Receipt38Error::BadMagic)
    );
    rejected += 1;
    let mut bad_ver = rcpt;
    bad_ver[8] = 88;
    assert_eq!(
        sealer.verify_receipt_noalloc(&bad_ver),
        Err(Receipt38Error::UnsupportedVersion)
    );
    rejected += 1;
    let mut bad_tag = rcpt;
    bad_tag[155] ^= 0x20;
    assert_eq!(
        verify_crnvtx38_receipt_noalloc(&key, &bad_tag),
        Err(Receipt38Error::AuthFailed)
    );
    rejected += 1;

    let base = valid_summary();
    let mutators: [fn(&mut VtxAsyncWlWarmVkIdleApSummary); 16] = [
        |s| s.vtx_start_wait_parity_ok = false,
        |s| s.arena_bytes_mid = 4096,
        |s| s.all_4_simultaneous = false,
        |s| s.rcu_idle_ap_host_apic = s.async_wl_host_apic,
        |s| s.interactive_p99_us = VTX_P38_INTERACTIVE_P99_BUDGET_US,
        |s| s.max_wl_socket_open_us = VTX_MAX_WL_SOCKET_OPEN_US + 1,
        |s| s.leaked_async_sockets = 1,
        |s| s.max_warm_vk_instance_us = VTX_MAX_WARM_VK_INSTANCE_US + 1,
        |s| s.max_standby_rss_kib = VTX_MAX_STANDBY_RSS_KIB + 1,
        |s| s.standby_procs_at_rest = 1,
        |s| s.max_first_read_us = VTX_MAX_FIRST_READ_US + 1,
        |s| s.max_rcu_mount_wait_us = VTX_MAX_RCU_MOUNT_WAIT_US + 1,
        |s| s.awake_idle_aps_after_exit = 1,
        |s| s.pstate_ctl_mismatch_count = 1,
        |s| s.crnvtx38_receipt_ok = false,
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
fn bench_vtx_async_wl_warm_vk_idle_ap_gate_abab_throughput() {
    assert_counting_alloc_live();
    const ITERS: usize = 15_000;
    let key = sample_key();
    let telem = sample_telemetry();
    let sum = valid_summary();

    let run_zero_alloc = || -> (u128, usize, u64) {
        let mut wl = VtxAsyncWlSocketGate::new();
        let mut warm = VtxWarmVkStandbyGate::new();
        let mut rcu_ap = VtxRcuCmdlinePostWorkloadApGate::new();
        let mut sealer = CrnVtx38ReceiptSealer::new(key).unwrap();
        let mut rcpt = [0u8; CRNVTX38_RECEIPT_BYTES];
        let mut wbuf = [0u8; 256];
        let mut jbuf = [0u8; 3072];
        let mut checksum = 0x3838_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 1..=ITERS as u32 {
                wl.open_async_session(AsyncWlSessionSpec {
                    session_id: i,
                    wl_socket_open_us: 750,
                    bg_vk_init_ms: 230,
                    shm_client_painted_while_vk_pending: true,
                    shm_blocked_on_vk_init: false,
                })
                .unwrap();
                wl.handle_gpu_format_query(GpuFormatQuerySpec {
                    session_id: i,
                    card_state: CardBgInitState::Ready,
                    waited_for_card_ready: true,
                    exposed_gpu_formats_early: false,
                    failed_card_exit_code: 0,
                })
                .unwrap();
                wl.close_async_session(i, true, true).unwrap();
                let wn = wl.append_status_json_into(&mut wbuf, 0).unwrap();
                let saved = warm
                    .audit_warm_instance(WarmVkInstanceSample {
                        client_id: i,
                        cold_vk_instance_us: 175_000,
                        warm_vk_instance_us: 8_400,
                        standby_rss_kib: 18_432,
                    })
                    .unwrap();
                let _ = rcu_ap
                    .audit_post_workload_cycle(RcuIdleApAudit {
                        session_id: i,
                        first_read_us: 6_500,
                        rcu_mount_wait_us: 4_200,
                        cmdline_digest_matches: true,
                        reused_stale_cmdline: false,
                        dekker_handback_sleep_ok: true,
                        awake_idle_aps: 0,
                        pstate_ctl_after: VTX_POST_WORKLOAD_IDLE_PSTATE_P2,
                        cpb_dis_after: true,
                        pstate_ctl_mismatch_count: 0,
                    })
                    .unwrap();
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let info = sealer.verify_receipt_noalloc(&rcpt).unwrap();
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ (wn as u64)
                    ^ saved
                    ^ u64::from(info.warm_vk_instances_ok)
                    ^ (jn as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let run_naive_alloc = || -> (u128, usize, u64) {
        let mut wl = VtxAsyncWlSocketGate::new();
        let mut warm = VtxWarmVkStandbyGate::new();
        let mut rcu_ap = VtxRcuCmdlinePostWorkloadApGate::new();
        let mut sealer = CrnVtx38ReceiptSealer::new(key).unwrap();
        let mut checksum = 0x3838_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 1..=ITERS as u32 {
                wl.open_async_session(AsyncWlSessionSpec {
                    session_id: i,
                    wl_socket_open_us: 750,
                    bg_vk_init_ms: 230,
                    shm_client_painted_while_vk_pending: true,
                    shm_blocked_on_vk_init: false,
                })
                .unwrap();
                wl.handle_gpu_format_query(GpuFormatQuerySpec {
                    session_id: i,
                    card_state: CardBgInitState::Ready,
                    waited_for_card_ready: true,
                    exposed_gpu_formats_early: false,
                    failed_card_exit_code: 0,
                })
                .unwrap();
                wl.close_async_session(i, true, true).unwrap();
                let mut wbuf = vec![0u8; 256];
                let wn = wl.append_status_json_into(&mut wbuf, 0).unwrap();
                let saved = warm
                    .audit_warm_instance(WarmVkInstanceSample {
                        client_id: i,
                        cold_vk_instance_us: 175_000,
                        warm_vk_instance_us: 8_400,
                        standby_rss_kib: 18_432,
                    })
                    .unwrap();
                let _ = rcu_ap
                    .audit_post_workload_cycle(RcuIdleApAudit {
                        session_id: i,
                        first_read_us: 6_500,
                        rcu_mount_wait_us: 4_200,
                        cmdline_digest_matches: true,
                        reused_stale_cmdline: false,
                        dekker_handback_sleep_ok: true,
                        awake_idle_aps: 0,
                        pstate_ctl_after: VTX_POST_WORKLOAD_IDLE_PSTATE_P2,
                        cpb_dis_after: true,
                        pstate_ctl_mismatch_count: 0,
                    })
                    .unwrap();
                let mut rcpt = [0u8; CRNVTX38_RECEIPT_BYTES];
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let rcpt_vec = rcpt.to_vec();
                let info = verify_crnvtx38_receipt_noalloc(&key, &rcpt_vec).unwrap();
                let mut jbuf = vec![0u8; 3072];
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                let json_owned = String::from_utf8(jbuf[..jn].to_vec()).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ (wn as u64)
                    ^ saved
                    ^ u64::from(info.warm_vk_instances_ok)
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
        "Phase 38 ABAB ({ITERS} cycles x 8 ops [AsyncWl+WarmVk+RcuAp+CRNVTX38 AEAD+JSON], checksum=0x{a1_ck:016x}): zero-alloc A=({a1_ns}ns/{a2_ns}ns, {a_avg:.1}ns/cycle, allocs={a1_al}/{a2_al}) vs naive-alloc B=({b1_ns}ns/{b2_ns}ns, {b_avg:.1}ns/cycle, allocs={b1_al}/{b2_al}), speedup={speedup:.2}x"
    );
    assert!(
        speedup > 1.05,
        "expected zero-alloc speedup > 1.05x, got {speedup:.2}x"
    );
}
