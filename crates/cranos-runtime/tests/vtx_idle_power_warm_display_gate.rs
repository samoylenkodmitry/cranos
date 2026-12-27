// Integration, hardened CountingAlloc zero-allocation canary, fail-closed adversarial
// (1,250+ probes), and paired ABAB throughput tests for Intel VT-x Phase 32
// (`vtx_idle_power_warm_display_gate`, `CRNVTX32`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::vtx_idle_power_warm_display_gate::{
    CRNVTX32_RECEIPT_BYTES, CoreIdlePowerError, CrnVtx32ReceiptSealer, CrnVtx32Telemetry,
    DisplayLaunchMode, GuestStorageKind, PowerPolicyTarget, Receipt32Error, StorageExitError,
    StorageReadAudit, ThreadPowerRole, VTX_DEFAULT_IDLE_DELTA_BUDGET_MW,
    VTX_MAX_HYPERCALLS_PER_STORAGE_READ, VTX_MAX_LOGICAL_THREADS, VTX_PREPARED_CLICK_SLA_US,
    VTX_SPIN_POLL_STORM_THRESHOLD, VtxCoreIdlePstateReconciler, VtxIdlePowerWarmDisplaySummary,
    VtxStoragePathExitBudgetGate, VtxWarmDisplayForkGate, WarmDisplayForkError, WarmForkRequest,
    verify_crnvtx32_receipt_noalloc,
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
    // Hardened canary: wrap the Box itself (NOT `*bx`) so LLVM cannot elide heap allocation!
    let (a, d, _r, ()) = measure_allocs(|| {
        let bx = black_box(Box::new([0xA5u8; 64]));
        drop(bx);
    });
    assert!(
        a >= 1 && d >= 1,
        "CountingAlloc canary must observe alloc+dealloc, got ({a}, {d})"
    );
}

fn sample_key() -> [u8; 32] {
    let mut k = [0u8; 32];
    for (i, b) in k.iter_mut().enumerate() {
        *b = ((i as u8).wrapping_mul(97)) ^ 0x32;
    }
    k
}

fn sample_base_cookie() -> [u8; 16] {
    let mut c = [0u8; 16];
    for (i, b) in c.iter_mut().enumerate() {
        *b = 0xD0u8.wrapping_add(i as u8);
    }
    c
}

fn sample_base_seed() -> [u8; 32] {
    let mut s = [0u8; 32];
    for (i, b) in s.iter_mut().enumerate() {
        *b = 0x62u8.wrapping_add((i as u8).wrapping_mul(11));
    }
    s
}

fn digest_u32(v: u32) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = (v as u8)
            .wrapping_mul(37)
            .wrapping_add((i as u8).wrapping_mul(19))
            ^ 0xC4;
    }
    out[0] |= 1;
    out
}

fn sample_telemetry() -> CrnVtx32Telemetry {
    let d = digest_u32(9);
    let mut peer = [0u8; 16];
    peer.copy_from_slice(&d[16..32]);
    CrnVtx32Telemetry {
        all_4_simultaneous: true,
        legacy_display_compat_ok: true,
        prefix_json_preserved_ok: true,
        power_transitions_ok: 100,
        max_idle_delta_mw: 600,
        spin_poll_storms_rejected: 80,
        warm_fork_cycles_ok: 100,
        stale_cookie_replays_rejected: 100,
        max_hypercalls_per_read: 2,
        storage_reads_ok: 200,
        max_prepared_click_us: 11_400,
        total_invalid_probes_rejected: 1_120,
        workload_sha256: digest_u32(32),
        peer_digest_lo: peer,
    }
}

fn valid_summary() -> VtxIdlePowerWarmDisplaySummary {
    VtxIdlePowerWarmDisplaySummary {
        real_linux_present: true,
        ovmf_present: true,
        arena_bytes_mid: 0,
        all_4_simultaneous: true,
        power_host_apic: 0,
        ovmf_storage_host_apic: 1,
        warm_display_host_apic: 2,
        linux_interactive_host_apic: 3,
        interactive_vpid: 136,
        ovmf_vpid: 137,
        interactive_ok: true,
        ovmf_ok: true,
        ovmf_pid: 4001,
        interactive_p99_us: 640,
        interactive_budget_violations: 0,
        logical_threads_audited: VTX_MAX_LOGICAL_THREADS as u32,
        power_transitions_ok: 100,
        dedicated_reconciles_ok: 100,
        live_stale_pstate_cores: 0,
        parked_smt_wake_storms: 0,
        parked_smt_attempts_blocked: 100,
        max_idle_delta_mw: 600,
        storage_reads_ok: 200,
        max_hypercalls_per_read: 2,
        spin_poll_storms_rejected: 80,
        leaked_storage_guests: 0,
        warm_fork_cycles_ok: 100,
        legacy_self_launched_ok: 20,
        secret_collisions: 0,
        stale_cookie_replays_rejected: 100,
        missing_font_frames: 0,
        missing_font_frames_blocked: 25,
        max_prepared_click_us: 11_400,
        total_click_disk_reads: 0,
        leaked_warm_slots: 0,
        total_invalid_probes_rejected: 1_120,
        prefix_json_preserved_ok: true,
        crnvtx32_receipt_ok: true,
        crnvtx32_tamper_rejected: true,
        arena_bytes_after: 0,
    }
}

#[test]
fn vtx_idle_power_warm_display_gate_end_to_end() {
    assert_counting_alloc_live();
    let key = sample_key();
    let base_cookie = sample_base_cookie();
    let base_seed = sample_base_seed();

    // 1. 32-thread P-state/boost reconciliation across 100 active->idle transitions!
    let mut pwr =
        VtxCoreIdlePstateReconciler::new(32, 9_500, VTX_DEFAULT_IDLE_DELTA_BUDGET_MW).unwrap();
    for t in 0..8 {
        pwr.configure_thread_role(t, ThreadPowerRole::PrimaryPooled)
            .unwrap();
    }
    for t in 8..16 {
        pwr.configure_thread_role(t, ThreadPowerRole::DedicatedVmxWorker)
            .unwrap();
    }
    for t in 16..32 {
        pwr.configure_thread_role(t, ThreadPowerRole::ParkedSmtSibling)
            .unwrap();
    }
    for c in 0..100u32 {
        pwr.transition_power_policy(PowerPolicyTarget::ActiveP0Boost, 500)
            .unwrap();
        // Parked SMT siblings stay strictly parked during active P0 burst!
        let smt = pwr.thread_snapshot(16 + (c as usize % 16)).unwrap();
        assert_eq!(smt.pstate_sts, 2);
        assert!(smt.cpb_dis);
        assert_eq!(
            pwr.report_parked_smt_wake_attempt(16 + (c as usize % 16)),
            Err(CoreIdlePowerError::ParkedSmtWakeStorm)
        );
        pwr.transition_power_policy(PowerPolicyTarget::IdleP2NoBoost, 1_000)
            .unwrap();
        let ap = 8 + (c as usize % 8);
        pwr.reconcile_dedicated_ap(ap, c % 4 == 0, 250).unwrap();
        let delta = pwr.audit_idle_reconciliation(9_500 + (c % 500)).unwrap();
        assert!(delta <= VTX_DEFAULT_IDLE_DELTA_BUDGET_MW);
    }
    assert_eq!(pwr.policy_transitions_ok, 100);
    assert_eq!(pwr.dedicated_reconciles_ok, 100);
    assert_eq!(pwr.live_stale_pstate_count(), 0);
    assert_eq!(pwr.parked_smt_wake_storms, 0);
    assert_eq!(pwr.parked_smt_wake_attempts_blocked, 100);
    let snap0 = pwr.thread_snapshot(0).unwrap();
    assert!(snap0.sleep_returns >= 100 && snap0.sleep_us >= 100_000);

    // Verify prefix-safe status JSON on reconciler at (0, 0, 0) allocs!
    let mut pbuf = [0u8; 256];
    let p_pref = b"{\"core_idle\":";
    pbuf[..p_pref.len()].copy_from_slice(p_pref);
    let (pa, pd, pr, p_end) = measure_allocs(|| {
        let end = pwr
            .append_status_json_into(&mut pbuf, p_pref.len())
            .unwrap();
        pbuf[end] = b'}';
        end + 1
    });
    assert_eq!((pa, pd, pr), (0, 0, 0));
    let pstr = core::str::from_utf8(&pbuf[..p_end]).unwrap();
    assert!(pstr.starts_with("{\"core_idle\":{\"threads\":32,\"transitions\":100,"));
    assert!(pstr.ends_with("}}"));

    // 2. Multi-guest storage read-path & vmmcall spin-poll guard!
    let mut stor = VtxStoragePathExitBudgetGate::new();
    stor.register_guest(10, GuestStorageKind::LinuxDirect, 65_536)
        .unwrap();
    stor.register_guest(20, GuestStorageKind::OvmfWindows, 65_536)
        .unwrap();
    for i in 0..100u64 {
        let gid = if (i & 1) == 0 { 10 } else { 20 };
        let bytes = stor
            .audit_storage_read(StorageReadAudit {
                guest_id: gid,
                lba: i * 8,
                sectors: 8,
                hypercalls_used: 1 + (i as u32 % 2),
                blocking_wait_used: true,
            })
            .unwrap();
        assert_eq!(bytes, 4096);
    }
    assert_eq!(
        stor.audit_storage_read(StorageReadAudit {
            guest_id: 20,
            lba: 0,
            sectors: 8,
            hypercalls_used: VTX_SPIN_POLL_STORM_THRESHOLD,
            blocking_wait_used: false,
        }),
        Err(StorageExitError::SpinPollStormRejected)
    );
    stor.unregister_guest(10).unwrap();
    stor.unregister_guest(20).unwrap();
    assert_eq!(stor.active_guest_count(), 0);

    // 3. Pre-warmed display server fork + legacy compat + secret/font regen + <25ms click SLA!
    let mut warm = VtxWarmDisplayForkGate::new(key, base_cookie, base_seed).unwrap();
    for p in 0..50u32 {
        let ca = 1_000 + p * 2;
        let cb = ca + 1;
        let sa = warm
            .fork_display_container(WarmForkRequest {
                container_id: ca,
                mode: DisplayLaunchMode::PreWarmedSharedBase,
                font_manifest_crc32: 0xF001_0000 + p,
                fonts_loaded_before_map: true,
                prepared_click_us: 8_500 + u64::from(p) * 50,
                click_disk_reads: 0,
            })
            .unwrap();
        let sb = warm
            .fork_display_container(WarmForkRequest {
                container_id: cb,
                mode: if p < 10 {
                    DisplayLaunchMode::LegacySelfLaunched
                } else {
                    DisplayLaunchMode::PreWarmedSharedBase
                },
                font_manifest_crc32: 0xF002_0000 + p,
                fonts_loaded_before_map: true,
                prepared_click_us: 9_000 + u64::from(p) * 50,
                click_disk_reads: 0,
            })
            .unwrap();
        assert_ne!(sa.display_cookie, sb.display_cookie);
        assert_ne!(sa.prng_seed, sb.prng_seed);
        assert_ne!(sa.display_cookie, base_cookie);
        warm.verify_container_cookie(ca, &sa.display_cookie)
            .unwrap();
        warm.verify_container_cookie(cb, &sb.display_cookie)
            .unwrap();
        assert_eq!(
            warm.verify_container_cookie(ca, &base_cookie),
            Err(WarmDisplayForkError::StaleBaseCookieRejected)
        );
        assert_eq!(
            warm.verify_container_cookie(ca, &sb.display_cookie),
            Err(WarmDisplayForkError::CrossContainerCookieRejected)
        );
        warm.teardown_container(ca).unwrap();
        warm.teardown_container(cb).unwrap();
    }
    assert_eq!(warm.total_forks_ok(), 100);
    assert_eq!(warm.legacy_self_launched_ok, 10);
    assert_eq!(warm.secret_collisions, 0);
    assert_eq!(warm.stale_cookie_replays_rejected, 100);
    assert_eq!(warm.missing_font_frames, 0);
    assert_eq!(warm.total_click_disk_reads, 0);
    assert!(warm.max_prepared_click_us < VTX_PREPARED_CLICK_SLA_US);
    assert_eq!(warm.active_warm_slots(), 0);

    // 4. CRNVTX32 160-byte AEAD receipt + every-byte tamper check!
    let mut sealer = CrnVtx32ReceiptSealer::new(key).unwrap();
    let telem = sample_telemetry();
    let mut rcpt = [0u8; CRNVTX32_RECEIPT_BYTES];
    sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
    assert_eq!(sealer.verify_receipt_noalloc(&rcpt), Ok(telem));
    assert_eq!(verify_crnvtx32_receipt_noalloc(&key, &rcpt), Ok(telem));
    for idx in 0..CRNVTX32_RECEIPT_BYTES {
        let mut bad = rcpt;
        bad[idx] ^= 0x01;
        assert!(sealer.verify_receipt_noalloc(&bad).is_err());
    }

    // 5. Summary verify + clearing write_json_into + prefix-safe append_json_into at (0, 0, 0) allocs!
    let sum = valid_summary();
    assert!(sum.verify());
    let mut jbuf = [0xEEu8; 2048];
    let (wa, wd, wr, wn) = measure_allocs(|| sum.write_json_into(&mut jbuf).unwrap());
    assert_eq!((wa, wd, wr), (0, 0, 0));
    assert!(
        core::str::from_utf8(&jbuf[..wn])
            .unwrap()
            .starts_with("{\"supported\": true, \"ok\": true,")
    );

    let prefix = b"{\"phase32\":";
    jbuf[..prefix.len()].copy_from_slice(prefix);
    let (aa, ad, ar, end) = measure_allocs(|| {
        let n = sum.append_json_into(&mut jbuf, prefix.len()).unwrap();
        jbuf[n] = b'}';
        n + 1
    });
    assert_eq!((aa, ad, ar), (0, 0, 0));
    let js = core::str::from_utf8(&jbuf[..end]).unwrap();
    assert!(js.starts_with("{\"phase32\":{\"supported\": true, \"ok\": true,"));
    assert!(js.ends_with("}\n}"));
}

#[test]
fn vtx_idle_power_warm_display_gate_zero_alloc_canary_12k() {
    assert_counting_alloc_live();
    let key = sample_key();
    let mut pwr =
        VtxCoreIdlePstateReconciler::new(32, 9_500, VTX_DEFAULT_IDLE_DELTA_BUDGET_MW).unwrap();
    pwr.configure_thread_role(8, ThreadPowerRole::DedicatedVmxWorker)
        .unwrap();
    pwr.configure_thread_role(16, ThreadPowerRole::ParkedSmtSibling)
        .unwrap();

    let mut stor = VtxStoragePathExitBudgetGate::new();
    stor.register_guest(10, GuestStorageKind::LinuxDirect, 65_536)
        .unwrap();

    let mut warm =
        VtxWarmDisplayForkGate::new(key, sample_base_cookie(), sample_base_seed()).unwrap();
    let mut sealer = CrnVtx32ReceiptSealer::new(key).unwrap();
    let telem = sample_telemetry();
    let sum = valid_summary();
    let mut rcpt = [0u8; CRNVTX32_RECEIPT_BYTES];
    let mut pbuf = [0u8; 256];
    let mut jbuf = [0u8; 2048];

    // 1,500 cycles * 9 steady-state operations = 13,500 ops at (0, 0, 0) allocs!
    let (allocs, deallocs, reallocs, acc) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..1_500u64 {
            let delta = pwr.audit_idle_reconciliation(9_800).unwrap();
            let pn = pwr.append_status_json_into(&mut pbuf, 0).unwrap();
            let bytes = stor
                .audit_storage_read(StorageReadAudit {
                    guest_id: 10,
                    lba: (i & 63) * 8,
                    sectors: 8,
                    hypercalls_used: 2,
                    blocking_wait_used: true,
                })
                .unwrap();
            let cid = 1 + (i as u32 % 100);
            let sec = warm
                .fork_display_container(WarmForkRequest {
                    container_id: cid,
                    mode: DisplayLaunchMode::PreWarmedSharedBase,
                    font_manifest_crc32: 0xABCD_0001,
                    fonts_loaded_before_map: true,
                    prepared_click_us: 9_500,
                    click_disk_reads: 0,
                })
                .unwrap();
            warm.verify_container_cookie(cid, &sec.display_cookie)
                .unwrap();
            warm.teardown_container(cid).unwrap();
            sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
            let dec = sealer.verify_receipt_noalloc(&rcpt).unwrap();
            let jn = sum.write_json_into(&mut jbuf).unwrap();
            acc = acc
                .wrapping_add(u64::from(delta))
                .wrapping_add(pn as u64)
                .wrapping_add(bytes)
                .wrapping_add(u64::from(dec.power_transitions_ok))
                .wrapping_add(jn as u64);
        }
        acc
    });
    assert_eq!((allocs, deallocs, reallocs), (0, 0, 0));
    assert_ne!(acc, 0);
}

#[test]
fn vtx_idle_power_warm_display_gate_adversarial_1250_plus_probes() {
    assert_counting_alloc_live();
    let key = sample_key();
    let base_cookie = sample_base_cookie();
    let base_seed = sample_base_seed();
    let mut rejected = 0usize;

    // 1. Core-idle P-state / SMT wake / idle power delta adversarial probes (300 probes)
    let mut pwr =
        VtxCoreIdlePstateReconciler::new(32, 9_500, VTX_DEFAULT_IDLE_DELTA_BUDGET_MW).unwrap();
    pwr.configure_thread_role(8, ThreadPowerRole::DedicatedVmxWorker)
        .unwrap();
    pwr.configure_thread_role(16, ThreadPowerRole::ParkedSmtSibling)
        .unwrap();
    for i in 0..60usize {
        assert_eq!(
            pwr.report_parked_smt_wake_attempt(16),
            Err(CoreIdlePowerError::ParkedSmtWakeStorm)
        );
        assert_eq!(
            pwr.reconcile_dedicated_ap(16, true, 100),
            Err(CoreIdlePowerError::InvalidRoleTransition)
        );
        assert_eq!(
            pwr.audit_idle_reconciliation(9_500 + VTX_DEFAULT_IDLE_DELTA_BUDGET_MW + 1 + i as u32),
            Err(CoreIdlePowerError::IdlePowerDeltaExceeded)
        );
        pwr.inject_stale_ap_pstate(8).unwrap();
        assert_eq!(
            pwr.audit_idle_reconciliation(9_600),
            Err(CoreIdlePowerError::StalePstateDetected)
        );
        pwr.reconcile_dedicated_ap(8, false, 50).unwrap();
        assert_eq!(
            pwr.configure_thread_role(32 + i, ThreadPowerRole::PrimaryPooled),
            Err(CoreIdlePowerError::ThreadOutOfRange)
        );
        rejected += 5;
    }

    // 2. Storage read-path & spin-poll storm adversarial probes (400 probes)
    let mut stor = VtxStoragePathExitBudgetGate::new();
    stor.register_guest(10, GuestStorageKind::LinuxDirect, 1024)
        .unwrap();
    for i in 0..80u32 {
        assert_eq!(
            stor.audit_storage_read(StorageReadAudit {
                guest_id: 10,
                lba: 0,
                sectors: 8,
                hypercalls_used: VTX_SPIN_POLL_STORM_THRESHOLD + (i % 8),
                blocking_wait_used: false,
            }),
            Err(StorageExitError::SpinPollStormRejected)
        );
        assert_eq!(
            stor.audit_storage_read(StorageReadAudit {
                guest_id: 10,
                lba: 0,
                sectors: 8,
                hypercalls_used: VTX_MAX_HYPERCALLS_PER_STORAGE_READ + 1,
                blocking_wait_used: true,
            }),
            Err(StorageExitError::HypercallBudgetExceeded)
        );
        assert_eq!(
            stor.audit_storage_read(StorageReadAudit {
                guest_id: 10,
                lba: 0,
                sectors: 8,
                hypercalls_used: 2,
                blocking_wait_used: false,
            }),
            Err(StorageExitError::HypercallBudgetExceeded)
        );
        assert_eq!(
            stor.audit_storage_read(StorageReadAudit {
                guest_id: 10,
                lba: 1020,
                sectors: 8,
                hypercalls_used: 2,
                blocking_wait_used: true,
            }),
            Err(StorageExitError::OutOfBoundsRead)
        );
        assert_eq!(
            stor.audit_storage_read(StorageReadAudit {
                guest_id: 99,
                lba: 0,
                sectors: 8,
                hypercalls_used: 2,
                blocking_wait_used: true,
            }),
            Err(StorageExitError::GuestNotFound)
        );
        rejected += 5;
    }

    // 3. Pre-warmed display fork / secret / font / click-SLA adversarial probes (350 probes)
    let mut warm = VtxWarmDisplayForkGate::new(key, base_cookie, base_seed).unwrap();
    let sa = warm
        .fork_display_container(WarmForkRequest {
            container_id: 1,
            mode: DisplayLaunchMode::PreWarmedSharedBase,
            font_manifest_crc32: 0x1111,
            fonts_loaded_before_map: true,
            prepared_click_us: 8_000,
            click_disk_reads: 0,
        })
        .unwrap();
    let sb = warm
        .fork_display_container(WarmForkRequest {
            container_id: 2,
            mode: DisplayLaunchMode::LegacySelfLaunched,
            font_manifest_crc32: 0x2222,
            fonts_loaded_before_map: true,
            prepared_click_us: 9_000,
            click_disk_reads: 0,
        })
        .unwrap();
    assert_ne!(sa.display_cookie, sb.display_cookie);
    for i in 0..70u64 {
        assert_eq!(
            warm.fork_display_container(WarmForkRequest {
                container_id: 500 + i as u32,
                mode: DisplayLaunchMode::PreWarmedSharedBase,
                font_manifest_crc32: 0x3333,
                fonts_loaded_before_map: false,
                prepared_click_us: 8_000,
                click_disk_reads: 0,
            }),
            Err(WarmDisplayForkError::FontsNotPreloadedBeforeMap)
        );
        assert_eq!(
            warm.fork_display_container(WarmForkRequest {
                container_id: 600 + i as u32,
                mode: DisplayLaunchMode::PreWarmedSharedBase,
                font_manifest_crc32: 0x3333,
                fonts_loaded_before_map: true,
                prepared_click_us: VTX_PREPARED_CLICK_SLA_US + i,
                click_disk_reads: 0,
            }),
            Err(WarmDisplayForkError::PreparedClickSlaExceeded)
        );
        assert_eq!(
            warm.fork_display_container(WarmForkRequest {
                container_id: 700 + i as u32,
                mode: DisplayLaunchMode::PreWarmedSharedBase,
                font_manifest_crc32: 0x3333,
                fonts_loaded_before_map: true,
                prepared_click_us: 8_000,
                click_disk_reads: 1,
            }),
            Err(WarmDisplayForkError::ClickDiskReadForbidden)
        );
        assert_eq!(
            warm.verify_container_cookie(1, &base_cookie),
            Err(WarmDisplayForkError::StaleBaseCookieRejected)
        );
        assert_eq!(
            warm.verify_container_cookie(1, &sb.display_cookie),
            Err(WarmDisplayForkError::CrossContainerCookieRejected)
        );
        rejected += 5;
    }

    // 4. Every-byte 160 B CRNVTX32 receipt tamper + 32 B key tamper (194 probes)
    let mut sealer = CrnVtx32ReceiptSealer::new(key).unwrap();
    let telem = sample_telemetry();
    let mut rcpt = [0u8; CRNVTX32_RECEIPT_BYTES];
    sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
    assert_eq!(
        verify_crnvtx32_receipt_noalloc(&key, &rcpt[..159]),
        Err(Receipt32Error::BufferTooSmall)
    );
    assert_eq!(
        verify_crnvtx32_receipt_noalloc(&[0u8; 32], &rcpt),
        Err(Receipt32Error::InvalidParams)
    );
    rejected += 2;
    for b in 0..CRNVTX32_RECEIPT_BYTES {
        let mut bad = rcpt;
        bad[b] ^= 0x80;
        assert!(sealer.verify_receipt_noalloc(&bad).is_err());
        rejected += 1;
    }
    for k in 0..32 {
        let mut bad_key = key;
        bad_key[k] ^= 0x01;
        assert_eq!(
            verify_crnvtx32_receipt_noalloc(&bad_key, &rcpt),
            Err(Receipt32Error::CryptoAuthFailed)
        );
        rejected += 1;
    }

    // 5. Fail-closed single-field summary mutation matrix (36 mutations)
    let base = valid_summary();
    assert!(base.verify());
    let mutators: [fn(&mut VtxIdlePowerWarmDisplaySummary); 36] = [
        |s| s.arena_bytes_mid = 4096,
        |s| s.all_4_simultaneous = false,
        |s| s.ovmf_storage_host_apic = s.power_host_apic,
        |s| s.warm_display_host_apic = s.linux_interactive_host_apic,
        |s| s.interactive_vpid = 0,
        |s| s.ovmf_vpid = s.interactive_vpid,
        |s| s.interactive_ok = false,
        |s| s.ovmf_ok = false,
        |s| s.ovmf_pid = 4002,
        |s| s.interactive_p99_us = 0,
        |s| s.interactive_p99_us = 8_333,
        |s| s.interactive_budget_violations = 1,
        |s| s.logical_threads_audited = 16,
        |s| s.power_transitions_ok = 99,
        |s| s.dedicated_reconciles_ok = 99,
        |s| s.live_stale_pstate_cores = 1,
        |s| s.parked_smt_wake_storms = 1,
        |s| s.parked_smt_attempts_blocked = 99,
        |s| s.max_idle_delta_mw = VTX_DEFAULT_IDLE_DELTA_BUDGET_MW + 1,
        |s| s.storage_reads_ok = 99,
        |s| s.max_hypercalls_per_read = VTX_MAX_HYPERCALLS_PER_STORAGE_READ + 1,
        |s| s.spin_poll_storms_rejected = 49,
        |s| s.leaked_storage_guests = 1,
        |s| s.warm_fork_cycles_ok = 99,
        |s| s.legacy_self_launched_ok = 9,
        |s| s.secret_collisions = 1,
        |s| s.stale_cookie_replays_rejected = 99,
        |s| s.missing_font_frames = 1,
        |s| s.missing_font_frames_blocked = 19,
        |s| s.max_prepared_click_us = VTX_PREPARED_CLICK_SLA_US,
        |s| s.total_click_disk_reads = 1,
        |s| s.leaked_warm_slots = 1,
        |s| s.total_invalid_probes_rejected = 999,
        |s| s.prefix_json_preserved_ok = false,
        |s| s.crnvtx32_receipt_ok = false,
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
fn bench_vtx_idle_power_warm_display_gate_abab_throughput() {
    assert_counting_alloc_live();
    const ITERS: usize = 15_000;
    let key = sample_key();
    let base_cookie = sample_base_cookie();
    let base_seed = sample_base_seed();
    let telem = sample_telemetry();
    let sum = valid_summary();

    let run_zero_alloc = || -> (u128, usize, u64) {
        let pwr =
            VtxCoreIdlePstateReconciler::new(32, 9_500, VTX_DEFAULT_IDLE_DELTA_BUDGET_MW).unwrap();
        let mut stor = VtxStoragePathExitBudgetGate::new();
        stor.register_guest(10, GuestStorageKind::LinuxDirect, 65_536)
            .unwrap();
        let mut warm = VtxWarmDisplayForkGate::new(key, base_cookie, base_seed).unwrap();
        let sec = warm
            .fork_display_container(WarmForkRequest {
                container_id: 10,
                mode: DisplayLaunchMode::PreWarmedSharedBase,
                font_manifest_crc32: 0xFACE_0032,
                fonts_loaded_before_map: true,
                prepared_click_us: 9_200,
                click_disk_reads: 0,
            })
            .unwrap();
        let mut sealer = CrnVtx32ReceiptSealer::new(key).unwrap();
        let mut rcpt = [0u8; CRNVTX32_RECEIPT_BYTES];
        let mut pbuf = [0u8; 256];
        let mut jbuf = [0u8; 2048];
        let mut checksum = 0x3232_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 0..ITERS as u64 {
                let pn = pwr.append_status_json_into(&mut pbuf, 0).unwrap();
                let bytes = stor
                    .audit_storage_read(StorageReadAudit {
                        guest_id: 10,
                        lba: (i & 63) * 8,
                        sectors: 8,
                        hypercalls_used: 2,
                        blocking_wait_used: true,
                    })
                    .unwrap();
                warm.verify_container_cookie(10, &sec.display_cookie)
                    .unwrap();
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let info = sealer.verify_receipt_noalloc(&rcpt).unwrap();
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ (pn as u64)
                    ^ bytes
                    ^ u64::from(info.power_transitions_ok)
                    ^ (jn as u64);
            }
        });
        black_box(checksum);
        (t0.elapsed().as_nanos(), allocs, checksum)
    };

    let run_naive_alloc = || -> (u128, usize, u64) {
        let pwr =
            VtxCoreIdlePstateReconciler::new(32, 9_500, VTX_DEFAULT_IDLE_DELTA_BUDGET_MW).unwrap();
        let mut stor = VtxStoragePathExitBudgetGate::new();
        stor.register_guest(10, GuestStorageKind::LinuxDirect, 65_536)
            .unwrap();
        let mut warm = VtxWarmDisplayForkGate::new(key, base_cookie, base_seed).unwrap();
        let sec = warm
            .fork_display_container(WarmForkRequest {
                container_id: 10,
                mode: DisplayLaunchMode::PreWarmedSharedBase,
                font_manifest_crc32: 0xFACE_0032,
                fonts_loaded_before_map: true,
                prepared_click_us: 9_200,
                click_disk_reads: 0,
            })
            .unwrap();
        let mut sealer = CrnVtx32ReceiptSealer::new(key).unwrap();
        let mut checksum = 0x3232_1234_5678_9ABCu64;

        let t0 = Instant::now();
        let (allocs, _, _, ()) = measure_allocs(|| {
            for i in 0..ITERS as u64 {
                let mut pbuf = vec![0u8; 256];
                let pn = pwr.append_status_json_into(&mut pbuf, 0).unwrap();
                let bytes = stor
                    .audit_storage_read(StorageReadAudit {
                        guest_id: 10,
                        lba: (i & 63) * 8,
                        sectors: 8,
                        hypercalls_used: 2,
                        blocking_wait_used: true,
                    })
                    .unwrap();
                warm.verify_container_cookie(10, &sec.display_cookie)
                    .unwrap();
                let mut rcpt = [0u8; CRNVTX32_RECEIPT_BYTES];
                sealer.encode_receipt_into(&telem, &mut rcpt).unwrap();
                let rcpt_vec = rcpt.to_vec();
                let info = verify_crnvtx32_receipt_noalloc(&key, &rcpt_vec).unwrap();
                let mut jbuf = vec![0u8; 2048];
                let jn = sum.write_json_into(&mut jbuf).unwrap();
                let json_owned = String::from_utf8(jbuf[..jn].to_vec()).unwrap();
                checksum = checksum.rotate_left(7)
                    ^ (pn as u64)
                    ^ bytes
                    ^ u64::from(info.power_transitions_ok)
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
        "Phase 32 ABAB ({ITERS} cycles x 6 ops [CoreIdleJSON+StorageAudit+WarmCookie+CRNVTX32 AEAD+SummaryJSON], checksum=0x{a1_ck:016x}): zero-alloc A=({a1_ns}ns/{a2_ns}ns, {a_avg:.1}ns/cycle, allocs={a1_al}/{a2_al}) vs naive-alloc B=({b1_ns}ns/{b2_ns}ns, {b_avg:.1}ns/cycle, allocs={b1_al}/{b2_al}), speedup={speedup:.2}x"
    );
    assert!(
        speedup > 1.05,
        "expected zero-alloc speedup > 1.05x, got {speedup:.2}x"
    );
}
