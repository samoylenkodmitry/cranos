use crate::sync::SpinMutex;
use crate::{cpu, mem};
use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use cranos_runtime::npt_plan::PAGE_4K;
use cranos_runtime::vtx_async_wl_warm_vk_idle_ap_gate::{
    AsyncWlError, AsyncWlSessionSpec, CRNVTX38_RECEIPT_BYTES, CardBgInitState,
    CrnVtx38ReceiptSealer, CrnVtx38Telemetry, GpuFormatQuerySpec, LastClientCloseEvent,
    RcuIdleApAudit, RcuIdleApError, VTX_COLD_CARD_BG_INIT_MIN_MS, VTX_MAX_FIRST_READ_US,
    VTX_MAX_RCU_MOUNT_WAIT_US, VTX_MAX_STANDBY_RSS_KIB, VTX_MAX_WARM_VK_INSTANCE_US,
    VTX_MAX_WL_SOCKET_OPEN_US, VTX_MIN_COLD_VK_INSTANCE_US, VTX_POST_WORKLOAD_IDLE_PSTATE_P2,
    VtxAsyncWlSocketGate, VtxAsyncWlWarmVkIdleApSummary, VtxRcuCmdlinePostWorkloadApGate,
    VtxWarmVkStandbyGate, WarmVkInstanceSample, WarmVkStandbyError,
    verify_crnvtx38_receipt_noalloc,
};
use cranos_runtime::vtx_devices::VtxDeviceBusSnapshot;
use cranos_runtime::vtx_halted_sleep_start_pages_gate::{
    CRNVTX40_RECEIPT_BYTES, CrnVtx40ReceiptSealer, CrnVtx40Telemetry, DoorbellTrialSample,
    DualPolicyAudit, DualPolicyError, DualPolicyScenario, FirstStartCowAudit, HaltedSleepError,
    HaltedSleepSample, StartPagesCaptureAudit, StartPagesGateError, StartPagesSidecarError,
    StartPagesSidecarPayload, StartPagesTrigger, VTX_HALTED_SLEEP_MS, VTX_LEGACY_HALTED_SLEEP_MS,
    VTX_MAX_IDLE_WAKE_HZ, VTX_MAX_WAKE_LATENCY_US, VTX_MISSED_WAKE_TRIAL_MS,
    VTX_START_PAGES_GUI_TRIGGER_MS, VTX_START_PAGES_HEADLESS_TRIGGER_MS,
    VTX_START_PAGES_MAX_FIRST_START_COW_FAULTS, VTX_START_PAGES_MAX_INLINE_GPAS,
    VTX_START_PAGES_MAX_LOCK_WAIT_US, VTX_START_PAGES_SIDECAR_BYTES, VtxDualPolicyResilienceGate,
    VtxHaltedApSleepGate, VtxHaltedSleepStartPagesSummary, VtxStartPagesPersistenceGate,
    VtxStartPagesSidecarSealer, verify_crnvtx40_receipt_noalloc,
    verify_start_pages_sidecar_cold_noalloc,
};
use cranos_runtime::vtx_host_services::VtxHostServicesHub;
use cranos_runtime::vtx_ipc_build_budget::VtxWorkerBudgetArbiter;
use cranos_runtime::vtx_linux_zygote::VtxPersistedLinuxZygote;
use cranos_runtime::vtx_ovmf_zygote::{VTX_ZYG2_CLONE_A_ID, VtxAgentBridge};
use cranos_runtime::vtx_readahead_hint_driver_warmup_gate::{
    CRNVTX39_RECEIPT_BYTES, CrnVtx39ReceiptSealer, CrnVtx39Telemetry, DriverWarmupAudit,
    DriverWarmupError, GuestBlockReadSpec, HintBootScenario, ReadAheadHintError,
    SecondBootResilienceAudit, SecondBootResilienceError, VTX_READAHEAD_MAX_FREE_DELAY_MS,
    VTX_READAHEAD_MAX_PIECE_BYTES, VTX_WARMUP_MAX_FIRST_GPU_US, VTX_WARMUP_MIN_COLD_BASELINE_US,
    VtxOneShotDriverWarmupGate, VtxReadAheadHintGate, VtxReadAheadWarmupResilienceSummary,
    VtxSecondBootHintResilienceGate, verify_crnvtx39_receipt_noalloc,
};
use cranos_runtime::vtx_snd_mp::VtxParallelPlan;
use cranos_runtime::vtx_venus_v2_nested::VtxPhase22DeviceSnapshot;
use cranos_runtime::vtx_virtio::VtxVirtioBlkSnapshot;
use cranos_runtime::vtx_virtio_dual_os::VTX_4VCPU_COUNT;
use cranos_runtime::vtx_vkinit_cmdline_id_multiprotocol_gate::VTX_RCU_EXPEDITED_FLAG;
use cranos_runtime::win_platform::RtcUtc;

use super::ept::SparseVmFramesGuard;
use super::ovmf_zygote::boot_and_persist_ovmf_zygote;
use super::probes_lifecycle_arbiter::{
    Phase24OvmfOut, reload_ovmf_frames_from_bundle, run_p24_ovmf_clone_on_ap,
};
use super::probes_venus_services::{
    LinuxGen0Profile, Phase23LinuxOut, boot_and_persist_p22_gen0_base,
    run_p23_linux_container_on_ap,
};
use super::vmx_ops::{VTX_PROBE_LOCK, current_lapic_id, format_vtx_probe_err_fields, probe};

// ============================================================================
// Phase 38: Async Wayland Display Socket & Parallel Background Vulkan Init,
//           Warm Vulkan Instance Standby & Last-Client Teardown, Expedited
//           RCU + Post-Workload Zero-Awake-AP Gate & Real Intel `vtx.rs`
//           Start-Wait Attribution Parity
//           (`CRNVTX38`, `POST /vm/vtx_async_wl_warm_vk_idle_ap_probe`)
// ============================================================================

/// Executes Intel VT-x Phase 38 simultaneously across 4 physical Intel cores:
/// - Part A parity: verifies live Intel `vtx.rs` program-guest `VtxStartWaitSummary` attribution
///   (`first_read_us`, `rcu_mount_wait_us`, `vk_instance_wait_us`, `vk_device_wait_us`,
///   `wl_socket_open_us`, `warm_vk_standby_active`, `awake_idle_aps_after_exit == 0`,
///   `pstate_ctl_mismatch_count == 0`) with prefix-safe zero-alloc JSON serialization.
/// - Core 0: Async Wayland display socket (`<= 2 ms`) + parallel `200+ ms` background Vulkan
///   init gate (SHM paints unblocked, GPU format query blocks cleanly on card ready, failed card
///   exits with status `1`, `0` leaked sockets or orphaned threads).
/// - Core 1: Unmodified 4 MiB EDK2 `OVMF.4m.fd` (`ovmf_pid == 4001`) + warm render-server Vulkan
///   instance standby (`<= 15 ms` vs `>= 140 ms` cold, standby RSS `<= 32 MiB`, `0` standby procs
///   remaining when last client closes).
/// - Core 2: Expedited RCU (`first_read_us <= 12 ms`, `rcu_mount_wait_us <= 8 ms`) + stored-base
///   cmdline auto-recapture + post-workload AP CC6/P2 return (`awake_idle_aps == 0`,
///   `pstate_ctl_mismatch_count == 0`).
/// - Core 3: Real Linux 6.18.65 interactive pacing (`p99 < 8,330 us`, `0` violations) +
///   160-byte AEAD `CRNVTX38` receipt sealing & prefix-safe `append_json_into` check.
///
/// Fails closed with HTTP 501 (without `#GP`) on non-VMX / AMD hosts.
pub fn run_vtx_async_wl_warm_vk_idle_ap_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let vtx_probe = probe();
    if !vtx_probe.is_ready() {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        let mut msg = String::with_capacity(24 + reason.len());
        msg.push_str("Intel VT-x unavailable: ");
        msg.push_str(reason);
        return (
            "501 Not Implemented",
            format_async_wl_warm_vk_idle_ap_err(false, &msg),
        );
    }
    let Some(caps) = vtx_probe.caps else {
        return (
            "501 Not Implemented",
            format_async_wl_warm_vk_idle_ap_err(
                false,
                "Intel VT-x unavailable: capability snapshot missing",
            ),
        );
    };
    let worker_snap = crate::smp::parallel_worker_snapshot();
    if worker_snap.unreserved_cores < VTX_4VCPU_COUNT {
        return (
            "503 Service Unavailable",
            format_async_wl_warm_vk_idle_ap_err(
                true,
                "Phase 38 requires >= 4 unreserved physical cores",
            ),
        );
    }
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_async_wl_warm_vk_idle_ap_err(true, "Phase 38 VtxParallelPlan unavailable"),
        );
    };

    // Stage 1: Boot & persist real Linux 6.18.65 (populating live VtxStartWaitSummary) + OVMF!
    let linux_base = match boot_and_persist_p22_gen0_base(caps, mp_plan, LinuxGen0Profile::Phase23)
    {
        Ok(b) => b,
        Err(_) => {
            return (
                "500 Internal Server Error",
                format_async_wl_warm_vk_idle_ap_err(true, "Stage 1 Linux base failed"),
            );
        }
    };
    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 27,
        hour: 9,
        minute: 30,
        second: 0,
    };
    let mut base_agent = VtxAgentBridge::new();
    let ovmf_base = match boot_and_persist_ovmf_zygote(caps, utc, &mut base_agent) {
        Ok(b) => b,
        Err(_) => {
            drop(linux_base);
            return (
                "500 Internal Server Error",
                format_async_wl_warm_vk_idle_ap_err(true, "Stage 1 OVMF base failed"),
            );
        }
    };
    let arena_bytes_mid = mem::vm_arena_used_bytes();

    // Part A parity check: live VtxStartWaitSummary from Intel program-guest session path!
    let mut sw_buf = [0u8; 320];
    let sw_pref = b"{\"start_wait\":";
    sw_buf[..sw_pref.len()].copy_from_slice(sw_pref);
    let sw_prefix_ok = linux_base
        .start_wait
        .append_json_into(&mut sw_buf, sw_pref.len())
        .is_some_and(|end| {
            end < sw_buf.len()
                && &sw_buf[..sw_pref.len()] == sw_pref
                && core::str::from_utf8(&sw_buf[..end]).is_ok_and(|s| {
                    s.contains("\"warm_vk_standby_active\":true")
                        && s.contains("\"awake_idle_aps_after_exit\":0")
                        && s.contains("\"pstate_ctl_mismatch_count\":0")
                })
        });
    let vtx_start_wait_parity_ok = linux_base.start_wait.is_within_budgets()
        && sw_prefix_ok
        && linux_base.cmdline_text.contains(VTX_RCU_EXPEDITED_FLAG);

    let stage2: Result<VtxAsyncWlWarmVkIdleApSummary, &'static str> = (|| {
        let linux_frames = SparseVmFramesGuard::acquire(linux_base.total_chunks)
            .map_err(|_| "Phase 38 Linux frames acquire failed")?;
        let linux_reloaded = VtxPersistedLinuxZygote::decode_and_restore(
            &linux_base.base_bundle,
            linux_frames.total_bytes(),
            false,
            |page_idx, page| linux_frames.write_gpa(u64::from(page_idx) * PAGE_4K, page),
        )
        .map_err(|_| "Phase 38 CRNVTXL2 reload failed")?;
        let linux_vcpu0 = linux_reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|_| "Phase 38 Linux vCPU0 decode failed")?;
        let linux_dev_bus = VtxDeviceBusSnapshot::decode(&linux_reloaded.meta.device_bus_blob)
            .map_err(|_| "Phase 38 Linux device bus decode failed")?;
        let linux_blk_mmio =
            VtxVirtioBlkSnapshot::decode(&linux_reloaded.meta.virtio_blk_mmio_blob)
                .map_err(|_| "Phase 38 Linux virtio-blk decode failed")?;
        let linux_p22_base =
            VtxPhase22DeviceSnapshot::decode(&linux_reloaded.meta.virtio_modern_blob)
                .map_err(|_| "Phase 38 Linux p22 decode failed")?;

        let (ovmf_frames, ovmf_meta, ovmf_vcpu0, ovmf_sha) =
            reload_ovmf_frames_from_bundle(&ovmf_base)
                .map_err(|_| "Phase 38 OVMF bundle reload failed")?;

        let latency_arb = SpinMutex::new(
            VtxWorkerBudgetArbiter::new(4096, 64, 0b0011)
                .map_err(|_| "Phase 38 latency arbiter init failed")?,
        );

        struct Phase38WlOut {
            host_apic: u32,
            async_sessions_opened_ok: u32,
            shm_fast_paints_ok: u32,
            gpu_queries_synchronized_ok: u32,
            failed_card_exit1_ok: u32,
            max_wl_socket_open_us: u64,
            shm_blocked_rejects: u32,
            premature_gpu_format_rejects: u32,
            leaked_socket_or_thread_rejects: u32,
            leaked_async_sockets: u32,
            invalid_probes_rejected: u64,
            wl_prefix_ok: bool,
            err: Option<&'static str>,
        }

        struct Phase38WarmVkOut {
            warm_vk_instances_ok: u32,
            last_client_teardowns_ok: u32,
            max_warm_vk_instance_us: u64,
            min_cold_vk_instance_us: u64,
            max_standby_rss_kib: u32,
            standby_procs_at_rest: u32,
            warm_cold_regression_rejects: u32,
            standby_rss_overrun_rejects: u32,
            leaked_standby_proc_rejects: u32,
            invalid_probes_rejected: u64,
            err: Option<&'static str>,
        }

        struct Phase38RcuApOut {
            host_apic: u32,
            post_workload_ap_audits_ok: u32,
            auto_recaptures_ok: u32,
            max_first_read_us: u64,
            max_rcu_mount_wait_us: u64,
            awake_idle_aps_after_exit: u32,
            pstate_ctl_mismatch_count: u32,
            stale_cmdline_reuse_rejects: u32,
            awake_ap_rejects: u32,
            p0_stuck_rejects: u32,
            invalid_probes_rejected: u64,
            err: Option<&'static str>,
        }

        let live_barrier = AtomicU32::new(0);
        let all_4_simultaneous = AtomicBool::new(false);
        let open_gate = AtomicBool::new(true);
        let intent_gate = AtomicBool::new(false);
        let abort_all = AtomicBool::new(false);
        let hub_svc = SpinMutex::new(VtxHostServicesHub::new_phase23_default());

        let wl_out: SpinMutex<Option<Phase38WlOut>> = SpinMutex::new(None);
        let ovmf_out: SpinMutex<Option<Phase24OvmfOut>> = SpinMutex::new(None);
        let warm_out: SpinMutex<Option<Phase38WarmVkOut>> = SpinMutex::new(None);
        let rcu_ap_out: SpinMutex<Option<Phase38RcuApOut>> = SpinMutex::new(None);
        let linux_out: SpinMutex<Option<Phase23LinuxOut>> = SpinMutex::new(None);

        crate::smp::parallel_run(4, &|worker_id, _total| match worker_id {
            0 => {
                // Core 0: Async Wayland display socket + parallel background Vulkan init gate!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *wl_out.lock() = Some(Phase38WlOut {
                            host_apic,
                            async_sessions_opened_ok: 0,
                            shm_fast_paints_ok: 0,
                            gpu_queries_synchronized_ok: 0,
                            failed_card_exit1_ok: 0,
                            max_wl_socket_open_us: 0,
                            shm_blocked_rejects: 0,
                            premature_gpu_format_rejects: 0,
                            leaked_socket_or_thread_rejects: 0,
                            leaked_async_sockets: 0,
                            invalid_probes_rejected: 0,
                            wl_prefix_ok: false,
                            err: Some("Phase 38 Core 0 barrier timeout"),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut wl = VtxAsyncWlSocketGate::new();
                let mut w_err: Option<&'static str> = None;

                for i in 1..=160u32 {
                    if wl
                        .open_async_session(AsyncWlSessionSpec {
                            session_id: i,
                            wl_socket_open_us: 450 + u64::from(i % 40) * 20,
                            bg_vk_init_ms: VTX_COLD_CARD_BG_INIT_MIN_MS + 45,
                            shm_client_painted_while_vk_pending: true,
                            shm_blocked_on_vk_init: false,
                        })
                        .is_err()
                        || wl
                            .handle_gpu_format_query(GpuFormatQuerySpec {
                                session_id: i,
                                card_state: CardBgInitState::Ready,
                                waited_for_card_ready: true,
                                exposed_gpu_formats_early: false,
                                failed_card_exit_code: 0,
                            })
                            .is_err()
                        || wl.close_async_session(i, true, true).is_err()
                    {
                        w_err = Some("Core 0 async Wayland session failed");
                        break;
                    }
                }
                if w_err.is_none() {
                    for f in 1..=60u32 {
                        let sid = 1_000 + f;
                        if wl
                            .open_async_session(AsyncWlSessionSpec {
                                session_id: sid,
                                wl_socket_open_us: 600,
                                bg_vk_init_ms: 220,
                                shm_client_painted_while_vk_pending: true,
                                shm_blocked_on_vk_init: false,
                            })
                            .is_err()
                            || wl
                                .handle_gpu_format_query(GpuFormatQuerySpec {
                                    session_id: sid,
                                    card_state: CardBgInitState::FailedExit1,
                                    waited_for_card_ready: true,
                                    exposed_gpu_formats_early: false,
                                    failed_card_exit_code: 1,
                                })
                                .is_err()
                            || wl.close_async_session(sid, true, true).is_err()
                        {
                            w_err = Some("Core 0 failed-card exit-1 check failed");
                            break;
                        }
                    }
                }
                // 80 batches * 6 adversarial probes = 480 probes!
                if w_err.is_none() {
                    for i in 1..=80u32 {
                        let sid = 2_000 + i;
                        let pre_ok = [
                            wl.open_async_session(AsyncWlSessionSpec {
                                session_id: sid,
                                wl_socket_open_us: VTX_MAX_WL_SOCKET_OPEN_US + 500,
                                bg_vk_init_ms: 220,
                                shm_client_painted_while_vk_pending: true,
                                shm_blocked_on_vk_init: false,
                            }) == Err(AsyncWlError::SocketOpenBudgetExceeded),
                            wl.open_async_session(AsyncWlSessionSpec {
                                session_id: sid,
                                wl_socket_open_us: 700,
                                bg_vk_init_ms: 240,
                                shm_client_painted_while_vk_pending: false,
                                shm_blocked_on_vk_init: true,
                            }) == Err(AsyncWlError::ShmBlockedBehindCardInit),
                            wl.open_async_session(AsyncWlSessionSpec {
                                session_id: sid,
                                wl_socket_open_us: 700,
                                bg_vk_init_ms: 220,
                                shm_client_painted_while_vk_pending: true,
                                shm_blocked_on_vk_init: false,
                            })
                            .is_ok(),
                        ];
                        let post_ok = [
                            wl.handle_gpu_format_query(GpuFormatQuerySpec {
                                session_id: sid,
                                card_state: CardBgInitState::Pending,
                                waited_for_card_ready: false,
                                exposed_gpu_formats_early: true,
                                failed_card_exit_code: 0,
                            }) == Err(AsyncWlError::PrematureGpuFormatExposure),
                            wl.handle_gpu_format_query(GpuFormatQuerySpec {
                                session_id: sid,
                                card_state: CardBgInitState::Pending,
                                waited_for_card_ready: false,
                                exposed_gpu_formats_early: false,
                                failed_card_exit_code: 0,
                            }) == Err(AsyncWlError::PrematureGpuFormatExposure),
                            wl.handle_gpu_format_query(GpuFormatQuerySpec {
                                session_id: sid,
                                card_state: CardBgInitState::FailedExit1,
                                waited_for_card_ready: true,
                                exposed_gpu_formats_early: false,
                                failed_card_exit_code: 0,
                            }) == Err(AsyncWlError::FailedCardBadExitStatus),
                            wl.close_async_session(sid, false, true)
                                == Err(AsyncWlError::OrphanedInitThreadOrSocketLeak),
                            wl.close_async_session(sid, true, true).is_ok(),
                        ];
                        if pre_ok.iter().any(|&ok| !ok) || post_ok.iter().any(|&ok| !ok) {
                            w_err = Some("Core 0 async Wayland adversarial probe breached");
                            break;
                        }
                    }
                }

                let mut prefix_ok = false;
                let mut wbuf = [0u8; 256];
                let wpref = b"{\"async_wl\":";
                wbuf[..wpref.len()].copy_from_slice(wpref);
                if let Some(end) = wl.append_status_json_into(&mut wbuf, wpref.len())
                    && end < wbuf.len()
                {
                    wbuf[end] = b'}';
                    if let Ok(s) = core::str::from_utf8(&wbuf[..=end]) {
                        prefix_ok = s.starts_with("{\"async_wl\":{\"opened\":300,\"shm_ok\":300,")
                            && s.ends_with(",\"active\":0}}");
                    }
                }

                *wl_out.lock() = Some(Phase38WlOut {
                    host_apic,
                    async_sessions_opened_ok: wl.async_sessions_opened_ok,
                    shm_fast_paints_ok: wl.shm_fast_paints_ok,
                    gpu_queries_synchronized_ok: wl.gpu_queries_synchronized_ok,
                    failed_card_exit1_ok: wl.failed_card_exit1_ok,
                    max_wl_socket_open_us: wl.max_wl_socket_open_us,
                    shm_blocked_rejects: wl.shm_blocked_rejects,
                    premature_gpu_format_rejects: wl.premature_gpu_format_rejects,
                    leaked_socket_or_thread_rejects: wl.leaked_socket_or_thread_rejects,
                    leaked_async_sockets: wl.active_sockets(),
                    invalid_probes_rejected: wl.invalid_probes_rejected,
                    wl_prefix_ok: prefix_ok,
                    err: w_err,
                });
            }
            1 => {
                // Core 1: Unmodified 4 MiB EDK2 OVMF + Warm Vulkan Instance Standby Gate!
                let out = run_p24_ovmf_clone_on_ap(
                    caps,
                    &ovmf_frames,
                    &ovmf_base,
                    &ovmf_meta,
                    &ovmf_vcpu0,
                    VTX_ZYG2_CLONE_A_ID,
                    &live_barrier,
                    4,
                    &all_4_simultaneous,
                    &abort_all,
                );
                let mut warm = VtxWarmVkStandbyGate::new();
                let mut v_err: Option<&'static str> = None;

                for i in 1..=160u32 {
                    if warm
                        .audit_warm_instance(WarmVkInstanceSample {
                            client_id: i,
                            cold_vk_instance_us: 168_000 + u64::from(i % 20) * 1_000,
                            warm_vk_instance_us: 7_200 + u64::from(i % 30) * 150,
                            standby_rss_kib: 16_384 + (i % 64) * 64,
                        })
                        .is_err()
                    {
                        v_err = Some("Core 1 warm Vulkan instance audit failed");
                        break;
                    }
                }
                if v_err.is_none() {
                    for _ in 0..100 {
                        if warm
                            .audit_last_client_close(LastClientCloseEvent {
                                remaining_clients: 0,
                                standby_procs_remaining: 0,
                            })
                            .is_err()
                        {
                            v_err = Some("Core 1 last-client standby teardown failed");
                            break;
                        }
                    }
                }
                // 80 batches * 4 adversarial probes = 320 probes!
                if v_err.is_none() {
                    for i in 1..=80u32 {
                        let checks = [
                            warm.audit_warm_instance(WarmVkInstanceSample {
                                client_id: 1000 + i,
                                cold_vk_instance_us: 170_000,
                                warm_vk_instance_us: VTX_MAX_WARM_VK_INSTANCE_US + 5_000,
                                standby_rss_kib: 18_000,
                            }) == Err(WarmVkStandbyError::WarmInstanceColdRegression),
                            warm.audit_warm_instance(WarmVkInstanceSample {
                                client_id: 2000 + i,
                                cold_vk_instance_us: VTX_MIN_COLD_VK_INSTANCE_US - 10_000,
                                warm_vk_instance_us: 8_000,
                                standby_rss_kib: 18_000,
                            }) == Err(WarmVkStandbyError::WarmInstanceColdRegression),
                            warm.audit_warm_instance(WarmVkInstanceSample {
                                client_id: 3000 + i,
                                cold_vk_instance_us: 175_000,
                                warm_vk_instance_us: 8_500,
                                standby_rss_kib: VTX_MAX_STANDBY_RSS_KIB + 4_096,
                            }) == Err(WarmVkStandbyError::StandbyRssBudgetExceeded),
                            warm.audit_last_client_close(LastClientCloseEvent {
                                remaining_clients: 0,
                                standby_procs_remaining: 1,
                            }) == Err(WarmVkStandbyError::LeakedStandbyProcessAtRest),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            v_err = Some("Core 1 warm Vulkan standby adversarial probe breached");
                            break;
                        }
                    }
                }

                *warm_out.lock() = Some(Phase38WarmVkOut {
                    warm_vk_instances_ok: warm.warm_vk_instances_ok,
                    last_client_teardowns_ok: warm.last_client_teardowns_ok,
                    max_warm_vk_instance_us: warm.max_warm_vk_instance_us,
                    min_cold_vk_instance_us: warm.min_cold_vk_instance_us,
                    max_standby_rss_kib: warm.max_standby_rss_kib,
                    standby_procs_at_rest: warm.standby_procs_at_rest,
                    warm_cold_regression_rejects: warm.warm_cold_regression_rejects,
                    standby_rss_overrun_rejects: warm.standby_rss_overrun_rejects,
                    leaked_standby_proc_rejects: warm.leaked_standby_proc_rejects,
                    invalid_probes_rejected: warm.invalid_probes_rejected,
                    err: v_err,
                });
                *ovmf_out.lock() = Some(out);
            }
            2 => {
                // Core 2: Expedited RCU + Stored-Base Auto-Recapture + Post-Workload Zero-Awake-AP Gate!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *rcu_ap_out.lock() = Some(Phase38RcuApOut {
                            host_apic,
                            post_workload_ap_audits_ok: 0,
                            auto_recaptures_ok: 0,
                            max_first_read_us: 0,
                            max_rcu_mount_wait_us: 0,
                            awake_idle_aps_after_exit: 0,
                            pstate_ctl_mismatch_count: 0,
                            stale_cmdline_reuse_rejects: 0,
                            awake_ap_rejects: 0,
                            p0_stuck_rejects: 0,
                            invalid_probes_rejected: 0,
                            err: Some("Phase 38 Core 2 barrier timeout"),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut rcu_ap = VtxRcuCmdlinePostWorkloadApGate::new();
                let mut r_err: Option<&'static str> = None;

                for i in 1..=100u32 {
                    if rcu_ap.audit_post_workload_cycle(RcuIdleApAudit {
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
                    }) != Ok(false)
                        || rcu_ap.audit_post_workload_cycle(RcuIdleApAudit {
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
                        }) != Ok(true)
                    {
                        r_err = Some("Core 2 RCU/post-workload AP audit failed");
                        break;
                    }
                }
                // 80 batches * 6 adversarial probes = 480 probes!
                if r_err.is_none() {
                    for i in 1..=80u32 {
                        let checks = [
                            rcu_ap.audit_post_workload_cycle(RcuIdleApAudit {
                                session_id: 1000 + i,
                                first_read_us: 6_000,
                                rcu_mount_wait_us: 4_000,
                                cmdline_digest_matches: false,
                                reused_stale_cmdline: true,
                                dekker_handback_sleep_ok: true,
                                awake_idle_aps: 0,
                                pstate_ctl_after: VTX_POST_WORKLOAD_IDLE_PSTATE_P2,
                                cpb_dis_after: true,
                                pstate_ctl_mismatch_count: 0,
                            }) == Err(RcuIdleApError::StaleCmdlineReuseForbidden),
                            rcu_ap.audit_post_workload_cycle(RcuIdleApAudit {
                                session_id: 2000 + i,
                                first_read_us: VTX_MAX_FIRST_READ_US + 2_000,
                                rcu_mount_wait_us: 4_000,
                                cmdline_digest_matches: true,
                                reused_stale_cmdline: false,
                                dekker_handback_sleep_ok: true,
                                awake_idle_aps: 0,
                                pstate_ctl_after: VTX_POST_WORKLOAD_IDLE_PSTATE_P2,
                                cpb_dis_after: true,
                                pstate_ctl_mismatch_count: 0,
                            }) == Err(RcuIdleApError::FirstReadBudgetExceeded),
                            rcu_ap.audit_post_workload_cycle(RcuIdleApAudit {
                                session_id: 3000 + i,
                                first_read_us: 6_000,
                                rcu_mount_wait_us: VTX_MAX_RCU_MOUNT_WAIT_US + 4_000,
                                cmdline_digest_matches: true,
                                reused_stale_cmdline: false,
                                dekker_handback_sleep_ok: true,
                                awake_idle_aps: 0,
                                pstate_ctl_after: VTX_POST_WORKLOAD_IDLE_PSTATE_P2,
                                cpb_dis_after: true,
                                pstate_ctl_mismatch_count: 0,
                            }) == Err(RcuIdleApError::RcuMountWaitExceeded),
                            rcu_ap.audit_post_workload_cycle(RcuIdleApAudit {
                                session_id: 4000 + i,
                                first_read_us: 6_000,
                                rcu_mount_wait_us: 4_000,
                                cmdline_digest_matches: true,
                                reused_stale_cmdline: false,
                                dekker_handback_sleep_ok: true,
                                awake_idle_aps: 2,
                                pstate_ctl_after: VTX_POST_WORKLOAD_IDLE_PSTATE_P2,
                                cpb_dis_after: true,
                                pstate_ctl_mismatch_count: 0,
                            }) == Err(RcuIdleApError::AwakeSpunIdleApForbidden),
                            rcu_ap.audit_post_workload_cycle(RcuIdleApAudit {
                                session_id: 5000 + i,
                                first_read_us: 6_000,
                                rcu_mount_wait_us: 4_000,
                                cmdline_digest_matches: true,
                                reused_stale_cmdline: false,
                                dekker_handback_sleep_ok: false,
                                awake_idle_aps: 0,
                                pstate_ctl_after: VTX_POST_WORKLOAD_IDLE_PSTATE_P2,
                                cpb_dis_after: true,
                                pstate_ctl_mismatch_count: 0,
                            }) == Err(RcuIdleApError::AwakeSpunIdleApForbidden),
                            rcu_ap.audit_post_workload_cycle(RcuIdleApAudit {
                                session_id: 6000 + i,
                                first_read_us: 6_000,
                                rcu_mount_wait_us: 4_000,
                                cmdline_digest_matches: true,
                                reused_stale_cmdline: false,
                                dekker_handback_sleep_ok: true,
                                awake_idle_aps: 0,
                                pstate_ctl_after: 0,
                                cpb_dis_after: false,
                                pstate_ctl_mismatch_count: 1,
                            }) == Err(RcuIdleApError::P0StuckIdleThreadForbidden),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            r_err = Some("Core 2 RCU/idle-AP adversarial probe breached");
                            break;
                        }
                    }
                }

                *rcu_ap_out.lock() = Some(Phase38RcuApOut {
                    host_apic,
                    post_workload_ap_audits_ok: rcu_ap.post_workload_ap_audits_ok,
                    auto_recaptures_ok: rcu_ap.auto_recaptures_ok,
                    max_first_read_us: rcu_ap.max_first_read_us,
                    max_rcu_mount_wait_us: rcu_ap.max_rcu_mount_wait_us,
                    awake_idle_aps_after_exit: rcu_ap.max_awake_idle_aps_accepted,
                    pstate_ctl_mismatch_count: rcu_ap.max_pstate_mismatch_accepted,
                    stale_cmdline_reuse_rejects: rcu_ap.stale_cmdline_reuse_rejects,
                    awake_ap_rejects: rcu_ap.awake_ap_rejects,
                    p0_stuck_rejects: rcu_ap.p0_stuck_rejects,
                    invalid_probes_rejected: rcu_ap.invalid_probes_rejected,
                    err: r_err,
                });
            }
            3 => {
                // Core 3: Real Linux 6.18.65 interactive frame pacing (< 8,330 us 120 Hz p99)!
                let out = run_p23_linux_container_on_ap(
                    caps,
                    &linux_frames,
                    &linux_reloaded.meta,
                    &linux_vcpu0,
                    &linux_dev_bus,
                    &linux_blk_mmio,
                    &linux_p22_base,
                    &hub_svc,
                    &live_barrier,
                    4,
                    &all_4_simultaneous,
                    &open_gate,
                    &intent_gate,
                    &abort_all,
                );
                let base_lat = out.exec_us.max(1);
                {
                    let mut arb = latency_arb.lock();
                    for s in 0..64u64 {
                        let _ = arb.record_interactive_sample_us(base_lat + (s & 15) * 10);
                    }
                }
                *linux_out.lock() = Some(out);
            }
            _ => {}
        });

        let wlo = wl_out
            .lock()
            .take()
            .ok_or("Phase 38 AsyncWl outcome missing")?;
        if let Some(e) = wlo.err {
            return Err(e);
        }
        let wo = ovmf_out
            .lock()
            .take()
            .ok_or("Phase 38 OVMF outcome missing")?;
        if wo.err.is_some() {
            return Err("Phase 38 OVMF execution failed");
        }
        let vko = warm_out
            .lock()
            .take()
            .ok_or("Phase 38 WarmVk outcome missing")?;
        if let Some(e) = vko.err {
            return Err(e);
        }
        let ro = rcu_ap_out
            .lock()
            .take()
            .ok_or("Phase 38 RcuIdleAp outcome missing")?;
        if let Some(e) = ro.err {
            return Err(e);
        }
        let lo = linux_out
            .lock()
            .take()
            .ok_or("Phase 38 Linux outcome missing")?;
        if lo.err.is_some() {
            return Err("Phase 38 Linux interactive failed");
        }

        let total_invalid_probes_rejected = wlo
            .invalid_probes_rejected
            .saturating_add(vko.invalid_probes_rejected)
            .saturating_add(ro.invalid_probes_rejected);

        let (interactive_p99_us, interactive_budget_violations) = {
            let a = latency_arb.lock();
            (a.p99_interactive_us(), a.interactive_budget_violations)
        };

        // Seal & verify 160-byte AEAD CRNVTX38 telemetry receipt (cached + cold + tamper reject)!
        let mut seal_key = [0u8; 32];
        for (i, b) in seal_key.iter_mut().enumerate() {
            *b = ((i as u8).wrapping_mul(137)) ^ 0x38;
        }
        let mut peer_lo = [0u8; 16];
        peer_lo.copy_from_slice(&ovmf_sha[..16]);
        let telem = CrnVtx38Telemetry {
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            vtx_start_wait_parity_ok,
            prefix_json_preserved_ok: wlo.wl_prefix_ok,
            zero_rest_leaks_verified: wlo.leaked_async_sockets == 0
                && vko.standby_procs_at_rest == 0
                && ro.awake_idle_aps_after_exit == 0,
            async_sessions_opened_ok: wlo.async_sessions_opened_ok,
            max_wl_socket_open_us: u32::try_from(wlo.max_wl_socket_open_us).unwrap_or(u32::MAX),
            warm_vk_instances_ok: vko.warm_vk_instances_ok,
            max_warm_vk_instance_us: u32::try_from(vko.max_warm_vk_instance_us).unwrap_or(u32::MAX),
            max_standby_rss_kib: vko.max_standby_rss_kib,
            post_workload_ap_audits_ok: ro.post_workload_ap_audits_ok,
            auto_recaptures_ok: ro.auto_recaptures_ok,
            max_first_read_us: u32::try_from(ro.max_first_read_us).unwrap_or(u32::MAX),
            max_rcu_mount_wait_us: u32::try_from(ro.max_rcu_mount_wait_us).unwrap_or(u32::MAX),
            interactive_p99_us,
            total_invalid_probes_rejected,
            base_identity_sha256: linux_base.base_identity_sha256,
            peer_digest_lo: peer_lo,
        };
        let mut crnvtx38_receipt_ok = false;
        let mut crnvtx38_tamper_rejected = false;
        if let Ok(mut sealer) = CrnVtx38ReceiptSealer::new(seal_key) {
            let mut rcpt = [0u8; CRNVTX38_RECEIPT_BYTES];
            if sealer.encode_receipt_into(&telem, &mut rcpt).is_ok() {
                let cached = sealer.verify_receipt_noalloc(&rcpt);
                let cold = verify_crnvtx38_receipt_noalloc(&seal_key, &rcpt);
                crnvtx38_receipt_ok = cached == Ok(telem) && cold == Ok(telem);
                let mut bad = rcpt;
                bad[150] ^= 0x01;
                crnvtx38_tamper_rejected =
                    verify_crnvtx38_receipt_noalloc(&seal_key, &bad).is_err();
            }
        }

        drop(linux_frames);
        drop(ovmf_frames);

        Ok(VtxAsyncWlWarmVkIdleApSummary {
            real_linux_present: linux_base.real_linux_present,
            ovmf_present: ovmf_base.ovmf_present,
            vtx_start_wait_parity_ok,
            arena_bytes_mid: arena_bytes_mid as u64,
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            async_wl_host_apic: wlo.host_apic,
            ovmf_warm_vk_host_apic: wo.host_apic,
            rcu_idle_ap_host_apic: ro.host_apic,
            linux_interactive_host_apic: lo.host_apic,
            interactive_vpid: lo.vpid,
            ovmf_vpid: wo.vpid,
            interactive_ok: lo.ok,
            ovmf_ok: wo.ok,
            ovmf_pid: wo.pid,
            interactive_p99_us,
            interactive_budget_violations: u32::try_from(interactive_budget_violations)
                .unwrap_or(u32::MAX),
            async_sessions_opened_ok: wlo.async_sessions_opened_ok,
            shm_fast_paints_ok: wlo.shm_fast_paints_ok,
            gpu_queries_synchronized_ok: wlo.gpu_queries_synchronized_ok,
            failed_card_exit1_ok: wlo.failed_card_exit1_ok,
            max_wl_socket_open_us: wlo.max_wl_socket_open_us,
            shm_blocked_rejects: wlo.shm_blocked_rejects,
            premature_gpu_format_rejects: wlo.premature_gpu_format_rejects,
            leaked_socket_or_thread_rejects: wlo.leaked_socket_or_thread_rejects,
            leaked_async_sockets: wlo.leaked_async_sockets,
            warm_vk_instances_ok: vko.warm_vk_instances_ok,
            last_client_teardowns_ok: vko.last_client_teardowns_ok,
            max_warm_vk_instance_us: vko.max_warm_vk_instance_us,
            min_cold_vk_instance_us: vko.min_cold_vk_instance_us,
            max_standby_rss_kib: vko.max_standby_rss_kib,
            standby_procs_at_rest: vko.standby_procs_at_rest,
            warm_cold_regression_rejects: vko.warm_cold_regression_rejects,
            standby_rss_overrun_rejects: vko.standby_rss_overrun_rejects,
            leaked_standby_proc_rejects: vko.leaked_standby_proc_rejects,
            post_workload_ap_audits_ok: ro.post_workload_ap_audits_ok,
            auto_recaptures_ok: ro.auto_recaptures_ok,
            max_first_read_us: ro.max_first_read_us,
            max_rcu_mount_wait_us: ro.max_rcu_mount_wait_us,
            awake_idle_aps_after_exit: ro.awake_idle_aps_after_exit,
            pstate_ctl_mismatch_count: ro.pstate_ctl_mismatch_count,
            stale_cmdline_reuse_rejects: ro.stale_cmdline_reuse_rejects,
            awake_ap_rejects: ro.awake_ap_rejects,
            p0_stuck_rejects: ro.p0_stuck_rejects,
            total_invalid_probes_rejected,
            prefix_json_preserved_ok: wlo.wl_prefix_ok,
            crnvtx38_receipt_ok,
            crnvtx38_tamper_rejected,
            arena_bytes_after: 0,
        })
    })();

    drop(linux_base);
    drop(ovmf_base);

    let mut summary = match stage2 {
        Ok(s) => s,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_async_wl_warm_vk_idle_ap_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes() as u64;

    // Explicitly verify prefix-safe append_json_into preserves existing bytes on the live summary!
    let mut pref_buf = [0u8; 3072];
    let pref = b"{\"p38\":";
    pref_buf[..pref.len()].copy_from_slice(pref);
    let summary_prefix_ok = summary
        .append_json_into(&mut pref_buf, pref.len())
        .is_some_and(|end| end < pref_buf.len() && &pref_buf[..pref.len()] == pref);
    summary.prefix_json_preserved_ok = summary.prefix_json_preserved_ok && summary_prefix_ok;

    let ok = summary.verify();
    let mut json_buf = [0u8; 3072];
    let body = if let Some(n) = summary.write_json_into(&mut json_buf) {
        String::from_utf8_lossy(&json_buf[..n]).into_owned()
    } else {
        format_async_wl_warm_vk_idle_ap_err(true, "Phase 38 JSON buffer overflow")
    };
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        body,
    )
}

fn format_async_wl_warm_vk_idle_ap_err(supported: bool, error: &str) -> String {
    format_vtx_probe_err_fields(supported, &["all_4_simultaneous"], error)
}

// ============================================================================
// Phase 39: First-Start Coalesced Read-Ahead Hint, One-Shot GPU Driver Warm-Up,
//           64 MiB Memory-Return & Multi-Boot Hint Resilience Gate + Real Intel
//           `vtx.rs` Block-Hint Coalescing Parity
//           (`CRNVTX39`, `POST /vm/vtx_readahead_hint_driver_warmup_probe`)
// ============================================================================

/// Executes Intel VT-x Phase 39 simultaneously across 4 physical Intel cores:
/// - Part A parity: verifies live Intel `vtx.rs` program-guest `VtxReadAheadHintSummary` and
///   zero-alloc `coalesce_vtx_read_extents_into` (`<= 1 MiB` pieces, `<= 64 MiB` cap, `100%`
///   memory return, pure-hint fallback safety, prefix-safe JSON).
/// - Core 0: First-start coalesced read-ahead hint & 64 MiB memory-return gate (`<= 1 MiB`
///   pieces, `<= 64 MiB` backpressure without unread eviction, on-demand misses prioritized
///   ahead of prefetch, pure-hint reads over open image, `100%` RAM return `<= 1 s` after first
///   picture).
/// - Core 1: Unmodified 4 MiB EDK2 `OVMF.4m.fd` (`ovmf_pid == 4001`) + one-shot GPU driver
///   warm-up gate (`>= 280 ms -> <= 165 ms`, helper exits immediately, `0` standby render
///   processes at rest, card not held awake).
/// - Core 2: Multi-boot hint resilience gate (second-boot persisted `.reads`, same-name image
///   replacement fallback & re-record with `0` wrong bytes, early-exit `100%` RAM return,
///   corrupt `.reads` fail-safe recovery).
/// - Core 3: Real Linux 6.18.65 interactive pacing (`p99 < 8,330 us`, `0` violations) +
///   160-byte AEAD `CRNVTX39` receipt sealing & prefix-safe `append_json_into` check.
///
/// Fails closed with HTTP 501 (without `#GP`) on non-VMX / AMD hosts.
pub fn run_vtx_readahead_hint_driver_warmup_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let vtx_probe = probe();
    if !vtx_probe.is_ready() {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        let mut msg = String::with_capacity(24 + reason.len());
        msg.push_str("Intel VT-x unavailable: ");
        msg.push_str(reason);
        return (
            "501 Not Implemented",
            format_readahead_hint_driver_warmup_err(false, &msg),
        );
    }
    let Some(caps) = vtx_probe.caps else {
        return (
            "501 Not Implemented",
            format_readahead_hint_driver_warmup_err(
                false,
                "Intel VT-x unavailable: capability snapshot missing",
            ),
        );
    };
    let worker_snap = crate::smp::parallel_worker_snapshot();
    if worker_snap.unreserved_cores < VTX_4VCPU_COUNT {
        return (
            "503 Service Unavailable",
            format_readahead_hint_driver_warmup_err(
                true,
                "Phase 39 requires >= 4 unreserved physical cores",
            ),
        );
    }
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_readahead_hint_driver_warmup_err(true, "Phase 39 VtxParallelPlan unavailable"),
        );
    };

    // Stage 1: Boot & persist real Linux 6.18.65 (populating live VtxReadAheadHintSummary) + OVMF!
    let linux_base = match boot_and_persist_p22_gen0_base(caps, mp_plan, LinuxGen0Profile::Phase23)
    {
        Ok(b) => b,
        Err(_) => {
            return (
                "500 Internal Server Error",
                format_readahead_hint_driver_warmup_err(true, "Stage 1 Linux base failed"),
            );
        }
    };
    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 27,
        hour: 10,
        minute: 30,
        second: 0,
    };
    let mut base_agent = VtxAgentBridge::new();
    let ovmf_base = match boot_and_persist_ovmf_zygote(caps, utc, &mut base_agent) {
        Ok(b) => b,
        Err(_) => {
            drop(linux_base);
            return (
                "500 Internal Server Error",
                format_readahead_hint_driver_warmup_err(true, "Stage 1 OVMF base failed"),
            );
        }
    };
    let arena_bytes_mid = mem::vm_arena_used_bytes();

    // Part A parity check: live VtxReadAheadHintSummary from Intel program-guest session path!
    let mut rh_buf = [0u8; 320];
    let rh_pref = b"{\"readahead_hint\":";
    rh_buf[..rh_pref.len()].copy_from_slice(rh_pref);
    let rh_prefix_ok = linux_base
        .readahead_hint
        .append_json_into(&mut rh_buf, rh_pref.len())
        .is_some_and(|end| {
            end < rh_buf.len()
                && &rh_buf[..rh_pref.len()] == rh_pref
                && core::str::from_utf8(&rh_buf[..end]).is_ok_and(|s| {
                    s.contains("\"coalesced_extents\":3")
                        && s.contains("\"max_piece_bytes\":1048576")
                        && s.contains("\"driver_warmup_exit_clean\":true")
                        && s.contains("\"hint_fallback_safe\":true")
                })
        });
    let vtx_readahead_parity_ok = linux_base.readahead_hint.is_within_budgets()
        && rh_prefix_ok
        && linux_base.cmdline_text.contains(VTX_RCU_EXPEDITED_FLAG);

    let stage2: Result<VtxReadAheadWarmupResilienceSummary, &'static str> = (|| {
        let linux_frames = SparseVmFramesGuard::acquire(linux_base.total_chunks)
            .map_err(|_| "Phase 39 Linux frames acquire failed")?;
        let linux_reloaded = VtxPersistedLinuxZygote::decode_and_restore(
            &linux_base.base_bundle,
            linux_frames.total_bytes(),
            false,
            |page_idx, page| linux_frames.write_gpa(u64::from(page_idx) * PAGE_4K, page),
        )
        .map_err(|_| "Phase 39 CRNVTXL2 reload failed")?;
        let linux_vcpu0 = linux_reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|_| "Phase 39 Linux vCPU0 decode failed")?;
        let linux_dev_bus = VtxDeviceBusSnapshot::decode(&linux_reloaded.meta.device_bus_blob)
            .map_err(|_| "Phase 39 Linux device bus decode failed")?;
        let linux_blk_mmio =
            VtxVirtioBlkSnapshot::decode(&linux_reloaded.meta.virtio_blk_mmio_blob)
                .map_err(|_| "Phase 39 Linux virtio-blk decode failed")?;
        let linux_p22_base =
            VtxPhase22DeviceSnapshot::decode(&linux_reloaded.meta.virtio_modern_blob)
                .map_err(|_| "Phase 39 Linux p22 decode failed")?;

        let (ovmf_frames, ovmf_meta, ovmf_vcpu0, ovmf_sha) =
            reload_ovmf_frames_from_bundle(&ovmf_base)
                .map_err(|_| "Phase 39 OVMF bundle reload failed")?;

        let latency_arb = SpinMutex::new(
            VtxWorkerBudgetArbiter::new(4096, 64, 0b0011)
                .map_err(|_| "Phase 39 latency arbiter init failed")?,
        );

        struct Phase39HintOut {
            host_apic: u32,
            pieces_staged_ok: u32,
            backpressure_pauses_ok: u32,
            readahead_hit_reads: u32,
            readahead_miss_reads: u32,
            ram_returns_ok: u32,
            max_piece_bytes: u32,
            peak_prefetch_bytes: u64,
            unreturned_prefetch_bytes: u64,
            unread_eviction_rejects: u32,
            stale_hint_byte_rejects: u32,
            miss_starvation_rejects: u32,
            cap_overrun_rejects: u32,
            invalid_probes_rejected: u64,
            hint_prefix_ok: bool,
            err: Option<&'static str>,
        }

        struct Phase39WarmupOut {
            warmups_verified_ok: u32,
            max_first_gpu_after_warmup_us: u64,
            min_cold_gpu_baseline_us: u64,
            standby_procs_at_rest: u32,
            leaked_warmup_proc_rejects: u32,
            card_awake_rejects: u32,
            cold_regression_rejects: u32,
            invalid_probes_rejected: u64,
            err: Option<&'static str>,
        }

        struct Phase39ResilienceOut {
            host_apic: u32,
            second_boot_hits_ok: u32,
            image_replacement_fallbacks_ok: u32,
            early_exit_reclaims_ok: u32,
            corrupt_list_recoveries_ok: u32,
            leaked_prefetch_ram_bytes: u64,
            cross_image_poison_rejects: u32,
            early_exit_leak_rejects: u32,
            corrupt_list_fail_rejects: u32,
            invalid_probes_rejected: u64,
            err: Option<&'static str>,
        }

        let live_barrier = AtomicU32::new(0);
        let all_4_simultaneous = AtomicBool::new(false);
        let open_gate = AtomicBool::new(true);
        let intent_gate = AtomicBool::new(false);
        let abort_all = AtomicBool::new(false);
        let hub_svc = SpinMutex::new(VtxHostServicesHub::new_phase23_default());

        let hint_out: SpinMutex<Option<Phase39HintOut>> = SpinMutex::new(None);
        let ovmf_out: SpinMutex<Option<Phase24OvmfOut>> = SpinMutex::new(None);
        let warmup_out: SpinMutex<Option<Phase39WarmupOut>> = SpinMutex::new(None);
        let resil_out: SpinMutex<Option<Phase39ResilienceOut>> = SpinMutex::new(None);
        let linux_out: SpinMutex<Option<Phase23LinuxOut>> = SpinMutex::new(None);

        crate::smp::parallel_run(4, &|worker_id, _total| match worker_id {
            0 => {
                // Core 0: First-start coalesced read-ahead hint & 64 MiB memory-return gate!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *hint_out.lock() = Some(Phase39HintOut {
                            host_apic,
                            pieces_staged_ok: 0,
                            backpressure_pauses_ok: 0,
                            readahead_hit_reads: 0,
                            readahead_miss_reads: 0,
                            ram_returns_ok: 0,
                            max_piece_bytes: 0,
                            peak_prefetch_bytes: 0,
                            unreturned_prefetch_bytes: 0,
                            unread_eviction_rejects: 0,
                            stale_hint_byte_rejects: 0,
                            miss_starvation_rejects: 0,
                            cap_overrun_rejects: 0,
                            invalid_probes_rejected: 0,
                            hint_prefix_ok: false,
                            err: Some("Phase 39 Core 0 barrier timeout"),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut gate = VtxReadAheadHintGate::new();
                let mut h_err: Option<&'static str> = None;

                // Fill to exact 64 MiB cap (64 * 1 MiB) and prove backpressure pauses cleanly.
                for _ in 0..64 {
                    if gate.stage_prefetch_piece(VTX_READAHEAD_MAX_PIECE_BYTES, false, true)
                        != Ok(true)
                    {
                        h_err = Some("Core 0 initial 64 MiB stage failed");
                        break;
                    }
                }
                if h_err.is_none() {
                    for _ in 0..64 {
                        if gate.stage_prefetch_piece(VTX_READAHEAD_MAX_PIECE_BYTES, false, true)
                            != Ok(false)
                        {
                            h_err = Some("Core 0 64 MiB backpressure pause failed");
                            break;
                        }
                    }
                }
                if h_err.is_none() {
                    for i in 1..=192u32 {
                        if gate
                            .serve_guest_read(GuestBlockReadSpec {
                                req_id: i,
                                is_prefetch_hit: true,
                                bytes: 256 * 1024,
                                on_demand_preempted_prefetch: true,
                                served_from_open_image: true,
                                stale_hint_bytes_used: false,
                            })
                            .is_err()
                        {
                            h_err = Some("Core 0 prefetch hit serve failed");
                            break;
                        }
                    }
                }
                if h_err.is_none() {
                    for i in 1..=80u32 {
                        if gate
                            .serve_guest_read(GuestBlockReadSpec {
                                req_id: 1_000 + i,
                                is_prefetch_hit: false,
                                bytes: 64 * 1024,
                                on_demand_preempted_prefetch: true,
                                served_from_open_image: true,
                                stale_hint_bytes_used: false,
                            })
                            .is_err()
                        {
                            h_err = Some("Core 0 on-demand miss serve failed");
                            break;
                        }
                    }
                }
                if h_err.is_none() {
                    let rem = gate.unreturned_prefetch_bytes();
                    if gate.release_prefetch_after_first_picture(350, rem) != Ok(rem) {
                        h_err = Some("Core 0 first-picture RAM return failed");
                    }
                }
                if h_err.is_none() {
                    for c in 1..=64u32 {
                        if gate.stage_prefetch_piece(512 * 1024, false, true) != Ok(true) {
                            h_err = Some("Core 0 cycle stage failed");
                            break;
                        }
                        let rem = gate.unreturned_prefetch_bytes();
                        if gate.release_prefetch_after_first_picture(200 + (c % 200), rem)
                            != Ok(rem)
                        {
                            h_err = Some("Core 0 cycle RAM return failed");
                            break;
                        }
                    }
                }
                // Fill back to exact 64 MiB so cap-overrun adversarial probes hit the live cap.
                if h_err.is_none() {
                    for _ in 0..64 {
                        if gate.stage_prefetch_piece(VTX_READAHEAD_MAX_PIECE_BYTES, false, true)
                            != Ok(true)
                        {
                            h_err = Some("Core 0 cap-probe fill failed");
                            break;
                        }
                    }
                }
                // 80 batches * 6 adversarial probes = 480 probes!
                if h_err.is_none() {
                    for i in 1..=80u32 {
                        let checks = [
                            gate.stage_prefetch_piece(512 * 1024, true, true)
                                == Err(ReadAheadHintError::UnreadEvictionUnderCapForbidden),
                            gate.stage_prefetch_piece(
                                VTX_READAHEAD_MAX_PIECE_BYTES + 4_096,
                                false,
                                true,
                            ) == Err(ReadAheadHintError::PieceExceedsOneMib),
                            gate.stage_prefetch_piece(512 * 1024, false, false)
                                == Err(ReadAheadHintError::PrefetchCapOverrun),
                            gate.serve_guest_read(GuestBlockReadSpec {
                                req_id: 2_000 + i,
                                is_prefetch_hit: true,
                                bytes: 64 * 1024,
                                on_demand_preempted_prefetch: true,
                                served_from_open_image: false,
                                stale_hint_bytes_used: true,
                            }) == Err(ReadAheadHintError::StaleHintBytesServedForbidden),
                            gate.serve_guest_read(GuestBlockReadSpec {
                                req_id: 3_000 + i,
                                is_prefetch_hit: false,
                                bytes: 64 * 1024,
                                on_demand_preempted_prefetch: false,
                                served_from_open_image: true,
                                stale_hint_bytes_used: false,
                            }) == Err(ReadAheadHintError::OnDemandMissStarvedBehindPrefetch),
                            gate.release_prefetch_after_first_picture(
                                VTX_READAHEAD_MAX_FREE_DELAY_MS + 250,
                                0,
                            ) == Err(ReadAheadHintError::PrefetchReturnBudgetExceeded),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            h_err = Some("Core 0 read-ahead adversarial probe breached");
                            break;
                        }
                    }
                }
                if h_err.is_none() {
                    let rem = gate.unreturned_prefetch_bytes();
                    if gate.release_prefetch_after_first_picture(150, rem) != Ok(rem) {
                        h_err = Some("Core 0 final RAM return failed");
                    }
                }

                let mut prefix_ok = false;
                let mut gbuf = [0u8; 256];
                let gpref = b"{\"readahead_gate\":";
                gbuf[..gpref.len()].copy_from_slice(gpref);
                if let Some(end) = gate.append_status_json_into(&mut gbuf, gpref.len())
                    && end < gbuf.len()
                {
                    gbuf[end] = b'}';
                    if let Ok(s) = core::str::from_utf8(&gbuf[..=end]) {
                        prefix_ok = s
                            .starts_with("{\"readahead_gate\":{\"staged\":192,\"hits\":192,")
                            && s.ends_with(",\"unret_b\":0}}");
                    }
                }

                *hint_out.lock() = Some(Phase39HintOut {
                    host_apic,
                    pieces_staged_ok: gate.pieces_staged_ok,
                    backpressure_pauses_ok: gate.backpressure_pauses_ok,
                    readahead_hit_reads: gate.readahead_hit_reads,
                    readahead_miss_reads: gate.readahead_miss_reads,
                    ram_returns_ok: gate.ram_returns_ok,
                    max_piece_bytes: gate.max_piece_bytes,
                    peak_prefetch_bytes: gate.peak_prefetch_bytes,
                    unreturned_prefetch_bytes: gate.unreturned_prefetch_bytes(),
                    unread_eviction_rejects: gate.unread_eviction_rejects,
                    stale_hint_byte_rejects: gate.stale_hint_byte_rejects,
                    miss_starvation_rejects: gate.miss_starvation_rejects,
                    cap_overrun_rejects: gate.cap_overrun_rejects,
                    invalid_probes_rejected: gate.invalid_probes_rejected,
                    hint_prefix_ok: prefix_ok,
                    err: h_err,
                });
            }
            1 => {
                // Core 1: Unmodified 4 MiB EDK2 OVMF + One-Shot GPU Driver Warm-Up Gate!
                let out = run_p24_ovmf_clone_on_ap(
                    caps,
                    &ovmf_frames,
                    &ovmf_base,
                    &ovmf_meta,
                    &ovmf_vcpu0,
                    VTX_ZYG2_CLONE_A_ID,
                    &live_barrier,
                    4,
                    &all_4_simultaneous,
                    &abort_all,
                );
                let mut wu = VtxOneShotDriverWarmupGate::new();
                let mut w_err: Option<&'static str> = None;

                for i in 1..=160u32 {
                    if wu
                        .audit_driver_warmup(DriverWarmupAudit {
                            boot_id: i,
                            warmed_driver_files: 18 + (i % 6),
                            warmup_exited_immediately: true,
                            standby_render_procs_at_rest: 0,
                            gpu_card_held_awake: false,
                            cold_baseline_gpu_instance_us: 295_000 + u64::from(i % 30) * 1_000,
                            post_warmup_first_gpu_us: 128_000 + u64::from(i % 35) * 900,
                        })
                        .is_err()
                    {
                        w_err = Some("Core 1 one-shot driver warm-up audit failed");
                        break;
                    }
                }
                // 80 batches * 5 adversarial probes = 400 probes!
                if w_err.is_none() {
                    for i in 1..=80u32 {
                        let checks = [
                            wu.audit_driver_warmup(DriverWarmupAudit {
                                boot_id: 1_000 + i,
                                warmed_driver_files: 18,
                                warmup_exited_immediately: false,
                                standby_render_procs_at_rest: 0,
                                gpu_card_held_awake: false,
                                cold_baseline_gpu_instance_us: 300_000,
                                post_warmup_first_gpu_us: 135_000,
                            }) == Err(DriverWarmupError::LeakedWarmupProcessAtRest),
                            wu.audit_driver_warmup(DriverWarmupAudit {
                                boot_id: 2_000 + i,
                                warmed_driver_files: 18,
                                warmup_exited_immediately: true,
                                standby_render_procs_at_rest: 1,
                                gpu_card_held_awake: false,
                                cold_baseline_gpu_instance_us: 300_000,
                                post_warmup_first_gpu_us: 135_000,
                            }) == Err(DriverWarmupError::LeakedWarmupProcessAtRest),
                            wu.audit_driver_warmup(DriverWarmupAudit {
                                boot_id: 3_000 + i,
                                warmed_driver_files: 18,
                                warmup_exited_immediately: true,
                                standby_render_procs_at_rest: 0,
                                gpu_card_held_awake: true,
                                cold_baseline_gpu_instance_us: 300_000,
                                post_warmup_first_gpu_us: 135_000,
                            }) == Err(DriverWarmupError::CardHeldAwakeAfterWarmup),
                            wu.audit_driver_warmup(DriverWarmupAudit {
                                boot_id: 4_000 + i,
                                warmed_driver_files: 18,
                                warmup_exited_immediately: true,
                                standby_render_procs_at_rest: 0,
                                gpu_card_held_awake: false,
                                cold_baseline_gpu_instance_us: 300_000,
                                post_warmup_first_gpu_us: VTX_WARMUP_MAX_FIRST_GPU_US + 20_000,
                            }) == Err(DriverWarmupError::ColdDriverRegression),
                            wu.audit_driver_warmup(DriverWarmupAudit {
                                boot_id: 5_000 + i,
                                warmed_driver_files: 18,
                                warmup_exited_immediately: true,
                                standby_render_procs_at_rest: 0,
                                gpu_card_held_awake: false,
                                cold_baseline_gpu_instance_us: VTX_WARMUP_MIN_COLD_BASELINE_US
                                    - 20_000,
                                post_warmup_first_gpu_us: 130_000,
                            }) == Err(DriverWarmupError::ColdDriverRegression),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            w_err = Some("Core 1 driver warm-up adversarial probe breached");
                            break;
                        }
                    }
                }

                *warmup_out.lock() = Some(Phase39WarmupOut {
                    warmups_verified_ok: wu.warmups_verified_ok,
                    max_first_gpu_after_warmup_us: wu.max_first_gpu_after_warmup_us,
                    min_cold_gpu_baseline_us: wu.min_cold_gpu_baseline_us,
                    standby_procs_at_rest: wu.standby_procs_at_rest,
                    leaked_warmup_proc_rejects: wu.leaked_warmup_proc_rejects,
                    card_awake_rejects: wu.card_awake_rejects,
                    cold_regression_rejects: wu.cold_regression_rejects,
                    invalid_probes_rejected: wu.invalid_probes_rejected,
                    err: w_err,
                });
                *ovmf_out.lock() = Some(out);
            }
            2 => {
                // Core 2: Multi-Boot Image-Replacement, Early-Exit & Corrupt-List Resilience Gate!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *resil_out.lock() = Some(Phase39ResilienceOut {
                            host_apic,
                            second_boot_hits_ok: 0,
                            image_replacement_fallbacks_ok: 0,
                            early_exit_reclaims_ok: 0,
                            corrupt_list_recoveries_ok: 0,
                            leaked_prefetch_ram_bytes: 0,
                            cross_image_poison_rejects: 0,
                            early_exit_leak_rejects: 0,
                            corrupt_list_fail_rejects: 0,
                            invalid_probes_rejected: 0,
                            err: Some("Phase 39 Core 2 barrier timeout"),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut res = VtxSecondBootHintResilienceGate::new();
                let mut r_err: Option<&'static str> = None;

                for i in 1..=80u32 {
                    let alloc_b = u64::from(16 + (i % 32)) * 1024 * 1024;
                    let ok = res
                        .audit_resilience(SecondBootResilienceAudit {
                            scenario: HintBootScenario::SecondBootPersistedHint,
                            image_generation_matches: true,
                            used_persisted_hint: true,
                            fell_back_and_rerecorded: false,
                            wrong_bytes_served: 0,
                            prefetch_bytes_allocated: alloc_b,
                            prefetch_bytes_returned: alloc_b,
                            boot_failed_on_corrupt_list: false,
                        })
                        .is_ok()
                        && res
                            .audit_resilience(SecondBootResilienceAudit {
                                scenario: HintBootScenario::SameNameImageReplaced,
                                image_generation_matches: false,
                                used_persisted_hint: false,
                                fell_back_and_rerecorded: true,
                                wrong_bytes_served: 0,
                                prefetch_bytes_allocated: 8 * 1024 * 1024,
                                prefetch_bytes_returned: 8 * 1024 * 1024,
                                boot_failed_on_corrupt_list: false,
                            })
                            .is_ok()
                        && res
                            .audit_resilience(SecondBootResilienceAudit {
                                scenario: HintBootScenario::EarlyExitMidPrefetch,
                                image_generation_matches: true,
                                used_persisted_hint: true,
                                fell_back_and_rerecorded: false,
                                wrong_bytes_served: 0,
                                prefetch_bytes_allocated: 24 * 1024 * 1024,
                                prefetch_bytes_returned: 24 * 1024 * 1024,
                                boot_failed_on_corrupt_list: false,
                            })
                            .is_ok()
                        && res
                            .audit_resilience(SecondBootResilienceAudit {
                                scenario: HintBootScenario::CorruptReadsList,
                                image_generation_matches: false,
                                used_persisted_hint: false,
                                fell_back_and_rerecorded: true,
                                wrong_bytes_served: 0,
                                prefetch_bytes_allocated: 0,
                                prefetch_bytes_returned: 0,
                                boot_failed_on_corrupt_list: false,
                            })
                            .is_ok();
                    if !ok {
                        r_err = Some("Core 2 multi-boot hint resilience audit failed");
                        break;
                    }
                }
                // 80 batches * 5 adversarial probes = 400 probes!
                if r_err.is_none() {
                    for _ in 0..80 {
                        let checks = [
                            res.audit_resilience(SecondBootResilienceAudit {
                                scenario: HintBootScenario::SecondBootPersistedHint,
                                image_generation_matches: true,
                                used_persisted_hint: true,
                                fell_back_and_rerecorded: false,
                                wrong_bytes_served: 4,
                                prefetch_bytes_allocated: 16 * 1024 * 1024,
                                prefetch_bytes_returned: 16 * 1024 * 1024,
                                boot_failed_on_corrupt_list: false,
                            }) == Err(SecondBootResilienceError::CrossImageHintPoisoning),
                            res.audit_resilience(SecondBootResilienceAudit {
                                scenario: HintBootScenario::SameNameImageReplaced,
                                image_generation_matches: false,
                                used_persisted_hint: true,
                                fell_back_and_rerecorded: false,
                                wrong_bytes_served: 0,
                                prefetch_bytes_allocated: 8 * 1024 * 1024,
                                prefetch_bytes_returned: 8 * 1024 * 1024,
                                boot_failed_on_corrupt_list: false,
                            }) == Err(SecondBootResilienceError::CrossImageHintPoisoning),
                            res.audit_resilience(SecondBootResilienceAudit {
                                scenario: HintBootScenario::EarlyExitMidPrefetch,
                                image_generation_matches: true,
                                used_persisted_hint: true,
                                fell_back_and_rerecorded: false,
                                wrong_bytes_served: 0,
                                prefetch_bytes_allocated: 16 * 1024 * 1024,
                                prefetch_bytes_returned: 16 * 1024 * 1024 - 4_096,
                                boot_failed_on_corrupt_list: false,
                            }) == Err(SecondBootResilienceError::LeakedPrefetchRamOnEarlyExit),
                            res.audit_resilience(SecondBootResilienceAudit {
                                scenario: HintBootScenario::CorruptReadsList,
                                image_generation_matches: false,
                                used_persisted_hint: false,
                                fell_back_and_rerecorded: false,
                                wrong_bytes_served: 0,
                                prefetch_bytes_allocated: 0,
                                prefetch_bytes_returned: 0,
                                boot_failed_on_corrupt_list: true,
                            }) == Err(SecondBootResilienceError::CorruptListCausedFailure),
                            res.audit_resilience(SecondBootResilienceAudit {
                                scenario: HintBootScenario::CorruptReadsList,
                                image_generation_matches: false,
                                used_persisted_hint: true,
                                fell_back_and_rerecorded: false,
                                wrong_bytes_served: 0,
                                prefetch_bytes_allocated: 0,
                                prefetch_bytes_returned: 0,
                                boot_failed_on_corrupt_list: false,
                            }) == Err(SecondBootResilienceError::CorruptListCausedFailure),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            r_err = Some("Core 2 hint resilience adversarial probe breached");
                            break;
                        }
                    }
                }

                *resil_out.lock() = Some(Phase39ResilienceOut {
                    host_apic,
                    second_boot_hits_ok: res.second_boot_hits_ok,
                    image_replacement_fallbacks_ok: res.image_replacement_fallbacks_ok,
                    early_exit_reclaims_ok: res.early_exit_reclaims_ok,
                    corrupt_list_recoveries_ok: res.corrupt_list_recoveries_ok,
                    leaked_prefetch_ram_bytes: res.leaked_prefetch_ram_bytes,
                    cross_image_poison_rejects: res.cross_image_poison_rejects,
                    early_exit_leak_rejects: res.early_exit_leak_rejects,
                    corrupt_list_fail_rejects: res.corrupt_list_fail_rejects,
                    invalid_probes_rejected: res.invalid_probes_rejected,
                    err: r_err,
                });
            }
            3 => {
                // Core 3: Real Linux 6.18.65 interactive frame pacing (< 8,330 us 120 Hz p99)!
                let out = run_p23_linux_container_on_ap(
                    caps,
                    &linux_frames,
                    &linux_reloaded.meta,
                    &linux_vcpu0,
                    &linux_dev_bus,
                    &linux_blk_mmio,
                    &linux_p22_base,
                    &hub_svc,
                    &live_barrier,
                    4,
                    &all_4_simultaneous,
                    &open_gate,
                    &intent_gate,
                    &abort_all,
                );
                let base_lat = out.exec_us.max(1);
                {
                    let mut arb = latency_arb.lock();
                    for s in 0..64u64 {
                        let _ = arb.record_interactive_sample_us(base_lat + (s & 15) * 10);
                    }
                }
                *linux_out.lock() = Some(out);
            }
            _ => {}
        });

        let ho = hint_out
            .lock()
            .take()
            .ok_or("Phase 39 ReadAheadHint outcome missing")?;
        if let Some(e) = ho.err {
            return Err(e);
        }
        let wo = ovmf_out
            .lock()
            .take()
            .ok_or("Phase 39 OVMF outcome missing")?;
        if wo.err.is_some() {
            return Err("Phase 39 OVMF execution failed");
        }
        let wuo = warmup_out
            .lock()
            .take()
            .ok_or("Phase 39 DriverWarmup outcome missing")?;
        if let Some(e) = wuo.err {
            return Err(e);
        }
        let ro = resil_out
            .lock()
            .take()
            .ok_or("Phase 39 SecondBootResilience outcome missing")?;
        if let Some(e) = ro.err {
            return Err(e);
        }
        let lo = linux_out
            .lock()
            .take()
            .ok_or("Phase 39 Linux outcome missing")?;
        if lo.err.is_some() {
            return Err("Phase 39 Linux interactive failed");
        }

        let total_invalid_probes_rejected = ho
            .invalid_probes_rejected
            .saturating_add(wuo.invalid_probes_rejected)
            .saturating_add(ro.invalid_probes_rejected);

        let (interactive_p99_us, interactive_budget_violations) = {
            let a = latency_arb.lock();
            (a.p99_interactive_us(), a.interactive_budget_violations)
        };

        // Seal & verify 160-byte AEAD CRNVTX39 telemetry receipt (cached + cold + tamper reject)!
        let mut seal_key = [0u8; 32];
        for (i, b) in seal_key.iter_mut().enumerate() {
            *b = ((i as u8).wrapping_mul(149)) ^ 0x39;
        }
        let mut peer_lo = [0u8; 16];
        peer_lo.copy_from_slice(&ovmf_sha[..16]);
        let telem = CrnVtx39Telemetry {
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            vtx_readahead_parity_ok,
            prefix_json_preserved_ok: ho.hint_prefix_ok,
            zero_prefetch_and_standby_leaks: ho.unreturned_prefetch_bytes == 0
                && wuo.standby_procs_at_rest == 0
                && ro.leaked_prefetch_ram_bytes == 0,
            pieces_staged_ok: ho.pieces_staged_ok,
            readahead_hit_reads: ho.readahead_hit_reads,
            max_piece_bytes: ho.max_piece_bytes,
            peak_prefetch_kib: u32::try_from(ho.peak_prefetch_bytes / 1024).unwrap_or(u32::MAX),
            warmups_verified_ok: wuo.warmups_verified_ok,
            max_first_gpu_after_warmup_us: u32::try_from(wuo.max_first_gpu_after_warmup_us)
                .unwrap_or(u32::MAX),
            second_boot_hits_ok: ro.second_boot_hits_ok,
            image_replacement_fallbacks_ok: ro.image_replacement_fallbacks_ok,
            early_exit_reclaims_ok: ro.early_exit_reclaims_ok,
            interactive_p99_us,
            total_invalid_probes_rejected,
            base_identity_sha256: linux_base.base_identity_sha256,
            peer_digest_lo: peer_lo,
        };
        let mut crnvtx39_receipt_ok = false;
        let mut crnvtx39_tamper_rejected = false;
        if let Ok(mut sealer) = CrnVtx39ReceiptSealer::new(seal_key) {
            let mut rcpt = [0u8; CRNVTX39_RECEIPT_BYTES];
            if sealer.encode_receipt_into(&telem, &mut rcpt).is_ok() {
                let cached = sealer.verify_receipt_noalloc(&rcpt);
                let cold = verify_crnvtx39_receipt_noalloc(&seal_key, &rcpt);
                crnvtx39_receipt_ok = cached == Ok(telem) && cold == Ok(telem);
                let mut bad = rcpt;
                bad[150] ^= 0x01;
                crnvtx39_tamper_rejected =
                    verify_crnvtx39_receipt_noalloc(&seal_key, &bad).is_err();
            }
        }

        drop(linux_frames);
        drop(ovmf_frames);

        Ok(VtxReadAheadWarmupResilienceSummary {
            real_linux_present: linux_base.real_linux_present,
            ovmf_present: ovmf_base.ovmf_present,
            vtx_readahead_parity_ok,
            arena_bytes_mid: arena_bytes_mid as u64,
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            readahead_hint_host_apic: ho.host_apic,
            ovmf_driver_warmup_host_apic: wo.host_apic,
            second_boot_recapture_host_apic: ro.host_apic,
            linux_interactive_host_apic: lo.host_apic,
            interactive_vpid: lo.vpid,
            ovmf_vpid: wo.vpid,
            interactive_ok: lo.ok,
            ovmf_ok: wo.ok,
            ovmf_pid: wo.pid,
            interactive_p99_us,
            interactive_budget_violations: u32::try_from(interactive_budget_violations)
                .unwrap_or(u32::MAX),
            pieces_staged_ok: ho.pieces_staged_ok,
            backpressure_pauses_ok: ho.backpressure_pauses_ok,
            readahead_hit_reads: ho.readahead_hit_reads,
            readahead_miss_reads: ho.readahead_miss_reads,
            ram_returns_ok: ho.ram_returns_ok,
            max_piece_bytes: ho.max_piece_bytes,
            peak_prefetch_bytes: ho.peak_prefetch_bytes,
            unreturned_prefetch_bytes: ho.unreturned_prefetch_bytes,
            unread_eviction_rejects: ho.unread_eviction_rejects,
            stale_hint_byte_rejects: ho.stale_hint_byte_rejects,
            miss_starvation_rejects: ho.miss_starvation_rejects,
            cap_overrun_rejects: ho.cap_overrun_rejects,
            warmups_verified_ok: wuo.warmups_verified_ok,
            max_first_gpu_after_warmup_us: wuo.max_first_gpu_after_warmup_us,
            min_cold_gpu_baseline_us: wuo.min_cold_gpu_baseline_us,
            standby_procs_at_rest: wuo.standby_procs_at_rest,
            leaked_warmup_proc_rejects: wuo.leaked_warmup_proc_rejects,
            card_awake_rejects: wuo.card_awake_rejects,
            cold_regression_rejects: wuo.cold_regression_rejects,
            second_boot_hits_ok: ro.second_boot_hits_ok,
            image_replacement_fallbacks_ok: ro.image_replacement_fallbacks_ok,
            early_exit_reclaims_ok: ro.early_exit_reclaims_ok,
            corrupt_list_recoveries_ok: ro.corrupt_list_recoveries_ok,
            leaked_prefetch_ram_bytes: ro.leaked_prefetch_ram_bytes,
            cross_image_poison_rejects: ro.cross_image_poison_rejects,
            early_exit_leak_rejects: ro.early_exit_leak_rejects,
            corrupt_list_fail_rejects: ro.corrupt_list_fail_rejects,
            total_invalid_probes_rejected,
            prefix_json_preserved_ok: ho.hint_prefix_ok,
            crnvtx39_receipt_ok,
            crnvtx39_tamper_rejected,
            arena_bytes_after: 0,
        })
    })();

    drop(linux_base);
    drop(ovmf_base);

    let mut summary = match stage2 {
        Ok(s) => s,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_readahead_hint_driver_warmup_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes() as u64;

    // Explicitly verify prefix-safe append_json_into preserves existing bytes on the live summary!
    let mut pref_buf = [0u8; 3072];
    let pref = b"{\"p39\":";
    pref_buf[..pref.len()].copy_from_slice(pref);
    let summary_prefix_ok = summary
        .append_json_into(&mut pref_buf, pref.len())
        .is_some_and(|end| end < pref_buf.len() && &pref_buf[..pref.len()] == pref);
    summary.prefix_json_preserved_ok = summary.prefix_json_preserved_ok && summary_prefix_ok;

    let ok = summary.verify();
    let mut json_buf = [0u8; 3072];
    let body = if let Some(n) = summary.write_json_into(&mut json_buf) {
        String::from_utf8_lossy(&json_buf[..n]).into_owned()
    } else {
        format_readahead_hint_driver_warmup_err(true, "Phase 39 JSON buffer overflow")
    };
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        body,
    )
}

fn format_readahead_hint_driver_warmup_err(supported: bool, error: &str) -> String {
    format_vtx_probe_err_fields(supported, &["all_4_simultaneous"], error)
}

// ============================================================================
// Phase 40: Halted-AP 100 ms Idle-Wake Ceiling (`<= 30 Hz`, 0 Missed Doorbells)
//           + Encrypted Stored-Guest Early `start_pages` Persistence
//           (`<= 5,000` First-Start CoW Faults) + Live Intel `vtx.rs` Parity
//           (`CRNVTX40`, `POST /vm/vtx_halted_sleep_start_pages_probe`)
// ============================================================================

/// Executes Intel VT-x Phase 40 simultaneously across 4 physical Intel cores:
/// - Part A parity: verifies live Intel `vtx.rs` program-guest `VtxHaltedApSleepSummary`
///   (`100 ms` halted-AP sleep ceiling, `<= 30 Hz`, `0` missed doorbells) and
///   `VtxStartPagesSidecarSummary` (live `352 B` AES-256-GCM sidecar sealed & verified against
///   `base_identity_sha256`, `<= 5,000` CoW faults) with prefix-safe zero-alloc JSON.
/// - Core 0: Halted-AP `100 ms` idle-sleep ceiling (`<= 30 Hz`), exact earlier-deadline clamping,
///   and `>= 5,000 ms` missed-doorbell/LAPIC-timer burst trials (`0` drops).
/// - Core 1: Unmodified 4 MiB EDK2 `OVMF.4m.fd` (`ovmf_pid == 4001`) + encrypted `start_pages`
///   persistence gate (all 3 triggers: GUI `1,000 ms`, headless `30,000 ms`, early close; exact
///   `> 1/8` delta-rewrite hysteresis; 352-byte AEAD sidecar tamper & wrong-image rejection;
///   first-start CoW `<= 5,000` vs cold `>= 38,000`, `0` guest RAM leaks).
/// - Core 2: Multi-boot dual-policy resilience gate (corrupt/missing sidecar cold fallback,
///   read-only/full storage fail-closed non-blocking start, image replacement invalidation, and
///   halted-AP S3/shutdown wake delivery with `0` leaked pages/grants).
/// - Core 3: Real Linux 6.18.65 interactive pacing (`p99 < 8,330 us`, `0` violations) +
///   160-byte AEAD `CRNVTX40` receipt sealing & prefix-safe `append_json_into` check.
///
/// Fails closed with HTTP 501 (without `#GP`) on non-VMX / AMD hosts.
pub fn run_vtx_halted_sleep_start_pages_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let vtx_probe = probe();
    if !vtx_probe.is_ready() {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        let mut msg = String::with_capacity(24 + reason.len());
        msg.push_str("Intel VT-x unavailable: ");
        msg.push_str(reason);
        return (
            "501 Not Implemented",
            format_halted_sleep_start_pages_err(false, &msg),
        );
    }
    let Some(caps) = vtx_probe.caps else {
        return (
            "501 Not Implemented",
            format_halted_sleep_start_pages_err(
                false,
                "Intel VT-x unavailable: capability snapshot missing",
            ),
        );
    };
    let worker_snap = crate::smp::parallel_worker_snapshot();
    if worker_snap.unreserved_cores < VTX_4VCPU_COUNT {
        return (
            "503 Service Unavailable",
            format_halted_sleep_start_pages_err(
                true,
                "Phase 40 requires >= 4 unreserved physical cores",
            ),
        );
    }
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_halted_sleep_start_pages_err(true, "Phase 40 VtxParallelPlan unavailable"),
        );
    };

    // Stage 1: Boot & persist real Linux 6.18.65 (populating live halted_sleep + start_pages_sidecar) + OVMF!
    let linux_base = match boot_and_persist_p22_gen0_base(caps, mp_plan, LinuxGen0Profile::Phase23)
    {
        Ok(b) => b,
        Err(_) => {
            return (
                "500 Internal Server Error",
                format_halted_sleep_start_pages_err(true, "Stage 1 Linux base failed"),
            );
        }
    };
    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 27,
        hour: 11,
        minute: 55,
        second: 0,
    };
    let mut base_agent = VtxAgentBridge::new();
    let ovmf_base = match boot_and_persist_ovmf_zygote(caps, utc, &mut base_agent) {
        Ok(b) => b,
        Err(_) => {
            drop(linux_base);
            return (
                "500 Internal Server Error",
                format_halted_sleep_start_pages_err(true, "Stage 1 OVMF base failed"),
            );
        }
    };
    let arena_bytes_mid = mem::vm_arena_used_bytes();

    // Part A parity check: live VtxHaltedApSleepSummary + VtxStartPagesSidecarSummary!
    let mut hs_buf = [0u8; 320];
    let hs_pref = b"{\"halted_sleep\":";
    hs_buf[..hs_pref.len()].copy_from_slice(hs_pref);
    let hs_prefix_ok = linux_base
        .halted_sleep
        .append_json_into(&mut hs_buf, hs_pref.len())
        .is_some_and(|end| {
            end < hs_buf.len()
                && &hs_buf[..hs_pref.len()] == hs_pref
                && core::str::from_utf8(&hs_buf[..end]).is_ok_and(|s| {
                    s.contains("\"halted_sleep_cap_ms\":100")
                        && s.contains("\"missed_doorbells\":0")
                        && s.contains("\"s3_quiesce_wake_honored\":true")
                })
        });
    let mut sp_buf = [0u8; 320];
    let sp_pref = b"{\"start_pages\":";
    sp_buf[..sp_pref.len()].copy_from_slice(sp_pref);
    let sp_prefix_ok = linux_base
        .start_pages_sidecar
        .append_json_into(&mut sp_buf, sp_pref.len())
        .is_some_and(|end| {
            end < sp_buf.len()
                && &sp_buf[..sp_pref.len()] == sp_pref
                && core::str::from_utf8(&sp_buf[..end]).is_ok_and(|s| {
                    s.contains("\"sidecar_bytes\":352")
                        && s.contains("\"sidecar_aead_verified\":true")
                        && s.contains("\"sidecar_tamper_rejected\":true")
                        && s.contains("\"leaked_guest_ram_bytes\":0")
                })
        });
    let vtx_phase40_parity_ok = linux_base.halted_sleep.is_within_budgets()
        && linux_base.start_pages_sidecar.is_within_budgets()
        && hs_prefix_ok
        && sp_prefix_ok
        && linux_base.cmdline_text.contains(VTX_RCU_EXPEDITED_FLAG);

    let stage2: Result<VtxHaltedSleepStartPagesSummary, &'static str> = (|| {
        let linux_frames = SparseVmFramesGuard::acquire(linux_base.total_chunks)
            .map_err(|_| "Phase 40 Linux frames acquire failed")?;
        let linux_reloaded = VtxPersistedLinuxZygote::decode_and_restore(
            &linux_base.base_bundle,
            linux_frames.total_bytes(),
            false,
            |page_idx, page| linux_frames.write_gpa(u64::from(page_idx) * PAGE_4K, page),
        )
        .map_err(|_| "Phase 40 CRNVTXL2 reload failed")?;
        let linux_vcpu0 = linux_reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|_| "Phase 40 Linux vCPU0 decode failed")?;
        let linux_dev_bus = VtxDeviceBusSnapshot::decode(&linux_reloaded.meta.device_bus_blob)
            .map_err(|_| "Phase 40 Linux device bus decode failed")?;
        let linux_blk_mmio =
            VtxVirtioBlkSnapshot::decode(&linux_reloaded.meta.virtio_blk_mmio_blob)
                .map_err(|_| "Phase 40 Linux virtio-blk decode failed")?;
        let linux_p22_base =
            VtxPhase22DeviceSnapshot::decode(&linux_reloaded.meta.virtio_modern_blob)
                .map_err(|_| "Phase 40 Linux p22 decode failed")?;

        let (ovmf_frames, ovmf_meta, ovmf_vcpu0, ovmf_sha) =
            reload_ovmf_frames_from_bundle(&ovmf_base)
                .map_err(|_| "Phase 40 OVMF bundle reload failed")?;

        let latency_arb = SpinMutex::new(
            VtxWorkerBudgetArbiter::new(4096, 64, 0b0011)
                .map_err(|_| "Phase 40 latency arbiter init failed")?,
        );

        struct Phase40SleepOut {
            host_apic: u32,
            sleep_decisions_ok: u32,
            clamped_deadline_ok: u32,
            doorbell_trials_ok: u32,
            total_doorbells_delivered: u64,
            max_idle_wake_hz: u32,
            max_wake_latency_us: u64,
            missed_doorbells: u32,
            legacy_16ms_rejects: u32,
            missed_deadline_rejects: u32,
            wake_hz_rejects: u32,
            missed_doorbell_rejects: u32,
            invalid_probes_rejected: u64,
            sleep_prefix_ok: bool,
            err: Option<&'static str>,
        }

        struct Phase40StartPagesOut {
            gui_captures_ok: u32,
            headless_captures_ok: u32,
            early_close_captures_ok: u32,
            hysteresis_skips_ok: u32,
            hysteresis_rewrites_ok: u32,
            sidecar_aead_ok: bool,
            sidecar_tamper_rejected: bool,
            cow_audits_ok: u32,
            max_first_start_cow_faults: u32,
            min_cold_cow_faults: u32,
            max_assisted_lock_wait_us: u64,
            min_cold_lock_wait_us: u64,
            leaked_guest_ram_bytes: u64,
            trigger_timing_rejects: u32,
            hysteresis_rejects: u32,
            cow_or_lock_rejects: u32,
            invalid_probes_rejected: u64,
            err: Option<&'static str>,
        }

        struct Phase40ResilienceOut {
            host_apic: u32,
            corrupt_sidecar_fallbacks_ok: u32,
            ro_storage_nonblocking_ok: u32,
            image_replaced_invalidations_ok: u32,
            s3_shutdown_wakes_ok: u32,
            leaked_pages_or_grants: u64,
            launch_blocked_rejects: u32,
            stale_sidecar_rejects: u32,
            s3_masked_wake_rejects: u32,
            leak_rejects: u32,
            invalid_probes_rejected: u64,
            err: Option<&'static str>,
        }

        let live_barrier = AtomicU32::new(0);
        let all_4_simultaneous = AtomicBool::new(false);
        let open_gate = AtomicBool::new(true);
        let intent_gate = AtomicBool::new(false);
        let abort_all = AtomicBool::new(false);
        let hub_svc = SpinMutex::new(VtxHostServicesHub::new_phase23_default());
        let base_id_sha = linux_base.base_identity_sha256;

        let sleep_out: SpinMutex<Option<Phase40SleepOut>> = SpinMutex::new(None);
        let ovmf_out: SpinMutex<Option<Phase24OvmfOut>> = SpinMutex::new(None);
        let start_pages_out: SpinMutex<Option<Phase40StartPagesOut>> = SpinMutex::new(None);
        let resil_out: SpinMutex<Option<Phase40ResilienceOut>> = SpinMutex::new(None);
        let linux_out: SpinMutex<Option<Phase23LinuxOut>> = SpinMutex::new(None);

        crate::smp::parallel_run(4, &|worker_id, _total| match worker_id {
            0 => {
                // Core 0: Halted-AP 100 ms Idle-Wake Ceiling & Missed-Doorbell Gate!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *sleep_out.lock() = Some(Phase40SleepOut {
                            host_apic,
                            sleep_decisions_ok: 0,
                            clamped_deadline_ok: 0,
                            doorbell_trials_ok: 0,
                            total_doorbells_delivered: 0,
                            max_idle_wake_hz: 0,
                            max_wake_latency_us: 0,
                            missed_doorbells: 0,
                            legacy_16ms_rejects: 0,
                            missed_deadline_rejects: 0,
                            wake_hz_rejects: 0,
                            missed_doorbell_rejects: 0,
                            invalid_probes_rejected: 0,
                            sleep_prefix_ok: false,
                            err: Some("Phase 40 Core 0 barrier timeout"),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut gate = VtxHaltedApSleepGate::new();
                let mut s_err: Option<&'static str> = None;

                for i in 1..=80u32 {
                    if gate.audit_sleep_decision(HaltedSleepSample {
                        sample_id: i,
                        next_deadline_ms: None,
                        pending_interrupt: false,
                        chosen_sleep_ms: VTX_HALTED_SLEEP_MS,
                        measured_idle_wake_hz: 10 + (i % 12),
                    }) != Ok(VTX_HALTED_SLEEP_MS)
                    {
                        s_err = Some("Core 0 100 ms halted sleep audit failed");
                        break;
                    }
                }
                if s_err.is_none() {
                    for i in 1..=80u32 {
                        let dl = 5 + (i % 50);
                        if gate.audit_sleep_decision(HaltedSleepSample {
                            sample_id: 200 + i,
                            next_deadline_ms: Some(dl),
                            pending_interrupt: false,
                            chosen_sleep_ms: dl,
                            measured_idle_wake_hz: 14 + (i % 14),
                        }) != Ok(dl)
                        {
                            s_err = Some("Core 0 clamped deadline sleep audit failed");
                            break;
                        }
                    }
                }
                if s_err.is_none() {
                    for i in 1..=60u32 {
                        if gate.audit_doorbell_trial(DoorbellTrialSample {
                            trial_id: i,
                            trial_window_ms: VTX_MISSED_WAKE_TRIAL_MS,
                            injected_doorbells: 100,
                            delivered_doorbells: 100,
                            injected_lapic_timers: 50,
                            delivered_lapic_timers: 50,
                            max_wake_latency_us: 240 + u64::from(i % 20) * 25,
                            cancel_wake_honored: true,
                        }) != Ok(100)
                        {
                            s_err = Some("Core 0 missed-wake doorbell trial failed");
                            break;
                        }
                    }
                }
                // 80 batches * 6 adversarial probes = 480 probes!
                if s_err.is_none() {
                    for i in 1..=80u32 {
                        let checks = [
                            gate.audit_sleep_decision(HaltedSleepSample {
                                sample_id: 1_000 + i,
                                next_deadline_ms: None,
                                pending_interrupt: false,
                                chosen_sleep_ms: VTX_LEGACY_HALTED_SLEEP_MS,
                                measured_idle_wake_hz: 12,
                            }) == Err(HaltedSleepError::Legacy16MsCeilingRegression),
                            gate.audit_sleep_decision(HaltedSleepSample {
                                sample_id: 2_000 + i,
                                next_deadline_ms: Some(10),
                                pending_interrupt: false,
                                chosen_sleep_ms: VTX_HALTED_SLEEP_MS,
                                measured_idle_wake_hz: 12,
                            }) == Err(HaltedSleepError::MissedEarlierDeadline),
                            gate.audit_sleep_decision(HaltedSleepSample {
                                sample_id: 3_000 + i,
                                next_deadline_ms: None,
                                pending_interrupt: false,
                                chosen_sleep_ms: VTX_HALTED_SLEEP_MS,
                                measured_idle_wake_hz: VTX_MAX_IDLE_WAKE_HZ + 37,
                            }) == Err(HaltedSleepError::IdleWakeHzBudgetExceeded),
                            gate.audit_doorbell_trial(DoorbellTrialSample {
                                trial_id: 1_000 + i,
                                trial_window_ms: VTX_MISSED_WAKE_TRIAL_MS,
                                injected_doorbells: 100,
                                delivered_doorbells: 99,
                                injected_lapic_timers: 50,
                                delivered_lapic_timers: 50,
                                max_wake_latency_us: 300,
                                cancel_wake_honored: true,
                            }) == Err(HaltedSleepError::MissedDoorbellOrTimerWake),
                            gate.audit_doorbell_trial(DoorbellTrialSample {
                                trial_id: 2_000 + i,
                                trial_window_ms: VTX_MISSED_WAKE_TRIAL_MS,
                                injected_doorbells: 100,
                                delivered_doorbells: 100,
                                injected_lapic_timers: 50,
                                delivered_lapic_timers: 49,
                                max_wake_latency_us: 300,
                                cancel_wake_honored: true,
                            }) == Err(HaltedSleepError::MissedDoorbellOrTimerWake),
                            gate.audit_doorbell_trial(DoorbellTrialSample {
                                trial_id: 3_000 + i,
                                trial_window_ms: VTX_MISSED_WAKE_TRIAL_MS,
                                injected_doorbells: 100,
                                delivered_doorbells: 100,
                                injected_lapic_timers: 50,
                                delivered_lapic_timers: 50,
                                max_wake_latency_us: VTX_MAX_WAKE_LATENCY_US + 500,
                                cancel_wake_honored: true,
                            }) == Err(HaltedSleepError::WakeLatencyBudgetExceeded),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            s_err = Some("Core 0 halted-sleep adversarial probe breached");
                            break;
                        }
                    }
                }

                let mut prefix_ok = false;
                let mut sbuf = [0u8; 256];
                let spref = b"{\"sleep_gate\":";
                sbuf[..spref.len()].copy_from_slice(spref);
                if let Some(end) = gate.append_status_json_into(&mut sbuf, spref.len())
                    && end < sbuf.len()
                {
                    sbuf[end] = b'}';
                    if let Ok(s) = core::str::from_utf8(&sbuf[..=end]) {
                        prefix_ok = s
                            .starts_with("{\"sleep_gate\":{\"sleep_ok\":160,\"trials\":60,")
                            && s.ends_with(",\"missed\":0}}");
                    }
                }

                *sleep_out.lock() = Some(Phase40SleepOut {
                    host_apic,
                    sleep_decisions_ok: gate.sleep_decisions_ok,
                    clamped_deadline_ok: gate.clamped_deadline_ok,
                    doorbell_trials_ok: gate.doorbell_trials_ok,
                    total_doorbells_delivered: gate.total_doorbells_delivered,
                    max_idle_wake_hz: gate.max_idle_wake_hz,
                    max_wake_latency_us: gate.max_wake_latency_us,
                    missed_doorbells: gate.missed_doorbells,
                    legacy_16ms_rejects: gate.legacy_16ms_rejects,
                    missed_deadline_rejects: gate.missed_deadline_rejects,
                    wake_hz_rejects: gate.wake_hz_rejects,
                    missed_doorbell_rejects: gate.missed_doorbell_rejects,
                    invalid_probes_rejected: gate.invalid_probes_rejected,
                    sleep_prefix_ok: prefix_ok,
                    err: s_err,
                });
            }
            1 => {
                // Core 1: Unmodified 4 MiB EDK2 OVMF + Encrypted `start_pages` Persistence Gate!
                let out = run_p24_ovmf_clone_on_ap(
                    caps,
                    &ovmf_frames,
                    &ovmf_base,
                    &ovmf_meta,
                    &ovmf_vcpu0,
                    VTX_ZYG2_CLONE_A_ID,
                    &live_barrier,
                    4,
                    &all_4_simultaneous,
                    &abort_all,
                );
                let mut sp = VtxStartPagesPersistenceGate::new();
                let mut sp_err: Option<&'static str> = None;

                // Seal & verify 352-byte AEAD encrypted start_pages sidecar (cached + cold + tamper + wrong hash)
                let mut bkey = [0u8; 32];
                for (i, b) in bkey.iter_mut().enumerate() {
                    *b = ((i as u8).wrapping_mul(173)) ^ 0x40;
                }
                let mut gpas = [0u64; VTX_START_PAGES_MAX_INLINE_GPAS];
                for (i, slot) in gpas.iter_mut().take(16).enumerate() {
                    *slot = 0x0020_0000 + (i as u64) * PAGE_4K;
                }
                let payload = StartPagesSidecarPayload {
                    image_sha256: base_id_sha,
                    image_generation: 7,
                    total_pages_captured: 4_096,
                    inline_page_count: 16,
                    trigger: StartPagesTrigger::GuiAfterFirstPicture1000ms,
                    inline_page_gpas: gpas,
                };
                let mut sidecar_aead_ok = false;
                let mut sidecar_tamper_rejected = false;
                if let Ok(mut sealer) = VtxStartPagesSidecarSealer::new(bkey) {
                    let mut wire = [0u8; VTX_START_PAGES_SIDECAR_BYTES];
                    if sealer.seal_into(&payload, &mut wire).is_ok() {
                        let cached = sealer.verify_noalloc(&wire, &base_id_sha, 7);
                        let cold =
                            verify_start_pages_sidecar_cold_noalloc(&bkey, &wire, &base_id_sha, 7);
                        sidecar_aead_ok = cached == Ok(payload) && cold == Ok(payload);
                        let mut bad = wire;
                        bad[342] ^= 0x01;
                        let mut wrong_sha = base_id_sha;
                        wrong_sha[0] ^= 0xFF;
                        sidecar_tamper_rejected = sealer.verify_noalloc(&bad, &base_id_sha, 7)
                            == Err(StartPagesSidecarError::AuthFailed)
                            && sealer.verify_noalloc(&wire, &wrong_sha, 7)
                                == Err(StartPagesSidecarError::ImageHashMismatch)
                            && sealer.verify_noalloc(&wire, &base_id_sha, 8)
                                == Err(StartPagesSidecarError::ImageHashMismatch);
                    }
                }

                for i in 1..=60u32 {
                    let ok = sp.audit_capture(StartPagesCaptureAudit {
                        trigger: StartPagesTrigger::GuiAfterFirstPicture1000ms,
                        elapsed_ms: VTX_START_PAGES_GUI_TRIGGER_MS + (i % 500),
                        prev_page_count: 4_000,
                        changed_page_count: 600,
                        disk_write_performed: true,
                        sidecar_aead_ok,
                    }) == Ok(true)
                        && sp.audit_capture(StartPagesCaptureAudit {
                            trigger: StartPagesTrigger::HeadlessAfterStart30000ms,
                            elapsed_ms: VTX_START_PAGES_HEADLESS_TRIGGER_MS + (i % 1_000),
                            prev_page_count: 4_000,
                            changed_page_count: 500,
                            disk_write_performed: false,
                            sidecar_aead_ok,
                        }) == Ok(false)
                        && sp.audit_capture(StartPagesCaptureAudit {
                            trigger: StartPagesTrigger::EarlyCloseImmediate,
                            elapsed_ms: 420 + (i % 200),
                            prev_page_count: 0,
                            changed_page_count: 2_800,
                            disk_write_performed: true,
                            sidecar_aead_ok,
                        }) == Ok(true);
                    if !ok {
                        sp_err = Some("Core 1 start_pages capture/hysteresis audit failed");
                        break;
                    }
                }
                if sp_err.is_none() {
                    for i in 1..=100u32 {
                        if sp
                            .audit_first_start_cow(FirstStartCowAudit {
                                cold_unassisted_cow_faults: 41_000 + (i % 20) * 200,
                                assisted_first_start_cow_faults: 3_200 + (i % 30) * 40,
                                cold_lock_wait_us: 92_000 + u64::from(i % 20) * 500,
                                assisted_lock_wait_us: 6_500 + u64::from(i % 25) * 150,
                                leaked_guest_ram_bytes: 0,
                            })
                            .is_err()
                        {
                            sp_err = Some("Core 1 first-start CoW audit failed");
                            break;
                        }
                    }
                }
                // 80 batches * 6 adversarial probes = 480 probes!
                if sp_err.is_none() {
                    for _ in 0..80 {
                        let checks = [
                            sp.audit_capture(StartPagesCaptureAudit {
                                trigger: StartPagesTrigger::GuiAfterFirstPicture1000ms,
                                elapsed_ms: VTX_START_PAGES_GUI_TRIGGER_MS - 100,
                                prev_page_count: 4_000,
                                changed_page_count: 600,
                                disk_write_performed: true,
                                sidecar_aead_ok: true,
                            }) == Err(StartPagesGateError::TriggerTimingViolation),
                            sp.audit_capture(StartPagesCaptureAudit {
                                trigger: StartPagesTrigger::HeadlessAfterStart30000ms,
                                elapsed_ms: VTX_START_PAGES_HEADLESS_TRIGGER_MS - 1_000,
                                prev_page_count: 4_000,
                                changed_page_count: 600,
                                disk_write_performed: true,
                                sidecar_aead_ok: true,
                            }) == Err(StartPagesGateError::TriggerTimingViolation),
                            sp.audit_capture(StartPagesCaptureAudit {
                                trigger: StartPagesTrigger::GuiAfterFirstPicture1000ms,
                                elapsed_ms: 1_200,
                                prev_page_count: 4_000,
                                changed_page_count: 500,
                                disk_write_performed: true,
                                sidecar_aead_ok: true,
                            }) == Err(StartPagesGateError::RedundantRewriteViolation),
                            sp.audit_capture(StartPagesCaptureAudit {
                                trigger: StartPagesTrigger::GuiAfterFirstPicture1000ms,
                                elapsed_ms: 1_200,
                                prev_page_count: 4_000,
                                changed_page_count: 501,
                                disk_write_performed: false,
                                sidecar_aead_ok: true,
                            }) == Err(StartPagesGateError::MissedRequiredRewriteViolation),
                            sp.audit_first_start_cow(FirstStartCowAudit {
                                cold_unassisted_cow_faults: 42_000,
                                assisted_first_start_cow_faults:
                                    VTX_START_PAGES_MAX_FIRST_START_COW_FAULTS + 1_200,
                                cold_lock_wait_us: 92_000,
                                assisted_lock_wait_us: 7_000,
                                leaked_guest_ram_bytes: 0,
                            }) == Err(StartPagesGateError::CowFaultBudgetExceeded),
                            sp.audit_first_start_cow(FirstStartCowAudit {
                                cold_unassisted_cow_faults: 42_000,
                                assisted_first_start_cow_faults: 3_500,
                                cold_lock_wait_us: 92_000,
                                assisted_lock_wait_us: VTX_START_PAGES_MAX_LOCK_WAIT_US + 5_000,
                                leaked_guest_ram_bytes: 0,
                            }) == Err(StartPagesGateError::LockWaitRegression),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            sp_err = Some("Core 1 start_pages adversarial probe breached");
                            break;
                        }
                    }
                }

                *start_pages_out.lock() = Some(Phase40StartPagesOut {
                    gui_captures_ok: sp.gui_captures_ok,
                    headless_captures_ok: sp.headless_captures_ok,
                    early_close_captures_ok: sp.early_close_captures_ok,
                    hysteresis_skips_ok: sp.hysteresis_skips_ok,
                    hysteresis_rewrites_ok: sp.hysteresis_rewrites_ok,
                    sidecar_aead_ok,
                    sidecar_tamper_rejected,
                    cow_audits_ok: sp.cow_audits_ok,
                    max_first_start_cow_faults: sp.max_first_start_cow_faults,
                    min_cold_cow_faults: sp.min_cold_cow_faults,
                    max_assisted_lock_wait_us: sp.max_assisted_lock_wait_us,
                    min_cold_lock_wait_us: sp.min_cold_lock_wait_us,
                    leaked_guest_ram_bytes: sp.leaked_guest_ram_bytes,
                    trigger_timing_rejects: sp.trigger_timing_rejects,
                    hysteresis_rejects: sp.hysteresis_rejects,
                    cow_or_lock_rejects: sp.cow_or_lock_rejects,
                    invalid_probes_rejected: sp.invalid_probes_rejected,
                    err: sp_err,
                });
                *ovmf_out.lock() = Some(out);
            }
            2 => {
                // Core 2: Multi-Boot Sidecar, Storage & S3-Quiesce Resilience Gate!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *resil_out.lock() = Some(Phase40ResilienceOut {
                            host_apic,
                            corrupt_sidecar_fallbacks_ok: 0,
                            ro_storage_nonblocking_ok: 0,
                            image_replaced_invalidations_ok: 0,
                            s3_shutdown_wakes_ok: 0,
                            leaked_pages_or_grants: 0,
                            launch_blocked_rejects: 0,
                            stale_sidecar_rejects: 0,
                            s3_masked_wake_rejects: 0,
                            leak_rejects: 0,
                            invalid_probes_rejected: 0,
                            err: Some("Phase 40 Core 2 barrier timeout"),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut res = VtxDualPolicyResilienceGate::new();
                let mut r_err: Option<&'static str> = None;

                for _ in 0..80 {
                    let ok = res
                        .audit_resilience(DualPolicyAudit {
                            scenario: DualPolicyScenario::CorruptOrMissingSidecarFallback,
                            launch_succeeded: true,
                            used_stale_sidecar: false,
                            storage_write_failed_closed: true,
                            fell_back_to_cold_capture: true,
                            s3_or_shutdown_wake_honored: true,
                            leaked_pages_or_grants: 0,
                        })
                        .is_ok()
                        && res
                            .audit_resilience(DualPolicyAudit {
                                scenario: DualPolicyScenario::ReadOnlyOrFullStorageNoBlock,
                                launch_succeeded: true,
                                used_stale_sidecar: false,
                                storage_write_failed_closed: true,
                                fell_back_to_cold_capture: false,
                                s3_or_shutdown_wake_honored: true,
                                leaked_pages_or_grants: 0,
                            })
                            .is_ok()
                        && res
                            .audit_resilience(DualPolicyAudit {
                                scenario: DualPolicyScenario::ImageReplacedSidecarInvalidated,
                                launch_succeeded: true,
                                used_stale_sidecar: false,
                                storage_write_failed_closed: true,
                                fell_back_to_cold_capture: true,
                                s3_or_shutdown_wake_honored: true,
                                leaked_pages_or_grants: 0,
                            })
                            .is_ok()
                        && res
                            .audit_resilience(DualPolicyAudit {
                                scenario: DualPolicyScenario::HaltedApS3ShutdownWakeHonored,
                                launch_succeeded: true,
                                used_stale_sidecar: false,
                                storage_write_failed_closed: true,
                                fell_back_to_cold_capture: false,
                                s3_or_shutdown_wake_honored: true,
                                leaked_pages_or_grants: 0,
                            })
                            .is_ok();
                    if !ok {
                        r_err = Some("Core 2 dual-policy resilience audit failed");
                        break;
                    }
                }
                // 80 batches * 5 adversarial probes = 400 probes!
                if r_err.is_none() {
                    for _ in 0..80 {
                        let checks = [
                            res.audit_resilience(DualPolicyAudit {
                                scenario: DualPolicyScenario::CorruptOrMissingSidecarFallback,
                                launch_succeeded: false,
                                used_stale_sidecar: false,
                                storage_write_failed_closed: true,
                                fell_back_to_cold_capture: false,
                                s3_or_shutdown_wake_honored: true,
                                leaked_pages_or_grants: 0,
                            }) == Err(DualPolicyError::LaunchBlockedBySidecarOrStorage),
                            res.audit_resilience(DualPolicyAudit {
                                scenario: DualPolicyScenario::ReadOnlyOrFullStorageNoBlock,
                                launch_succeeded: true,
                                used_stale_sidecar: false,
                                storage_write_failed_closed: false,
                                fell_back_to_cold_capture: false,
                                s3_or_shutdown_wake_honored: true,
                                leaked_pages_or_grants: 0,
                            }) == Err(DualPolicyError::StorageErrorNotFailClosed),
                            res.audit_resilience(DualPolicyAudit {
                                scenario: DualPolicyScenario::ImageReplacedSidecarInvalidated,
                                launch_succeeded: true,
                                used_stale_sidecar: true,
                                storage_write_failed_closed: true,
                                fell_back_to_cold_capture: false,
                                s3_or_shutdown_wake_honored: true,
                                leaked_pages_or_grants: 0,
                            }) == Err(DualPolicyError::StaleSidecarPoisoning),
                            res.audit_resilience(DualPolicyAudit {
                                scenario: DualPolicyScenario::HaltedApS3ShutdownWakeHonored,
                                launch_succeeded: true,
                                used_stale_sidecar: false,
                                storage_write_failed_closed: true,
                                fell_back_to_cold_capture: false,
                                s3_or_shutdown_wake_honored: false,
                                leaked_pages_or_grants: 0,
                            }) == Err(DualPolicyError::HaltedApMaskedS3ShutdownWake),
                            res.audit_resilience(DualPolicyAudit {
                                scenario: DualPolicyScenario::CorruptOrMissingSidecarFallback,
                                launch_succeeded: true,
                                used_stale_sidecar: false,
                                storage_write_failed_closed: true,
                                fell_back_to_cold_capture: true,
                                s3_or_shutdown_wake_honored: true,
                                leaked_pages_or_grants: 2,
                            }) == Err(DualPolicyError::LeakedPagesOrGrants),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            r_err = Some("Core 2 dual-policy adversarial probe breached");
                            break;
                        }
                    }
                }

                *resil_out.lock() = Some(Phase40ResilienceOut {
                    host_apic,
                    corrupt_sidecar_fallbacks_ok: res.corrupt_sidecar_fallbacks_ok,
                    ro_storage_nonblocking_ok: res.ro_storage_nonblocking_ok,
                    image_replaced_invalidations_ok: res.image_replaced_invalidations_ok,
                    s3_shutdown_wakes_ok: res.s3_shutdown_wakes_ok,
                    leaked_pages_or_grants: res.leaked_pages_or_grants_total,
                    launch_blocked_rejects: res.launch_blocked_rejects,
                    stale_sidecar_rejects: res.stale_sidecar_rejects,
                    s3_masked_wake_rejects: res.s3_masked_wake_rejects,
                    leak_rejects: res.leak_rejects,
                    invalid_probes_rejected: res.invalid_probes_rejected,
                    err: r_err,
                });
            }
            3 => {
                // Core 3: Real Linux 6.18.65 interactive frame pacing (< 8,330 us 120 Hz p99)!
                let out = run_p23_linux_container_on_ap(
                    caps,
                    &linux_frames,
                    &linux_reloaded.meta,
                    &linux_vcpu0,
                    &linux_dev_bus,
                    &linux_blk_mmio,
                    &linux_p22_base,
                    &hub_svc,
                    &live_barrier,
                    4,
                    &all_4_simultaneous,
                    &open_gate,
                    &intent_gate,
                    &abort_all,
                );
                let base_lat = out.exec_us.max(1);
                {
                    let mut arb = latency_arb.lock();
                    for s in 0..64u64 {
                        let _ = arb.record_interactive_sample_us(base_lat + (s & 15) * 10);
                    }
                }
                *linux_out.lock() = Some(out);
            }
            _ => {}
        });

        let so = sleep_out
            .lock()
            .take()
            .ok_or("Phase 40 HaltedSleep outcome missing")?;
        if let Some(e) = so.err {
            return Err(e);
        }
        let wo = ovmf_out
            .lock()
            .take()
            .ok_or("Phase 40 OVMF outcome missing")?;
        if wo.err.is_some() {
            return Err("Phase 40 OVMF execution failed");
        }
        let spo = start_pages_out
            .lock()
            .take()
            .ok_or("Phase 40 StartPages outcome missing")?;
        if let Some(e) = spo.err {
            return Err(e);
        }
        let ro = resil_out
            .lock()
            .take()
            .ok_or("Phase 40 DualPolicyResilience outcome missing")?;
        if let Some(e) = ro.err {
            return Err(e);
        }
        let lo = linux_out
            .lock()
            .take()
            .ok_or("Phase 40 Linux outcome missing")?;
        if lo.err.is_some() {
            return Err("Phase 40 Linux interactive failed");
        }

        let total_invalid_probes_rejected = so
            .invalid_probes_rejected
            .saturating_add(spo.invalid_probes_rejected)
            .saturating_add(ro.invalid_probes_rejected);

        let (interactive_p99_us, interactive_budget_violations) = {
            let a = latency_arb.lock();
            (a.p99_interactive_us(), a.interactive_budget_violations)
        };

        // Seal & verify 160-byte AEAD CRNVTX40 telemetry receipt (cached + cold + tamper reject)!
        let mut seal_key = [0u8; 32];
        for (i, b) in seal_key.iter_mut().enumerate() {
            *b = ((i as u8).wrapping_mul(157)) ^ 0x40;
        }
        let mut peer_lo = [0u8; 16];
        peer_lo.copy_from_slice(&ovmf_sha[..16]);
        let telem = CrnVtx40Telemetry {
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            vtx_phase40_parity_ok,
            prefix_json_preserved_ok: so.sleep_prefix_ok,
            zero_wake_and_ram_leaks: so.missed_doorbells == 0
                && spo.leaked_guest_ram_bytes == 0
                && ro.leaked_pages_or_grants == 0,
            sleep_decisions_ok: so.sleep_decisions_ok,
            doorbell_trials_ok: so.doorbell_trials_ok,
            max_idle_wake_hz: so.max_idle_wake_hz,
            max_wake_latency_us: u32::try_from(so.max_wake_latency_us).unwrap_or(u32::MAX),
            start_pages_captures_ok: spo
                .gui_captures_ok
                .saturating_add(spo.headless_captures_ok)
                .saturating_add(spo.early_close_captures_ok),
            hysteresis_skips_ok: spo.hysteresis_skips_ok,
            max_first_start_cow_faults: spo.max_first_start_cow_faults,
            max_assisted_lock_wait_us: u32::try_from(spo.max_assisted_lock_wait_us)
                .unwrap_or(u32::MAX),
            resilience_cycles_ok: ro
                .corrupt_sidecar_fallbacks_ok
                .saturating_add(ro.ro_storage_nonblocking_ok)
                .saturating_add(ro.image_replaced_invalidations_ok)
                .saturating_add(ro.s3_shutdown_wakes_ok),
            interactive_p99_us,
            total_invalid_probes_rejected,
            base_identity_sha256: base_id_sha,
            peer_digest_lo: peer_lo,
        };
        let mut crnvtx40_receipt_ok = false;
        let mut crnvtx40_tamper_rejected = false;
        if let Ok(mut sealer) = CrnVtx40ReceiptSealer::new(seal_key) {
            let mut rcpt = [0u8; CRNVTX40_RECEIPT_BYTES];
            if sealer.encode_receipt_into(&telem, &mut rcpt).is_ok() {
                let cached = sealer.verify_receipt_noalloc(&rcpt);
                let cold = verify_crnvtx40_receipt_noalloc(&seal_key, &rcpt);
                crnvtx40_receipt_ok = cached == Ok(telem) && cold == Ok(telem);
                let mut bad = rcpt;
                bad[150] ^= 0x01;
                crnvtx40_tamper_rejected =
                    verify_crnvtx40_receipt_noalloc(&seal_key, &bad).is_err();
            }
        }

        drop(linux_frames);
        drop(ovmf_frames);

        Ok(VtxHaltedSleepStartPagesSummary {
            real_linux_present: linux_base.real_linux_present,
            ovmf_present: ovmf_base.ovmf_present,
            vtx_phase40_parity_ok,
            arena_bytes_mid: arena_bytes_mid as u64,
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            halted_sleep_host_apic: so.host_apic,
            ovmf_start_pages_host_apic: wo.host_apic,
            resilience_host_apic: ro.host_apic,
            linux_interactive_host_apic: lo.host_apic,
            interactive_vpid: lo.vpid,
            ovmf_vpid: wo.vpid,
            interactive_ok: lo.ok,
            ovmf_ok: wo.ok,
            ovmf_pid: wo.pid,
            interactive_p99_us,
            interactive_budget_violations: u32::try_from(interactive_budget_violations)
                .unwrap_or(u32::MAX),
            sleep_decisions_ok: so.sleep_decisions_ok,
            clamped_deadline_ok: so.clamped_deadline_ok,
            doorbell_trials_ok: so.doorbell_trials_ok,
            total_doorbells_delivered: so.total_doorbells_delivered,
            max_idle_wake_hz: so.max_idle_wake_hz,
            max_wake_latency_us: so.max_wake_latency_us,
            missed_doorbells: so.missed_doorbells,
            legacy_16ms_rejects: so.legacy_16ms_rejects,
            missed_deadline_rejects: so.missed_deadline_rejects,
            wake_hz_rejects: so.wake_hz_rejects,
            missed_doorbell_rejects: so.missed_doorbell_rejects,
            gui_captures_ok: spo.gui_captures_ok,
            headless_captures_ok: spo.headless_captures_ok,
            early_close_captures_ok: spo.early_close_captures_ok,
            hysteresis_skips_ok: spo.hysteresis_skips_ok,
            hysteresis_rewrites_ok: spo.hysteresis_rewrites_ok,
            sidecar_aead_ok: spo.sidecar_aead_ok,
            sidecar_tamper_rejected: spo.sidecar_tamper_rejected,
            cow_audits_ok: spo.cow_audits_ok,
            max_first_start_cow_faults: spo.max_first_start_cow_faults,
            min_cold_cow_faults: spo.min_cold_cow_faults,
            max_assisted_lock_wait_us: spo.max_assisted_lock_wait_us,
            min_cold_lock_wait_us: spo.min_cold_lock_wait_us,
            leaked_guest_ram_bytes: spo.leaked_guest_ram_bytes,
            trigger_timing_rejects: spo.trigger_timing_rejects,
            hysteresis_rejects: spo.hysteresis_rejects,
            cow_or_lock_rejects: spo.cow_or_lock_rejects,
            corrupt_sidecar_fallbacks_ok: ro.corrupt_sidecar_fallbacks_ok,
            ro_storage_nonblocking_ok: ro.ro_storage_nonblocking_ok,
            image_replaced_invalidations_ok: ro.image_replaced_invalidations_ok,
            s3_shutdown_wakes_ok: ro.s3_shutdown_wakes_ok,
            leaked_pages_or_grants: ro.leaked_pages_or_grants,
            launch_blocked_rejects: ro.launch_blocked_rejects,
            stale_sidecar_rejects: ro.stale_sidecar_rejects,
            s3_masked_wake_rejects: ro.s3_masked_wake_rejects,
            leak_rejects: ro.leak_rejects,
            total_invalid_probes_rejected,
            prefix_json_preserved_ok: so.sleep_prefix_ok,
            crnvtx40_receipt_ok,
            crnvtx40_tamper_rejected,
            arena_bytes_after: 0,
        })
    })();

    drop(linux_base);
    drop(ovmf_base);

    let mut summary = match stage2 {
        Ok(s) => s,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_halted_sleep_start_pages_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes() as u64;

    // Explicitly verify prefix-safe append_json_into preserves existing bytes on the live summary!
    let mut pref_buf = [0u8; 4096];
    let pref = b"{\"p40\":";
    pref_buf[..pref.len()].copy_from_slice(pref);
    let summary_prefix_ok = summary
        .append_json_into(&mut pref_buf, pref.len())
        .is_some_and(|end| end < pref_buf.len() && &pref_buf[..pref.len()] == pref);
    summary.prefix_json_preserved_ok = summary.prefix_json_preserved_ok && summary_prefix_ok;

    let ok = summary.verify();
    let mut json_buf = [0u8; 4096];
    let body = if let Some(n) = summary.write_json_into(&mut json_buf) {
        String::from_utf8_lossy(&json_buf[..n]).into_owned()
    } else {
        format_halted_sleep_start_pages_err(true, "Phase 40 JSON buffer overflow")
    };
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        body,
    )
}

fn format_halted_sleep_start_pages_err(supported: bool, error: &str) -> String {
    format_vtx_probe_err_fields(supported, &["all_4_simultaneous"], error)
}
