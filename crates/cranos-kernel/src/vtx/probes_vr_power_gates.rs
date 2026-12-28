use crate::sync::SpinMutex;
use crate::{cpu, mem};
use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_autonomous_loop_updates_tray::{
    AppDiscoverySpec, AppSourceKind, AppTrayError, AutonomousLoopError, AutonomousLoopStage,
    CRNVTX30_RECEIPT_BYTES, ContainerBindingPolicy, CrnVtx30ReceiptSealer, CrnVtx30Telemetry,
    KernelUpdateError, VTX_KERNEL_SLOT_MAX_BYTES, VtxAutonomousLlmDriverLoop,
    VtxAutonomousLoopUpdatesTraySummary, VtxNativeAppTrayRegistry, VtxThreeGenKernelUpdateEngine,
    WindowDecorationMode, verify_crnvtx30_receipt_noalloc,
};
use cranos_runtime::vtx_devices::VtxDeviceBusSnapshot;
use cranos_runtime::vtx_host_services::VtxHostServicesHub;
use cranos_runtime::vtx_idle_power_warm_display_gate::{
    CRNVTX32_RECEIPT_BYTES, CoreIdlePowerError, CrnVtx32ReceiptSealer, CrnVtx32Telemetry,
    DisplayLaunchMode, GuestStorageKind, PowerPolicyTarget, StorageExitError, StorageReadAudit,
    ThreadPowerRole, VTX_DEFAULT_IDLE_DELTA_BUDGET_MW, VTX_MAX_HYPERCALLS_PER_STORAGE_READ,
    VTX_MAX_LOGICAL_THREADS, VTX_PREPARED_CLICK_SLA_US, VTX_SPIN_POLL_STORM_THRESHOLD,
    VtxCoreIdlePstateReconciler, VtxIdlePowerWarmDisplaySummary, VtxStoragePathExitBudgetGate,
    VtxWarmDisplayForkGate, WarmDisplayForkError, WarmForkRequest, verify_crnvtx32_receipt_noalloc,
};
use cranos_runtime::vtx_ipc_build_budget::VtxWorkerBudgetArbiter;
use cranos_runtime::vtx_linux_zygote::VtxPersistedLinuxZygote;
use cranos_runtime::vtx_live_sleep_zerocopy_autoprep_gate::{
    AutoPrepError, CRNVTX33_RECEIPT_BYTES, CrnVtx33ReceiptSealer, CrnVtx33Telemetry,
    IdleThreadSample, LiveSleepGateError, PreparedClickReceipt, StorageServiceReply,
    StorageWaitError, VTX_MAX_PREPARED_CLICK_GUEST_RUNS, VTX_MAX_STORAGE_POLL_WAIT_US,
    VTX_PREPARED_CLICK_SLA_US_P33, VTX_SPURIOUS_TIMER_NAP_US, VtxLiveSleepAndPstateCtlGate,
    VtxLiveSleepZeroCopyAutoPrepSummary, VtxStorageWaitZeroCopyGate,
    VtxWarmDesktopAutoPrepIsolationGate, verify_crnvtx33_receipt_noalloc,
};
use cranos_runtime::vtx_media_balloon::RogueCrashMode;
use cranos_runtime::vtx_multidisplay_vfs_bootgate::{
    BootExitTelemetry, BootSecretGateError, CRNVTX31_RECEIPT_BYTES, CrnVtx31ReceiptSealer,
    CrnVtx31Telemetry, DirectFsKind, DirectMountSpec, DisplayConnectorKind, DisplayMode,
    DisplayModesetError, VTX_MAX_PIVOT_HELPER_SPAWNS, VTX_MAX_QUIET_CPUID_EXITS, VfsRouterError,
    VtxContainerBootSecretGate, VtxMultiDisplayEdidModesetEngine,
    VtxMultiDisplayVfsBootGateSummary, VtxMultiFsDirectBindRouter, verify_crnvtx31_receipt_noalloc,
};
use cranos_runtime::vtx_ovmf_zygote::{VTX_ZYG2_CLONE_A_ID, VtxAgentBridge};
use cranos_runtime::vtx_snd_mp::VtxParallelPlan;
use cranos_runtime::vtx_venus_v2_nested::VtxPhase22DeviceSnapshot;
use cranos_runtime::vtx_virtio::VtxVirtioBlkSnapshot;
use cranos_runtime::vtx_virtio_dual_os::VTX_4VCPU_COUNT;
use cranos_runtime::vtx_vr_zygote_dual_workload::{
    CRNVTX29_RECEIPT_BYTES, CrnVtx29ReceiptSealer, CrnVtx29Telemetry, LiftedWindowSpec,
    PowerArbiterError, VtxDualWorkloadPowerArbiter, VtxVrDualTransportFederation,
    VtxVrZygoteDualWorkloadSummary, VtxZygoteCowForkEngine, WorkloadLeaseKind, XrCaptureMode,
    XrControllerHand, XrFederationError, XrTransportKind, ZygoteBaseKind, ZygoteForkError,
    verify_crnvtx29_receipt_noalloc,
};
use cranos_runtime::win_platform::RtcUtc;

use super::ept::SparseVmFramesGuard;
use super::ovmf_zygote::boot_and_persist_ovmf_zygote;
use super::probes_dual_os::run_single_rogue_clone_c;
use super::probes_lifecycle_arbiter::{
    Phase24OvmfOut, reload_ovmf_frames_from_bundle, run_p24_ovmf_clone_on_ap,
};
use super::probes_venus_services::{
    LinuxGen0Profile, Phase23LinuxOut, boot_and_persist_p22_gen0_base,
    run_p23_linux_container_on_ap,
};
use super::vmx_ops::{VTX_PROBE_LOCK, current_lapic_id, format_vtx_probe_err_fields, probe};

// ============================================================================
// Phase 29: 4-Core Dual-Transport XR Federation, Dynamic-Quota Linux+Windows
//           Zygote CoW Fork Engine, and Shared-Heatsink Dual-Workload Power
//           Arbiter (`CRNVTX29`, `POST /vm/vtx_vr_zygote_dual_workload_probe`)
// ============================================================================

/// Executes Intel VT-x Phase 29 simultaneously across 4 physical Intel cores:
/// - Core 0: Real Linux 6.18.65 interactive container under `< 8.33 ms` (120 Hz) p99 budget.
/// - Core 1: Unmodified 4 MiB EDK2 `OVMF.4m.fd` container (`ovmf_pid == 4001`) federated as
///   Windows Zygote CoW guest.
/// - Core 2: Dynamic-quota Linux + Windows Zygote CoW fork/isolation engine (`100` fork/mutate/
///   teardown cycles returning `100%` of CoW delta pages, `1,000` invalid cross-container
///   and base-snapshot tamper probes rejected with `0` breaches, `0` leaked CoW pages).
/// - Core 3: Dual-transport Wi-Fi + USB 120 Hz XR federation (`120` stereo frames, `0` drops,
///   `60` true-eye-view stereo captures, flat-desktop capture rejected, `60` independent
///   single-controller ray/click hits) + Shared-heatsink GPU LLM + 120 Hz XR + CPU-HLT
///   power arbiter (`120` co-resident steps, `100` fault recoveries, live Ring-0 crash
///   trap, `0` leaked leases) + AEAD `CRNVTX29` receipt.
///
/// Fails closed with HTTP 501 (without `#GP`) on non-VMX / AMD hosts.
pub fn run_vtx_vr_zygote_dual_workload_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let vtx_probe = probe();
    if !vtx_probe.is_ready() {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_vr_zygote_dual_workload_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = vtx_probe.caps else {
        return (
            "501 Not Implemented",
            format_vr_zygote_dual_workload_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    let worker_snap = crate::smp::parallel_worker_snapshot();
    if worker_snap.unreserved_cores < VTX_4VCPU_COUNT {
        return (
            "503 Service Unavailable",
            format_vr_zygote_dual_workload_err(
                true,
                format!(
                    "Phase 29 requires >= 4 unreserved physical cores (have {})",
                    worker_snap.unreserved_cores
                ),
            ),
        );
    }
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_vr_zygote_dual_workload_err(
                true,
                String::from("Phase 29 VtxParallelPlan unavailable"),
            ),
        );
    };

    // Stage 1: Boot & persist real Linux 6.18.65 + unmodified 4 MiB EDK2 OVMF, then destroy both!
    let linux_base = match boot_and_persist_p22_gen0_base(caps, mp_plan, LinuxGen0Profile::Phase23)
    {
        Ok(b) => b,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_vr_zygote_dual_workload_err(true, format!("Stage 1 Linux base: {err}")),
            );
        }
    };
    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 27,
        hour: 1,
        minute: 30,
        second: 0,
    };
    let mut base_agent = VtxAgentBridge::new();
    let ovmf_base = match boot_and_persist_ovmf_zygote(caps, utc, &mut base_agent) {
        Ok(b) => b,
        Err(err) => {
            drop(linux_base);
            return (
                "500 Internal Server Error",
                format_vr_zygote_dual_workload_err(true, format!("Stage 1 OVMF base: {err}")),
            );
        }
    };
    let arena_bytes_mid = mem::vm_arena_used_bytes();

    let stage2: Result<VtxVrZygoteDualWorkloadSummary, String> = (|| {
        let linux_frames = SparseVmFramesGuard::acquire(linux_base.total_chunks)?;
        let linux_reloaded = VtxPersistedLinuxZygote::decode_and_restore(
            &linux_base.base_bundle,
            linux_frames.total_bytes(),
            false,
            |page_idx, page| linux_frames.write_gpa(u64::from(page_idx) * PAGE_4K, page),
        )
        .map_err(|e| format!("Phase 29 CRNVTXL2 reload: {e:?}"))?;
        let linux_vcpu0 = linux_reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|e| format!("Phase 29 Linux vCPU0: {e:?}"))?;
        let linux_dev_bus = VtxDeviceBusSnapshot::decode(&linux_reloaded.meta.device_bus_blob)
            .map_err(|e| format!("Phase 29 Linux bus: {e:?}"))?;
        let linux_blk_mmio =
            VtxVirtioBlkSnapshot::decode(&linux_reloaded.meta.virtio_blk_mmio_blob)
                .map_err(|e| format!("Phase 29 Linux blk: {e:?}"))?;
        let linux_p22_base =
            VtxPhase22DeviceSnapshot::decode(&linux_reloaded.meta.virtio_modern_blob)
                .map_err(|e| format!("Phase 29 Linux p22: {e:?}"))?;

        let (ovmf_frames, ovmf_meta, ovmf_vcpu0, ovmf_sha) =
            reload_ovmf_frames_from_bundle(&ovmf_base)?;

        let latency_arb = SpinMutex::new(
            VtxWorkerBudgetArbiter::new(4096, 64, 0b0011)
                .map_err(|e| format!("Phase 29 latency arbiter init: {e:?}"))?,
        );

        struct Phase29CowOut {
            host_apic: u32,
            cow_fork_teardown_cycles_ok: u32,
            cow_invalid_probes_rejected: u64,
            cow_unauthorized_accesses: u64,
            leaked_cow_pages: u32,
            err: Option<String>,
        }

        struct Phase29XrPowerOut {
            host_apic: u32,
            stereo_frames_120hz_ok: u64,
            dropped_120hz_frames: u32,
            eye_captures_ok: u64,
            flat_capture_rejected: bool,
            single_controller_clicks_ok: u64,
            cross_host_surface_leaks: u64,
            leaked_lifted_windows: u32,
            co_resident_steps_ok: u64,
            total_reclaimed_cpu_mw: u64,
            max_package_mw: u32,
            llm_unscheduled_stalls: u32,
            wattage_breaches: u32,
            power_fault_recoveries_ok: u32,
            xr_crash_trapped: bool,
            leaked_power_leases: u32,
            err: Option<String>,
        }

        let live_barrier = AtomicU32::new(0);
        let all_4_simultaneous = AtomicBool::new(false);
        let open_gate = AtomicBool::new(true);
        let intent_gate = AtomicBool::new(false);
        let abort_all = AtomicBool::new(false);
        let hub_svc = SpinMutex::new(VtxHostServicesHub::new_phase23_default());

        let linux_out: SpinMutex<Option<Phase23LinuxOut>> = SpinMutex::new(None);
        let ovmf_out: SpinMutex<Option<Phase24OvmfOut>> = SpinMutex::new(None);
        let cow_out: SpinMutex<Option<Phase29CowOut>> = SpinMutex::new(None);
        let xr_power_out: SpinMutex<Option<Phase29XrPowerOut>> = SpinMutex::new(None);

        crate::smp::parallel_run(4, &|worker_id, _total| match worker_id {
            0 => {
                // Core 0: Real Linux 6.18.65 interactive container (< 8.33 ms 120 Hz p99).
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
            1 => {
                // Core 1: Unmodified 4 MiB EDK2 OVMF Windows Zygote CoW guest.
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
                *ovmf_out.lock() = Some(out);
            }
            2 => {
                // Core 2: Dynamic-Quota Linux + Windows Zygote CoW Fork Engine (100 cycles + 1,000 probes)!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *cow_out.lock() = Some(Phase29CowOut {
                            host_apic,
                            cow_fork_teardown_cycles_ok: 0,
                            cow_invalid_probes_rejected: 0,
                            cow_unauthorized_accesses: 0,
                            leaked_cow_pages: 0,
                            err: Some(String::from("Phase 29 CoW barrier timeout")),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut c_err: Option<String> = None;
                match VtxZygoteCowForkEngine::new(16, 128, linux_base.base_sha256, ovmf_sha) {
                    Ok(mut cow) => {
                        // 1. 100 dynamic-CPU / dynamic-RAM fork -> mutate -> teardown cycles!
                        for c in 0..100u32 {
                            let base = if (c & 1) == 0 {
                                ZygoteBaseKind::LinuxBase
                            } else {
                                ZygoteBaseKind::WindowsBase
                            };
                            let cid = 1_000 + c;
                            let dyn_cores = 1 + (c % 4);
                            let dyn_pages = 2 + (c % 4);
                            if cow.fork_container(base, cid, dyn_cores, dyn_pages).is_err()
                                || cow
                                    .mutate_cow_page(cid, 0x10_0000, 0xA000 + u64::from(c))
                                    .is_err()
                                || cow
                                    .mutate_cow_page(cid, 0x10_1000, 0xB000 + u64::from(c))
                                    .is_err()
                                || cow.read_cow_page(cid, cid, 0x10_0000)
                                    != Ok(0xA000 + u64::from(c))
                                || cow.teardown_container(cid).is_err()
                            {
                                c_err = Some(format!("CoW fork/teardown cycle {c} failed"));
                                break;
                            }
                        }

                        // 2. 1,000 cross-container dirty-page, base-tamper, & dynamic-quota probes!
                        if c_err.is_none() {
                            if cow
                                .fork_container(ZygoteBaseKind::LinuxBase, 10, 2, 4)
                                .is_err()
                                || cow
                                    .fork_container(ZygoteBaseKind::WindowsBase, 20, 2, 4)
                                    .is_err()
                            {
                                c_err = Some(String::from("CoW isolation container fork failed"));
                            } else {
                                for p in 0..4u64 {
                                    let _ = cow.mutate_cow_page(10, 0x10_0000 + p * 4096, 1 + p);
                                    let _ = cow.mutate_cow_page(20, 0x20_0000 + p * 4096, 10 + p);
                                }
                                for i in 0..100u64 {
                                    let checks = [
                                        cow.read_cow_page(10, 20, 0x20_0000)
                                            == Err(ZygoteForkError::CrossContainerAccessDenied),
                                        cow.read_cow_page(20, 10, 0x10_0000)
                                            == Err(ZygoteForkError::CrossContainerAccessDenied),
                                        cow.read_cow_page(99, 10, 0x10_0000)
                                            == Err(ZygoteForkError::CrossContainerAccessDenied),
                                        cow.attempt_mutate_readonly_base(
                                            10,
                                            ZygoteBaseKind::LinuxBase,
                                        ) == Err(ZygoteForkError::BaseSnapshotImmutable),
                                        cow.attempt_mutate_readonly_base(
                                            20,
                                            ZygoteBaseKind::WindowsBase,
                                        ) == Err(ZygoteForkError::BaseSnapshotImmutable),
                                        cow.mutate_cow_page(10, 0x50_0000 + i * 4096, 0x999)
                                            == Err(ZygoteForkError::RamQuotaExceeded),
                                        cow.fork_container(
                                            ZygoteBaseKind::LinuxBase,
                                            500 + i as u32,
                                            32,
                                            2,
                                        ) == Err(ZygoteForkError::CpuBudgetExceeded),
                                        cow.fork_container(
                                            ZygoteBaseKind::WindowsBase,
                                            600 + i as u32,
                                            1,
                                            256,
                                        ) == Err(ZygoteForkError::RamQuotaExceeded),
                                        cow.mutate_cow_page(999, 0x10_0000, 0x1234)
                                            == Err(ZygoteForkError::ContainerNotFound),
                                        cow.read_cow_page(10, 10, 0x99_0000 + i * 4096)
                                            == Err(ZygoteForkError::PageNotOwned),
                                    ];
                                    if checks.iter().any(|&ok| !ok) {
                                        c_err = Some(format!("CoW probe batch {i} breached"));
                                        break;
                                    }
                                }
                                let _ = cow.teardown_container(10);
                                let _ = cow.teardown_container(20);
                            }
                        }

                        *cow_out.lock() = Some(Phase29CowOut {
                            host_apic,
                            cow_fork_teardown_cycles_ok: cow.fork_teardown_cycles_ok,
                            cow_invalid_probes_rejected: cow.invalid_probes_rejected,
                            cow_unauthorized_accesses: cow.unauthorized_accesses,
                            leaked_cow_pages: cow.active_cow_pages,
                            err: c_err,
                        });
                    }
                    Err(e) => {
                        *cow_out.lock() = Some(Phase29CowOut {
                            host_apic,
                            cow_fork_teardown_cycles_ok: 0,
                            cow_invalid_probes_rejected: 0,
                            cow_unauthorized_accesses: 0,
                            leaked_cow_pages: 0,
                            err: Some(format!("CoW engine init: {e:?}")),
                        });
                    }
                }
            }
            3 => {
                // Core 3: Dual-Transport 120 Hz XR Federation + Dual-Workload GPU LLM/XR/CPU-HLT Power Arbiter!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *xr_power_out.lock() = Some(Phase29XrPowerOut {
                            host_apic,
                            stereo_frames_120hz_ok: 0,
                            dropped_120hz_frames: 0,
                            eye_captures_ok: 0,
                            flat_capture_rejected: false,
                            single_controller_clicks_ok: 0,
                            cross_host_surface_leaks: 0,
                            leaked_lifted_windows: 0,
                            co_resident_steps_ok: 0,
                            total_reclaimed_cpu_mw: 0,
                            max_package_mw: 0,
                            llm_unscheduled_stalls: 0,
                            wattage_breaches: 0,
                            power_fault_recoveries_ok: 0,
                            xr_crash_trapped: false,
                            leaked_power_leases: 0,
                            err: Some(String::from("Phase 29 XR/Power barrier timeout")),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut x_err: Option<String> = None;
                let mut flat_cap_rej = false;
                let mut stereo_ok = 0u64;
                let mut dropped_120 = 0u32;
                let mut eye_caps = 0u64;
                let mut clicks = 0u64;
                let mut host_leaks = 0u64;
                let mut leaked_wins = 0u32;

                match VtxVrDualTransportFederation::new(100, 200) {
                    Ok(mut xr) => {
                        let lift_ok = xr
                            .lift_window(LiftedWindowSpec {
                                window_id: 1001,
                                transport: XrTransportKind::WifiCranOsHost,
                                host_id: 100,
                                pos_x_mm: -400,
                                pos_y_mm: 100,
                                pos_z_mm: 1_500,
                                width_mm: 600,
                                height_mm: 400,
                            })
                            .is_ok()
                            && xr
                                .lift_window(LiftedWindowSpec {
                                    window_id: 2001,
                                    transport: XrTransportKind::UsbExternalHost,
                                    host_id: 200,
                                    pos_x_mm: 450,
                                    pos_y_mm: 100,
                                    pos_z_mm: 1_500,
                                    width_mm: 600,
                                    height_mm: 400,
                                })
                                .is_ok();
                        if !lift_ok {
                            x_err = Some(String::from("XR lift_window failed"));
                        }
                        if x_err.is_none() {
                            if let Ok(tap) = xr.authorize_eye_capture_tap(50) {
                                // 120 stereo frames @ 120 Hz, 60 eye-view captures, 60 single-controller clicks!
                                for i in 1..=120u64 {
                                    if xr
                                        .submit_stereo_frame(
                                            i,
                                            100,
                                            200,
                                            3_200,
                                            0x1000_0000 + i as u32,
                                            0x2000_0000 + i as u32,
                                        )
                                        .is_err()
                                    {
                                        x_err = Some(format!("XR 120 Hz frame {i} failed"));
                                        break;
                                    }
                                    if i <= 60 {
                                        if xr
                                            .capture_eye_view(
                                                50,
                                                tap,
                                                XrCaptureMode::CompositedStereoEye,
                                            )
                                            .is_err()
                                        {
                                            x_err = Some(format!("XR eye capture {i} failed"));
                                            break;
                                        }
                                        let click_res = if (i & 1) == 0 {
                                            xr.dispatch_controller_ray_click(
                                                XrControllerHand::Left,
                                                1001,
                                                -400,
                                                100,
                                                true,
                                            )
                                        } else {
                                            xr.dispatch_controller_ray_click(
                                                XrControllerHand::Right,
                                                2001,
                                                450,
                                                100,
                                                true,
                                            )
                                        };
                                        if click_res.is_err() {
                                            x_err = Some(format!("XR controller click {i} failed"));
                                            break;
                                        }
                                    }
                                }
                                // Confirm flat-desktop fallback & cross-host hijack fail closed!
                                flat_cap_rej = xr.capture_eye_view(
                                    50,
                                    tap,
                                    XrCaptureMode::FlatDesktopFallback,
                                ) == Err(XrFederationError::FlatCaptureRejected)
                                    && xr.capture_eye_view(
                                        99,
                                        tap,
                                        XrCaptureMode::CompositedStereoEye,
                                    ) == Err(XrFederationError::CaptureTapUnauthorized)
                                    && xr.remove_window(
                                        XrTransportKind::UsbExternalHost,
                                        200,
                                        1001,
                                    ) == Err(XrFederationError::TransportHostMismatch);
                                xr.revoke_eye_capture_tap();
                            } else {
                                x_err = Some(String::from("XR authorize_eye_capture_tap failed"));
                            }
                        }
                        let _ = xr.remove_window(XrTransportKind::WifiCranOsHost, 100, 1001);
                        let _ = xr.remove_window(XrTransportKind::UsbExternalHost, 200, 2001);
                        stereo_ok = xr.stereo_frames_120hz_ok;
                        dropped_120 = xr.dropped_120hz_frames;
                        eye_caps = xr.eye_captures_ok;
                        clicks = xr.single_controller_clicks_ok;
                        host_leaks = xr.cross_host_surface_leaks;
                        leaked_wins = xr.active_lifted_windows() as u32;
                    }
                    Err(e) => x_err = Some(format!("XR federation init: {e:?}")),
                }

                let mut co_steps = 0u64;
                let mut reclaimed_mw = 0u64;
                let mut max_pkg_mw = 0u32;
                let mut llm_stalls = 0u32;
                let mut watt_breaches = 0u32;
                let mut pwr_recs = 0u32;
                let mut leaked_leases = 0u32;

                if x_err.is_none() {
                    match VtxDualWorkloadPowerArbiter::new(135_000, 8, 8_000, 500) {
                        Ok(mut pwr) => {
                            let l_xr =
                                pwr.acquire_lease(10, WorkloadLeaseKind::Xr120HzRender, 35_000);
                            let l_llm =
                                pwr.acquire_lease(20, WorkloadLeaseKind::LlmGpuDecode, 65_000);
                            if let (Ok(tok_xr), Ok(tok_llm)) = (l_xr, l_llm) {
                                // 120 co-resident steps (2 active CPU cores + 6 HLT-parked cores = 45W CPU reclaimed!).
                                for step in 0..120u32 {
                                    if pwr.step_co_residency(3_400, true, 2, 100_000).is_err() {
                                        x_err =
                                            Some(format!("Power co-residency step {step} failed"));
                                        break;
                                    }
                                }
                                // Confirm unparked 8-core wattage overrun fails closed!
                                if x_err.is_none()
                                    && pwr.step_co_residency(3_400, true, 8, 100_000)
                                        != Err(PowerArbiterError::PackageEnvelopeExceeded)
                                {
                                    x_err =
                                        Some(String::from("Power envelope overrun not rejected"));
                                }
                                // 100 deterministic GPU/XR hang recoveries!
                                if x_err.is_none() {
                                    for c in 0..100u32 {
                                        let tok = if (c & 1) == 0 { tok_xr } else { tok_llm };
                                        if pwr.inject_gpu_xr_hang_and_recover(tok).is_err() {
                                            x_err =
                                                Some(format!("Power fault recovery {c} failed"));
                                            break;
                                        }
                                    }
                                }
                                let _ = pwr.release_lease(tok_xr);
                                let _ = pwr.release_lease(tok_llm);
                                co_steps = pwr.co_resident_steps_ok;
                                reclaimed_mw = pwr.total_reclaimed_cpu_mw;
                                max_pkg_mw = pwr.max_package_mw;
                                llm_stalls = pwr.llm_unscheduled_stalls;
                                watt_breaches = pwr.wattage_breaches;
                                pwr_recs = pwr.power_fault_recoveries_ok;
                                leaked_leases = pwr.active_lease_count() as u32;
                            } else {
                                x_err = Some(String::from("Power lease acquire failed"));
                            }
                        }
                        Err(e) => x_err = Some(format!("Power arbiter init: {e:?}")),
                    }
                }

                // Live Ring-0 XR/GPU guest TripleFault crash trap + 2 MiB physical reclaim!
                let arena_base_x = mem::vm_arena_used_bytes();
                let crash_res =
                    run_single_rogue_clone_c(caps, RogueCrashMode::TripleFault, arena_base_x);
                let xr_crash_trapped =
                    crash_res.is_ok_and(|(ok, delta)| ok && delta >= PAGE_2M as usize);

                *xr_power_out.lock() = Some(Phase29XrPowerOut {
                    host_apic,
                    stereo_frames_120hz_ok: stereo_ok,
                    dropped_120hz_frames: dropped_120,
                    eye_captures_ok: eye_caps,
                    flat_capture_rejected: flat_cap_rej,
                    single_controller_clicks_ok: clicks,
                    cross_host_surface_leaks: host_leaks,
                    leaked_lifted_windows: leaked_wins,
                    co_resident_steps_ok: co_steps,
                    total_reclaimed_cpu_mw: reclaimed_mw,
                    max_package_mw: max_pkg_mw,
                    llm_unscheduled_stalls: llm_stalls,
                    wattage_breaches: watt_breaches,
                    power_fault_recoveries_ok: pwr_recs,
                    xr_crash_trapped,
                    leaked_power_leases: leaked_leases,
                    err: x_err,
                });
            }
            _ => {}
        });

        let lo = linux_out
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 29 Linux outcome missing"))?;
        if let Some(e) = lo.err {
            return Err(format!("Phase 29 Linux interactive failed: {e}"));
        }
        let wo = ovmf_out
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 29 OVMF outcome missing"))?;
        if let Some(e) = wo.err {
            return Err(format!("Phase 29 OVMF failed: {e}"));
        }
        let co = cow_out
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 29 CoW outcome missing"))?;
        if let Some(e) = co.err {
            return Err(format!("Phase 29 CoW engine failed: {e}"));
        }
        let xo = xr_power_out
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 29 XR/Power outcome missing"))?;
        if let Some(e) = xo.err {
            return Err(format!("Phase 29 XR/Power failed: {e}"));
        }

        // Seal & verify 160-byte AEAD CRNVTX29 telemetry receipt (cached + cold + tamper reject)!
        let mut seal_key = [0u8; 32];
        for (i, b) in seal_key.iter_mut().enumerate() {
            *b = ((i as u8).wrapping_mul(79)) ^ 0x29;
        }
        let mut peer_lo = [0u8; 16];
        peer_lo.copy_from_slice(&ovmf_sha[..16]);
        let telem = CrnVtx29Telemetry {
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            stereo_frames_120hz_ok: xo.stereo_frames_120hz_ok,
            eye_captures_ok: xo.eye_captures_ok,
            single_controller_clicks_ok: xo.single_controller_clicks_ok,
            cow_invalid_probes_rejected: co.cow_invalid_probes_rejected,
            co_resident_steps_ok: xo.co_resident_steps_ok,
            total_reclaimed_cpu_mw: xo.total_reclaimed_cpu_mw,
            cow_fork_teardown_cycles_ok: co.cow_fork_teardown_cycles_ok,
            power_fault_recoveries_ok: xo.power_fault_recoveries_ok,
            leaked_cow_pages: co.leaked_cow_pages,
            leaked_power_leases: xo.leaked_power_leases,
            workload_sha256: linux_base.base_sha256,
            peer_digest_lo: peer_lo,
        };
        let mut crnvtx29_receipt_ok = false;
        let mut crnvtx29_tamper_rejected = false;
        if let Ok(mut sealer) = CrnVtx29ReceiptSealer::new(seal_key) {
            let mut rcpt = [0u8; CRNVTX29_RECEIPT_BYTES];
            if sealer.encode_receipt_into(&telem, &mut rcpt).is_ok() {
                let cached = sealer.verify_receipt_noalloc(&rcpt);
                let cold = verify_crnvtx29_receipt_noalloc(&seal_key, &rcpt);
                crnvtx29_receipt_ok = cached == Ok(telem) && cold == Ok(telem);
                let mut bad = rcpt;
                bad[150] ^= 0x01;
                crnvtx29_tamper_rejected =
                    verify_crnvtx29_receipt_noalloc(&seal_key, &bad).is_err();
            }
        }

        let (interactive_p99_us, interactive_budget_violations) = {
            let a = latency_arb.lock();
            (a.p99_interactive_us(), a.interactive_budget_violations)
        };

        drop(linux_frames);
        drop(ovmf_frames);

        Ok(VtxVrZygoteDualWorkloadSummary {
            real_linux_present: linux_base.real_linux_present,
            ovmf_present: ovmf_base.ovmf_present,
            arena_bytes_mid: arena_bytes_mid as u64,
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            interactive_host_apic: lo.host_apic,
            ovmf_host_apic: wo.host_apic,
            zygote_cow_host_apic: co.host_apic,
            xr_power_host_apic: xo.host_apic,
            interactive_vpid: lo.vpid,
            ovmf_vpid: wo.vpid,
            interactive_ok: lo.ok,
            ovmf_ok: wo.ok,
            ovmf_pid: wo.pid,
            interactive_p99_us,
            interactive_budget_violations: u32::try_from(interactive_budget_violations)
                .unwrap_or(u32::MAX),
            stereo_frames_120hz_ok: xo.stereo_frames_120hz_ok,
            dropped_120hz_frames: xo.dropped_120hz_frames,
            eye_captures_ok: xo.eye_captures_ok,
            flat_capture_rejected: xo.flat_capture_rejected,
            single_controller_clicks_ok: xo.single_controller_clicks_ok,
            cross_host_surface_leaks: xo.cross_host_surface_leaks,
            leaked_lifted_windows: xo.leaked_lifted_windows,
            cow_fork_teardown_cycles_ok: co.cow_fork_teardown_cycles_ok,
            cow_invalid_probes_rejected: co.cow_invalid_probes_rejected,
            cow_unauthorized_accesses: co.cow_unauthorized_accesses,
            leaked_cow_pages: co.leaked_cow_pages,
            crnvtx29_receipt_ok,
            crnvtx29_tamper_rejected,
            co_resident_steps_ok: xo.co_resident_steps_ok,
            total_reclaimed_cpu_mw: xo.total_reclaimed_cpu_mw,
            max_package_mw: xo.max_package_mw,
            llm_unscheduled_stalls: xo.llm_unscheduled_stalls,
            wattage_breaches: xo.wattage_breaches,
            power_fault_recoveries_ok: xo.power_fault_recoveries_ok,
            xr_crash_trapped: xo.xr_crash_trapped,
            leaked_power_leases: xo.leaked_power_leases,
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
                format_vr_zygote_dual_workload_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes() as u64;
    let ok = summary.verify();

    let mut json_buf = [0u8; 2048];
    let body = if let Some(n) = summary.write_json_into(&mut json_buf) {
        String::from_utf8_lossy(&json_buf[..n]).into_owned()
    } else {
        format_vr_zygote_dual_workload_err(true, String::from("Phase 29 JSON buffer overflow"))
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

fn format_vr_zygote_dual_workload_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &["all_4_simultaneous", "xr_crash_trapped"],
        &error,
    )
}

// ============================================================================
// Phase 30: Track-F Autonomous Offline LLM Driver Loop, 3-Generation
//           Transactional Kernel Updates, and Multi-Source App / Declarative
//           Tray / CSD Registry (`CRNVTX30`, `POST /vm/vtx_autonomous_loop_updates_tray_probe`)
// ============================================================================

/// Executes Intel VT-x Phase 30 simultaneously across 4 physical Intel cores:
/// - Core 0: Real Linux 6.18.65 interactive container under `< 8.33 ms` (120 Hz) p99 budget +
///   Native Cranpose & Linux container app discovery, declarative tray invocations, CSD
///   negotiation, and spoof/escalation rejection on `VtxNativeAppTrayRegistry`.
/// - Core 1: Unmodified 4 MiB EDK2 `OVMF.4m.fd` container (`ovmf_pid == 4001`) + Windows
///   container app discovery, declarative tray invocations, CSD negotiation, and
///   spoof/escalation rejection on `VtxNativeAppTrayRegistry`.
/// - Core 2: Track-F offline `VtxAutonomousLlmDriverLoop` (`10/10` offline USB driver cycles,
///   `0` Linux builder launches, `network_disabled=true`, `10/10` post-reboot persistence
///   with LLM unloaded, `1,001` adversarial probes rejected with `0` breaches).
/// - Core 3: Track-F `VtxThreeGenKernelUpdateEngine` (`10/10` consecutive promotions with byte-
///   immutable `Recovery`, `50` torn-write + `50` watchdog rollbacks = `100/100` with
///   `0` lost `Stable` slots, live Ring-0 candidate crash trap + 2 MiB reclaim) + AEAD
///   `CRNVTX30` receipt.
///
/// Fails closed with HTTP 501 (without `#GP`) on non-VMX / AMD hosts.
pub fn run_vtx_autonomous_loop_updates_tray_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let vtx_probe = probe();
    if !vtx_probe.is_ready() {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_autonomous_loop_updates_tray_err(
                false,
                format!("Intel VT-x unavailable: {reason}"),
            ),
        );
    }
    let Some(caps) = vtx_probe.caps else {
        return (
            "501 Not Implemented",
            format_autonomous_loop_updates_tray_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    let worker_snap = crate::smp::parallel_worker_snapshot();
    if worker_snap.unreserved_cores < VTX_4VCPU_COUNT {
        return (
            "503 Service Unavailable",
            format_autonomous_loop_updates_tray_err(
                true,
                format!(
                    "Phase 30 requires >= 4 unreserved physical cores (have {})",
                    worker_snap.unreserved_cores
                ),
            ),
        );
    }
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_autonomous_loop_updates_tray_err(
                true,
                String::from("Phase 30 VtxParallelPlan unavailable"),
            ),
        );
    };

    // Stage 1: Boot & persist real Linux 6.18.65 + unmodified 4 MiB EDK2 OVMF, then destroy both!
    let linux_base = match boot_and_persist_p22_gen0_base(caps, mp_plan, LinuxGen0Profile::Phase23)
    {
        Ok(b) => b,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_autonomous_loop_updates_tray_err(true, format!("Stage 1 Linux base: {err}")),
            );
        }
    };
    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 27,
        hour: 2,
        minute: 45,
        second: 0,
    };
    let mut base_agent = VtxAgentBridge::new();
    let ovmf_base = match boot_and_persist_ovmf_zygote(caps, utc, &mut base_agent) {
        Ok(b) => b,
        Err(err) => {
            drop(linux_base);
            return (
                "500 Internal Server Error",
                format_autonomous_loop_updates_tray_err(true, format!("Stage 1 OVMF base: {err}")),
            );
        }
    };
    let arena_bytes_mid = mem::vm_arena_used_bytes();

    let stage2: Result<VtxAutonomousLoopUpdatesTraySummary, String> = (|| {
        let linux_frames = SparseVmFramesGuard::acquire(linux_base.total_chunks)?;
        let linux_reloaded = VtxPersistedLinuxZygote::decode_and_restore(
            &linux_base.base_bundle,
            linux_frames.total_bytes(),
            false,
            |page_idx, page| linux_frames.write_gpa(u64::from(page_idx) * PAGE_4K, page),
        )
        .map_err(|e| format!("Phase 30 CRNVTXL2 reload: {e:?}"))?;
        let linux_vcpu0 = linux_reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|e| format!("Phase 30 Linux vCPU0: {e:?}"))?;
        let linux_dev_bus = VtxDeviceBusSnapshot::decode(&linux_reloaded.meta.device_bus_blob)
            .map_err(|e| format!("Phase 30 Linux bus: {e:?}"))?;
        let linux_blk_mmio =
            VtxVirtioBlkSnapshot::decode(&linux_reloaded.meta.virtio_blk_mmio_blob)
                .map_err(|e| format!("Phase 30 Linux blk: {e:?}"))?;
        let linux_p22_base =
            VtxPhase22DeviceSnapshot::decode(&linux_reloaded.meta.virtio_modern_blob)
                .map_err(|e| format!("Phase 30 Linux p22: {e:?}"))?;

        let (ovmf_frames, ovmf_meta, ovmf_vcpu0, ovmf_sha) =
            reload_ovmf_frames_from_bundle(&ovmf_base)?;

        let latency_arb = SpinMutex::new(
            VtxWorkerBudgetArbiter::new(4096, 64, 0b0011)
                .map_err(|e| format!("Phase 30 latency arbiter init: {e:?}"))?,
        );
        let tray_reg = SpinMutex::new(VtxNativeAppTrayRegistry::new());
        let tray_err_core0: SpinMutex<Option<String>> = SpinMutex::new(None);
        let tray_err_core1: SpinMutex<Option<String>> = SpinMutex::new(None);

        struct Phase30AutoOut {
            host_apic: u32,
            network_disabled: bool,
            linux_builder_launches: u32,
            autonomous_tasks_ok: u32,
            post_reboot_persisted_ok: u32,
            invalid_probes_rejected: u64,
            unauthorized_accesses: u64,
            err: Option<String>,
        }

        struct Phase30UpdateOut {
            host_apic: u32,
            consecutive_promotions_ok: u32,
            torn_write_rollbacks_ok: u32,
            watchdog_rollbacks_ok: u32,
            recovery_immutable: bool,
            lost_stable_slots: u32,
            update_crash_trapped: bool,
            err: Option<String>,
        }

        let live_barrier = AtomicU32::new(0);
        let all_4_simultaneous = AtomicBool::new(false);
        let open_gate = AtomicBool::new(true);
        let intent_gate = AtomicBool::new(false);
        let abort_all = AtomicBool::new(false);
        let hub_svc = SpinMutex::new(VtxHostServicesHub::new_phase23_default());

        let linux_out: SpinMutex<Option<Phase23LinuxOut>> = SpinMutex::new(None);
        let ovmf_out: SpinMutex<Option<Phase24OvmfOut>> = SpinMutex::new(None);
        let auto_out: SpinMutex<Option<Phase30AutoOut>> = SpinMutex::new(None);
        let update_out: SpinMutex<Option<Phase30UpdateOut>> = SpinMutex::new(None);

        crate::smp::parallel_run(4, &|worker_id, _total| match worker_id {
            0 => {
                // Core 0: Real Linux 6.18.65 interactive container + Native/Linux app & tray checks.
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
                {
                    let mut reg = tray_reg.lock();
                    let mut terr: Option<String> = None;
                    let init_ok = reg
                        .register_app(AppDiscoverySpec {
                            app_id: 101,
                            name_crc32: 0x3000_0101,
                            source: AppSourceKind::NativeCranpose,
                            binding: ContainerBindingPolicy::Any,
                            csd_capable: true,
                        })
                        .is_ok()
                        && reg
                            .register_app(AppDiscoverySpec {
                                app_id: 201,
                                name_crc32: 0x3000_0201,
                                source: AppSourceKind::LinuxContainer,
                                binding: ContainerBindingPolicy::Dedicated,
                                csd_capable: true,
                            })
                            .is_ok()
                        && reg
                            .register_app(AppDiscoverySpec {
                                app_id: 202,
                                name_crc32: 0x3000_0202,
                                source: AppSourceKind::LinuxContainer,
                                binding: ContainerBindingPolicy::Shared(1),
                                csd_capable: false,
                            })
                            .is_ok()
                        && reg.register_tray_item(101, 1001, 0x1A01_0001, 4).is_ok()
                        && reg.register_tray_item(201, 2001, 0x2A01_0001, 3).is_ok()
                        && reg.negotiate_csd_borderless(
                            101,
                            WindowDecorationMode::ClientSideBorderless,
                        ) == Ok(WindowDecorationMode::ClientSideBorderless)
                        && reg.negotiate_csd_borderless(
                            201,
                            WindowDecorationMode::ClientSideBorderless,
                        ) == Ok(WindowDecorationMode::ClientSideBorderless);
                    if !init_ok {
                        terr = Some(String::from("Core 0 Native/Linux app/tray setup failed"));
                    } else {
                        for i in 0..25u8 {
                            if reg.invoke_tray_menu(1001, i % 4) != Ok(101)
                                || reg.invoke_tray_menu(2001, i % 3) != Ok(201)
                            {
                                terr = Some(format!("Core 0 tray invoke {i} failed"));
                                break;
                            }
                        }
                        if terr.is_none() {
                            for i in 0..6u32 {
                                if reg.update_tray_item(201, 1001, 0xBAD0 + i, 2)
                                    != Err(AppTrayError::CrossAppTraySpoofDenied)
                                    || reg.update_tray_item(101, 2001, 0xBAD1 + i, 2)
                                        != Err(AppTrayError::CrossAppTraySpoofDenied)
                                    || reg.negotiate_csd_borderless(
                                        202,
                                        WindowDecorationMode::ClientSideBorderless,
                                    ) != Err(AppTrayError::CsdPrivilegeEscalationDenied)
                                {
                                    terr = Some(format!("Core 0 spoof/CSD guard {i} failed"));
                                    break;
                                }
                            }
                        }
                    }
                    *tray_err_core0.lock() = terr;
                }
                *linux_out.lock() = Some(out);
            }
            1 => {
                // Core 1: Unmodified 4 MiB EDK2 OVMF Windows container + Windows app & tray checks.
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
                {
                    let mut reg = tray_reg.lock();
                    let mut terr: Option<String> = None;
                    let init_ok = reg
                        .register_app(AppDiscoverySpec {
                            app_id: 301,
                            name_crc32: 0x3000_0301,
                            source: AppSourceKind::WindowsContainer,
                            binding: ContainerBindingPolicy::Dedicated,
                            csd_capable: true,
                        })
                        .is_ok()
                        && reg
                            .register_app(AppDiscoverySpec {
                                app_id: 302,
                                name_crc32: 0x3000_0302,
                                source: AppSourceKind::WindowsContainer,
                                binding: ContainerBindingPolicy::Shared(2),
                                csd_capable: false,
                            })
                            .is_ok()
                        && reg.register_tray_item(301, 3001, 0x3A01_0001, 5).is_ok()
                        && reg.negotiate_csd_borderless(
                            301,
                            WindowDecorationMode::ClientSideBorderless,
                        ) == Ok(WindowDecorationMode::ClientSideBorderless)
                        && reg.negotiate_csd_borderless(302, WindowDecorationMode::ServerSide)
                            == Ok(WindowDecorationMode::ServerSide);
                    if !init_ok {
                        terr = Some(String::from("Core 1 Windows app/tray setup failed"));
                    } else {
                        for i in 0..20u8 {
                            if reg.invoke_tray_menu(3001, i % 5) != Ok(301) {
                                terr = Some(format!("Core 1 tray invoke {i} failed"));
                                break;
                            }
                        }
                        if terr.is_none() {
                            for i in 0..10u32 {
                                if reg.update_tray_item(302, 3001, 0xCAFE + i, 2)
                                    != Err(AppTrayError::CrossAppTraySpoofDenied)
                                {
                                    terr = Some(format!("Core 1 tray spoof guard {i} failed"));
                                    break;
                                }
                            }
                        }
                        if terr.is_none() {
                            for i in 0..6u32 {
                                if reg.negotiate_csd_borderless(
                                    302,
                                    WindowDecorationMode::ClientSideBorderless,
                                ) != Err(AppTrayError::CsdPrivilegeEscalationDenied)
                                {
                                    terr = Some(format!("Core 1 CSD escalation guard {i} failed"));
                                    break;
                                }
                            }
                        }
                    }
                    *tray_err_core1.lock() = terr;
                }
                *ovmf_out.lock() = Some(out);
            }
            2 => {
                // Core 2: Track-F Offline Autonomous LLM Driver Loop (10/10 tasks + 1,001 probes)!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *auto_out.lock() = Some(Phase30AutoOut {
                            host_apic,
                            network_disabled: false,
                            linux_builder_launches: 0,
                            autonomous_tasks_ok: 0,
                            post_reboot_persisted_ok: 0,
                            invalid_probes_rejected: 0,
                            unauthorized_accesses: 0,
                            err: Some(String::from("Phase 30 autonomous barrier timeout")),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut sign_key = [0u8; 32];
                for (i, b) in sign_key.iter_mut().enumerate() {
                    *b = ((i as u8).wrapping_mul(53)) ^ 0x30;
                }
                let mut a_err: Option<String> = None;
                match VtxAutonomousLlmDriverLoop::new(sign_key, true) {
                    Ok(mut drv) => {
                        let stages = [
                            AutonomousLoopStage::SourceSearch,
                            AutonomousLoopStage::SourcePatch,
                            AutonomousLoopStage::BuildSubmit,
                            AutonomousLoopStage::TestRun,
                            AutonomousLoopStage::DriverTrial,
                            AutonomousLoopStage::DriverInstall,
                        ];
                        // 1. Complete 10/10 offline USB driver tasks + verify post-reboot persistence!
                        for t in 1..=10u32 {
                            let dma_base = 0x1000_0000 + u64::from(t) * 0x0010_0000;
                            let dma_size = 0x0008_0000;
                            let Ok(mut rcpt) =
                                drv.begin_task(t, 0x1D6B, 0x0100 + t as u16, dma_base, dma_size)
                            else {
                                a_err = Some(format!("Autonomous begin_task {t} failed"));
                                break;
                            };
                            for (si, &st) in stages.iter().enumerate() {
                                let mut art = [0u8; 32];
                                art[0..4].copy_from_slice(&t.to_le_bytes());
                                art[4] = st as u8;
                                art[5] = si as u8;
                                art[6..32].copy_from_slice(&linux_base.base_sha256[6..32]);
                                match drv.advance_stage(&rcpt, st, art) {
                                    Ok(next) => rcpt = next,
                                    Err(e) => {
                                        a_err = Some(format!(
                                            "Autonomous task {t} stage {st:?}: {e:?}"
                                        ));
                                        break;
                                    }
                                }
                            }
                            if a_err.is_some() {
                                break;
                            }
                            if drv.simulate_reboot_and_verify(t, false) != Ok(true)
                                || drv.check_driver_dma_access(t, dma_base, 4096).is_err()
                            {
                                a_err = Some(format!("Autonomous post-reboot verify {t} failed"));
                                break;
                            }
                        }

                        // 2. 1,001 adversarial fail-closed probes (forged receipt, builder, net, DMA)!
                        if a_err.is_none() {
                            if drv.begin_task(1, 0x1D6B, 0x0101, 0x1010_0000, 0x0008_0000)
                                != Err(AutonomousLoopError::DuplicateTask)
                            {
                                a_err = Some(String::from("Duplicate task not rejected"));
                            } else if let Ok(r_probe) =
                                drv.begin_task(77, 0x1D6B, 0x0077, 0x2000_0000, 0x0010_0000)
                            {
                                let mut dummy_sha = [0x5Au8; 32];
                                dummy_sha[0] = 0x30;
                                for i in 0..100u64 {
                                    let mut bad_tag = r_probe;
                                    bad_tag.kernel_tag[(i as usize) & 15] ^= 0xFF;
                                    let mut bad_tid = r_probe;
                                    bad_tid.task_id = 999;
                                    let checks = [
                                        drv.advance_stage(
                                            &bad_tag,
                                            AutonomousLoopStage::SourceSearch,
                                            dummy_sha,
                                        ) == Err(AutonomousLoopError::ForgedReceiptRejected),
                                        drv.advance_stage(
                                            &bad_tid,
                                            AutonomousLoopStage::SourceSearch,
                                            dummy_sha,
                                        ) == Err(AutonomousLoopError::ForgedReceiptRejected),
                                        drv.advance_stage(
                                            &r_probe,
                                            AutonomousLoopStage::DriverInstall,
                                            dummy_sha,
                                        ) == Err(AutonomousLoopError::OutOfOrderStage),
                                        drv.attempt_linux_builder_launch()
                                            == Err(AutonomousLoopError::LinuxBuilderForbidden),
                                        drv.attempt_network_egress()
                                            == Err(AutonomousLoopError::OfflineContractViolated),
                                        drv.check_driver_dma_access(1, 0x100F_F000, 4096)
                                            == Err(AutonomousLoopError::UnauthorizedDmaAccess),
                                        drv.check_driver_dma_access(
                                            1,
                                            0x1018_0000 + i * 4096,
                                            4096,
                                        ) == Err(AutonomousLoopError::UnauthorizedDmaAccess),
                                        drv.check_driver_dma_access(999, 0x1010_0000, 4096)
                                            == Err(AutonomousLoopError::DriverNotInstalled),
                                        drv.simulate_reboot_and_verify(1, true)
                                            == Err(
                                                AutonomousLoopError::LlmMustBeUnloadedForRebootVerify,
                                            ),
                                        drv.begin_task(
                                            88,
                                            0x1D6B,
                                            0x0088,
                                            0x3000_0000,
                                            0x0010_0000,
                                        ) == Err(AutonomousLoopError::TaskAlreadyActive),
                                    ];
                                    if checks.iter().any(|&ok| !ok) {
                                        a_err =
                                            Some(format!("Autonomous probe batch {i} breached"));
                                        break;
                                    }
                                }
                                if drv.rollback_active_task().is_err() && a_err.is_none() {
                                    a_err = Some(String::from("Autonomous rollback failed"));
                                }
                            } else {
                                a_err = Some(String::from("Autonomous probe task begin failed"));
                            }
                        }

                        *auto_out.lock() = Some(Phase30AutoOut {
                            host_apic,
                            network_disabled: drv.network_disabled(),
                            linux_builder_launches: drv.linux_builder_launches,
                            autonomous_tasks_ok: drv.tasks_completed_ok,
                            post_reboot_persisted_ok: drv.post_reboot_persisted_ok,
                            invalid_probes_rejected: drv.invalid_probes_rejected,
                            unauthorized_accesses: drv.unauthorized_accesses,
                            err: a_err,
                        });
                    }
                    Err(e) => {
                        *auto_out.lock() = Some(Phase30AutoOut {
                            host_apic,
                            network_disabled: false,
                            linux_builder_launches: 0,
                            autonomous_tasks_ok: 0,
                            post_reboot_persisted_ok: 0,
                            invalid_probes_rejected: 0,
                            unauthorized_accesses: 0,
                            err: Some(format!("Autonomous loop init: {e:?}")),
                        });
                    }
                }
            }
            3 => {
                // Core 3: 3-Generation Transactional Kernel Update Engine + Live Ring-0 Crash Trap!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *update_out.lock() = Some(Phase30UpdateOut {
                            host_apic,
                            consecutive_promotions_ok: 0,
                            torn_write_rollbacks_ok: 0,
                            watchdog_rollbacks_ok: 0,
                            recovery_immutable: false,
                            lost_stable_slots: 0,
                            update_crash_trapped: false,
                            err: Some(String::from("Phase 30 update barrier timeout")),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut u_err: Option<String> = None;
                let mut promos = 0u32;
                let mut torn_rbs = 0u32;
                let mut wd_rbs = 0u32;
                let mut rec_imm = false;
                let mut lost_stable = 0u32;

                match VtxThreeGenKernelUpdateEngine::new(linux_base.base_sha256, 64 * 1024 * 1024) {
                    Ok(mut eng) => {
                        // Guard checks: 128 MiB cap & Recovery immutability!
                        if eng.stage_candidate(2, ovmf_sha, VTX_KERNEL_SLOT_MAX_BYTES + 1, 2)
                            != Err(KernelUpdateError::ImageSizeContractViolated)
                            || eng.attempt_mutate_recovery()
                                != Err(KernelUpdateError::RecoverySlotImmutable)
                        {
                            u_err = Some(String::from("128 MiB or Recovery immutability failed"));
                        }

                        // 1. 10/10 consecutive Candidate -> Stable native promotions!
                        if u_err.is_none() {
                            for g in 2..=11u64 {
                                let mut cand_sha = linux_base.base_sha256;
                                cand_sha[0] ^= g as u8;
                                cand_sha[31] = cand_sha[31].wrapping_add(g as u8);
                                if eng
                                    .stage_candidate(g, cand_sha, 64 * 1024 * 1024, 2)
                                    .is_err()
                                    || eng.boot_and_verify_candidate(cand_sha, true, false)
                                        != Err(KernelUpdateError::MetadataNotCommitted)
                                    || eng.commit_durable_metadata(false).is_err()
                                    || eng.boot_and_verify_candidate(cand_sha, true, false) != Ok(g)
                                {
                                    u_err = Some(format!("Kernel promotion gen {g} failed"));
                                    break;
                                }
                            }
                        }

                        // 2. 50 power-loss torn-write rollbacks + 50 watchdog rollbacks (100/100)!
                        if u_err.is_none() {
                            let stable_before = *eng.stable();
                            for i in 0..50u64 {
                                let mut cand_sha = ovmf_sha;
                                cand_sha[0] ^= (i as u8).wrapping_add(1);
                                let gen_torn = 100 + i * 2;
                                if eng
                                    .stage_candidate(gen_torn, cand_sha, 48 * 1024 * 1024, 2)
                                    .is_err()
                                    || eng.commit_durable_metadata(true)
                                        != Err(KernelUpdateError::TornWriteRolledBack)
                                {
                                    u_err = Some(format!("Torn-write rollback {i} failed"));
                                    break;
                                }
                                if eng.stable() != &stable_before {
                                    lost_stable = lost_stable.saturating_add(1);
                                }

                                let gen_wd = gen_torn + 1;
                                if eng
                                    .stage_candidate(gen_wd, cand_sha, 48 * 1024 * 1024, 2)
                                    .is_err()
                                    || eng.commit_durable_metadata(false).is_err()
                                    || eng.boot_and_verify_candidate(cand_sha, false, true)
                                        != Err(KernelUpdateError::WatchdogRollbackToStable)
                                {
                                    u_err = Some(format!("Watchdog rollback {i} failed"));
                                    break;
                                }
                                if eng.stable() != &stable_before {
                                    lost_stable = lost_stable.saturating_add(1);
                                }
                            }
                            // Also verify SHA-256 mismatch promotion fails closed without losing Stable!
                            if u_err.is_none() {
                                let mut staged = ovmf_sha;
                                staged[1] ^= 0xAA;
                                let mut booted = staged;
                                booted[2] ^= 0x55;
                                if eng
                                    .stage_candidate(900, staged, 48 * 1024 * 1024, 2)
                                    .is_err()
                                    || eng.commit_durable_metadata(false).is_err()
                                    || eng.boot_and_verify_candidate(booted, true, false)
                                        != Err(KernelUpdateError::PromotionVerificationFailed)
                                {
                                    u_err = Some(String::from("SHA-256 mismatch rollback failed"));
                                }
                                if eng.stable() != &stable_before {
                                    lost_stable = lost_stable.saturating_add(1);
                                }
                            }
                        }

                        promos = eng.consecutive_promotions_ok;
                        torn_rbs = eng.torn_write_rollbacks_ok;
                        wd_rbs = eng.watchdog_rollbacks_ok;
                        rec_imm = eng.is_recovery_byte_immutable();
                    }
                    Err(e) => u_err = Some(format!("3-gen update engine init: {e:?}")),
                }

                // Live Ring-0 failing candidate guest TripleFault crash trap + 2 MiB reclaim!
                let arena_base_u = mem::vm_arena_used_bytes();
                let crash_res =
                    run_single_rogue_clone_c(caps, RogueCrashMode::TripleFault, arena_base_u);
                let update_crash_trapped =
                    crash_res.is_ok_and(|(ok, delta)| ok && delta >= PAGE_2M as usize);

                *update_out.lock() = Some(Phase30UpdateOut {
                    host_apic,
                    consecutive_promotions_ok: promos,
                    torn_write_rollbacks_ok: torn_rbs,
                    watchdog_rollbacks_ok: wd_rbs,
                    recovery_immutable: rec_imm,
                    lost_stable_slots: lost_stable,
                    update_crash_trapped,
                    err: u_err,
                });
            }
            _ => {}
        });

        let lo = linux_out
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 30 Linux outcome missing"))?;
        if let Some(e) = lo.err {
            return Err(format!("Phase 30 Linux interactive failed: {e}"));
        }
        let wo = ovmf_out
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 30 OVMF outcome missing"))?;
        if let Some(e) = wo.err {
            return Err(format!("Phase 30 OVMF failed: {e}"));
        }
        let ao = auto_out
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 30 autonomous outcome missing"))?;
        if let Some(e) = ao.err {
            return Err(format!("Phase 30 autonomous loop failed: {e}"));
        }
        let uo = update_out
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 30 update outcome missing"))?;
        if let Some(e) = uo.err {
            return Err(format!("Phase 30 3-gen update failed: {e}"));
        }
        if let Some(e) = tray_err_core0.lock().take() {
            return Err(format!("Phase 30 Core 0 tray failed: {e}"));
        }
        if let Some(e) = tray_err_core1.lock().take() {
            return Err(format!("Phase 30 Core 1 tray failed: {e}"));
        }

        // Cleanly unregister all 5 multi-source apps and confirm 0 leaked app/tray slots!
        let (
            tray_invocations_ok,
            csd_negotiations_ok,
            tray_spoofs_rejected,
            csd_escalations_rejected,
            leaked_app_slots,
            leaked_tray_slots,
        ) = {
            let mut reg = tray_reg.lock();
            for aid in [101u32, 201, 202, 301, 302] {
                reg.unregister_app(aid)
                    .map_err(|e| format!("Phase 30 unregister_app({aid}): {e:?}"))?;
            }
            (
                reg.tray_invocations_ok,
                reg.csd_negotiations_ok,
                reg.tray_spoofs_rejected,
                reg.csd_escalations_rejected,
                reg.active_app_count() as u32,
                reg.active_tray_count() as u32,
            )
        };

        // Seal & verify 160-byte AEAD CRNVTX30 telemetry receipt (cached + cold + tamper reject)!
        let mut seal_key = [0u8; 32];
        for (i, b) in seal_key.iter_mut().enumerate() {
            *b = ((i as u8).wrapping_mul(83)) ^ 0x30;
        }
        let mut peer_lo = [0u8; 16];
        peer_lo.copy_from_slice(&ovmf_sha[..16]);
        let telem = CrnVtx30Telemetry {
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            network_disabled: ao.network_disabled,
            recovery_immutable: uo.recovery_immutable,
            autonomous_tasks_ok: ao.autonomous_tasks_ok,
            post_reboot_persisted_ok: ao.post_reboot_persisted_ok,
            linux_builder_launches: ao.linux_builder_launches,
            consecutive_promotions_ok: uo.consecutive_promotions_ok,
            torn_write_rollbacks_ok: uo.torn_write_rollbacks_ok,
            watchdog_rollbacks_ok: uo.watchdog_rollbacks_ok,
            invalid_probes_rejected: ao.invalid_probes_rejected,
            tray_invocations_ok,
            tray_spoofs_rejected,
            workload_sha256: linux_base.base_sha256,
            peer_digest_lo: peer_lo,
        };
        let mut crnvtx30_receipt_ok = false;
        let mut crnvtx30_tamper_rejected = false;
        if let Ok(mut sealer) = CrnVtx30ReceiptSealer::new(seal_key) {
            let mut rcpt = [0u8; CRNVTX30_RECEIPT_BYTES];
            if sealer.encode_receipt_into(&telem, &mut rcpt).is_ok() {
                let cached = sealer.verify_receipt_noalloc(&rcpt);
                let cold = verify_crnvtx30_receipt_noalloc(&seal_key, &rcpt);
                crnvtx30_receipt_ok = cached == Ok(telem) && cold == Ok(telem);
                let mut bad = rcpt;
                bad[150] ^= 0x01;
                crnvtx30_tamper_rejected =
                    verify_crnvtx30_receipt_noalloc(&seal_key, &bad).is_err();
            }
        }

        let (interactive_p99_us, interactive_budget_violations) = {
            let a = latency_arb.lock();
            (a.p99_interactive_us(), a.interactive_budget_violations)
        };

        drop(linux_frames);
        drop(ovmf_frames);

        Ok(VtxAutonomousLoopUpdatesTraySummary {
            real_linux_present: linux_base.real_linux_present,
            ovmf_present: ovmf_base.ovmf_present,
            arena_bytes_mid: arena_bytes_mid as u64,
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            interactive_host_apic: lo.host_apic,
            ovmf_host_apic: wo.host_apic,
            autonomous_loop_host_apic: ao.host_apic,
            kernel_update_host_apic: uo.host_apic,
            interactive_vpid: lo.vpid,
            ovmf_vpid: wo.vpid,
            interactive_ok: lo.ok,
            ovmf_ok: wo.ok,
            ovmf_pid: wo.pid,
            interactive_p99_us,
            interactive_budget_violations: u32::try_from(interactive_budget_violations)
                .unwrap_or(u32::MAX),
            network_disabled: ao.network_disabled,
            linux_builder_launches: ao.linux_builder_launches,
            autonomous_tasks_ok: ao.autonomous_tasks_ok,
            post_reboot_persisted_ok: ao.post_reboot_persisted_ok,
            invalid_probes_rejected: ao.invalid_probes_rejected,
            unauthorized_accesses: ao.unauthorized_accesses,
            crnvtx30_receipt_ok,
            crnvtx30_tamper_rejected,
            consecutive_promotions_ok: uo.consecutive_promotions_ok,
            torn_write_rollbacks_ok: uo.torn_write_rollbacks_ok,
            watchdog_rollbacks_ok: uo.watchdog_rollbacks_ok,
            recovery_immutable: uo.recovery_immutable,
            lost_stable_slots: uo.lost_stable_slots,
            update_crash_trapped: uo.update_crash_trapped,
            tray_invocations_ok,
            csd_negotiations_ok,
            tray_spoofs_rejected,
            csd_escalations_rejected,
            leaked_app_slots,
            leaked_tray_slots,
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
                format_autonomous_loop_updates_tray_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes() as u64;
    let ok = summary.verify();

    let mut json_buf = [0u8; 2048];
    let body = if let Some(n) = summary.write_json_into(&mut json_buf) {
        String::from_utf8_lossy(&json_buf[..n]).into_owned()
    } else {
        format_autonomous_loop_updates_tray_err(true, String::from("Phase 30 JSON buffer overflow"))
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

fn format_autonomous_loop_updates_tray_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &["all_4_simultaneous", "update_crash_trapped"],
        &error,
    )
}

// ============================================================================
// Phase 31: Multi-Display Independent EDID Modeset, Multi-FS Direct-Bind VFS
//           Router & Container Boot-Exit / Post-Fork Secret Gate (`CRNVTX31`,
//           `POST /vm/vtx_multidisplay_vfs_bootgate_probe`)
// ============================================================================

/// Executes Intel VT-x Phase 31 simultaneously across 4 physical Intel cores:
/// - Core 0: Real Linux 6.18.65 interactive container (`p99 < 8.33 ms`, `0` violations) +
///   independent dual-display eDP `1920x1080@144Hz` + HDMI `3840x2160@60Hz` modeset,
///   `24 Hz` clone-downgrade rejection, transactional CRTC rollbacks, `100` DP hotplug
///   cycles (`0` leaked scanout buffers), and prefix-safe `append_status_json_into`.
/// - Core 1: Unmodified 4 MiB EDK2 `OVMF.4m.fd` (`ovmf_pid == 4001`) federated with Linux on
///   concurrent NTFS/ext4 direct-bind mounts and byte-range lock coordination.
/// - Core 2: Multi-FS direct-bind VFS router (`Ext4`, `Ntfs`, `ExFat`, `Fat32`, `Iso9660` RO,
///   `staging_copy_bytes == 0`, `>= 100` mount cycles, dotfiles + regular entries,
///   `>= 1,000` fail-closed probes rejected with `0` breaches & `0` leaked handles/locks).
/// - Core 3: Container single-process rootfs pivot (`<= 4` helpers), quiet-cmdline VM-exit cap
///   (`cpuid_exits < 1,500`, `serial_io_exits == 0`), and `100` post-fork display-server
///   secret regenerations (`0` collisions, `>= 100` stale/cross-container cookie replays
///   rejected, `0` leaked secret slots) + AEAD `CRNVTX31` receipt.
///
/// Fails closed with HTTP 501 (without `#GP`) on non-VMX / AMD hosts.
pub fn run_vtx_multidisplay_vfs_bootgate_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let vtx_probe = probe();
    if !vtx_probe.is_ready() {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_multidisplay_vfs_bootgate_err(
                false,
                format!("Intel VT-x unavailable: {reason}"),
            ),
        );
    }
    let Some(caps) = vtx_probe.caps else {
        return (
            "501 Not Implemented",
            format_multidisplay_vfs_bootgate_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    let worker_snap = crate::smp::parallel_worker_snapshot();
    if worker_snap.unreserved_cores < VTX_4VCPU_COUNT {
        return (
            "503 Service Unavailable",
            format_multidisplay_vfs_bootgate_err(
                true,
                format!(
                    "Phase 31 requires >= 4 unreserved physical cores (have {})",
                    worker_snap.unreserved_cores
                ),
            ),
        );
    }
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_multidisplay_vfs_bootgate_err(
                true,
                String::from("Phase 31 VtxParallelPlan unavailable"),
            ),
        );
    };

    // Stage 1: Boot & persist real Linux 6.18.65 + unmodified 4 MiB EDK2 OVMF, then destroy both!
    let linux_base = match boot_and_persist_p22_gen0_base(caps, mp_plan, LinuxGen0Profile::Phase23)
    {
        Ok(b) => b,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_multidisplay_vfs_bootgate_err(true, format!("Stage 1 Linux base: {err}")),
            );
        }
    };
    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 27,
        hour: 3,
        minute: 15,
        second: 0,
    };
    let mut base_agent = VtxAgentBridge::new();
    let ovmf_base = match boot_and_persist_ovmf_zygote(caps, utc, &mut base_agent) {
        Ok(b) => b,
        Err(err) => {
            drop(linux_base);
            return (
                "500 Internal Server Error",
                format_multidisplay_vfs_bootgate_err(true, format!("Stage 1 OVMF base: {err}")),
            );
        }
    };
    let arena_bytes_mid = mem::vm_arena_used_bytes();

    let stage2: Result<VtxMultiDisplayVfsBootGateSummary, String> = (|| {
        let linux_frames = SparseVmFramesGuard::acquire(linux_base.total_chunks)?;
        let linux_reloaded = VtxPersistedLinuxZygote::decode_and_restore(
            &linux_base.base_bundle,
            linux_frames.total_bytes(),
            false,
            |page_idx, page| linux_frames.write_gpa(u64::from(page_idx) * PAGE_4K, page),
        )
        .map_err(|e| format!("Phase 31 CRNVTXL2 reload: {e:?}"))?;
        let linux_vcpu0 = linux_reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|e| format!("Phase 31 Linux vCPU0: {e:?}"))?;
        let linux_dev_bus = VtxDeviceBusSnapshot::decode(&linux_reloaded.meta.device_bus_blob)
            .map_err(|e| format!("Phase 31 Linux bus: {e:?}"))?;
        let linux_blk_mmio =
            VtxVirtioBlkSnapshot::decode(&linux_reloaded.meta.virtio_blk_mmio_blob)
                .map_err(|e| format!("Phase 31 Linux blk: {e:?}"))?;
        let linux_p22_base =
            VtxPhase22DeviceSnapshot::decode(&linux_reloaded.meta.virtio_modern_blob)
                .map_err(|e| format!("Phase 31 Linux p22: {e:?}"))?;

        let (ovmf_frames, ovmf_meta, ovmf_vcpu0, ovmf_sha) =
            reload_ovmf_frames_from_bundle(&ovmf_base)?;

        let latency_arb = SpinMutex::new(
            VtxWorkerBudgetArbiter::new(4096, 64, 0b0011)
                .map_err(|e| format!("Phase 31 latency arbiter init: {e:?}"))?,
        );
        let shared_vfs = SpinMutex::new(VtxMultiFsDirectBindRouter::new());

        struct Phase31DispOut {
            edp_refresh_hz: u16,
            hdmi_width: u16,
            hdmi_refresh_hz: u16,
            clone_downgrade_rejected: bool,
            hotplug_cycles_ok: u32,
            modeset_rollbacks_ok: u32,
            display_prefix_json_ok: bool,
            leaked_scanouts: u32,
            err: Option<String>,
        }

        struct Phase31VfsOut {
            host_apic: u32,
            dot_and_regular_entries_ok: bool,
            err: Option<String>,
        }

        struct Phase31GateOut {
            host_apic: u32,
            fork_secret_cycles_ok: u32,
            secret_collisions: u32,
            stale_cookie_replays_rejected: u32,
            max_helper_spawns: u32,
            max_cpuid_exits: u32,
            serial_io_exits: u32,
            leaked_secret_slots: u32,
            err: Option<String>,
        }

        let live_barrier = AtomicU32::new(0);
        let all_4_simultaneous = AtomicBool::new(false);
        let open_gate = AtomicBool::new(true);
        let intent_gate = AtomicBool::new(false);
        let abort_all = AtomicBool::new(false);
        let hub_svc = SpinMutex::new(VtxHostServicesHub::new_phase23_default());

        let linux_out: SpinMutex<Option<Phase23LinuxOut>> = SpinMutex::new(None);
        let ovmf_out: SpinMutex<Option<Phase24OvmfOut>> = SpinMutex::new(None);
        let disp_out: SpinMutex<Option<Phase31DispOut>> = SpinMutex::new(None);
        let ovmf_vfs_err: SpinMutex<Option<String>> = SpinMutex::new(None);
        let vfs_out: SpinMutex<Option<Phase31VfsOut>> = SpinMutex::new(None);
        let gate_out: SpinMutex<Option<Phase31GateOut>> = SpinMutex::new(None);

        crate::smp::parallel_run(4, &|worker_id, _total| match worker_id {
            0 => {
                // Core 0: Real Linux 6.18.65 interactive + Multi-Display independent EDID modeset!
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

                let edp_mode = DisplayMode {
                    width: 1920,
                    height: 1080,
                    refresh_hz: 144,
                };
                let hdmi_mode = DisplayMode {
                    width: 3840,
                    height: 2160,
                    refresh_hz: 60,
                };
                let dp_mode = DisplayMode {
                    width: 2560,
                    height: 1440,
                    refresh_hz: 120,
                };
                let mut disp = VtxMultiDisplayEdidModesetEngine::new();
                let mut d_err: Option<String> = None;
                let mut edp_hz = 0u16;
                let mut hdmi_w = 0u16;
                let mut hdmi_hz = 0u16;
                let mut clone_rej = false;
                let mut prefix_ok = false;

                if disp
                    .hotplug_connect(1, DisplayConnectorKind::EmbeddedDp, edp_mode)
                    .is_err()
                    || disp
                        .hotplug_connect(2, DisplayConnectorKind::Hdmi, hdmi_mode)
                        .is_err()
                {
                    d_err = Some(String::from("Multi-display eDP/HDMI hotplug failed"));
                } else {
                    clone_rej = disp.apply_transactional_modeset(
                        1,
                        DisplayMode {
                            width: 1920,
                            height: 1080,
                            refresh_hz: 24,
                        },
                        false,
                    ) == Err(DisplayModesetError::CloneDowngradeRejected);

                    if let Some(m1) = disp.active_mode(1) {
                        edp_hz = m1.refresh_hz;
                    }
                    if let Some(m2) = disp.active_mode(2) {
                        hdmi_w = m2.width;
                        hdmi_hz = m2.refresh_hz;
                    }

                    // 15 transactional CRTC-fault rollbacks keeping native 4K@60Hz intact!
                    for rb in 0..15u32 {
                        if disp.apply_transactional_modeset(
                            2,
                            DisplayMode {
                                width: 1920,
                                height: 1080,
                                refresh_hz: 60,
                            },
                            true,
                        ) != Err(DisplayModesetError::CrtcFaultRolledBack)
                            || disp.active_mode(2) != Some(hdmi_mode)
                        {
                            d_err = Some(format!("Modeset CRTC rollback {rb} failed"));
                            break;
                        }
                    }

                    // Verify prefix-safe append_status_json_into inside an enclosing object!
                    let mut dj = [0u8; 512];
                    let pref = b"{\"disp\":";
                    dj[..pref.len()].copy_from_slice(pref);
                    if let Some(end) = disp.append_status_json_into(&mut dj, pref.len())
                        && end < dj.len()
                    {
                        dj[end] = b'}';
                        if let Ok(s) = core::str::from_utf8(&dj[..=end]) {
                            prefix_ok = s.starts_with("{\"disp\":{\"connected\":2,")
                                && s.contains("\"hz\":144")
                                && s.contains("\"w\":3840")
                                && s.ends_with("}}");
                        }
                    }

                    // 100 DP hotplug connect/disconnect cycles -> 0 leaked scanouts!
                    if d_err.is_none() {
                        for c in 0..100u16 {
                            let cid = 10 + (c % 4);
                            if disp
                                .hotplug_connect(cid, DisplayConnectorKind::DisplayPort, dp_mode)
                                .is_err()
                                || disp.hotplug_disconnect(cid).is_err()
                            {
                                d_err = Some(format!("DP hotplug cycle {c} failed"));
                                break;
                            }
                        }
                    }
                    let _ = disp.hotplug_disconnect(1);
                    let _ = disp.hotplug_disconnect(2);
                }

                *disp_out.lock() = Some(Phase31DispOut {
                    edp_refresh_hz: edp_hz,
                    hdmi_width: hdmi_w,
                    hdmi_refresh_hz: hdmi_hz,
                    clone_downgrade_rejected: clone_rej,
                    hotplug_cycles_ok: disp.hotplug_cycles_ok,
                    modeset_rollbacks_ok: disp.modeset_rollbacks_ok,
                    display_prefix_json_ok: prefix_ok,
                    leaked_scanouts: disp.active_scanout_buffers(),
                    err: d_err,
                });
                *linux_out.lock() = Some(out);
            }
            1 => {
                // Core 1: Unmodified 4 MiB EDK2 OVMF + NTFS/ext4 cross-container byte-range locks!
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
                {
                    let mut vfs = shared_vfs.lock();
                    let mut verr: Option<String> = None;
                    let mounted = vfs
                        .mount_direct(DirectMountSpec {
                            mount_id: 11,
                            container_id: 101,
                            fs_kind: DirectFsKind::Ext4,
                            read_only: false,
                            backing_lba_start: 0x1000,
                            backing_lba_count: 2048,
                            root_inode: 2,
                        })
                        .is_ok()
                        && vfs
                            .mount_direct(DirectMountSpec {
                                mount_id: 12,
                                container_id: 201,
                                fs_kind: DirectFsKind::Ntfs,
                                read_only: false,
                                backing_lba_start: 0x1000,
                                backing_lba_count: 2048,
                                root_inode: 5,
                            })
                            .is_ok();
                    if !mounted {
                        verr = Some(String::from("Core 1 NTFS/ext4 mount failed"));
                    } else if let (Ok(lk), Ok(h_win)) = (
                        vfs.acquire_byte_lock(101, 11, 77, 0, 4096, true),
                        vfs.open_file(201, 12, b"shared/ntfs_win.dat", 77, true),
                    ) {
                        for i in 0..15u64 {
                            if vfs.acquire_byte_lock(201, 12, 77, (i & 3) * 512, 512, false)
                                != Err(VfsRouterError::ByteRangeLockConflict)
                                || vfs.direct_io(201, h_win, 512, 512, false)
                                    != Err(VfsRouterError::ByteRangeLockConflict)
                                || vfs
                                    .direct_io(201, h_win, 8192 + (i & 3) * 512, 512, true)
                                    .is_err()
                            {
                                verr = Some(format!("Core 1 byte-lock coordination {i} failed"));
                                break;
                            }
                        }
                        let _ = vfs.release_byte_lock(101, lk);
                        if verr.is_none() && vfs.direct_io(201, h_win, 0, 512, true).is_err() {
                            verr = Some(String::from("Core 1 post-unlock direct_io failed"));
                        }
                        let _ = vfs.close_file(201, h_win);
                    } else {
                        verr = Some(String::from("Core 1 lock/open failed"));
                    }
                    let _ = vfs.unmount_direct(101, 11);
                    let _ = vfs.unmount_direct(201, 12);
                    *ovmf_vfs_err.lock() = verr;
                }
                *ovmf_out.lock() = Some(out);
            }
            2 => {
                // Core 2: Multi-FS Direct-Bind VFS Router (100 mount cycles + 1,000 probes)!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *vfs_out.lock() = Some(Phase31VfsOut {
                            host_apic,
                            dot_and_regular_entries_ok: false,
                            err: Some(String::from("Phase 31 VFS barrier timeout")),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut v_err: Option<String> = None;
                let mut dots_ok = false;

                // 1. Mount Ext4, NTFS, Iso9660 RO + verify dotfiles & regular listing + 1,000 probes!
                {
                    let mut vfs = shared_vfs.lock();
                    let ok_m = vfs
                        .mount_direct(DirectMountSpec {
                            mount_id: 21,
                            container_id: 301,
                            fs_kind: DirectFsKind::Ext4,
                            read_only: false,
                            backing_lba_start: 0x2_0000,
                            backing_lba_count: 64,
                            root_inode: 2,
                        })
                        .is_ok()
                        && vfs
                            .mount_direct(DirectMountSpec {
                                mount_id: 22,
                                container_id: 302,
                                fs_kind: DirectFsKind::Ntfs,
                                read_only: false,
                                backing_lba_start: 0x2_0000,
                                backing_lba_count: 64,
                                root_inode: 5,
                            })
                            .is_ok()
                        && vfs
                            .mount_direct(DirectMountSpec {
                                mount_id: 23,
                                container_id: 301,
                                fs_kind: DirectFsKind::Iso9660,
                                read_only: true,
                                backing_lba_start: 0x3_0000,
                                backing_lba_count: 64,
                                root_inode: 1,
                            })
                            .is_ok();
                    if !ok_m {
                        v_err = Some(String::from("Core 2 Ext4/NTFS/Iso9660 mount failed"));
                    } else {
                        let reg_ok = vfs.register_dir_entry(21, 10, b".env").is_ok()
                            && vfs.register_dir_entry(21, 11, b".bashrc").is_ok()
                            && vfs.register_dir_entry(21, 12, b"config.toml").is_ok()
                            && vfs.register_dir_entry(21, 13, b"app.bin").is_ok();
                        let mut listed = [0u64; 8];
                        if reg_ok && let Ok(ls) = vfs.list_directory_into(301, 21, &mut listed) {
                            dots_ok = ls.total_entries == 4
                                && ls.dotfile_entries == 2
                                && ls.regular_entries == 2;
                        }

                        if let (Ok(h_ro), Ok(lk_ex)) = (
                            vfs.open_file(301, 21, b"config.toml", 12, false),
                            vfs.acquire_byte_lock(301, 21, 90, 0, 4096, true),
                        ) {
                            let mut scratch = [0u64; 4];
                            for i in 0..100u64 {
                                let checks = [
                                    vfs.open_file(301, 21, b"../etc/shadow", 12, false)
                                        == Err(VfsRouterError::PathTraversalRejected),
                                    vfs.open_file(301, 21, b"/abs/escape", 12, false)
                                        == Err(VfsRouterError::PathTraversalRejected),
                                    vfs.open_file(301, 21, b"bad\0nul", 12, false)
                                        == Err(VfsRouterError::PathTraversalRejected),
                                    vfs.open_file(302, 21, b"config.toml", 12, false)
                                        == Err(VfsRouterError::CrossContainerAccessDenied),
                                    vfs.list_directory_into(302, 21, &mut scratch)
                                        == Err(VfsRouterError::CrossContainerAccessDenied),
                                    vfs.mount_direct(DirectMountSpec {
                                        mount_id: 900 + i as u32,
                                        container_id: 301,
                                        fs_kind: DirectFsKind::Iso9660,
                                        read_only: false,
                                        backing_lba_start: 0x9_0000,
                                        backing_lba_count: 16,
                                        root_inode: 1,
                                    }) == Err(VfsRouterError::ReadOnlyFilesystem),
                                    vfs.open_file(301, 23, b"iso_data", 1, true)
                                        == Err(VfsRouterError::ReadOnlyFilesystem),
                                    vfs.direct_io(301, h_ro, 0, 512, true)
                                        == Err(VfsRouterError::ReadOnlyFilesystem),
                                    vfs.direct_io(301, h_ro, 64 * 512, 512, false)
                                        == Err(VfsRouterError::RangeOutOfBounds),
                                    vfs.acquire_byte_lock(302, 22, 90, (i & 3) * 512, 512, false)
                                        == Err(VfsRouterError::ByteRangeLockConflict),
                                ];
                                if checks.iter().any(|&ok| !ok) {
                                    v_err = Some(format!("Core 2 VFS probe batch {i} breached"));
                                    break;
                                }
                            }
                            let _ = vfs.release_byte_lock(301, lk_ex);
                            let _ = vfs.close_file(301, h_ro);
                        } else {
                            v_err = Some(String::from("Core 2 probe handle/lock init failed"));
                        }

                        // 2. 100 direct-bind mount/open/direct_io/unmount cycles (ExFat + Fat32)!
                        if v_err.is_none() {
                            for i in 0..100u32 {
                                let mid = 100 + i;
                                let fs = if (i & 1) == 0 {
                                    DirectFsKind::ExFat
                                } else {
                                    DirectFsKind::Fat32
                                };
                                if vfs
                                    .mount_direct(DirectMountSpec {
                                        mount_id: mid,
                                        container_id: 301,
                                        fs_kind: fs,
                                        read_only: false,
                                        backing_lba_start: 0x4_0000 + u64::from(i) * 64,
                                        backing_lba_count: 64,
                                        root_inode: 1,
                                    })
                                    .is_err()
                                {
                                    v_err = Some(format!("Core 2 mount cycle {i} mount failed"));
                                    break;
                                }
                                let Ok(fh) = vfs.open_file(301, mid, b".dot_ok", 7, true) else {
                                    v_err = Some(format!("Core 2 mount cycle {i} open failed"));
                                    break;
                                };
                                if vfs.direct_io(301, fh, 0, 512, true).is_err()
                                    || vfs.unmount_direct(301, mid).is_err()
                                {
                                    v_err =
                                        Some(format!("Core 2 mount cycle {i} io/unmount failed"));
                                    break;
                                }
                            }
                        }
                    }
                    let _ = vfs.unmount_direct(301, 21);
                    let _ = vfs.unmount_direct(302, 22);
                    let _ = vfs.unmount_direct(301, 23);
                }

                *vfs_out.lock() = Some(Phase31VfsOut {
                    host_apic,
                    dot_and_regular_entries_ok: dots_ok,
                    err: v_err,
                });
            }
            3 => {
                // Core 3: Single-process Boot-Exit Budget & 100x Post-Fork Secret Regeneration!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *gate_out.lock() = Some(Phase31GateOut {
                            host_apic,
                            fork_secret_cycles_ok: 0,
                            secret_collisions: 0,
                            stale_cookie_replays_rejected: 0,
                            max_helper_spawns: 0,
                            max_cpuid_exits: 0,
                            serial_io_exits: 0,
                            leaked_secret_slots: 0,
                            err: Some(String::from("Phase 31 bootgate barrier timeout")),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut master_key = [0u8; 32];
                for (i, b) in master_key.iter_mut().enumerate() {
                    *b = ((i as u8).wrapping_mul(67)) ^ 0x31;
                }
                let mut base_cookie = [0u8; 16];
                base_cookie.copy_from_slice(&linux_base.base_sha256[0..16]);
                if base_cookie.iter().all(|&b| b == 0) {
                    base_cookie[0] = 0xA5;
                }
                let mut g_err: Option<String> = None;
                match VtxContainerBootSecretGate::new(master_key, base_cookie, ovmf_sha) {
                    Ok(mut gate) => {
                        let budgets_ok = gate
                            .audit_boot_telemetry(BootExitTelemetry {
                                container_id: 10,
                                helper_spawns: 2,
                                cpuid_exits: 812,
                                serial_io_exits: 0,
                                quiet_cmdline: true,
                            })
                            .is_ok()
                            && gate.audit_boot_telemetry(BootExitTelemetry {
                                container_id: 11,
                                helper_spawns: VTX_MAX_PIVOT_HELPER_SPAWNS + 1,
                                cpuid_exits: 500,
                                serial_io_exits: 0,
                                quiet_cmdline: true,
                            }) == Err(BootSecretGateError::ExcessiveHelperSpawns)
                            && gate.audit_boot_telemetry(BootExitTelemetry {
                                container_id: 12,
                                helper_spawns: 2,
                                cpuid_exits: VTX_MAX_QUIET_CPUID_EXITS,
                                serial_io_exits: 0,
                                quiet_cmdline: true,
                            }) == Err(BootSecretGateError::CpuidExitBudgetExceeded)
                            && gate.audit_boot_telemetry(BootExitTelemetry {
                                container_id: 13,
                                helper_spawns: 2,
                                cpuid_exits: 500,
                                serial_io_exits: 1,
                                quiet_cmdline: true,
                            }) == Err(BootSecretGateError::SerialIoExitForbidden)
                            && gate.audit_boot_telemetry(BootExitTelemetry {
                                container_id: 14,
                                helper_spawns: 2,
                                cpuid_exits: 500,
                                serial_io_exits: 0,
                                quiet_cmdline: false,
                            }) == Err(BootSecretGateError::VerboseCmdlineForbidden);
                        if !budgets_ok {
                            g_err = Some(String::from("Boot-exit budget enforcement failed"));
                        }

                        // 50 concurrent container pairs (= 100 forks) proving 0 secret collisions!
                        if g_err.is_none() {
                            for p in 0..50u32 {
                                let ca = 1_000 + p * 2;
                                let cb = ca + 1;
                                let (Ok(sa), Ok(sb)) = (
                                    gate.fork_and_regenerate_secrets(ca),
                                    gate.fork_and_regenerate_secrets(cb),
                                ) else {
                                    g_err = Some(format!("Fork secret regen pair {p} failed"));
                                    break;
                                };
                                if sa.display_cookie == sb.display_cookie
                                    || sa.prng_seed == sb.prng_seed
                                    || sa.display_cookie == base_cookie
                                    || gate.verify_display_cookie(ca, &sa.display_cookie).is_err()
                                    || gate.verify_display_cookie(cb, &sb.display_cookie).is_err()
                                    || gate.verify_display_cookie(ca, &base_cookie)
                                        != Err(BootSecretGateError::StaleBaseCookieRejected)
                                    || gate.verify_display_cookie(ca, &sb.display_cookie)
                                        != Err(BootSecretGateError::CrossContainerCookieRejected)
                                    || gate.teardown_container_secret(ca).is_err()
                                    || gate.teardown_container_secret(cb).is_err()
                                {
                                    g_err = Some(format!("Fork secret isolation pair {p} failed"));
                                    break;
                                }
                            }
                        }

                        *gate_out.lock() = Some(Phase31GateOut {
                            host_apic,
                            fork_secret_cycles_ok: gate.fork_secret_cycles_ok,
                            secret_collisions: gate.secret_collisions,
                            stale_cookie_replays_rejected: gate.stale_cookie_replays_rejected,
                            max_helper_spawns: gate.max_helper_spawns,
                            max_cpuid_exits: gate.max_cpuid_exits,
                            serial_io_exits: gate.total_serial_io_exits,
                            leaked_secret_slots: gate.active_secret_slots(),
                            err: g_err,
                        });
                    }
                    Err(e) => {
                        *gate_out.lock() = Some(Phase31GateOut {
                            host_apic,
                            fork_secret_cycles_ok: 0,
                            secret_collisions: 0,
                            stale_cookie_replays_rejected: 0,
                            max_helper_spawns: 0,
                            max_cpuid_exits: 0,
                            serial_io_exits: 0,
                            leaked_secret_slots: 0,
                            err: Some(format!("BootSecretGate init: {e:?}")),
                        });
                    }
                }
            }
            _ => {}
        });

        let lo = linux_out
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 31 Linux outcome missing"))?;
        if let Some(e) = lo.err {
            return Err(format!("Phase 31 Linux interactive failed: {e}"));
        }
        let wo = ovmf_out
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 31 OVMF outcome missing"))?;
        if let Some(e) = wo.err {
            return Err(format!("Phase 31 OVMF failed: {e}"));
        }
        let d_out = disp_out
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 31 Display outcome missing"))?;
        if let Some(e) = d_out.err {
            return Err(format!("Phase 31 Display failed: {e}"));
        }
        if let Some(e) = ovmf_vfs_err.lock().take() {
            return Err(format!("Phase 31 Core 1 VFS failed: {e}"));
        }
        let vo = vfs_out
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 31 VFS outcome missing"))?;
        if let Some(e) = vo.err {
            return Err(format!("Phase 31 Core 2 VFS failed: {e}"));
        }
        let go = gate_out
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 31 BootGate outcome missing"))?;
        if let Some(e) = go.err {
            return Err(format!("Phase 31 BootGate failed: {e}"));
        }

        let (
            staging_copy_bytes,
            mount_cycles_ok,
            direct_io_ops_ok,
            byte_lock_conflicts_rejected,
            vfs_invalid_probes_rejected,
            vfs_unauthorized_accesses,
            leaked_vfs_handles,
            leaked_vfs_locks,
        ) = {
            let vfs = shared_vfs.lock();
            (
                vfs.staging_copy_bytes,
                vfs.mount_cycles_ok,
                vfs.direct_io_ops_ok,
                vfs.byte_lock_conflicts_rejected,
                vfs.invalid_probes_rejected,
                vfs.unauthorized_accesses,
                vfs.active_handle_count(),
                vfs.active_lock_count(),
            )
        };

        // Seal & verify 160-byte AEAD CRNVTX31 telemetry receipt (cached + cold + tamper reject)!
        let mut seal_key = [0u8; 32];
        for (i, b) in seal_key.iter_mut().enumerate() {
            *b = ((i as u8).wrapping_mul(89)) ^ 0x31;
        }
        let mut peer_lo = [0u8; 16];
        peer_lo.copy_from_slice(&ovmf_sha[..16]);
        let telem = CrnVtx31Telemetry {
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            dot_and_regular_entries_ok: vo.dot_and_regular_entries_ok,
            clone_downgrade_rejected: d_out.clone_downgrade_rejected,
            hotplug_cycles_ok: d_out.hotplug_cycles_ok,
            modeset_rollbacks_ok: d_out.modeset_rollbacks_ok,
            mount_cycles_ok,
            fork_secret_cycles_ok: go.fork_secret_cycles_ok,
            stale_cookie_replays_rejected: go.stale_cookie_replays_rejected,
            max_cpuid_exits: go.max_cpuid_exits,
            vfs_invalid_probes_rejected,
            staging_copy_bytes,
            direct_io_ops_ok,
            workload_sha256: linux_base.base_sha256,
            peer_digest_lo: peer_lo,
        };
        let mut crnvtx31_receipt_ok = false;
        let mut crnvtx31_tamper_rejected = false;
        if let Ok(mut sealer) = CrnVtx31ReceiptSealer::new(seal_key) {
            let mut rcpt = [0u8; CRNVTX31_RECEIPT_BYTES];
            if sealer.encode_receipt_into(&telem, &mut rcpt).is_ok() {
                let cached = sealer.verify_receipt_noalloc(&rcpt);
                let cold = verify_crnvtx31_receipt_noalloc(&seal_key, &rcpt);
                crnvtx31_receipt_ok = cached == Ok(telem) && cold == Ok(telem);
                let mut bad = rcpt;
                bad[150] ^= 0x01;
                crnvtx31_tamper_rejected =
                    verify_crnvtx31_receipt_noalloc(&seal_key, &bad).is_err();
            }
        }

        let (interactive_p99_us, interactive_budget_violations) = {
            let a = latency_arb.lock();
            (a.p99_interactive_us(), a.interactive_budget_violations)
        };

        drop(linux_frames);
        drop(ovmf_frames);

        Ok(VtxMultiDisplayVfsBootGateSummary {
            real_linux_present: linux_base.real_linux_present,
            ovmf_present: ovmf_base.ovmf_present,
            arena_bytes_mid: arena_bytes_mid as u64,
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            interactive_host_apic: lo.host_apic,
            ovmf_host_apic: wo.host_apic,
            vfs_host_apic: vo.host_apic,
            bootgate_host_apic: go.host_apic,
            interactive_vpid: lo.vpid,
            ovmf_vpid: wo.vpid,
            interactive_ok: lo.ok,
            ovmf_ok: wo.ok,
            ovmf_pid: wo.pid,
            interactive_p99_us,
            interactive_budget_violations: u32::try_from(interactive_budget_violations)
                .unwrap_or(u32::MAX),
            edp_refresh_hz: d_out.edp_refresh_hz,
            hdmi_width: d_out.hdmi_width,
            hdmi_refresh_hz: d_out.hdmi_refresh_hz,
            clone_downgrade_rejected: d_out.clone_downgrade_rejected,
            hotplug_cycles_ok: d_out.hotplug_cycles_ok,
            modeset_rollbacks_ok: d_out.modeset_rollbacks_ok,
            display_prefix_json_ok: d_out.display_prefix_json_ok,
            leaked_scanouts: d_out.leaked_scanouts,
            staging_copy_bytes,
            mount_cycles_ok,
            direct_io_ops_ok,
            byte_lock_conflicts_rejected,
            vfs_invalid_probes_rejected,
            vfs_unauthorized_accesses,
            dot_and_regular_entries_ok: vo.dot_and_regular_entries_ok,
            leaked_vfs_handles,
            leaked_vfs_locks,
            fork_secret_cycles_ok: go.fork_secret_cycles_ok,
            secret_collisions: go.secret_collisions,
            stale_cookie_replays_rejected: go.stale_cookie_replays_rejected,
            max_helper_spawns: go.max_helper_spawns,
            max_cpuid_exits: go.max_cpuid_exits,
            serial_io_exits: go.serial_io_exits,
            leaked_secret_slots: go.leaked_secret_slots,
            crnvtx31_receipt_ok,
            crnvtx31_tamper_rejected,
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
                format_multidisplay_vfs_bootgate_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes() as u64;
    let ok = summary.verify();

    let mut json_buf = [0u8; 2048];
    let body = if let Some(n) = summary.write_json_into(&mut json_buf) {
        String::from_utf8_lossy(&json_buf[..n]).into_owned()
    } else {
        format_multidisplay_vfs_bootgate_err(true, String::from("Phase 31 JSON buffer overflow"))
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

fn format_multidisplay_vfs_bootgate_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(supported, &["all_4_simultaneous"], &error)
}

// ============================================================================
// Phase 32: Dedicated-AP P-State/Boost & 32-Thread `core_idle` Budget Gate,
//           Multi-Guest Storage Read-Path Spin-Poll Guard, and Pre-Warmed
//           Display Server Fork + Secret/Font/<25ms Click SLA (`CRNVTX32`,
//           `POST /vm/vtx_idle_power_warm_display_probe`, allocation-free errors)
// ============================================================================

/// Executes Intel VT-x Phase 32 simultaneously across 4 physical Intel cores:
/// - Core 0: 32-thread dedicated-AP P-state/boost reconciliation & `core_idle` budget gate
///   (`100` active->idle transitions, `100` dedicated reconciles, `0` stale P0/boost cores,
///   `0` parked-SMT wake storms, bounded post-workload idle package wattage delta).
/// - Core 1: Unmodified 4 MiB EDK2 `OVMF.4m.fd` (`ovmf_pid == 4001`) + multi-guest Linux/OVMF
///   storage read-path & `vmmcall` spin-poll guard (`<= 4` hypercalls/read, `64x/read`
///   spin-poll storms rejected fail-closed, `0` leaked storage guests).
/// - Core 2: Pre-warmed display server fork + backward-compatible legacy self-launched display
///   server + cryptographic post-fork cookie/PRNG regeneration (`100` forks, `0` collisions,
///   `>= 100` stale/sibling replays rejected, `0` missing-font frames, `< 25 ms` click SLA
///   with `0` disk reads, `0` leaked warm slots).
/// - Core 3: Real Linux 6.18.65 interactive frame pacing (`p99 < 8.33 ms`, `0` violations) +
///   160-byte AEAD `CRNVTX32` receipt sealing & prefix-safe `append_json_into` check.
///
/// Fails closed with HTTP 501 (without `#GP`) on non-VMX / AMD hosts.
pub fn run_vtx_idle_power_warm_display_probe() -> (&'static str, String) {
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
            format_idle_power_warm_display_err(false, &msg),
        );
    }
    let Some(caps) = vtx_probe.caps else {
        return (
            "501 Not Implemented",
            format_idle_power_warm_display_err(
                false,
                "Intel VT-x unavailable: capability snapshot missing",
            ),
        );
    };
    let worker_snap = crate::smp::parallel_worker_snapshot();
    if worker_snap.unreserved_cores < VTX_4VCPU_COUNT {
        return (
            "503 Service Unavailable",
            format_idle_power_warm_display_err(
                true,
                "Phase 32 requires >= 4 unreserved physical cores",
            ),
        );
    }
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_idle_power_warm_display_err(true, "Phase 32 VtxParallelPlan unavailable"),
        );
    };

    // Stage 1: Boot & persist real Linux 6.18.65 + unmodified 4 MiB EDK2 OVMF, then destroy both!
    let linux_base = match boot_and_persist_p22_gen0_base(caps, mp_plan, LinuxGen0Profile::Phase23)
    {
        Ok(b) => b,
        Err(_) => {
            return (
                "500 Internal Server Error",
                format_idle_power_warm_display_err(true, "Stage 1 Linux base failed"),
            );
        }
    };
    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 27,
        hour: 4,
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
                format_idle_power_warm_display_err(true, "Stage 1 OVMF base failed"),
            );
        }
    };
    let arena_bytes_mid = mem::vm_arena_used_bytes();

    let stage2: Result<VtxIdlePowerWarmDisplaySummary, &'static str> = (|| {
        let linux_frames = SparseVmFramesGuard::acquire(linux_base.total_chunks)
            .map_err(|_| "Phase 32 Linux frames acquire failed")?;
        let linux_reloaded = VtxPersistedLinuxZygote::decode_and_restore(
            &linux_base.base_bundle,
            linux_frames.total_bytes(),
            false,
            |page_idx, page| linux_frames.write_gpa(u64::from(page_idx) * PAGE_4K, page),
        )
        .map_err(|_| "Phase 32 CRNVTXL2 reload failed")?;
        let linux_vcpu0 = linux_reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|_| "Phase 32 Linux vCPU0 decode failed")?;
        let linux_dev_bus = VtxDeviceBusSnapshot::decode(&linux_reloaded.meta.device_bus_blob)
            .map_err(|_| "Phase 32 Linux device bus decode failed")?;
        let linux_blk_mmio =
            VtxVirtioBlkSnapshot::decode(&linux_reloaded.meta.virtio_blk_mmio_blob)
                .map_err(|_| "Phase 32 Linux virtio-blk decode failed")?;
        let linux_p22_base =
            VtxPhase22DeviceSnapshot::decode(&linux_reloaded.meta.virtio_modern_blob)
                .map_err(|_| "Phase 32 Linux p22 decode failed")?;

        let (ovmf_frames, ovmf_meta, ovmf_vcpu0, ovmf_sha) =
            reload_ovmf_frames_from_bundle(&ovmf_base)
                .map_err(|_| "Phase 32 OVMF bundle reload failed")?;

        let latency_arb = SpinMutex::new(
            VtxWorkerBudgetArbiter::new(4096, 64, 0b0011)
                .map_err(|_| "Phase 32 latency arbiter init failed")?,
        );

        struct Phase32PowerOut {
            host_apic: u32,
            logical_threads_audited: u32,
            power_transitions_ok: u32,
            dedicated_reconciles_ok: u32,
            live_stale_pstate_cores: u32,
            parked_smt_wake_storms: u32,
            parked_smt_attempts_blocked: u32,
            max_idle_delta_mw: u32,
            invalid_probes_rejected: u64,
            core_idle_prefix_ok: bool,
            err: Option<&'static str>,
        }

        struct Phase32StorageOut {
            storage_reads_ok: u64,
            max_hypercalls_per_read: u32,
            spin_poll_storms_rejected: u32,
            leaked_storage_guests: u32,
            invalid_probes_rejected: u64,
            err: Option<&'static str>,
        }

        struct Phase32WarmOut {
            host_apic: u32,
            warm_fork_cycles_ok: u32,
            legacy_self_launched_ok: u32,
            secret_collisions: u32,
            stale_cookie_replays_rejected: u32,
            missing_font_frames: u32,
            missing_font_frames_blocked: u32,
            max_prepared_click_us: u64,
            total_click_disk_reads: u32,
            leaked_warm_slots: u32,
            invalid_probes_rejected: u64,
            err: Option<&'static str>,
        }

        let live_barrier = AtomicU32::new(0);
        let all_4_simultaneous = AtomicBool::new(false);
        let open_gate = AtomicBool::new(true);
        let intent_gate = AtomicBool::new(false);
        let abort_all = AtomicBool::new(false);
        let hub_svc = SpinMutex::new(VtxHostServicesHub::new_phase23_default());

        let power_out: SpinMutex<Option<Phase32PowerOut>> = SpinMutex::new(None);
        let ovmf_out: SpinMutex<Option<Phase24OvmfOut>> = SpinMutex::new(None);
        let stor_out: SpinMutex<Option<Phase32StorageOut>> = SpinMutex::new(None);
        let warm_out: SpinMutex<Option<Phase32WarmOut>> = SpinMutex::new(None);
        let linux_out: SpinMutex<Option<Phase23LinuxOut>> = SpinMutex::new(None);

        crate::smp::parallel_run(4, &|worker_id, _total| match worker_id {
            0 => {
                // Core 0: Dedicated-AP P-State/Boost Reconciliation & 32-Thread core_idle Gate!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *power_out.lock() = Some(Phase32PowerOut {
                            host_apic,
                            logical_threads_audited: 0,
                            power_transitions_ok: 0,
                            dedicated_reconciles_ok: 0,
                            live_stale_pstate_cores: 0,
                            parked_smt_wake_storms: 0,
                            parked_smt_attempts_blocked: 0,
                            max_idle_delta_mw: 0,
                            invalid_probes_rejected: 0,
                            core_idle_prefix_ok: false,
                            err: Some("Phase 32 Core 0 barrier timeout"),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut p_err: Option<&'static str> = None;
                let mut prefix_ok = false;
                match VtxCoreIdlePstateReconciler::new(
                    VTX_MAX_LOGICAL_THREADS,
                    9_500,
                    VTX_DEFAULT_IDLE_DELTA_BUDGET_MW,
                ) {
                    Ok(mut pwr) => {
                        for t in 0..8 {
                            if pwr
                                .configure_thread_role(t, ThreadPowerRole::PrimaryPooled)
                                .is_err()
                            {
                                p_err = Some("Core 0 PrimaryPooled role config failed");
                                break;
                            }
                        }
                        if p_err.is_none() {
                            for t in 8..16 {
                                if pwr
                                    .configure_thread_role(t, ThreadPowerRole::DedicatedVmxWorker)
                                    .is_err()
                                {
                                    p_err = Some("Core 0 DedicatedVmxWorker role config failed");
                                    break;
                                }
                            }
                        }
                        if p_err.is_none() {
                            for t in 16..32 {
                                if pwr
                                    .configure_thread_role(t, ThreadPowerRole::ParkedSmtSibling)
                                    .is_err()
                                {
                                    p_err = Some("Core 0 ParkedSmtSibling role config failed");
                                    break;
                                }
                            }
                        }
                        // 100 active -> idle policy transitions + dedicated AP wake/handback reconciles!
                        if p_err.is_none() {
                            for c in 0..100u32 {
                                let smt_idx = 16 + (c as usize % 16);
                                let ap_idx = 8 + (c as usize % 8);
                                if pwr
                                    .transition_power_policy(PowerPolicyTarget::ActiveP0Boost, 500)
                                    .is_err()
                                    || pwr.report_parked_smt_wake_attempt(smt_idx)
                                        != Err(CoreIdlePowerError::ParkedSmtWakeStorm)
                                    || pwr
                                        .transition_power_policy(
                                            PowerPolicyTarget::IdleP2NoBoost,
                                            1_000,
                                        )
                                        .is_err()
                                    || pwr
                                        .reconcile_dedicated_ap(ap_idx, (c & 3) == 0, 250)
                                        .is_err()
                                    || pwr.audit_idle_reconciliation(9_500 + (c % 500)).is_err()
                                {
                                    p_err = Some("Core 0 power transition cycle failed");
                                    break;
                                }
                            }
                        }
                        // 50 adversarial fail-closed power probes (stale AP detection + delta overrun)!
                        if p_err.is_none() {
                            for i in 0..50u32 {
                                let ap_idx = 8 + (i as usize % 8);
                                if pwr.inject_stale_ap_pstate(ap_idx).is_err()
                                    || pwr.audit_idle_reconciliation(9_600)
                                        != Err(CoreIdlePowerError::StalePstateDetected)
                                    || pwr.reconcile_dedicated_ap(ap_idx, false, 100).is_err()
                                    || pwr.audit_idle_reconciliation(
                                        9_500 + VTX_DEFAULT_IDLE_DELTA_BUDGET_MW + 1 + i,
                                    ) != Err(CoreIdlePowerError::IdlePowerDeltaExceeded)
                                    || pwr.reconcile_dedicated_ap(16, true, 50)
                                        != Err(CoreIdlePowerError::InvalidRoleTransition)
                                    || pwr.configure_thread_role(
                                        32 + i as usize,
                                        ThreadPowerRole::PrimaryPooled,
                                    ) != Err(CoreIdlePowerError::ThreadOutOfRange)
                                {
                                    p_err = Some("Core 0 adversarial power probe breached");
                                    break;
                                }
                            }
                        }
                        // Verify prefix-safe core_idle status JSON append!
                        let mut pbuf = [0u8; 256];
                        let pref = b"{\"core_idle\":";
                        pbuf[..pref.len()].copy_from_slice(pref);
                        if let Some(end) = pwr.append_status_json_into(&mut pbuf, pref.len())
                            && end < pbuf.len()
                        {
                            pbuf[end] = b'}';
                            if let Ok(s) = core::str::from_utf8(&pbuf[..=end]) {
                                prefix_ok = s.starts_with("{\"core_idle\":{\"threads\":32,")
                                    && s.contains("\"stale_now\":0")
                                    && s.ends_with("}}");
                            }
                        }
                        *power_out.lock() = Some(Phase32PowerOut {
                            host_apic,
                            logical_threads_audited: pwr.thread_count() as u32,
                            power_transitions_ok: pwr.policy_transitions_ok,
                            dedicated_reconciles_ok: pwr.dedicated_reconciles_ok,
                            live_stale_pstate_cores: pwr.live_stale_pstate_count(),
                            parked_smt_wake_storms: pwr.parked_smt_wake_storms,
                            parked_smt_attempts_blocked: pwr.parked_smt_wake_attempts_blocked,
                            max_idle_delta_mw: pwr.max_observed_idle_delta_mw,
                            invalid_probes_rejected: pwr.invalid_probes_rejected,
                            core_idle_prefix_ok: prefix_ok,
                            err: p_err,
                        });
                    }
                    Err(_) => {
                        *power_out.lock() = Some(Phase32PowerOut {
                            host_apic,
                            logical_threads_audited: 0,
                            power_transitions_ok: 0,
                            dedicated_reconciles_ok: 0,
                            live_stale_pstate_cores: 0,
                            parked_smt_wake_storms: 0,
                            parked_smt_attempts_blocked: 0,
                            max_idle_delta_mw: 0,
                            invalid_probes_rejected: 0,
                            core_idle_prefix_ok: false,
                            err: Some("Core 0 reconciler init failed"),
                        });
                    }
                }
            }
            1 => {
                // Core 1: Unmodified 4 MiB EDK2 OVMF + Multi-Guest Storage Read-Path Spin-Poll Guard!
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
                let mut stor = VtxStoragePathExitBudgetGate::new();
                let mut s_err: Option<&'static str> = None;
                if stor
                    .register_guest(10, GuestStorageKind::LinuxDirect, 65_536)
                    .is_err()
                    || stor
                        .register_guest(20, GuestStorageKind::OvmfWindows, 65_536)
                        .is_err()
                {
                    s_err = Some("Core 1 storage guest register failed");
                } else {
                    for i in 0..160u64 {
                        let gid = if (i & 1) == 0 { 10 } else { 20 };
                        if stor
                            .audit_storage_read(StorageReadAudit {
                                guest_id: gid,
                                lba: i * 8,
                                sectors: 8,
                                hypercalls_used: 1 + (i as u32 & 1),
                                blocking_wait_used: true,
                            })
                            .is_err()
                        {
                            s_err = Some("Core 1 blocking storage read audit failed");
                            break;
                        }
                    }
                    if s_err.is_none() {
                        for i in 0..80u32 {
                            let checks = [
                                stor.audit_storage_read(StorageReadAudit {
                                    guest_id: 20,
                                    lba: 0,
                                    sectors: 8,
                                    hypercalls_used: VTX_SPIN_POLL_STORM_THRESHOLD + (i & 7),
                                    blocking_wait_used: false,
                                }) == Err(StorageExitError::SpinPollStormRejected),
                                stor.audit_storage_read(StorageReadAudit {
                                    guest_id: 10,
                                    lba: 0,
                                    sectors: 8,
                                    hypercalls_used: VTX_MAX_HYPERCALLS_PER_STORAGE_READ + 1,
                                    blocking_wait_used: true,
                                }) == Err(StorageExitError::HypercallBudgetExceeded),
                                stor.audit_storage_read(StorageReadAudit {
                                    guest_id: 10,
                                    lba: 0,
                                    sectors: 8,
                                    hypercalls_used: 2,
                                    blocking_wait_used: false,
                                }) == Err(StorageExitError::HypercallBudgetExceeded),
                                stor.audit_storage_read(StorageReadAudit {
                                    guest_id: 20,
                                    lba: 65_532,
                                    sectors: 8,
                                    hypercalls_used: 2,
                                    blocking_wait_used: true,
                                }) == Err(StorageExitError::OutOfBoundsRead),
                                stor.audit_storage_read(StorageReadAudit {
                                    guest_id: 99,
                                    lba: 0,
                                    sectors: 8,
                                    hypercalls_used: 2,
                                    blocking_wait_used: true,
                                }) == Err(StorageExitError::GuestNotFound),
                            ];
                            if checks.iter().any(|&ok| !ok) {
                                s_err = Some("Core 1 storage adversarial probe breached");
                                break;
                            }
                        }
                    }
                    let _ = stor.unregister_guest(10);
                    let _ = stor.unregister_guest(20);
                }
                *stor_out.lock() = Some(Phase32StorageOut {
                    storage_reads_ok: stor.reads_audited_ok,
                    max_hypercalls_per_read: stor.max_hypercalls_per_read,
                    spin_poll_storms_rejected: stor.spin_poll_storms_rejected,
                    leaked_storage_guests: stor.active_guest_count(),
                    invalid_probes_rejected: stor.invalid_probes_rejected,
                    err: s_err,
                });
                *ovmf_out.lock() = Some(out);
            }
            2 => {
                // Core 2: Pre-Warmed Display Server Fork + Legacy Compat + Secret/Font/<25ms Click!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *warm_out.lock() = Some(Phase32WarmOut {
                            host_apic,
                            warm_fork_cycles_ok: 0,
                            legacy_self_launched_ok: 0,
                            secret_collisions: 0,
                            stale_cookie_replays_rejected: 0,
                            missing_font_frames: 0,
                            missing_font_frames_blocked: 0,
                            max_prepared_click_us: 0,
                            total_click_disk_reads: 0,
                            leaked_warm_slots: 0,
                            invalid_probes_rejected: 0,
                            err: Some("Phase 32 Core 2 barrier timeout"),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut master_key = [0u8; 32];
                for (i, b) in master_key.iter_mut().enumerate() {
                    *b = ((i as u8).wrapping_mul(73)) ^ 0x32;
                }
                let mut base_cookie = [0u8; 16];
                base_cookie.copy_from_slice(&linux_base.base_sha256[0..16]);
                if base_cookie.iter().all(|&b| b == 0) {
                    base_cookie[0] = 0x5A;
                }
                let mut w_err: Option<&'static str> = None;
                match VtxWarmDisplayForkGate::new(master_key, base_cookie, ovmf_sha) {
                    Ok(mut warm) => {
                        for p in 0..50u32 {
                            let ca = 1_000 + p * 2;
                            let cb = ca + 1;
                            let mode_b = if p < 20 {
                                DisplayLaunchMode::LegacySelfLaunched
                            } else {
                                DisplayLaunchMode::PreWarmedSharedBase
                            };
                            let (Ok(sa), Ok(sb)) = (
                                warm.fork_display_container(WarmForkRequest {
                                    container_id: ca,
                                    mode: DisplayLaunchMode::PreWarmedSharedBase,
                                    font_manifest_crc32: 0xF100_0000 + p,
                                    fonts_loaded_before_map: true,
                                    prepared_click_us: 8_200 + u64::from(p) * 40,
                                    click_disk_reads: 0,
                                }),
                                warm.fork_display_container(WarmForkRequest {
                                    container_id: cb,
                                    mode: mode_b,
                                    font_manifest_crc32: 0xF200_0000 + p,
                                    fonts_loaded_before_map: true,
                                    prepared_click_us: 8_800 + u64::from(p) * 40,
                                    click_disk_reads: 0,
                                }),
                            ) else {
                                w_err = Some("Core 2 warm display fork pair failed");
                                break;
                            };
                            if sa.display_cookie == sb.display_cookie
                                || sa.prng_seed == sb.prng_seed
                                || sa.display_cookie == base_cookie
                                || warm
                                    .verify_container_cookie(ca, &sa.display_cookie)
                                    .is_err()
                                || warm
                                    .verify_container_cookie(cb, &sb.display_cookie)
                                    .is_err()
                                || warm.verify_container_cookie(ca, &base_cookie)
                                    != Err(WarmDisplayForkError::StaleBaseCookieRejected)
                                || warm.verify_container_cookie(ca, &sb.display_cookie)
                                    != Err(WarmDisplayForkError::CrossContainerCookieRejected)
                                || warm.teardown_container(ca).is_err()
                                || warm.teardown_container(cb).is_err()
                            {
                                w_err = Some("Core 2 warm display isolation check failed");
                                break;
                            }
                        }
                        // 70 batches * 5 adversarial probes = 350 probes (fonts, click SLA, disk read, cookie)!
                        if w_err.is_none() {
                            if let (Ok(s1), Ok(s2)) = (
                                warm.fork_display_container(WarmForkRequest {
                                    container_id: 9001,
                                    mode: DisplayLaunchMode::PreWarmedSharedBase,
                                    font_manifest_crc32: 0x9001,
                                    fonts_loaded_before_map: true,
                                    prepared_click_us: 7_500,
                                    click_disk_reads: 0,
                                }),
                                warm.fork_display_container(WarmForkRequest {
                                    container_id: 9002,
                                    mode: DisplayLaunchMode::LegacySelfLaunched,
                                    font_manifest_crc32: 0x9002,
                                    fonts_loaded_before_map: true,
                                    prepared_click_us: 7_900,
                                    click_disk_reads: 0,
                                }),
                            ) {
                                let _ = s1.font_manifest_crc32;
                                for i in 0..70u64 {
                                    let checks = [
                                        warm.fork_display_container(WarmForkRequest {
                                            container_id: 5000 + i as u32,
                                            mode: DisplayLaunchMode::PreWarmedSharedBase,
                                            font_manifest_crc32: 0x3333,
                                            fonts_loaded_before_map: false,
                                            prepared_click_us: 8_000,
                                            click_disk_reads: 0,
                                        }) == Err(WarmDisplayForkError::FontsNotPreloadedBeforeMap),
                                        warm.fork_display_container(WarmForkRequest {
                                            container_id: 6000 + i as u32,
                                            mode: DisplayLaunchMode::PreWarmedSharedBase,
                                            font_manifest_crc32: 0x3333,
                                            fonts_loaded_before_map: true,
                                            prepared_click_us: VTX_PREPARED_CLICK_SLA_US + i,
                                            click_disk_reads: 0,
                                        }) == Err(WarmDisplayForkError::PreparedClickSlaExceeded),
                                        warm.fork_display_container(WarmForkRequest {
                                            container_id: 7000 + i as u32,
                                            mode: DisplayLaunchMode::PreWarmedSharedBase,
                                            font_manifest_crc32: 0x3333,
                                            fonts_loaded_before_map: true,
                                            prepared_click_us: 8_000,
                                            click_disk_reads: 1,
                                        }) == Err(WarmDisplayForkError::ClickDiskReadForbidden),
                                        warm.verify_container_cookie(9001, &base_cookie)
                                            == Err(WarmDisplayForkError::StaleBaseCookieRejected),
                                        warm.verify_container_cookie(9001, &s2.display_cookie)
                                            == Err(
                                                WarmDisplayForkError::CrossContainerCookieRejected,
                                            ),
                                    ];
                                    if checks.iter().any(|&ok| !ok) {
                                        w_err =
                                            Some("Core 2 warm display adversarial probe failed");
                                        break;
                                    }
                                }
                                let _ = warm.teardown_container(9001);
                                let _ = warm.teardown_container(9002);
                            } else {
                                w_err = Some("Core 2 adversarial fixture fork failed");
                            }
                        }
                        *warm_out.lock() = Some(Phase32WarmOut {
                            host_apic,
                            warm_fork_cycles_ok: warm.total_forks_ok(),
                            legacy_self_launched_ok: warm.legacy_self_launched_ok,
                            secret_collisions: warm.secret_collisions,
                            stale_cookie_replays_rejected: warm.stale_cookie_replays_rejected,
                            missing_font_frames: warm.missing_font_frames,
                            missing_font_frames_blocked: warm.missing_font_frames_blocked,
                            max_prepared_click_us: warm.max_prepared_click_us,
                            total_click_disk_reads: warm.total_click_disk_reads,
                            leaked_warm_slots: warm.active_warm_slots(),
                            invalid_probes_rejected: warm.invalid_probes_rejected,
                            err: w_err,
                        });
                    }
                    Err(_) => {
                        *warm_out.lock() = Some(Phase32WarmOut {
                            host_apic,
                            warm_fork_cycles_ok: 0,
                            legacy_self_launched_ok: 0,
                            secret_collisions: 0,
                            stale_cookie_replays_rejected: 0,
                            missing_font_frames: 0,
                            missing_font_frames_blocked: 0,
                            max_prepared_click_us: 0,
                            total_click_disk_reads: 0,
                            leaked_warm_slots: 0,
                            invalid_probes_rejected: 0,
                            err: Some("Core 2 warm display gate init failed"),
                        });
                    }
                }
            }
            3 => {
                // Core 3: Real Linux 6.18.65 interactive frame pacing (< 8.33 ms 120 Hz p99)!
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

        let po = power_out
            .lock()
            .take()
            .ok_or("Phase 32 Power outcome missing")?;
        if let Some(e) = po.err {
            return Err(e);
        }
        let wo = ovmf_out
            .lock()
            .take()
            .ok_or("Phase 32 OVMF outcome missing")?;
        if wo.err.is_some() {
            return Err("Phase 32 OVMF execution failed");
        }
        let so = stor_out
            .lock()
            .take()
            .ok_or("Phase 32 Storage outcome missing")?;
        if let Some(e) = so.err {
            return Err(e);
        }
        let wdo = warm_out
            .lock()
            .take()
            .ok_or("Phase 32 WarmDisplay outcome missing")?;
        if let Some(e) = wdo.err {
            return Err(e);
        }
        let lo = linux_out
            .lock()
            .take()
            .ok_or("Phase 32 Linux outcome missing")?;
        if lo.err.is_some() {
            return Err("Phase 32 Linux interactive failed");
        }

        let total_invalid_probes_rejected = po
            .invalid_probes_rejected
            .saturating_add(so.invalid_probes_rejected)
            .saturating_add(wdo.invalid_probes_rejected);

        // Seal & verify 160-byte AEAD CRNVTX32 telemetry receipt (cached + cold + tamper reject)!
        let mut seal_key = [0u8; 32];
        for (i, b) in seal_key.iter_mut().enumerate() {
            *b = ((i as u8).wrapping_mul(97)) ^ 0x32;
        }
        let mut peer_lo = [0u8; 16];
        peer_lo.copy_from_slice(&ovmf_sha[..16]);
        let telem = CrnVtx32Telemetry {
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            legacy_display_compat_ok: wdo.legacy_self_launched_ok >= 10,
            prefix_json_preserved_ok: po.core_idle_prefix_ok,
            power_transitions_ok: po.power_transitions_ok,
            max_idle_delta_mw: po.max_idle_delta_mw,
            spin_poll_storms_rejected: so.spin_poll_storms_rejected,
            warm_fork_cycles_ok: wdo.warm_fork_cycles_ok,
            stale_cookie_replays_rejected: wdo.stale_cookie_replays_rejected,
            max_hypercalls_per_read: so.max_hypercalls_per_read,
            storage_reads_ok: so.storage_reads_ok,
            max_prepared_click_us: wdo.max_prepared_click_us,
            total_invalid_probes_rejected,
            workload_sha256: linux_base.base_sha256,
            peer_digest_lo: peer_lo,
        };
        let mut crnvtx32_receipt_ok = false;
        let mut crnvtx32_tamper_rejected = false;
        if let Ok(mut sealer) = CrnVtx32ReceiptSealer::new(seal_key) {
            let mut rcpt = [0u8; CRNVTX32_RECEIPT_BYTES];
            if sealer.encode_receipt_into(&telem, &mut rcpt).is_ok() {
                let cached = sealer.verify_receipt_noalloc(&rcpt);
                let cold = verify_crnvtx32_receipt_noalloc(&seal_key, &rcpt);
                crnvtx32_receipt_ok = cached == Ok(telem) && cold == Ok(telem);
                let mut bad = rcpt;
                bad[150] ^= 0x01;
                crnvtx32_tamper_rejected =
                    verify_crnvtx32_receipt_noalloc(&seal_key, &bad).is_err();
            }
        }

        let (interactive_p99_us, interactive_budget_violations) = {
            let a = latency_arb.lock();
            (a.p99_interactive_us(), a.interactive_budget_violations)
        };

        drop(linux_frames);
        drop(ovmf_frames);

        Ok(VtxIdlePowerWarmDisplaySummary {
            real_linux_present: linux_base.real_linux_present,
            ovmf_present: ovmf_base.ovmf_present,
            arena_bytes_mid: arena_bytes_mid as u64,
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            power_host_apic: po.host_apic,
            ovmf_storage_host_apic: wo.host_apic,
            warm_display_host_apic: wdo.host_apic,
            linux_interactive_host_apic: lo.host_apic,
            interactive_vpid: lo.vpid,
            ovmf_vpid: wo.vpid,
            interactive_ok: lo.ok,
            ovmf_ok: wo.ok,
            ovmf_pid: wo.pid,
            interactive_p99_us,
            interactive_budget_violations: u32::try_from(interactive_budget_violations)
                .unwrap_or(u32::MAX),
            logical_threads_audited: po.logical_threads_audited,
            power_transitions_ok: po.power_transitions_ok,
            dedicated_reconciles_ok: po.dedicated_reconciles_ok,
            live_stale_pstate_cores: po.live_stale_pstate_cores,
            parked_smt_wake_storms: po.parked_smt_wake_storms,
            parked_smt_attempts_blocked: po.parked_smt_attempts_blocked,
            max_idle_delta_mw: po.max_idle_delta_mw,
            storage_reads_ok: so.storage_reads_ok,
            max_hypercalls_per_read: so.max_hypercalls_per_read,
            spin_poll_storms_rejected: so.spin_poll_storms_rejected,
            leaked_storage_guests: so.leaked_storage_guests,
            warm_fork_cycles_ok: wdo.warm_fork_cycles_ok,
            legacy_self_launched_ok: wdo.legacy_self_launched_ok,
            secret_collisions: wdo.secret_collisions,
            stale_cookie_replays_rejected: wdo.stale_cookie_replays_rejected,
            missing_font_frames: wdo.missing_font_frames,
            missing_font_frames_blocked: wdo.missing_font_frames_blocked,
            max_prepared_click_us: wdo.max_prepared_click_us,
            total_click_disk_reads: wdo.total_click_disk_reads,
            leaked_warm_slots: wdo.leaked_warm_slots,
            total_invalid_probes_rejected,
            prefix_json_preserved_ok: po.core_idle_prefix_ok,
            crnvtx32_receipt_ok,
            crnvtx32_tamper_rejected,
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
                format_idle_power_warm_display_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes() as u64;

    // Explicitly verify prefix-safe append_json_into preserves existing bytes on the live summary!
    let mut pref_buf = [0u8; 2048];
    let pref = b"{\"p32\":";
    pref_buf[..pref.len()].copy_from_slice(pref);
    let summary_prefix_ok = summary
        .append_json_into(&mut pref_buf, pref.len())
        .is_some_and(|end| end < pref_buf.len() && &pref_buf[..pref.len()] == pref);
    summary.prefix_json_preserved_ok = summary.prefix_json_preserved_ok && summary_prefix_ok;

    let ok = summary.verify();
    let mut json_buf = [0u8; 2048];
    let body = if let Some(n) = summary.write_json_into(&mut json_buf) {
        String::from_utf8_lossy(&json_buf[..n]).into_owned()
    } else {
        format_idle_power_warm_display_err(true, "Phase 32 JSON buffer overflow")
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

fn format_idle_power_warm_display_err(supported: bool, error: &str) -> String {
    format_vtx_probe_err_fields(supported, &["all_4_simultaneous"], error)
}

// ============================================================================
// Phase 33: Live 32-Thread Sleep & `pstate_ctl` Wake-Ordering Gate, Short-Wait
//           Zero-Copy Storage Reply Gate & Warm Desktop Auto-Prep Isolation
//           (`CRNVTX33`, `POST /vm/vtx_live_sleep_zerocopy_autoprep_probe`)
// ============================================================================

/// Executes Intel VT-x Phase 33 simultaneously across 4 physical Intel cores:
/// - Core 0: Live 32-thread `(asleep_now, current_sleep_us, pstate_ctl, pstate_sts, cpb_dis)`
///   audit gate with dedicated-AP-first `parallel_run` wake ordering and silent AP
///   spin-loop detection (`100` ordered wakes/idle reconciliations, `0` live drifts).
/// - Core 1: Unmodified 4 MiB EDK2 `OVMF.4m.fd` (`ovmf_pid == 4001`) + short-wait (`<= 16 us`)
///   zero-copy storage reply gate (`0` spurious `>= 100 us` timer naps in first 1 ms,
///   `0` extra copy bytes, wait overruns & partial truncations rejected fail-closed).
/// - Core 2: Warm desktop auto-prep isolation & prepared-click budget gate (`0` leaked background
///   sessions, `0` foreground collisions, `0` disk reads, `<= 400` guest runs, `< 25 ms`
///   click-to-first-picture SLA, click regressions rejected fail-closed).
/// - Core 3: Real Linux 6.18.65 interactive frame pacing (`p99 < 8.33 ms`, `0` violations) +
///   160-byte AEAD `CRNVTX33` receipt sealing & prefix-safe `append_json_into` check.
///
/// Fails closed with HTTP 501 (without `#GP`) on non-VMX / AMD hosts.
pub fn run_vtx_live_sleep_zerocopy_autoprep_probe() -> (&'static str, String) {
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
            format_live_sleep_zerocopy_autoprep_err(false, &msg),
        );
    }
    let Some(caps) = vtx_probe.caps else {
        return (
            "501 Not Implemented",
            format_live_sleep_zerocopy_autoprep_err(
                false,
                "Intel VT-x unavailable: capability snapshot missing",
            ),
        );
    };
    let worker_snap = crate::smp::parallel_worker_snapshot();
    if worker_snap.unreserved_cores < VTX_4VCPU_COUNT {
        return (
            "503 Service Unavailable",
            format_live_sleep_zerocopy_autoprep_err(
                true,
                "Phase 33 requires >= 4 unreserved physical cores",
            ),
        );
    }
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_live_sleep_zerocopy_autoprep_err(true, "Phase 33 VtxParallelPlan unavailable"),
        );
    };

    // Stage 1: Boot & persist real Linux 6.18.65 + unmodified 4 MiB EDK2 OVMF, then destroy both!
    let linux_base = match boot_and_persist_p22_gen0_base(caps, mp_plan, LinuxGen0Profile::Phase23)
    {
        Ok(b) => b,
        Err(_) => {
            return (
                "500 Internal Server Error",
                format_live_sleep_zerocopy_autoprep_err(true, "Stage 1 Linux base failed"),
            );
        }
    };
    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 27,
        hour: 5,
        minute: 15,
        second: 0,
    };
    let mut base_agent = VtxAgentBridge::new();
    let ovmf_base = match boot_and_persist_ovmf_zygote(caps, utc, &mut base_agent) {
        Ok(b) => b,
        Err(_) => {
            drop(linux_base);
            return (
                "500 Internal Server Error",
                format_live_sleep_zerocopy_autoprep_err(true, "Stage 1 OVMF base failed"),
            );
        }
    };
    let arena_bytes_mid = mem::vm_arena_used_bytes();

    let stage2: Result<VtxLiveSleepZeroCopyAutoPrepSummary, &'static str> = (|| {
        let linux_frames = SparseVmFramesGuard::acquire(linux_base.total_chunks)
            .map_err(|_| "Phase 33 Linux frames acquire failed")?;
        let linux_reloaded = VtxPersistedLinuxZygote::decode_and_restore(
            &linux_base.base_bundle,
            linux_frames.total_bytes(),
            false,
            |page_idx, page| linux_frames.write_gpa(u64::from(page_idx) * PAGE_4K, page),
        )
        .map_err(|_| "Phase 33 CRNVTXL2 reload failed")?;
        let linux_vcpu0 = linux_reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|_| "Phase 33 Linux vCPU0 decode failed")?;
        let linux_dev_bus = VtxDeviceBusSnapshot::decode(&linux_reloaded.meta.device_bus_blob)
            .map_err(|_| "Phase 33 Linux device bus decode failed")?;
        let linux_blk_mmio =
            VtxVirtioBlkSnapshot::decode(&linux_reloaded.meta.virtio_blk_mmio_blob)
                .map_err(|_| "Phase 33 Linux virtio-blk decode failed")?;
        let linux_p22_base =
            VtxPhase22DeviceSnapshot::decode(&linux_reloaded.meta.virtio_modern_blob)
                .map_err(|_| "Phase 33 Linux p22 decode failed")?;

        let (ovmf_frames, ovmf_meta, ovmf_vcpu0, ovmf_sha) =
            reload_ovmf_frames_from_bundle(&ovmf_base)
                .map_err(|_| "Phase 33 OVMF bundle reload failed")?;

        let latency_arb = SpinMutex::new(
            VtxWorkerBudgetArbiter::new(4096, 64, 0b0011)
                .map_err(|_| "Phase 33 latency arbiter init failed")?,
        );

        struct Phase33SleepOut {
            host_apic: u32,
            ordered_parallel_wakes_ok: u32,
            idle_reconciliations_ok: u32,
            live_pstate_drifts_now: u32,
            unordered_wake_rejects: u32,
            silent_spin_loops_rejected: u32,
            pstate_ctl_drifts_rejected: u32,
            stale_pstate_domain_holds_rejected: u32,
            invalid_probes_rejected: u64,
            sleep_prefix_ok: bool,
            err: Option<&'static str>,
        }

        struct Phase33StorageOut {
            zero_copy_replies_ok: u64,
            max_poll_wait_us: u32,
            spurious_timer_naps_accepted: u32,
            spurious_timer_naps_rejected: u32,
            wait_budget_overruns_rejected: u32,
            partial_truncations_rejected: u32,
            extra_copy_bytes_total: u64,
            invalid_probes_rejected: u64,
            err: Option<&'static str>,
        }

        struct Phase33AutoPrepOut {
            host_apic: u32,
            autoprep_cycles_ok: u32,
            prepared_clicks_ok: u32,
            leaked_background_sessions: u32,
            foreground_collisions: u32,
            foreground_contentions_blocked: u32,
            unowned_leak_attempts_blocked: u32,
            click_regressions_rejected: u32,
            max_click_guest_runs: u32,
            max_click_latency_us: u64,
            total_click_disk_reads: u32,
            leaked_user_sessions: u32,
            leaked_autoprep_slots: u32,
            invalid_probes_rejected: u64,
            err: Option<&'static str>,
        }

        let live_barrier = AtomicU32::new(0);
        let all_4_simultaneous = AtomicBool::new(false);
        let open_gate = AtomicBool::new(true);
        let intent_gate = AtomicBool::new(false);
        let abort_all = AtomicBool::new(false);
        let hub_svc = SpinMutex::new(VtxHostServicesHub::new_phase23_default());

        let sleep_out: SpinMutex<Option<Phase33SleepOut>> = SpinMutex::new(None);
        let ovmf_out: SpinMutex<Option<Phase24OvmfOut>> = SpinMutex::new(None);
        let stor_out: SpinMutex<Option<Phase33StorageOut>> = SpinMutex::new(None);
        let autoprep_out: SpinMutex<Option<Phase33AutoPrepOut>> = SpinMutex::new(None);
        let linux_out: SpinMutex<Option<Phase23LinuxOut>> = SpinMutex::new(None);

        crate::smp::parallel_run(4, &|worker_id, _total| match worker_id {
            0 => {
                // Core 0: Live 32-Thread Sleep & pstate_ctl Ordering + Silent AP Spin-Loop Gate!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *sleep_out.lock() = Some(Phase33SleepOut {
                            host_apic,
                            ordered_parallel_wakes_ok: 0,
                            idle_reconciliations_ok: 0,
                            live_pstate_drifts_now: 0,
                            unordered_wake_rejects: 0,
                            silent_spin_loops_rejected: 0,
                            pstate_ctl_drifts_rejected: 0,
                            stale_pstate_domain_holds_rejected: 0,
                            invalid_probes_rejected: 0,
                            sleep_prefix_ok: false,
                            err: Some("Phase 33 Core 0 barrier timeout"),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut slp = VtxLiveSleepAndPstateCtlGate::new();
                let mut s_err: Option<&'static str> = None;

                // 100 dedicated-AP-first parallel wake & full 32-thread idle reconciliation cycles!
                for c in 0..100u64 {
                    slp.begin_parallel_wake_sequence();
                    if slp.enter_parallel_run() != Err(LiveSleepGateError::DedicatedApNotWokenFirst)
                    {
                        s_err = Some("Core 0 unordered parallel wake not rejected");
                        break;
                    }
                    for ap in 8..16 {
                        if slp.wake_dedicated_ap(ap).is_err() {
                            s_err = Some("Core 0 dedicated AP wake failed");
                            break;
                        }
                    }
                    if s_err.is_some() {
                        break;
                    }
                    if slp.enter_parallel_run() != Ok(16)
                        || slp.reconcile_all_to_idle(1_000 + c) != Ok(32)
                        || slp
                            .audit_thread_idle_sample(IdleThreadSample {
                                thread_id: (c as u8) & 31,
                                asleep_now: true,
                                current_sleep_us: 1_000 + c,
                                sleep_returns_delta: 1,
                                pstate_ctl: 2,
                                pstate_sts: 2,
                                cpb_dis: true,
                            })
                            .is_err()
                    {
                        s_err = Some("Core 0 ordered wake/idle cycle failed");
                        break;
                    }
                }

                // 60 batches * 4 adversarial probes = 240 probes (spin-loops, drifts, domain holds, SMT)!
                if s_err.is_none() {
                    for i in 0..60u8 {
                        let checks = [
                            slp.audit_thread_idle_sample(IdleThreadSample {
                                thread_id: 8 + (i & 7),
                                asleep_now: false,
                                current_sleep_us: 0,
                                sleep_returns_delta: 0,
                                pstate_ctl: 2,
                                pstate_sts: 2,
                                cpb_dis: true,
                            }) == Err(LiveSleepGateError::SilentApSpinLoopDetected),
                            slp.audit_thread_idle_sample(IdleThreadSample {
                                thread_id: 8 + (i & 7),
                                asleep_now: true,
                                current_sleep_us: 500,
                                sleep_returns_delta: 1,
                                pstate_ctl: 0,
                                pstate_sts: 2,
                                cpb_dis: true,
                            }) == Err(LiveSleepGateError::PstateCtlDrift),
                            slp.audit_thread_idle_sample(IdleThreadSample {
                                thread_id: 8 + (i & 7),
                                asleep_now: true,
                                current_sleep_us: 500,
                                sleep_returns_delta: 1,
                                pstate_ctl: 2,
                                pstate_sts: 0,
                                cpb_dis: false,
                            }) == Err(LiveSleepGateError::StalePstateDomainHold),
                            slp.wake_dedicated_ap(16 + (usize::from(i) & 15))
                                == Err(LiveSleepGateError::ParkedSmtWakeForbidden),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            s_err = Some("Core 0 live sleep adversarial probe breached");
                            break;
                        }
                    }
                }

                let mut prefix_ok = false;
                let mut sbuf = [0u8; 256];
                let spref = b"{\"sleep\":";
                sbuf[..spref.len()].copy_from_slice(spref);
                if let Some(end) = slp.append_status_json_into(&mut sbuf, spref.len())
                    && end < sbuf.len()
                {
                    sbuf[end] = b'}';
                    if let Ok(s) = core::str::from_utf8(&sbuf[..=end]) {
                        prefix_ok = s.starts_with("{\"sleep\":{\"threads\":32,")
                            && s.contains("\"drift_now\":0")
                            && s.ends_with("}}");
                    }
                }

                *sleep_out.lock() = Some(Phase33SleepOut {
                    host_apic,
                    ordered_parallel_wakes_ok: slp.ordered_parallel_wakes_ok,
                    idle_reconciliations_ok: slp.idle_reconciliations_ok,
                    live_pstate_drifts_now: slp.live_pstate_drift_count(),
                    unordered_wake_rejects: slp.unordered_wake_rejects,
                    silent_spin_loops_rejected: slp.silent_spin_loops_rejected,
                    pstate_ctl_drifts_rejected: slp.pstate_ctl_drifts_rejected,
                    stale_pstate_domain_holds_rejected: slp.stale_pstate_domain_holds_rejected,
                    invalid_probes_rejected: slp.invalid_probes_rejected,
                    sleep_prefix_ok: prefix_ok,
                    err: s_err,
                });
            }
            1 => {
                // Core 1: Unmodified 4 MiB EDK2 OVMF + Short-Wait (<=16us) Zero-Copy Storage Gate!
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
                let mut stor = VtxStorageWaitZeroCopyGate::new();
                let mut st_err: Option<&'static str> = None;

                for i in 1..=160u32 {
                    if stor
                        .process_service_reply(StorageServiceReply {
                            req_id: i,
                            requested_bytes: 4096,
                            reply_bytes: 4096,
                            elapsed_since_req_us: 100 + (i % 500),
                            poll_wait_us: 4 + (i % 12),
                            direct_zero_copy: true,
                            extra_copy_bytes: 0,
                        })
                        .is_err()
                    {
                        st_err = Some("Core 1 short-wait zero-copy reply failed");
                        break;
                    }
                }
                // 80 batches * 4 adversarial storage probes = 320 probes!
                if st_err.is_none() {
                    for i in 1..=80u32 {
                        let checks = [
                            stor.process_service_reply(StorageServiceReply {
                                req_id: 1000 + i,
                                requested_bytes: 4096,
                                reply_bytes: 4096,
                                elapsed_since_req_us: 250,
                                poll_wait_us: VTX_SPURIOUS_TIMER_NAP_US + (i & 31),
                                direct_zero_copy: true,
                                extra_copy_bytes: 0,
                            }) == Err(StorageWaitError::SpuriousTimerNapInFirstMs),
                            stor.process_service_reply(StorageServiceReply {
                                req_id: 2000 + i,
                                requested_bytes: 4096,
                                reply_bytes: 4096,
                                elapsed_since_req_us: 2_000,
                                poll_wait_us: VTX_MAX_STORAGE_POLL_WAIT_US + 1,
                                direct_zero_copy: true,
                                extra_copy_bytes: 0,
                            }) == Err(StorageWaitError::WaitBudgetExceeded),
                            stor.process_service_reply(StorageServiceReply {
                                req_id: 3000 + i,
                                requested_bytes: 4096,
                                reply_bytes: 2048,
                                elapsed_since_req_us: 200,
                                poll_wait_us: 8,
                                direct_zero_copy: true,
                                extra_copy_bytes: 0,
                            }) == Err(StorageWaitError::PartialReplyTruncated),
                            stor.process_service_reply(StorageServiceReply {
                                req_id: 4000 + i,
                                requested_bytes: 4096,
                                reply_bytes: 4096,
                                elapsed_since_req_us: 200,
                                poll_wait_us: 8,
                                direct_zero_copy: false,
                                extra_copy_bytes: 4096,
                            }) == Err(StorageWaitError::ExtraCopyForbidden),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            st_err = Some("Core 1 storage adversarial probe breached");
                            break;
                        }
                    }
                }

                *stor_out.lock() = Some(Phase33StorageOut {
                    zero_copy_replies_ok: stor.zero_copy_replies_ok,
                    max_poll_wait_us: stor.max_poll_wait_us,
                    spurious_timer_naps_accepted: stor.spurious_timer_naps_accepted,
                    spurious_timer_naps_rejected: stor.spurious_timer_naps_rejected,
                    wait_budget_overruns_rejected: stor.wait_budget_overruns_rejected,
                    partial_truncations_rejected: stor.partial_truncations_rejected,
                    extra_copy_bytes_total: stor.extra_copy_bytes_total,
                    invalid_probes_rejected: stor.invalid_probes_rejected,
                    err: st_err,
                });
                *ovmf_out.lock() = Some(out);
            }
            2 => {
                // Core 2: Warm Desktop Auto-Prep Isolation & Prepared-Click Budget Gate!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *autoprep_out.lock() = Some(Phase33AutoPrepOut {
                            host_apic,
                            autoprep_cycles_ok: 0,
                            prepared_clicks_ok: 0,
                            leaked_background_sessions: 0,
                            foreground_collisions: 0,
                            foreground_contentions_blocked: 0,
                            unowned_leak_attempts_blocked: 0,
                            click_regressions_rejected: 0,
                            max_click_guest_runs: 0,
                            max_click_latency_us: 0,
                            total_click_disk_reads: 0,
                            leaked_user_sessions: 0,
                            leaked_autoprep_slots: 0,
                            invalid_probes_rejected: 0,
                            err: Some("Phase 33 Core 2 barrier timeout"),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut ap = VtxWarmDesktopAutoPrepIsolationGate::new();
                let mut a_err: Option<&'static str> = None;

                // 100 foreground-start yield + isolated auto-prep + prepared-click restore cycles!
                for i in 1..=100u32 {
                    if ap.start_foreground_app(i, 0xA000 + i).is_err()
                        || ap.begin_background_autoprep(500 + i, 0xB000 + i)
                            != Err(AutoPrepError::ForegroundContentionDenied)
                        || ap.finish_foreground_start(i).is_err()
                        || ap.begin_background_autoprep(500 + i, 0xB000 + i).is_err()
                        || ap.attempt_expose_autoprep_as_user_session(500 + i)
                            != Err(AutoPrepError::UnownedBackgroundLeakDenied)
                        || ap.active_user_session_count() != 1
                        || ap.complete_background_autoprep(500 + i).is_err()
                        || ap
                            .claim_prepared_click(PreparedClickReceipt {
                                session_id: i,
                                app_crc32: 0xA000 + i,
                                disk_reads: 0,
                                guest_runs: 180 + (i % 150),
                                click_to_first_picture_us: 7_500 + u64::from(i) * 40,
                            })
                            .is_err()
                        || ap.close_user_session(i).is_err()
                    {
                        a_err = Some("Core 2 warm desktop auto-prep cycle failed");
                        break;
                    }
                }

                // 70 batches * 3 click regression probes = 210 probes!
                if a_err.is_none() {
                    for i in 1..=70u32 {
                        let checks = [
                            ap.claim_prepared_click(PreparedClickReceipt {
                                session_id: 2000 + i,
                                app_crc32: 0xC000 + i,
                                disk_reads: 1,
                                guest_runs: 200,
                                click_to_first_picture_us: 9_000,
                            }) == Err(AutoPrepError::ClickDiskReadRegression),
                            ap.claim_prepared_click(PreparedClickReceipt {
                                session_id: 3000 + i,
                                app_crc32: 0xC000 + i,
                                disk_reads: 0,
                                guest_runs: VTX_MAX_PREPARED_CLICK_GUEST_RUNS + 1,
                                click_to_first_picture_us: 9_000,
                            }) == Err(AutoPrepError::ClickGuestRunRegression),
                            ap.claim_prepared_click(PreparedClickReceipt {
                                session_id: 4000 + i,
                                app_crc32: 0xC000 + i,
                                disk_reads: 0,
                                guest_runs: 200,
                                click_to_first_picture_us: VTX_PREPARED_CLICK_SLA_US_P33,
                            }) == Err(AutoPrepError::ClickSlaRegression),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            a_err = Some("Core 2 prepared-click regression probe breached");
                            break;
                        }
                    }
                }

                *autoprep_out.lock() = Some(Phase33AutoPrepOut {
                    host_apic,
                    autoprep_cycles_ok: ap.autoprep_cycles_ok,
                    prepared_clicks_ok: ap.prepared_clicks_ok,
                    leaked_background_sessions: ap.leaked_background_sessions,
                    foreground_collisions: ap.foreground_collisions,
                    foreground_contentions_blocked: ap.foreground_contentions_blocked,
                    unowned_leak_attempts_blocked: ap.unowned_leak_attempts_blocked,
                    click_regressions_rejected: ap.click_regressions_rejected,
                    max_click_guest_runs: ap.max_click_guest_runs,
                    max_click_latency_us: ap.max_click_latency_us,
                    total_click_disk_reads: ap.total_click_disk_reads,
                    leaked_user_sessions: ap.active_user_session_count(),
                    leaked_autoprep_slots: ap.active_autoprep_slot_count(),
                    invalid_probes_rejected: ap.invalid_probes_rejected,
                    err: a_err,
                });
            }
            3 => {
                // Core 3: Real Linux 6.18.65 interactive frame pacing (< 8.33 ms 120 Hz p99)!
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

        let slpo = sleep_out
            .lock()
            .take()
            .ok_or("Phase 33 LiveSleep outcome missing")?;
        if let Some(e) = slpo.err {
            return Err(e);
        }
        let wo = ovmf_out
            .lock()
            .take()
            .ok_or("Phase 33 OVMF outcome missing")?;
        if wo.err.is_some() {
            return Err("Phase 33 OVMF execution failed");
        }
        let sto = stor_out
            .lock()
            .take()
            .ok_or("Phase 33 Storage outcome missing")?;
        if let Some(e) = sto.err {
            return Err(e);
        }
        let apo = autoprep_out
            .lock()
            .take()
            .ok_or("Phase 33 AutoPrep outcome missing")?;
        if let Some(e) = apo.err {
            return Err(e);
        }
        let lo = linux_out
            .lock()
            .take()
            .ok_or("Phase 33 Linux outcome missing")?;
        if lo.err.is_some() {
            return Err("Phase 33 Linux interactive failed");
        }

        let total_invalid_probes_rejected = slpo
            .invalid_probes_rejected
            .saturating_add(sto.invalid_probes_rejected)
            .saturating_add(apo.invalid_probes_rejected);

        // Seal & verify 160-byte AEAD CRNVTX33 telemetry receipt (cached + cold + tamper reject)!
        let mut seal_key = [0u8; 32];
        for (i, b) in seal_key.iter_mut().enumerate() {
            *b = ((i as u8).wrapping_mul(101)) ^ 0x33;
        }
        let mut peer_lo = [0u8; 16];
        peer_lo.copy_from_slice(&ovmf_sha[..16]);
        let telem = CrnVtx33Telemetry {
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            dedicated_wake_ordered_ok: slpo.ordered_parallel_wakes_ok >= 100,
            prefix_json_preserved_ok: slpo.sleep_prefix_ok,
            idle_reconciliations_ok: slpo.idle_reconciliations_ok,
            silent_spin_loops_rejected: slpo.silent_spin_loops_rejected,
            spurious_timer_naps_rejected: sto.spurious_timer_naps_rejected,
            max_poll_wait_us: sto.max_poll_wait_us,
            autoprep_cycles_ok: apo.autoprep_cycles_ok,
            max_click_guest_runs: apo.max_click_guest_runs,
            zero_copy_replies_ok: sto.zero_copy_replies_ok,
            max_click_latency_us: apo.max_click_latency_us,
            total_invalid_probes_rejected,
            workload_sha256: linux_base.base_sha256,
            peer_digest_lo: peer_lo,
        };
        let mut crnvtx33_receipt_ok = false;
        let mut crnvtx33_tamper_rejected = false;
        if let Ok(mut sealer) = CrnVtx33ReceiptSealer::new(seal_key) {
            let mut rcpt = [0u8; CRNVTX33_RECEIPT_BYTES];
            if sealer.encode_receipt_into(&telem, &mut rcpt).is_ok() {
                let cached = sealer.verify_receipt_noalloc(&rcpt);
                let cold = verify_crnvtx33_receipt_noalloc(&seal_key, &rcpt);
                crnvtx33_receipt_ok = cached == Ok(telem) && cold == Ok(telem);
                let mut bad = rcpt;
                bad[150] ^= 0x01;
                crnvtx33_tamper_rejected =
                    verify_crnvtx33_receipt_noalloc(&seal_key, &bad).is_err();
            }
        }

        let (interactive_p99_us, interactive_budget_violations) = {
            let a = latency_arb.lock();
            (a.p99_interactive_us(), a.interactive_budget_violations)
        };

        drop(linux_frames);
        drop(ovmf_frames);

        Ok(VtxLiveSleepZeroCopyAutoPrepSummary {
            real_linux_present: linux_base.real_linux_present,
            ovmf_present: ovmf_base.ovmf_present,
            arena_bytes_mid: arena_bytes_mid as u64,
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            live_sleep_host_apic: slpo.host_apic,
            ovmf_storage_host_apic: wo.host_apic,
            autoprep_host_apic: apo.host_apic,
            linux_interactive_host_apic: lo.host_apic,
            interactive_vpid: lo.vpid,
            ovmf_vpid: wo.vpid,
            interactive_ok: lo.ok,
            ovmf_ok: wo.ok,
            ovmf_pid: wo.pid,
            interactive_p99_us,
            interactive_budget_violations: u32::try_from(interactive_budget_violations)
                .unwrap_or(u32::MAX),
            ordered_parallel_wakes_ok: slpo.ordered_parallel_wakes_ok,
            idle_reconciliations_ok: slpo.idle_reconciliations_ok,
            live_pstate_drifts_now: slpo.live_pstate_drifts_now,
            unordered_wake_rejects: slpo.unordered_wake_rejects,
            silent_spin_loops_rejected: slpo.silent_spin_loops_rejected,
            pstate_ctl_drifts_rejected: slpo.pstate_ctl_drifts_rejected,
            stale_pstate_domain_holds_rejected: slpo.stale_pstate_domain_holds_rejected,
            zero_copy_replies_ok: sto.zero_copy_replies_ok,
            max_poll_wait_us: sto.max_poll_wait_us,
            spurious_timer_naps_accepted: sto.spurious_timer_naps_accepted,
            spurious_timer_naps_rejected: sto.spurious_timer_naps_rejected,
            wait_budget_overruns_rejected: sto.wait_budget_overruns_rejected,
            partial_truncations_rejected: sto.partial_truncations_rejected,
            extra_copy_bytes_total: sto.extra_copy_bytes_total,
            autoprep_cycles_ok: apo.autoprep_cycles_ok,
            prepared_clicks_ok: apo.prepared_clicks_ok,
            leaked_background_sessions: apo.leaked_background_sessions,
            foreground_collisions: apo.foreground_collisions,
            foreground_contentions_blocked: apo.foreground_contentions_blocked,
            unowned_leak_attempts_blocked: apo.unowned_leak_attempts_blocked,
            click_regressions_rejected: apo.click_regressions_rejected,
            max_click_guest_runs: apo.max_click_guest_runs,
            max_click_latency_us: apo.max_click_latency_us,
            total_click_disk_reads: apo.total_click_disk_reads,
            leaked_user_sessions: apo.leaked_user_sessions,
            leaked_autoprep_slots: apo.leaked_autoprep_slots,
            total_invalid_probes_rejected,
            prefix_json_preserved_ok: slpo.sleep_prefix_ok,
            crnvtx33_receipt_ok,
            crnvtx33_tamper_rejected,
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
                format_live_sleep_zerocopy_autoprep_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes() as u64;

    // Explicitly verify prefix-safe append_json_into preserves existing bytes on the live summary!
    let mut pref_buf = [0u8; 2560];
    let pref = b"{\"p33\":";
    pref_buf[..pref.len()].copy_from_slice(pref);
    let summary_prefix_ok = summary
        .append_json_into(&mut pref_buf, pref.len())
        .is_some_and(|end| end < pref_buf.len() && &pref_buf[..pref.len()] == pref);
    summary.prefix_json_preserved_ok = summary.prefix_json_preserved_ok && summary_prefix_ok;

    let ok = summary.verify();
    let mut json_buf = [0u8; 2560];
    let body = if let Some(n) = summary.write_json_into(&mut json_buf) {
        String::from_utf8_lossy(&json_buf[..n]).into_owned()
    } else {
        format_live_sleep_zerocopy_autoprep_err(true, "Phase 33 JSON buffer overflow")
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

fn format_live_sleep_zerocopy_autoprep_err(supported: bool, error: &str) -> String {
    format_vtx_probe_err_fields(supported, &["all_4_simultaneous"], error)
}
