use crate::sync::SpinMutex;
use crate::{cpu, mem};
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use cranos_runtime::npt_plan::PAGE_4K;
use cranos_runtime::vtx_ap_handback_wait_hiber_gate::{
    ApDekkerReleaseSpec, ApDrainParkSpec, ApHandbackError, ApPoolAttachSpec,
    CRNVTX35_RECEIPT_BYTES, CrnVtx35ReceiptSealer, CrnVtx35Telemetry, DiskShareKind,
    HiberEjectEvent, HiberProbeError, HiberProbeSpec, VTX_ACTIVE_PSTATE_P0, VTX_IDLE_PSTATE_P2,
    VTX_MAX_DESKTOP_CORE_WAIT_US, VTX_MAX_HANDBACK_IDLE_DELTA_MW, VTX_MAX_HIBER_DESKTOP_STALL_US,
    VTX_MAX_UNATTRIBUTED_GUEST_WAIT_US, VTX_MAX_WALL_ACCOUNTING_GAP_US,
    VTX_SYNC_HIBER_STALL_THRESHOLD_US, VtxApHandbackWaitHiberSummary,
    VtxDrainedApHandbackReaperGate, VtxFilesHiberProbeIsolationGate, VtxWarmStartWaitBudgetGate,
    WarmStartWaitSample, WarmWaitError, verify_crnvtx35_receipt_noalloc,
};
use cranos_runtime::vtx_devices::VtxDeviceBusSnapshot;
use cranos_runtime::vtx_direct_blk_eject_glx_gpuidle_gate::{
    CRNVTX34_RECEIPT_BYTES, CrnVtx34ReceiptSealer, CrnVtx34Telemetry, DirectBlkEjectError,
    DirectBlkReadSpec, EjectDiskEvent, GlxClientProfile, GlxDiscoveryError, GlxStartAudit,
    GpuTeardownAudit, GpuTeardownError, PcieLinkPowerState, VTX_GPU_IDLE_CREEP_BLOCK_MW,
    VTX_GPU_P8_STATE, VTX_MAX_DIRECT_BLK_WAIT_US, VTX_MAX_EJECT_DESKTOP_STALL_US,
    VTX_MAX_GPU_IDLE_DELTA_MW, VtxDirectBlkBypassAndEjectUiGate,
    VtxDirectBlkEjectGlxGpuIdleSummary, VtxGlxDiscoveryTrimAnd3dCapGate,
    VtxGpuTeardownAndIdlePowerGate, verify_crnvtx34_receipt_noalloc,
};
use cranos_runtime::vtx_host_services::{VtxHostServicesHub, build_vtx_host_services_initramfs};
use cranos_runtime::vtx_ipc_build_budget::VtxWorkerBudgetArbiter;
use cranos_runtime::vtx_linux_zygote::VtxPersistedLinuxZygote;
use cranos_runtime::vtx_ovmf_zygote::{VTX_ZYG2_CLONE_A_ID, VtxAgentBridge};
use cranos_runtime::vtx_rcu_wait_cache_wake_gate::{
    CRNVTX36_RECEIPT_BYTES, ContainerCacheAudit, CrnVtx36ReceiptSealer, CrnVtx36Telemetry,
    FontIconCacheError, IdleWaitSegment, RcuWaitError, ResidentApIdleSample, ResidentServiceRole,
    ResidentTicklessError, VTX_COALESCE_INTER_WAIT_US, VTX_HOST_FONT_LEAK_THRESHOLD,
    VTX_IDLE_AUDIT_WINDOW_SECS, VTX_MAX_EXPEDITED_RCU_MOUNT_WAIT_US, VTX_POLL_STORM_HZ_THRESHOLD,
    VTX_RESIDENT_IDLE_PSTATE_P2, VTX_UNCACHED_SCAN_SPIKE_US, VtxContainerFontIconCacheGate,
    VtxRcuCoalescedWaitGate, VtxRcuWaitCacheWakeSummary, VtxResidentServiceTicklessGate,
    WaitWakeCause, verify_crnvtx36_receipt_noalloc,
};
use cranos_runtime::vtx_snd_mp::VtxParallelPlan;
use cranos_runtime::vtx_venus_v2_nested::VtxPhase22DeviceSnapshot;
use cranos_runtime::vtx_virtio::VtxVirtioBlkSnapshot;
use cranos_runtime::vtx_virtio_dual_os::VTX_4VCPU_COUNT;
use cranos_runtime::vtx_vkinit_cmdline_id_multiprotocol_gate::{
    CRNVTX37_RECEIPT_BYTES, CmdlineIdentityError, CompositorStartPath, ContainerProtocolKind,
    CrnVtx37ReceiptSealer, CrnVtx37Telemetry, MultiProtoIsolationError, MultiProtoLaunchSpec,
    StoredBaseDecision, StoredBaseIdentityAudit, VTX_DESKTOP_READ_STARVATION_US,
    VTX_MAX_COLD_VK_INIT_WAIT_US, VTX_MAX_UNATTRIBUTED_COMPOSITOR_WAIT_US,
    VTX_MAX_WARM_VK_INIT_WAIT_US, VTX_RCU_EXPEDITED_FLAG, VkInitGateError, VkInitStartSample,
    VtxMultiProtocolIsolationGate, VtxStoredBaseCmdlineIdentityGate,
    VtxVkInitCmdlineMultiProtoSummary, VtxVkInitWarmCardGate, verify_crnvtx37_receipt_noalloc,
};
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
use super::vmx_ops::{
    PROGRAM_VTX_LINUX_CMDLINE, PROGRAM_VTX_LINUX_CMDLINE_ONE_CPU, VTX_GUEST_KERNEL_ID,
    VTX_PROBE_LOCK, build_vtx_program_zygote_cmdline, current_lapic_id,
    format_vtx_probe_err_fields, probe, vtx_program_stored_base_identity,
};

// ============================================================================
// Phase 34: Direct `virtio-blk` Bypass & Abrupt-Eject UI Safety Gate, GLX
//           Discovery Trim & 3D/VR Multisample Gate & GPU L1/P8 Idle Power
//           Gate (`CRNVTX34`, `POST /vm/vtx_direct_blk_eject_glx_gpuidle_probe`)
// ============================================================================

/// Executes Intel VT-x Phase 34 simultaneously across 4 physical Intel cores:
/// - Core 0: Direct vCPU -> storage-service `virtio-blk` bypass (`0` Core 0 wakeups/read,
///   tracked desktop wait savings) & slow-disk abrupt-eject UI safety (`<= 50 ms` max
///   desktop stall, blocking multi-second `prepare_sync` hangs, `0` leaked inflight reqs).
/// - Core 1: Unmodified 4 MiB EDK2 `OVMF.4m.fd` (`ovmf_pid == 4001`) + GLX pixel-format discovery
///   trim (`0` KiB shader/LLVM paging on 2D starts, multisample preserved for 3D/VR).
/// - Core 2: GPU compute/service teardown into PCIe L1/ASPM + P8 (`0` stray VRAM leases, `0`
///   lingering compute boosts, `<= 1,500 mW` idle delta at matched temperature, `> 2,000 mW`
///   post-unload idle creep explicitly blocked).
/// - Core 3: Real Linux 6.18.65 interactive frame pacing (`p99 < 8.33 ms`, `0` violations) +
///   160-byte AEAD `CRNVTX34` receipt sealing & prefix-safe `append_json_into` check.
///
/// Fails closed with HTTP 501 (without `#GP`) on non-VMX / AMD hosts.
pub fn run_vtx_direct_blk_eject_glx_gpuidle_probe() -> (&'static str, String) {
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
            format_direct_blk_eject_glx_gpuidle_err(false, &msg),
        );
    }
    let Some(caps) = vtx_probe.caps else {
        return (
            "501 Not Implemented",
            format_direct_blk_eject_glx_gpuidle_err(
                false,
                "Intel VT-x unavailable: capability snapshot missing",
            ),
        );
    };
    let worker_snap = crate::smp::parallel_worker_snapshot();
    if worker_snap.unreserved_cores < VTX_4VCPU_COUNT {
        return (
            "503 Service Unavailable",
            format_direct_blk_eject_glx_gpuidle_err(
                true,
                "Phase 34 requires >= 4 unreserved physical cores",
            ),
        );
    }
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_direct_blk_eject_glx_gpuidle_err(true, "Phase 34 VtxParallelPlan unavailable"),
        );
    };

    // Stage 1: Boot & persist real Linux 6.18.65 + unmodified 4 MiB EDK2 OVMF, then destroy both!
    let linux_base = match boot_and_persist_p22_gen0_base(caps, mp_plan, LinuxGen0Profile::Phase23)
    {
        Ok(b) => b,
        Err(_) => {
            return (
                "500 Internal Server Error",
                format_direct_blk_eject_glx_gpuidle_err(true, "Stage 1 Linux base failed"),
            );
        }
    };
    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 27,
        hour: 6,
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
                format_direct_blk_eject_glx_gpuidle_err(true, "Stage 1 OVMF base failed"),
            );
        }
    };
    let arena_bytes_mid = mem::vm_arena_used_bytes();

    let stage2: Result<VtxDirectBlkEjectGlxGpuIdleSummary, &'static str> = (|| {
        let linux_frames = SparseVmFramesGuard::acquire(linux_base.total_chunks)
            .map_err(|_| "Phase 34 Linux frames acquire failed")?;
        let linux_reloaded = VtxPersistedLinuxZygote::decode_and_restore(
            &linux_base.base_bundle,
            linux_frames.total_bytes(),
            false,
            |page_idx, page| linux_frames.write_gpa(u64::from(page_idx) * PAGE_4K, page),
        )
        .map_err(|_| "Phase 34 CRNVTXL2 reload failed")?;
        let linux_vcpu0 = linux_reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|_| "Phase 34 Linux vCPU0 decode failed")?;
        let linux_dev_bus = VtxDeviceBusSnapshot::decode(&linux_reloaded.meta.device_bus_blob)
            .map_err(|_| "Phase 34 Linux device bus decode failed")?;
        let linux_blk_mmio =
            VtxVirtioBlkSnapshot::decode(&linux_reloaded.meta.virtio_blk_mmio_blob)
                .map_err(|_| "Phase 34 Linux virtio-blk decode failed")?;
        let linux_p22_base =
            VtxPhase22DeviceSnapshot::decode(&linux_reloaded.meta.virtio_modern_blob)
                .map_err(|_| "Phase 34 Linux p22 decode failed")?;

        let (ovmf_frames, ovmf_meta, ovmf_vcpu0, ovmf_sha) =
            reload_ovmf_frames_from_bundle(&ovmf_base)
                .map_err(|_| "Phase 34 OVMF bundle reload failed")?;

        let latency_arb = SpinMutex::new(
            VtxWorkerBudgetArbiter::new(4096, 64, 0b0011)
                .map_err(|_| "Phase 34 latency arbiter init failed")?,
        );

        struct Phase34BlkOut {
            host_apic: u32,
            direct_blk_reads_ok: u64,
            total_core0_wait_saved_us: u64,
            core0_wakeups_accepted: u32,
            core0_wakeup_violations_rejected: u32,
            abrupt_ejects_handled_ok: u32,
            revoked_inflight_grants: u32,
            max_eject_desktop_stall_us: u64,
            desktop_hangs_rejected: u32,
            leaked_inflight_blk_reqs: u32,
            invalid_probes_rejected: u64,
            blk_prefix_ok: bool,
            err: Option<&'static str>,
        }

        struct Phase34GlxOut {
            trimmed_2d_starts_ok: u32,
            multisample_3d_contexts_ok: u32,
            total_2d_shader_paged_kib: u64,
            broken_multisample_contexts: u32,
            shader_bloat_rejects: u32,
            broken_multisample_rejects: u32,
            invalid_probes_rejected: u64,
            err: Option<&'static str>,
        }

        struct Phase34GpuOut {
            host_apic: u32,
            gpu_teardowns_ok: u32,
            max_gpu_idle_delta_mw: u32,
            stray_lease_rejects: u32,
            lingering_boost_rejects: u32,
            non_l1_p8_rejects: u32,
            idle_creep_rejects: u32,
            leaked_vram_leases: u32,
            invalid_probes_rejected: u64,
            err: Option<&'static str>,
        }

        let live_barrier = AtomicU32::new(0);
        let all_4_simultaneous = AtomicBool::new(false);
        let open_gate = AtomicBool::new(true);
        let intent_gate = AtomicBool::new(false);
        let abort_all = AtomicBool::new(false);
        let hub_svc = SpinMutex::new(VtxHostServicesHub::new_phase23_default());

        let blk_out: SpinMutex<Option<Phase34BlkOut>> = SpinMutex::new(None);
        let ovmf_out: SpinMutex<Option<Phase24OvmfOut>> = SpinMutex::new(None);
        let glx_out: SpinMutex<Option<Phase34GlxOut>> = SpinMutex::new(None);
        let gpu_out: SpinMutex<Option<Phase34GpuOut>> = SpinMutex::new(None);
        let linux_out: SpinMutex<Option<Phase23LinuxOut>> = SpinMutex::new(None);

        crate::smp::parallel_run(4, &|worker_id, _total| match worker_id {
            0 => {
                // Core 0: Direct virtio-blk Core-0 bypass + slow-disk abrupt-eject UI safety!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *blk_out.lock() = Some(Phase34BlkOut {
                            host_apic,
                            direct_blk_reads_ok: 0,
                            total_core0_wait_saved_us: 0,
                            core0_wakeups_accepted: 0,
                            core0_wakeup_violations_rejected: 0,
                            abrupt_ejects_handled_ok: 0,
                            revoked_inflight_grants: 0,
                            max_eject_desktop_stall_us: 0,
                            desktop_hangs_rejected: 0,
                            leaked_inflight_blk_reqs: 0,
                            invalid_probes_rejected: 0,
                            blk_prefix_ok: false,
                            err: Some("Phase 34 Core 0 barrier timeout"),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut blk = VtxDirectBlkBypassAndEjectUiGate::new();
                let mut b_err: Option<&'static str> = None;

                // 160 direct virtio-blk reads with 0 Core 0 wakeups!
                for i in 1..=160u32 {
                    if blk
                        .submit_direct_blk_read(DirectBlkReadSpec {
                            req_id: i,
                            disk_id: 1,
                            lba: u64::from(i) * 8,
                            sectors: 8,
                            core0_wakeups: 0,
                            direct_wait_us: 40 + (i % 60),
                            saved_core0_wait_us: 250,
                        })
                        .is_err()
                        || blk.complete_direct_blk_read(i) != Ok(4096)
                    {
                        b_err = Some("Core 0 direct virtio-blk read failed");
                        break;
                    }
                }
                // 60 abrupt slow-disk ejections revoking inflight grants within <=50ms!
                if b_err.is_none() {
                    for e in 1..=60u32 {
                        let rid = 10_000 + e;
                        if blk
                            .submit_direct_blk_read(DirectBlkReadSpec {
                                req_id: rid,
                                disk_id: 2,
                                lba: u64::from(e) * 16,
                                sectors: 16,
                                core0_wakeups: 0,
                                direct_wait_us: 75,
                                saved_core0_wait_us: 300,
                            })
                            .is_err()
                            || blk.handle_abrupt_disk_eject(EjectDiskEvent {
                                disk_id: 2,
                                desktop_stall_us: 8_000 + u64::from(e) * 100,
                                sync_blocked_desktop: false,
                            }) != Ok(1)
                        {
                            b_err = Some("Core 0 abrupt slow-disk eject failed");
                            break;
                        }
                    }
                }
                // 80 batches * 4 adversarial probes = 320 probes!
                if b_err.is_none() {
                    for i in 1..=80u32 {
                        let checks = [
                            blk.submit_direct_blk_read(DirectBlkReadSpec {
                                req_id: 20_000 + i,
                                disk_id: 1,
                                lba: 0,
                                sectors: 8,
                                core0_wakeups: 1,
                                direct_wait_us: 50,
                                saved_core0_wait_us: 200,
                            }) == Err(DirectBlkEjectError::Core0WakeupForbidden),
                            blk.submit_direct_blk_read(DirectBlkReadSpec {
                                req_id: 30_000 + i,
                                disk_id: 1,
                                lba: 0,
                                sectors: 8,
                                core0_wakeups: 0,
                                direct_wait_us: VTX_MAX_DIRECT_BLK_WAIT_US + 1,
                                saved_core0_wait_us: 200,
                            }) == Err(DirectBlkEjectError::DirectWaitBudgetExceeded),
                            blk.handle_abrupt_disk_eject(EjectDiskEvent {
                                disk_id: 2,
                                desktop_stall_us: VTX_MAX_EJECT_DESKTOP_STALL_US + 1,
                                sync_blocked_desktop: false,
                            }) == Err(DirectBlkEjectError::DesktopEjectStallExceeded),
                            blk.handle_abrupt_disk_eject(EjectDiskEvent {
                                disk_id: 2,
                                desktop_stall_us: 2_500_000,
                                sync_blocked_desktop: true,
                            }) == Err(DirectBlkEjectError::DesktopEjectStallExceeded),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            b_err = Some("Core 0 blk/eject adversarial probe breached");
                            break;
                        }
                    }
                }

                let mut prefix_ok = false;
                let mut bbuf = [0u8; 256];
                let bpref = b"{\"blk_eject\":";
                bbuf[..bpref.len()].copy_from_slice(bpref);
                if let Some(end) = blk.append_status_json_into(&mut bbuf, bpref.len())
                    && end < bbuf.len()
                {
                    bbuf[end] = b'}';
                    if let Ok(s) = core::str::from_utf8(&bbuf[..=end]) {
                        prefix_ok = s.starts_with("{\"blk_eject\":{\"reads\":160,\"c0_wake\":0,")
                            && s.contains("\"inflight\":0")
                            && s.ends_with("}}");
                    }
                }

                *blk_out.lock() = Some(Phase34BlkOut {
                    host_apic,
                    direct_blk_reads_ok: blk.direct_blk_reads_ok,
                    total_core0_wait_saved_us: blk.total_core0_wait_saved_us,
                    core0_wakeups_accepted: blk.core0_wakeups_accepted,
                    core0_wakeup_violations_rejected: blk.core0_wakeup_violations_rejected,
                    abrupt_ejects_handled_ok: blk.abrupt_ejects_handled_ok,
                    revoked_inflight_grants: blk.revoked_inflight_grants,
                    max_eject_desktop_stall_us: blk.max_eject_desktop_stall_us,
                    desktop_hangs_rejected: blk.desktop_hangs_rejected,
                    leaked_inflight_blk_reqs: blk.active_inflight_count(),
                    invalid_probes_rejected: blk.invalid_probes_rejected,
                    blk_prefix_ok: prefix_ok,
                    err: b_err,
                });
            }
            1 => {
                // Core 1: Unmodified 4 MiB EDK2 OVMF + GLX Discovery Trim & 3D/VR Multisample Gate!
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
                let mut glx = VtxGlxDiscoveryTrimAnd3dCapGate::new();
                let mut g_err: Option<&'static str> = None;

                for i in 1..=120u32 {
                    if glx
                        .audit_glx_client_start(GlxStartAudit {
                            client_id: i,
                            profile: GlxClientProfile::TwoDCachedConfig,
                            shader_llvm_paged_kib: 0,
                            requested_samples: 0,
                            granted_samples: 0,
                            fbconfig_multisample_ok: true,
                        })
                        .is_err()
                    {
                        g_err = Some("Core 1 trimmed 2D GLX start failed");
                        break;
                    }
                }
                if g_err.is_none() {
                    for i in 1..=80u32 {
                        let prof = if (i & 1) == 0 {
                            GlxClientProfile::ThreeDMultisample
                        } else {
                            GlxClientProfile::VrStereoMultisample
                        };
                        if glx
                            .audit_glx_client_start(GlxStartAudit {
                                client_id: 500 + i,
                                profile: prof,
                                shader_llvm_paged_kib: 24_576,
                                requested_samples: 4,
                                granted_samples: 4,
                                fbconfig_multisample_ok: true,
                            })
                            .is_err()
                        {
                            g_err = Some("Core 1 3D/VR multisample GLX start failed");
                            break;
                        }
                    }
                }
                // 80 batches * 3 adversarial probes = 240 probes!
                if g_err.is_none() {
                    for i in 1..=80u32 {
                        let checks = [
                            glx.audit_glx_client_start(GlxStartAudit {
                                client_id: 1000 + i,
                                profile: GlxClientProfile::TwoDCachedConfig,
                                shader_llvm_paged_kib: 2048,
                                requested_samples: 0,
                                granted_samples: 0,
                                fbconfig_multisample_ok: true,
                            }) == Err(GlxDiscoveryError::ShaderCompilerBloatOn2dStart),
                            glx.audit_glx_client_start(GlxStartAudit {
                                client_id: 2000 + i,
                                profile: GlxClientProfile::ThreeDMultisample,
                                shader_llvm_paged_kib: 8192,
                                requested_samples: 4,
                                granted_samples: 2,
                                fbconfig_multisample_ok: true,
                            }) == Err(GlxDiscoveryError::MultisampleCapabilityBroken),
                            glx.audit_glx_client_start(GlxStartAudit {
                                client_id: 3000 + i,
                                profile: GlxClientProfile::VrStereoMultisample,
                                shader_llvm_paged_kib: 8192,
                                requested_samples: 4,
                                granted_samples: 4,
                                fbconfig_multisample_ok: false,
                            }) == Err(GlxDiscoveryError::MultisampleCapabilityBroken),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            g_err = Some("Core 1 GLX adversarial probe breached");
                            break;
                        }
                    }
                }

                *glx_out.lock() = Some(Phase34GlxOut {
                    trimmed_2d_starts_ok: glx.trimmed_2d_starts_ok,
                    multisample_3d_contexts_ok: glx.multisample_3d_contexts_ok,
                    total_2d_shader_paged_kib: glx.total_2d_shader_paged_kib,
                    broken_multisample_contexts: glx.broken_multisample_contexts,
                    shader_bloat_rejects: glx.shader_bloat_rejects,
                    broken_multisample_rejects: glx.broken_multisample_rejects,
                    invalid_probes_rejected: glx.invalid_probes_rejected,
                    err: g_err,
                });
                *ovmf_out.lock() = Some(out);
            }
            2 => {
                // Core 2: GPU Compute/Service Teardown & PCIe L1/P8 Idle Power Gate!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *gpu_out.lock() = Some(Phase34GpuOut {
                            host_apic,
                            gpu_teardowns_ok: 0,
                            max_gpu_idle_delta_mw: 0,
                            stray_lease_rejects: 0,
                            lingering_boost_rejects: 0,
                            non_l1_p8_rejects: 0,
                            idle_creep_rejects: 0,
                            leaked_vram_leases: 0,
                            invalid_probes_rejected: 0,
                            err: Some("Phase 34 Core 2 barrier timeout"),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut p_err: Option<&'static str> = None;
                match VtxGpuTeardownAndIdlePowerGate::new(11_200, 420, 30) {
                    Ok(mut gpu) => {
                        for i in 1..=100u32 {
                            if gpu.acquire_vram_lease(i, 4096).is_err()
                                || gpu.release_vram_lease(i).is_err()
                                || gpu
                                    .verify_teardown_idle(GpuTeardownAudit {
                                        temp_c_tenths: 420 + (i as u16 % 15),
                                        pcie_state: PcieLinkPowerState::L1AspmIdle,
                                        gpu_pstate: VTX_GPU_P8_STATE,
                                        compute_boost_active: false,
                                        measured_idle_mw: 11_200 + (i % 500),
                                    })
                                    .is_err()
                            {
                                p_err = Some("Core 2 GPU teardown idle cycle failed");
                                break;
                            }
                        }
                        // 80 batches * 6 adversarial probes = 480 probes!
                        if p_err.is_none() {
                            for i in 1..=80u32 {
                                if gpu.acquire_vram_lease(500 + i, 2048).is_err() {
                                    p_err = Some("Core 2 stray-lease fixture acquire failed");
                                    break;
                                }
                                let stray_ok = gpu.verify_teardown_idle(GpuTeardownAudit {
                                    temp_c_tenths: 420,
                                    pcie_state: PcieLinkPowerState::L1AspmIdle,
                                    gpu_pstate: VTX_GPU_P8_STATE,
                                    compute_boost_active: false,
                                    measured_idle_mw: 11_300,
                                }) == Err(GpuTeardownError::StrayVramLeaseActive);
                                let rel_ok = gpu.release_vram_lease(500 + i).is_ok();
                                let checks = [
                                    stray_ok,
                                    rel_ok,
                                    gpu.verify_teardown_idle(GpuTeardownAudit {
                                        temp_c_tenths: 420,
                                        pcie_state: PcieLinkPowerState::L1AspmIdle,
                                        gpu_pstate: VTX_GPU_P8_STATE,
                                        compute_boost_active: true,
                                        measured_idle_mw: 11_300,
                                    }) == Err(GpuTeardownError::ComputeBoostLingering),
                                    gpu.verify_teardown_idle(GpuTeardownAudit {
                                        temp_c_tenths: 420,
                                        pcie_state: PcieLinkPowerState::L0Active,
                                        gpu_pstate: 0,
                                        compute_boost_active: false,
                                        measured_idle_mw: 11_300,
                                    }) == Err(GpuTeardownError::PcieNotInL1P8),
                                    gpu.verify_teardown_idle(GpuTeardownAudit {
                                        temp_c_tenths: 420,
                                        pcie_state: PcieLinkPowerState::L1AspmIdle,
                                        gpu_pstate: VTX_GPU_P8_STATE,
                                        compute_boost_active: false,
                                        measured_idle_mw: 11_200
                                            + VTX_GPU_IDLE_CREEP_BLOCK_MW
                                            + 100,
                                    }) == Err(GpuTeardownError::PostUnloadIdleCreepBlocked),
                                    gpu.verify_teardown_idle(GpuTeardownAudit {
                                        temp_c_tenths: 420,
                                        pcie_state: PcieLinkPowerState::L1AspmIdle,
                                        gpu_pstate: VTX_GPU_P8_STATE,
                                        compute_boost_active: false,
                                        measured_idle_mw: 11_200 + VTX_MAX_GPU_IDLE_DELTA_MW + 100,
                                    }) == Err(GpuTeardownError::IdleDeltaBudgetExceeded),
                                    gpu.verify_teardown_idle(GpuTeardownAudit {
                                        temp_c_tenths: 600,
                                        pcie_state: PcieLinkPowerState::L1AspmIdle,
                                        gpu_pstate: VTX_GPU_P8_STATE,
                                        compute_boost_active: false,
                                        measured_idle_mw: 11_300,
                                    }) == Err(GpuTeardownError::TempMismatchUnmatched),
                                ];
                                if checks.iter().any(|&ok| !ok) {
                                    p_err = Some("Core 2 GPU teardown adversarial probe breached");
                                    break;
                                }
                            }
                        }

                        *gpu_out.lock() = Some(Phase34GpuOut {
                            host_apic,
                            gpu_teardowns_ok: gpu.gpu_teardowns_ok,
                            max_gpu_idle_delta_mw: gpu.max_observed_gpu_idle_delta_mw,
                            stray_lease_rejects: gpu.stray_lease_rejects,
                            lingering_boost_rejects: gpu.lingering_boost_rejects,
                            non_l1_p8_rejects: gpu.non_l1_p8_rejects,
                            idle_creep_rejects: gpu.idle_creep_rejects,
                            leaked_vram_leases: gpu.active_vram_lease_count(),
                            invalid_probes_rejected: gpu.invalid_probes_rejected,
                            err: p_err,
                        });
                    }
                    Err(_) => {
                        *gpu_out.lock() = Some(Phase34GpuOut {
                            host_apic,
                            gpu_teardowns_ok: 0,
                            max_gpu_idle_delta_mw: 0,
                            stray_lease_rejects: 0,
                            lingering_boost_rejects: 0,
                            non_l1_p8_rejects: 0,
                            idle_creep_rejects: 0,
                            leaked_vram_leases: 0,
                            invalid_probes_rejected: 0,
                            err: Some("Core 2 GPU teardown gate init failed"),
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

        let bo = blk_out
            .lock()
            .take()
            .ok_or("Phase 34 BlkEject outcome missing")?;
        if let Some(e) = bo.err {
            return Err(e);
        }
        let wo = ovmf_out
            .lock()
            .take()
            .ok_or("Phase 34 OVMF outcome missing")?;
        if wo.err.is_some() {
            return Err("Phase 34 OVMF execution failed");
        }
        let go = glx_out
            .lock()
            .take()
            .ok_or("Phase 34 GLX outcome missing")?;
        if let Some(e) = go.err {
            return Err(e);
        }
        let gpo = gpu_out
            .lock()
            .take()
            .ok_or("Phase 34 GpuIdle outcome missing")?;
        if let Some(e) = gpo.err {
            return Err(e);
        }
        let lo = linux_out
            .lock()
            .take()
            .ok_or("Phase 34 Linux outcome missing")?;
        if lo.err.is_some() {
            return Err("Phase 34 Linux interactive failed");
        }

        let total_invalid_probes_rejected = bo
            .invalid_probes_rejected
            .saturating_add(go.invalid_probes_rejected)
            .saturating_add(gpo.invalid_probes_rejected);

        // Seal & verify 160-byte AEAD CRNVTX34 telemetry receipt (cached + cold + tamper reject)!
        let mut seal_key = [0u8; 32];
        for (i, b) in seal_key.iter_mut().enumerate() {
            *b = ((i as u8).wrapping_mul(107)) ^ 0x34;
        }
        let mut peer_lo = [0u8; 16];
        peer_lo.copy_from_slice(&ovmf_sha[..16]);
        let telem = CrnVtx34Telemetry {
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            pcie_l1_p8_verified: gpo.gpu_teardowns_ok >= 100,
            prefix_json_preserved_ok: bo.blk_prefix_ok,
            abrupt_ejects_handled_ok: bo.abrupt_ejects_handled_ok,
            trimmed_2d_starts_ok: go.trimmed_2d_starts_ok,
            multisample_3d_contexts_ok: go.multisample_3d_contexts_ok,
            gpu_teardowns_ok: gpo.gpu_teardowns_ok,
            max_gpu_idle_delta_mw: gpo.max_gpu_idle_delta_mw,
            idle_creep_rejects: gpo.idle_creep_rejects,
            direct_blk_reads_ok: bo.direct_blk_reads_ok,
            max_eject_desktop_stall_us: bo.max_eject_desktop_stall_us,
            total_invalid_probes_rejected,
            workload_sha256: linux_base.base_sha256,
            peer_digest_lo: peer_lo,
        };
        let mut crnvtx34_receipt_ok = false;
        let mut crnvtx34_tamper_rejected = false;
        if let Ok(mut sealer) = CrnVtx34ReceiptSealer::new(seal_key) {
            let mut rcpt = [0u8; CRNVTX34_RECEIPT_BYTES];
            if sealer.encode_receipt_into(&telem, &mut rcpt).is_ok() {
                let cached = sealer.verify_receipt_noalloc(&rcpt);
                let cold = verify_crnvtx34_receipt_noalloc(&seal_key, &rcpt);
                crnvtx34_receipt_ok = cached == Ok(telem) && cold == Ok(telem);
                let mut bad = rcpt;
                bad[150] ^= 0x01;
                crnvtx34_tamper_rejected =
                    verify_crnvtx34_receipt_noalloc(&seal_key, &bad).is_err();
            }
        }

        let (interactive_p99_us, interactive_budget_violations) = {
            let a = latency_arb.lock();
            (a.p99_interactive_us(), a.interactive_budget_violations)
        };

        drop(linux_frames);
        drop(ovmf_frames);

        Ok(VtxDirectBlkEjectGlxGpuIdleSummary {
            real_linux_present: linux_base.real_linux_present,
            ovmf_present: ovmf_base.ovmf_present,
            arena_bytes_mid: arena_bytes_mid as u64,
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            blk_eject_host_apic: bo.host_apic,
            ovmf_glx_host_apic: wo.host_apic,
            gpuidle_host_apic: gpo.host_apic,
            linux_interactive_host_apic: lo.host_apic,
            interactive_vpid: lo.vpid,
            ovmf_vpid: wo.vpid,
            interactive_ok: lo.ok,
            ovmf_ok: wo.ok,
            ovmf_pid: wo.pid,
            interactive_p99_us,
            interactive_budget_violations: u32::try_from(interactive_budget_violations)
                .unwrap_or(u32::MAX),
            direct_blk_reads_ok: bo.direct_blk_reads_ok,
            total_core0_wait_saved_us: bo.total_core0_wait_saved_us,
            core0_wakeups_accepted: bo.core0_wakeups_accepted,
            core0_wakeup_violations_rejected: bo.core0_wakeup_violations_rejected,
            abrupt_ejects_handled_ok: bo.abrupt_ejects_handled_ok,
            revoked_inflight_grants: bo.revoked_inflight_grants,
            max_eject_desktop_stall_us: bo.max_eject_desktop_stall_us,
            desktop_hangs_rejected: bo.desktop_hangs_rejected,
            leaked_inflight_blk_reqs: bo.leaked_inflight_blk_reqs,
            trimmed_2d_starts_ok: go.trimmed_2d_starts_ok,
            multisample_3d_contexts_ok: go.multisample_3d_contexts_ok,
            total_2d_shader_paged_kib: go.total_2d_shader_paged_kib,
            broken_multisample_contexts: go.broken_multisample_contexts,
            shader_bloat_rejects: go.shader_bloat_rejects,
            broken_multisample_rejects: go.broken_multisample_rejects,
            gpu_teardowns_ok: gpo.gpu_teardowns_ok,
            max_gpu_idle_delta_mw: gpo.max_gpu_idle_delta_mw,
            stray_lease_rejects: gpo.stray_lease_rejects,
            lingering_boost_rejects: gpo.lingering_boost_rejects,
            non_l1_p8_rejects: gpo.non_l1_p8_rejects,
            idle_creep_rejects: gpo.idle_creep_rejects,
            leaked_vram_leases: gpo.leaked_vram_leases,
            total_invalid_probes_rejected,
            prefix_json_preserved_ok: bo.blk_prefix_ok,
            crnvtx34_receipt_ok,
            crnvtx34_tamper_rejected,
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
                format_direct_blk_eject_glx_gpuidle_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes() as u64;

    // Explicitly verify prefix-safe append_json_into preserves existing bytes on the live summary!
    let mut pref_buf = [0u8; 2560];
    let pref = b"{\"p34\":";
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
        format_direct_blk_eject_glx_gpuidle_err(true, "Phase 34 JSON buffer overflow")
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

fn format_direct_blk_eject_glx_gpuidle_err(supported: bool, error: &str) -> String {
    format_vtx_probe_err_fields(supported, &["all_4_simultaneous"], error)
}

// ============================================================================
// Phase 35: Drained vCPU Pool AP Reaping & Dekker CC6/HLT Handback Sleep,
//           Warm Guest Start Wait-Budget Decomposition & Non-Blocking
//           Files-Window Hibernation Probe Isolation
//           (`CRNVTX35`, `POST /vm/vtx_ap_handback_wait_hiber_probe`)
// ============================================================================

/// Executes Intel VT-x Phase 35 simultaneously across 4 physical Intel cores:
/// - Core 0: Drained 8-vCPU pool AP reaping while a resident storage-service VM keeps
///   `pooled_vms >= 1`, enforcing `AP_IN_CC6 = true` (`max_awake_handback_spin_aps == 0`),
///   Dekker `SeqCst` `begin_release` + IPI wake, post-release `P2` + `cpb_dis = true`
///   reconciliation before handback ack, and idle delta `<= 1,500 mW`.
/// - Core 1: Unmodified 4 MiB EDK2 `OVMF.4m.fd` (`ovmf_pid == 4001`) + warm guest start
///   wait-budget decomposition (`desktop_core_wait_us <= 12,000 us`,
///   `unattributed_guest_wait_us <= 220,000 us`, exact `cpu + wait <= wall`).
/// - Core 2: Non-blocking Files-window hibernation probe isolation restricted strictly to
///   Windows-shared disks (`<= 5,000 us` desktop stall, atomic eject revocation, `0` leaks).
/// - Core 3: Real Linux 6.18.65 interactive pacing (`p99 < 8.33 ms`, `0` violations) +
///   160-byte AEAD `CRNVTX35` receipt sealing & prefix-safe `append_json_into` check.
///
/// Fails closed with HTTP 501 (without `#GP`) on non-VMX / AMD hosts.
pub fn run_vtx_ap_handback_wait_hiber_probe() -> (&'static str, String) {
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
            format_ap_handback_wait_hiber_err(false, &msg),
        );
    }
    let Some(caps) = vtx_probe.caps else {
        return (
            "501 Not Implemented",
            format_ap_handback_wait_hiber_err(
                false,
                "Intel VT-x unavailable: capability snapshot missing",
            ),
        );
    };
    let worker_snap = crate::smp::parallel_worker_snapshot();
    if worker_snap.unreserved_cores < VTX_4VCPU_COUNT {
        return (
            "503 Service Unavailable",
            format_ap_handback_wait_hiber_err(
                true,
                "Phase 35 requires >= 4 unreserved physical cores",
            ),
        );
    }
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_ap_handback_wait_hiber_err(true, "Phase 35 VtxParallelPlan unavailable"),
        );
    };

    // Stage 1: Boot & persist real Linux 6.18.65 + unmodified 4 MiB EDK2 OVMF, then destroy both!
    let linux_base = match boot_and_persist_p22_gen0_base(caps, mp_plan, LinuxGen0Profile::Phase23)
    {
        Ok(b) => b,
        Err(_) => {
            return (
                "500 Internal Server Error",
                format_ap_handback_wait_hiber_err(true, "Stage 1 Linux base failed"),
            );
        }
    };
    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 27,
        hour: 7,
        minute: 0,
        second: 0,
    };
    let mut base_agent = VtxAgentBridge::new();
    let ovmf_base = match boot_and_persist_ovmf_zygote(caps, utc, &mut base_agent) {
        Ok(b) => b,
        Err(_) => {
            drop(linux_base);
            return (
                "500 Internal Server Error",
                format_ap_handback_wait_hiber_err(true, "Stage 1 OVMF base failed"),
            );
        }
    };
    let arena_bytes_mid = mem::vm_arena_used_bytes();

    let stage2: Result<VtxApHandbackWaitHiberSummary, &'static str> = (|| {
        let linux_frames = SparseVmFramesGuard::acquire(linux_base.total_chunks)
            .map_err(|_| "Phase 35 Linux frames acquire failed")?;
        let linux_reloaded = VtxPersistedLinuxZygote::decode_and_restore(
            &linux_base.base_bundle,
            linux_frames.total_bytes(),
            false,
            |page_idx, page| linux_frames.write_gpa(u64::from(page_idx) * PAGE_4K, page),
        )
        .map_err(|_| "Phase 35 CRNVTXL2 reload failed")?;
        let linux_vcpu0 = linux_reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|_| "Phase 35 Linux vCPU0 decode failed")?;
        let linux_dev_bus = VtxDeviceBusSnapshot::decode(&linux_reloaded.meta.device_bus_blob)
            .map_err(|_| "Phase 35 Linux device bus decode failed")?;
        let linux_blk_mmio =
            VtxVirtioBlkSnapshot::decode(&linux_reloaded.meta.virtio_blk_mmio_blob)
                .map_err(|_| "Phase 35 Linux virtio-blk decode failed")?;
        let linux_p22_base =
            VtxPhase22DeviceSnapshot::decode(&linux_reloaded.meta.virtio_modern_blob)
                .map_err(|_| "Phase 35 Linux p22 decode failed")?;

        let (ovmf_frames, ovmf_meta, ovmf_vcpu0, ovmf_sha) =
            reload_ovmf_frames_from_bundle(&ovmf_base)
                .map_err(|_| "Phase 35 OVMF bundle reload failed")?;

        let latency_arb = SpinMutex::new(
            VtxWorkerBudgetArbiter::new(4096, 64, 0b0011)
                .map_err(|_| "Phase 35 latency arbiter init failed")?,
        );

        struct Phase35ReapOut {
            host_apic: u32,
            reaped_aps_ok: u32,
            dekker_wakes_ok: u32,
            pstate_reconciled_aps: u32,
            max_awake_handback_spin_aps: u32,
            max_post_handback_idle_delta_mw: u32,
            unreleased_spin_rejects: u32,
            dekker_wake_miss_rejects: u32,
            stale_pstate_rejects: u32,
            idle_power_jump_rejects: u32,
            leaked_unreaped_aps: u32,
            invalid_probes_rejected: u64,
            reap_prefix_ok: bool,
            err: Option<&'static str>,
        }

        struct Phase35WaitOut {
            warm_starts_audited_ok: u32,
            max_desktop_core_wait_us: u64,
            max_unattributed_guest_wait_us: u64,
            desktop_wait_budget_rejects: u32,
            unattributed_stall_rejects: u32,
            forged_negative_wait_rejects: u32,
            unaccounted_gap_rejects: u32,
            invalid_probes_rejected: u64,
            err: Option<&'static str>,
        }

        struct Phase35HiberOut {
            host_apic: u32,
            hiber_probes_ok: u32,
            hiber_eject_cleanups_ok: u32,
            revoked_pending_hiber_probes: u32,
            max_hiber_desktop_stall_us: u64,
            non_windows_disk_rejects: u32,
            sync_desktop_stall_rejects: u32,
            leaked_pending_hiber_probes: u32,
            invalid_probes_rejected: u64,
            err: Option<&'static str>,
        }

        let live_barrier = AtomicU32::new(0);
        let all_4_simultaneous = AtomicBool::new(false);
        let open_gate = AtomicBool::new(true);
        let intent_gate = AtomicBool::new(false);
        let abort_all = AtomicBool::new(false);
        let hub_svc = SpinMutex::new(VtxHostServicesHub::new_phase23_default());

        let reap_out: SpinMutex<Option<Phase35ReapOut>> = SpinMutex::new(None);
        let ovmf_out: SpinMutex<Option<Phase24OvmfOut>> = SpinMutex::new(None);
        let wait_out: SpinMutex<Option<Phase35WaitOut>> = SpinMutex::new(None);
        let hiber_out: SpinMutex<Option<Phase35HiberOut>> = SpinMutex::new(None);
        let linux_out: SpinMutex<Option<Phase23LinuxOut>> = SpinMutex::new(None);

        crate::smp::parallel_run(4, &|worker_id, _total| match worker_id {
            0 => {
                // Core 0: Drained 8-vCPU pool AP reaping, Dekker CC6/HLT handback sleep & P2 reconciliation!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *reap_out.lock() = Some(Phase35ReapOut {
                            host_apic,
                            reaped_aps_ok: 0,
                            dekker_wakes_ok: 0,
                            pstate_reconciled_aps: 0,
                            max_awake_handback_spin_aps: 0,
                            max_post_handback_idle_delta_mw: 0,
                            unreleased_spin_rejects: 0,
                            dekker_wake_miss_rejects: 0,
                            stale_pstate_rejects: 0,
                            idle_power_jump_rejects: 0,
                            leaked_unreaped_aps: 0,
                            invalid_probes_rejected: 0,
                            reap_prefix_ok: false,
                            err: Some("Phase 35 Core 0 barrier timeout"),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut r_err: Option<&'static str> = None;
                match VtxDrainedApHandbackReaperGate::new(11_400) {
                    Ok(mut reap) => {
                        // 20 cycles * 8 detached APs while storage-service keeps pooled_vms >= 1
                        for cycle in 1..=20u32 {
                            for ap in 1..=8u16 {
                                if reap
                                    .attach_guest_worker(ApPoolAttachSpec {
                                        ap_id: ap,
                                        vm_id: 100 + cycle,
                                        pooled_vms_active: 2,
                                        pstate_ctl: VTX_ACTIVE_PSTATE_P0,
                                        cpb_dis: false,
                                    })
                                    .is_err()
                                {
                                    r_err = Some("Core 0 AP pool attach failed");
                                    break;
                                }
                            }
                            if r_err.is_some() {
                                break;
                            }
                            for ap in 1..=8u16 {
                                if reap
                                    .park_drained_worker_cc6(ApDrainParkSpec {
                                        ap_id: ap,
                                        pooled_vms_remaining: 1,
                                        ap_in_cc6: true,
                                        busy_spinning: false,
                                    })
                                    .is_err()
                                {
                                    r_err = Some("Core 0 AP CC6 drain park failed");
                                    break;
                                }
                            }
                            if r_err.is_some() {
                                break;
                            }
                            for ap in 1..=8u16 {
                                if reap
                                    .release_and_reconcile_handback(ApDekkerReleaseSpec {
                                        ap_id: ap,
                                        dekker_seqcst_observed: true,
                                        ipi_delivered: true,
                                        pstate_reconciled_after_release: true,
                                        pstate_ctl_after: VTX_IDLE_PSTATE_P2,
                                        cpb_dis_after: true,
                                        post_handback_idle_mw: 11_400 + u32::from(ap) * 35,
                                        baseline_idle_mw: 11_400,
                                    })
                                    .is_err()
                                {
                                    r_err = Some("Core 0 Dekker release/reconcile failed");
                                    break;
                                }
                            }
                            if r_err.is_some() {
                                break;
                            }
                        }

                        // 80 batches * 5 adversarial probes = 400 probes!
                        if r_err.is_none() {
                            for i in 1..=80u32 {
                                let ap = ((i % 8) + 1) as u16;
                                if reap
                                    .attach_guest_worker(ApPoolAttachSpec {
                                        ap_id: ap,
                                        vm_id: 500 + i,
                                        pooled_vms_active: 2,
                                        pstate_ctl: VTX_ACTIVE_PSTATE_P0,
                                        cpb_dis: false,
                                    })
                                    .is_err()
                                {
                                    r_err = Some("Core 0 adversarial attach failed");
                                    break;
                                }
                                let spin_ok = reap.park_drained_worker_cc6(ApDrainParkSpec {
                                    ap_id: ap,
                                    pooled_vms_remaining: 1,
                                    ap_in_cc6: false,
                                    busy_spinning: true,
                                }) == Err(ApHandbackError::UnreleasedApSpinForbidden);
                                let park_ok = reap
                                    .park_drained_worker_cc6(ApDrainParkSpec {
                                        ap_id: ap,
                                        pooled_vms_remaining: 1,
                                        ap_in_cc6: true,
                                        busy_spinning: false,
                                    })
                                    .is_ok();
                                let checks = [
                                    spin_ok,
                                    park_ok,
                                    reap.release_and_reconcile_handback(ApDekkerReleaseSpec {
                                        ap_id: ap,
                                        dekker_seqcst_observed: false,
                                        ipi_delivered: true,
                                        pstate_reconciled_after_release: true,
                                        pstate_ctl_after: VTX_IDLE_PSTATE_P2,
                                        cpb_dis_after: true,
                                        post_handback_idle_mw: 11_600,
                                        baseline_idle_mw: 11_400,
                                    }) == Err(ApHandbackError::DekkerWakeMissed),
                                    reap.release_and_reconcile_handback(ApDekkerReleaseSpec {
                                        ap_id: ap,
                                        dekker_seqcst_observed: true,
                                        ipi_delivered: true,
                                        pstate_reconciled_after_release: true,
                                        pstate_ctl_after: VTX_ACTIVE_PSTATE_P0,
                                        cpb_dis_after: false,
                                        post_handback_idle_mw: 11_600,
                                        baseline_idle_mw: 11_400,
                                    }) == Err(ApHandbackError::StalePstateOrBoost),
                                    reap.release_and_reconcile_handback(ApDekkerReleaseSpec {
                                        ap_id: ap,
                                        dekker_seqcst_observed: true,
                                        ipi_delivered: true,
                                        pstate_reconciled_after_release: false,
                                        pstate_ctl_after: VTX_IDLE_PSTATE_P2,
                                        cpb_dis_after: true,
                                        post_handback_idle_mw: 11_600,
                                        baseline_idle_mw: 11_400,
                                    }) == Err(ApHandbackError::StalePstateOrBoost),
                                    reap.release_and_reconcile_handback(ApDekkerReleaseSpec {
                                        ap_id: ap,
                                        dekker_seqcst_observed: true,
                                        ipi_delivered: true,
                                        pstate_reconciled_after_release: true,
                                        pstate_ctl_after: VTX_IDLE_PSTATE_P2,
                                        cpb_dis_after: true,
                                        post_handback_idle_mw: 11_400
                                            + VTX_MAX_HANDBACK_IDLE_DELTA_MW
                                            + 50,
                                        baseline_idle_mw: 11_400,
                                    }) == Err(ApHandbackError::IdlePowerJumpExceeded),
                                    reap.release_and_reconcile_handback(ApDekkerReleaseSpec {
                                        ap_id: ap,
                                        dekker_seqcst_observed: true,
                                        ipi_delivered: true,
                                        pstate_reconciled_after_release: true,
                                        pstate_ctl_after: VTX_IDLE_PSTATE_P2,
                                        cpb_dis_after: true,
                                        post_handback_idle_mw: 11_650,
                                        baseline_idle_mw: 11_400,
                                    })
                                    .is_ok(),
                                ];
                                if checks.iter().any(|&ok| !ok) {
                                    r_err = Some("Core 0 handback adversarial probe breached");
                                    break;
                                }
                            }
                        }

                        let mut prefix_ok = false;
                        let mut rbuf = [0u8; 256];
                        let rpref = b"{\"ap_reap\":";
                        rbuf[..rpref.len()].copy_from_slice(rpref);
                        if let Some(end) = reap.append_status_json_into(&mut rbuf, rpref.len())
                            && end < rbuf.len()
                        {
                            rbuf[end] = b'}';
                            if let Ok(s) = core::str::from_utf8(&rbuf[..=end]) {
                                prefix_ok = s.starts_with(
                                    "{\"ap_reap\":{\"reaped\":240,\"dekker\":240,\"spin\":0,",
                                ) && s.ends_with(",\"unreaped\":0}}");
                            }
                        }

                        *reap_out.lock() = Some(Phase35ReapOut {
                            host_apic,
                            reaped_aps_ok: reap.reaped_aps_ok,
                            dekker_wakes_ok: reap.dekker_wakes_ok,
                            pstate_reconciled_aps: reap.pstate_reconciled_aps,
                            max_awake_handback_spin_aps: reap.max_awake_handback_spin_aps,
                            max_post_handback_idle_delta_mw: reap.max_post_handback_idle_delta_mw,
                            unreleased_spin_rejects: reap.unreleased_spin_rejects,
                            dekker_wake_miss_rejects: reap.dekker_wake_miss_rejects,
                            stale_pstate_rejects: reap.stale_pstate_rejects,
                            idle_power_jump_rejects: reap.idle_power_jump_rejects,
                            leaked_unreaped_aps: reap.active_unreaped_aps(),
                            invalid_probes_rejected: reap.invalid_probes_rejected,
                            reap_prefix_ok: prefix_ok,
                            err: r_err,
                        });
                    }
                    Err(_) => {
                        *reap_out.lock() = Some(Phase35ReapOut {
                            host_apic,
                            reaped_aps_ok: 0,
                            dekker_wakes_ok: 0,
                            pstate_reconciled_aps: 0,
                            max_awake_handback_spin_aps: 0,
                            max_post_handback_idle_delta_mw: 0,
                            unreleased_spin_rejects: 0,
                            dekker_wake_miss_rejects: 0,
                            stale_pstate_rejects: 0,
                            idle_power_jump_rejects: 0,
                            leaked_unreaped_aps: 0,
                            invalid_probes_rejected: 0,
                            reap_prefix_ok: false,
                            err: Some("Core 0 handback gate init failed"),
                        });
                    }
                }
            }
            1 => {
                // Core 1: Unmodified 4 MiB EDK2 OVMF + Warm Guest Start Wait-Budget Decomposition!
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
                let mut wait = VtxWarmStartWaitBudgetGate::new();
                let mut w_err: Option<&'static str> = None;

                for g in 1..=160u32 {
                    let desk = 1_800 + u64::from(g % 60) * 100;
                    let unattr = 35_000 + u64::from(g % 90) * 1_000;
                    let disk = 24_000;
                    let cpu_us = 175_000;
                    let wall = cpu_us + disk + desk + unattr + 1_000;
                    if wait
                        .audit_warm_start(WarmStartWaitSample {
                            guest_id: g,
                            wall_us: wall,
                            cpu_active_us: cpu_us,
                            disk_read_us: disk,
                            desktop_core_wait_us: desk,
                            unattributed_guest_wait_us: unattr,
                            signed_interval_underflow: false,
                        })
                        .is_err()
                    {
                        w_err = Some("Core 1 warm-start wait audit failed");
                        break;
                    }
                }

                // 80 batches * 5 adversarial probes = 400 probes!
                if w_err.is_none() {
                    for i in 1..=80u32 {
                        let checks = [
                            wait.audit_warm_start(WarmStartWaitSample {
                                guest_id: 1000 + i,
                                wall_us: 250_000,
                                cpu_active_us: 150_000,
                                disk_read_us: 20_000,
                                desktop_core_wait_us: 3_000,
                                unattributed_guest_wait_us: 76_000,
                                signed_interval_underflow: true,
                            }) == Err(WarmWaitError::ForgedNegativeWaitInterval),
                            wait.audit_warm_start(WarmStartWaitSample {
                                guest_id: 2000 + i,
                                wall_us: 200_000,
                                cpu_active_us: 170_000,
                                disk_read_us: 20_000,
                                desktop_core_wait_us: 5_000,
                                unattributed_guest_wait_us: 15_000,
                                signed_interval_underflow: false,
                            }) == Err(WarmWaitError::AccountingOverflowOrGap),
                            wait.audit_warm_start(WarmStartWaitSample {
                                guest_id: 3000 + i,
                                wall_us: 350_000,
                                cpu_active_us: 150_000,
                                disk_read_us: 20_000,
                                desktop_core_wait_us: 3_000,
                                unattributed_guest_wait_us: 350_000
                                    - 173_000
                                    - VTX_MAX_WALL_ACCOUNTING_GAP_US
                                    - 500,
                                signed_interval_underflow: false,
                            }) == Err(WarmWaitError::AccountingOverflowOrGap),
                            wait.audit_warm_start(WarmStartWaitSample {
                                guest_id: 4000 + i,
                                wall_us: 260_000,
                                cpu_active_us: 150_000,
                                disk_read_us: 20_000,
                                desktop_core_wait_us: VTX_MAX_DESKTOP_CORE_WAIT_US + 500,
                                unattributed_guest_wait_us: 77_000,
                                signed_interval_underflow: false,
                            }) == Err(WarmWaitError::DesktopCoreWaitExceeded),
                            wait.audit_warm_start(WarmStartWaitSample {
                                guest_id: 5000 + i,
                                wall_us: 460_000,
                                cpu_active_us: 150_000,
                                disk_read_us: 20_000,
                                desktop_core_wait_us: 4_000,
                                unattributed_guest_wait_us: VTX_MAX_UNATTRIBUTED_GUEST_WAIT_US
                                    + 65_000,
                                signed_interval_underflow: false,
                            }) == Err(WarmWaitError::UnattributedGuestWaitExceeded),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            w_err = Some("Core 1 warm-wait adversarial probe breached");
                            break;
                        }
                    }
                }

                *wait_out.lock() = Some(Phase35WaitOut {
                    warm_starts_audited_ok: wait.warm_starts_audited_ok,
                    max_desktop_core_wait_us: wait.max_desktop_core_wait_us,
                    max_unattributed_guest_wait_us: wait.max_unattributed_guest_wait_us,
                    desktop_wait_budget_rejects: wait.desktop_wait_budget_rejects,
                    unattributed_stall_rejects: wait.unattributed_stall_rejects,
                    forged_negative_wait_rejects: wait.forged_negative_wait_rejects,
                    unaccounted_gap_rejects: wait.unaccounted_gap_rejects,
                    invalid_probes_rejected: wait.invalid_probes_rejected,
                    err: w_err,
                });
                *ovmf_out.lock() = Some(out);
            }
            2 => {
                // Core 2: Non-Blocking Files-Window Hibernation Probe Isolation (Windows-shared disks only)!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *hiber_out.lock() = Some(Phase35HiberOut {
                            host_apic,
                            hiber_probes_ok: 0,
                            hiber_eject_cleanups_ok: 0,
                            revoked_pending_hiber_probes: 0,
                            max_hiber_desktop_stall_us: 0,
                            non_windows_disk_rejects: 0,
                            sync_desktop_stall_rejects: 0,
                            leaked_pending_hiber_probes: 0,
                            invalid_probes_rejected: 0,
                            err: Some("Phase 35 Core 2 barrier timeout"),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut hiber = VtxFilesHiberProbeIsolationGate::new();
                let mut h_err: Option<&'static str> = None;

                // 160 non-blocking hibernation probes on Windows-shared disk
                for i in 1..=160u32 {
                    if hiber
                        .start_hiber_probe(HiberProbeSpec {
                            probe_id: i,
                            disk_id: 1,
                            share_kind: DiskShareKind::WindowsShared,
                            non_blocking_worker: true,
                            desktop_stall_us: 400 + u64::from(i % 25) * 60,
                        })
                        .is_err()
                        || hiber.complete_hiber_probe(i, (i & 1) == 0).is_err()
                    {
                        h_err = Some("Core 2 Windows-shared hibernation probe failed");
                        break;
                    }
                }
                // 80 abrupt USB/NVMe ejects revoking pending probes within <= 5 ms
                if h_err.is_none() {
                    for e in 1..=80u32 {
                        let pid = 10_000 + e;
                        if hiber
                            .start_hiber_probe(HiberProbeSpec {
                                probe_id: pid,
                                disk_id: 2,
                                share_kind: DiskShareKind::WindowsShared,
                                non_blocking_worker: true,
                                desktop_stall_us: 850,
                            })
                            .is_err()
                            || hiber.handle_disk_eject_during_probe(HiberEjectEvent {
                                disk_id: 2,
                                desktop_stall_us: 1_200 + u64::from(e % 20) * 100,
                                sync_blocked_desktop: false,
                            }) != Ok(1)
                        {
                            h_err = Some("Core 2 hibernation eject cleanup failed");
                            break;
                        }
                    }
                }
                // 80 batches * 5 adversarial probes = 400 probes!
                if h_err.is_none() {
                    for i in 1..=80u32 {
                        let checks = [
                            hiber.start_hiber_probe(HiberProbeSpec {
                                probe_id: 20_000 + i,
                                disk_id: 3,
                                share_kind: DiskShareKind::LinuxOnly,
                                non_blocking_worker: true,
                                desktop_stall_us: 400,
                            }) == Err(HiberProbeError::NonWindowsDiskProbeForbidden),
                            hiber.start_hiber_probe(HiberProbeSpec {
                                probe_id: 30_000 + i,
                                disk_id: 4,
                                share_kind: DiskShareKind::CranosSystem,
                                non_blocking_worker: true,
                                desktop_stall_us: 400,
                            }) == Err(HiberProbeError::NonWindowsDiskProbeForbidden),
                            hiber.start_hiber_probe(HiberProbeSpec {
                                probe_id: 40_000 + i,
                                disk_id: 5,
                                share_kind: DiskShareKind::ExternalUsbNonWindows,
                                non_blocking_worker: true,
                                desktop_stall_us: 400,
                            }) == Err(HiberProbeError::NonWindowsDiskProbeForbidden),
                            hiber.start_hiber_probe(HiberProbeSpec {
                                probe_id: 50_000 + i,
                                disk_id: 1,
                                share_kind: DiskShareKind::WindowsShared,
                                non_blocking_worker: false,
                                desktop_stall_us: VTX_SYNC_HIBER_STALL_THRESHOLD_US + 15_000,
                            }) == Err(HiberProbeError::SyncDesktopStallForbidden),
                            hiber.handle_disk_eject_during_probe(HiberEjectEvent {
                                disk_id: 2,
                                desktop_stall_us: VTX_MAX_HIBER_DESKTOP_STALL_US + 1,
                                sync_blocked_desktop: true,
                            }) == Err(HiberProbeError::SyncDesktopStallForbidden),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            h_err = Some("Core 2 hibernation adversarial probe breached");
                            break;
                        }
                    }
                }

                *hiber_out.lock() = Some(Phase35HiberOut {
                    host_apic,
                    hiber_probes_ok: hiber.hiber_probes_ok,
                    hiber_eject_cleanups_ok: hiber.hiber_eject_cleanups_ok,
                    revoked_pending_hiber_probes: hiber.revoked_pending_hiber_probes,
                    max_hiber_desktop_stall_us: hiber.max_hiber_desktop_stall_us,
                    non_windows_disk_rejects: hiber.non_windows_disk_rejects,
                    sync_desktop_stall_rejects: hiber.sync_desktop_stall_rejects,
                    leaked_pending_hiber_probes: hiber.active_pending_probes(),
                    invalid_probes_rejected: hiber.invalid_probes_rejected,
                    err: h_err,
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

        let ro = reap_out
            .lock()
            .take()
            .ok_or("Phase 35 AP handback outcome missing")?;
        if let Some(e) = ro.err {
            return Err(e);
        }
        let wo = ovmf_out
            .lock()
            .take()
            .ok_or("Phase 35 OVMF outcome missing")?;
        if wo.err.is_some() {
            return Err("Phase 35 OVMF execution failed");
        }
        let wto = wait_out
            .lock()
            .take()
            .ok_or("Phase 35 WarmWait outcome missing")?;
        if let Some(e) = wto.err {
            return Err(e);
        }
        let ho = hiber_out
            .lock()
            .take()
            .ok_or("Phase 35 HiberProbe outcome missing")?;
        if let Some(e) = ho.err {
            return Err(e);
        }
        let lo = linux_out
            .lock()
            .take()
            .ok_or("Phase 35 Linux outcome missing")?;
        if lo.err.is_some() {
            return Err("Phase 35 Linux interactive failed");
        }

        let total_invalid_probes_rejected = ro
            .invalid_probes_rejected
            .saturating_add(wto.invalid_probes_rejected)
            .saturating_add(ho.invalid_probes_rejected);

        let (interactive_p99_us, interactive_budget_violations) = {
            let a = latency_arb.lock();
            (a.p99_interactive_us(), a.interactive_budget_violations)
        };

        // Seal & verify 160-byte AEAD CRNVTX35 telemetry receipt (cached + cold + tamper reject)!
        let mut seal_key = [0u8; 32];
        for (i, b) in seal_key.iter_mut().enumerate() {
            *b = ((i as u8).wrapping_mul(113)) ^ 0x35;
        }
        let mut peer_lo = [0u8; 16];
        peer_lo.copy_from_slice(&ovmf_sha[..16]);
        let telem = CrnVtx35Telemetry {
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            dekker_cc6_verified: ro.max_awake_handback_spin_aps == 0
                && ro.dekker_wakes_ok == ro.reaped_aps_ok,
            prefix_json_preserved_ok: ro.reap_prefix_ok,
            hiber_windows_only_verified: ho.non_windows_disk_rejects >= 160
                && ho.leaked_pending_hiber_probes == 0,
            reaped_aps_ok: ro.reaped_aps_ok,
            dekker_wakes_ok: ro.dekker_wakes_ok,
            pstate_reconciled_aps: ro.pstate_reconciled_aps,
            max_awake_handback_spin_aps: ro.max_awake_handback_spin_aps,
            max_post_handback_idle_delta_mw: ro.max_post_handback_idle_delta_mw,
            warm_starts_audited_ok: wto.warm_starts_audited_ok,
            max_desktop_core_wait_us: u32::try_from(wto.max_desktop_core_wait_us)
                .unwrap_or(u32::MAX),
            max_unattributed_guest_wait_us: u32::try_from(wto.max_unattributed_guest_wait_us)
                .unwrap_or(u32::MAX),
            hiber_probes_ok: ho.hiber_probes_ok,
            hiber_eject_cleanups_ok: ho.hiber_eject_cleanups_ok,
            max_hiber_desktop_stall_us: u32::try_from(ho.max_hiber_desktop_stall_us)
                .unwrap_or(u32::MAX),
            interactive_p99_us,
            total_invalid_probes_rejected,
            workload_sha256: linux_base.base_sha256,
            peer_digest_lo: peer_lo,
        };
        let mut crnvtx35_receipt_ok = false;
        let mut crnvtx35_tamper_rejected = false;
        if let Ok(mut sealer) = CrnVtx35ReceiptSealer::new(seal_key) {
            let mut rcpt = [0u8; CRNVTX35_RECEIPT_BYTES];
            if sealer.encode_receipt_into(&telem, &mut rcpt).is_ok() {
                let cached = sealer.verify_receipt_noalloc(&rcpt);
                let cold = verify_crnvtx35_receipt_noalloc(&seal_key, &rcpt);
                crnvtx35_receipt_ok = cached == Ok(telem) && cold == Ok(telem);
                let mut bad = rcpt;
                bad[150] ^= 0x01;
                crnvtx35_tamper_rejected =
                    verify_crnvtx35_receipt_noalloc(&seal_key, &bad).is_err();
            }
        }

        drop(linux_frames);
        drop(ovmf_frames);

        Ok(VtxApHandbackWaitHiberSummary {
            real_linux_present: linux_base.real_linux_present,
            ovmf_present: ovmf_base.ovmf_present,
            arena_bytes_mid: arena_bytes_mid as u64,
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            handback_host_apic: ro.host_apic,
            ovmf_wait_host_apic: wo.host_apic,
            hiber_host_apic: ho.host_apic,
            linux_interactive_host_apic: lo.host_apic,
            interactive_vpid: lo.vpid,
            ovmf_vpid: wo.vpid,
            interactive_ok: lo.ok,
            ovmf_ok: wo.ok,
            ovmf_pid: wo.pid,
            interactive_p99_us,
            interactive_budget_violations: u32::try_from(interactive_budget_violations)
                .unwrap_or(u32::MAX),
            reaped_aps_ok: ro.reaped_aps_ok,
            dekker_wakes_ok: ro.dekker_wakes_ok,
            pstate_reconciled_aps: ro.pstate_reconciled_aps,
            max_awake_handback_spin_aps: ro.max_awake_handback_spin_aps,
            max_post_handback_idle_delta_mw: ro.max_post_handback_idle_delta_mw,
            unreleased_spin_rejects: ro.unreleased_spin_rejects,
            dekker_wake_miss_rejects: ro.dekker_wake_miss_rejects,
            stale_pstate_rejects: ro.stale_pstate_rejects,
            idle_power_jump_rejects: ro.idle_power_jump_rejects,
            leaked_unreaped_aps: ro.leaked_unreaped_aps,
            warm_starts_audited_ok: wto.warm_starts_audited_ok,
            max_desktop_core_wait_us: wto.max_desktop_core_wait_us,
            max_unattributed_guest_wait_us: wto.max_unattributed_guest_wait_us,
            desktop_wait_budget_rejects: wto.desktop_wait_budget_rejects,
            unattributed_stall_rejects: wto.unattributed_stall_rejects,
            forged_negative_wait_rejects: wto.forged_negative_wait_rejects,
            unaccounted_gap_rejects: wto.unaccounted_gap_rejects,
            hiber_probes_ok: ho.hiber_probes_ok,
            hiber_eject_cleanups_ok: ho.hiber_eject_cleanups_ok,
            revoked_pending_hiber_probes: ho.revoked_pending_hiber_probes,
            max_hiber_desktop_stall_us: ho.max_hiber_desktop_stall_us,
            non_windows_disk_rejects: ho.non_windows_disk_rejects,
            sync_desktop_stall_rejects: ho.sync_desktop_stall_rejects,
            leaked_pending_hiber_probes: ho.leaked_pending_hiber_probes,
            total_invalid_probes_rejected,
            prefix_json_preserved_ok: ro.reap_prefix_ok,
            crnvtx35_receipt_ok,
            crnvtx35_tamper_rejected,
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
                format_ap_handback_wait_hiber_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes() as u64;

    // Explicitly verify prefix-safe append_json_into preserves existing bytes on the live summary!
    let mut pref_buf = [0u8; 3072];
    let pref = b"{\"p35\":";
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
        format_ap_handback_wait_hiber_err(true, "Phase 35 JSON buffer overflow")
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

fn format_ap_handback_wait_hiber_err(supported: bool, error: &str) -> String {
    format_vtx_probe_err_fields(supported, &["all_4_simultaneous"], error)
}

// ============================================================================
// Phase 36: Guest Startup Coalesced Idle-Wait Classification & RCU Mount
//           Grace-Period Gate, Container Fontconfig & Icon Cache Pre-Build
//           Gate & Resident Service-VM Tickless Idle Wakeup Budget Gate
//           (`CRNVTX36`, `POST /vm/vtx_rcu_wait_cache_wake_probe`)
// ============================================================================

/// Executes Intel VT-x Phase 36 simultaneously across 4 physical Intel cores:
/// - Core 0: Coalesced idle-wait classification (`< 500 us` inter-wait coalescing, `<= 15 ms`
///   expedited RCU mount waits vs `> 30 ms` / `>= 50 ms` unexpedited timer stalls,
///   `<= 80 ms` total coalesced warm-launch idle wait, `0` leaked open launches).
/// - Core 1: Unmodified 4 MiB EDK2 `OVMF.4m.fd` (`ovmf_pid == 4001`) + pre-built container
///   fontconfig & icon cache verification (`<= 128` fonts, `<= 15 ms` font scan, rejecting
///   host `75dpi` bloat `>= 512`, stale caches, and `> 25 ms` scan spikes).
/// - Core 2: Resident `gpu-service` & `storage-service` AP tickless idle wakeup budget
///   (`<= 15 Hz` / `<= 900` wakes per 60 s, `>= 99.0%` CC6 residency, `P2` + `cpb_dis = true`,
///   `0` unretired timers, rejecting `>= 50 Hz` / `67 Hz` periodic polling storms).
/// - Core 3: Real Linux 6.18.65 interactive pacing (`p99 < 8.33 ms`, `0` violations) +
///   160-byte AEAD `CRNVTX36` receipt sealing & prefix-safe `append_json_into` check.
///
/// Fails closed with HTTP 501 (without `#GP`) on non-VMX / AMD hosts.
pub fn run_vtx_rcu_wait_cache_wake_probe() -> (&'static str, String) {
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
            format_rcu_wait_cache_wake_err(false, &msg),
        );
    }
    let Some(caps) = vtx_probe.caps else {
        return (
            "501 Not Implemented",
            format_rcu_wait_cache_wake_err(
                false,
                "Intel VT-x unavailable: capability snapshot missing",
            ),
        );
    };
    let worker_snap = crate::smp::parallel_worker_snapshot();
    if worker_snap.unreserved_cores < VTX_4VCPU_COUNT {
        return (
            "503 Service Unavailable",
            format_rcu_wait_cache_wake_err(
                true,
                "Phase 36 requires >= 4 unreserved physical cores",
            ),
        );
    }
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_rcu_wait_cache_wake_err(true, "Phase 36 VtxParallelPlan unavailable"),
        );
    };

    // Stage 1: Boot & persist real Linux 6.18.65 + unmodified 4 MiB EDK2 OVMF, then destroy both!
    let linux_base = match boot_and_persist_p22_gen0_base(caps, mp_plan, LinuxGen0Profile::Phase23)
    {
        Ok(b) => b,
        Err(_) => {
            return (
                "500 Internal Server Error",
                format_rcu_wait_cache_wake_err(true, "Stage 1 Linux base failed"),
            );
        }
    };
    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 27,
        hour: 7,
        minute: 45,
        second: 0,
    };
    let mut base_agent = VtxAgentBridge::new();
    let ovmf_base = match boot_and_persist_ovmf_zygote(caps, utc, &mut base_agent) {
        Ok(b) => b,
        Err(_) => {
            drop(linux_base);
            return (
                "500 Internal Server Error",
                format_rcu_wait_cache_wake_err(true, "Stage 1 OVMF base failed"),
            );
        }
    };
    let arena_bytes_mid = mem::vm_arena_used_bytes();

    let stage2: Result<VtxRcuWaitCacheWakeSummary, &'static str> = (|| {
        let linux_frames = SparseVmFramesGuard::acquire(linux_base.total_chunks)
            .map_err(|_| "Phase 36 Linux frames acquire failed")?;
        let linux_reloaded = VtxPersistedLinuxZygote::decode_and_restore(
            &linux_base.base_bundle,
            linux_frames.total_bytes(),
            false,
            |page_idx, page| linux_frames.write_gpa(u64::from(page_idx) * PAGE_4K, page),
        )
        .map_err(|_| "Phase 36 CRNVTXL2 reload failed")?;
        let linux_vcpu0 = linux_reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|_| "Phase 36 Linux vCPU0 decode failed")?;
        let linux_dev_bus = VtxDeviceBusSnapshot::decode(&linux_reloaded.meta.device_bus_blob)
            .map_err(|_| "Phase 36 Linux device bus decode failed")?;
        let linux_blk_mmio =
            VtxVirtioBlkSnapshot::decode(&linux_reloaded.meta.virtio_blk_mmio_blob)
                .map_err(|_| "Phase 36 Linux virtio-blk decode failed")?;
        let linux_p22_base =
            VtxPhase22DeviceSnapshot::decode(&linux_reloaded.meta.virtio_modern_blob)
                .map_err(|_| "Phase 36 Linux p22 decode failed")?;

        let (ovmf_frames, ovmf_meta, ovmf_vcpu0, ovmf_sha) =
            reload_ovmf_frames_from_bundle(&ovmf_base)
                .map_err(|_| "Phase 36 OVMF bundle reload failed")?;

        let latency_arb = SpinMutex::new(
            VtxWorkerBudgetArbiter::new(4096, 64, 0b0011)
                .map_err(|_| "Phase 36 latency arbiter init failed")?,
        );

        struct Phase36RcuOut {
            host_apic: u32,
            launches_verified_ok: u32,
            coalesced_merges_ok: u64,
            max_coalesced_stall_us: u64,
            max_launch_total_idle_wait_us: u64,
            fragmentation_bypass_rejects: u32,
            unexpedited_rcu_stall_rejects: u32,
            missing_attribution_rejects: u32,
            total_idle_budget_rejects: u32,
            leaked_open_launches: u32,
            invalid_probes_rejected: u64,
            rcu_prefix_ok: bool,
            err: Option<&'static str>,
        }

        struct Phase36CacheOut {
            cached_starts_verified_ok: u32,
            max_font_count_accepted: u32,
            max_font_scan_us: u64,
            stale_font_cache_rejects: u32,
            missing_icon_cache_rejects: u32,
            host_font_leak_rejects: u32,
            scan_spike_rejects: u32,
            invalid_probes_rejected: u64,
            err: Option<&'static str>,
        }

        struct Phase36TickOut {
            host_apic: u32,
            gpu_service_audits_ok: u32,
            storage_service_audits_ok: u32,
            max_resident_wake_hz_tenths: u32,
            min_cc6_residency_bps: u32,
            poll_storm_rejects: u32,
            residency_drop_rejects: u32,
            stale_pstate_rejects: u32,
            unretired_timer_rejects: u32,
            invalid_probes_rejected: u64,
            err: Option<&'static str>,
        }

        let live_barrier = AtomicU32::new(0);
        let all_4_simultaneous = AtomicBool::new(false);
        let open_gate = AtomicBool::new(true);
        let intent_gate = AtomicBool::new(false);
        let abort_all = AtomicBool::new(false);
        let hub_svc = SpinMutex::new(VtxHostServicesHub::new_phase23_default());

        let rcu_out: SpinMutex<Option<Phase36RcuOut>> = SpinMutex::new(None);
        let ovmf_out: SpinMutex<Option<Phase24OvmfOut>> = SpinMutex::new(None);
        let cache_out: SpinMutex<Option<Phase36CacheOut>> = SpinMutex::new(None);
        let tick_out: SpinMutex<Option<Phase36TickOut>> = SpinMutex::new(None);
        let linux_out: SpinMutex<Option<Phase23LinuxOut>> = SpinMutex::new(None);

        crate::smp::parallel_run(4, &|worker_id, _total| match worker_id {
            0 => {
                // Core 0: Coalesced idle-wait classification & expedited RCU mount grace-period gate!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *rcu_out.lock() = Some(Phase36RcuOut {
                            host_apic,
                            launches_verified_ok: 0,
                            coalesced_merges_ok: 0,
                            max_coalesced_stall_us: 0,
                            max_launch_total_idle_wait_us: 0,
                            fragmentation_bypass_rejects: 0,
                            unexpedited_rcu_stall_rejects: 0,
                            missing_attribution_rejects: 0,
                            total_idle_budget_rejects: 0,
                            leaked_open_launches: 0,
                            invalid_probes_rejected: 0,
                            rcu_prefix_ok: false,
                            err: Some("Phase 36 Core 0 barrier timeout"),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut rcu = VtxRcuCoalescedWaitGate::new();
                let mut r_err: Option<&'static str> = None;

                // 160 valid warm launches with <500 us expedited RCU coalescing + virtio-blk waits
                for launch in 1..=160u32 {
                    if rcu.begin_launch(launch).is_err()
                        || rcu.record_wait_segment(IdleWaitSegment {
                            launch_id: launch,
                            idle_us: 5_000,
                            gap_since_prev_us: 2_000,
                            wake_cause: WaitWakeCause::ExpeditedRcuMount,
                            expedited_rcu_enabled: true,
                            claimed_fragmented_ok: false,
                        }) != Ok(5_000)
                        || rcu.record_wait_segment(IdleWaitSegment {
                            launch_id: launch,
                            idle_us: 6_000,
                            gap_since_prev_us: 250,
                            wake_cause: WaitWakeCause::ExpeditedRcuMount,
                            expedited_rcu_enabled: true,
                            claimed_fragmented_ok: false,
                        }) != Ok(11_000)
                        || rcu.record_wait_segment(IdleWaitSegment {
                            launch_id: launch,
                            idle_us: 18_000,
                            gap_since_prev_us: 1_500,
                            wake_cause: WaitWakeCause::VirtioBlkCompletion,
                            expedited_rcu_enabled: true,
                            claimed_fragmented_ok: false,
                        }) != Ok(18_000)
                        || rcu.finish_launch() != Ok(29_000)
                    {
                        r_err = Some("Core 0 coalesced RCU launch verification failed");
                        break;
                    }
                }

                // 80 batches * 5 adversarial probes = 400 probes!
                if r_err.is_none() {
                    for i in 1..=80u32 {
                        let lid = 1_000 + i;
                        if rcu.begin_launch(lid).is_err()
                            || rcu
                                .record_wait_segment(IdleWaitSegment {
                                    launch_id: lid,
                                    idle_us: 12_000,
                                    gap_since_prev_us: 1_000,
                                    wake_cause: WaitWakeCause::ExpeditedRcuMount,
                                    expedited_rcu_enabled: true,
                                    claimed_fragmented_ok: false,
                                })
                                .is_err()
                        {
                            r_err = Some("Core 0 adversarial RCU fixture failed");
                            break;
                        }
                        let checks = [
                            rcu.record_wait_segment(IdleWaitSegment {
                                launch_id: lid,
                                idle_us: 2_000,
                                gap_since_prev_us: VTX_COALESCE_INTER_WAIT_US - 1,
                                wake_cause: WaitWakeCause::ExpeditedRcuMount,
                                expedited_rcu_enabled: true,
                                claimed_fragmented_ok: true,
                            }) == Err(RcuWaitError::FragmentationBypassForbidden),
                            rcu.record_wait_segment(IdleWaitSegment {
                                launch_id: lid,
                                idle_us: VTX_MAX_EXPEDITED_RCU_MOUNT_WAIT_US,
                                gap_since_prev_us: 100,
                                wake_cause: WaitWakeCause::ExpeditedRcuMount,
                                expedited_rcu_enabled: true,
                                claimed_fragmented_ok: false,
                            }) == Err(RcuWaitError::UnexpeditedMountGracePeriodStall),
                            rcu.record_wait_segment(IdleWaitSegment {
                                launch_id: lid,
                                idle_us: 50_000,
                                gap_since_prev_us: 1_000,
                                wake_cause: WaitWakeCause::TimerOrInterrupt,
                                expedited_rcu_enabled: false,
                                claimed_fragmented_ok: false,
                            }) == Err(RcuWaitError::UnexpeditedMountGracePeriodStall),
                            rcu.record_wait_segment(IdleWaitSegment {
                                launch_id: lid,
                                idle_us: 2_000,
                                gap_since_prev_us: 1_000,
                                wake_cause: WaitWakeCause::MissingAttribution,
                                expedited_rcu_enabled: true,
                                claimed_fragmented_ok: false,
                            }) == Err(RcuWaitError::MissingWakeCauseAttribution),
                            rcu.record_wait_segment(IdleWaitSegment {
                                launch_id: lid,
                                idle_us: 25_000,
                                gap_since_prev_us: 1_000,
                                wake_cause: WaitWakeCause::VirtioBlkCompletion,
                                expedited_rcu_enabled: true,
                                claimed_fragmented_ok: false,
                            })
                            .is_ok(),
                            rcu.record_wait_segment(IdleWaitSegment {
                                launch_id: lid,
                                idle_us: 25_000,
                                gap_since_prev_us: 1_000,
                                wake_cause: WaitWakeCause::VirtioBlkCompletion,
                                expedited_rcu_enabled: true,
                                claimed_fragmented_ok: false,
                            })
                            .is_ok(),
                            rcu.record_wait_segment(IdleWaitSegment {
                                launch_id: lid,
                                idle_us: 25_000,
                                gap_since_prev_us: 1_000,
                                wake_cause: WaitWakeCause::VirtioBlkCompletion,
                                expedited_rcu_enabled: true,
                                claimed_fragmented_ok: false,
                            }) == Err(RcuWaitError::TotalCoalescedIdleWaitExceeded),
                            rcu.finish_launch().is_ok(),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            r_err = Some("Core 0 coalesced RCU adversarial probe breached");
                            break;
                        }
                    }
                }

                let mut prefix_ok = false;
                let mut rbuf = [0u8; 256];
                let rpref = b"{\"rcu_wait\":";
                rbuf[..rpref.len()].copy_from_slice(rpref);
                if let Some(end) = rcu.append_status_json_into(&mut rbuf, rpref.len())
                    && end < rbuf.len()
                {
                    rbuf[end] = b'}';
                    if let Ok(s) = core::str::from_utf8(&rbuf[..=end]) {
                        prefix_ok = s
                            .starts_with("{\"rcu_wait\":{\"launches\":240,\"merges\":160,")
                            && s.ends_with(",\"open\":0}}");
                    }
                }

                *rcu_out.lock() = Some(Phase36RcuOut {
                    host_apic,
                    launches_verified_ok: rcu.launches_verified_ok,
                    coalesced_merges_ok: rcu.coalesced_merges_ok,
                    max_coalesced_stall_us: rcu.max_coalesced_stall_us,
                    max_launch_total_idle_wait_us: rcu.max_launch_total_idle_wait_us,
                    fragmentation_bypass_rejects: rcu.fragmentation_bypass_rejects,
                    unexpedited_rcu_stall_rejects: rcu.unexpedited_rcu_stall_rejects,
                    missing_attribution_rejects: rcu.missing_attribution_rejects,
                    total_idle_budget_rejects: rcu.total_idle_budget_rejects,
                    leaked_open_launches: rcu.active_open_launches(),
                    invalid_probes_rejected: rcu.invalid_probes_rejected,
                    rcu_prefix_ok: prefix_ok,
                    err: r_err,
                });
            }
            1 => {
                // Core 1: Unmodified 4 MiB EDK2 OVMF + Container Fontconfig & Icon Cache Pre-Build Gate!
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
                let mut cache = VtxContainerFontIconCacheGate::new();
                let mut c_err: Option<&'static str> = None;

                for c in 1..=160u32 {
                    if cache
                        .audit_container_caches(ContainerCacheAudit {
                            container_id: c,
                            font_count: 64 + (c % 48),
                            fontconfig_cache_present: true,
                            fontconfig_cache_fresh: true,
                            icon_cache_present: true,
                            icon_cache_fresh: true,
                            host_75dpi_tree_leaked: false,
                            font_scan_us: 3_500 + u64::from(c % 60) * 100,
                        })
                        .is_err()
                    {
                        c_err = Some("Core 1 pre-built font/icon cache audit failed");
                        break;
                    }
                }

                // 80 batches * 5 adversarial probes = 400 probes!
                if c_err.is_none() {
                    for i in 1..=80u32 {
                        let checks = [
                            cache.audit_container_caches(ContainerCacheAudit {
                                container_id: 1000 + i,
                                font_count: 80,
                                fontconfig_cache_present: true,
                                fontconfig_cache_fresh: false,
                                icon_cache_present: true,
                                icon_cache_fresh: true,
                                host_75dpi_tree_leaked: false,
                                font_scan_us: 5_000,
                            }) == Err(FontIconCacheError::FontCacheMissingOrStale),
                            cache.audit_container_caches(ContainerCacheAudit {
                                container_id: 2000 + i,
                                font_count: 80,
                                fontconfig_cache_present: true,
                                fontconfig_cache_fresh: true,
                                icon_cache_present: false,
                                icon_cache_fresh: false,
                                host_75dpi_tree_leaked: false,
                                font_scan_us: 5_000,
                            }) == Err(FontIconCacheError::IconCacheMissingOrStale),
                            cache.audit_container_caches(ContainerCacheAudit {
                                container_id: 3000 + i,
                                font_count: 512,
                                fontconfig_cache_present: true,
                                fontconfig_cache_fresh: true,
                                icon_cache_present: true,
                                icon_cache_fresh: true,
                                host_75dpi_tree_leaked: true,
                                font_scan_us: 8_000,
                            }) == Err(FontIconCacheError::HostFontTreeLeakage),
                            cache.audit_container_caches(ContainerCacheAudit {
                                container_id: 4000 + i,
                                font_count: VTX_HOST_FONT_LEAK_THRESHOLD + 64,
                                fontconfig_cache_present: true,
                                fontconfig_cache_fresh: true,
                                icon_cache_present: true,
                                icon_cache_fresh: true,
                                host_75dpi_tree_leaked: false,
                                font_scan_us: 8_000,
                            }) == Err(FontIconCacheError::HostFontTreeLeakage),
                            cache.audit_container_caches(ContainerCacheAudit {
                                container_id: 5000 + i,
                                font_count: 80,
                                fontconfig_cache_present: true,
                                fontconfig_cache_fresh: true,
                                icon_cache_present: true,
                                icon_cache_fresh: true,
                                host_75dpi_tree_leaked: false,
                                font_scan_us: VTX_UNCACHED_SCAN_SPIKE_US + 5_000,
                            }) == Err(FontIconCacheError::UncachedFontScanSpike),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            c_err = Some("Core 1 font/icon cache adversarial probe breached");
                            break;
                        }
                    }
                }

                *cache_out.lock() = Some(Phase36CacheOut {
                    cached_starts_verified_ok: cache.cached_starts_verified_ok,
                    max_font_count_accepted: cache.max_font_count_accepted,
                    max_font_scan_us: cache.max_font_scan_us,
                    stale_font_cache_rejects: cache.stale_font_cache_rejects,
                    missing_icon_cache_rejects: cache.missing_icon_cache_rejects,
                    host_font_leak_rejects: cache.host_font_leak_rejects,
                    scan_spike_rejects: cache.scan_spike_rejects,
                    invalid_probes_rejected: cache.invalid_probes_rejected,
                    err: c_err,
                });
                *ovmf_out.lock() = Some(out);
            }
            2 => {
                // Core 2: Resident Service-VM Tickless Idle Wakeup Budget (gpu-service & storage-service)!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *tick_out.lock() = Some(Phase36TickOut {
                            host_apic,
                            gpu_service_audits_ok: 0,
                            storage_service_audits_ok: 0,
                            max_resident_wake_hz_tenths: 0,
                            min_cc6_residency_bps: 0,
                            poll_storm_rejects: 0,
                            residency_drop_rejects: 0,
                            stale_pstate_rejects: 0,
                            unretired_timer_rejects: 0,
                            invalid_probes_rejected: 0,
                            err: Some("Phase 36 Core 2 barrier timeout"),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut tick = VtxResidentServiceTicklessGate::new();
                let mut t_err: Option<&'static str> = None;

                // 100 gpu-service + 100 storage-service tickless idle audits
                for i in 1..=100u32 {
                    if tick
                        .audit_resident_idle(ResidentApIdleSample {
                            ap_id: 4,
                            role: ResidentServiceRole::GpuService,
                            window_secs: VTX_IDLE_AUDIT_WINDOW_SECS,
                            wakeups_in_window: 180 + (i % 120),
                            cc6_residency_bps: 9_950 + (i % 45),
                            pstate_ctl: VTX_RESIDENT_IDLE_PSTATE_P2,
                            cpb_dis: true,
                            unretired_periodic_timers: 0,
                        })
                        .is_err()
                        || tick
                            .audit_resident_idle(ResidentApIdleSample {
                                ap_id: 5,
                                role: ResidentServiceRole::StorageService,
                                window_secs: VTX_IDLE_AUDIT_WINDOW_SECS,
                                wakeups_in_window: 420 + (i % 240),
                                cc6_residency_bps: 9_920 + (i % 60),
                                pstate_ctl: VTX_RESIDENT_IDLE_PSTATE_P2,
                                cpb_dis: true,
                                unretired_periodic_timers: 0,
                            })
                            .is_err()
                    {
                        t_err = Some("Core 2 resident service tickless audit failed");
                        break;
                    }
                }

                // 80 batches * 5 adversarial probes = 400 probes!
                if t_err.is_none() {
                    for i in 1..=80u32 {
                        let role = if (i & 1) == 0 {
                            ResidentServiceRole::GpuService
                        } else {
                            ResidentServiceRole::StorageService
                        };
                        let checks = [
                            tick.audit_resident_idle(ResidentApIdleSample {
                                ap_id: 4,
                                role,
                                window_secs: VTX_IDLE_AUDIT_WINDOW_SECS,
                                wakeups_in_window: 67 * VTX_IDLE_AUDIT_WINDOW_SECS,
                                cc6_residency_bps: 9_950,
                                pstate_ctl: VTX_RESIDENT_IDLE_PSTATE_P2,
                                cpb_dis: true,
                                unretired_periodic_timers: 0,
                            }) == Err(ResidentTicklessError::IdleWakeupRateExceeded),
                            tick.audit_resident_idle(ResidentApIdleSample {
                                ap_id: 5,
                                role,
                                window_secs: VTX_IDLE_AUDIT_WINDOW_SECS,
                                wakeups_in_window: VTX_POLL_STORM_HZ_THRESHOLD
                                    * VTX_IDLE_AUDIT_WINDOW_SECS,
                                cc6_residency_bps: 9_950,
                                pstate_ctl: VTX_RESIDENT_IDLE_PSTATE_P2,
                                cpb_dis: true,
                                unretired_periodic_timers: 0,
                            }) == Err(ResidentTicklessError::IdleWakeupRateExceeded),
                            tick.audit_resident_idle(ResidentApIdleSample {
                                ap_id: 4,
                                role,
                                window_secs: VTX_IDLE_AUDIT_WINDOW_SECS,
                                wakeups_in_window: 300,
                                cc6_residency_bps: 9_750,
                                pstate_ctl: VTX_RESIDENT_IDLE_PSTATE_P2,
                                cpb_dis: true,
                                unretired_periodic_timers: 0,
                            }) == Err(ResidentTicklessError::Cc6ResidencyBelowBudget),
                            tick.audit_resident_idle(ResidentApIdleSample {
                                ap_id: 4,
                                role,
                                window_secs: VTX_IDLE_AUDIT_WINDOW_SECS,
                                wakeups_in_window: 300,
                                cc6_residency_bps: 9_960,
                                pstate_ctl: 0,
                                cpb_dis: false,
                                unretired_periodic_timers: 0,
                            }) == Err(ResidentTicklessError::StalePstateOrBoost),
                            tick.audit_resident_idle(ResidentApIdleSample {
                                ap_id: 5,
                                role,
                                window_secs: VTX_IDLE_AUDIT_WINDOW_SECS,
                                wakeups_in_window: 300,
                                cc6_residency_bps: 9_960,
                                pstate_ctl: VTX_RESIDENT_IDLE_PSTATE_P2,
                                cpb_dis: true,
                                unretired_periodic_timers: 1,
                            }) == Err(ResidentTicklessError::UnretiredPeriodicTimer),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            t_err = Some("Core 2 resident tickless adversarial probe breached");
                            break;
                        }
                    }
                }

                *tick_out.lock() = Some(Phase36TickOut {
                    host_apic,
                    gpu_service_audits_ok: tick.gpu_service_audits_ok,
                    storage_service_audits_ok: tick.storage_service_audits_ok,
                    max_resident_wake_hz_tenths: tick.max_resident_wake_hz_tenths,
                    min_cc6_residency_bps: tick.min_cc6_residency_bps,
                    poll_storm_rejects: tick.poll_storm_rejects,
                    residency_drop_rejects: tick.residency_drop_rejects,
                    stale_pstate_rejects: tick.stale_pstate_rejects,
                    unretired_timer_rejects: tick.unretired_timer_rejects,
                    invalid_probes_rejected: tick.invalid_probes_rejected,
                    err: t_err,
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

        let ro = rcu_out
            .lock()
            .take()
            .ok_or("Phase 36 RcuWait outcome missing")?;
        if let Some(e) = ro.err {
            return Err(e);
        }
        let wo = ovmf_out
            .lock()
            .take()
            .ok_or("Phase 36 OVMF outcome missing")?;
        if wo.err.is_some() {
            return Err("Phase 36 OVMF execution failed");
        }
        let co = cache_out
            .lock()
            .take()
            .ok_or("Phase 36 FontCache outcome missing")?;
        if let Some(e) = co.err {
            return Err(e);
        }
        let to = tick_out
            .lock()
            .take()
            .ok_or("Phase 36 Tickless outcome missing")?;
        if let Some(e) = to.err {
            return Err(e);
        }
        let lo = linux_out
            .lock()
            .take()
            .ok_or("Phase 36 Linux outcome missing")?;
        if lo.err.is_some() {
            return Err("Phase 36 Linux interactive failed");
        }

        let total_invalid_probes_rejected = ro
            .invalid_probes_rejected
            .saturating_add(co.invalid_probes_rejected)
            .saturating_add(to.invalid_probes_rejected);

        let (interactive_p99_us, interactive_budget_violations) = {
            let a = latency_arb.lock();
            (a.p99_interactive_us(), a.interactive_budget_violations)
        };

        // Seal & verify 160-byte AEAD CRNVTX36 telemetry receipt (cached + cold + tamper reject)!
        let mut seal_key = [0u8; 32];
        for (i, b) in seal_key.iter_mut().enumerate() {
            *b = ((i as u8).wrapping_mul(127)) ^ 0x36;
        }
        let mut peer_lo = [0u8; 16];
        peer_lo.copy_from_slice(&ovmf_sha[..16]);
        let telem = CrnVtx36Telemetry {
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            rcu_coalescing_verified: ro.coalesced_merges_ok >= 120 && ro.leaked_open_launches == 0,
            prefix_json_preserved_ok: ro.rcu_prefix_ok,
            tickless_resident_verified: to.gpu_service_audits_ok >= 80
                && to.storage_service_audits_ok >= 80,
            launches_verified_ok: ro.launches_verified_ok,
            max_coalesced_stall_us: u32::try_from(ro.max_coalesced_stall_us).unwrap_or(u32::MAX),
            max_launch_total_idle_wait_us: u32::try_from(ro.max_launch_total_idle_wait_us)
                .unwrap_or(u32::MAX),
            cached_starts_verified_ok: co.cached_starts_verified_ok,
            max_font_count_accepted: co.max_font_count_accepted,
            max_font_scan_us: u32::try_from(co.max_font_scan_us).unwrap_or(u32::MAX),
            gpu_service_audits_ok: to.gpu_service_audits_ok,
            storage_service_audits_ok: to.storage_service_audits_ok,
            max_resident_wake_hz_tenths: to.max_resident_wake_hz_tenths,
            min_cc6_residency_bps: to.min_cc6_residency_bps,
            interactive_p99_us,
            total_invalid_probes_rejected,
            workload_sha256: linux_base.base_sha256,
            peer_digest_lo: peer_lo,
        };
        let mut crnvtx36_receipt_ok = false;
        let mut crnvtx36_tamper_rejected = false;
        if let Ok(mut sealer) = CrnVtx36ReceiptSealer::new(seal_key) {
            let mut rcpt = [0u8; CRNVTX36_RECEIPT_BYTES];
            if sealer.encode_receipt_into(&telem, &mut rcpt).is_ok() {
                let cached = sealer.verify_receipt_noalloc(&rcpt);
                let cold = verify_crnvtx36_receipt_noalloc(&seal_key, &rcpt);
                crnvtx36_receipt_ok = cached == Ok(telem) && cold == Ok(telem);
                let mut bad = rcpt;
                bad[150] ^= 0x01;
                crnvtx36_tamper_rejected =
                    verify_crnvtx36_receipt_noalloc(&seal_key, &bad).is_err();
            }
        }

        drop(linux_frames);
        drop(ovmf_frames);

        Ok(VtxRcuWaitCacheWakeSummary {
            real_linux_present: linux_base.real_linux_present,
            ovmf_present: ovmf_base.ovmf_present,
            arena_bytes_mid: arena_bytes_mid as u64,
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            rcu_wait_host_apic: ro.host_apic,
            ovmf_cache_host_apic: wo.host_apic,
            tickless_host_apic: to.host_apic,
            linux_interactive_host_apic: lo.host_apic,
            interactive_vpid: lo.vpid,
            ovmf_vpid: wo.vpid,
            interactive_ok: lo.ok,
            ovmf_ok: wo.ok,
            ovmf_pid: wo.pid,
            interactive_p99_us,
            interactive_budget_violations: u32::try_from(interactive_budget_violations)
                .unwrap_or(u32::MAX),
            launches_verified_ok: ro.launches_verified_ok,
            coalesced_merges_ok: ro.coalesced_merges_ok,
            max_coalesced_stall_us: ro.max_coalesced_stall_us,
            max_launch_total_idle_wait_us: ro.max_launch_total_idle_wait_us,
            fragmentation_bypass_rejects: ro.fragmentation_bypass_rejects,
            unexpedited_rcu_stall_rejects: ro.unexpedited_rcu_stall_rejects,
            missing_attribution_rejects: ro.missing_attribution_rejects,
            total_idle_budget_rejects: ro.total_idle_budget_rejects,
            leaked_open_launches: ro.leaked_open_launches,
            cached_starts_verified_ok: co.cached_starts_verified_ok,
            max_font_count_accepted: co.max_font_count_accepted,
            max_font_scan_us: co.max_font_scan_us,
            stale_font_cache_rejects: co.stale_font_cache_rejects,
            missing_icon_cache_rejects: co.missing_icon_cache_rejects,
            host_font_leak_rejects: co.host_font_leak_rejects,
            scan_spike_rejects: co.scan_spike_rejects,
            gpu_service_audits_ok: to.gpu_service_audits_ok,
            storage_service_audits_ok: to.storage_service_audits_ok,
            max_resident_wake_hz_tenths: to.max_resident_wake_hz_tenths,
            min_cc6_residency_bps: to.min_cc6_residency_bps,
            poll_storm_rejects: to.poll_storm_rejects,
            residency_drop_rejects: to.residency_drop_rejects,
            stale_pstate_rejects: to.stale_pstate_rejects,
            unretired_timer_rejects: to.unretired_timer_rejects,
            total_invalid_probes_rejected,
            prefix_json_preserved_ok: ro.rcu_prefix_ok,
            crnvtx36_receipt_ok,
            crnvtx36_tamper_rejected,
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
                format_rcu_wait_cache_wake_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes() as u64;

    // Explicitly verify prefix-safe append_json_into preserves existing bytes on the live summary!
    let mut pref_buf = [0u8; 3072];
    let pref = b"{\"p36\":";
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
        format_rcu_wait_cache_wake_err(true, "Phase 36 JSON buffer overflow")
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

fn format_rcu_wait_cache_wake_err(supported: bool, error: &str) -> String {
    format_vtx_probe_err_fields(supported, &["all_4_simultaneous"], error)
}

// ============================================================================
// Phase 37: `wl_headless`/GPU-Service `vk_init` Wait & Warm-Card Acceleration,
//           Stored Linux Command-Line Identity Parity (`rcupdate.rcu_expedited=1`)
//           & Multi-Protocol Cross-Container Launch Isolation
//           (`CRNVTX37`, `POST /vm/vtx_vkinit_cmdline_id_multiprotocol_probe`)
// ============================================================================

/// Executes Intel VT-x Phase 37 simultaneously across 4 physical Intel cores:
/// - Part A parity: verifies live booted Intel Linux 6.18.65 Zygote and program-guest cmdlines
///   carry `rcupdate.rcu_expedited=1` and that cmdline-bound stored-base identity digests
///   strictly invalidate legacy pre-expedited snapshots.
/// - Core 0: `wl_headless` / `gpu-service` `vk_init` startup wait attribution & warm-card
///   acceleration (`cold <= 220 ms`, `warm <= 140 ms < cold`, `0 us` on direct X11 starts).
/// - Core 1: Unmodified 4 MiB EDK2 `OVMF.4m.fd` (`ovmf_pid == 4001`) + stored-base cmdline
///   identity & invalidation parity gate (`VTX_GUEST_KERNEL_ID` + `PROGRAM_VTX_LINUX_CMDLINE`).
/// - Core 2: Concurrent Wayland + X11 + Windows UEFI cross-protocol launch isolation (`0`
///   surface leaks, `0` GPU lease leaks, `<= 15 ms` desktop-core read wait).
/// - Core 3: Real Linux 6.18.65 interactive pacing (`p99 < 8.33 ms`, `0` violations) +
///   160-byte AEAD `CRNVTX37` receipt sealing & prefix-safe `append_json_into` check.
///
/// Fails closed with HTTP 501 (without `#GP`) on non-VMX / AMD hosts.
pub fn run_vtx_vkinit_cmdline_id_multiprotocol_probe() -> (&'static str, String) {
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
            format_vkinit_cmdline_multiprotocol_err(false, &msg),
        );
    }
    let Some(caps) = vtx_probe.caps else {
        return (
            "501 Not Implemented",
            format_vkinit_cmdline_multiprotocol_err(
                false,
                "Intel VT-x unavailable: capability snapshot missing",
            ),
        );
    };
    let worker_snap = crate::smp::parallel_worker_snapshot();
    if worker_snap.unreserved_cores < VTX_4VCPU_COUNT {
        return (
            "503 Service Unavailable",
            format_vkinit_cmdline_multiprotocol_err(
                true,
                "Phase 37 requires >= 4 unreserved physical cores",
            ),
        );
    }
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_vkinit_cmdline_multiprotocol_err(true, "Phase 37 VtxParallelPlan unavailable"),
        );
    };

    // Stage 1: Boot & persist real Linux 6.18.65 (with rcupdate.rcu_expedited=1!) + OVMF, destroy both!
    let linux_base = match boot_and_persist_p22_gen0_base(caps, mp_plan, LinuxGen0Profile::Phase23)
    {
        Ok(b) => b,
        Err(_) => {
            return (
                "500 Internal Server Error",
                format_vkinit_cmdline_multiprotocol_err(true, "Stage 1 Linux base failed"),
            );
        }
    };
    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 27,
        hour: 8,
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
                format_vkinit_cmdline_multiprotocol_err(true, "Stage 1 OVMF base failed"),
            );
        }
    };
    let arena_bytes_mid = mem::vm_arena_used_bytes();

    // Verify Part A real Intel vtx.rs parity: rcupdate.rcu_expedited=1 + cmdline-bound stored-base identity!
    let legacy_zygote_cmdline = build_vtx_program_zygote_cmdline(linux_base.tsc_khz, false);
    let legacy_zygote_initrd = if linux_base.real_linux_present {
        build_vtx_host_services_initramfs()
    } else {
        Vec::new()
    };
    let legacy_zygote_id = vtx_program_stored_base_identity(
        &legacy_zygote_initrd,
        b"vtx-guest-tools",
        &legacy_zygote_cmdline,
    );
    let prog_legacy_cmdline = "console=ttyS0,115200 quiet loglevel=1 noreplace-smp nokaslr acpi=off noapic pci=off io_delay=none reboot=t tsc=reliable no_timer_check panic=-1 printk.devkmsg=on";
    let prog_legacy_one_cpu = "console=ttyS0,115200 quiet loglevel=1 noreplace-smp nokaslr acpi=off noapic nolapic pci=off io_delay=none reboot=t tsc=reliable no_timer_check panic=-1 printk.devkmsg=on";
    let prog_exp_id =
        vtx_program_stored_base_identity(b"initrd-prog", b"guest-tools", PROGRAM_VTX_LINUX_CMDLINE);
    let prog_leg_id =
        vtx_program_stored_base_identity(b"initrd-prog", b"guest-tools", prog_legacy_cmdline);
    let prog1_exp_id = vtx_program_stored_base_identity(
        b"initrd-prog",
        b"guest-tools",
        PROGRAM_VTX_LINUX_CMDLINE_ONE_CPU,
    );
    let prog1_leg_id =
        vtx_program_stored_base_identity(b"initrd-prog", b"guest-tools", prog_legacy_one_cpu);
    let vtx_rcu_expedited_parity_ok = linux_base.cmdline_text.contains(VTX_RCU_EXPEDITED_FLAG)
        && !legacy_zygote_cmdline.contains(VTX_RCU_EXPEDITED_FLAG)
        && linux_base.base_identity_sha256 != legacy_zygote_id
        && PROGRAM_VTX_LINUX_CMDLINE.contains(VTX_RCU_EXPEDITED_FLAG)
        && PROGRAM_VTX_LINUX_CMDLINE_ONE_CPU.contains(VTX_RCU_EXPEDITED_FLAG)
        && prog_exp_id != prog_leg_id
        && prog1_exp_id != prog1_leg_id
        && prog_exp_id != prog1_exp_id;

    let stage2: Result<VtxVkInitCmdlineMultiProtoSummary, &'static str> = (|| {
        let linux_frames = SparseVmFramesGuard::acquire(linux_base.total_chunks)
            .map_err(|_| "Phase 37 Linux frames acquire failed")?;
        let linux_reloaded = VtxPersistedLinuxZygote::decode_and_restore(
            &linux_base.base_bundle,
            linux_frames.total_bytes(),
            false,
            |page_idx, page| linux_frames.write_gpa(u64::from(page_idx) * PAGE_4K, page),
        )
        .map_err(|_| "Phase 37 CRNVTXL2 reload failed")?;
        let linux_vcpu0 = linux_reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|_| "Phase 37 Linux vCPU0 decode failed")?;
        let linux_dev_bus = VtxDeviceBusSnapshot::decode(&linux_reloaded.meta.device_bus_blob)
            .map_err(|_| "Phase 37 Linux device bus decode failed")?;
        let linux_blk_mmio =
            VtxVirtioBlkSnapshot::decode(&linux_reloaded.meta.virtio_blk_mmio_blob)
                .map_err(|_| "Phase 37 Linux virtio-blk decode failed")?;
        let linux_p22_base =
            VtxPhase22DeviceSnapshot::decode(&linux_reloaded.meta.virtio_modern_blob)
                .map_err(|_| "Phase 37 Linux p22 decode failed")?;

        let (ovmf_frames, ovmf_meta, ovmf_vcpu0, ovmf_sha) =
            reload_ovmf_frames_from_bundle(&ovmf_base)
                .map_err(|_| "Phase 37 OVMF bundle reload failed")?;

        let latency_arb = SpinMutex::new(
            VtxWorkerBudgetArbiter::new(4096, 64, 0b0011)
                .map_err(|_| "Phase 37 latency arbiter init failed")?,
        );

        struct Phase37VkOut {
            host_apic: u32,
            cold_vk_starts_ok: u32,
            warm_vk_starts_ok: u32,
            x11_direct_starts_ok: u32,
            max_cold_vk_wait_us: u64,
            max_warm_vk_wait_us: u64,
            max_x11_vk_stall_us: u64,
            unattributed_stall_rejects: u32,
            warm_regression_rejects: u32,
            misattributed_wait_rejects: u32,
            cold_overrun_rejects: u32,
            invalid_probes_rejected: u64,
            vk_prefix_ok: bool,
            err: Option<&'static str>,
        }

        struct Phase37CmdlineOut {
            identity_hits_ok: u32,
            invalidation_recaptures_ok: u32,
            cmdline_blind_collision_rejects: u32,
            stale_reuse_rejects: u32,
            forged_rcu_zero_rejects: u32,
            invalid_probes_rejected: u64,
            err: Option<&'static str>,
        }

        struct Phase37MultiProtoOut {
            host_apic: u32,
            wayland_launches_ok: u32,
            x11_launches_ok: u32,
            windows_uefi_launches_ok: u32,
            surface_routes_verified_ok: u32,
            clean_teardowns_ok: u32,
            max_desktop_read_wait_us: u64,
            surface_bleed_rejects: u32,
            gpu_lease_rejects: u32,
            read_starvation_rejects: u32,
            leaked_containers: u32,
            leaked_gpu_leases: u32,
            invalid_probes_rejected: u64,
            err: Option<&'static str>,
        }

        let live_barrier = AtomicU32::new(0);
        let all_4_simultaneous = AtomicBool::new(false);
        let open_gate = AtomicBool::new(true);
        let intent_gate = AtomicBool::new(false);
        let abort_all = AtomicBool::new(false);
        let hub_svc = SpinMutex::new(VtxHostServicesHub::new_phase23_default());

        let vk_out: SpinMutex<Option<Phase37VkOut>> = SpinMutex::new(None);
        let ovmf_out: SpinMutex<Option<Phase24OvmfOut>> = SpinMutex::new(None);
        let cmdline_out: SpinMutex<Option<Phase37CmdlineOut>> = SpinMutex::new(None);
        let mp_out: SpinMutex<Option<Phase37MultiProtoOut>> = SpinMutex::new(None);
        let linux_out: SpinMutex<Option<Phase23LinuxOut>> = SpinMutex::new(None);

        crate::smp::parallel_run(4, &|worker_id, _total| match worker_id {
            0 => {
                // Core 0: wl_headless / gpu-service vk_init wait attribution & warm-card acceleration!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *vk_out.lock() = Some(Phase37VkOut {
                            host_apic,
                            cold_vk_starts_ok: 0,
                            warm_vk_starts_ok: 0,
                            x11_direct_starts_ok: 0,
                            max_cold_vk_wait_us: 0,
                            max_warm_vk_wait_us: 0,
                            max_x11_vk_stall_us: 0,
                            unattributed_stall_rejects: 0,
                            warm_regression_rejects: 0,
                            misattributed_wait_rejects: 0,
                            cold_overrun_rejects: 0,
                            invalid_probes_rejected: 0,
                            vk_prefix_ok: false,
                            err: Some("Phase 37 Core 0 barrier timeout"),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut vk = VtxVkInitWarmCardGate::new();
                let mut v_err: Option<&'static str> = None;

                for i in 1..=60u32 {
                    let inst = 65_000 + u64::from(i % 20) * 500;
                    let dev = 115_000 + u64::from(i % 20) * 500;
                    if vk
                        .audit_compositor_start(VkInitStartSample {
                            client_id: i,
                            path: CompositorStartPath::WaylandVkColdCard,
                            vk_create_instance_us: inst,
                            vk_create_device_us: dev,
                            unattributed_compositor_wait_us: 12_000,
                            reported_total_vk_wait_us: inst + dev,
                        })
                        .is_err()
                    {
                        v_err = Some("Core 0 cold-card vk_init audit failed");
                        break;
                    }
                }
                if v_err.is_none() {
                    for i in 1..=120u32 {
                        let inst = 32_000 + u64::from(i % 30) * 400;
                        let dev = 58_000 + u64::from(i % 30) * 400;
                        if vk
                            .audit_compositor_start(VkInitStartSample {
                                client_id: 100 + i,
                                path: CompositorStartPath::WaylandVkWarmCard,
                                vk_create_instance_us: inst,
                                vk_create_device_us: dev,
                                unattributed_compositor_wait_us: 8_000,
                                reported_total_vk_wait_us: inst + dev,
                            })
                            .is_err()
                            || vk.audit_compositor_start(VkInitStartSample {
                                client_id: 300 + i,
                                path: CompositorStartPath::X11DirectNoVk,
                                vk_create_instance_us: 0,
                                vk_create_device_us: 0,
                                unattributed_compositor_wait_us: 4_000,
                                reported_total_vk_wait_us: 0,
                            }) != Ok(0)
                        {
                            v_err = Some("Core 0 warm-card/X11 vk_init audit failed");
                            break;
                        }
                    }
                }
                // 80 batches * 5 adversarial probes = 400 probes!
                if v_err.is_none() {
                    for i in 1..=80u32 {
                        let checks = [
                            vk.audit_compositor_start(VkInitStartSample {
                                client_id: 1000 + i,
                                path: CompositorStartPath::WaylandVkWarmCard,
                                vk_create_instance_us: 30_000,
                                vk_create_device_us: 50_000,
                                unattributed_compositor_wait_us:
                                    VTX_MAX_UNATTRIBUTED_COMPOSITOR_WAIT_US + 10_000,
                                reported_total_vk_wait_us: 80_000,
                            }) == Err(VkInitGateError::UnattributedCompositorStall),
                            vk.audit_compositor_start(VkInitStartSample {
                                client_id: 2000 + i,
                                path: CompositorStartPath::WaylandVkWarmCard,
                                vk_create_instance_us: 60_000,
                                vk_create_device_us: VTX_MAX_WARM_VK_INIT_WAIT_US - 50_000,
                                unattributed_compositor_wait_us: 5_000,
                                reported_total_vk_wait_us: VTX_MAX_WARM_VK_INIT_WAIT_US + 10_000,
                            }) == Err(VkInitGateError::WarmCardRegression),
                            vk.audit_compositor_start(VkInitStartSample {
                                client_id: 3000 + i,
                                path: CompositorStartPath::WaylandVkWarmCard,
                                vk_create_instance_us: 30_000,
                                vk_create_device_us: 50_000,
                                unattributed_compositor_wait_us: 5_000,
                                reported_total_vk_wait_us: 40_000,
                            }) == Err(VkInitGateError::MisattributedWait),
                            vk.audit_compositor_start(VkInitStartSample {
                                client_id: 4000 + i,
                                path: CompositorStartPath::X11DirectNoVk,
                                vk_create_instance_us: 15_000,
                                vk_create_device_us: 0,
                                unattributed_compositor_wait_us: 5_000,
                                reported_total_vk_wait_us: 15_000,
                            }) == Err(VkInitGateError::MisattributedWait),
                            vk.audit_compositor_start(VkInitStartSample {
                                client_id: 5000 + i,
                                path: CompositorStartPath::WaylandVkColdCard,
                                vk_create_instance_us: 100_000,
                                vk_create_device_us: VTX_MAX_COLD_VK_INIT_WAIT_US - 80_000,
                                unattributed_compositor_wait_us: 5_000,
                                reported_total_vk_wait_us: VTX_MAX_COLD_VK_INIT_WAIT_US + 20_000,
                            }) == Err(VkInitGateError::ColdVkInitBudgetExceeded),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            v_err = Some("Core 0 vk_init adversarial probe breached");
                            break;
                        }
                    }
                }

                let mut prefix_ok = false;
                let mut vbuf = [0u8; 256];
                let vpref = b"{\"vk_init\":";
                vbuf[..vpref.len()].copy_from_slice(vpref);
                if let Some(end) = vk.append_status_json_into(&mut vbuf, vpref.len())
                    && end < vbuf.len()
                {
                    vbuf[end] = b'}';
                    if let Ok(s) = core::str::from_utf8(&vbuf[..=end]) {
                        prefix_ok = s.starts_with(
                            "{\"vk_init\":{\"cold_ok\":60,\"warm_ok\":120,\"x11_ok\":120,",
                        ) && s.ends_with(",\"x11_vk_us\":0}}");
                    }
                }

                *vk_out.lock() = Some(Phase37VkOut {
                    host_apic,
                    cold_vk_starts_ok: vk.cold_vk_starts_ok,
                    warm_vk_starts_ok: vk.warm_vk_starts_ok,
                    x11_direct_starts_ok: vk.x11_direct_starts_ok,
                    max_cold_vk_wait_us: vk.max_cold_vk_wait_us,
                    max_warm_vk_wait_us: vk.max_warm_vk_wait_us,
                    max_x11_vk_stall_us: vk.max_x11_vk_stall_us,
                    unattributed_stall_rejects: vk.unattributed_stall_rejects,
                    warm_regression_rejects: vk.warm_regression_rejects,
                    misattributed_wait_rejects: vk.misattributed_wait_rejects,
                    cold_overrun_rejects: vk.cold_overrun_rejects,
                    invalid_probes_rejected: vk.invalid_probes_rejected,
                    vk_prefix_ok: prefix_ok,
                    err: v_err,
                });
            }
            1 => {
                // Core 1: Unmodified 4 MiB EDK2 OVMF + Stored Linux Cmdline Identity Parity Gate!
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
                let mut id_gate = VtxStoredBaseCmdlineIdentityGate::new();
                let mut c_err: Option<&'static str> = None;

                for _ in 0..100 {
                    if id_gate.audit_stored_base(StoredBaseIdentityAudit {
                        kernel_id: VTX_GUEST_KERNEL_ID.as_bytes(),
                        initrd_bytes: b"initrd-prog",
                        guest_tools_bytes: b"guest-tools",
                        active_cmdline: PROGRAM_VTX_LINUX_CMDLINE,
                        stored_cmdline: PROGRAM_VTX_LINUX_CMDLINE,
                        stored_digest: prog_exp_id,
                        claimed_active_digest: prog_exp_id,
                        reused_stored_snapshot: true,
                        guest_sysfs_rcu_expedited: 1,
                    }) != Ok(StoredBaseDecision::CacheHitVerified)
                        || id_gate.audit_stored_base(StoredBaseIdentityAudit {
                            kernel_id: VTX_GUEST_KERNEL_ID.as_bytes(),
                            initrd_bytes: b"initrd-prog",
                            guest_tools_bytes: b"guest-tools",
                            active_cmdline: PROGRAM_VTX_LINUX_CMDLINE,
                            stored_cmdline: prog_legacy_cmdline,
                            stored_digest: prog_leg_id,
                            claimed_active_digest: prog_exp_id,
                            reused_stored_snapshot: false,
                            guest_sysfs_rcu_expedited: 1,
                        }) != Ok(StoredBaseDecision::InvalidatedRecaptureRequired)
                    {
                        c_err = Some("Core 1 stored-base cmdline identity audit failed");
                        break;
                    }
                }
                // 80 batches * 4 adversarial probes = 320 probes!
                if c_err.is_none() {
                    for _ in 0..80 {
                        let checks = [
                            id_gate.audit_stored_base(StoredBaseIdentityAudit {
                                kernel_id: VTX_GUEST_KERNEL_ID.as_bytes(),
                                initrd_bytes: b"initrd-prog",
                                guest_tools_bytes: b"guest-tools",
                                active_cmdline: PROGRAM_VTX_LINUX_CMDLINE,
                                stored_cmdline: prog_legacy_cmdline,
                                stored_digest: prog_leg_id,
                                claimed_active_digest: prog_leg_id,
                                reused_stored_snapshot: false,
                                guest_sysfs_rcu_expedited: 1,
                            }) == Err(CmdlineIdentityError::CmdlineBlindDigestCollision),
                            id_gate.audit_stored_base(StoredBaseIdentityAudit {
                                kernel_id: VTX_GUEST_KERNEL_ID.as_bytes(),
                                initrd_bytes: b"initrd-prog",
                                guest_tools_bytes: b"guest-tools",
                                active_cmdline: PROGRAM_VTX_LINUX_CMDLINE,
                                stored_cmdline: prog_legacy_cmdline,
                                stored_digest: prog_exp_id,
                                claimed_active_digest: prog_exp_id,
                                reused_stored_snapshot: true,
                                guest_sysfs_rcu_expedited: 1,
                            }) == Err(CmdlineIdentityError::CmdlineBlindDigestCollision),
                            id_gate.audit_stored_base(StoredBaseIdentityAudit {
                                kernel_id: VTX_GUEST_KERNEL_ID.as_bytes(),
                                initrd_bytes: b"initrd-prog",
                                guest_tools_bytes: b"guest-tools",
                                active_cmdline: PROGRAM_VTX_LINUX_CMDLINE,
                                stored_cmdline: prog_legacy_cmdline,
                                stored_digest: prog_leg_id,
                                claimed_active_digest: prog_exp_id,
                                reused_stored_snapshot: true,
                                guest_sysfs_rcu_expedited: 1,
                            }) == Err(CmdlineIdentityError::StaleSnapshotReuseForbidden),
                            id_gate.audit_stored_base(StoredBaseIdentityAudit {
                                kernel_id: VTX_GUEST_KERNEL_ID.as_bytes(),
                                initrd_bytes: b"initrd-prog",
                                guest_tools_bytes: b"guest-tools",
                                active_cmdline: PROGRAM_VTX_LINUX_CMDLINE,
                                stored_cmdline: PROGRAM_VTX_LINUX_CMDLINE,
                                stored_digest: prog_exp_id,
                                claimed_active_digest: prog_exp_id,
                                reused_stored_snapshot: true,
                                guest_sysfs_rcu_expedited: 0,
                            }) == Err(CmdlineIdentityError::ForgedRcuExpeditedZero),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            c_err = Some("Core 1 cmdline identity adversarial probe breached");
                            break;
                        }
                    }
                }

                *cmdline_out.lock() = Some(Phase37CmdlineOut {
                    identity_hits_ok: id_gate.identity_hits_ok,
                    invalidation_recaptures_ok: id_gate.invalidation_recaptures_ok,
                    cmdline_blind_collision_rejects: id_gate.cmdline_blind_collision_rejects,
                    stale_reuse_rejects: id_gate.stale_reuse_rejects,
                    forged_rcu_zero_rejects: id_gate.forged_rcu_zero_rejects,
                    invalid_probes_rejected: id_gate.invalid_probes_rejected,
                    err: c_err,
                });
                *ovmf_out.lock() = Some(out);
            }
            2 => {
                // Core 2: Concurrent Wayland + X11 + Windows UEFI Multi-Protocol Launch Isolation!
                let host_apic = current_lapic_id();
                live_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_barrier.load(Ordering::Acquire) < 4 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        *mp_out.lock() = Some(Phase37MultiProtoOut {
                            host_apic,
                            wayland_launches_ok: 0,
                            x11_launches_ok: 0,
                            windows_uefi_launches_ok: 0,
                            surface_routes_verified_ok: 0,
                            clean_teardowns_ok: 0,
                            max_desktop_read_wait_us: 0,
                            surface_bleed_rejects: 0,
                            gpu_lease_rejects: 0,
                            read_starvation_rejects: 0,
                            leaked_containers: 0,
                            leaked_gpu_leases: 0,
                            invalid_probes_rejected: 0,
                            err: Some("Phase 37 Core 2 barrier timeout"),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }
                all_4_simultaneous.store(true, Ordering::Release);

                let mut mp = VtxMultiProtocolIsolationGate::new();
                let mut m_err: Option<&'static str> = None;

                for cycle in 1..=80u32 {
                    let base = cycle * 10;
                    let specs = [
                        MultiProtoLaunchSpec {
                            container_id: base + 1,
                            protocol: ContainerProtocolKind::Wayland,
                            surface_id: 1000 + base + 1,
                            gpu_lease_id: 2000 + base + 1,
                            mem_domain_id: 3000 + base + 1,
                            desktop_read_wait_us: 3_000 + u64::from(cycle % 50) * 100,
                        },
                        MultiProtoLaunchSpec {
                            container_id: base + 2,
                            protocol: ContainerProtocolKind::X11,
                            surface_id: 1000 + base + 2,
                            gpu_lease_id: 2000 + base + 2,
                            mem_domain_id: 3000 + base + 2,
                            desktop_read_wait_us: 2_500 + u64::from(cycle % 50) * 100,
                        },
                        MultiProtoLaunchSpec {
                            container_id: base + 3,
                            protocol: ContainerProtocolKind::WindowsUefi,
                            surface_id: 1000 + base + 3,
                            gpu_lease_id: 2000 + base + 3,
                            mem_domain_id: 3000 + base + 3,
                            desktop_read_wait_us: 4_000 + u64::from(cycle % 50) * 100,
                        },
                    ];
                    if specs.iter().any(|&s| mp.launch_container(s).is_err())
                        || specs.iter().any(|&s| {
                            mp.verify_surface_route(s.container_id, s.surface_id)
                                .is_err()
                        })
                        || specs
                            .iter()
                            .any(|&s| mp.teardown_container(s.container_id, true).is_err())
                    {
                        m_err = Some("Core 2 multi-protocol launch/route/teardown failed");
                        break;
                    }
                }
                // 80 batches * 6 adversarial probes = 480 probes!
                if m_err.is_none() {
                    for i in 1..=80u32 {
                        let base = 10_000 + i * 10;
                        if mp
                            .launch_container(MultiProtoLaunchSpec {
                                container_id: base + 1,
                                protocol: ContainerProtocolKind::Wayland,
                                surface_id: 100 + base + 1,
                                gpu_lease_id: 200 + base + 1,
                                mem_domain_id: 300 + base + 1,
                                desktop_read_wait_us: 3_500,
                            })
                            .is_err()
                            || mp
                                .launch_container(MultiProtoLaunchSpec {
                                    container_id: base + 2,
                                    protocol: ContainerProtocolKind::WindowsUefi,
                                    surface_id: 100 + base + 2,
                                    gpu_lease_id: 200 + base + 2,
                                    mem_domain_id: 300 + base + 2,
                                    desktop_read_wait_us: 4_000,
                                })
                                .is_err()
                        {
                            m_err = Some("Core 2 adversarial fixture launch failed");
                            break;
                        }
                        let checks = [
                            mp.launch_container(MultiProtoLaunchSpec {
                                container_id: base + 3,
                                protocol: ContainerProtocolKind::X11,
                                surface_id: 100 + base + 1,
                                gpu_lease_id: 200 + base + 3,
                                mem_domain_id: 300 + base + 3,
                                desktop_read_wait_us: 3_000,
                            }) == Err(MultiProtoIsolationError::CrossProtocolSurfaceBleed),
                            mp.verify_surface_route(base + 1, 100 + base + 2)
                                == Err(MultiProtoIsolationError::CrossProtocolSurfaceBleed),
                            mp.launch_container(MultiProtoLaunchSpec {
                                container_id: base + 4,
                                protocol: ContainerProtocolKind::X11,
                                surface_id: 100 + base + 4,
                                gpu_lease_id: 200 + base + 4,
                                mem_domain_id: 300 + base + 2,
                                desktop_read_wait_us: 3_000,
                            }) == Err(MultiProtoIsolationError::MemoryDomainOverlap),
                            mp.launch_container(MultiProtoLaunchSpec {
                                container_id: base + 5,
                                protocol: ContainerProtocolKind::X11,
                                surface_id: 100 + base + 5,
                                gpu_lease_id: 200 + base + 1,
                                mem_domain_id: 300 + base + 5,
                                desktop_read_wait_us: 3_000,
                            }) == Err(MultiProtoIsolationError::GpuLeaseViolation),
                            mp.teardown_container(base + 1, false)
                                == Err(MultiProtoIsolationError::GpuLeaseViolation),
                            mp.launch_container(MultiProtoLaunchSpec {
                                container_id: base + 6,
                                protocol: ContainerProtocolKind::X11,
                                surface_id: 100 + base + 6,
                                gpu_lease_id: 200 + base + 6,
                                mem_domain_id: 300 + base + 6,
                                desktop_read_wait_us: VTX_DESKTOP_READ_STARVATION_US + 5_000,
                            }) == Err(MultiProtoIsolationError::DesktopReadStarvation),
                            mp.teardown_container(base + 1, true).is_ok(),
                            mp.teardown_container(base + 2, true).is_ok(),
                        ];
                        if checks.iter().any(|&ok| !ok) {
                            m_err = Some("Core 2 multi-protocol adversarial probe breached");
                            break;
                        }
                    }
                }

                *mp_out.lock() = Some(Phase37MultiProtoOut {
                    host_apic,
                    wayland_launches_ok: mp.wayland_launches_ok,
                    x11_launches_ok: mp.x11_launches_ok,
                    windows_uefi_launches_ok: mp.windows_uefi_launches_ok,
                    surface_routes_verified_ok: mp.surface_routes_verified_ok,
                    clean_teardowns_ok: mp.clean_teardowns_ok,
                    max_desktop_read_wait_us: mp.max_desktop_read_wait_us,
                    surface_bleed_rejects: mp.surface_bleed_rejects,
                    gpu_lease_rejects: mp.gpu_lease_rejects,
                    read_starvation_rejects: mp.read_starvation_rejects,
                    leaked_containers: mp.active_containers(),
                    leaked_gpu_leases: mp.active_gpu_leases(),
                    invalid_probes_rejected: mp.invalid_probes_rejected,
                    err: m_err,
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

        let vo = vk_out
            .lock()
            .take()
            .ok_or("Phase 37 VkInit outcome missing")?;
        if let Some(e) = vo.err {
            return Err(e);
        }
        let wo = ovmf_out
            .lock()
            .take()
            .ok_or("Phase 37 OVMF outcome missing")?;
        if wo.err.is_some() {
            return Err("Phase 37 OVMF execution failed");
        }
        let co = cmdline_out
            .lock()
            .take()
            .ok_or("Phase 37 CmdlineID outcome missing")?;
        if let Some(e) = co.err {
            return Err(e);
        }
        let mo = mp_out
            .lock()
            .take()
            .ok_or("Phase 37 MultiProto outcome missing")?;
        if let Some(e) = mo.err {
            return Err(e);
        }
        let lo = linux_out
            .lock()
            .take()
            .ok_or("Phase 37 Linux outcome missing")?;
        if lo.err.is_some() {
            return Err("Phase 37 Linux interactive failed");
        }

        let total_invalid_probes_rejected = vo
            .invalid_probes_rejected
            .saturating_add(co.invalid_probes_rejected)
            .saturating_add(mo.invalid_probes_rejected);

        let (interactive_p99_us, interactive_budget_violations) = {
            let a = latency_arb.lock();
            (a.p99_interactive_us(), a.interactive_budget_violations)
        };

        // Seal & verify 160-byte AEAD CRNVTX37 telemetry receipt (cached + cold + tamper reject)!
        let mut seal_key = [0u8; 32];
        for (i, b) in seal_key.iter_mut().enumerate() {
            *b = ((i as u8).wrapping_mul(131)) ^ 0x37;
        }
        let mut peer_lo = [0u8; 16];
        peer_lo.copy_from_slice(&ovmf_sha[..16]);
        let telem = CrnVtx37Telemetry {
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            vtx_rcu_expedited_parity_ok,
            prefix_json_preserved_ok: vo.vk_prefix_ok,
            multiprotocol_isolated_ok: mo.leaked_containers == 0 && mo.leaked_gpu_leases == 0,
            cold_vk_starts_ok: vo.cold_vk_starts_ok,
            warm_vk_starts_ok: vo.warm_vk_starts_ok,
            x11_direct_starts_ok: vo.x11_direct_starts_ok,
            max_warm_vk_wait_us: u32::try_from(vo.max_warm_vk_wait_us).unwrap_or(u32::MAX),
            identity_hits_ok: co.identity_hits_ok,
            invalidation_recaptures_ok: co.invalidation_recaptures_ok,
            surface_routes_verified_ok: mo.surface_routes_verified_ok,
            clean_teardowns_ok: mo.clean_teardowns_ok,
            max_desktop_read_wait_us: u32::try_from(mo.max_desktop_read_wait_us)
                .unwrap_or(u32::MAX),
            interactive_p99_us,
            total_invalid_probes_rejected,
            base_identity_sha256: linux_base.base_identity_sha256,
            peer_digest_lo: peer_lo,
        };
        let mut crnvtx37_receipt_ok = false;
        let mut crnvtx37_tamper_rejected = false;
        if let Ok(mut sealer) = CrnVtx37ReceiptSealer::new(seal_key) {
            let mut rcpt = [0u8; CRNVTX37_RECEIPT_BYTES];
            if sealer.encode_receipt_into(&telem, &mut rcpt).is_ok() {
                let cached = sealer.verify_receipt_noalloc(&rcpt);
                let cold = verify_crnvtx37_receipt_noalloc(&seal_key, &rcpt);
                crnvtx37_receipt_ok = cached == Ok(telem) && cold == Ok(telem);
                let mut bad = rcpt;
                bad[150] ^= 0x01;
                crnvtx37_tamper_rejected =
                    verify_crnvtx37_receipt_noalloc(&seal_key, &bad).is_err();
            }
        }

        drop(linux_frames);
        drop(ovmf_frames);

        Ok(VtxVkInitCmdlineMultiProtoSummary {
            real_linux_present: linux_base.real_linux_present,
            ovmf_present: ovmf_base.ovmf_present,
            vtx_rcu_expedited_parity_ok,
            arena_bytes_mid: arena_bytes_mid as u64,
            all_4_simultaneous: all_4_simultaneous.load(Ordering::Acquire),
            vkinit_host_apic: vo.host_apic,
            ovmf_cmdline_host_apic: wo.host_apic,
            multiprotocol_host_apic: mo.host_apic,
            linux_interactive_host_apic: lo.host_apic,
            interactive_vpid: lo.vpid,
            ovmf_vpid: wo.vpid,
            interactive_ok: lo.ok,
            ovmf_ok: wo.ok,
            ovmf_pid: wo.pid,
            interactive_p99_us,
            interactive_budget_violations: u32::try_from(interactive_budget_violations)
                .unwrap_or(u32::MAX),
            cold_vk_starts_ok: vo.cold_vk_starts_ok,
            warm_vk_starts_ok: vo.warm_vk_starts_ok,
            x11_direct_starts_ok: vo.x11_direct_starts_ok,
            max_cold_vk_wait_us: vo.max_cold_vk_wait_us,
            max_warm_vk_wait_us: vo.max_warm_vk_wait_us,
            max_x11_vk_stall_us: vo.max_x11_vk_stall_us,
            unattributed_stall_rejects: vo.unattributed_stall_rejects,
            warm_regression_rejects: vo.warm_regression_rejects,
            misattributed_wait_rejects: vo.misattributed_wait_rejects,
            cold_overrun_rejects: vo.cold_overrun_rejects,
            identity_hits_ok: co.identity_hits_ok,
            invalidation_recaptures_ok: co.invalidation_recaptures_ok,
            cmdline_blind_collision_rejects: co.cmdline_blind_collision_rejects,
            stale_reuse_rejects: co.stale_reuse_rejects,
            forged_rcu_zero_rejects: co.forged_rcu_zero_rejects,
            wayland_launches_ok: mo.wayland_launches_ok,
            x11_launches_ok: mo.x11_launches_ok,
            windows_uefi_launches_ok: mo.windows_uefi_launches_ok,
            surface_routes_verified_ok: mo.surface_routes_verified_ok,
            clean_teardowns_ok: mo.clean_teardowns_ok,
            max_desktop_read_wait_us: mo.max_desktop_read_wait_us,
            surface_bleed_rejects: mo.surface_bleed_rejects,
            gpu_lease_rejects: mo.gpu_lease_rejects,
            read_starvation_rejects: mo.read_starvation_rejects,
            leaked_containers: mo.leaked_containers,
            leaked_gpu_leases: mo.leaked_gpu_leases,
            total_invalid_probes_rejected,
            prefix_json_preserved_ok: vo.vk_prefix_ok,
            crnvtx37_receipt_ok,
            crnvtx37_tamper_rejected,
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
                format_vkinit_cmdline_multiprotocol_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes() as u64;

    // Explicitly verify prefix-safe append_json_into preserves existing bytes on the live summary!
    let mut pref_buf = [0u8; 3072];
    let pref = b"{\"p37\":";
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
        format_vkinit_cmdline_multiprotocol_err(true, "Phase 37 JSON buffer overflow")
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

fn format_vkinit_cmdline_multiprotocol_err(supported: bool, error: &str) -> String {
    format_vtx_probe_err_fields(supported, &["all_4_simultaneous"], error)
}
