use crate::sync::SpinMutex;
use crate::{cpu, mem};
use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use cranos_runtime::guest_kernel;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{
    EptMemoryType, EptPermissions, EptPlan, EptRangeRequest, VTX_LINUX_MAX_RAM_BYTES,
    VTX_LINUX_MIN_RAM_BYTES, VmcsField, VtxLinuxBootPlan,
};
use cranos_runtime::vtx_smp::VtxSmpCoordinator;
use cranos_runtime::vtx_smp_huge::{
    VTX_SH_EXPECTED_ATOMIC_TOTAL, VTX_SH_IPI_ROUNDS, VTX_SH_MAILBOX_GPA, VTX_SH_RAM_BYTES,
    VtxEptHugepageStats, VtxSmpGuest, VtxSmpHugeProbeSummary, populate_vtx_smp_huge_ram,
    smp_huge_bsp_guest_state,
};
use cranos_runtime::vtx_snd_mp::VtxParallelPlan;
use cranos_runtime::vtx_virtio::{VTX_VIRTIO_GSI, VtxVirtioBlk, build_vtx_virtio_probe_disk};
use cranos_runtime::vtx_zygote::{
    VTX_ZYGOTE_CLONE_A_ID, VTX_ZYGOTE_CLONE_B_ID, VTX_ZYGOTE_SENTINEL, VTX_ZYGOTE_VMCALL_DONE,
    VTX_ZYGOTE_VMCALL_READY, VtxZygoteCloneOutcome, VtxZygoteIsolationVerdict, VtxZygoteSnapshot,
    build_vtx_zygote_initramfs,
};

use super::super::ept::{EptTable, GuestRamBacking, VmArenaGuard};
use super::super::vcpu::VtxVcpu;
use super::super::vmx_ops::{
    DEFAULT_VTX_LINUX_CMDLINE, EMBEDDED_LINUX_KERNEL, GuestSyscallMsrGuard, ShadowMsrMap,
    VTX_LINUX_VIRTIO_MMIO_GPA, VTX_PROBE_LOCK, ZygoteStageConfig, current_lapic_id,
    ensure_ap_vmx_feature_control, ensure_current_core_tss_for_vmx, format_vtx_probe_err_fields,
    merge_json_object, probe, vmread,
};
use super::super::zygote::read_arena_u64;
use super::core_vcpu::{ParallelSmpCoreVcpu, ParallelSmpWorkerOutcome};

/// Runs the live Phase 14 Intel VT-x simultaneous multi-core AP SMP + 2 MiB EPT hugepage lazy CoW
/// proof (`POST /vm/vtx_smp_huge_probe`):
/// - **Part 1 (Simultaneous Dual-Core Shared-EPT SMP)**: maps 2 MiB shared guest RAM via ONE 2 MiB
///   EPT hugepage and executes vCPU 0 (BSP) and vCPU 1 (AP) simultaneously on two distinct physical
///   Intel cores (`vcpu0_host_apic != vcpu1_host_apic`) sharing the same `EPTP`:
///   - Real-mode `INIT -> SIPI(0x08) -> SIPI(0x08)` AP bring-up (proving real-mode trampoline +
///     duplicate-SIPI ignore once Running),
///   - Concurrent hardware `lock xadd` atomics across physical cores (`1000 + 1000 = 2000`),
///   - 4-round bidirectional Fixed IPI ping-pong (`0x60 <-> 0x61`) via `VtxVirtualLapic` +
///     `VM_ENTRY_INTR_INFO_FIELD` + EOI, plus `CRNVTXH1` snapshot CRC verification.
/// - **Part 2 (2 MiB EPT Hugepages + Lazy 2 MiB -> 4 KiB CoW Split on Real Linux 6.18.65)**:
///   - Cold-boots Linux 6.18.65 on `64` × 2 MiB EPT hugepages (`table_pages_4k == 3`, 512× fewer
///     leaves than 4 KiB-only), checkpoints Ring-3, forks Clone A and Clone B with read-only 2 MiB
///     EPT hugepages (`huge_2m_pages_before_cow == 64`), and verifies lazy 2 MiB -> 4 KiB splitting
///     (`lazy_splits > 0`, `cow_4k_pages > lazy_splits`, `untouched_huge_2m > 0`), strict clone
///     isolation, and **`arena_bytes_after == 0`**.
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without `#GP`.
pub fn run_vtx_smp_huge_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_smp_huge_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_smp_huge_probe_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    if EMBEDDED_LINUX_KERNEL.is_empty() {
        return (
            "422 Unprocessable Entity",
            format_smp_huge_probe_err(true, String::from(guest_kernel::MISSING)),
        );
    }
    let worker_snap = crate::smp::parallel_worker_snapshot();
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_smp_huge_probe_err(
                true,
                format!(
                    "need >= 2 unreserved physical cores for simultaneous SMP VT-x (have {})",
                    worker_snap.unreserved_cores
                ),
            ),
        );
    };

    // ========================================================================
    // Part 1: Simultaneous 2-vCPU Shared-EPT SMP on Two Distinct Physical Cores
    // ========================================================================
    let mut smp_arena = match VmArenaGuard::acquire(VTX_SH_RAM_BYTES) {
        Ok(a) => a,
        Err(err) => {
            return (
                "503 Service Unavailable",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    if let Err(err) = populate_vtx_smp_huge_ram(smp_arena.as_mut_slice()) {
        drop(smp_arena);
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, format!("populate SMP RAM failed: {err:?}")),
        );
    }
    let smp_ram_hpa = smp_arena.phys_addr();
    let smp_ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: smp_ram_hpa,
            size: VTX_SH_RAM_BYTES as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            drop(smp_arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, format!("build shared SMP EPT plan: {err:?}")),
            );
        }
    };
    let smp_ept = match EptTable::from_plan(&caps, &smp_ept_plan) {
        Ok(t) => t,
        Err(err) => {
            drop(smp_arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    let shared_eptp = smp_ept.eptp();
    let bsp_guest_state = match smp_huge_bsp_guest_state(&caps) {
        Ok(s) => s,
        Err(err) => {
            drop(smp_ept);
            drop(smp_arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, format!("invalid SMP BSP VMCS state: {err:?}")),
            );
        }
    };
    let smp_guest = match VtxSmpGuest::new(2) {
        Ok(g) => SpinMutex::new(g),
        Err(err) => {
            drop(smp_ept);
            drop(smp_arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, format!("VtxSmpGuest init failed: {err:?}")),
            );
        }
    };

    let in_vmx_barrier = AtomicU32::new(0);
    let both_in_vmx = AtomicBool::new(false);
    let abort_smp = AtomicBool::new(false);
    let smp_outcomes: [SpinMutex<Option<ParallelSmpWorkerOutcome>>; 2] =
        [SpinMutex::new(None), SpinMutex::new(None)];

    let smp_t0 = cpu::now_nanos();
    crate::smp::parallel_run(mp_plan.parallel_workers, &|worker_id, _total| {
        let vcpu_idx = if worker_id == mp_plan.worker_a {
            0usize
        } else if worker_id == mp_plan.worker_b {
            1usize
        } else {
            return;
        };
        let host_apic_id = current_lapic_id();
        let fail = |msg: String| {
            abort_smp.store(true, Ordering::Release);
            *smp_outcomes[vcpu_idx].lock() = Some(ParallelSmpWorkerOutcome {
                host_apic_id,
                vpid: 0,
                exits: 0,
                done_args: None,
                error: Some(msg),
            });
        };

        if let Err(err) = ensure_current_core_tss_for_vmx() {
            fail(err);
            return;
        }
        if let Err(err) = ensure_ap_vmx_feature_control() {
            fail(err);
            return;
        }

        let mut core_vcpu =
            match ParallelSmpCoreVcpu::enter_root(caps, shared_eptp, smp_ram_hpa, VTX_SH_RAM_BYTES)
            {
                Ok(v) => v,
                Err(err) => {
                    fail(format!("vCPU {vcpu_idx} VMXON failed: {err}"));
                    return;
                }
            };

        // Atomic rendezvous: BOTH physical Intel cores are inside VMX root sharing ONE EPT!
        in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
        let b_t0 = cpu::now_nanos();
        while in_vmx_barrier.load(Ordering::Acquire) < 2 {
            if abort_smp.load(Ordering::Acquire)
                || cpu::now_nanos().saturating_sub(b_t0) > 3_000_000_000
            {
                drop(core_vcpu);
                fail(format!("vCPU {vcpu_idx} VMX rendezvous timed out"));
                return;
            }
            core::hint::spin_loop();
        }
        both_in_vmx.store(true, Ordering::Release);

        if vcpu_idx == 0 {
            if let Err(err) = core_vcpu.load_guest(bsp_guest_state) {
                drop(core_vcpu);
                fail(err);
                return;
            }
        } else {
            // Wait for vCPU 0 to deliver INIT + SIPI(0x08) via VtxVirtualLapic ICR!
            let sipi_t0 = cpu::now_nanos();
            let sipi_vec = loop {
                if let Some(vec) = smp_guest.lock().take_sipi_startup(1) {
                    break vec;
                }
                if abort_smp.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(sipi_t0) > 3_000_000_000
                {
                    drop(core_vcpu);
                    fail(String::from("vCPU 1 timed out waiting for INIT+SIPI"));
                    return;
                }
                core::hint::spin_loop();
            };
            let ap_state = match VtxSmpCoordinator::ap_startup_guest_state(&caps, sipi_vec) {
                Ok(s) => s,
                Err(err) => {
                    drop(core_vcpu);
                    fail(format!("AP SIPI guest state failed: {err:?}"));
                    return;
                }
            };
            if let Err(err) = core_vcpu.load_guest(ap_state) {
                drop(core_vcpu);
                fail(err);
                return;
            }
        }

        let vpid = core_vcpu.vpid;
        let res = core_vcpu.run_until_done(vcpu_idx as u8, &smp_guest, &abort_smp);
        drop(core_vcpu);
        match res {
            Ok((exits, args)) => {
                *smp_outcomes[vcpu_idx].lock() = Some(ParallelSmpWorkerOutcome {
                    host_apic_id,
                    vpid,
                    exits,
                    done_args: Some(args),
                    error: None,
                });
            }
            Err(err) => fail(err),
        }
    });
    let smp_wall_us = cpu::now_nanos().saturating_sub(smp_t0) / 1_000;

    let shared_atomic_counter = read_arena_u64(&smp_arena, VTX_SH_MAILBOX_GPA).unwrap_or(0);
    let vcpu0_ipi_rx = read_arena_u64(&smp_arena, VTX_SH_MAILBOX_GPA + 0x10).unwrap_or(0);
    let vcpu1_ipi_rx = read_arena_u64(&smp_arena, VTX_SH_MAILBOX_GPA + 0x18).unwrap_or(0);
    let ap_realmode_magic =
        read_arena_u64(&smp_arena, VTX_SH_MAILBOX_GPA + 0x30).unwrap_or(0) as u32;
    let smp_ept_stats = smp_ept.hugepage_stats(VTX_SH_RAM_BYTES as u64, 0);
    drop(smp_ept);
    drop(smp_arena);

    let (
        smp_snapshot_bytes,
        smp_snapshot_crc_ok,
        init_sipi_booted,
        sipi_ignored_count,
        eoi_0,
        eoi_1,
    ) = {
        let g = smp_guest.lock();
        let blob = g.encode_snapshot();
        let crc_ok = VtxSmpGuest::decode_snapshot(&blob).is_ok_and(|dec| dec == *g);
        let ap = g.vcpu(1);
        let bsp = g.vcpu(0);
        (
            blob.len(),
            crc_ok,
            ap.is_some_and(|v| v.init_count >= 1 && v.sipi_accepted_count == 1),
            ap.map_or(0, |v| v.sipi_ignored_count),
            bsp.map_or(0, |v| v.lapic.eoi_count()),
            ap.map_or(0, |v| v.lapic.eoi_count()),
        )
    };

    let Some(res0) = smp_outcomes[0].lock().take() else {
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, String::from("SMP vCPU 0 produced no outcome")),
        );
    };
    let Some(res1) = smp_outcomes[1].lock().take() else {
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, String::from("SMP vCPU 1 produced no outcome")),
        );
    };
    if let Some(err) = res0.error {
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, err),
        );
    }
    if let Some(err) = res1.error {
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, err),
        );
    }

    // ========================================================================
    // Part 2: 2 MiB EPT Hugepage Linux 6.18.65 + Lazy 2 MiB -> 4 KiB CoW Fork
    // ========================================================================
    let initrd = build_vtx_zygote_initramfs();
    let cmdline_text =
        match guest_kernel::command_line(guest_kernel::OWN, DEFAULT_VTX_LINUX_CMDLINE) {
            Ok(line) => line,
            Err(err) => {
                return (
                    "422 Unprocessable Entity",
                    format_smp_huge_probe_err(true, err),
                );
            }
        };
    let requested_bytes = (128usize * 1024 * 1024)
        .clamp(VTX_LINUX_MIN_RAM_BYTES, VTX_LINUX_MAX_RAM_BYTES)
        & !((PAGE_2M as usize) - 1);
    let plan = match VtxLinuxBootPlan::plan(
        EMBEDDED_LINUX_KERNEL,
        initrd.len(),
        &cmdline_text,
        requested_bytes,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "422 Unprocessable Entity",
                format_smp_huge_probe_err(true, format!("invalid Linux boot plan: {err:?}")),
            );
        }
    };
    let mut arena = match VmArenaGuard::acquire(plan.ram_bytes) {
        Ok(a) => a,
        Err(err) => {
            return (
                "503 Service Unavailable",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    if let Err(err) = plan.write_into_guest_ram(
        arena.as_mut_slice(),
        EMBEDDED_LINUX_KERNEL,
        &initrd,
        &cmdline_text,
    ) {
        drop(arena);
        return (
            "422 Unprocessable Entity",
            format_smp_huge_probe_err(true, format!("populate Linux RAM failed: {err:?}")),
        );
    }
    let base_ram_hpa = arena.phys_addr();
    let base_ram_bytes = plan.ram_bytes;
    let base_ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: base_ram_hpa,
            size: base_ram_bytes as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, format!("base 2M EPT plan failed: {err:?}")),
            );
        }
    };
    let base_ept = match EptTable::from_plan(&caps, &base_ept_plan) {
        Ok(t) => t,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    let base_huge_stats = base_ept.hugepage_stats(base_ram_bytes as u64, 0);

    let boot_t0 = cpu::now_nanos();
    let mut base_vcpu = match VtxVcpu::new_linux_with_backing(
        caps,
        base_ept,
        GuestRamBacking::ExternalBorrowed,
        &plan,
    ) {
        Ok(v) => v,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    let mut base_bus = VtxDeviceBus::new_with_apic_id(0, cpu::tsc_hz());
    let mut base_blk = VtxVirtioBlk::new(
        VTX_LINUX_VIRTIO_MMIO_GPA,
        VTX_VIRTIO_GSI,
        build_vtx_virtio_probe_disk(),
    );
    let mut base_syscall_msrs = GuestSyscallMsrGuard::capture_host();
    let mut base_shadow_msrs = ShadowMsrMap::new();

    let boot_stage = base_vcpu.run_linux_zygote_stage(
        &mut base_bus,
        &mut base_blk,
        &mut base_syscall_msrs,
        &mut base_shadow_msrs,
        ZygoteStageConfig {
            stop_vmcall: VTX_ZYGOTE_VMCALL_READY,
            allow_cow: false,
            max_exits: 200_000,
        },
    );
    let boot_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;
    if let Some(err) = boot_stage.error {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, format!("Linux hugepage base boot failed: {err}")),
        );
    }
    let Some(ready_args) = boot_stage.vmcall_args else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, String::from("Linux base missed READY VMCALL")),
        );
    };
    let buf_va = ready_args.arg0;
    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    let Some(buf_gpa) = base_vcpu.translate_guest_gva_to_gpa(guest_cr3, buf_va) else {
        drop(base_vcpu);
        drop(arena);
        return (
            "500 Internal Server Error",
            format_smp_huge_probe_err(true, format!("translate VA {buf_va:#x} failed")),
        );
    };
    let base_vpid = base_vcpu.vpid();
    let base_vcpu_snap = match base_vcpu.capture_snapshot(base_ram_bytes as u64) {
        Ok(s) => s,
        Err(err) => {
            drop(base_vcpu);
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    drop(base_vcpu);

    let zygote_snap = VtxZygoteSnapshot {
        vcpu_snapshot_blob: base_vcpu_snap.encode(),
        device_bus_blob: base_bus.capture_snapshot().encode(),
        pic_uart_ext: base_bus.pic_uart_extended_state(),
        virtio_blk_blob: base_blk.capture_snapshot().encode(),
        syscall_msrs: base_syscall_msrs.export_guest(),
        shadow_msrs: base_shadow_msrs.into_vec(),
        checkpoint_buf_va: buf_va,
        checkpoint_buf_gpa: buf_gpa,
        checkpoint_sentinel: VTX_ZYGOTE_SENTINEL,
        checkpoint_cpl: boot_stage.vmcall_cpl,
    };
    let decoded_parts = match zygote_snap.validate_sub_blobs() {
        Ok(p) => p,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, format!("zygote validate failed: {err:?}")),
            );
        }
    };
    let base_sentinel_initial = read_arena_u64(&arena, buf_gpa).unwrap_or(0);

    // Helper closure running one 2 MiB EPT hugepage lazy-CoW Linux Ring-3 clone.
    let run_huge_cow_clone = |clone_id: u32| -> Result<
        (
            u64,
            VtxEptHugepageStats,
            VtxEptHugepageStats,
            VtxZygoteCloneOutcome,
        ),
        String,
    > {
        let t0 = cpu::now_nanos();
        let mut vcpu =
            VtxVcpu::from_snapshot_cow(caps, &decoded_parts.vcpu, base_ram_hpa, base_ram_bytes)?;
        vcpu.enable_linux_preemption_timer()?;
        let stats_before = vcpu.ept.hugepage_stats(base_ram_bytes as u64, 0);
        vcpu.regs.rax = u64::from(clone_id);

        let mut bus = VtxDeviceBus::new_with_apic_id(0, cpu::tsc_hz());
        bus.restore_snapshot(&decoded_parts.device_bus)
            .map_err(|err| format!("clone bus restore: {err:?}"))?;
        bus.restore_pic_uart_extended_state(zygote_snap.pic_uart_ext);
        let mut blk = VtxVirtioBlk::new(
            VTX_LINUX_VIRTIO_MMIO_GPA,
            VTX_VIRTIO_GSI,
            build_vtx_virtio_probe_disk(),
        );
        blk.restore_snapshot(&decoded_parts.virtio_blk)
            .map_err(|err| format!("clone blk restore: {err:?}"))?;
        let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
        syscall_msrs.import_guest(zygote_snap.syscall_msrs);
        let mut shadow_msrs = ShadowMsrMap::from_slice(&zygote_snap.shadow_msrs);

        let stage = vcpu.run_linux_zygote_stage(
            &mut bus,
            &mut blk,
            &mut syscall_msrs,
            &mut shadow_msrs,
            ZygoteStageConfig {
                stop_vmcall: VTX_ZYGOTE_VMCALL_DONE,
                allow_cow: true,
                max_exits: 50_000,
            },
        );
        let elapsed_us = cpu::now_nanos().saturating_sub(t0) / 1_000;
        let stats_after = vcpu
            .ept
            .hugepage_stats(base_ram_bytes as u64, vcpu.cow_pages.len());
        let vpid = vcpu.vpid();
        drop(vcpu);
        if let Some(err) = stage.error {
            return Err(format!("clone {clone_id:#x} failed: {err}"));
        }
        let args = stage
            .vmcall_args
            .ok_or_else(|| format!("clone {clone_id:#x} missed DONE VMCALL"))?;
        let outcome = VtxZygoteCloneOutcome {
            clone_id,
            vpid,
            resume_us: elapsed_us,
            exits: stage.exits,
            cow_pages: stats_after.cow_4k_pages,
            reported_clone_id: args.arg0,
            reported_mutated: args.arg1,
            observed_before: args.arg2,
            done_cpl: stage.vmcall_cpl,
            serial_out: String::from_utf8_lossy(bus.serial_bytes()).into_owned(),
        };
        Ok((elapsed_us, stats_before, stats_after, outcome))
    };

    let (clone_a_us, a_before, a_after, out_a) = match run_huge_cow_clone(VTX_ZYGOTE_CLONE_A_ID) {
        Ok(r) => r,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, err),
            );
        }
    };
    let base_sentinel_after_a = read_arena_u64(&arena, buf_gpa).unwrap_or(0);
    let (clone_b_us, _b_before, b_after, out_b) = match run_huge_cow_clone(VTX_ZYGOTE_CLONE_B_ID) {
        Ok(r) => r,
        Err(err) => {
            drop(arena);
            return (
                "500 Internal Server Error",
                format_smp_huge_probe_err(true, err),
            );
        }
    };

    let base_sentinel_after_b = read_arena_u64(&arena, buf_gpa).unwrap_or(0);
    let isolation = VtxZygoteIsolationVerdict::evaluate(
        VTX_ZYGOTE_SENTINEL,
        base_vpid,
        base_sentinel_after_a,
        base_sentinel_after_b,
        &out_a,
        &out_b,
    );
    drop(arena);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let summary = VtxSmpHugeProbeSummary {
        vcpu0_host_apic: res0.host_apic_id,
        vcpu1_host_apic: res1.host_apic_id,
        both_in_vmx_simultaneously: both_in_vmx.load(Ordering::Acquire),
        init_sipi_booted,
        sipi_ignored_count,
        ap_realmode_magic,
        shared_atomic_counter,
        ipi_0_to_1: vcpu1_ipi_rx,
        ipi_1_to_0: vcpu0_ipi_rx,
        smp_snapshot_crc_ok,
        huge_2m_pages_base: base_huge_stats.huge_2m_leaves,
        huge_2m_pages_before_cow: a_before.huge_2m_leaves,
        clone_a_lazy_splits_2m_to_4k: a_after.lazy_splits_2m_to_4k,
        clone_a_cow_4k_pages: a_after.cow_4k_pages,
        clone_a_huge_2m_preserved: a_after.huge_2m_leaves,
        clone_b_lazy_splits_2m_to_4k: b_after.lazy_splits_2m_to_4k,
        clone_b_cow_4k_pages: b_after.cow_4k_pages,
        clone_b_huge_2m_preserved: b_after.huge_2m_leaves,
        clones_isolated: base_sentinel_initial == VTX_ZYGOTE_SENTINEL && isolation.all_passed,
        arena_bytes_after,
    };

    let ok = summary.all_passed()
        && smp_ept_stats.huge_2m_leaves == 1
        && a_before.lazy_splits_2m_to_4k == 0
        && res0.done_args.is_some_and(|a| {
            a.arg0 == 0 && a.arg1 == VTX_SH_IPI_ROUNDS && a.arg2 == VTX_SH_EXPECTED_ATOMIC_TOTAL
        })
        && res1
            .done_args
            .is_some_and(|a| a.arg0 == 1 && a.arg1 == VTX_SH_IPI_ROUNDS);
    let error = if ok {
        None
    } else {
        Some(format!(
            "SMP+Hugepage probe assertion failed: summary={summary:?} smp_ept={smp_ept_stats:?} isolation={isolation:?}"
        ))
    };

    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "dual_ap_mode": mp_plan.dual_ap_mode,
        "smp_wall_us": smp_wall_us,
        "smp_ept_huge_2m_leaves": smp_ept_stats.huge_2m_leaves,
        "vcpu0_host_apic": res0.host_apic_id,
        "vcpu1_host_apic": res1.host_apic_id,
        "vcpu0_vpid": res0.vpid,
        "vcpu1_vpid": res1.vpid,
        "vcpu0_exits": res0.exits,
        "vcpu1_exits": res1.exits,
        "both_in_vmx_simultaneously": summary.both_in_vmx_simultaneously,
        "init_sipi_booted": init_sipi_booted,
        "sipi_ignored_count": sipi_ignored_count,
        "ap_realmode_magic": ap_realmode_magic,
        "shared_atomic_counter": shared_atomic_counter,
        "ipi_0_to_1": summary.ipi_0_to_1,
        "ipi_1_to_0": summary.ipi_1_to_0,
        "eoi_vcpu0": eoi_0,
        "eoi_vcpu1": eoi_1,
        "smp_snapshot_bytes": smp_snapshot_bytes,
        "smp_snapshot_crc_ok": smp_snapshot_crc_ok,
    });
    let extra = serde_json::json!({
        "linux_boot_us": boot_us,
        "huge_2m_pages_base": base_huge_stats.huge_2m_leaves,
        "ept_table_pages_base": base_huge_stats.table_pages_4k,
        "leaf_reduction_factor": base_huge_stats.leaf_reduction_factor(),
        "huge_2m_pages_before_cow": a_before.huge_2m_leaves,
        "clone_a_resume_us": clone_a_us,
        "clone_a_lazy_splits_2m_to_4k": a_after.lazy_splits_2m_to_4k,
        "clone_a_cow_4k_pages": a_after.cow_4k_pages,
        "clone_a_huge_2m_preserved": a_after.huge_2m_leaves,
        "clone_a_table_pages_4k": a_after.table_pages_4k,
        "clone_b_resume_us": clone_b_us,
        "clone_b_lazy_splits_2m_to_4k": b_after.lazy_splits_2m_to_4k,
        "clone_b_cow_4k_pages": b_after.cow_4k_pages,
        "clone_b_huge_2m_preserved": b_after.huge_2m_leaves,
        "clone_b_table_pages_4k": b_after.table_pages_4k,
        "clones_isolated": summary.clones_isolated,
        "arena_bytes_after": arena_bytes_after,
        "error": error,
    });
    merge_json_object(&mut payload, extra);
    let mut out = payload.to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_smp_huge_probe_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &[
            "both_in_vmx_simultaneously",
            "init_sipi_booted",
            "smp_snapshot_crc_ok",
            "clones_isolated",
        ],
        &error,
    )
}
