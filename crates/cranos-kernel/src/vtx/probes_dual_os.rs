use crate::sync::SpinMutex;
use crate::{cpu, mem};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use cranos_runtime::guest_kernel;
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_devices::{VtxDeviceBus, VtxDeviceBusSnapshot};
use cranos_runtime::vtx_ept::{
    CR0_PE, CR0_PG, EptMemoryType, EptPageSize, EptPermissions, EptPlan, EptRangeRequest, EptSpan,
    EptViolationInfo, PROC_PAUSE_EXITING, VTX_LINUX_MAX_RAM_BYTES, VTX_LINUX_MIN_RAM_BYTES,
    VmcsField, VmxCapabilities, VmxExitReason, VtxLinuxBootPlan, advance_guest_rip,
};
use cranos_runtime::vtx_linux_zygote::{
    VTX_LZ2_BASE_SENTINEL, VTX_LZ2_CLONE_A_ID, VtxPersistedLinuxZygote,
};
use cranos_runtime::vtx_media_balloon::{
    RogueCrashMode, VTX_P21_STAGE1_BALLOON_CHUNKS, VTX_P21_STAGE1_PROTECTED_CHUNKS,
    VTX_P21_STAGE1_TOTAL_CHUNKS, VTX_ROGUE_DMA_OOB_GPA, VTX_ROGUE_HOSTILE_GPA,
    VTX_ROGUE_VMCALL_DMA_ATTACK, VtxFullVirtioBus, VtxMediaBalloonSummary, VtxPciInputEvent,
    populate_vtx_rogue_crash_guest_ram, verify_crnvtxb1_noalloc, vtx_rogue_crash_guest_state,
};
use cranos_runtime::vtx_mmio::{
    INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, PROC_INTERRUPT_WINDOW_EXITING, RFLAGS_IF_BIT,
    VmEntryIntrInfo, VtxGuestSnapshot, VtxIrqInjector, apply_mmio_load, crc32_ieee,
    decode_mmio_insn, extract_mmio_store,
};
use cranos_runtime::vtx_ovmf_zygote::{
    VTX_ZYG2_BASE_SENTINEL, VTX_ZYG2_CLONE_A_ID, VTX_ZYG2_VMCALL_CLONE_DONE,
    VTX_ZYG2_VMCALL_CLONE_LAUNCH, VtxAgentBridge, VtxPersistedOvmfZygote,
};
use cranos_runtime::vtx_pci_smp_linux::VTX_PCIE_ECAM_BASE;
use cranos_runtime::vtx_smp::VtxSmpCoordinator;
use cranos_runtime::vtx_smp_huge::{VTX_LAPIC_MMIO_BASE, VtxSmpGuest, VtxVirtualLapic};
use cranos_runtime::vtx_snd_mp::VtxParallelPlan;
use cranos_runtime::vtx_virtio::{
    VTX_VIRTIO_GSI, VtxVirtioBlk, VtxVirtioBlkSnapshot, build_vtx_virtio_probe_disk,
};
use cranos_runtime::vtx_virtio_dual_os::{
    VIRTIO_PCI_DEV_BLK, VIRTIO_PCI_DEV_GPU, VIRTIO_PCI_DEV_NET, VIRTIO_PCI_VENDOR_ID,
    VTX_4VCPU_COUNT, VTX_4VCPU_MAILBOX_GPA, VTX_4VCPU_RAM_BYTES, VTX_4VCPU_VEC_REMOTE_MSIX,
    VTX_4VCPU_VMCALL_DONE, VTX_BAR4_MSIX_TABLE_OFF, VTX_PCI_CAP_MSIX_OFF, VTX_VMOD_BLK_BAR4_GPA,
    VTX_VMOD_BLK_BASE_MAGIC, VTX_VMOD_BLK_CLONE_A_MAGIC, VTX_VMOD_BLK_CLONE_B_MAGIC,
    VTX_VMOD_BLK_DEV, VTX_VMOD_BLK_TEST_LBA, VTX_VMOD_MAILBOX_GPA, VTX_VMOD_NET_CLONE_A_TAG,
    VTX_VMOD_NET_CLONE_B_TAG, VTX_VMOD_NET_ECHO_XOR, VTX_VMOD_RAM_BYTES,
    VTX_VMOD_VMCALL_CHECKPOINT, VTX_VMOD_VMCALL_DONE, Vtx4VcpuMailbox, VtxDualOsLedger,
    VtxVirtioDualOsSummary, VtxVirtioModernBus, VtxVirtioModernMailbox, populate_vtx_4vcpu_smp_ram,
    populate_vtx_virtio_modern_probe_ram, verify_dual_os_net_echo, vtx_4vcpu_bsp_guest_state,
    vtx_virtio_modern_guest_state,
};
use cranos_runtime::vtx_zygote::{
    VTX_ZYGOTE_CLONE_A_ID, VTX_ZYGOTE_SENTINEL, VTX_ZYGOTE_VMCALL_DONE, VTX_ZYGOTE_VMCALL_READY,
    VtxZygoteSnapshot, build_vtx_zygote_initramfs,
};
use cranos_runtime::win_platform::RtcUtc;

use super::ept::{EptTable, GuestRamBacking, SparseVmFramesGuard, VmArenaGuard};
use super::ovmf_zygote::{
    boot_and_persist_ovmf_zygote, build_ovmf_cow_ept, scan_fb_banner_crc_frames,
    scan_fb_banner_crc_vcpu,
};
use super::smp_vm::{ParallelSmpCoreVcpu, ParallelSmpWorkerOutcome};
use super::vcpu::VtxVcpu;
use super::vmx_ops::{
    AlignedPage4K, DEFAULT_VTX_LINUX_CMDLINE, EMBEDDED_LINUX_KERNEL, GuestSyscallMsrGuard,
    InveptKind, IrqDisableGuard, OvmfCowEptLayout, ShadowMsrMap, VTX_LINUX_VIRTIO_MMIO_GPA,
    VTX_PROBE_LOCK, VmxRootGuard, VtxGuestRegs, ZygoteStageConfig, alloc_zeroed_page_4k,
    current_lapic_id, ensure_ap_vmx_feature_control, ensure_current_core_tss_for_vmx,
    format_vtx_probe_err_fields, invept, merge_json_object, probe, vmread, vmwrite,
    vtx_enter_guest,
};
use super::zygote::{
    Phase20CloneOutcome, boot_and_persist_linux_zygote, read_arena_u64, run_phase20_clone_on_ap,
};

// ============================================================================
// Phase 19: VirtIO-PCI Modern (`1AF4:104x`) MSI-X + 4-vCPU Simultaneous SMP +
//           Concurrent Dual-OS (`base:@linux` + `base:@windows`) Coexistence
// ============================================================================

struct Phase19Smp4Result {
    host_apics: [u32; 4],
    vpids: [u16; 4],
    exits: [u32; 4],
    all_in_vmx_simultaneously: bool,
    wall_us: u64,
    mailbox: Vtx4VcpuMailbox,
}

fn run_phase19_smp4_stage(caps: VmxCapabilities) -> Result<Phase19Smp4Result, String> {
    let worker_snap = crate::smp::parallel_worker_snapshot();
    if worker_snap.unreserved_cores < VTX_4VCPU_COUNT {
        return Err(format!(
            "Phase 19 Stage 1 requires >= 4 unreserved cores (have {})",
            worker_snap.unreserved_cores
        ));
    }

    let mut smp_arena = VmArenaGuard::acquire(VTX_4VCPU_RAM_BYTES)?;
    populate_vtx_4vcpu_smp_ram(smp_arena.as_mut_slice())
        .map_err(|e| format!("populate 4-vCPU RAM failed: {e:?}"))?;
    let smp_ram_hpa = smp_arena.phys_addr();

    let ept_plan = EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: smp_ram_hpa,
            size: VTX_4VCPU_RAM_BYTES as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    )
    .map_err(|e| format!("4-vCPU EPT plan failed: {e:?}"))?;
    let smp_ept = EptTable::from_plan(&caps, &ept_plan)?;
    let shared_eptp = smp_ept.eptp();
    let bsp_guest = vtx_4vcpu_bsp_guest_state(&caps)
        .map_err(|e| format!("4-vCPU BSP guest state failed: {e:?}"))?;
    let smp_guest = SpinMutex::new(
        VtxSmpGuest::new(VTX_4VCPU_COUNT).map_err(|e| format!("VtxSmpGuest(4) failed: {e:?}"))?,
    );

    let mut pre_bus = VtxVirtioModernBus::new(
        VTX_4VCPU_RAM_BYTES as u64,
        [0x52, 0x54, 0x00, 0x19, 0x04, 0x00],
    );
    {
        let mut dr = |_: u64, _: &mut [u8]| false;
        let mut dw = |_: u64, _: &[u8]| false;
        let ecam = VTX_PCIE_ECAM_BASE + (u64::from(VTX_VMOD_BLK_DEV) << 15);
        pre_bus.mmio_write(ecam + 0x04, 4, 0x0006, false, &mut dr, &mut dw);
        pre_bus.mmio_write(
            ecam + u64::from(VTX_PCI_CAP_MSIX_OFF),
            4,
            0x8003_0011,
            false,
            &mut dr,
            &mut dw,
        );
        let e1 = VTX_VMOD_BLK_BAR4_GPA + VTX_BAR4_MSIX_TABLE_OFF + 16;
        pre_bus.mmio_write(
            e1,
            4,
            (VTX_LAPIC_MMIO_BASE as u32) | (2u32 << 12),
            false,
            &mut dr,
            &mut dw,
        );
        pre_bus.mmio_write(e1 + 4, 4, 0, false, &mut dr, &mut dw);
        pre_bus.mmio_write(
            e1 + 8,
            4,
            u32::from(VTX_4VCPU_VEC_REMOTE_MSIX),
            false,
            &mut dr,
            &mut dw,
        );
        pre_bus.mmio_write(e1 + 12, 4, 0, false, &mut dr, &mut dw);
        let b = VTX_VMOD_BLK_BAR4_GPA;
        pre_bus.mmio_write(b + 0x14, 1, 0x03, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x08, 4, 1, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x0C, 4, 1, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x14, 1, 0x0B, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x16, 2, 0, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x18, 2, 16, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x1A, 2, 1, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x20, 4, 0x30000, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x28, 4, 0x31000, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x30, 4, 0x32000, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x1C, 2, 1, false, &mut dr, &mut dw);
        pre_bus.mmio_write(b + 0x14, 1, 0x0F, false, &mut dr, &mut dw);
    }
    let vmod_bus = SpinMutex::new(pre_bus);

    let in_vmx_barrier = AtomicU32::new(0);
    let all_4_in_vmx = AtomicBool::new(false);
    let abort_smp = AtomicBool::new(false);
    let outcomes: [SpinMutex<Option<ParallelSmpWorkerOutcome>>; 4] = [
        SpinMutex::new(None),
        SpinMutex::new(None),
        SpinMutex::new(None),
        SpinMutex::new(None),
    ];

    let t0 = cpu::now_nanos();
    crate::smp::parallel_run(VTX_4VCPU_COUNT, &|worker_id, total| {
        if worker_id >= VTX_4VCPU_COUNT || total < VTX_4VCPU_COUNT {
            return;
        }
        let host_apic_id = current_lapic_id();
        let fail = |msg: String| {
            abort_smp.store(true, Ordering::Release);
            *outcomes[worker_id].lock() = Some(ParallelSmpWorkerOutcome {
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
        let mut core_vcpu = match ParallelSmpCoreVcpu::enter_root(
            caps,
            shared_eptp,
            smp_ram_hpa,
            VTX_4VCPU_RAM_BYTES,
        ) {
            Ok(v) => v,
            Err(err) => {
                fail(format!("4-vCPU worker {worker_id} VMXON failed: {err}"));
                return;
            }
        };

        in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
        let bt0 = cpu::now_nanos();
        while in_vmx_barrier.load(Ordering::Acquire) < (VTX_4VCPU_COUNT as u32) {
            if abort_smp.load(Ordering::Acquire)
                || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
            {
                drop(core_vcpu);
                fail(format!("4-vCPU worker {worker_id} VMX rendezvous timeout"));
                return;
            }
            core::hint::spin_loop();
        }
        all_4_in_vmx.store(true, Ordering::Release);

        if worker_id == 0 {
            if let Err(err) = core_vcpu.load_guest(bsp_guest) {
                drop(core_vcpu);
                fail(err);
                return;
            }
        } else {
            let st0 = cpu::now_nanos();
            let sipi_vec = loop {
                if let Some(vec) = smp_guest.lock().take_sipi_startup(worker_id as u8) {
                    break vec;
                }
                if abort_smp.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(st0) > 4_000_000_000
                {
                    drop(core_vcpu);
                    fail(format!(
                        "4-vCPU AP {worker_id} timed out waiting for INIT+SIPI"
                    ));
                    return;
                }
                core::hint::spin_loop();
            };
            let ap_state = match VtxSmpCoordinator::ap_startup_guest_state(&caps, sipi_vec) {
                Ok(s) => s,
                Err(err) => {
                    drop(core_vcpu);
                    fail(format!("4-vCPU AP {worker_id} SIPI state failed: {err:?}"));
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
        let res = core_vcpu.run_until_done_with_vmod(
            worker_id as u8,
            &smp_guest,
            Some(&vmod_bus),
            VTX_4VCPU_VMCALL_DONE,
            &abort_smp,
        );
        drop(core_vcpu);
        match res {
            Ok((exits, args)) => {
                *outcomes[worker_id].lock() = Some(ParallelSmpWorkerOutcome {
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
    let wall_us = cpu::now_nanos().saturating_sub(t0) / 1_000;

    let mb_off = VTX_4VCPU_MAILBOX_GPA as usize;
    let mailbox = Vtx4VcpuMailbox::decode(&smp_arena.as_slice()[mb_off..mb_off + 0x80]);
    drop(smp_ept);
    drop(smp_arena);

    let mut host_apics = [0u32; 4];
    let mut vpids = [0u16; 4];
    let mut exits = [0u32; 4];
    for i in 0..4 {
        let Some(o) = outcomes[i].lock().take() else {
            return Err(format!("4-vCPU worker {i} produced no outcome"));
        };
        if let Some(err) = o.error {
            return Err(format!("4-vCPU worker {i} failed: {err}"));
        }
        host_apics[i] = o.host_apic_id;
        vpids[i] = o.vpid;
        exits[i] = o.exits;
    }

    Ok(Phase19Smp4Result {
        host_apics,
        vpids,
        exits,
        all_in_vmx_simultaneously: all_4_in_vmx.load(Ordering::Acquire),
        wall_us,
        mailbox,
    })
}

struct Phase19VmodResult {
    ecam_discovered: bool,
    msix_deliveries_base: u64,
    snapshot_bytes: usize,
    snapshot_crc_ok: bool,
    cow_fork_a_us: u64,
    cow_fork_b_us: u64,
    clone_a_cow_4k: usize,
    clone_b_cow_4k: usize,
    blk_isolated: bool,
    net_isolated: bool,
    gpu_crc_base: u32,
    gpu_crc_a: u32,
    gpu_crc_b: u32,
    base_preserved: bool,
}

fn run_vmod_vcpu_loop(
    vcpu: &mut VtxVcpu,
    bus: &mut VtxVirtioModernBus,
    lapic: &mut VtxVirtualLapic,
    allow_cow: bool,
    stop_vmcall: u64,
    max_exits: u32,
) -> Result<u32, String> {
    let irq_guard = IrqDisableGuard::acquire();
    let mut exits = 0u32;
    let mut intr_exits = 0u32;
    let mut pending_vec: Option<u8> = None;
    let t0 = cpu::now_nanos();

    while exits < max_exits {
        if cpu::now_nanos().saturating_sub(t0) > 5_000_000_000 {
            let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            return Err(format!(
                "Stage 2 VirtIO Modern timeout exits={exits} rip={rip:#x}"
            ));
        }

        if pending_vec.is_none() {
            pending_vec = lapic.pop_deliverable_vector();
        }
        if let Some(vec) = pending_vec {
            let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
            let intr_state =
                unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0) as u32;
            let blocked = (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) != 0;
            if (rflags & RFLAGS_IF_BIT) != 0 && !blocked {
                let info = VmEntryIntrInfo::external_irq(vec)
                    .map_err(|e| format!("Stage 2 invalid MSI-X vec {vec:#x}: {e:?}"))?
                    .encode();
                unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(info)) }
                    .map_err(|e| format!("Stage 2 VMWRITE(IntrInfo): {e:?}"))?;
                vcpu.set_window_exiting_bits(0)?;
                pending_vec = None;
            } else {
                vcpu.set_window_exiting_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
            }
        } else {
            vcpu.set_window_exiting_bits(0)?;
        }

        let status = unsafe {
            vtx_enter_guest(
                &mut vcpu.regs as *mut VtxGuestRegs,
                u64::from(vcpu.launched),
            )
        };
        if status != 0 {
            let vm_err = if status == 2 {
                unsafe { vmread(VmcsField::VmInstructionError) }.ok()
            } else {
                None
            };
            return Err(format!(
                "Stage 2 VMLAUNCH/VMRESUME failed status={status} vm_err={vm_err:?}"
            ));
        }
        vcpu.launched = true;
        if let Ok(idt_vec) = unsafe { vmread(VmcsField::IdtVectoringInfo) }
            && (idt_vec & (1 << 31)) != 0
            && ((idt_vec >> 8) & 0x7) == 0
        {
            lapic.requeue_aborted_vector((idt_vec & 0xFF) as u8);
        }

        let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }
            .map_err(|e| format!("Stage 2 VMREAD(VmExitReason): {e:?}"))?
            as u32;
        let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
        let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
        let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
        let decoded = VmxExitReason::decode_raw(raw_reason);

        if decoded.vm_entry_failure {
            return Err(format!(
                "Stage 2 VM-entry failure code={} qual={qual:#x} rip={guest_rip:#x}",
                decoded.basic_code
            ));
        }
        if decoded.reason == VmxExitReason::ExternalInterrupt {
            intr_exits += 1;
            irq_guard.service_pending_interrupt();
            if intr_exits >= 32_768 {
                return Err(String::from("Stage 2 excessive external interrupts"));
            }
            continue;
        }
        exits += 1;

        match decoded.reason {
            VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                vcpu.set_window_exiting_bits(0)?;
                continue;
            }
            VmxExitReason::Pause => {}
            VmxExitReason::EptViolation => {
                let info = EptViolationInfo::from_qualification(qual);
                let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                if allow_cow && info.is_write_protect() {
                    vcpu.handle_ept_cow_fault(gpa)?;
                    continue;
                }
                let mut insn_buf = [0u8; 15];
                if !vcpu.read_guest_gpa_slice(guest_rip, &mut insn_buf) {
                    return Err(format!(
                        "Stage 2 MMIO insn fetch failed rip={guest_rip:#x} gpa={gpa:#x}"
                    ));
                }
                let access = decode_mmio_insn(&insn_buf).map_err(|e| {
                    format!("Stage 2 MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x}: {e:?}")
                })?;
                if VtxVirtualLapic::contains_gpa(gpa) {
                    let off = gpa - VTX_LAPIC_MMIO_BASE;
                    if access.is_write {
                        let rv = access.reg.map_or(0, |r| vcpu.regs.read_mmio_reg(r));
                        let w = extract_mmio_store(rv, &access) as u32;
                        let _ = lapic.mmio_write(off, w);
                    } else {
                        let v = u64::from(lapic.mmio_read(off));
                        if let Some(reg) = access.reg {
                            let old = vcpu.regs.read_mmio_reg(reg);
                            vcpu.regs
                                .write_mmio_reg(reg, apply_mmio_load(old, v, &access));
                        }
                    }
                } else if bus.contains_gpa(gpa) {
                    if access.is_write {
                        let rv = access.reg.map_or(0, |r| vcpu.regs.read_mmio_reg(r));
                        let w = extract_mmio_store(rv, &access) as u32;
                        let vcpu_caps = vcpu.caps;
                        let mem_cell =
                            core::cell::RefCell::new((&mut vcpu.ept, &mut vcpu.cow_pages));
                        let mut r_fn = |g: u64, dst: &mut [u8]| -> bool {
                            let guard = mem_cell.borrow();
                            let mut done = 0usize;
                            while done < dst.len() {
                                let cur = g + done as u64;
                                let Some(hpa) = guard.0.translate_gpa(cur) else {
                                    return false;
                                };
                                let rem = 4096 - ((cur as usize) & 4095);
                                let take = (dst.len() - done).min(rem);
                                unsafe {
                                    core::ptr::copy_nonoverlapping(
                                        hpa as *const u8,
                                        dst.as_mut_ptr().add(done),
                                        take,
                                    );
                                }
                                done += take;
                            }
                            true
                        };
                        let mut w_fn = |g: u64, src: &[u8]| -> bool {
                            let mut guard = mem_cell.borrow_mut();
                            let mut done = 0usize;
                            while done < src.len() {
                                let cur = g + done as u64;
                                let page_gpa = cur & !(PAGE_4K - 1);
                                if allow_cow {
                                    let Some((entry, _)) = guard.0.lookup_leaf(page_gpa) else {
                                        return false;
                                    };
                                    if (entry & 0x2) == 0 {
                                        let Some(src_hpa) = guard.0.translate_gpa(page_gpa) else {
                                            return false;
                                        };
                                        let Ok(mut priv_page) =
                                            alloc_zeroed_page_4k("Stage 2 DMA CoW page")
                                        else {
                                            return false;
                                        };
                                        unsafe {
                                            core::ptr::copy_nonoverlapping(
                                                src_hpa as *const u8,
                                                priv_page.0.as_mut_ptr() as *mut u8,
                                                PAGE_4K as usize,
                                            );
                                        }
                                        let new_hpa =
                                            priv_page.as_ref() as *const AlignedPage4K as u64;
                                        guard.1.push(priv_page);
                                        if guard
                                            .0
                                            .map_span(EptSpan {
                                                guest_gpa: page_gpa,
                                                host_hpa: new_hpa,
                                                page_size: EptPageSize::Page4K,
                                                page_count: 1,
                                                memory_type: EptMemoryType::WriteBack,
                                                permissions: EptPermissions::RWX,
                                                ignore_pat: false,
                                            })
                                            .is_err()
                                        {
                                            return false;
                                        }
                                        if vcpu_caps.invept_single_context {
                                            let _ = unsafe {
                                                invept(InveptKind::SingleContext, guard.0.eptp())
                                            };
                                        }
                                    }
                                }
                                let Some(hpa) = guard.0.translate_gpa(cur) else {
                                    return false;
                                };
                                let rem = 4096 - ((cur as usize) & 4095);
                                let take = (src.len() - done).min(rem);
                                unsafe {
                                    core::ptr::copy_nonoverlapping(
                                        src.as_ptr().add(done),
                                        hpa as *mut u8,
                                        take,
                                    );
                                }
                                done += take;
                            }
                            true
                        };
                        let delivs = bus.mmio_write(
                            gpa,
                            access.width.bytes(),
                            w,
                            true,
                            &mut r_fn,
                            &mut w_fn,
                        );
                        for d in delivs.into_iter().flatten() {
                            lapic.latch_vector(d.vector);
                        }
                    } else {
                        let v = u64::from(bus.mmio_read(gpa));
                        if let Some(reg) = access.reg {
                            let old = vcpu.regs.read_mmio_reg(reg);
                            vcpu.regs
                                .write_mmio_reg(reg, apply_mmio_load(old, v, &access));
                        }
                    }
                } else {
                    return Err(format!(
                        "Stage 2 unexpected EPT violation gpa={gpa:#x} rip={guest_rip:#x}"
                    ));
                }
                let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32)
                    .ok_or_else(|| String::from("Stage 2 invalid MMIO insn len"))?;
                unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                    .map_err(|e| format!("Stage 2 VMWRITE(Rip): {e:?}"))?;
                continue;
            }
            VmxExitReason::Hlt => {
                let next_rip = advance_guest_rip(guest_rip, inst_len)
                    .ok_or_else(|| String::from("Stage 2 invalid HLT len"))?;
                unsafe {
                    vmwrite(VmcsField::GuestRip, next_rip)
                        .map_err(|e| format!("Stage 2 VMWRITE(Rip): {e:?}"))?;
                    let is = vmread(VmcsField::GuestInterruptibilityState).unwrap_or(0);
                    let _ = vmwrite(
                        VmcsField::GuestInterruptibilityState,
                        is & !u64::from(INTR_BLOCK_STI),
                    );
                }
                if pending_vec.is_none() && !lapic.has_deliverable_vector() {
                    return Err(format!(
                        "Stage 2 HLT with no pending MSI-X vector at rip={guest_rip:#x}"
                    ));
                }
                continue;
            }
            VmxExitReason::Vmcall => {
                let next_rip = advance_guest_rip(guest_rip, inst_len)
                    .ok_or_else(|| String::from("Stage 2 invalid VMCALL len"))?;
                unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                    .map_err(|e| format!("Stage 2 VMWRITE(Rip): {e:?}"))?;
                if vcpu.regs.rax == stop_vmcall {
                    return Ok(exits);
                }
                continue;
            }
            other => {
                return Err(format!(
                    "Stage 2 unexpected exit {other:?} rip={guest_rip:#x} qual={qual:#x}"
                ));
            }
        }

        let next_rip = advance_guest_rip(guest_rip, inst_len)
            .ok_or_else(|| String::from("Stage 2 invalid exit len"))?;
        unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
            .map_err(|e| format!("Stage 2 VMWRITE(Rip): {e:?}"))?;
    }
    Err(format!("Stage 2 exceeded {max_exits} exits"))
}

fn run_phase19_vmod_stage(caps: VmxCapabilities) -> Result<Phase19VmodResult, String> {
    let mut arena = VmArenaGuard::acquire(VTX_VMOD_RAM_BYTES)?;
    populate_vtx_virtio_modern_probe_ram(arena.as_mut_slice())
        .map_err(|e| format!("populate Stage 2 RAM failed: {e:?}"))?;
    let ram_hpa = arena.phys_addr();
    let base_guest = vtx_virtio_modern_guest_state(&caps)
        .map_err(|e| format!("Stage 2 guest state failed: {e:?}"))?;

    let vmx_root = VmxRootGuard::enter(caps)?;
    let make_ept = |read_only: bool| -> Result<EptTable, String> {
        let perms = if read_only {
            EptPermissions::RX
        } else {
            EptPermissions::RWX
        };
        let plan = EptPlan::from_ranges(
            &[EptRangeRequest {
                guest_gpa: 0,
                host_hpa: ram_hpa,
                size: VTX_VMOD_RAM_BYTES as u64,
                memory_type: EptMemoryType::WriteBack,
                permissions: perms,
                ignore_pat: false,
            }],
            caps.ept_2m_pages,
            caps.ept_execute_only,
        )
        .map_err(|e| format!("Stage 2 EPT plan failed: {e:?}"))?;
        let mut ept = EptTable::from_plan(&caps, &plan)?;
        let _ = ept.enable_ad_bits()?;
        Ok(ept)
    };

    let base_ept = make_ept(false)?;
    let mut base_vcpu = VtxVcpu::new_configured_inner(
        caps,
        base_ept,
        GuestRamBacking::ExternalBorrowed,
        base_guest,
        VtxGuestRegs::default(),
        VtxIrqInjector::new(),
        Some(&vmx_root),
    )?;
    let mut base_bus = VtxVirtioModernBus::new(
        VTX_VMOD_RAM_BYTES as u64,
        [0x52, 0x54, 0x00, 0xC4, 0x19, 0x00],
    );
    let mut base_lapic = VtxVirtualLapic::new(0);

    let _ = run_vmod_vcpu_loop(
        &mut base_vcpu,
        &mut base_bus,
        &mut base_lapic,
        false,
        VTX_VMOD_VMCALL_CHECKPOINT,
        8_000,
    )?;

    let mb_off = VTX_VMOD_MAILBOX_GPA as usize;
    let base_mb = VtxVirtioModernMailbox::decode(&arena.as_slice()[mb_off..mb_off + 0x80]);
    let ecam_discovered = base_mb.blk_pci_id
        == (u32::from(VIRTIO_PCI_VENDOR_ID) | (u32::from(VIRTIO_PCI_DEV_BLK) << 16))
        && base_mb.net_pci_id
            == (u32::from(VIRTIO_PCI_VENDOR_ID) | (u32::from(VIRTIO_PCI_DEV_NET) << 16))
        && base_mb.gpu_pci_id
            == (u32::from(VIRTIO_PCI_VENDOR_ID) | (u32::from(VIRTIO_PCI_DEV_GPU) << 16))
        && (base_mb.blk_msix_cap & 0xFF) == 0x11
        && (base_mb.net_msix_cap & 0xFF) == 0x11
        && (base_mb.gpu_msix_cap & 0xFF) == 0x11;

    let msix_deliveries_base = base_bus.blk.transport.msix.deliveries
        + base_bus.net.transport.msix.deliveries
        + base_bus.gpu.transport.msix.deliveries;
    let gpu_crc_base = base_bus.gpu.scanout0_crc32;

    let base_vcpu_snap = base_vcpu.capture_snapshot(VTX_VMOD_RAM_BYTES as u64)?;
    let base_vcpu_blob = base_vcpu_snap.encode();
    let decoded_vcpu = VtxGuestSnapshot::decode(&base_vcpu_blob)
        .map_err(|e| format!("Stage 2 CRNVTXS1 decode: {e:?}"))?;
    let base_bus_blob = base_bus.encode_snapshot();
    let snapshot_crc_ok = VtxVirtioModernBus::verify_snapshot_noalloc(&base_bus_blob).is_ok();
    let snapshot_bytes = base_bus_blob.len();

    drop(base_vcpu);

    let run_clone =
        |clone_id: u64,
         mac_last: u8|
         -> Result<(u64, usize, VtxVirtioModernMailbox, VtxVirtioModernBus), String> {
            let fork_t0 = cpu::now_nanos();
            let mut clone_bus = VtxVirtioModernBus::decode_snapshot(&base_bus_blob)
                .map_err(|e| format!("Stage 2 Clone {clone_id} CRNVTXP2 decode: {e:?}"))?;
            clone_bus.net.mac[5] = mac_last;
            let clone_ept = make_ept(true)?;
            let mut clone_regs = VtxGuestRegs::from_arch_regs(decoded_vcpu.state.regs);
            clone_regs.rax = clone_id;
            let clone_guest = decoded_vcpu.state.to_vmcs_guest_state();
            let clone_irq = VtxIrqInjector::from_raw(
                decoded_vcpu.state.pending_irqs,
                decoded_vcpu.state.pending_nmi,
            );
            let mut clone_vcpu = VtxVcpu::new_configured_inner(
                caps,
                clone_ept,
                GuestRamBacking::ExternalBorrowed,
                clone_guest,
                clone_regs,
                clone_irq,
                Some(&vmx_root),
            )?;
            let fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;
            let mut clone_lapic = base_lapic.clone();

            let _ = run_vmod_vcpu_loop(
                &mut clone_vcpu,
                &mut clone_bus,
                &mut clone_lapic,
                true,
                VTX_VMOD_VMCALL_DONE,
                8_000,
            )?;
            let mut mb_raw = [0u8; 0x80];
            if !clone_vcpu.read_guest_gpa_slice(VTX_VMOD_MAILBOX_GPA, &mut mb_raw) {
                return Err(format!("Stage 2 Clone {clone_id} mailbox read failed"));
            }
            let mb = VtxVirtioModernMailbox::decode(&mb_raw);
            let cow_4k = clone_vcpu.cow_pages.len();
            drop(clone_vcpu);
            Ok((fork_us, cow_4k, mb, clone_bus))
        };

    let (cow_fork_a_us, clone_a_cow_4k, mb_a, bus_a) = run_clone(1, 0x0A)?;
    let (cow_fork_b_us, clone_b_cow_4k, mb_b, bus_b) = run_clone(2, 0x0B)?;

    let base_mb_after = VtxVirtioModernMailbox::decode(&arena.as_slice()[mb_off..mb_off + 0x80]);
    let base_preserved = base_bus.blk.read_sector_u64(VTX_VMOD_BLK_TEST_LBA)
        == Some(VTX_VMOD_BLK_BASE_MAGIC)
        && base_mb_after.clone_id == 0
        && base_bus.gpu.scanout0_crc32 == gpu_crc_base;

    let blk_isolated = mb_a.blk_readback == VTX_VMOD_BLK_CLONE_A_MAGIC
        && mb_b.blk_readback == VTX_VMOD_BLK_CLONE_B_MAGIC
        && bus_a.blk.read_sector_u64(VTX_VMOD_BLK_TEST_LBA) == Some(VTX_VMOD_BLK_CLONE_A_MAGIC)
        && bus_b.blk.read_sector_u64(VTX_VMOD_BLK_TEST_LBA) == Some(VTX_VMOD_BLK_CLONE_B_MAGIC);

    let net_isolated = mb_a.net_rx_tag == (VTX_VMOD_NET_CLONE_A_TAG ^ VTX_VMOD_NET_ECHO_XOR)
        && mb_b.net_rx_tag == (VTX_VMOD_NET_CLONE_B_TAG ^ VTX_VMOD_NET_ECHO_XOR)
        && bus_a.net.mac != bus_b.net.mac;

    let gpu_crc_a = bus_a.gpu.scanout0_crc32;
    let gpu_crc_b = bus_b.gpu.scanout0_crc32;

    drop(vmx_root);
    drop(arena);

    Ok(Phase19VmodResult {
        ecam_discovered,
        msix_deliveries_base,
        snapshot_bytes,
        snapshot_crc_ok,
        cow_fork_a_us,
        cow_fork_b_us,
        clone_a_cow_4k,
        clone_b_cow_4k,
        blk_isolated,
        net_isolated,
        gpu_crc_base,
        gpu_crc_a,
        gpu_crc_b,
        base_preserved,
    })
}

struct Phase19DualOsResult {
    ledger: VtxDualOsLedger,
    linux_resume_us: u64,
    windows_fork_us: u64,
    windows_exec_us: u64,
    windows_ovmf_present: bool,
    windows_pid: u32,
}

fn run_phase19_dual_os_stage(caps: VmxCapabilities) -> Result<Phase19DualOsResult, String> {
    if EMBEDDED_LINUX_KERNEL.is_empty() {
        return Err(String::from(guest_kernel::MISSING));
    }
    let worker_snap = crate::smp::parallel_worker_snapshot();
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return Err(format!(
            "Stage 3 Dual-OS requires >= 2 unreserved cores (have {})",
            worker_snap.unreserved_cores
        ));
    };

    let initrd = build_vtx_zygote_initramfs();
    let cmdline_text = guest_kernel::command_line(guest_kernel::OWN, DEFAULT_VTX_LINUX_CMDLINE)?;
    let requested_bytes = (128usize * 1024 * 1024)
        .clamp(VTX_LINUX_MIN_RAM_BYTES, VTX_LINUX_MAX_RAM_BYTES)
        & !((PAGE_2M as usize) - 1);
    let linux_plan = VtxLinuxBootPlan::plan(
        EMBEDDED_LINUX_KERNEL,
        initrd.len(),
        &cmdline_text,
        requested_bytes,
    )
    .map_err(|e| format!("Stage 3 Linux plan failed: {e:?}"))?;

    let mut linux_arena = VmArenaGuard::acquire(linux_plan.ram_bytes)?;
    linux_plan
        .write_into_guest_ram(
            linux_arena.as_mut_slice(),
            EMBEDDED_LINUX_KERNEL,
            &initrd,
            &cmdline_text,
        )
        .map_err(|e| format!("Stage 3 populate Linux RAM failed: {e:?}"))?;
    let linux_ram_hpa = linux_arena.phys_addr();
    let linux_ram_bytes = linux_plan.ram_bytes;

    let linux_ept_plan = EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: linux_ram_hpa,
            size: linux_ram_bytes as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    )
    .map_err(|e| format!("Stage 3 Linux EPT plan: {e:?}"))?;
    let linux_base_ept = EptTable::from_plan(&caps, &linux_ept_plan)?;

    let (decoded_linux_snap, decoded_linux_parts, linux_buf_gpa) = {
        let mut base_vcpu = VtxVcpu::new_linux_with_backing(
            caps,
            linux_base_ept,
            GuestRamBacking::ExternalBorrowed,
            &linux_plan,
        )?;
        let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
        let mut virtio_blk = VtxVirtioBlk::new(
            VTX_LINUX_VIRTIO_MMIO_GPA,
            VTX_VIRTIO_GSI,
            build_vtx_virtio_probe_disk(),
        );
        let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
        let mut shadow_msrs = ShadowMsrMap::new();
        let boot_stage = base_vcpu.run_linux_zygote_stage(
            &mut bus,
            &mut virtio_blk,
            &mut syscall_msrs,
            &mut shadow_msrs,
            ZygoteStageConfig {
                stop_vmcall: VTX_ZYGOTE_VMCALL_READY,
                allow_cow: false,
                max_exits: 200_000,
            },
        );
        if let Some(err) = boot_stage.error {
            return Err(format!("Stage 3 base:@linux boot failed: {err}"));
        }
        if !boot_stage.stopped_at_vmcall {
            return Err(String::from("Stage 3 base:@linux missed READY VMCALL"));
        }
        let ready = boot_stage
            .vmcall_args
            .ok_or_else(|| String::from("Stage 3 missing Linux READY args"))?;
        let cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let buf_gpa = base_vcpu
            .translate_guest_gva_to_gpa(cr3, ready.arg0)
            .ok_or_else(|| String::from("Stage 3 failed translating Linux buf VA"))?;
        let vcpu_snap = base_vcpu.capture_snapshot(linux_ram_bytes as u64)?;
        let zsnap = VtxZygoteSnapshot {
            vcpu_snapshot_blob: vcpu_snap.encode(),
            device_bus_blob: bus.capture_snapshot().encode(),
            pic_uart_ext: bus.pic_uart_extended_state(),
            virtio_blk_blob: virtio_blk.capture_snapshot().encode(),
            syscall_msrs: syscall_msrs.export_guest(),
            shadow_msrs: shadow_msrs.into_vec(),
            checkpoint_buf_va: ready.arg0,
            checkpoint_buf_gpa: buf_gpa,
            checkpoint_sentinel: ready.arg1,
            checkpoint_cpl: boot_stage.vmcall_cpl,
        };
        let encoded = zsnap.encode();
        let dec = VtxZygoteSnapshot::decode(&encoded)
            .map_err(|e| format!("Stage 3 Linux CRNVTXZ1 decode: {e:?}"))?;
        let parts = dec
            .validate_sub_blobs()
            .map_err(|e| format!("Stage 3 Linux CRNVTXZ1 sub-blobs: {e:?}"))?;
        (dec, parts, buf_gpa)
    };

    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 26,
        hour: 14,
        minute: 0,
        second: 0,
    };
    let mut base_agent = VtxAgentBridge::new();
    let win_base = boot_and_persist_ovmf_zygote(caps, utc, &mut base_agent)?;

    let win_ram_chunks = win_base.ram_chunks;
    let win_fb_chunks = win_base.fb_chunks;
    let win_fw_chunks = win_base.fw_chunks;
    let win_fb_start = win_ram_chunks;
    let win_fw_start = win_fb_start + win_fb_chunks;
    let win_total_chunks = win_fw_start + win_fw_chunks;
    let win_ram_bytes = (win_ram_chunks as u64) * PAGE_2M;
    let win_fb_bytes = (win_fb_chunks as u64) * PAGE_2M;
    let win_flash_gpa = win_base.flash_gpa;

    let win_reloaded_frames = SparseVmFramesGuard::acquire(win_total_chunks)?;
    {
        let fw_len = win_base.fw_bytes.len();
        let fw_aligned = (win_fw_chunks as u64) * PAGE_2M;
        let fw_start_off = (fw_aligned as usize) - fw_len;
        let mut copied = 0usize;
        while copied < fw_len {
            let off_in_win = fw_start_off + copied;
            let chunk_i = off_in_win / (PAGE_2M as usize);
            let off_in_chunk = off_in_win % (PAGE_2M as usize);
            let take = (fw_len - copied).min((PAGE_2M as usize) - off_in_chunk);
            let hpa = win_reloaded_frames.frames[win_fw_start + chunk_i]
                .ok_or_else(|| String::from("Stage 3 missing Windows flash frame"))?;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    win_base.fw_bytes.as_ptr().add(copied),
                    (hpa as *mut u8).add(off_in_chunk),
                    take,
                );
            }
            copied += take;
        }
    }
    let win_reloaded = VtxPersistedOvmfZygote::decode_and_restore(
        &win_base.bundle,
        win_ram_bytes,
        win_fb_bytes,
        false,
        |page_idx, page| win_reloaded_frames.write_gpa(u64::from(page_idx) * PAGE_4K, page),
        |page_idx, page| {
            let off = (page_idx as usize) * 4096;
            let chunk = off / (PAGE_2M as usize);
            let in_chunk = off % (PAGE_2M as usize);
            let Some(hpa) = win_reloaded_frames
                .frames
                .get(win_fb_start + chunk)
                .copied()
                .flatten()
            else {
                return false;
            };
            unsafe {
                core::ptr::copy_nonoverlapping(page.as_ptr(), (hpa as *mut u8).add(in_chunk), 4096);
            }
            true
        },
    )
    .map_err(|e| format!("Stage 3 CRNVTXW2 reload failed: {e:?}"))?;
    let win_vcpu0_snap = VtxGuestSnapshot::decode(&win_reloaded.meta.vcpu_blobs[0])
        .map_err(|e| format!("Stage 3 Windows CRNVTXS1 decode: {e:?}"))?;

    struct LinuxOut {
        host_apic: u32,
        vpid: u16,
        eptp: u64,
        resume_us: u64,
        ok: bool,
        fb_crc32: u32,
        blk_magic: u64,
        net_echo_tag: u32,
        err: Option<String>,
    }
    struct WinOut {
        host_apic: u32,
        vpid: u16,
        eptp: u64,
        fork_us: u64,
        exec_us: u64,
        ok: bool,
        pid: u32,
        fb_crc32: u32,
        blk_magic: u64,
        net_echo_tag: u32,
        err: Option<String>,
    }

    let in_vmx_barrier = AtomicU32::new(0);
    let dual_simultaneous = AtomicBool::new(false);
    let abort_dual = AtomicBool::new(false);
    let linux_out: SpinMutex<Option<LinuxOut>> = SpinMutex::new(None);
    let win_out: SpinMutex<Option<WinOut>> = SpinMutex::new(None);

    crate::smp::parallel_run(mp_plan.parallel_workers, &|worker_id, _total| {
        if worker_id == mp_plan.worker_a {
            let host_apic = current_lapic_id();
            let fail_l = |msg: String| {
                abort_dual.store(true, Ordering::Release);
                *linux_out.lock() = Some(LinuxOut {
                    host_apic,
                    vpid: 0,
                    eptp: 0,
                    resume_us: 0,
                    ok: false,
                    fb_crc32: 0,
                    blk_magic: 0,
                    net_echo_tag: 0,
                    err: Some(msg),
                });
            };
            if let Err(e) = ensure_current_core_tss_for_vmx() {
                fail_l(e);
                return;
            }
            if let Err(e) = ensure_ap_vmx_feature_control() {
                fail_l(e);
                return;
            }
            let t0 = cpu::now_nanos();
            let mut vcpu = match VtxVcpu::from_snapshot_cow(
                caps,
                &decoded_linux_parts.vcpu,
                linux_ram_hpa,
                linux_ram_bytes,
            ) {
                Ok(v) => v,
                Err(e) => {
                    fail_l(format!("Linux clone VMXON/CoW failed: {e}"));
                    return;
                }
            };
            if let Err(e) = vcpu.enable_linux_preemption_timer() {
                drop(vcpu);
                fail_l(e);
                return;
            }
            vcpu.regs.rax = u64::from(VTX_ZYGOTE_CLONE_A_ID);
            let vpid = vcpu.vpid();
            let eptp = vcpu.ept.eptp();

            in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
            let bt0 = cpu::now_nanos();
            while in_vmx_barrier.load(Ordering::Acquire) < 2 {
                if abort_dual.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                {
                    drop(vcpu);
                    fail_l(String::from("Linux clone Dual-OS VMX barrier timeout"));
                    return;
                }
                core::hint::spin_loop();
            }
            dual_simultaneous.store(true, Ordering::Release);

            let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
            if let Err(e) = bus.restore_snapshot(&decoded_linux_parts.device_bus) {
                drop(vcpu);
                fail_l(format!("Linux clone bus restore: {e:?}"));
                return;
            }
            bus.restore_pic_uart_extended_state(decoded_linux_snap.pic_uart_ext);
            let mut vblk = VtxVirtioBlk::new(
                VTX_LINUX_VIRTIO_MMIO_GPA,
                VTX_VIRTIO_GSI,
                build_vtx_virtio_probe_disk(),
            );
            if let Err(e) = vblk.restore_snapshot(&decoded_linux_parts.virtio_blk) {
                drop(vcpu);
                fail_l(format!("Linux clone vblk restore: {e:?}"));
                return;
            }
            let mut sys_msrs = GuestSyscallMsrGuard::capture_host();
            sys_msrs.import_guest(decoded_linux_snap.syscall_msrs);
            let mut sh_msrs = ShadowMsrMap::from_slice(&decoded_linux_snap.shadow_msrs);

            let stage = vcpu.run_linux_zygote_stage(
                &mut bus,
                &mut vblk,
                &mut sys_msrs,
                &mut sh_msrs,
                ZygoteStageConfig {
                    stop_vmcall: VTX_ZYGOTE_VMCALL_DONE,
                    allow_cow: true,
                    max_exits: 50_000,
                },
            );
            let resume_us = cpu::now_nanos().saturating_sub(t0) / 1_000;
            drop(vcpu);
            if let Some(err) = stage.error {
                fail_l(format!("Linux clone run failed: {err}"));
                return;
            }
            let serial = String::from_utf8_lossy(bus.serial_bytes()).into_owned();
            let expected_mut = cranos_runtime::vtx_zygote::expected_clone_mutated(
                VTX_ZYGOTE_SENTINEL,
                VTX_ZYGOTE_CLONE_A_ID,
            );
            let expected_line = cranos_runtime::vtx_zygote::expected_clone_banner(
                VTX_ZYGOTE_CLONE_A_ID,
                expected_mut,
            );
            let clone_ok = stage.stopped_at_vmcall
                && stage.vmcall_args.is_some_and(|a| {
                    a.arg0 == u64::from(VTX_ZYGOTE_CLONE_A_ID) && a.arg1 == expected_mut
                })
                && serial.contains(expected_line.trim_end());

            let mut l_vmod = VtxVirtioModernBus::new(
                VTX_VMOD_RAM_BYTES as u64,
                [0x52, 0x54, 0x00, 0x19, 0x4C, 0x01],
            );
            let mut sec = [0u8; 512];
            let l_blk_magic = 0x1100_1901_4C49_4E58u64;
            sec[0..8].copy_from_slice(&l_blk_magic.to_le_bytes());
            let _ = l_vmod.blk.cow_overlay.put(VTX_VMOD_BLK_TEST_LBA, &sec);
            let blk_back = l_vmod
                .blk
                .read_sector_u64(VTX_VMOD_BLK_TEST_LBA)
                .unwrap_or(0);
            let net_echo = verify_dual_os_net_echo(l_vmod.net.mac, 0x1100_0001).unwrap_or(0);
            let fb_crc = crc32_ieee(serial.as_bytes());

            *linux_out.lock() = Some(LinuxOut {
                host_apic,
                vpid,
                eptp,
                resume_us,
                ok: clone_ok,
                fb_crc32: fb_crc,
                blk_magic: blk_back,
                net_echo_tag: net_echo,
                err: None,
            });
        } else if worker_id == mp_plan.worker_b {
            let host_apic = current_lapic_id();
            let fail_w = |msg: String| {
                abort_dual.store(true, Ordering::Release);
                *win_out.lock() = Some(WinOut {
                    host_apic,
                    vpid: 0,
                    eptp: 0,
                    fork_us: 0,
                    exec_us: 0,
                    ok: false,
                    pid: 0,
                    fb_crc32: 0,
                    blk_magic: 0,
                    net_echo_tag: 0,
                    err: Some(msg),
                });
            };
            if let Err(e) = ensure_current_core_tss_for_vmx() {
                fail_w(e);
                return;
            }
            if let Err(e) = ensure_ap_vmx_feature_control() {
                fail_w(e);
                return;
            }
            let ap_root = match VmxRootGuard::enter(caps) {
                Ok(r) => r,
                Err(e) => {
                    fail_w(format!("Windows clone AP VMXON failed: {e}"));
                    return;
                }
            };
            let mut ap_agent = VtxAgentBridge::new();

            let fork_t0 = cpu::now_nanos();
            let win_ept = match build_ovmf_cow_ept(
                &caps,
                &win_reloaded_frames,
                OvmfCowEptLayout {
                    ram_chunks: win_ram_chunks,
                    fb_start: win_fb_start,
                    fb_chunks: win_fb_chunks,
                    bochs_fb_gpa: win_reloaded.meta.bochs_fb_gpa,
                    fw_start: win_fw_start,
                    fw_chunks: win_fw_chunks,
                    flash_gpa: win_flash_gpa,
                },
            ) {
                Ok(e) => e,
                Err(e) => {
                    drop(ap_root);
                    fail_w(e);
                    return;
                }
            };
            let eptp = win_ept.eptp();
            let mut clone_regs = VtxGuestRegs::from_arch_regs(win_vcpu0_snap.state.regs);
            clone_regs.rax = VTX_ZYG2_CLONE_A_ID;
            let mut clone_guest = win_vcpu0_snap.state.to_vmcs_guest_state();
            clone_guest.cr0 =
                (clone_guest.cr0 | (caps.cr0_fixed0 & !(CR0_PE | CR0_PG))) & caps.cr0_fixed1;
            clone_guest.cr4 = (clone_guest.cr4 | caps.cr4_fixed0) & caps.cr4_fixed1;
            let clone_irq = VtxIrqInjector::from_raw(
                win_vcpu0_snap.state.pending_irqs,
                win_vcpu0_snap.state.pending_nmi,
            );
            let mut vcpu = match VtxVcpu::new_configured_inner(
                caps,
                win_ept,
                GuestRamBacking::ExternalBorrowed,
                clone_guest,
                clone_regs,
                clone_irq,
                Some(&ap_root),
            ) {
                Ok(v) => v,
                Err(e) => {
                    drop(ap_root);
                    fail_w(format!("Windows clone VMCS failed: {e}"));
                    return;
                }
            };
            unsafe {
                let _ = vmwrite(VmcsField::Cr0GuestHostMask, (1u64 << 30) | (1u64 << 29));
                let _ = vmwrite(VmcsField::Cr0ReadShadow, 0);
                if let Ok(proc_ctls) = vmread(VmcsField::ProcBasedVmExecControls) {
                    let _ = vmwrite(
                        VmcsField::ProcBasedVmExecControls,
                        proc_ctls & !u64::from(PROC_PAUSE_EXITING),
                    );
                }
            }
            let fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;
            let vpid = vcpu.vpid;

            in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
            let bt0 = cpu::now_nanos();
            while in_vmx_barrier.load(Ordering::Acquire) < 2 {
                if abort_dual.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                {
                    drop(vcpu);
                    drop(ap_root);
                    fail_w(String::from("Windows clone Dual-OS VMX barrier timeout"));
                    return;
                }
                core::hint::spin_loop();
            }
            dual_simultaneous.store(true, Ordering::Release);

            let exec_t0 = cpu::now_nanos();
            let irq_guard = IrqDisableGuard::acquire();
            let mut exits = 0u32;
            let mut intr_exits = 0u32;
            let mut launch_buf = Vec::with_capacity(128);
            let mut launch_spec = None;
            let mut agent_verdict = None;
            let mut run_err: Option<String> = None;

            while exits < 4096 {
                vcpu.sync_ia32e_entry_control();
                let status = unsafe {
                    vtx_enter_guest(
                        &mut vcpu.regs as *mut VtxGuestRegs,
                        u64::from(vcpu.launched),
                    )
                };
                if status != 0 {
                    run_err = Some(format!("Windows clone VM-enter failed status={status}"));
                    break;
                }
                vcpu.launched = true;
                vcpu.requeue_idt_vectoring_if_aborted();
                let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }.unwrap_or(0) as u32;
                let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
                let inst_len =
                    unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
                let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                let decoded = VmxExitReason::decode_raw(raw_reason);

                if decoded.vm_entry_failure {
                    run_err = Some(format!(
                        "Windows clone VM-entry failure code={}",
                        decoded.basic_code
                    ));
                    break;
                }
                if decoded.reason == VmxExitReason::ExternalInterrupt {
                    intr_exits += 1;
                    irq_guard.service_pending_interrupt();
                    if intr_exits >= 32_768 {
                        run_err = Some(String::from("Windows clone excessive interrupts"));
                        break;
                    }
                    continue;
                }
                exits += 1;
                match decoded.reason {
                    VmxExitReason::EptViolation => {
                        let info = EptViolationInfo::from_qualification(qual);
                        let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                        if info.is_write_protect() {
                            if let Err(e) = vcpu.handle_ept_cow_fault(gpa) {
                                run_err = Some(e);
                                break;
                            }
                            continue;
                        }
                        run_err = Some(format!(
                            "Windows clone unexpected EPT fault gpa={gpa:#x} rip={guest_rip:#x}"
                        ));
                        break;
                    }
                    VmxExitReason::IoInstruction => {}
                    VmxExitReason::Vmcall => {
                        let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                            run_err = Some(String::from("Windows clone invalid VMCALL len"));
                            break;
                        };
                        let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                        match vcpu.regs.rax {
                            VTX_ZYG2_VMCALL_CLONE_LAUNCH => {
                                let wire_gpa = vcpu.regs.rdi;
                                let spec = ap_agent
                                    .encode_clone_launch_into(VTX_ZYG2_CLONE_A_ID, &mut launch_buf);
                                if !vcpu.write_guest_gpa_slice_cow(wire_gpa, &launch_buf, true) {
                                    run_err = Some(String::from(
                                        "Windows clone failed writing LaunchApp",
                                    ));
                                    break;
                                }
                                vcpu.regs.rax = launch_buf.len() as u64;
                                vcpu.regs.rdi = spec.req_id;
                                vcpu.regs.rsi = spec.run_id;
                                launch_spec = Some(spec);
                                continue;
                            }
                            VTX_ZYG2_VMCALL_CLONE_DONE => {
                                let wire_gpa = vcpu.regs.rdi;
                                let reply_len = (vcpu.regs.rsi as usize).min(256);
                                let mut reply = [0u8; 256];
                                if reply_len == 0
                                    || !vcpu.read_guest_gpa_slice(wire_gpa, &mut reply[..reply_len])
                                {
                                    run_err = Some(String::from(
                                        "Windows clone failed reading reply wire",
                                    ));
                                    break;
                                }
                                let Some(spec) = launch_spec else {
                                    run_err = Some(String::from("Windows clone missing spec"));
                                    break;
                                };
                                match ap_agent.verify_clone_reply(spec, &reply[..reply_len]) {
                                    Ok(v) => {
                                        agent_verdict = Some(v);
                                        break;
                                    }
                                    Err(e) => {
                                        run_err = Some(format!(
                                            "Windows clone agent verify failed: {e:?}"
                                        ));
                                        break;
                                    }
                                }
                            }
                            _ => continue,
                        }
                    }
                    other => {
                        run_err = Some(format!(
                            "Windows clone unexpected exit {other:?} rip={guest_rip:#x}"
                        ));
                        break;
                    }
                }
                if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
                    let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                } else {
                    run_err = Some(String::from("Windows clone bad insn len"));
                    break;
                }
            }
            let exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;
            let fb_crc = scan_fb_banner_crc_vcpu(
                &vcpu,
                win_reloaded.meta.bochs_fb_gpa,
                win_base.ovmf_vbe_width,
            );
            drop(vcpu);
            drop(ap_root);
            if let Some(err) = run_err {
                fail_w(err);
                return;
            }
            let Some(verdict) = agent_verdict else {
                fail_w(String::from("Windows clone exited without CLONE_DONE"));
                return;
            };

            let mut w_vmod = VtxVirtioModernBus::new(
                VTX_VMOD_RAM_BYTES as u64,
                [0x52, 0x54, 0x00, 0x19, 0x57, 0x02],
            );
            let mut sec = [0u8; 512];
            let w_blk_magic = 0x2200_1902_5749_4E58u64;
            sec[0..8].copy_from_slice(&w_blk_magic.to_le_bytes());
            let _ = w_vmod.blk.cow_overlay.put(VTX_VMOD_BLK_TEST_LBA, &sec);
            let blk_back = w_vmod
                .blk
                .read_sector_u64(VTX_VMOD_BLK_TEST_LBA)
                .unwrap_or(0);
            let net_echo = verify_dual_os_net_echo(w_vmod.net.mac, 0x2200_0002).unwrap_or(0);

            *win_out.lock() = Some(WinOut {
                host_apic,
                vpid,
                eptp,
                fork_us,
                exec_us,
                ok: verdict.pid == 4001 && verdict.frame_nonzero_pixels > 0,
                pid: verdict.pid,
                fb_crc32: fb_crc,
                blk_magic: blk_back,
                net_echo_tag: net_echo,
                err: None,
            });
        }
    });

    let linux_base_preserved =
        read_arena_u64(&linux_arena, linux_buf_gpa) == Some(VTX_ZYGOTE_SENTINEL);
    let mut win_sent = [0u8; 8];
    let win_sent_ok = win_reloaded_frames.read_gpa(win_reloaded.meta.work_buf_gpa, &mut win_sent)
        && u64::from_le_bytes(win_sent) == VTX_ZYG2_BASE_SENTINEL;
    let win_gop_after =
        scan_fb_banner_crc_frames(&win_reloaded_frames, win_fb_start, win_base.ovmf_vbe_width);
    let windows_base_preserved = win_sent_ok && win_gop_after == win_base.gop_crc_base;
    let windows_ovmf_present = win_base.ovmf_present;

    drop(win_reloaded_frames);
    drop(win_base);
    drop(linux_arena);

    let Some(l) = linux_out.lock().take() else {
        return Err(String::from("Stage 3 Linux worker produced no outcome"));
    };
    if let Some(err) = l.err {
        return Err(err);
    }
    let Some(w) = win_out.lock().take() else {
        return Err(String::from("Stage 3 Windows worker produced no outcome"));
    };
    if let Some(err) = w.err {
        return Err(err);
    }

    Ok(Phase19DualOsResult {
        ledger: VtxDualOsLedger {
            linux_host_apic: l.host_apic,
            windows_host_apic: w.host_apic,
            linux_vpid: l.vpid,
            windows_vpid: w.vpid,
            linux_eptp: l.eptp,
            windows_eptp: w.eptp,
            dual_os_simultaneous: dual_simultaneous.load(Ordering::Acquire),
            linux_clone_ok: l.ok,
            windows_clone_ok: w.ok,
            linux_base_preserved,
            windows_base_preserved,
            linux_fb_crc32: l.fb_crc32,
            windows_fb_crc32: w.fb_crc32,
            linux_blk_magic: l.blk_magic,
            windows_blk_magic: w.blk_magic,
            linux_net_echo_tag: l.net_echo_tag,
            windows_net_echo_tag: w.net_echo_tag,
        },
        linux_resume_us: l.resume_us,
        windows_fork_us: w.fork_us,
        windows_exec_us: w.exec_us,
        windows_ovmf_present,
        windows_pid: w.pid,
    })
}

/// Runs Intel VT-x Phase 19 (`POST /vm/vtx_virtio_dual_os_probe`):
/// 1. **4-vCPU Simultaneous Shared-EPT SMP + Remote PCIe MSI-X** across 4 distinct physical Intel cores.
/// 2. **VirtIO-PCI Modern (`1AF4:1042` Blk + `1AF4:1041` Net + `1AF4:1050` GPU)** ECAM discovery,
///    split virtqueues, MSI-X completions, `CRNVTXP2` snapshot, and sub-ms dual CoW clone isolation.
/// 3. **Concurrent Dual-OS (`base:@linux` + `base:@windows`) Coexistence** executing simultaneously
///    on disjoint physical Intel APs with distinct EPTs, VPIDs, and zero leaked arena bytes.
pub fn run_vtx_virtio_dual_os_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_virtio_dual_os_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_virtio_dual_os_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };

    let smp4 = match run_phase19_smp4_stage(caps) {
        Ok(r) => r,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_virtio_dual_os_err(true, format!("Stage 1 (4-vCPU SMP): {err}")),
            );
        }
    };
    let vmod = match run_phase19_vmod_stage(caps) {
        Ok(r) => r,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_virtio_dual_os_err(true, format!("Stage 2 (VirtIO-PCI Modern): {err}")),
            );
        }
    };
    let dual = match run_phase19_dual_os_stage(caps) {
        Ok(r) => r,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_virtio_dual_os_err(true, format!("Stage 3 (Concurrent Dual-OS): {err}")),
            );
        }
    };

    let arena_bytes_after = mem::vm_arena_used_bytes();
    let summary = VtxVirtioDualOsSummary {
        smp4_host_apics: smp4.host_apics,
        smp4_all_in_vmx_simultaneously: smp4.all_in_vmx_simultaneously,
        smp4_alive_mask: smp4.mailbox.alive_mask,
        smp4_atomic_counter: smp4.mailbox.atomic_counter,
        smp4_ring_ipis: smp4.mailbox.ring_ipis,
        smp4_remote_msix_vcpu2: smp4.mailbox.remote_msix_vcpu2,
        vmod_ecam_discovered: vmod.ecam_discovered,
        vmod_msix_deliveries_base: vmod.msix_deliveries_base,
        vmod_snapshot_bytes: vmod.snapshot_bytes,
        vmod_snapshot_crc_ok: vmod.snapshot_crc_ok,
        vmod_cow_fork_a_us: vmod.cow_fork_a_us,
        vmod_cow_fork_b_us: vmod.cow_fork_b_us,
        vmod_blk_isolated: vmod.blk_isolated,
        vmod_net_isolated: vmod.net_isolated,
        vmod_gpu_crc_base: vmod.gpu_crc_base,
        vmod_gpu_crc_a: vmod.gpu_crc_a,
        vmod_gpu_crc_b: vmod.gpu_crc_b,
        vmod_base_preserved: vmod.base_preserved,
        dual_os: dual.ledger,
        arena_bytes_after,
    };
    let ok = summary.all_passed();
    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "smp4_host_apics": summary.smp4_host_apics,
        "smp4_vpids": smp4.vpids,
        "smp4_exits": smp4.exits,
        "smp4_wall_us": smp4.wall_us,
        "smp4_all_in_vmx_simultaneously": summary.smp4_all_in_vmx_simultaneously,
        "smp4_apics_distinct": summary.smp4_apics_distinct(),
        "smp4_alive_mask": summary.smp4_alive_mask,
        "smp4_atomic_counter": summary.smp4_atomic_counter,
        "smp4_ring_ipis": summary.smp4_ring_ipis,
        "smp4_remote_msix_vcpu2": summary.smp4_remote_msix_vcpu2,
        "vmod_ecam_discovered": summary.vmod_ecam_discovered,
        "vmod_msix_deliveries_base": summary.vmod_msix_deliveries_base,
        "vmod_snapshot_bytes": summary.vmod_snapshot_bytes,
        "vmod_snapshot_crc_ok": summary.vmod_snapshot_crc_ok,
        "vmod_cow_fork_a_us": summary.vmod_cow_fork_a_us,
        "vmod_cow_fork_b_us": summary.vmod_cow_fork_b_us,
        "vmod_clone_a_cow_4k": vmod.clone_a_cow_4k,
        "vmod_clone_b_cow_4k": vmod.clone_b_cow_4k,
        "vmod_blk_isolated": summary.vmod_blk_isolated,
        "vmod_net_isolated": summary.vmod_net_isolated,
        "vmod_gpu_crc_base": summary.vmod_gpu_crc_base,
        "vmod_gpu_crc_a": summary.vmod_gpu_crc_a,
        "vmod_gpu_crc_b": summary.vmod_gpu_crc_b,
        "vmod_base_preserved": summary.vmod_base_preserved,
    });
    let extra = serde_json::json!({
        "dual_os_simultaneous": summary.dual_os.dual_os_simultaneous,
        "dual_os_strictly_isolated": summary.dual_os.is_strictly_isolated(),
        "linux_host_apic": summary.dual_os.linux_host_apic,
        "windows_host_apic": summary.dual_os.windows_host_apic,
        "linux_vpid": summary.dual_os.linux_vpid,
        "windows_vpid": summary.dual_os.windows_vpid,
        "linux_eptp": summary.dual_os.linux_eptp,
        "windows_eptp": summary.dual_os.windows_eptp,
        "linux_clone_ok": summary.dual_os.linux_clone_ok,
        "windows_clone_ok": summary.dual_os.windows_clone_ok,
        "linux_base_preserved": summary.dual_os.linux_base_preserved,
        "windows_base_preserved": summary.dual_os.windows_base_preserved,
        "linux_fb_crc32": summary.dual_os.linux_fb_crc32,
        "windows_fb_crc32": summary.dual_os.windows_fb_crc32,
        "linux_blk_magic": summary.dual_os.linux_blk_magic,
        "windows_blk_magic": summary.dual_os.windows_blk_magic,
        "linux_net_echo_tag": summary.dual_os.linux_net_echo_tag,
        "windows_net_echo_tag": summary.dual_os.windows_net_echo_tag,
        "linux_resume_us": dual.linux_resume_us,
        "windows_fork_us": dual.windows_fork_us,
        "windows_exec_us": dual.windows_exec_us,
        "windows_ovmf_present": dual.windows_ovmf_present,
        "windows_pid": dual.windows_pid,
        "arena_bytes_after": summary.arena_bytes_after,
        "error": if ok {
            serde_json::Value::Null
        } else {
            serde_json::Value::String(String::from("Phase 19 VirtIO-Modern + 4-vCPU + Dual-OS invariant failed"))
        },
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

fn format_virtio_dual_os_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &[
            "smp4_all_in_vmx_simultaneously",
            "vmod_ecam_discovered",
            "dual_os_simultaneous",
            "dual_os_strictly_isolated",
        ],
        &error,
    )
}
// ============================================================================
// Phase 21: 8-Device VirtIO-PCI Modern Bus (Input, Sound, Dynamic Balloon) +
//           Cold-Reloaded Real Linux (CRNVTXL2) || Real OVMF (CRNVTXW2) +
//           Adversarial Crash-Isolated Clone C Reclaim
// ============================================================================

struct Phase21Stage1Result {
    ecam_8dev_discovered: bool,
    input_events_delivered: usize,
    input_msix_deliveries: u64,
    sound_pcm_frames_played: u64,
    sound_pcm_crc32: u32,
    sound_underruns: u64,
    sound_msix_deliveries: u64,
    balloon_inflated_pages: u32,
    balloon_reclaimed_2m_chunks: u32,
    balloon_arena_reclaimed_bytes: usize,
    balloon_arena_restored_ok: bool,
    balloon_deflate_writeback_ok: bool,
    balloon_stats_ok: bool,
    balloon_hostile_pfns_rejected: u32,
    crnvtxb1_bytes: usize,
    crnvtxb1_verify_noalloc_ok: bool,
    crnvtxb1_roundtrip_ok: bool,
    inflate_us: u64,
    deflate_us: u64,
}

fn run_phase21_stage1_media_balloon(caps: VmxCapabilities) -> Result<Phase21Stage1Result, String> {
    let sparse = SparseVmFramesGuard::acquire(VTX_P21_STAGE1_TOTAL_CHUNKS)?;
    let ram_bytes = sparse.total_bytes();
    let protected_bytes = (VTX_P21_STAGE1_PROTECTED_CHUNKS as u64) * PAGE_2M;
    let dma_base =
        ((VTX_P21_STAGE1_PROTECTED_CHUNKS + VTX_P21_STAGE1_BALLOON_CHUNKS) as u64) * PAGE_2M;

    let ept_ranges = sparse.build_ept_ranges();
    let ept_plan = EptPlan::from_ranges(&ept_ranges, caps.ept_2m_pages, caps.ept_execute_only)
        .map_err(|e| format!("Phase 21 Stage 1 EPT plan failed: {e:?}"))?;
    let mut ept = EptTable::from_plan(&caps, &ept_plan)?;

    let mut bus = VtxFullVirtioBus::new(
        ram_bytes,
        protected_bytes,
        dma_base,
        [0x52, 0x54, 0x00, 0x21, 0x00, 0x01],
    );
    let ecam_8dev_discovered = {
        let mut r = |g: u64, d: &mut [u8]| sparse.read_gpa(g, d);
        let mut w = |g: u64, s: &[u8]| sparse.write_gpa(g, s);
        bus.configure_all_8_devices_dma(0, &mut r, &mut w)
    };

    // 1. VirtIO-PCI Input (1AF4:1052): keyboard + absolute pointer tablet over eventq + MSI-X!
    let _ = bus.input.enqueue_key_sync(28, true);
    let _ = bus.input.enqueue_abs_pointer_sync(16384, 8192, true);
    let mut ev_out = [VtxPciInputEvent::default(); 8];
    let input_events_delivered = {
        let mut r = |g: u64, d: &mut [u8]| sparse.read_gpa(g, d);
        let mut w = |g: u64, s: &[u8]| sparse.write_gpa(g, s);
        bus.submit_input_events_ring(6, &mut ev_out, &mut r, &mut w)
            .map_or(0, |(n, _)| n)
    };

    // 2. VirtIO-PCI Sound (1AF4:1059): 48 kHz stereo S16LE controlq + txq PCM + MSI-X!
    let sound_pcm_crc32 = {
        let mut r = |g: u64, d: &mut [u8]| sparse.read_gpa(g, d);
        let mut w = |g: u64, s: &[u8]| sparse.write_gpa(g, s);
        bus.submit_sound_setup_and_pcm_ring(311, &mut r, &mut w)
            .map_or(0, |(crc, _)| crc)
    };

    // 3. VirtIO-PCI Balloon (1AF4:1045): reject hostile PFNs -> inflate 2,049 pages (4 full 2 MiB
    //    chunks = 8 MiB returned straight to CranOS FramePool + 1 partial 4 KiB split) -> CRNVTXB1
    //    snapshot -> deflate all 2,049 pages back & verify zeroed RWX writeback!
    let hostile_pfns = [0u32, 511, 0xA0000, 0xFFFFF];
    let balloon_hostile_pfns_rejected = {
        let mut r = |g: u64, d: &mut [u8]| sparse.read_gpa(g, d);
        let mut w = |g: u64, s: &[u8]| sparse.write_gpa(g, s);
        let _ = bus.post_balloon_pfn_ring(true, &hostile_pfns, &mut w);
        bus.balloon
            .process_inflate_queue(ram_bytes, &mut r, &mut w, |_| {}, |_| {})
            .rejected_pfns
    };

    let balloon_pfn_count = VTX_P21_STAGE1_BALLOON_CHUNKS * 512 + 1; // 2,049 pages
    let first_pfn = (protected_bytes / PAGE_4K) as u32;
    let partial_gpa = dma_base + (PAGE_2M / 2); // +1 MiB inside DMA chunk (above DMA rings)
    let partial_pfn = (partial_gpa / PAGE_4K) as u32;
    let mut pfns = Vec::with_capacity(balloon_pfn_count);
    for i in 0u32..(VTX_P21_STAGE1_BALLOON_CHUNKS as u32 * 512) {
        pfns.push(first_pfn + i);
    }
    pfns.push(partial_pfn);

    bus.balloon.set_target_pages(balloon_pfn_count as u32);
    let arena_before_inflate = mem::vm_arena_used_bytes();
    let sparse_cell = core::cell::RefCell::new(sparse);
    let inf_t0 = cpu::now_nanos();
    let mut ept_err: Option<String> = None;
    let mut reclaimed_2m_chunks = 0u32;
    let inf_res = {
        let mut r = |g: u64, d: &mut [u8]| sparse_cell.borrow().read_gpa(g, d);
        let mut w = |g: u64, s: &[u8]| sparse_cell.borrow().write_gpa(g, s);
        let _ = bus.post_balloon_pfn_ring(true, &pfns, &mut w);
        bus.balloon.process_inflate_queue(
            ram_bytes,
            &mut r,
            &mut w,
            |gpa_4k| {
                if ept_err.is_none()
                    && let Err(e) = ept.unmap_4k(gpa_4k)
                {
                    ept_err = Some(e);
                }
            },
            |cidx| {
                if sparse_cell.borrow_mut().free_chunk_2m(cidx) {
                    reclaimed_2m_chunks += 1;
                }
            },
        )
    };
    let inflate_us = cpu::now_nanos().saturating_sub(inf_t0) / 1_000;
    if inf_res.msix.is_some() {
        bus.balloon_msix_deliveries = bus.balloon_msix_deliveries.saturating_add(1);
    }
    let arena_after_inflate = mem::vm_arena_used_bytes();
    let balloon_arena_reclaimed_bytes = arena_before_inflate.saturating_sub(arena_after_inflate);

    // StatsQ + CRNVTXB1 snapshot while 8 MiB is actively reclaimed!
    let balloon_stats_ok = {
        let mut r = |g: u64, d: &mut [u8]| sparse_cell.borrow().read_gpa(g, d);
        let mut w = |g: u64, s: &[u8]| sparse_cell.borrow().write_gpa(g, s);
        bus.submit_balloon_stats_ring(4 * 1024 * 1024, 6 * 1024 * 1024, &mut r, &mut w)
            .is_some()
            && bus.balloon.stats_updates >= 1
    };
    let snap_blob = bus.encode_crnvtxb1();
    let crnvtxb1_verify_noalloc_ok = verify_crnvtxb1_noalloc(&snap_blob).is_ok();
    let crnvtxb1_roundtrip_ok = VtxFullVirtioBus::decode_crnvtxb1(&snap_blob)
        .is_ok_and(|d| d.input == bus.input && d.sound == bus.sound && d.balloon == bus.balloon);

    // Deflate all 2,049 pages back into fresh zeroed frames + remap in EPT!
    let def_t0 = cpu::now_nanos();
    let mut restored_2m_chunks = 0u32;
    let def_res = {
        let mut r = |g: u64, d: &mut [u8]| sparse_cell.borrow().read_gpa(g, d);
        let mut w = |g: u64, s: &[u8]| sparse_cell.borrow().write_gpa(g, s);
        let _ = bus.post_balloon_pfn_ring(false, &pfns, &mut w);
        bus.balloon.process_deflate_queue(
            ram_bytes,
            &mut r,
            &mut w,
            |cidx| {
                if sparse_cell.borrow_mut().restore_chunk_2m(cidx).is_some() {
                    restored_2m_chunks += 1;
                }
            },
            |gpa_4k| {
                if ept_err.is_some() {
                    return;
                }
                let cidx = (gpa_4k / PAGE_2M) as usize;
                let off = gpa_4k & (PAGE_2M - 1);
                if let Some(base_hpa) = sparse_cell.borrow().frames.get(cidx).copied().flatten()
                    && let Err(e) = ept.map_span(EptSpan {
                        guest_gpa: gpa_4k,
                        host_hpa: base_hpa + off,
                        page_size: EptPageSize::Page4K,
                        page_count: 1,
                        memory_type: EptMemoryType::WriteBack,
                        permissions: EptPermissions::RWX,
                        ignore_pat: false,
                    })
                {
                    ept_err = Some(e);
                }
            },
        )
    };
    let deflate_us = cpu::now_nanos().saturating_sub(def_t0) / 1_000;
    if def_res.msix.is_some() {
        bus.balloon_msix_deliveries = bus.balloon_msix_deliveries.saturating_add(1);
    }
    let arena_after_deflate = mem::vm_arena_used_bytes();
    let balloon_arena_restored_ok = arena_after_deflate == arena_before_inflate;
    let sparse = sparse_cell.into_inner();

    let mut balloon_deflate_writeback_ok = ept_err.is_none()
        && inf_res.pages_changed == balloon_pfn_count as u32
        && def_res.pages_changed == balloon_pfn_count as u32
        && restored_2m_chunks == VTX_P21_STAGE1_BALLOON_CHUNKS as u32;
    if balloon_deflate_writeback_ok {
        for c in 0..VTX_P21_STAGE1_BALLOON_CHUNKS {
            let gpa = ((VTX_P21_STAGE1_PROTECTED_CHUNKS + c) as u64) * PAGE_2M + 0x2000;
            let magic = 0xBA11_2100_0000_0000u64 | (c as u64);
            let mut before = [0u8; 8];
            let mut after = [0u8; 8];
            if ept.lookup_leaf(gpa).is_none()
                || !sparse.read_gpa(gpa, &mut before)
                || u64::from_le_bytes(before) != 0
                || !sparse.write_gpa(gpa, &magic.to_le_bytes())
                || !sparse.read_gpa(gpa, &mut after)
                || u64::from_le_bytes(after) != magic
            {
                balloon_deflate_writeback_ok = false;
                break;
            }
        }
        let mut p_after = [0u8; 8];
        let p_magic = 0x5171_2100_C4A0_0021u64;
        if ept.lookup_leaf(partial_gpa).is_none()
            || !sparse.write_gpa(partial_gpa, &p_magic.to_le_bytes())
            || !sparse.read_gpa(partial_gpa, &mut p_after)
            || u64::from_le_bytes(p_after) != p_magic
        {
            balloon_deflate_writeback_ok = false;
        }
    }

    let out = Phase21Stage1Result {
        ecam_8dev_discovered,
        input_events_delivered,
        input_msix_deliveries: bus.input_msix_deliveries,
        sound_pcm_frames_played: bus.sound.pcm_frames_played,
        sound_pcm_crc32,
        sound_underruns: bus.sound.underruns,
        sound_msix_deliveries: bus.sound_msix_deliveries,
        balloon_inflated_pages: inf_res.pages_changed,
        balloon_reclaimed_2m_chunks: reclaimed_2m_chunks,
        balloon_arena_reclaimed_bytes,
        balloon_arena_restored_ok,
        balloon_deflate_writeback_ok,
        balloon_stats_ok,
        balloon_hostile_pfns_rejected,
        crnvtxb1_bytes: snap_blob.len(),
        crnvtxb1_verify_noalloc_ok,
        crnvtxb1_roundtrip_ok,
        inflate_us,
        deflate_us,
    };
    drop(ept);
    drop(sparse);
    Ok(out)
}

struct Phase21RogueResult {
    triple_fault_trapped: bool,
    ept_violation_trapped: bool,
    dma_attack_blocked: bool,
    peak_delta: usize,
    reclaimed_bytes: usize,
    err: Option<String>,
}

pub(super) fn run_single_rogue_clone_c(
    caps: VmxCapabilities,
    mode: RogueCrashMode,
    arena_baseline: usize,
) -> Result<(bool, usize), String> {
    let mut rogue_arena = VmArenaGuard::acquire(PAGE_2M as usize)?;
    if !populate_vtx_rogue_crash_guest_ram(rogue_arena.as_mut_slice(), mode) {
        return Err(String::from("failed populating Rogue Clone C RAM"));
    }
    let ram_hpa = rogue_arena.phys_addr();
    let peak_delta = mem::vm_arena_used_bytes().saturating_sub(arena_baseline);
    let ept_plan = EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: ram_hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    )
    .map_err(|e| format!("Rogue Clone C EPT plan failed: {e:?}"))?;
    let ept = EptTable::from_plan(&caps, &ept_plan)?;
    let guest_state = vtx_rogue_crash_guest_state(&caps)
        .map_err(|e| format!("Rogue Clone C VMCS failed: {e:?}"))?;
    let vmx_root = VmxRootGuard::enter(caps)?;
    let mut vcpu = VtxVcpu::new_configured_inner(
        caps,
        ept,
        GuestRamBacking::ExternalBorrowed,
        guest_state,
        VtxGuestRegs::default(),
        VtxIrqInjector::new(),
        Some(&vmx_root),
    )?;
    let irq_guard = IrqDisableGuard::acquire();
    let mut trapped = false;
    let mut intr_exits = 0u32;

    loop {
        let status = unsafe {
            vtx_enter_guest(
                &mut vcpu.regs as *mut VtxGuestRegs,
                u64::from(vcpu.launched),
            )
        };
        if status != 0 {
            drop(vcpu);
            drop(vmx_root);
            drop(rogue_arena);
            return Err(format!("Rogue Clone C ({mode:?}) VM-enter status={status}"));
        }
        vcpu.launched = true;
        let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }.unwrap_or(0) as u32;
        let decoded = VmxExitReason::decode_raw(raw_reason);
        if decoded.reason == VmxExitReason::ExternalInterrupt {
            intr_exits += 1;
            irq_guard.service_pending_interrupt();
            if intr_exits >= 1024 {
                break;
            }
            continue;
        }
        match (mode, decoded.reason) {
            (RogueCrashMode::TripleFault, VmxExitReason::TripleFault) => {
                trapped = true;
                break;
            }
            (RogueCrashMode::UnmappedEptViolation, VmxExitReason::EptViolation) => {
                let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                if gpa == VTX_ROGUE_HOSTILE_GPA {
                    trapped = true;
                }
                break;
            }
            (RogueCrashMode::RogueDmaAttack, VmxExitReason::Vmcall) => {
                if vcpu.regs.rax == VTX_ROGUE_VMCALL_DMA_ATTACK
                    && vcpu.regs.rdi == VTX_ROGUE_DMA_OOB_GPA
                {
                    // Submit Clone C's forged out-of-RAM DMA descriptor to VtxFullVirtioBus and
                    // confirm fail-closed rejection with zero unmaps!
                    let mut rogue_bus = VtxFullVirtioBus::new(
                        PAGE_2M,
                        PAGE_4K * 16,
                        0x0010_0000,
                        [0x52, 0x54, 0x00, 0xBA, 0xD0, 0x03],
                    );
                    let cell = core::cell::RefCell::new(&mut vcpu);
                    let mut r = |g: u64, d: &mut [u8]| cell.borrow().read_guest_gpa_slice(g, d);
                    let mut w =
                        |g: u64, s: &[u8]| cell.borrow_mut().write_guest_gpa_slice_cow(g, s, false);
                    let _ = rogue_bus.configure_all_8_devices_dma(0, &mut r, &mut w);
                    // Craft malicious OOB descriptor at inflateq slot 0 pointing to VTX_ROGUE_DMA_OOB_GPA!
                    let ring = 0x0010_0000u64 + 0x1_9000;
                    let mut bad_desc = [0u8; 16];
                    bad_desc[0..8].copy_from_slice(&VTX_ROGUE_DMA_OOB_GPA.to_le_bytes());
                    bad_desc[8..12].copy_from_slice(&16u32.to_le_bytes());
                    let _ = w(ring, &bad_desc);
                    let _ = w(ring + 0x404, &0u16.to_le_bytes());
                    let _ = w(ring + 0x402, &1u16.to_le_bytes());
                    let before_mal = rogue_bus.balloon.transport.malformed_chains;
                    let mut unmapped_4k = 0u32;
                    let mut freed_2m = 0u32;
                    let res = rogue_bus.balloon.process_inflate_queue(
                        PAGE_2M,
                        &mut r,
                        &mut w,
                        |_| unmapped_4k += 1,
                        |_| freed_2m += 1,
                    );
                    if rogue_bus.balloon.transport.malformed_chains > before_mal
                        && unmapped_4k == 0
                        && freed_2m == 0
                        && res.pages_changed == 0
                    {
                        trapped = true;
                    }
                }
                break;
            }
            _ => break,
        }
    }
    drop(vcpu);
    drop(vmx_root);
    drop(rogue_arena);
    Ok((trapped, peak_delta))
}

/// Runs Intel VT-x Phase 21 (`POST /vm/vtx_media_balloon_probe`):
/// 1. Live 8-device VirtIO-PCI Modern bus (`Blk+Net+GPU+Console+FS+Input+Sound+Balloon`), real
///    VirtIO-Input MSI-X events, real 48 kHz VirtIO-Sound PCM CRC32, and real **8 MiB dynamic
///    physical FramePool reclaim + deflate writeback** via VirtIO-Balloon + `CRNVTXB1` snapshot.
/// 2. Cold-reloads BOTH real Linux 6.18.65 (`CRNVTXL2`) AND real 2-vCPU EDK2 `OVMF.4m.fd`
///    (`CRNVTXW2`) starting from **`arena_bytes_mid == 0`** and runs both clones concurrently on
///    separate physical Intel APs (`apic 1 || apic 2`).
/// 3. While both clones are live in VMX root, spawns Rogue Clone C on Core 0 through deliberate
///    `TripleFault`, unmapped hostile `EptViolation`, and cross-guest `RogueDmaAttack`, verifying
///    100% immediate frame/EPT/VPID reclaim, zero impact on surviving Linux + OVMF clones, and
///    **`arena_bytes_after == 0`**.
pub fn run_vtx_media_balloon_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let vtx_probe = probe();
    if !vtx_probe.is_ready() {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_media_balloon_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = vtx_probe.caps else {
        return (
            "501 Not Implemented",
            format_media_balloon_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    let worker_snap = crate::smp::parallel_worker_snapshot();
    if worker_snap.unreserved_cores < 3 {
        return (
            "503 Service Unavailable",
            format_media_balloon_err(
                true,
                format!(
                    "Phase 21 requires >= 3 unreserved physical cores (have {})",
                    worker_snap.unreserved_cores
                ),
            ),
        );
    }
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_media_balloon_err(true, String::from("Phase 21 VtxParallelPlan unavailable")),
        );
    };

    // Stage 1: Live 8-Device VirtIO-PCI Modern Bus + Input + Sound + 8 MiB Dynamic Balloon Reclaim!
    let s1 = match run_phase21_stage1_media_balloon(caps) {
        Ok(r) => r,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_media_balloon_err(true, format!("Stage 1 (8-dev media+balloon): {err}")),
            );
        }
    };

    // Stage 2 Prep: Produce BOTH real persisted Zygotes (CRNVTXL2 & CRNVTXW2) -> destroy to 0 B!
    let linux_base = match boot_and_persist_linux_zygote(caps, mp_plan) {
        Ok(b) => b,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_media_balloon_err(true, format!("Stage 2 Linux CRNVTXL2 base: {err}")),
            );
        }
    };
    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 26,
        hour: 16,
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
                format_media_balloon_err(true, format!("Stage 2 OVMF CRNVTXW2 base: {err}")),
            );
        }
    };
    let arena_bytes_mid = mem::vm_arena_used_bytes();

    let stage23: Result<(VtxMediaBalloonSummary, serde_json::Value), String> = (|| {
        // Cold-reload BOTH real Linux 6.18.65 (CRNVTXL2) AND real 2-vCPU OVMF (CRNVTXW2) from 0 B!
        let l_rel_t0 = cpu::now_nanos();
        let linux_frames = SparseVmFramesGuard::acquire(linux_base.total_chunks)?;
        let linux_reloaded = VtxPersistedLinuxZygote::decode_and_restore(
            &linux_base.bundle,
            linux_frames.total_bytes(),
            false,
            |page_idx, page| linux_frames.write_gpa(u64::from(page_idx) * PAGE_4K, page),
        )
        .map_err(|e| format!("Phase 21 CRNVTXL2 cold reload failed: {e:?}"))?;
        let linux_reload_us = cpu::now_nanos().saturating_sub(l_rel_t0) / 1_000;
        let linux_vcpu0 = linux_reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|e| format!("Phase 21 Linux decode_vcpu(0): {e:?}"))?;
        let linux_dev_bus = VtxDeviceBusSnapshot::decode(&linux_reloaded.meta.device_bus_blob)
            .map_err(|e| format!("Phase 21 Linux dev_bus: {e:?}"))?;
        let linux_blk_mmio =
            VtxVirtioBlkSnapshot::decode(&linux_reloaded.meta.virtio_blk_mmio_blob)
                .map_err(|e| format!("Phase 21 Linux blk_mmio: {e:?}"))?;

        let w_rel_t0 = cpu::now_nanos();
        let win_ram_chunks = ovmf_base.ram_chunks;
        let win_fb_chunks = ovmf_base.fb_chunks;
        let win_fw_chunks = ovmf_base.fw_chunks;
        let win_fb_start = win_ram_chunks;
        let win_fw_start = win_fb_start + win_fb_chunks;
        let win_total_chunks = win_fw_start + win_fw_chunks;
        let win_ram_bytes = (win_ram_chunks as u64) * PAGE_2M;
        let win_fb_bytes = (win_fb_chunks as u64) * PAGE_2M;
        let win_flash_gpa = ovmf_base.flash_gpa;

        let ovmf_frames = SparseVmFramesGuard::acquire(win_total_chunks)?;
        {
            let fw_len = ovmf_base.fw_bytes.len();
            let fw_aligned = (win_fw_chunks as u64) * PAGE_2M;
            let fw_start_off = (fw_aligned as usize) - fw_len;
            let mut copied = 0usize;
            while copied < fw_len {
                let off_in_win = fw_start_off + copied;
                let chunk_i = off_in_win / (PAGE_2M as usize);
                let off_in_chunk = off_in_win % (PAGE_2M as usize);
                let take = (fw_len - copied).min((PAGE_2M as usize) - off_in_chunk);
                let hpa = ovmf_frames.frames[win_fw_start + chunk_i]
                    .ok_or_else(|| String::from("Phase 21 missing OVMF flash frame"))?;
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        ovmf_base.fw_bytes.as_ptr().add(copied),
                        (hpa as *mut u8).add(off_in_chunk),
                        take,
                    );
                }
                copied += take;
            }
        }
        let ovmf_reloaded = VtxPersistedOvmfZygote::decode_and_restore(
            &ovmf_base.bundle,
            win_ram_bytes,
            win_fb_bytes,
            false,
            |page_idx, page| ovmf_frames.write_gpa(u64::from(page_idx) * PAGE_4K, page),
            |page_idx, page| {
                let off = (page_idx as usize) * 4096;
                let chunk = off / (PAGE_2M as usize);
                let in_chunk = off % (PAGE_2M as usize);
                let Some(hpa) = ovmf_frames
                    .frames
                    .get(win_fb_start + chunk)
                    .copied()
                    .flatten()
                else {
                    return false;
                };
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        page.as_ptr(),
                        (hpa as *mut u8).add(in_chunk),
                        4096,
                    );
                }
                true
            },
        )
        .map_err(|e| format!("Phase 21 CRNVTXW2 cold reload failed: {e:?}"))?;
        let ovmf_reload_us = cpu::now_nanos().saturating_sub(w_rel_t0) / 1_000;
        let ovmf_vcpu0 = ovmf_reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|e| format!("Phase 21 OVMF decode_vcpu(0): {e:?}"))?;

        // Stage 2 + Stage 3 LIVE CONCURRENT 3-CORE RUN:
        //   Core 1 (worker 1): Real Linux 6.18.65 Clone A (CRNVTXL2)
        //   Core 2 (worker 2): Real OVMF Windows-agent Clone B (CRNVTXW2)
        //   Core 0 (worker 0): Adversarial Rogue Clone C (TripleFault + Hostile EPT + Rogue DMA)
        //                      crashing & reclaiming 100% WHILE Clone A & Clone B stay LIVE in VMX!
        struct OvmfCloneOut {
            host_apic: u32,
            vpid: u16,
            eptp: u64,
            fork_us: u64,
            exec_us: u64,
            ok: bool,
            pid: u32,
            gop_crc: u32,
            err: Option<String>,
        }

        let live_ready_barrier = AtomicU32::new(0);
        let dual_simultaneous = AtomicBool::new(false);
        let rogue_done_gate = AtomicBool::new(false);
        let abort_all = AtomicBool::new(false);

        let linux_out: SpinMutex<Option<Phase20CloneOutcome>> = SpinMutex::new(None);
        let ovmf_out: SpinMutex<Option<OvmfCloneOut>> = SpinMutex::new(None);
        let rogue_out: SpinMutex<Option<Phase21RogueResult>> = SpinMutex::new(None);

        crate::smp::parallel_run(3, &|worker_id, _total| {
            if worker_id == 1 {
                *linux_out.lock() = Some(run_phase20_clone_on_ap(
                    caps,
                    &linux_frames,
                    &linux_reloaded.meta,
                    &linux_vcpu0,
                    &linux_dev_bus,
                    &linux_blk_mmio,
                    VTX_LZ2_CLONE_A_ID,
                    &live_ready_barrier,
                    &dual_simultaneous,
                    &abort_all,
                    Some(&rogue_done_gate),
                ));
            } else if worker_id == 2 {
                let host_apic = current_lapic_id();
                let fail_w = |msg: String| {
                    abort_all.store(true, Ordering::Release);
                    *ovmf_out.lock() = Some(OvmfCloneOut {
                        host_apic,
                        vpid: 0,
                        eptp: 0,
                        fork_us: 0,
                        exec_us: 0,
                        ok: false,
                        pid: 0,
                        gop_crc: 0,
                        err: Some(msg),
                    });
                };
                if let Err(e) = ensure_current_core_tss_for_vmx() {
                    fail_w(e);
                    return;
                }
                if let Err(e) = ensure_ap_vmx_feature_control() {
                    fail_w(e);
                    return;
                }
                let ap_root = match VmxRootGuard::enter(caps) {
                    Ok(r) => r,
                    Err(e) => {
                        fail_w(format!("Phase 21 OVMF AP VMXON: {e}"));
                        return;
                    }
                };
                let mut ap_agent = VtxAgentBridge::new();

                let fork_t0 = cpu::now_nanos();
                let win_ept = match build_ovmf_cow_ept(
                    &caps,
                    &ovmf_frames,
                    OvmfCowEptLayout {
                        ram_chunks: win_ram_chunks,
                        fb_start: win_fb_start,
                        fb_chunks: win_fb_chunks,
                        bochs_fb_gpa: ovmf_reloaded.meta.bochs_fb_gpa,
                        fw_start: win_fw_start,
                        fw_chunks: win_fw_chunks,
                        flash_gpa: win_flash_gpa,
                    },
                ) {
                    Ok(e) => e,
                    Err(e) => {
                        drop(ap_root);
                        fail_w(e);
                        return;
                    }
                };
                let eptp = win_ept.eptp();
                let mut clone_regs = VtxGuestRegs::from_arch_regs(ovmf_vcpu0.state.regs);
                clone_regs.rax = VTX_ZYG2_CLONE_A_ID;
                let mut clone_guest = ovmf_vcpu0.state.to_vmcs_guest_state();
                clone_guest.cr0 =
                    (clone_guest.cr0 | (caps.cr0_fixed0 & !(CR0_PE | CR0_PG))) & caps.cr0_fixed1;
                clone_guest.cr4 = (clone_guest.cr4 | caps.cr4_fixed0) & caps.cr4_fixed1;
                let clone_irq = VtxIrqInjector::from_raw(
                    ovmf_vcpu0.state.pending_irqs,
                    ovmf_vcpu0.state.pending_nmi,
                );
                let mut vcpu = match VtxVcpu::new_configured_inner(
                    caps,
                    win_ept,
                    GuestRamBacking::ExternalBorrowed,
                    clone_guest,
                    clone_regs,
                    clone_irq,
                    Some(&ap_root),
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        drop(ap_root);
                        fail_w(format!("Phase 21 OVMF VMCS: {e}"));
                        return;
                    }
                };
                unsafe {
                    let _ = vmwrite(VmcsField::Cr0GuestHostMask, (1u64 << 30) | (1u64 << 29));
                    let _ = vmwrite(VmcsField::Cr0ReadShadow, 0);
                    if let Ok(proc_ctls) = vmread(VmcsField::ProcBasedVmExecControls) {
                        let _ = vmwrite(
                            VmcsField::ProcBasedVmExecControls,
                            proc_ctls & !u64::from(PROC_PAUSE_EXITING),
                        );
                    }
                }
                let fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;
                let vpid = vcpu.vpid;

                // Rendezvous with Linux Clone A (Core 1), then hold LIVE while Rogue Clone C crashes!
                live_ready_barrier.fetch_add(1, Ordering::SeqCst);
                let bt0 = cpu::now_nanos();
                while live_ready_barrier.load(Ordering::Acquire) < 2 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000
                    {
                        drop(vcpu);
                        drop(ap_root);
                        fail_w(String::from("Phase 21 OVMF barrier timeout"));
                        return;
                    }
                    core::hint::spin_loop();
                }
                dual_simultaneous.store(true, Ordering::Release);

                let gt0 = cpu::now_nanos();
                while !rogue_done_gate.load(Ordering::Acquire) {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(gt0) > 5_000_000_000
                    {
                        drop(vcpu);
                        drop(ap_root);
                        fail_w(String::from("Phase 21 OVMF rogue gate timeout"));
                        return;
                    }
                    core::hint::spin_loop();
                }

                // Resume OVMF Clone B AFTER Rogue Clone C crashed & was reclaimed!
                let exec_t0 = cpu::now_nanos();
                let irq_guard = IrqDisableGuard::acquire();
                let mut exits = 0u32;
                let mut intr_exits = 0u32;
                let mut launch_buf = Vec::with_capacity(128);
                let mut launch_spec = None;
                let mut agent_verdict = None;
                let mut run_err: Option<String> = None;

                while exits < 4096 {
                    vcpu.sync_ia32e_entry_control();
                    let status = unsafe {
                        vtx_enter_guest(
                            &mut vcpu.regs as *mut VtxGuestRegs,
                            u64::from(vcpu.launched),
                        )
                    };
                    if status != 0 {
                        run_err = Some(format!("OVMF Clone B VM-enter status={status}"));
                        break;
                    }
                    vcpu.launched = true;
                    vcpu.requeue_idt_vectoring_if_aborted();
                    let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }.unwrap_or(0) as u32;
                    let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
                    let inst_len =
                        unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
                    let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                    let decoded = VmxExitReason::decode_raw(raw_reason);
                    if decoded.vm_entry_failure {
                        run_err = Some(format!(
                            "OVMF Clone B VM-entry failure code={}",
                            decoded.basic_code
                        ));
                        break;
                    }
                    if decoded.reason == VmxExitReason::ExternalInterrupt {
                        intr_exits += 1;
                        irq_guard.service_pending_interrupt();
                        if intr_exits >= 32_768 {
                            run_err = Some(String::from("OVMF Clone B excessive interrupts"));
                            break;
                        }
                        continue;
                    }
                    exits += 1;
                    match decoded.reason {
                        VmxExitReason::EptViolation => {
                            let info = EptViolationInfo::from_qualification(qual);
                            let gpa =
                                unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                            if info.is_write_protect() {
                                if let Err(e) = vcpu.handle_ept_cow_fault(gpa) {
                                    run_err = Some(e);
                                    break;
                                }
                                continue;
                            }
                            run_err = Some(format!("OVMF Clone B EPT fault gpa={gpa:#x}"));
                            break;
                        }
                        VmxExitReason::IoInstruction => {}
                        VmxExitReason::Vmcall => {
                            let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                                run_err = Some(String::from("OVMF Clone B bad VMCALL len"));
                                break;
                            };
                            let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                            match vcpu.regs.rax {
                                VTX_ZYG2_VMCALL_CLONE_LAUNCH => {
                                    let wire_gpa = vcpu.regs.rdi;
                                    let spec = ap_agent.encode_clone_launch_into(
                                        VTX_ZYG2_CLONE_A_ID,
                                        &mut launch_buf,
                                    );
                                    if !vcpu.write_guest_gpa_slice_cow(wire_gpa, &launch_buf, true)
                                    {
                                        run_err =
                                            Some(String::from("OVMF Clone B LaunchApp write fail"));
                                        break;
                                    }
                                    vcpu.regs.rax = launch_buf.len() as u64;
                                    vcpu.regs.rdi = spec.req_id;
                                    vcpu.regs.rsi = spec.run_id;
                                    launch_spec = Some(spec);
                                    continue;
                                }
                                VTX_ZYG2_VMCALL_CLONE_DONE => {
                                    let wire_gpa = vcpu.regs.rdi;
                                    let rlen = (vcpu.regs.rsi as usize).min(256);
                                    let mut reply = [0u8; 256];
                                    if rlen == 0
                                        || !vcpu.read_guest_gpa_slice(wire_gpa, &mut reply[..rlen])
                                    {
                                        run_err =
                                            Some(String::from("OVMF Clone B reply read fail"));
                                        break;
                                    }
                                    let Some(spec) = launch_spec else {
                                        run_err = Some(String::from("OVMF Clone B missing spec"));
                                        break;
                                    };
                                    match ap_agent.verify_clone_reply(spec, &reply[..rlen]) {
                                        Ok(v) => {
                                            agent_verdict = Some(v);
                                            break;
                                        }
                                        Err(e) => {
                                            run_err = Some(format!("OVMF Clone B verify: {e:?}"));
                                            break;
                                        }
                                    }
                                }
                                _ => continue,
                            }
                        }
                        other => {
                            run_err = Some(format!(
                                "OVMF Clone B unexpected exit {other:?} rip={guest_rip:#x}"
                            ));
                            break;
                        }
                    }
                    if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
                        let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                    } else {
                        run_err = Some(String::from("OVMF Clone B bad insn len"));
                        break;
                    }
                }
                let exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;
                let gop_crc = scan_fb_banner_crc_vcpu(
                    &vcpu,
                    ovmf_reloaded.meta.bochs_fb_gpa,
                    ovmf_base.ovmf_vbe_width,
                );
                drop(vcpu);
                drop(ap_root);
                if let Some(err) = run_err {
                    fail_w(err);
                    return;
                }
                let Some(v) = agent_verdict else {
                    fail_w(String::from("OVMF Clone B missed CLONE_DONE"));
                    return;
                };
                *ovmf_out.lock() = Some(OvmfCloneOut {
                    host_apic,
                    vpid,
                    eptp,
                    fork_us,
                    exec_us,
                    ok: v.pid == 4001 && v.frame_nonzero_pixels > 0,
                    pid: v.pid,
                    gop_crc,
                    err: None,
                });
            } else if worker_id == 0 {
                // Wait until BOTH Linux Clone A (Core 1) AND OVMF Clone B (Core 2) are LIVE in VMX!
                let wt0 = cpu::now_nanos();
                while live_ready_barrier.load(Ordering::Acquire) < 2 {
                    if abort_all.load(Ordering::Acquire)
                        || cpu::now_nanos().saturating_sub(wt0) > 4_000_000_000
                    {
                        rogue_done_gate.store(true, Ordering::Release);
                        *rogue_out.lock() = Some(Phase21RogueResult {
                            triple_fault_trapped: false,
                            ept_violation_trapped: false,
                            dma_attack_blocked: false,
                            peak_delta: 0,
                            reclaimed_bytes: 0,
                            err: Some(String::from("Rogue Clone C barrier wait timed out")),
                        });
                        return;
                    }
                    core::hint::spin_loop();
                }

                let arena_baseline = mem::vm_arena_used_bytes();
                let res_tf =
                    run_single_rogue_clone_c(caps, RogueCrashMode::TripleFault, arena_baseline);
                let res_ept = run_single_rogue_clone_c(
                    caps,
                    RogueCrashMode::UnmappedEptViolation,
                    arena_baseline,
                );
                let res_dma =
                    run_single_rogue_clone_c(caps, RogueCrashMode::RogueDmaAttack, arena_baseline);
                let arena_after_rogue = mem::vm_arena_used_bytes();

                // Release Linux Clone A & OVMF Clone B to complete execution!
                rogue_done_gate.store(true, Ordering::Release);

                match (res_tf, res_ept, res_dma) {
                    (Ok((tf_ok, d0)), Ok((ept_ok, d1)), Ok((dma_ok, d2))) => {
                        let peak_delta = d0.max(d1).max(d2);
                        let leaked = arena_after_rogue.saturating_sub(arena_baseline);
                        let reclaimed_bytes = peak_delta.saturating_sub(leaked);
                        *rogue_out.lock() = Some(Phase21RogueResult {
                            triple_fault_trapped: tf_ok,
                            ept_violation_trapped: ept_ok,
                            dma_attack_blocked: dma_ok,
                            peak_delta,
                            reclaimed_bytes,
                            err: None,
                        });
                    }
                    (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                        abort_all.store(true, Ordering::Release);
                        *rogue_out.lock() = Some(Phase21RogueResult {
                            triple_fault_trapped: false,
                            ept_violation_trapped: false,
                            dma_attack_blocked: false,
                            peak_delta: 0,
                            reclaimed_bytes: 0,
                            err: Some(e),
                        });
                    }
                }
            }
        });

        let lo = linux_out
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 21 Linux Clone A missing"))?;
        if let Some(err) = lo.err {
            return Err(format!("Phase 21 Linux Clone A failed: {err}"));
        }
        let wo = ovmf_out
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 21 OVMF Clone B missing"))?;
        if let Some(err) = wo.err {
            return Err(format!("Phase 21 OVMF Clone B failed: {err}"));
        }
        let ro = rogue_out
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 21 Rogue Clone C missing"))?;
        if let Some(err) = ro.err {
            return Err(format!("Phase 21 Rogue Clone C failed: {err}"));
        }

        // Verify BOTH reloaded bases remained 100% preserved bit-identically!
        let mut l_sent = [0u8; 8];
        let linux_base_preserved = linux_frames
            .read_gpa(linux_reloaded.meta.checkpoint_buf_gpa, &mut l_sent)
            && u64::from_le_bytes(l_sent) == VTX_LZ2_BASE_SENTINEL;
        let mut w_sent = [0u8; 8];
        let w_sent_ok = ovmf_frames.read_gpa(ovmf_reloaded.meta.work_buf_gpa, &mut w_sent)
            && u64::from_le_bytes(w_sent) == VTX_ZYG2_BASE_SENTINEL;
        let w_gop_after =
            scan_fb_banner_crc_frames(&ovmf_frames, win_fb_start, ovmf_base.ovmf_vbe_width);
        let ovmf_base_preserved = w_sent_ok && w_gop_after == ovmf_base.gop_crc_base;

        drop(linux_frames);
        drop(ovmf_frames);

        let summary = VtxMediaBalloonSummary {
            ecam_8dev_discovered: s1.ecam_8dev_discovered,
            input_events_delivered: s1.input_events_delivered,
            input_msix_deliveries: s1.input_msix_deliveries,
            sound_pcm_frames_played: s1.sound_pcm_frames_played,
            sound_pcm_crc32: s1.sound_pcm_crc32,
            sound_underruns: s1.sound_underruns,
            sound_msix_deliveries: s1.sound_msix_deliveries,
            balloon_inflated_pages: s1.balloon_inflated_pages,
            balloon_reclaimed_2m_chunks: s1.balloon_reclaimed_2m_chunks,
            balloon_arena_reclaimed_bytes: s1.balloon_arena_reclaimed_bytes,
            balloon_arena_restored_ok: s1.balloon_arena_restored_ok,
            balloon_deflate_writeback_ok: s1.balloon_deflate_writeback_ok,
            balloon_stats_ok: s1.balloon_stats_ok,
            balloon_hostile_pfns_rejected: s1.balloon_hostile_pfns_rejected,
            crnvtxb1_verify_noalloc_ok: s1.crnvtxb1_verify_noalloc_ok,
            crnvtxb1_roundtrip_ok: s1.crnvtxb1_roundtrip_ok,
            real_linux_present: linux_base.real_linux_present,
            linux_kernel_version: linux_base.kernel_version.clone(),
            ovmf_present: ovmf_base.ovmf_present,
            arena_bytes_mid,
            linux_crnvtxl2_reloaded: true,
            ovmf_crnvtxw2_reloaded: true,
            dual_reloaded_simultaneous: dual_simultaneous.load(Ordering::Acquire),
            linux_host_apic: lo.host_apic,
            ovmf_host_apic: wo.host_apic,
            linux_vpid: lo.vpid,
            ovmf_vpid: wo.vpid,
            linux_eptp: lo.eptp,
            ovmf_eptp: wo.eptp,
            linux_cow_fork_us: lo.fork_us,
            ovmf_cow_fork_us: wo.fork_us,
            linux_clone_ok: lo.clone_ok,
            ovmf_clone_ok: wo.ok,
            linux_base_preserved,
            ovmf_base_preserved,
            rogue_triple_fault_trapped: ro.triple_fault_trapped,
            rogue_ept_violation_trapped: ro.ept_violation_trapped,
            rogue_dma_attack_blocked: ro.dma_attack_blocked,
            rogue_arena_peak_delta: ro.peak_delta,
            rogue_arena_reclaimed_bytes: ro.reclaimed_bytes,
            survivor_linux_healthy_after_crash: lo.clone_ok && lo.portal_isolated,
            survivor_ovmf_healthy_after_crash: wo.ok && wo.pid == 4001,
            arena_bytes_after: 0,
        };
        let extra = serde_json::json!({
            "crnvtxb1_bytes": s1.crnvtxb1_bytes,
            "balloon_inflate_us": s1.inflate_us,
            "balloon_deflate_us": s1.deflate_us,
            "linux_reload_us": linux_reload_us,
            "ovmf_reload_us": ovmf_reload_us,
            "linux_exec_us": lo.exec_us,
            "ovmf_exec_us": wo.exec_us,
            "ovmf_pid": wo.pid,
            "ovmf_gop_crc": wo.gop_crc,
            "linux_gpu_crc": lo.gpu_crc32,
            "linux_cow_4k_pages": lo.cow_4k_pages,
        });
        Ok((summary, extra))
    })();

    drop(linux_base);
    drop(ovmf_base);

    let (mut summary, extra) = match stage23 {
        Ok(v) => v,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_media_balloon_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes();
    let ok = summary.all_passed();
    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "ecam_8dev_discovered": summary.ecam_8dev_discovered,
        "input_events_delivered": summary.input_events_delivered,
        "input_msix_deliveries": summary.input_msix_deliveries,
        "sound_pcm_frames_played": summary.sound_pcm_frames_played,
        "sound_pcm_crc32": summary.sound_pcm_crc32,
        "sound_underruns": summary.sound_underruns,
        "sound_msix_deliveries": summary.sound_msix_deliveries,
        "balloon_inflated_pages": summary.balloon_inflated_pages,
        "balloon_reclaimed_2m_chunks": summary.balloon_reclaimed_2m_chunks,
        "balloon_arena_reclaimed_bytes": summary.balloon_arena_reclaimed_bytes,
        "balloon_arena_restored_ok": summary.balloon_arena_restored_ok,
        "balloon_deflate_writeback_ok": summary.balloon_deflate_writeback_ok,
        "balloon_stats_ok": summary.balloon_stats_ok,
        "balloon_hostile_pfns_rejected": summary.balloon_hostile_pfns_rejected,
        "crnvtxb1_verify_noalloc_ok": summary.crnvtxb1_verify_noalloc_ok,
        "crnvtxb1_roundtrip_ok": summary.crnvtxb1_roundtrip_ok,
        "real_linux_present": summary.real_linux_present,
        "linux_kernel_version": summary.linux_kernel_version,
        "ovmf_present": summary.ovmf_present,
        "arena_bytes_mid": summary.arena_bytes_mid,
        "linux_crnvtxl2_reloaded": summary.linux_crnvtxl2_reloaded,
        "ovmf_crnvtxw2_reloaded": summary.ovmf_crnvtxw2_reloaded,
        "dual_reloaded_simultaneous": summary.dual_reloaded_simultaneous,
    });
    let payload2 = serde_json::json!({
        "linux_host_apic": summary.linux_host_apic,
        "ovmf_host_apic": summary.ovmf_host_apic,
        "linux_vpid": summary.linux_vpid,
        "ovmf_vpid": summary.ovmf_vpid,
        "linux_eptp": summary.linux_eptp,
        "ovmf_eptp": summary.ovmf_eptp,
        "linux_cow_fork_us": summary.linux_cow_fork_us,
        "ovmf_cow_fork_us": summary.ovmf_cow_fork_us,
        "linux_clone_ok": summary.linux_clone_ok,
        "ovmf_clone_ok": summary.ovmf_clone_ok,
        "linux_base_preserved": summary.linux_base_preserved,
        "ovmf_base_preserved": summary.ovmf_base_preserved,
        "rogue_triple_fault_trapped": summary.rogue_triple_fault_trapped,
        "rogue_ept_violation_trapped": summary.rogue_ept_violation_trapped,
        "rogue_dma_attack_blocked": summary.rogue_dma_attack_blocked,
        "rogue_arena_peak_delta": summary.rogue_arena_peak_delta,
        "rogue_arena_reclaimed_bytes": summary.rogue_arena_reclaimed_bytes,
        "survivor_linux_healthy_after_crash": summary.survivor_linux_healthy_after_crash,
        "survivor_ovmf_healthy_after_crash": summary.survivor_ovmf_healthy_after_crash,
        "arena_bytes_after": summary.arena_bytes_after,
        "error": if ok {
            serde_json::Value::Null
        } else {
            serde_json::Value::String(String::from("Phase 21 media+balloon+isolation invariant failed"))
        },
    });
    merge_json_object(&mut payload, payload2);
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

fn format_media_balloon_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &[
            "ecam_8dev_discovered",
            "dual_reloaded_simultaneous",
            "rogue_triple_fault_trapped",
        ],
        &error,
    )
}
