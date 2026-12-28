use crate::cpu;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vtx_devices::{VtxDeviceBus, VtxDeviceBusSnapshot};
use cranos_runtime::vtx_ept::{
    CR0_PE, CR0_PG, EptMemoryType, EptPermissions, EptPlan, EptRangeRequest, EptViolationInfo,
    IoExitInfo, MsrExitInfo, VmcallArgs, VmcsField, VmxCapabilities, VmxExitReason,
    advance_guest_rip,
};
use cranos_runtime::vtx_linux_zygote::{
    PORTAL_STATUS_EACCES, PORTAL_STATUS_OK, VTX_LZ2_CLONE_A_BANNER, VTX_LZ2_CLONE_A_BLK_MAGIC,
    VTX_LZ2_CLONE_A_GPU_COLOR, VTX_LZ2_CLONE_A_ID, VTX_LZ2_CLONE_A_NET_TAG,
    VTX_LZ2_CLONE_A_TOKEN_DATA, VTX_LZ2_CLONE_B_BANNER, VTX_LZ2_CLONE_B_BLK_MAGIC,
    VTX_LZ2_CLONE_B_GPU_COLOR, VTX_LZ2_CLONE_B_NET_TAG, VTX_LZ2_CLONE_B_TOKEN_DATA,
    VTX_LZ2_CLONE_BLK_LBA, VTX_LZ2_VMCALL_CLONE_DONE, VTX_LZ2_VMCALL_CLONE_IO,
    VTX_LZ2_VMCALL_CONSOLE_TX, VTX_LZ2_VMCALL_PORTAL_OP, VTX_PORTAL_MAX_PATH, VtxLinuxVirtioBus,
    VtxLinuxZygoteMeta, expected_lz2_mutated_sentinel,
};
use cranos_runtime::vtx_mmio::{
    VtxGuestSnapshot, VtxIrqInjector, apply_mmio_load, decode_mmio_insn, extract_mmio_store,
};
use cranos_runtime::vtx_smp_huge::{VTX_LAPIC_MMIO_BASE, VtxVirtualLapic};
use cranos_runtime::vtx_virtio::{
    VTX_VIRTIO_GSI, VtxVirtioBlk, VtxVirtioBlkSnapshot, build_vtx_virtio_probe_disk,
};

use super::super::ept::{EptTable, GuestRamBacking, SparseVmFramesGuard};
use super::super::smp_vm::filter_linux_cpuid_smp;
use super::super::vcpu::VtxVcpu;
use super::super::vmx_ops::{
    GuestSyscallMsrGuard, IrqDisableGuard, ShadowMsrMap, VTX_HLT_TIMER_WAIT_CAP_NS,
    VTX_LINUX_VIRTIO_MMIO_GPA, VmxRootGuard, VtxGuestRegs, current_lapic_id,
    ensure_ap_vmx_feature_control, ensure_current_core_tss_for_vmx, vmread, vmwrite,
    vtx_enter_guest,
};

use super::smp_vcpu::syscall_msrs_from_array;

pub(in crate::vtx) struct Phase20CloneOutcome {
    pub(in crate::vtx) host_apic: u32,
    pub(in crate::vtx) vpid: u16,
    pub(in crate::vtx) eptp: u64,
    pub(in crate::vtx) fork_us: u64,
    pub(in crate::vtx) exec_us: u64,
    pub(in crate::vtx) exits: u32,
    pub(in crate::vtx) cow_4k_pages: usize,
    pub(in crate::vtx) lazy_splits: usize,
    pub(in crate::vtx) clone_ok: bool,
    pub(in crate::vtx) console_out: String,
    pub(in crate::vtx) portal_isolated: bool,
    pub(in crate::vtx) blk_magic: u64,
    pub(in crate::vtx) net_echo_tag: u32,
    pub(in crate::vtx) gpu_crc32: u32,
    pub(in crate::vtx) err: Option<String>,
}

pub(in crate::vtx) fn build_sparse_linux_cow_ept(
    caps: &VmxCapabilities,
    reloaded_frames: &SparseVmFramesGuard,
) -> Result<EptTable, String> {
    let mut ranges = Vec::with_capacity(reloaded_frames.frames.len());
    for (idx, hpa_opt) in reloaded_frames.frames.iter().enumerate() {
        if let Some(hpa) = *hpa_opt {
            ranges.push(EptRangeRequest {
                guest_gpa: (idx as u64) * PAGE_2M,
                host_hpa: hpa,
                size: PAGE_2M,
                memory_type: EptMemoryType::WriteBack,
                permissions: EptPermissions::RX, // Read-only 2 MiB hugepages for lazy CoW split!
                ignore_pat: false,
            });
        }
    }
    let plan = EptPlan::from_ranges(&ranges, caps.ept_2m_pages, caps.ept_execute_only)
        .map_err(|e| format!("Phase 20 CoW EPT plan failed: {e:?}"))?;
    EptTable::from_plan(caps, &plan)
}

#[allow(clippy::too_many_arguments)]
pub(in crate::vtx) fn run_phase20_clone_on_ap(
    caps: VmxCapabilities,
    reloaded_frames: &SparseVmFramesGuard,
    meta: &VtxLinuxZygoteMeta,
    vcpu0_snap: &VtxGuestSnapshot,
    dev_bus_snap: &VtxDeviceBusSnapshot,
    blk_mmio_snap: &VtxVirtioBlkSnapshot,
    clone_id: u64,
    in_vmx_barrier: &AtomicU32,
    clones_simultaneous: &AtomicBool,
    abort: &AtomicBool,
    wait_after_barrier: Option<&AtomicBool>,
) -> Phase20CloneOutcome {
    let host_apic = current_lapic_id();
    let fail = |msg: String| {
        abort.store(true, Ordering::Release);
        Phase20CloneOutcome {
            host_apic,
            vpid: 0,
            eptp: 0,
            fork_us: 0,
            exec_us: 0,
            exits: 0,
            cow_4k_pages: 0,
            lazy_splits: 0,
            clone_ok: false,
            console_out: String::new(),
            portal_isolated: false,
            blk_magic: 0,
            net_echo_tag: 0,
            gpu_crc32: 0,
            err: Some(msg),
        }
    };
    if let Err(e) = ensure_current_core_tss_for_vmx() {
        return fail(e);
    }
    if let Err(e) = ensure_ap_vmx_feature_control() {
        return fail(e);
    }
    let ap_root = match VmxRootGuard::enter(caps) {
        Ok(r) => r,
        Err(e) => return fail(format!("Clone {clone_id} AP VMXON failed: {e}")),
    };

    let fork_t0 = cpu::now_nanos();
    let clone_ept = match build_sparse_linux_cow_ept(&caps, reloaded_frames) {
        Ok(e) => e,
        Err(e) => {
            drop(ap_root);
            return fail(e);
        }
    };
    let eptp = clone_ept.eptp();
    let mut clone_regs = VtxGuestRegs::from_arch_regs(vcpu0_snap.state.regs);
    clone_regs.rax = clone_id;
    let mut clone_guest = vcpu0_snap.state.to_vmcs_guest_state();
    clone_guest.cr0 = (clone_guest.cr0 | (caps.cr0_fixed0 & !(CR0_PE | CR0_PG))) & caps.cr0_fixed1;
    clone_guest.cr4 = (clone_guest.cr4 | caps.cr4_fixed0) & caps.cr4_fixed1;
    let clone_irq =
        VtxIrqInjector::from_raw(vcpu0_snap.state.pending_irqs, vcpu0_snap.state.pending_nmi);
    let mut vcpu = match VtxVcpu::new_configured_inner(
        caps,
        clone_ept,
        GuestRamBacking::ExternalBorrowed,
        clone_guest,
        clone_regs,
        clone_irq,
        Some(&ap_root),
    ) {
        Ok(v) => v,
        Err(e) => {
            drop(ap_root);
            return fail(format!("Clone {clone_id} VMCS setup failed: {e}"));
        }
    };
    if meta.real_linux
        && let Err(e) = vcpu.enable_linux_preemption_timer()
    {
        drop(vcpu);
        drop(ap_root);
        return fail(e);
    }
    let fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;
    let vpid = vcpu.vpid;

    // Atomic VMX rendezvous: BOTH clones run simultaneously on separate physical Intel APs!
    in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
    let bt0 = cpu::now_nanos();
    while in_vmx_barrier.load(Ordering::Acquire) < 2 {
        if abort.load(Ordering::Acquire) || cpu::now_nanos().saturating_sub(bt0) > 4_000_000_000 {
            drop(vcpu);
            drop(ap_root);
            return fail(format!("Clone {clone_id} simultaneous VMX barrier timeout"));
        }
        core::hint::spin_loop();
    }
    clones_simultaneous.store(true, Ordering::Release);
    if let Some(gate) = wait_after_barrier {
        let gt0 = cpu::now_nanos();
        while !gate.load(Ordering::Acquire) {
            if abort.load(Ordering::Acquire) || cpu::now_nanos().saturating_sub(gt0) > 5_000_000_000
            {
                drop(vcpu);
                drop(ap_root);
                return fail(format!("Clone {clone_id} post-barrier wait timed out"));
            }
            core::hint::spin_loop();
        }
    }

    let mut bus = VtxDeviceBus::new_with_apic_id(0, cpu::tsc_hz());
    if let Err(e) = bus.restore_snapshot(dev_bus_snap) {
        drop(vcpu);
        drop(ap_root);
        return fail(format!("Clone {clone_id} device bus restore: {e:?}"));
    }
    bus.restore_pic_uart_extended_state(meta.pic_uart_ext);
    let mut blk_mmio = VtxVirtioBlk::new(
        VTX_LINUX_VIRTIO_MMIO_GPA,
        VTX_VIRTIO_GSI,
        build_vtx_virtio_probe_disk(),
    );
    if let Err(e) = blk_mmio.restore_snapshot(blk_mmio_snap) {
        drop(vcpu);
        drop(ap_root);
        return fail(format!("Clone {clone_id} blk_mmio restore: {e:?}"));
    }
    let mut vmod = match VtxLinuxVirtioBus::decode_snapshot(&meta.virtio_modern_blob) {
        Ok(m) => m,
        Err(e) => {
            drop(vcpu);
            drop(ap_root);
            return fail(format!("Clone {clone_id} CRNVTXM2 decode: {e:?}"));
        }
    };
    vmod.console.clear_tx_buffer();
    vmod.portal.apply_clone_grants(clone_id);
    vmod.core.net.mac = if clone_id == VTX_LZ2_CLONE_A_ID {
        [0x52, 0x54, 0x00, 0x20, 0x41, 0x01]
    } else {
        [0x52, 0x54, 0x00, 0x20, 0x42, 0x02]
    };

    let mut clone_lapic = VtxVirtualLapic::new(0);
    let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
    syscall_msrs.import_guest(syscall_msrs_from_array(meta.syscall_msrs));
    let mut shadow_msrs = ShadowMsrMap::from_slice(&meta.shadow_msrs);

    let expected_blk_magic = if clone_id == VTX_LZ2_CLONE_A_ID {
        VTX_LZ2_CLONE_A_BLK_MAGIC
    } else {
        VTX_LZ2_CLONE_B_BLK_MAGIC
    };
    let expected_net_tag = if clone_id == VTX_LZ2_CLONE_A_ID {
        VTX_LZ2_CLONE_A_NET_TAG
    } else {
        VTX_LZ2_CLONE_B_NET_TAG
    };
    let clone_gpu_color = if clone_id == VTX_LZ2_CLONE_A_ID {
        VTX_LZ2_CLONE_A_GPU_COLOR
    } else {
        VTX_LZ2_CLONE_B_GPU_COLOR
    };

    let exec_t0 = cpu::now_nanos();
    let irq_guard = IrqDisableGuard::acquire();
    let mut last_ns = exec_t0;
    let mut exits = 0u32;
    let mut intr_exits = 0u32;
    let mut done_args: Option<VmcallArgs> = None;
    let mut blk_magic = 0u64;
    let mut net_echo_tag = 0u32;
    let mut gpu_crc32 = 0u32;
    let mut run_err: Option<String> = None;

    while exits < 60_000 {
        if abort.load(Ordering::Acquire) {
            run_err = Some(format!("Clone {clone_id} aborted by sibling"));
            break;
        }
        let now = cpu::now_nanos();
        if now.saturating_sub(exec_t0) > 6_000_000_000 {
            run_err = Some(format!("Clone {clone_id} wall timeout after {exits} exits"));
            break;
        }
        let dt = now.saturating_sub(last_ns);
        last_ns = now;
        bus.poll_interrupts(dt, &mut vcpu.irq_injector);
        if let Err(e) = vcpu.prepare_irq_injection() {
            run_err = Some(e);
            break;
        }

        syscall_msrs.load_guest();
        let status = unsafe {
            vtx_enter_guest(
                &mut vcpu.regs as *mut VtxGuestRegs,
                u64::from(vcpu.launched),
            )
        };
        syscall_msrs.save_guest_and_restore_host();
        if status != 0 {
            let vm_err = if status == 2 {
                unsafe { vmread(VmcsField::VmInstructionError) }.ok()
            } else {
                None
            };
            run_err = Some(format!(
                "Clone {clone_id} VM-enter failed status={status} vm_err={vm_err:?}"
            ));
            break;
        }
        vcpu.launched = true;
        vcpu.requeue_idt_vectoring_if_aborted();

        let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }.unwrap_or(0) as u32;
        let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
        let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
        let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
        let decoded = VmxExitReason::decode_raw(raw_reason);

        if decoded.vm_entry_failure {
            run_err = Some(format!(
                "Clone {clone_id} VM-entry failure code={}",
                decoded.basic_code
            ));
            break;
        }
        if decoded.reason == VmxExitReason::ExternalInterrupt {
            intr_exits += 1;
            irq_guard.service_pending_interrupt();
            if intr_exits >= 100_000 {
                run_err = Some(format!("Clone {clone_id} excessive interrupts"));
                break;
            }
            continue;
        }

        exits += 1;
        match decoded.reason {
            VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => continue,
            VmxExitReason::VmxPreemptionTimerExpired => {
                if vcpu.preempt_ticks != 0 {
                    let _ =
                        unsafe { vmwrite(VmcsField::VmxPreemptionTimerValue, vcpu.preempt_ticks) };
                }
                continue;
            }
            VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
            VmxExitReason::Cpuid => {
                let (eax, ebx, ecx, edx) = filter_linux_cpuid_smp(
                    vcpu.regs.rax as u32,
                    vcpu.regs.rcx as u32,
                    0,
                    meta.vcpu_blobs.len() as u8,
                );
                vcpu.regs.rax = eax;
                vcpu.regs.rbx = ebx;
                vcpu.regs.rcx = ecx;
                vcpu.regs.rdx = edx;
            }
            VmxExitReason::IoInstruction => {
                let Some(io) = IoExitInfo::from_qualification(qual) else {
                    run_err = Some(format!("Clone {clone_id} invalid IO qual={qual:#x}"));
                    break;
                };
                vcpu.dispatch_device_pio(&mut bus, io);
            }
            VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                let Some(msr_info) = MsrExitInfo::decode(
                    decoded.reason,
                    vcpu.regs.rcx,
                    vcpu.regs.rax,
                    vcpu.regs.rdx,
                ) else {
                    run_err = Some(format!("Clone {clone_id} invalid MSR exit"));
                    break;
                };
                vcpu.handle_linux_msr_exit(msr_info, &mut syscall_msrs, &mut shadow_msrs);
            }
            VmxExitReason::EptViolation => {
                let info = EptViolationInfo::from_qualification(qual);
                let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                if info.is_write_protect() {
                    if let Err(e) = vcpu.handle_ept_cow_fault(gpa) {
                        run_err = Some(format!("Clone {clone_id} EPT CoW fault: {e}"));
                        break;
                    }
                    continue;
                }
                let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                let mut insn_buf = [0u8; 15];
                if !vcpu.read_guest_gva_slice(guest_cr3, guest_rip, &mut insn_buf) {
                    run_err = Some(format!(
                        "Clone {clone_id} failed fetching MMIO insn at rip={guest_rip:#x} gpa={gpa:#x}"
                    ));
                    break;
                }
                let access = match decode_mmio_insn(&insn_buf) {
                    Ok(a) => a,
                    Err(e) => {
                        run_err = Some(format!(
                            "Clone {clone_id} MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x}: {e:?}"
                        ));
                        break;
                    }
                };
                let width = access.width.bytes() as u8;
                if VtxVirtualLapic::contains_gpa(gpa) {
                    let off = gpa - VTX_LAPIC_MMIO_BASE;
                    if access.is_write {
                        let reg_val = access.reg.map_or(0, |r| vcpu.regs.read_mmio_reg(r));
                        let written = extract_mmio_store(reg_val, &access) as u32;
                        let _ = clone_lapic.mmio_write(off, written);
                    } else {
                        let val = u64::from(clone_lapic.mmio_read(off));
                        if let Some(reg) = access.reg {
                            let old = vcpu.regs.read_mmio_reg(reg);
                            vcpu.regs
                                .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                        }
                    }
                } else if bus.handles_mmio(gpa) {
                    if access.is_write {
                        let reg_val = access.reg.map_or(0, |r| vcpu.regs.read_mmio_reg(r));
                        let written = extract_mmio_store(reg_val, &access);
                        bus.mmio_write(gpa, width, written);
                    } else {
                        let val = bus.mmio_read(gpa, width).unwrap_or(0);
                        if let Some(reg) = access.reg {
                            let old = vcpu.regs.read_mmio_reg(reg);
                            vcpu.regs
                                .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                        }
                    }
                } else if blk_mmio.contains_gpa(gpa) {
                    let off = gpa - blk_mmio.mmio_base();
                    if access.is_write {
                        let reg_val = access.reg.map_or(0, |r| vcpu.regs.read_mmio_reg(r));
                        let written = extract_mmio_store(reg_val, &access) as u32;
                        let eff = blk_mmio.mmio_write(off, width, written);
                        bus.set_ioapic_irq(blk_mmio.gsi(), eff.irq_level);
                    } else {
                        let val = u64::from(blk_mmio.mmio_read(off, width));
                        if let Some(reg) = access.reg {
                            let old = vcpu.regs.read_mmio_reg(reg);
                            vcpu.regs
                                .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                        }
                    }
                } else if !access.is_write
                    && let Some(reg) = access.reg
                {
                    let old = vcpu.regs.read_mmio_reg(reg);
                    vcpu.regs
                        .write_mmio_reg(reg, apply_mmio_load(old, 0, &access));
                }
                if let Some(next_rip) = advance_guest_rip(guest_rip, access.insn_len as u32) {
                    let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                } else {
                    run_err = Some(format!("Clone {clone_id} invalid MMIO len"));
                    break;
                }
                continue;
            }
            VmxExitReason::Hlt => {
                match vcpu.handle_interruptible_hlt(
                    &mut bus,
                    &mut last_ns,
                    guest_rip,
                    inst_len,
                    VTX_HLT_TIMER_WAIT_CAP_NS,
                ) {
                    Ok(true) => break,
                    Ok(false) => continue,
                    Err(e) => {
                        run_err = Some(e);
                        break;
                    }
                }
            }
            VmxExitReason::Vmcall => {
                let args = VmcallArgs::from_regs(
                    vcpu.regs.rax,
                    vcpu.regs.rdi,
                    vcpu.regs.rsi,
                    vcpu.regs.rdx,
                );
                let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                match args.nr {
                    VTX_LZ2_VMCALL_CONSOLE_TX => {
                        let len = usize::try_from(args.arg1).unwrap_or(0).min(256);
                        let mut buf = [0u8; 256];
                        if len > 0
                            && vcpu.read_guest_gva_slice(guest_cr3, args.arg0, &mut buf[..len])
                        {
                            let cell = core::cell::RefCell::new(&mut vcpu);
                            let mut r =
                                |g: u64, dst: &mut [u8]| cell.borrow().read_guest_gpa_slice(g, dst);
                            let mut w = |g: u64, src: &[u8]| {
                                cell.borrow_mut().write_guest_gpa_slice_cow(g, src, true)
                            };
                            let ok = vmod
                                .submit_console_tx_ring(&buf[..len], &mut r, &mut w)
                                .is_some();
                            cell.borrow_mut().regs.rax = u64::from(ok);
                        } else {
                            vcpu.regs.rax = 0;
                        }
                    }
                    VTX_LZ2_VMCALL_PORTAL_OP => {
                        let plen = usize::try_from(args.arg1)
                            .unwrap_or(0)
                            .min(VTX_PORTAL_MAX_PATH);
                        let mut pbuf = [0u8; VTX_PORTAL_MAX_PATH];
                        if plen > 0
                            && vcpu.read_guest_gva_slice(guest_cr3, args.arg0, &mut pbuf[..plen])
                        {
                            let mut out_buf = [0u8; 64];
                            let res = {
                                let cell = core::cell::RefCell::new(&mut vcpu);
                                let mut r = |g: u64, dst: &mut [u8]| {
                                    cell.borrow().read_guest_gpa_slice(g, dst)
                                };
                                let mut w = |g: u64, src: &[u8]| {
                                    cell.borrow_mut().write_guest_gpa_slice_cow(g, src, true)
                                };
                                vmod.submit_portal_read_ring(
                                    &pbuf[..plen],
                                    &mut out_buf,
                                    &mut r,
                                    &mut w,
                                )
                            };
                            if let Some((st, n, _)) = res {
                                if n > 0
                                    && args.arg2 != 0
                                    && let Some(out_gpa) =
                                        vcpu.translate_guest_gva_to_gpa(guest_cr3, args.arg2)
                                {
                                    let _ = vcpu.write_guest_gpa_slice_cow(
                                        out_gpa,
                                        &out_buf[..n],
                                        true,
                                    );
                                }
                                vcpu.regs.rax = (u64::from(st) << 32) | (n as u64);
                            } else {
                                vcpu.regs.rax = u64::from(PORTAL_STATUS_EACCES) << 32;
                            }
                        } else {
                            vcpu.regs.rax = u64::from(PORTAL_STATUS_EACCES) << 32;
                        }
                    }
                    VTX_LZ2_VMCALL_CLONE_IO => {
                        let cell = core::cell::RefCell::new(&mut vcpu);
                        let mut r =
                            |g: u64, dst: &mut [u8]| cell.borrow().read_guest_gpa_slice(g, dst);
                        let mut w = |g: u64, src: &[u8]| {
                            cell.borrow_mut().write_guest_gpa_slice_cow(g, src, true)
                        };
                        let blk_res = vmod.submit_blk_write_read_ring(
                            VTX_LZ2_CLONE_BLK_LBA,
                            expected_blk_magic,
                            &mut r,
                            &mut w,
                        );
                        let net_res = vmod.submit_net_echo_ring(expected_net_tag, &mut r, &mut w);
                        let gpu_res =
                            vmod.submit_gpu_frame_ring(1, false, clone_gpu_color, &mut r, &mut w);
                        if let (Some((bm, _)), Some((nt, _)), Some((gc, _))) =
                            (blk_res, net_res, gpu_res)
                        {
                            blk_magic = bm;
                            net_echo_tag = nt;
                            gpu_crc32 = gc;
                            cell.borrow_mut().regs.rax = 1;
                        } else {
                            cell.borrow_mut().regs.rax = 0;
                        }
                    }
                    VTX_LZ2_VMCALL_CLONE_DONE => {
                        done_args = Some(args);
                        break;
                    }
                    _ => {
                        vcpu.regs.rax = 0;
                    }
                }
            }
            other => {
                run_err = Some(format!(
                    "Clone {clone_id} unexpected exit {other:?} rip={guest_rip:#x}"
                ));
                break;
            }
        }

        if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
            let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
        } else {
            run_err = Some(format!("Clone {clone_id} invalid inst_len={inst_len}"));
            break;
        }
    }
    let exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;

    let mut portal_isolated = false;
    let mut clone_ok = false;
    if run_err.is_none()
        && let Some(da) = done_args
    {
        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
        let rw_va = da.arg2;
        let mut p_res = [0u8; 24];
        let mut tok_buf = [0u8; 32];
        let read_ok = vcpu.read_guest_gva_slice(guest_cr3, rw_va + 0x270, &mut p_res);
        let own_ret = u64::from_le_bytes(p_res[0..8].try_into().unwrap());
        let sib_ret = u64::from_le_bytes(p_res[8..16].try_into().unwrap());
        let trav_ret = u64::from_le_bytes(p_res[16..24].try_into().unwrap());
        let own_len = ((own_ret & 0xFFFF_FFFF) as usize).min(tok_buf.len());
        let tok_ok = own_len > 0
            && vcpu.read_guest_gva_slice(guest_cr3, rw_va + 0x300, &mut tok_buf[..own_len]);
        let expected_tok = if clone_id == VTX_LZ2_CLONE_A_ID {
            VTX_LZ2_CLONE_A_TOKEN_DATA
        } else {
            VTX_LZ2_CLONE_B_TOKEN_DATA
        };
        portal_isolated = read_ok
            && tok_ok
            && (own_ret >> 32) == u64::from(PORTAL_STATUS_OK)
            && &tok_buf[..own_len] == expected_tok
            && (sib_ret >> 32) == u64::from(PORTAL_STATUS_EACCES)
            && (trav_ret >> 32) == u64::from(PORTAL_STATUS_EACCES);

        let expected_banner = if clone_id == VTX_LZ2_CLONE_A_ID {
            core::str::from_utf8(VTX_LZ2_CLONE_A_BANNER)
                .unwrap_or("")
                .trim()
        } else {
            core::str::from_utf8(VTX_LZ2_CLONE_B_BANNER)
                .unwrap_or("")
                .trim()
        };
        let con_str = String::from_utf8_lossy(vmod.console.tx_bytes());
        let ser_str = String::from_utf8_lossy(bus.serial_bytes());
        let banner_ok = con_str.contains(expected_banner)
            && (!meta.real_linux || ser_str.contains(expected_banner));
        clone_ok = da.arg0 == clone_id
            && da.arg1 == expected_lz2_mutated_sentinel(clone_id)
            && banner_ok
            && portal_isolated;
    }

    let console_out = String::from_utf8_lossy(vmod.console.tx_bytes()).into_owned();
    let cow_4k_pages = vcpu.cow_pages.len();
    let lazy_splits = vcpu
        .ept
        .hugepage_stats(reloaded_frames.total_bytes(), cow_4k_pages)
        .lazy_splits_2m_to_4k;

    drop(vcpu);
    drop(ap_root);

    Phase20CloneOutcome {
        host_apic,
        vpid,
        eptp,
        fork_us,
        exec_us,
        exits,
        cow_4k_pages,
        lazy_splits,
        clone_ok,
        console_out,
        portal_isolated,
        blk_magic,
        net_echo_tag,
        gpu_crc32,
        err: run_err,
    }
}
