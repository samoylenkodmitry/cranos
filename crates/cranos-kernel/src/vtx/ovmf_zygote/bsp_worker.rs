use crate::sync::SpinMutex;
use crate::{cpu, idt};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;
use cranos_runtime::guest_acpi::ACPI_RESET_PORT;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::uefi_mmio::{UefiMmioContext, emulate_uefi_mmio};
use cranos_runtime::virtual_e1000::VIRTUAL_E1000_IO_SIZE;
use cranos_runtime::vlapic::{APIC_BASE_EN, APIC_BASE_EXTD, X2APIC_MSR_BASE, X2APIC_MSR_END};
use cranos_runtime::vtx_ept::{
    CR0_PG, CR4_VMXE, DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, EptMemoryType, EptPageSize,
    EptPermissions, EptSpan, EptViolationInfo, IoAccessSize, IoDirection, IoExitInfo,
    MSR_IA32_APIC_BASE, MSR_IA32_EFER, MSR_IA32_MISC_ENABLE, MSR_IA32_PAT, MSR_IA32_TSC, VmcsField,
    VmxCapabilities, VmxExitReason, advance_guest_rip,
};
use cranos_runtime::vtx_mmio::{
    INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, PROC_INTERRUPT_WINDOW_EXITING, RFLAGS_IF_BIT,
    VmEntryIntrInfo, VtxGuestSnapshot,
};
use cranos_runtime::vtx_ovmf_platform::VTX_OVMF_DEBUGCON_PORT;
use cranos_runtime::vtx_ovmf_zygote::{
    VTX_ZYG2_VMCALL_AGENT_HANDSHAKE, VTX_ZYG2_VMCALL_CHECKPOINT, VtxAgentBridge, VtxLapicSavedState,
};
use cranos_runtime::vtx_uefi_ovmf::uefi_reset_vector_guest_state;
use cranos_runtime::win_platform::{
    FW_CFG_DMA_HI_PORT, FW_CFG_DMA_LO_PORT, FW_CFG_SEL_PORT, VBE_DISPI_DATA_PORT,
    VBE_DISPI_INDEX_PORT,
};

use super::super::ept::{EptTable, SparseVmFramesGuard};
use super::super::ovmf_platform::{VTX_OVMF_MAX_EXITS, VTX_OVMF_WALL_TIMEOUT_NS, VtxOvmfDevices};
use super::super::smp_vm::ParallelSmpCoreVcpu;
use super::super::vmx_ops::{
    InveptKind, IrqDisableGuard, VtxGuestRegs, current_lapic_id, ensure_ap_vmx_feature_control,
    ensure_current_core_tss_for_vmx, invept, vmread, vmwrite, vtx_enter_guest,
};

use super::ap_worker::ApOut;
use super::mmio_bus::ParallelOvmfBspMmioBus;
use super::smp_mem::{
    FrameBackedGuestMem, OvmfSmpCoord, filter_ovmf_smp_cpuid, route_icr_action_smp,
};

pub(super) struct BspOut {
    pub(super) host_apic: u32,
    pub(super) exits: u32,
    pub(super) boot_us: u64,
    pub(super) agent_handshake_ok: bool,
    pub(super) agent_gen: u64,
    pub(super) work_buf_gpa: u64,
    pub(super) vcpu_snap: Option<VtxGuestSnapshot>,
    pub(super) lapic_saved: Option<VtxLapicSavedState>,
    pub(super) err: Option<String>,
}

pub(super) struct BaseBootCtx<'a> {
    pub(super) caps: VmxCapabilities,
    pub(super) fw_chunks: usize,
    pub(super) flash_gpa: u64,
    pub(super) ram_chunks: usize,
    pub(super) fb_chunks: usize,
    pub(super) ram_bytes: u64,
    pub(super) fb_bytes: u64,
    pub(super) fb_start: usize,
    pub(super) fw_start: usize,
    pub(super) frames: &'a SparseVmFramesGuard,
    pub(super) shared_ept: &'a SpinMutex<EptTable>,
    pub(super) shared_eptp: u64,
    pub(super) vcpu_count: u8,
    pub(super) tsc_hz: u64,
    pub(super) dev_box: &'a SpinMutex<VtxOvmfDevices>,
    pub(super) coord: &'a OvmfSmpCoord,
    pub(super) bsp_res: &'a SpinMutex<Option<BspOut>>,
    pub(super) ap_res: &'a SpinMutex<Option<ApOut>>,
    pub(super) agent_mutex: &'a SpinMutex<&'a mut VtxAgentBridge>,
}

pub(super) fn run_bsp_worker(ctx: &BaseBootCtx<'_>, wait_sibling: bool) {
    let BaseBootCtx {
        caps,
        fw_chunks,
        flash_gpa,
        ram_chunks,
        fb_chunks,
        ram_bytes,
        fb_bytes,
        fb_start,
        fw_start,
        frames,
        shared_ept,
        shared_eptp,
        vcpu_count,
        tsc_hz,
        dev_box,
        coord,
        bsp_res,
        agent_mutex,
        ..
    } = *ctx;
    let host_apic = current_lapic_id();
    let make_err = |msg: String| {
        coord.abort_barrier.store(true, Ordering::Release);
        coord.stop_ap.store(true, Ordering::Release);
        *bsp_res.lock() = Some(BspOut {
            host_apic,
            exits: 0,
            boot_us: 0,
            agent_handshake_ok: false,
            agent_gen: 0,
            work_buf_gpa: 0,
            vcpu_snap: None,
            lapic_saved: None,
            err: Some(msg),
        });
    };

    if let Err(err) = ensure_current_core_tss_for_vmx() {
        make_err(err);
        return;
    }
    if let Err(err) = ensure_ap_vmx_feature_control() {
        make_err(err);
        return;
    }
    let mut vcpu = match ParallelSmpCoreVcpu::enter_root(caps, shared_eptp, 0, ram_bytes as usize) {
        Ok(v) => v,
        Err(err) => {
            make_err(err);
            return;
        }
    };
    let reset_guest = match uefi_reset_vector_guest_state(&caps) {
        Ok(g) => g,
        Err(err) => {
            make_err(format!("Phase 18 BSP reset VMCS failed: {err:?}"));
            return;
        }
    };
    if let Err(err) = vcpu.load_guest(reset_guest) {
        make_err(err);
        return;
    }
    unsafe {
        let _ = vmwrite(VmcsField::Cr0GuestHostMask, (1u64 << 30) | (1u64 << 29));
        let _ = vmwrite(VmcsField::Cr0ReadShadow, 0);
        // Relax BSP preemption timer to ~2 ms so 2-vCPU OVMF boots at full speed.
        if vcpu.preempt_ticks != 0 {
            let relaxed = vcpu.preempt_ticks.saturating_mul(40).min(0x0FFF_FFFF);
            vcpu.preempt_ticks = relaxed;
            let _ = vmwrite(VmcsField::VmxPreemptionTimerValue, relaxed);
        }
    }

    if wait_sibling {
        coord.in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
        let t0 = cpu::now_nanos();
        while coord.in_vmx_barrier.load(Ordering::Acquire) < 2 {
            if coord.abort_barrier.load(Ordering::Acquire)
                || cpu::now_nanos().saturating_sub(t0) > 3_000_000_000
            {
                make_err(String::from("Phase 18 BSP VMX barrier timeout"));
                return;
            }
            core::hint::spin_loop();
        }
        coord.both_in_vmx.store(true, Ordering::Release);
    }

    let irq_guard = IrqDisableGuard::acquire();
    let mut dev = dev_box.lock();
    let mut exits = 0u32;
    let mut intr_exits = 0u32;
    let mut virt_time_bias_ns = 0u64;
    let mut virt_tsc_bias = 0u64;
    let wall_t0 = cpu::now_nanos();
    let host_ucode_rev = idt::safe_rdmsr_local(0x8B).unwrap_or(0);
    let mut agent_handshake_ok = false;
    let mut agent_gen = 0u64;
    let mut work_buf_gpa = 0u64;
    let mut hit_checkpoint = false;
    let mut reply_buf = Vec::with_capacity(128);
    let mut loop_err: Option<String> = None;

    while exits < VTX_OVMF_MAX_EXITS {
        let wall_now = cpu::now_nanos();
        if wall_now.saturating_sub(wall_t0) >= VTX_OVMF_WALL_TIMEOUT_NS {
            let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            loop_err = Some(format!(
                "Phase 18 2-vCPU OVMF timeout exits={exits} rip={rip:#x} ap_wakeups={} nvme_r={}",
                coord.ap_sipi_wakeups.load(Ordering::Acquire),
                dev.disk.reads()
            ));
            break;
        }
        let now_ns = wall_now.saturating_add(virt_time_bias_ns);
        let now_tsc = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_add(virt_tsc_bias);

        coord.drain_bsp_irr(&mut dev.irr);
        if let Some(vec) = dev.lapic.poll_timer(now_tsc) {
            dev.set_irr(vec);
        }
        for gsi in dev.hpet.poll_irqs(now_ns).into_iter().flatten() {
            if let Some(deliv) = dev.ioapic.pulse_irq(gsi) {
                dev.set_irr(deliv.vector);
            }
        }

        let entry_info = unsafe { vmread(VmcsField::VmEntryIntrInfo) }.unwrap_or(0) as u32;
        if (entry_info & (1 << 31)) == 0 {
            if let Some(vec) = dev.lapic.select_deliverable(&dev.irr) {
                let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                let intr_state =
                    unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0) as u32;
                if (rflags & RFLAGS_IF_BIT) != 0
                    && (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) == 0
                    && let Ok(intr_info) = VmEntryIntrInfo::external_irq(vec)
                {
                    dev.irr[(vec >> 6) as usize] &= !(1u64 << (vec & 63));
                    dev.lapic.mark_in_service(vec);
                    let _ = unsafe {
                        vmwrite(VmcsField::VmEntryIntrInfo, u64::from(intr_info.encode()))
                    };
                    let _ = vcpu.set_window_bits(0);
                } else {
                    let _ = vcpu.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING);
                }
            } else {
                let _ = vcpu.set_window_bits(0);
            }
        }

        vcpu.sync_ia32e_entry();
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
            loop_err = Some(format!(
                "Phase 18 BSP VM-enter failed status={status} vm_err={vm_err:?} exits={exits}"
            ));
            break;
        }
        vcpu.launched = true;
        vcpu.requeue_idt_vectoring();

        let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
            Ok(v) => v as u32,
            Err(err) => {
                loop_err = Some(format!("BSP VMREAD(VmExitReason): {err:?}"));
                break;
            }
        };
        let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
        let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
        let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
        let decoded = VmxExitReason::decode_raw(raw_reason);

        if decoded.vm_entry_failure {
            loop_err = Some(format!(
                "Phase 18 BSP VM-entry failure code={} qual={qual:#x} rip={guest_rip:#x}",
                decoded.basic_code
            ));
            break;
        }
        if decoded.reason == VmxExitReason::ExternalInterrupt {
            intr_exits += 1;
            irq_guard.service_pending_interrupt();
            if intr_exits >= VTX_OVMF_MAX_EXITS.saturating_mul(8) {
                loop_err = Some(String::from("Phase 18 BSP excessive interrupts"));
                break;
            }
            continue;
        }
        if decoded.reason == VmxExitReason::VmxPreemptionTimerExpired {
            if vcpu.preempt_ticks != 0 {
                let _ = unsafe { vmwrite(VmcsField::VmxPreemptionTimerValue, vcpu.preempt_ticks) };
            }
            continue;
        }

        exits += 1;
        let mut advance_rip = true;
        let mut custom_next_rip: Option<u64> = None;

        match decoded.reason {
            VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                let _ = vcpu.set_window_bits(0);
                advance_rip = false;
            }
            VmxExitReason::Invd
            | VmxExitReason::Pause
            | VmxExitReason::Mwait
            | VmxExitReason::Monitor => {}
            VmxExitReason::Cpuid => {
                let (a, b, c, d) = filter_ovmf_smp_cpuid(
                    vcpu.regs.rax as u32,
                    vcpu.regs.rcx as u32,
                    0,
                    vcpu_count,
                );
                vcpu.regs.rax = u64::from(a);
                vcpu.regs.rbx = u64::from(b);
                vcpu.regs.rcx = u64::from(c);
                vcpu.regs.rdx = u64::from(d);
            }
            VmxExitReason::Rdmsr => {
                let msr = vcpu.regs.rcx as u32;
                let val = match msr {
                    MSR_IA32_TSC => now_tsc,
                    MSR_IA32_EFER => unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0),
                    MSR_IA32_PAT => {
                        unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(DEFAULT_GUEST_PAT)
                    }
                    MSR_IA32_APIC_BASE => dev.apic_base,
                    X2APIC_MSR_BASE..=X2APIC_MSR_END => dev
                        .lapic
                        .x2apic_read_msr(msr, now_tsc, &dev.irr)
                        .unwrap_or(0),
                    0x008B => host_ucode_rev,
                    MSR_IA32_MISC_ENABLE => 0x0000_0001,
                    _ => dev.mtrrs.read(msr).unwrap_or(0),
                };
                vcpu.regs.rax = val & 0xFFFF_FFFF;
                vcpu.regs.rdx = val >> 32;
            }
            VmxExitReason::Wrmsr => {
                let msr = vcpu.regs.rcx as u32;
                let val = (vcpu.regs.rax & 0xFFFF_FFFF) | ((vcpu.regs.rdx & 0xFFFF_FFFF) << 32);
                match msr {
                    MSR_IA32_EFER => {
                        let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                        let eff = if (cr0 & CR0_PG) != 0 && (val & EFER_LME) != 0 {
                            val | EFER_LMA
                        } else {
                            val & !EFER_LMA
                        };
                        let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
                    }
                    MSR_IA32_PAT => {
                        let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
                    }
                    MSR_IA32_APIC_BASE => {
                        dev.apic_base =
                            (val & !0xFFF) | (val & (APIC_BASE_EN | APIC_BASE_EXTD | (1 << 8)));
                        dev.lapic.set_x2apic((val & APIC_BASE_EXTD) != 0);
                    }
                    X2APIC_MSR_BASE..=X2APIC_MSR_END => {
                        if msr == 0x80B
                            && let Some(vec) = dev.lapic.highest_isr()
                            && let Some(deliv) = dev.ioapic.eoi(vec)
                        {
                            dev.set_irr(deliv.vector);
                        }
                        let d = &mut *dev;
                        if let Some(act) = d.lapic.x2apic_write_msr(msr, val, now_tsc) {
                            route_icr_action_smp(0, act, coord, &d.lapic, &mut d.irr);
                        }
                    }
                    _ => {
                        let _ = dev.mtrrs.write(msr, val);
                    }
                }
            }
            VmxExitReason::CrAccess => {
                let cr_num = (qual & 0xF) as u8;
                let access_type = ((qual >> 4) & 0x3) as u8;
                let gpr = ((qual >> 8) & 0xF) as u8;
                match (cr_num, access_type) {
                    (0, 0) => {
                        let raw_val = vcpu.read_gpr_idx(gpr);
                        let shadow = raw_val & ((1u64 << 30) | (1u64 << 29));
                        let hw_cr0 = (raw_val & !((1u64 << 30) | (1u64 << 29))) & caps.cr0_fixed1;
                        unsafe {
                            let _ = vmwrite(VmcsField::GuestCr0, hw_cr0);
                            let _ = vmwrite(VmcsField::Cr0ReadShadow, shadow);
                        }
                        let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                        if (efer & EFER_LME) != 0 {
                            let eff = if (hw_cr0 & CR0_PG) != 0 {
                                efer | EFER_LMA
                            } else {
                                efer & !EFER_LMA
                            };
                            let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
                        }
                    }
                    (0, 1) => {
                        let cur = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                        let sh = unsafe { vmread(VmcsField::Cr0ReadShadow) }.unwrap_or(0);
                        vcpu.write_gpr_idx(gpr, (cur & !((1u64 << 30) | (1u64 << 29))) | sh);
                    }
                    (0, 2) => {
                        let cur = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                        let _ = unsafe { vmwrite(VmcsField::GuestCr0, cur & !(1 << 3)) };
                    }
                    (0, 3) => {
                        let src = (qual >> 16) & 0xFFFF;
                        let cur = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                        let _ = unsafe { vmwrite(VmcsField::GuestCr0, (cur & !0xE) | (src & 0xF)) };
                    }
                    (4, 0) => {
                        let raw_val = vcpu.read_gpr_idx(gpr);
                        let hw_cr4 = (raw_val | CR4_VMXE) & caps.cr4_fixed1;
                        unsafe {
                            let _ = vmwrite(VmcsField::GuestCr4, hw_cr4);
                            let _ = vmwrite(VmcsField::Cr4ReadShadow, raw_val & !CR4_VMXE);
                        }
                    }
                    (4, 1) => {
                        let cur = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                        vcpu.write_gpr_idx(gpr, cur & !CR4_VMXE);
                    }
                    (8, 0) => {
                        let val = vcpu.read_gpr_idx(gpr) as u32;
                        let _ = dev.lapic.write32(0x80, (val & 0xF) << 4, now_tsc);
                    }
                    (8, 1) => {
                        let tpr = dev.lapic.read32(0x80, now_tsc, &dev.irr);
                        vcpu.write_gpr_idx(gpr, u64::from((tpr >> 4) & 0xF));
                    }
                    _ => {
                        loop_err = Some(format!(
                            "Phase 18 BSP unsupported CR access cr={cr_num} type={access_type}"
                        ));
                        break;
                    }
                }
            }
            VmxExitReason::IoInstruction => {
                let Some(io) = IoExitInfo::from_qualification(qual) else {
                    loop_err = Some(format!("Phase 18 BSP invalid IO qual={qual:#x}"));
                    break;
                };
                let width: u8 = match io.size {
                    IoAccessSize::Byte1 => 1,
                    IoAccessSize::Word2 => 2,
                    IoAccessSize::Dword4 => 4,
                };
                let mem_view = FrameBackedGuestMem {
                    frames,
                    ram_chunks,
                    fb_start,
                    fb_chunks,
                    bochs_fb_gpa: dev.bochs_fb_gpa,
                    flash_start: fw_start,
                    flash_chunks: fw_chunks,
                    flash_gpa,
                };
                let mut sync_bars = false;
                let mut handle_pio_out = |dev: &mut VtxOvmfDevices, port: u16, w: u8, val: u32| {
                    let e1000_io = dev.pci.e1000_io_bar();
                    if e1000_io != 0
                        && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE))
                            .contains(&port)
                    {
                        let mut mv = FrameBackedGuestMem {
                            frames,
                            ram_chunks,
                            fb_start,
                            fb_chunks,
                            bochs_fb_gpa: dev.bochs_fb_gpa,
                            flash_start: fw_start,
                            flash_chunks: fw_chunks,
                            flash_gpa,
                        };
                        dev.e1000.io_write32(port - e1000_io, val, &mut mv, |_| {});
                        dev.apply_e1000_irq();
                        return;
                    }
                    let pm = dev.pci.pmbase();
                    match port {
                        0x03F8 => {
                            if (dev.uart_lcr & 0x80) == 0 {
                                dev.push_debug_byte(val as u8);
                            }
                        }
                        0x03F9 => {
                            if (dev.uart_lcr & 0x80) == 0 {
                                dev.uart_ier = val as u8;
                            }
                        }
                        0x03FB => dev.uart_lcr = val as u8,
                        0x03FC => dev.uart_mcr = val as u8,
                        0x03FF => dev.uart_scr = val as u8,
                        p if p == VTX_OVMF_DEBUGCON_PORT => dev.push_debug_byte(val as u8),
                        0x0060 => {
                            dev.ps2.write_data(val as u8);
                            if let Some(gsi) = dev.ps2.take_pending_irq()
                                && let Some(deliv) = dev.ioapic.pulse_irq(gsi)
                            {
                                dev.set_irr(deliv.vector);
                            }
                        }
                        0x0064 => {
                            dev.ps2.write_cmd(val as u8);
                            if let Some(gsi) = dev.ps2.take_pending_irq()
                                && let Some(deliv) = dev.ioapic.pulse_irq(gsi)
                            {
                                dev.set_irr(deliv.vector);
                            }
                        }
                        0x0070 => dev.cmos.write_index(val as u8),
                        0x0071 => dev.cmos.write_data(val as u8),
                        0x0CF8 => dev.pci.write_cf8(val),
                        0x0CFC..=0x0CFF => {
                            dev.pci.write_cfc(port - 0x0CFC, w, val);
                            sync_bars = true;
                        }
                        p if p == VBE_DISPI_INDEX_PORT => dev.vbe.write_index(val as u16),
                        p if p == VBE_DISPI_DATA_PORT => dev.vbe.write_data(val as u16),
                        p if p == FW_CFG_SEL_PORT => dev.fw_cfg.write_selector(val as u16),
                        p if p == FW_CFG_DMA_HI_PORT => dev.fw_cfg.write_dma_hi(val),
                        p if p == FW_CFG_DMA_LO_PORT => {
                            dev.fw_cfg.execute_dma(
                                val,
                                |gpa, dst| mem_view.read_gpa(gpa, dst),
                                |gpa, src| mem_view.write_gpa(gpa, src),
                            );
                        }
                        p if (pm..pm.saturating_add(0x40)).contains(&p) => {
                            dev.acpi_pm.write_offset(p - pm, val);
                        }
                        0x0020..=0x0021
                        | 0x0040..=0x0043
                        | 0x0061..=0x0063
                        | 0x0092
                        | 0x00A0..=0x00A1
                        | 0x03B0..=0x03DF => dev.legacy.write_port(port, val as u8),
                        p if p == ACPI_RESET_PORT => dev.legacy.write_port(p, val as u8),
                        _ => {}
                    }
                };

                if io.is_string {
                    let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                    let cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    let cr4 = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                    let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    let instr_info =
                        unsafe { vmread(VmcsField::VmExitInstructionInfo) }.unwrap_or(0) as u32;
                    let addr_mask: u64 = match (instr_info >> 7) & 0x7 {
                        0 => 0xFFFF,
                        1 => 0xFFFF_FFFF,
                        _ => u64::MAX,
                    };
                    let seg_base = if (efer & EFER_LMA) != 0 {
                        0
                    } else if io.direction == IoDirection::In {
                        unsafe { vmread(VmcsField::GuestEsBase) }.unwrap_or(0)
                    } else {
                        let sf = match (instr_info >> 15) & 0x7 {
                            0 => VmcsField::GuestEsBase,
                            1 => VmcsField::GuestCsBase,
                            2 => VmcsField::GuestSsBase,
                            4 => VmcsField::GuestFsBase,
                            5 => VmcsField::GuestGsBase,
                            _ => VmcsField::GuestDsBase,
                        };
                        unsafe { vmread(sf) }.unwrap_or(0)
                    };
                    let dir_neg = (rflags & (1 << 10)) != 0;
                    let step = u64::from(width);
                    let mut rem = if io.is_rep {
                        vcpu.regs.rcx & addr_mask
                    } else {
                        1
                    };
                    let count = rem.min(4096);
                    for _ in 0..count {
                        if io.direction == IoDirection::In {
                            let val = dev.pio_read(io.port, width, now_ns);
                            let idx = vcpu.regs.rdi & addr_mask;
                            if let Some(gpa) = mem_view.translate_gva(
                                cr0,
                                cr3,
                                cr4,
                                efer,
                                seg_base.wrapping_add(idx),
                            ) {
                                let _ = mem_view
                                    .write_gpa(gpa, &val.to_le_bytes()[..usize::from(width)]);
                            }
                            let next_idx = if dir_neg {
                                idx.wrapping_sub(step)
                            } else {
                                idx.wrapping_add(step)
                            } & addr_mask;
                            vcpu.regs.rdi = (vcpu.regs.rdi & !addr_mask) | next_idx;
                        } else {
                            let idx = vcpu.regs.rsi & addr_mask;
                            let mut bytes = [0u8; 4];
                            if let Some(gpa) = mem_view.translate_gva(
                                cr0,
                                cr3,
                                cr4,
                                efer,
                                seg_base.wrapping_add(idx),
                            ) {
                                let _ = mem_view.read_gpa(gpa, &mut bytes[..usize::from(width)]);
                            }
                            handle_pio_out(&mut dev, io.port, width, u32::from_le_bytes(bytes));
                            let next_idx = if dir_neg {
                                idx.wrapping_sub(step)
                            } else {
                                idx.wrapping_add(step)
                            } & addr_mask;
                            vcpu.regs.rsi = (vcpu.regs.rsi & !addr_mask) | next_idx;
                        }
                        if io.is_rep {
                            rem = rem.saturating_sub(1);
                            vcpu.regs.rcx = (vcpu.regs.rcx & !addr_mask) | rem;
                        }
                    }
                    if io.is_rep && rem > 0 {
                        advance_rip = false;
                    }
                } else if io.direction == IoDirection::In {
                    let val = dev.pio_read(io.port, width, now_ns);
                    vcpu.regs.rax = match io.size {
                        IoAccessSize::Byte1 => (vcpu.regs.rax & !0xFF) | u64::from(val & 0xFF),
                        IoAccessSize::Word2 => (vcpu.regs.rax & !0xFFFF) | u64::from(val & 0xFFFF),
                        IoAccessSize::Dword4 => u64::from(val),
                    };
                } else {
                    handle_pio_out(&mut dev, io.port, width, vcpu.regs.rax as u32);
                }

                if sync_bars {
                    let new_fb = dev.pci.bochs_fb_bar();
                    let ecam_hit = dev
                        .pci
                        .pciexbar()
                        .is_some_and(|(eb, es)| new_fb < eb + es && new_fb + fb_bytes > eb);
                    if !ecam_hit
                        && new_fb != dev.bochs_fb_gpa
                        && new_fb != 0
                        && new_fb.is_multiple_of(PAGE_2M)
                        && dev.fb_frames.len() == fb_chunks
                    {
                        let mut ept = shared_ept.lock();
                        for idx in 0..fb_chunks {
                            let _ = ept.unmap_2m(dev.bochs_fb_gpa + (idx as u64) * PAGE_2M);
                        }
                        for (idx, &hpa) in dev.fb_frames.iter().enumerate() {
                            let _ = ept.map_span(EptSpan {
                                guest_gpa: new_fb + (idx as u64) * PAGE_2M,
                                host_hpa: hpa,
                                page_size: EptPageSize::Page2M,
                                page_count: 1,
                                memory_type: EptMemoryType::WriteBack,
                                permissions: EptPermissions::RWX,
                                ignore_pat: false,
                            });
                        }
                        dev.bochs_fb_gpa = new_fb;
                        drop(ept);
                        coord.ept_gen.fetch_add(1, Ordering::SeqCst);
                        if caps.invept_single_context {
                            let _ = unsafe { invept(InveptKind::SingleContext, shared_eptp) };
                        }
                    }
                }
            }
            VmxExitReason::EptViolation => {
                let info = EptViolationInfo::from_qualification(qual);
                let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                if info.execute {
                    loop_err = Some(format!(
                        "Phase 18 BSP EPT exec fault gpa={gpa:#x} rip={guest_rip:#x}"
                    ));
                    break;
                }
                let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                let cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                let cr4 = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                let cs_ar = unsafe { vmread(VmcsField::GuestCsAccessRights) }.unwrap_or(0);
                let cs_base = unsafe { vmread(VmcsField::GuestCsBase) }.unwrap_or(0);
                let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                let long_mode = (efer & EFER_LMA) != 0 && (cs_ar & (1 << 13)) != 0;
                let cs_default_32 = (cs_ar & (1 << 14)) != 0;
                let mem_view = FrameBackedGuestMem {
                    frames,
                    ram_chunks,
                    fb_start,
                    fb_chunks,
                    bochs_fb_gpa: dev.bochs_fb_gpa,
                    flash_start: fw_start,
                    flash_chunks: fw_chunks,
                    flash_gpa,
                };
                let Some(code) = mem_view.fetch_insn(cr0, cr3, cr4, efer, cs_base, guest_rip)
                else {
                    loop_err = Some(format!(
                        "Phase 18 BSP insn fetch failed rip={guest_rip:#x} gpa={gpa:#x}"
                    ));
                    break;
                };
                let mmio_ctx = UefiMmioContext {
                    long_mode,
                    cs_default_32,
                    gpa,
                    is_write: info.write,
                    rflags,
                    cs_base,
                    ds_base: unsafe { vmread(VmcsField::GuestDsBase) }.unwrap_or(0),
                    es_base: unsafe { vmread(VmcsField::GuestEsBase) }.unwrap_or(0),
                    ss_base: unsafe { vmread(VmcsField::GuestSsBase) }.unwrap_or(0),
                    fs_base: unsafe { vmread(VmcsField::GuestFsBase) }.unwrap_or(0),
                    gs_base: unsafe { vmread(VmcsField::GuestGsBase) }.unwrap_or(0),
                };
                let mut gprs = vcpu.gprs_to_array();
                let (ilen_opt, pci_changed) = {
                    let mut bus = ParallelOvmfBspMmioBus {
                        mem: mem_view,
                        dev: &mut dev,
                        coord,
                        cr0,
                        cr3,
                        cr4,
                        efer,
                        now_ns,
                        now_tsc,
                        pci_bar_changed: false,
                    };
                    let ilen = emulate_uefi_mmio(&code, &mmio_ctx, &mut gprs, &mut bus);
                    (ilen, bus.pci_bar_changed)
                };
                vcpu.array_to_gprs(&gprs);
                if pci_changed {
                    let new_fb = dev.pci.bochs_fb_bar();
                    let ecam_hit = dev
                        .pci
                        .pciexbar()
                        .is_some_and(|(eb, es)| new_fb < eb + es && new_fb + fb_bytes > eb);
                    if !ecam_hit
                        && new_fb != dev.bochs_fb_gpa
                        && new_fb != 0
                        && new_fb.is_multiple_of(PAGE_2M)
                        && dev.fb_frames.len() == fb_chunks
                    {
                        let mut ept = shared_ept.lock();
                        for idx in 0..fb_chunks {
                            let _ = ept.unmap_2m(dev.bochs_fb_gpa + (idx as u64) * PAGE_2M);
                        }
                        for (idx, &hpa) in dev.fb_frames.iter().enumerate() {
                            let _ = ept.map_span(EptSpan {
                                guest_gpa: new_fb + (idx as u64) * PAGE_2M,
                                host_hpa: hpa,
                                page_size: EptPageSize::Page2M,
                                page_count: 1,
                                memory_type: EptMemoryType::WriteBack,
                                permissions: EptPermissions::RWX,
                                ignore_pat: false,
                            });
                        }
                        dev.bochs_fb_gpa = new_fb;
                        drop(ept);
                        coord.ept_gen.fetch_add(1, Ordering::SeqCst);
                        if caps.invept_single_context {
                            let _ = unsafe { invept(InveptKind::SingleContext, shared_eptp) };
                        }
                    }
                }
                let Some(ilen) = ilen_opt else {
                    loop_err = Some(format!(
                        "Phase 18 BSP unsupported MMIO {:02x} {:02x} rip={guest_rip:#x} gpa={gpa:#x}",
                        code[0], code[1]
                    ));
                    break;
                };
                advance_rip = false;
                custom_next_rip = Some(guest_rip.wrapping_add(ilen));
            }
            VmxExitReason::Hlt => {
                let intr_state =
                    unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0);
                if (intr_state & u64::from(INTR_BLOCK_STI)) != 0 {
                    let _ = unsafe {
                        vmwrite(
                            VmcsField::GuestInterruptibilityState,
                            intr_state & !u64::from(INTR_BLOCK_STI),
                        )
                    };
                }
                if dev.lapic.select_deliverable(&dev.irr).is_none() {
                    let step_ns = 10_000_000u64;
                    virt_time_bias_ns = virt_time_bias_ns.saturating_add(step_ns);
                    let step_tsc =
                        ((u128::from(step_ns) * u128::from(tsc_hz)) / 1_000_000_000) as u64;
                    virt_tsc_bias = virt_tsc_bias.wrapping_add(step_tsc);
                }
            }
            VmxExitReason::Vmcall => {
                let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                    loop_err = Some(format!("Phase 18 BSP invalid VMCALL len={inst_len}"));
                    break;
                };
                let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                let mem_view = FrameBackedGuestMem {
                    frames,
                    ram_chunks,
                    fb_start,
                    fb_chunks,
                    bochs_fb_gpa: dev.bochs_fb_gpa,
                    flash_start: fw_start,
                    flash_chunks: fw_chunks,
                    flash_gpa,
                };
                match vcpu.regs.rax {
                    VTX_ZYG2_VMCALL_AGENT_HANDSHAKE => {
                        let wire_gpa = vcpu.regs.rdi;
                        let wire_len = (vcpu.regs.rsi as usize).min(256);
                        let mut wire = [0u8; 256];
                        if wire_len == 0 || !mem_view.read_gpa(wire_gpa, &mut wire[..wire_len]) {
                            loop_err =
                                Some(format!("Phase 18 failed reading Hello @ {wire_gpa:#x}"));
                            break;
                        }
                        let hs_res = agent_mutex
                            .lock()
                            .handle_guest_hello_into(&wire[..wire_len], &mut reply_buf);
                        match hs_res {
                            Ok(hs) => {
                                if !mem_view.write_gpa(wire_gpa, &reply_buf) {
                                    loop_err =
                                        Some(String::from("Phase 18 failed writing HelloAck"));
                                    break;
                                }
                                agent_handshake_ok = true;
                                agent_gen = hs.agent_gen;
                                vcpu.regs.rax = reply_buf.len() as u64;
                                vcpu.regs.rdx = dev.bochs_fb_gpa;
                                vcpu.regs.rsi = u64::from(dev.vbe.xres.max(1280));
                                continue;
                            }
                            Err(err) => {
                                loop_err = Some(format!(
                                    "Phase 18 win_agent_proto Hello rejected: {err:?}"
                                ));
                                break;
                            }
                        }
                    }
                    VTX_ZYG2_VMCALL_CHECKPOINT => {
                        work_buf_gpa = vcpu.regs.rdi;
                        hit_checkpoint = true;
                        break;
                    }
                    other => {
                        vcpu.regs.rax = 0;
                        let _ = other;
                        continue;
                    }
                }
            }
            other => {
                loop_err = Some(format!(
                    "Phase 18 BSP unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x}",
                    decoded.basic_code
                ));
                break;
            }
        }

        if let Some(next_rip) = custom_next_rip {
            let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
        } else if advance_rip {
            if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
                let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
            } else {
                loop_err = Some(format!("Phase 18 BSP invalid insn len={inst_len}"));
                break;
            }
        }
    }

    let boot_us = cpu::now_nanos().saturating_sub(wall_t0) / 1_000;
    coord.stop_ap.store(true, Ordering::SeqCst);

    let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let vcpu_snap = if hit_checkpoint {
        match vcpu.capture_snapshot_shared(ram_bytes) {
            Ok(s) => Some(s),
            Err(e) => {
                loop_err = Some(e);
                None
            }
        }
    } else {
        None
    };
    let lapic_saved = Some(VtxLapicSavedState {
        apic_id: 0,
        apic_base: dev.apic_base,
        irr: dev.irr,
        lapic: dev.lapic.snapshot_state(now_tsc),
    });
    drop(dev);
    drop(vcpu);

    if loop_err.is_none() && !hit_checkpoint {
        loop_err = Some(format!(
            "Phase 18 BSP did not reach CHECKPOINT ({exits} exits)"
        ));
    }
    *bsp_res.lock() = Some(BspOut {
        host_apic,
        exits,
        boot_us,
        agent_handshake_ok,
        agent_gen,
        work_buf_gpa,
        vcpu_snap,
        lapic_saved,
        err: loop_err,
    });
}
