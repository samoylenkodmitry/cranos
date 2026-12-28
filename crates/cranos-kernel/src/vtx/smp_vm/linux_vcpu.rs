use crate::cpu;
use crate::sync::SpinMutex;
use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{
    CR4_VMXE, EFER_LMA, EFER_LME, IoAccessSize, IoDirection, IoExitInfo, MSR_IA32_APIC_BASE,
    MSR_IA32_CSTAR, MSR_IA32_EFER, MSR_IA32_FMASK, MSR_IA32_FS_BASE, MSR_IA32_GS_BASE,
    MSR_IA32_KERNEL_GS_BASE, MSR_IA32_LSTAR, MSR_IA32_MISC_ENABLE, MSR_IA32_PAT, MSR_IA32_STAR,
    MSR_IA32_SYSENTER_CS, MSR_IA32_SYSENTER_EIP, MSR_IA32_SYSENTER_ESP, MSR_IA32_TSC,
    MsrAccessKind, MsrExitInfo, VmcallArgs, VmcsField, VmxExitReason, advance_guest_rip,
};
use cranos_runtime::vtx_mmio::{
    GuestIrqWindowState, INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, IrqInjectAction,
    PROC_INTERRUPT_WINDOW_EXITING, PROC_NMI_WINDOW_EXITING, RFLAGS_IF_BIT, VmEntryIntrInfo,
    VtxIrqInjector, apply_mmio_load, decode_mmio_insn, extract_mmio_store,
};
use cranos_runtime::vtx_pci_smp_linux::{
    VTX_IOAPIC_MMIO_BASE, VTX_PSB_VMCALL_SMP_DONE, VtxPciEcam, VtxVirtioBalloon, VtxVirtualIoapic,
};
use cranos_runtime::vtx_smp_huge::{VTX_LAPIC_MMIO_BASE, VtxSmpGuest, VtxVirtualLapic};
use cranos_runtime::vtx_virtio::VtxVirtioBlk;

use super::super::ept::SparseVmFramesGuard;
use super::super::vcpu::filter_linux_cpuid;
use super::super::vmx_ops::{
    GuestSyscallMsrGuard, IrqDisableGuard, ShadowMsrMap, VTX_HLT_TIMER_WAIT_CAP_NS,
    VTX_LINUX_MAX_WALL_NS, VtxGuestRegs, vmread, vmwrite, vtx_enter_guest,
};
use super::core_vcpu::ParallelSmpCoreVcpu;

pub(in crate::vtx) fn filter_linux_cpuid_smp(
    leaf: u32,
    subleaf: u32,
    apic_id: u8,
    vcpu_count: u8,
) -> (u64, u64, u64, u64) {
    let (mut eax, mut ebx, ecx, mut edx) = filter_linux_cpuid(leaf, subleaf);
    if leaf == 1 {
        ebx = (ebx & 0x0000_FFFF) | (u64::from(vcpu_count) << 16) | (u64::from(apic_id) << 24);
        edx |= (1 << 9) | (1 << 28); // APIC + HTT
    } else if leaf == 4 && (eax & 0x1F) != 0 {
        eax = (eax & 0x03FF_FFFF) | (u64::from(vcpu_count.saturating_sub(1)) << 26);
    } else if leaf == 0x8000_0008 {
        return (
            eax,
            ebx,
            (ecx & !0xFF) | u64::from(vcpu_count.saturating_sub(1)),
            edx,
        );
    }
    (eax, ebx, ecx, edx)
}

pub(super) struct SmpLinuxSharedDevices {
    pub(super) bus: VtxDeviceBus,
    pub(super) blk: VtxVirtioBlk,
    pub(super) balloon: VtxVirtioBalloon,
    pub(super) ioapic: VtxVirtualIoapic,
    pub(super) ecam: VtxPciEcam,
    pub(super) balloon_mmio_accesses: u32,
}

pub(in crate::vtx) fn dispatch_pio_with_regs(
    regs: &mut VtxGuestRegs,
    bus: &mut VtxDeviceBus,
    io: IoExitInfo,
) {
    let width: u8 = match io.size {
        IoAccessSize::Byte1 => 1,
        IoAccessSize::Word2 => 2,
        IoAccessSize::Dword4 => 4,
    };
    match io.direction {
        IoDirection::Out => {
            if io.is_string {
                return;
            }
            let mask = match io.size {
                IoAccessSize::Byte1 => 0xFF,
                IoAccessSize::Word2 => 0xFFFF,
                IoAccessSize::Dword4 => 0xFFFF_FFFF,
            };
            bus.pio_out(io.port, width, (regs.rax & mask) as u32);
        }
        IoDirection::In => {
            if io.is_string {
                return;
            }
            let val = u64::from(bus.pio_in(io.port, width));
            match io.size {
                IoAccessSize::Byte1 => regs.rax = (regs.rax & !0xFF) | (val & 0xFF),
                IoAccessSize::Word2 => regs.rax = (regs.rax & !0xFFFF) | (val & 0xFFFF),
                IoAccessSize::Dword4 => regs.rax = val & 0xFFFF_FFFF,
            }
        }
    }
}

impl ParallelSmpCoreVcpu {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_linux_smp_vcpu(
        &mut self,
        apic_id: u8,
        vcpu_count: u8,
        sparse: &SparseVmFramesGuard,
        smp: &SpinMutex<VtxSmpGuest>,
        devs: &SpinMutex<SmpLinuxSharedDevices>,
        smp_done: &AtomicBool,
        abort: &AtomicBool,
    ) -> Result<(u32, Option<VmcallArgs>, String), String> {
        let irq_guard = IrqDisableGuard::acquire();
        let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
        let mut shadow_msrs = ShadowMsrMap::new();
        let mut pic_injector = VtxIrqInjector::new();
        let start_ns = cpu::now_nanos();
        let mut last_ns = start_ns;
        let mut exits = 0u32;
        let mut intr_exits = 0u32;
        let mut pending_lapic_vec: Option<u8> = None;

        while exits < 400_000 {
            if smp_done.load(Ordering::Acquire) {
                return Ok((exits, None, String::new()));
            }
            if abort.load(Ordering::Acquire) {
                return Err(format!("Linux SMP vCPU {apic_id} aborted by sibling"));
            }
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) > VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                return Err(format!(
                    "Linux SMP vCPU {apic_id} exceeded wall timeout after {exits} exits at rip={rip:#x}"
                ));
            }
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;

            // Advance per-vCPU LAPIC timer (100 MHz scaled ticks) and BSP legacy PIC/PIT/COM1.
            {
                let mut g = smp.lock();
                if let Some(v) = g.vcpu_mut(apic_id) {
                    let _ = v.lapic.advance_timer(elapsed / 10);
                }
                if pending_lapic_vec.is_none() {
                    pending_lapic_vec = g.pop_pending_irq(apic_id);
                }
            }
            if apic_id == 0 {
                devs.lock().bus.poll_interrupts(elapsed, &mut pic_injector);
            }

            let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
            let intr_state =
                unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0) as u32;
            let blocked = (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) != 0;
            let if_enabled = (rflags & RFLAGS_IF_BIT) != 0;

            if let Some(vec) = pending_lapic_vec {
                if if_enabled && !blocked {
                    let info = VmEntryIntrInfo::external_irq(vec)
                        .map_err(|err| format!("vCPU {apic_id} invalid vec {vec:#x}: {err:?}"))?
                        .encode();
                    unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(info)) }
                        .map_err(|err| format!("vCPU {apic_id} VMWRITE(IntrInfo): {err:?}"))?;
                    self.set_window_bits(0)?;
                    pending_lapic_vec = None;
                } else {
                    self.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
                }
            } else if apic_id == 0 {
                let win = GuestIrqWindowState {
                    guest_rflags: rflags,
                    interruptibility_state: intr_state,
                    activity_state: unsafe { vmread(VmcsField::GuestActivityState) }.unwrap_or(0)
                        as u32,
                };
                match pic_injector.next_action(win) {
                    IrqInjectAction::None => self.set_window_bits(0)?,
                    IrqInjectAction::Inject {
                        info,
                        more_pending_window_bits,
                    } => {
                        unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(info.encode())) }
                            .map_err(|err| format!("vCPU 0 VMWRITE(PIC IntrInfo): {err:?}"))?;
                        self.set_window_bits(more_pending_window_bits)?;
                    }
                    IrqInjectAction::RequestInterruptWindow => {
                        self.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
                    }
                    IrqInjectAction::RequestNmiWindow => {
                        self.set_window_bits(PROC_NMI_WINDOW_EXITING)?;
                    }
                }
            } else {
                self.set_window_bits(0)?;
            }

            syscall_msrs.load_guest();
            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            syscall_msrs.save_guest_and_restore_host();
            if status != 0 {
                let vm_err = if status == 2 {
                    unsafe { vmread(VmcsField::VmInstructionError) }.ok()
                } else {
                    None
                };
                return Err(format!(
                    "Linux SMP vCPU {apic_id} VMLAUNCH/VMRESUME failed (status={status}, err={vm_err:?})"
                ));
            }
            self.launched = true;

            let raw_vec = unsafe { vmread(VmcsField::IdtVectoringInfo) }.unwrap_or(0) as u32;
            if let Some(aborted) = VmEntryIntrInfo::decode(raw_vec) {
                if aborted.vector >= 0x30 {
                    if pending_lapic_vec.is_none() {
                        pending_lapic_vec = Some(aborted.vector);
                    } else {
                        smp.lock().requeue_aborted_irq(apic_id, aborted.vector);
                    }
                } else if apic_id == 0 {
                    pic_injector.requeue_aborted_injection(aborted);
                }
            }

            let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }
                .map_err(|err| format!("Linux SMP vCPU {apic_id} VMREAD(Reason): {err:?}"))?
                as u32;
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                return Err(format!(
                    "Linux SMP vCPU {apic_id} VM-entry failure {:?} qual={qual:#x}",
                    decoded.reason
                ));
            }
            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= 1_000_000 {
                    return Err(format!("vCPU {apic_id} excessive ExternalInterrupt exits"));
                }
                continue;
            }

            exits += 1;
            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => continue,
                VmxExitReason::VmxPreemptionTimerExpired => {
                    if self.preempt_ticks != 0 {
                        let _ = unsafe {
                            vmwrite(VmcsField::VmxPreemptionTimerValue, self.preempt_ticks)
                        };
                    }
                    continue;
                }
                VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
                VmxExitReason::Cpuid => {
                    let (eax, ebx, ecx, edx) = filter_linux_cpuid_smp(
                        self.regs.rax as u32,
                        self.regs.rcx as u32,
                        apic_id,
                        vcpu_count,
                    );
                    self.regs.rax = eax;
                    self.regs.rbx = ebx;
                    self.regs.rcx = ecx;
                    self.regs.rdx = edx;
                }
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        return Err(format!("vCPU {apic_id} invalid IO qual={qual:#x}"));
                    };
                    let mut d = devs.lock();
                    dispatch_pio_with_regs(&mut self.regs, &mut d.bus, io);
                    if d.bus.reset_requested() {
                        return Err(format!("vCPU {apic_id} unexpected Linux guest reset"));
                    }
                }
                VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                    let Some(msr_info) = MsrExitInfo::decode(
                        decoded.reason,
                        self.regs.rcx,
                        self.regs.rax,
                        self.regs.rdx,
                    ) else {
                        return Err(format!("vCPU {apic_id} invalid MSR exit"));
                    };
                    match msr_info.kind {
                        MsrAccessKind::Rdmsr => {
                            let val = match msr_info.msr {
                                MSR_IA32_EFER => {
                                    unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0)
                                }
                                MSR_IA32_PAT => {
                                    unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(0)
                                }
                                MSR_IA32_FS_BASE => {
                                    unsafe { vmread(VmcsField::GuestFsBase) }.unwrap_or(0)
                                }
                                MSR_IA32_GS_BASE => {
                                    unsafe { vmread(VmcsField::GuestGsBase) }.unwrap_or(0)
                                }
                                MSR_IA32_SYSENTER_CS => {
                                    unsafe { vmread(VmcsField::GuestSysenterCs) }.unwrap_or(0)
                                }
                                MSR_IA32_SYSENTER_ESP => {
                                    unsafe { vmread(VmcsField::GuestSysenterEsp) }.unwrap_or(0)
                                }
                                MSR_IA32_SYSENTER_EIP => {
                                    unsafe { vmread(VmcsField::GuestSysenterEip) }.unwrap_or(0)
                                }
                                MSR_IA32_STAR => syscall_msrs.guest_star,
                                MSR_IA32_LSTAR => syscall_msrs.guest_lstar,
                                MSR_IA32_CSTAR => syscall_msrs.guest_cstar,
                                MSR_IA32_FMASK => syscall_msrs.guest_fmask,
                                MSR_IA32_KERNEL_GS_BASE => syscall_msrs.guest_kernel_gs_base,
                                MSR_IA32_TSC => unsafe { core::arch::x86_64::_rdtsc() },
                                MSR_IA32_APIC_BASE => {
                                    VTX_LAPIC_MMIO_BASE
                                        | 0x800
                                        | if apic_id == 0 { 0x100 } else { 0 }
                                }
                                MSR_IA32_MISC_ENABLE => {
                                    shadow_msrs.get(&msr_info.msr).copied().unwrap_or(0x1)
                                }
                                _ => shadow_msrs.get(&msr_info.msr).copied().unwrap_or(0),
                            };
                            let (lo, hi) = MsrExitInfo::split_msr_value(val);
                            self.regs.rax = lo;
                            self.regs.rdx = hi;
                        }
                        MsrAccessKind::Wrmsr => {
                            let val = msr_info.write_value.unwrap_or(0);
                            match msr_info.msr {
                                MSR_IA32_EFER => {
                                    // Preserve architectural LMA = (CR0.PG && EFER.LME) so 64-bit
                                    // secondary CPU writes to EFER never violate VM-entry checks!
                                    let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                                    let eff = if (cr0 & (1 << 31)) != 0 && (val & EFER_LME) != 0 {
                                        val | EFER_LMA
                                    } else {
                                        val & !EFER_LMA
                                    };
                                    let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
                                }
                                MSR_IA32_PAT => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
                                }
                                MSR_IA32_FS_BASE => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestFsBase, val) };
                                }
                                MSR_IA32_GS_BASE => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestGsBase, val) };
                                }
                                MSR_IA32_SYSENTER_CS => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestSysenterCs, val) };
                                }
                                MSR_IA32_SYSENTER_ESP => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestSysenterEsp, val) };
                                }
                                MSR_IA32_SYSENTER_EIP => {
                                    let _ = unsafe { vmwrite(VmcsField::GuestSysenterEip, val) };
                                }
                                MSR_IA32_STAR => syscall_msrs.guest_star = val,
                                MSR_IA32_LSTAR => syscall_msrs.guest_lstar = val,
                                MSR_IA32_CSTAR => syscall_msrs.guest_cstar = val,
                                MSR_IA32_FMASK => syscall_msrs.guest_fmask = val,
                                MSR_IA32_KERNEL_GS_BASE => syscall_msrs.guest_kernel_gs_base = val,
                                MSR_IA32_APIC_BASE => {}
                                _ => {
                                    shadow_msrs.insert(msr_info.msr, val);
                                }
                            }
                        }
                    }
                }
                VmxExitReason::CrAccess => {
                    let cr_num = (qual & 0xF) as u8;
                    let access_type = ((qual >> 4) & 0x3) as u8;
                    let gpr = ((qual >> 8) & 0xF) as u8;
                    if cr_num == 4 && access_type == 0 {
                        let raw_val = self.read_gpr_by_index(gpr);
                        let hw_cr4 = (raw_val | CR4_VMXE) & self.caps.cr4_fixed1;
                        unsafe {
                            let _ = vmwrite(VmcsField::GuestCr4, hw_cr4);
                            let _ = vmwrite(VmcsField::Cr4ReadShadow, raw_val & !CR4_VMXE);
                        }
                    } else if cr_num == 4 && access_type == 1 {
                        let shadow = unsafe { vmread(VmcsField::Cr4ReadShadow) }.unwrap_or(0);
                        self.write_gpr_by_index(gpr, shadow);
                    } else {
                        return Err(format!(
                            "vCPU {apic_id} unsupported CR access qual={qual:#x} rip={guest_rip:#x}"
                        ));
                    }
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    let mut insn_buf = [0u8; 15];
                    let n = sparse.read_gva_slice(guest_cr3, guest_rip, &mut insn_buf);
                    let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
                        format!(
                            "vCPU {apic_id} MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x} n={n}: {err:?}"
                        )
                    })?;
                    let width = access.width.bytes() as u8;

                    if VtxVirtualLapic::contains_gpa(gpa) {
                        let off = gpa - VTX_LAPIC_MMIO_BASE;
                        if access.is_write {
                            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                            let written = extract_mmio_store(reg_val, &access) as u32;
                            let _ = smp.lock().mmio_write(apic_id, off, written);
                        } else {
                            let val = u64::from(smp.lock().mmio_read(apic_id, off));
                            if let Some(reg) = access.reg {
                                let old = self.regs.read_mmio_reg(reg);
                                self.regs
                                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                            }
                        }
                    } else {
                        let mut d = devs.lock();
                        if d.blk.contains_gpa(gpa) {
                            let off = gpa - d.blk.mmio_base();
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access) as u32;
                                let eff = d.blk.mmio_write(off, width, written);
                                let gsi = d.blk.gsi();
                                d.bus.set_ioapic_irq(gsi, eff.irq_level);
                                if eff.notify_queue.is_some() {
                                    let res = d.blk.process_queue(
                                        |g, dst| sparse.read_gpa(g, dst),
                                        |g, src| sparse.write_gpa(g, src),
                                    );
                                    let lvl = res.irq_level || d.blk.irq_asserted();
                                    d.bus.set_ioapic_irq(gsi, lvl);
                                }
                            } else {
                                let val = u64::from(d.blk.mmio_read(off, width));
                                if let Some(reg) = access.reg {
                                    let old = self.regs.read_mmio_reg(reg);
                                    self.regs
                                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                                }
                            }
                        } else if d.balloon.contains_gpa(gpa) {
                            d.balloon_mmio_accesses = d.balloon_mmio_accesses.saturating_add(1);
                            let off = gpa - d.balloon.mmio_base();
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access) as u32;
                                let eff = d.balloon.mmio_write(off, width, written);
                                let gsi = d.balloon.gsi();
                                d.bus.set_ioapic_irq(gsi, eff.irq_level);
                            } else {
                                let val = u64::from(d.balloon.mmio_read(off, width));
                                if let Some(reg) = access.reg {
                                    let old = self.regs.read_mmio_reg(reg);
                                    self.regs
                                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                                }
                            }
                        } else if VtxVirtualIoapic::contains_gpa(gpa) {
                            let off = gpa - VTX_IOAPIC_MMIO_BASE;
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access) as u32;
                                d.ioapic.mmio_write(off, written);
                            } else {
                                let val = u64::from(d.ioapic.mmio_read(off));
                                if let Some(reg) = access.reg {
                                    let old = self.regs.read_mmio_reg(reg);
                                    self.regs
                                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                                }
                            }
                        } else if d.ecam.contains_gpa(gpa) {
                            let off = gpa - d.ecam.base_gpa();
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access) as u32;
                                d.ecam.mmio_write(off, width, written);
                            } else {
                                let val = u64::from(d.ecam.mmio_read(off, width));
                                if let Some(reg) = access.reg {
                                    let old = self.regs.read_mmio_reg(reg);
                                    self.regs
                                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                                }
                            }
                        } else if d.bus.handles_mmio(gpa) {
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access);
                                d.bus.mmio_write(gpa, width, written);
                            } else {
                                let val = d.bus.mmio_read(gpa, width).unwrap_or(0);
                                if let Some(reg) = access.reg {
                                    let old = self.regs.read_mmio_reg(reg);
                                    self.regs
                                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                                }
                            }
                        } else {
                            // Gracefully ignore unmapped probe MMIO (e.g. legacy virtio slots) by returning 0!
                            if !access.is_write
                                && let Some(reg) = access.reg
                            {
                                let old = self.regs.read_mmio_reg(reg);
                                self.regs
                                    .write_mmio_reg(reg, apply_mmio_load(old, 0, &access));
                            }
                        }
                    }

                    let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32)
                        .ok_or_else(|| format!("vCPU {apic_id} invalid MMIO insn_len"))?;
                    unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                        .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
                    continue;
                }
                VmxExitReason::Hlt => {
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    if (rflags & RFLAGS_IF_BIT) == 0 {
                        // Permanent HLT (e.g. panic or shutdown): break cleanly if done.
                        if smp_done.load(Ordering::Acquire) {
                            return Ok((exits, None, String::new()));
                        }
                        return Err(format!(
                            "vCPU {apic_id} halted with IF=0 before SMP_DONE at rip={guest_rip:#x}"
                        ));
                    }
                    let next_rip = advance_guest_rip(guest_rip, inst_len)
                        .ok_or_else(|| format!("vCPU {apic_id} invalid HLT inst_len={inst_len}"))?;
                    unsafe {
                        vmwrite(VmcsField::GuestRip, next_rip)
                            .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
                        let is = vmread(VmcsField::GuestInterruptibilityState).unwrap_or(0);
                        let _ = vmwrite(
                            VmcsField::GuestInterruptibilityState,
                            is & !u64::from(INTR_BLOCK_STI),
                        );
                    }
                    if pending_lapic_vec.is_some() || (apic_id == 0 && pic_injector.has_pending()) {
                        continue;
                    }
                    smp.lock().mark_halted(apic_id);
                    let wait_t0 = cpu::now_nanos();
                    let mut wait_last = wait_t0;
                    loop {
                        if smp_done.load(Ordering::Acquire) {
                            return Ok((exits, None, String::new()));
                        }
                        if abort.load(Ordering::Acquire) {
                            return Err(format!("vCPU {apic_id} aborted during HLT"));
                        }
                        let t_now = cpu::now_nanos();
                        let dt = t_now.saturating_sub(wait_last);
                        if dt >= 2_000 {
                            wait_last = t_now;
                            {
                                let mut g = smp.lock();
                                if let Some(v) = g.vcpu_mut(apic_id) {
                                    let _ = v.lapic.advance_timer(dt / 10);
                                }
                                if let Some(vec) = g.pop_pending_irq(apic_id) {
                                    pending_lapic_vec = Some(vec);
                                    break;
                                }
                            }
                            if apic_id == 0 {
                                devs.lock().bus.poll_interrupts(dt, &mut pic_injector);
                                if pic_injector.has_pending() {
                                    break;
                                }
                            }
                        } else if let Some(vec) = smp.lock().pop_pending_irq(apic_id) {
                            pending_lapic_vec = Some(vec);
                            break;
                        }
                        if t_now.saturating_sub(wait_t0) >= VTX_HLT_TIMER_WAIT_CAP_NS {
                            break;
                        }
                        core::hint::spin_loop();
                    }
                    last_ns = cpu::now_nanos();
                    continue;
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    if args.nr == VTX_PSB_VMCALL_SMP_DONE {
                        let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                        let len = usize::try_from(args.arg2).unwrap_or(0).min(16);
                        let mut online_buf = [0u8; 16];
                        let n = if len > 0 {
                            sparse.read_gva_slice(guest_cr3, args.arg0, &mut online_buf[..len])
                        } else {
                            0
                        };
                        let online_str = String::from_utf8_lossy(&online_buf[..n]).into_owned();
                        smp_done.store(true, Ordering::Release);
                        return Ok((exits, Some(args), online_str));
                    }
                    self.regs.rax = 0;
                }
                other => {
                    return Err(format!(
                        "Linux SMP vCPU {apic_id} unexpected VM-exit {other:?} rip={guest_rip:#x} qual={qual:#x}"
                    ));
                }
            }

            let next_rip = advance_guest_rip(guest_rip, inst_len)
                .ok_or_else(|| format!("vCPU {apic_id} invalid inst_len={inst_len}"))?;
            unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
        }
        Err(format!("Linux SMP vCPU {apic_id} exceeded 400k exits"))
    }
}

pub(super) struct LinuxSmpWorkerOutcome {
    pub(super) host_apic_id: u32,
    pub(super) vpid: u16,
    pub(super) exits: u32,
    pub(super) done_args: Option<VmcallArgs>,
    pub(super) online_cpus: String,
    pub(super) error: Option<String>,
}
