use crate::cpu;
use crate::sync::SpinMutex;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::vlapic::VirtualLapic;
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{
    CR4_VMXE, EFER_LMA, EFER_LME, IoExitInfo, MSR_IA32_APIC_BASE, MSR_IA32_CSTAR, MSR_IA32_EFER,
    MSR_IA32_FMASK, MSR_IA32_FS_BASE, MSR_IA32_GS_BASE, MSR_IA32_KERNEL_GS_BASE, MSR_IA32_LSTAR,
    MSR_IA32_MISC_ENABLE, MSR_IA32_PAT, MSR_IA32_STAR, MSR_IA32_SYSENTER_CS, MSR_IA32_SYSENTER_EIP,
    MSR_IA32_SYSENTER_ESP, MSR_IA32_TSC, MsrAccessKind, MsrExitInfo, VmcallArgs, VmcsField,
    VmxExitReason, advance_guest_rip,
};
use cranos_runtime::vtx_linux_zygote::{
    PORTAL_STATUS_EACCES, PORTAL_STATUS_OK, VTX_LZ2_SHARED_WELCOME_DATA, VTX_LZ2_VMCALL_CHECKPOINT,
    VTX_LZ2_VMCALL_CONSOLE_TX, VTX_LZ2_VMCALL_PORTAL_OP, VTX_PORTAL_MAX_PATH, VtxLinuxVirtioBus,
};
use cranos_runtime::vtx_mmio::{
    GuestIrqWindowState, INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, IrqInjectAction,
    PROC_INTERRUPT_WINDOW_EXITING, PROC_NMI_WINDOW_EXITING, RFLAGS_IF_BIT, VmEntryIntrInfo,
    VtxGuestSnapshot, VtxIrqInjector, apply_mmio_load, decode_mmio_insn, extract_mmio_store,
};
use cranos_runtime::vtx_ovmf_zygote::VtxLapicSavedState;
use cranos_runtime::vtx_pci_smp_linux::{VTX_IOAPIC_MMIO_BASE, VtxVirtualIoapic};
use cranos_runtime::vtx_smp_huge::{VTX_LAPIC_MMIO_BASE, VtxSmpGuest, VtxVirtualLapic};
use cranos_runtime::vtx_virtio::VtxVirtioBlk;
use cranos_runtime::vtx_zygote::VtxSyscallMsrState;

use super::super::ept::SparseVmFramesGuard;
use super::super::smp_vm::{ParallelSmpCoreVcpu, dispatch_pio_with_regs, filter_linux_cpuid_smp};
use super::super::vmx_ops::{
    GuestSyscallMsrGuard, IrqDisableGuard, ShadowMsrMap, VTX_HLT_TIMER_WAIT_CAP_NS,
    VTX_LINUX_MAX_WALL_NS, VtxGuestRegs, vmread, vmwrite, vtx_enter_guest,
};

// ============================================================================
// Phase 20: Real Linux 6.18 2-vCPU SMP Boot + VirtIO-Console & FS Grant Portal
//           + Persistent `CRNVTXL2` Cold-Reload + Concurrent Dual CoW Clones
// ============================================================================

pub(super) struct Phase20SharedDevices {
    pub(super) bus: VtxDeviceBus,
    pub(super) blk_mmio: VtxVirtioBlk,
    pub(super) ioapic: VtxVirtualIoapic,
    pub(super) vmod: VtxLinuxVirtioBus,
}

pub(super) struct Phase20BootCheckpoint {
    pub(super) vcpu_snap: VtxGuestSnapshot,
    pub(super) syscall_msrs: VtxSyscallMsrState,
    pub(super) shadow_msrs: Vec<(u32, u64)>,
    pub(super) checkpoint_cpl: u8,
    pub(super) buf_va: u64,
    pub(super) buf_gpa: u64,
    pub(super) kernel_version: String,
    pub(super) online_cpus: String,
    pub(super) observed_cpu0: u16,
    pub(super) observed_cpu1: u16,
    pub(super) observed_cpu_back: u16,
    pub(super) base_portal_ok: bool,
    pub(super) base_portal_traversal_blocked: bool,
}

pub(super) struct Phase20WorkerOut {
    pub(super) host_apic_id: u32,
    pub(super) exits: u32,
    pub(super) vcpu_snap: Option<VtxGuestSnapshot>,
    pub(super) ckpt: Option<Phase20BootCheckpoint>,
    pub(super) error: Option<String>,
}

pub(in crate::vtx) fn syscall_msrs_to_array(s: VtxSyscallMsrState) -> [u64; 5] {
    [s.star, s.lstar, s.cstar, s.fmask, s.kernel_gs_base]
}

pub(in crate::vtx) fn syscall_msrs_from_array(a: [u64; 5]) -> VtxSyscallMsrState {
    VtxSyscallMsrState {
        star: a[0],
        lstar: a[1],
        cstar: a[2],
        fmask: a[3],
        kernel_gs_base: a[4],
    }
}

pub(in crate::vtx) fn save_smp_lapic_state(apic_id: u8) -> VtxLapicSavedState {
    VtxLapicSavedState {
        apic_id,
        apic_base: VTX_LAPIC_MMIO_BASE | 0x800 | if apic_id == 0 { 0x100 } else { 0 },
        irr: [0; 4],
        lapic: VirtualLapic::for_pc_firmware(apic_id, cpu::tsc_hz().max(1_000_000_000))
            .snapshot_state(unsafe { core::arch::x86_64::_rdtsc() }),
    }
}

impl ParallelSmpCoreVcpu {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_linux_zygote_vcpu(
        &mut self,
        apic_id: u8,
        vcpu_count: u8,
        sparse: &SparseVmFramesGuard,
        smp: &SpinMutex<VtxSmpGuest>,
        devs: &SpinMutex<Phase20SharedDevices>,
        checkpoint_hit: &AtomicBool,
        abort: &AtomicBool,
    ) -> Result<(u32, Option<VtxGuestSnapshot>, Option<Phase20BootCheckpoint>), String> {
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
            if checkpoint_hit.load(Ordering::Acquire) {
                let snap = self.capture_snapshot_shared(sparse.total_bytes())?;
                return Ok((exits, Some(snap), None));
            }
            if abort.load(Ordering::Acquire) {
                return Err(format!("Phase 20 Linux vCPU {apic_id} aborted by sibling"));
            }
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) > VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                return Err(format!(
                    "Phase 20 Linux vCPU {apic_id} exceeded wall timeout after {exits} exits at rip={rip:#x}"
                ));
            }
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;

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
                    "Phase 20 Linux vCPU {apic_id} VMLAUNCH/VMRESUME failed (status={status}, err={vm_err:?})"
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
                .map_err(|err| format!("Phase 20 vCPU {apic_id} VMREAD(Reason): {err:?}"))?
                as u32;
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                return Err(format!(
                    "Phase 20 vCPU {apic_id} VM-entry failure {:?} qual={qual:#x}",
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
                            "vCPU {apic_id} MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x}: {err:?}"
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
                        if d.blk_mmio.contains_gpa(gpa) {
                            let off = gpa - d.blk_mmio.mmio_base();
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access) as u32;
                                let eff = d.blk_mmio.mmio_write(off, width, written);
                                let gsi = d.blk_mmio.gsi();
                                d.bus.set_ioapic_irq(gsi, eff.irq_level);
                                if eff.notify_queue.is_some() {
                                    let res = d.blk_mmio.process_queue(
                                        |g, dst| sparse.read_gpa(g, dst),
                                        |g, src| sparse.write_gpa(g, src),
                                    );
                                    let lvl = res.irq_level || d.blk_mmio.irq_asserted();
                                    d.bus.set_ioapic_irq(gsi, lvl);
                                }
                            } else {
                                let val = u64::from(d.blk_mmio.mmio_read(off, width));
                                if let Some(reg) = access.reg {
                                    let old = self.regs.read_mmio_reg(reg);
                                    self.regs
                                        .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                                }
                            }
                        } else if d.vmod.contains_gpa(gpa) {
                            if access.is_write {
                                let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                                let written = extract_mmio_store(reg_val, &access) as u32;
                                let mut r = |g: u64, dst: &mut [u8]| sparse.read_gpa(g, dst);
                                let mut w = |g: u64, src: &[u8]| sparse.write_gpa(g, src);
                                let _ =
                                    d.vmod.mmio_write(gpa, width, written, true, &mut r, &mut w);
                            } else {
                                let val = u64::from(d.vmod.mmio_read(gpa));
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
                        } else if !access.is_write
                            && let Some(reg) = access.reg
                        {
                            let old = self.regs.read_mmio_reg(reg);
                            self.regs
                                .write_mmio_reg(reg, apply_mmio_load(old, 0, &access));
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
                        if checkpoint_hit.load(Ordering::Acquire) {
                            let snap = self.capture_snapshot_shared(sparse.total_bytes())?;
                            return Ok((exits, Some(snap), None));
                        }
                        return Err(format!(
                            "vCPU {apic_id} halted with IF=0 before CHECKPOINT at rip={guest_rip:#x}"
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
                        if checkpoint_hit.load(Ordering::Acquire) {
                            let snap = self.capture_snapshot_shared(sparse.total_bytes())?;
                            return Ok((exits, Some(snap), None));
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
                    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    match args.nr {
                        VTX_LZ2_VMCALL_CONSOLE_TX => {
                            let len = usize::try_from(args.arg1).unwrap_or(0).min(256);
                            let mut buf = [0u8; 256];
                            let n = sparse.read_gva_slice(guest_cr3, args.arg0, &mut buf[..len]);
                            let mut d = devs.lock();
                            let mut r = |g: u64, dst: &mut [u8]| sparse.read_gpa(g, dst);
                            let mut w = |g: u64, src: &[u8]| sparse.write_gpa(g, src);
                            let ok = d
                                .vmod
                                .submit_console_tx_ring(&buf[..n], &mut r, &mut w)
                                .is_some();
                            self.regs.rax = u64::from(ok);
                        }
                        VTX_LZ2_VMCALL_PORTAL_OP => {
                            let plen = usize::try_from(args.arg1)
                                .unwrap_or(0)
                                .min(VTX_PORTAL_MAX_PATH);
                            let mut pbuf = [0u8; VTX_PORTAL_MAX_PATH];
                            let pn = sparse.read_gva_slice(guest_cr3, args.arg0, &mut pbuf[..plen]);
                            let mut out_buf = [0u8; 64];
                            let res = {
                                let mut d = devs.lock();
                                let mut r = |g: u64, dst: &mut [u8]| sparse.read_gpa(g, dst);
                                let mut w = |g: u64, src: &[u8]| sparse.write_gpa(g, src);
                                d.vmod.submit_portal_read_ring(
                                    &pbuf[..pn],
                                    &mut out_buf,
                                    &mut r,
                                    &mut w,
                                )
                            };
                            if let Some((st, n, _)) = res {
                                if n > 0
                                    && args.arg2 != 0
                                    && let Some(out_gpa) =
                                        sparse.translate_gva(guest_cr3, args.arg2)
                                {
                                    let _ = sparse.write_gpa(out_gpa, &out_buf[..n]);
                                }
                                self.regs.rax = (u64::from(st) << 32) | (n as u64);
                            } else {
                                self.regs.rax = u64::from(PORTAL_STATUS_EACCES) << 32;
                            }
                        }
                        VTX_LZ2_VMCALL_CHECKPOINT => {
                            let next_rip =
                                advance_guest_rip(guest_rip, inst_len).ok_or_else(|| {
                                    format!("vCPU {apic_id} bad CHECKPOINT inst_len={inst_len}")
                                })?;
                            unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                                .map_err(|err| format!("vCPU {apic_id} VMWRITE(Rip): {err:?}"))?;
                            let buf_va = args.arg0;
                            let buf_gpa =
                                sparse.translate_gva(guest_cr3, buf_va).ok_or_else(|| {
                                    format!("failed translating Phase 20 buf_va={buf_va:#x}")
                                })?;
                            let ver_len = ((args.arg2 & 0xFFFF_FFFF) as usize).min(96);
                            let onl_len = ((args.arg2 >> 32) as usize).min(16);
                            let mut ver_buf = [0u8; 96];
                            let mut onl_buf = [0u8; 16];
                            let vn = sparse.read_gva_slice(
                                guest_cr3,
                                buf_va + 0x100,
                                &mut ver_buf[..ver_len],
                            );
                            let on = sparse.read_gva_slice(
                                guest_cr3,
                                buf_va + 0x180,
                                &mut onl_buf[..onl_len],
                            );
                            let kernel_version =
                                String::from_utf8_lossy(&ver_buf[..vn]).trim().into();
                            let online_cpus = String::from_utf8_lossy(&onl_buf[..on]).trim().into();

                            let mut cpu_bytes = [0u8; 6];
                            let _ =
                                sparse.read_gva_slice(guest_cr3, buf_va + 0x220, &mut cpu_bytes);
                            let observed_cpu0 = u16::from_le_bytes([cpu_bytes[0], cpu_bytes[1]]);
                            let observed_cpu1 = u16::from_le_bytes([cpu_bytes[2], cpu_bytes[3]]);
                            let observed_cpu_back =
                                u16::from_le_bytes([cpu_bytes[4], cpu_bytes[5]]);

                            let mut p_res = [0u8; 16];
                            let _ = sparse.read_gva_slice(guest_cr3, buf_va + 0x228, &mut p_res);
                            let w_ret = u64::from_le_bytes(p_res[0..8].try_into().unwrap());
                            let t_ret = u64::from_le_bytes(p_res[8..16].try_into().unwrap());
                            let mut w_data = [0u8; 32];
                            let wn = ((w_ret & 0xFFFF_FFFF) as usize).min(w_data.len());
                            let _ =
                                sparse.read_gva_slice(guest_cr3, buf_va + 0x300, &mut w_data[..wn]);
                            let base_portal_ok = (w_ret >> 32) == u64::from(PORTAL_STATUS_OK)
                                && &w_data[..wn] == VTX_LZ2_SHARED_WELCOME_DATA;
                            let base_portal_traversal_blocked =
                                (t_ret >> 32) == u64::from(PORTAL_STATUS_EACCES);

                            let cs_sel = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                            let checkpoint_cpl = (cs_sel & 3) as u8;
                            let snap = self.capture_snapshot_shared(sparse.total_bytes())?;
                            checkpoint_hit.store(true, Ordering::Release);
                            return Ok((
                                exits,
                                None,
                                Some(Phase20BootCheckpoint {
                                    vcpu_snap: snap,
                                    syscall_msrs: syscall_msrs.export_guest(),
                                    shadow_msrs: shadow_msrs.into_vec(),
                                    checkpoint_cpl,
                                    buf_va,
                                    buf_gpa,
                                    kernel_version,
                                    online_cpus,
                                    observed_cpu0,
                                    observed_cpu1,
                                    observed_cpu_back,
                                    base_portal_ok,
                                    base_portal_traversal_blocked,
                                }),
                            ));
                        }
                        _ => {
                            self.regs.rax = 0;
                        }
                    }
                }
                other => {
                    return Err(format!(
                        "Phase 20 Linux vCPU {apic_id} unexpected VM-exit {other:?} rip={guest_rip:#x} qual={qual:#x}"
                    ));
                }
            }

            let next_rip = advance_guest_rip(guest_rip, inst_len)
                .ok_or_else(|| format!("vCPU {apic_id} invalid inst_len={inst_len}"))?;
            unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
        }
        Err(format!("Phase 20 Linux vCPU {apic_id} exceeded 400k exits"))
    }
}
