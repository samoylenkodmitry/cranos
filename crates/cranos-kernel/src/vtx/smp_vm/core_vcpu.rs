use crate::sync::SpinMutex;
use crate::{cpu, idt};
use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::vtx_ept::{
    MSR_IA32_APIC_BASE, MSR_IA32_EFER, MSR_IA32_PAT, MSR_IA32_VMX_MISC, MsrAccessKind, MsrExitInfo,
    PIN_VMX_PREEMPTION_TIMER, PROC_PAUSE_EXITING, VmcallArgs, VmcsField, VmcsGuestState,
    VmcsPlanParams, VmcsRunConfig, VmxCapabilities, VmxExitReason, advance_guest_rip,
};
use cranos_runtime::vtx_mmio::{
    INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, PROC_INTERRUPT_WINDOW_EXITING, PROC_NMI_WINDOW_EXITING,
    RFLAGS_IF_BIT, VmEntryIntrInfo, apply_mmio_load, decode_mmio_insn, extract_mmio_store,
};
use cranos_runtime::vtx_smp_huge::{
    VTX_LAPIC_MMIO_BASE, VTX_SH_VMCALL_DONE, VtxSmpGuest, VtxVirtualLapic,
};
use cranos_runtime::vtx_virtio_dual_os::VtxVirtioModernBus;

use super::super::vmx_ops::{
    InveptKind, InvvpidKind, IrqDisableGuard, VmxRegion, VmxRootGuard, VtxGuestRegs, allocate_vpid,
    capture_host_state, invept, invvpid, release_vpid_after_invvpid, vmclear, vmptrld, vmread,
    vmwrite, vtx_enter_guest,
};

// ============================================================================
// Simultaneous Multi-Core AP SMP + 2 MiB EPT Hugepage Lazy CoW Proof (`POST /vm/vtx_smp_huge_probe`)
// ============================================================================

pub(in crate::vtx) struct ParallelSmpCoreVcpu {
    pub(in crate::vtx) caps: VmxCapabilities,
    pub(in crate::vtx) root: VmxRootGuard,
    pub(in crate::vtx) vmcs_region: VmxRegion,
    pub(in crate::vtx) shared_eptp: u64,
    pub(in crate::vtx) shared_ram_hpa: u64,
    pub(in crate::vtx) shared_ram_bytes: usize,
    pub(in crate::vtx) vpid: u16,
    pub(in crate::vtx) regs: VtxGuestRegs,
    pub(in crate::vtx) base_proc_based: u32,
    pub(in crate::vtx) cur_proc_based: u32,
    pub(in crate::vtx) preempt_ticks: u64,
    pub(in crate::vtx) vmcs_loaded: bool,
    pub(in crate::vtx) launched: bool,
}

impl ParallelSmpCoreVcpu {
    pub(in crate::vtx) fn enter_root(
        caps: VmxCapabilities,
        shared_eptp: u64,
        shared_ram_hpa: u64,
        shared_ram_bytes: usize,
    ) -> Result<Self, String> {
        let root = VmxRootGuard::enter(caps)?;
        let vmcs_region = VmxRegion::new(caps.vmcs_revision_id)?;
        let vpid = if caps.can_use_vpid() {
            allocate_vpid().unwrap_or(0)
        } else {
            0
        };
        Ok(Self {
            caps,
            root,
            vmcs_region,
            shared_eptp,
            shared_ram_hpa,
            shared_ram_bytes,
            vpid,
            regs: VtxGuestRegs::default(),
            base_proc_based: 0,
            cur_proc_based: 0,
            preempt_ticks: 0,
            vmcs_loaded: false,
            launched: false,
        })
    }

    pub(in crate::vtx) fn load_guest(&mut self, guest: VmcsGuestState) -> Result<(), String> {
        let host = capture_host_state(
            self.root.vmx_cr0,
            self.root.vmx_cr4,
            &self.root.saved_gdtr,
            &self.root.saved_idtr,
        )?;
        let run_cfg = VmcsRunConfig::build(
            &self.caps,
            VmcsPlanParams {
                guest_mode: guest.mode,
                ept_pointer: self.shared_eptp,
                requested_vpid: self.vpid,
                use_io_bitmaps: false,
                use_msr_bitmaps: false,
                host_cr0: host.cr0,
                host_cr4: host.cr4,
                guest_cr0: guest.cr0,
                guest_cr4: guest.cr4,
            },
            host,
            guest,
        )
        .map_err(|err| format!("parallel SMP VMCS build failed: {err:?}"))?;

        let writes = run_cfg.field_writes();
        let eff_vpid = run_cfg.controls.vpid;
        if eff_vpid == 0 && self.vpid != 0 {
            release_vpid_after_invvpid(self.vpid);
            self.vpid = 0;
        }
        unsafe { vmclear(self.vmcs_region.phys_addr()) }
            .map_err(|err| format!("parallel SMP VMCLEAR failed: {err:?}"))?;
        unsafe { vmptrld(self.vmcs_region.phys_addr()) }
            .map_err(|err| format!("parallel SMP VMPTRLD failed: {err:?}"))?;
        self.vmcs_loaded = true;
        self.launched = false;

        for (field, value) in writes {
            unsafe { vmwrite(field, value) }
                .map_err(|err| format!("parallel SMP VMWRITE({field:?}) failed: {err:?}"))?;
        }

        self.base_proc_based = run_cfg.controls.proc_based
            & !(PROC_INTERRUPT_WINDOW_EXITING | PROC_NMI_WINDOW_EXITING);
        self.cur_proc_based = run_cfg.controls.proc_based;

        // Enable a short ~50 us VMX preemption timer so cross-core IPIs inject promptly even if
        // this vCPU is running a tight `lock xadd` or `pause` loop on its physical core.
        if self.caps.pinbased.allows_one(PIN_VMX_PREEMPTION_TIMER) {
            let misc = idt::safe_rdmsr_local(MSR_IA32_VMX_MISC).unwrap_or(5);
            let rate = (misc & 0x1F) as u32;
            let tsc_per_50us = (cpu::tsc_hz() / 20_000).max(50_000);
            let ticks = (tsc_per_50us >> rate).clamp(512, 0x0FFF_FFFF);
            let pin = unsafe { vmread(VmcsField::PinBasedVmExecControls) }
                .map_err(|err| format!("parallel SMP VMREAD(PinBased) failed: {err:?}"))?;
            let new_pin = pin | u64::from(PIN_VMX_PREEMPTION_TIMER);
            unsafe {
                vmwrite(VmcsField::PinBasedVmExecControls, new_pin)
                    .map_err(|err| format!("parallel SMP VMWRITE(PinBased) failed: {err:?}"))?;
                vmwrite(VmcsField::VmxPreemptionTimerValue, ticks)
                    .map_err(|err| format!("parallel SMP VMWRITE(PreemptTimer) failed: {err:?}"))?;
            }
            self.preempt_ticks = ticks;
            if self.caps.procbased.allows_zero(PROC_PAUSE_EXITING) {
                self.base_proc_based &= !PROC_PAUSE_EXITING;
                self.set_window_bits(0)?;
            }
        }

        if self.caps.invept_single_context {
            unsafe { invept(InveptKind::SingleContext, self.shared_eptp) }
                .map_err(|err| format!("parallel SMP INVEPT(single) failed: {err:?}"))?;
        } else if self.caps.invept_all_context {
            unsafe { invept(InveptKind::AllContext, 0) }
                .map_err(|err| format!("parallel SMP INVEPT(all) failed: {err:?}"))?;
        }
        if self.vpid != 0 {
            if self.caps.invvpid_single_context {
                unsafe { invvpid(InvvpidKind::SingleContext, self.vpid, 0) }
                    .map_err(|err| format!("parallel SMP INVVPID(single) failed: {err:?}"))?;
            } else if self.caps.invvpid_all_context {
                unsafe { invvpid(InvvpidKind::AllContext, 0, 0) }
                    .map_err(|err| format!("parallel SMP INVVPID(all) failed: {err:?}"))?;
            }
        }
        Ok(())
    }

    pub(in crate::vtx) fn set_window_bits(&mut self, bits: u32) -> Result<(), String> {
        let allowed_bits = bits & self.caps.procbased.allowed_1;
        let desired = self.base_proc_based | allowed_bits;
        if desired != self.cur_proc_based {
            unsafe { vmwrite(VmcsField::ProcBasedVmExecControls, u64::from(desired)) }
                .map_err(|err| format!("parallel SMP VMWRITE(ProcBased) failed: {err:?}"))?;
            self.cur_proc_based = desired;
        }
        Ok(())
    }

    pub(in crate::vtx) fn read_shared_ram_insn(&self, rip: u64, dst: &mut [u8; 15]) -> usize {
        if rip >= self.shared_ram_bytes as u64 {
            return 0;
        }
        let avail = (self.shared_ram_bytes - rip as usize).min(dst.len());
        unsafe {
            core::ptr::copy_nonoverlapping(
                (self.shared_ram_hpa + rip) as *const u8,
                dst.as_mut_ptr(),
                avail,
            );
        }
        avail
    }

    pub(in crate::vtx) fn run_until_done(
        &mut self,
        apic_id: u8,
        smp: &SpinMutex<VtxSmpGuest>,
        abort: &AtomicBool,
    ) -> Result<(u32, VmcallArgs), String> {
        self.run_until_done_with_vmod(apic_id, smp, None, VTX_SH_VMCALL_DONE, abort)
    }

    pub(in crate::vtx) fn run_until_done_with_vmod(
        &mut self,
        apic_id: u8,
        smp: &SpinMutex<VtxSmpGuest>,
        vmod_bus: Option<&SpinMutex<VtxVirtioModernBus>>,
        done_vmcall: u64,
        abort: &AtomicBool,
    ) -> Result<(u32, VmcallArgs), String> {
        let irq_guard = IrqDisableGuard::acquire();
        let start_ns = cpu::now_nanos();
        let mut exits = 0u32;
        let mut intr_exits = 0u32;
        let mut pending_vec: Option<u8> = None;

        while exits < 20_000 {
            if abort.load(Ordering::Acquire) {
                return Err(format!("vCPU {apic_id} aborted by sibling failure"));
            }
            if cpu::now_nanos().saturating_sub(start_ns) > 5_000_000_000 {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                return Err(format!(
                    "vCPU {apic_id} timed out after {exits} exits at rip={rip:#x}"
                ));
            }

            if pending_vec.is_none() {
                pending_vec = smp.lock().pop_pending_irq(apic_id);
            }
            if let Some(vec) = pending_vec {
                let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                let intr_state =
                    unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0) as u32;
                let blocked = (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) != 0;
                if (rflags & RFLAGS_IF_BIT) != 0 && !blocked {
                    let info = VmEntryIntrInfo::external_irq(vec)
                        .map_err(|err| format!("vCPU {apic_id} invalid IRQ vec {vec:#x}: {err:?}"))?
                        .encode();
                    unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(info)) }.map_err(
                        |err| format!("vCPU {apic_id} VMWRITE(IntrInfo) failed: {err:?}"),
                    )?;
                    self.set_window_bits(0)?;
                    pending_vec = None;
                } else {
                    self.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
                }
            } else {
                self.set_window_bits(0)?;
            }

            let status = unsafe {
                vtx_enter_guest(
                    &mut self.regs as *mut VtxGuestRegs,
                    u64::from(self.launched),
                )
            };
            if status != 0 {
                let vm_err = if status == 2 {
                    unsafe { vmread(VmcsField::VmInstructionError) }.ok()
                } else {
                    None
                };
                return Err(format!(
                    "vCPU {apic_id} VMLAUNCH/VMRESUME failed (status={status}, vm_err={vm_err:?})"
                ));
            }
            self.launched = true;

            let raw_vec = unsafe { vmread(VmcsField::IdtVectoringInfo) }.unwrap_or(0) as u32;
            if let Some(aborted) = VmEntryIntrInfo::decode(raw_vec) {
                if pending_vec.is_none() {
                    pending_vec = Some(aborted.vector);
                } else {
                    smp.lock().requeue_aborted_irq(apic_id, aborted.vector);
                }
            }

            let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }
                .map_err(|err| format!("vCPU {apic_id} VMREAD(VmExitReason): {err:?}"))?
                as u32;
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                return Err(format!(
                    "vCPU {apic_id} VM-entry failure {:?} qual={qual:#x}",
                    decoded.reason
                ));
            }
            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= 100_000 {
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
                VmxExitReason::Pause => {}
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
                                MSR_IA32_APIC_BASE => {
                                    VTX_LAPIC_MMIO_BASE
                                        | 0x800
                                        | if apic_id == 0 { 0x100 } else { 0 }
                                }
                                _ => 0,
                            };
                            let (lo, hi) = MsrExitInfo::split_msr_value(val);
                            self.regs.rax = lo;
                            self.regs.rdx = hi;
                        }
                        MsrAccessKind::Wrmsr => {
                            let val = msr_info.write_value.unwrap_or(0);
                            if msr_info.msr == MSR_IA32_EFER {
                                let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, val) };
                            } else if msr_info.msr == MSR_IA32_PAT {
                                let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
                            }
                        }
                    }
                }
                VmxExitReason::EptViolation => {
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let mut insn_buf = [0u8; 15];
                    let n = self.read_shared_ram_insn(guest_rip, &mut insn_buf);
                    let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
                        format!(
                            "vCPU {apic_id} MMIO decode failed rip={guest_rip:#x} gpa={gpa:#x}: {err:?}"
                        )
                    })?;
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
                    } else if let Some(bus_lock) = vmod_bus {
                        let ram_hpa = self.shared_ram_hpa;
                        let ram_len = self.shared_ram_bytes;
                        let mut read_gpa = |g: u64, dst: &mut [u8]| -> bool {
                            let s = g as usize;
                            if s.checked_add(dst.len()).is_none_or(|e| e > ram_len) {
                                return false;
                            }
                            unsafe {
                                core::ptr::copy_nonoverlapping(
                                    (ram_hpa + g) as *const u8,
                                    dst.as_mut_ptr(),
                                    dst.len(),
                                );
                            }
                            true
                        };
                        let mut write_gpa = |g: u64, src: &[u8]| -> bool {
                            let s = g as usize;
                            if s.checked_add(src.len()).is_none_or(|e| e > ram_len) {
                                return false;
                            }
                            unsafe {
                                core::ptr::copy_nonoverlapping(
                                    src.as_ptr(),
                                    (ram_hpa + g) as *mut u8,
                                    src.len(),
                                );
                            }
                            true
                        };
                        let mut bus = bus_lock.lock();
                        if !bus.contains_gpa(gpa) {
                            return Err(format!(
                                "vCPU {apic_id} unexpected EPT violation gpa={gpa:#x} rip={guest_rip:#x}"
                            ));
                        }
                        if access.is_write {
                            let reg_val = access.reg.map_or(0, |r| self.regs.read_mmio_reg(r));
                            let written = extract_mmio_store(reg_val, &access) as u32;
                            let delivs = bus.mmio_write(
                                gpa,
                                access.width.bytes(),
                                written,
                                true,
                                &mut read_gpa,
                                &mut write_gpa,
                            );
                            drop(bus);
                            for deliv in delivs.into_iter().flatten() {
                                if let Some(target) = smp.lock().vcpu_mut(deliv.dest_apic_id) {
                                    target.lapic.latch_vector(deliv.vector);
                                }
                            }
                        } else {
                            let val = u64::from(bus.mmio_read(gpa));
                            if let Some(reg) = access.reg {
                                let old = self.regs.read_mmio_reg(reg);
                                self.regs
                                    .write_mmio_reg(reg, apply_mmio_load(old, val, &access));
                            }
                        }
                    } else {
                        return Err(format!(
                            "vCPU {apic_id} unexpected EPT violation gpa={gpa:#x} rip={guest_rip:#x}"
                        ));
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
                        return Err(format!(
                            "vCPU {apic_id} halted with IF=0 before DONE VMCALL at rip={guest_rip:#x}"
                        ));
                    }
                    let next_rip = advance_guest_rip(guest_rip, inst_len)
                        .ok_or_else(|| format!("vCPU {apic_id} invalid HLT inst_len={inst_len}"))?;
                    unsafe {
                        vmwrite(VmcsField::GuestRip, next_rip)
                            .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
                        // HLT retires any preceding STI shadow so the wake vector injects cleanly.
                        let is = vmread(VmcsField::GuestInterruptibilityState).unwrap_or(0);
                        let _ = vmwrite(
                            VmcsField::GuestInterruptibilityState,
                            is & !u64::from(INTR_BLOCK_STI),
                        );
                    }
                    if pending_vec.is_some() {
                        continue;
                    }
                    smp.lock().mark_halted(apic_id);
                    let wait_t0 = cpu::now_nanos();
                    loop {
                        if let Some(vec) = smp.lock().pop_pending_irq(apic_id) {
                            pending_vec = Some(vec);
                            break;
                        }
                        if abort.load(Ordering::Acquire) {
                            return Err(format!("vCPU {apic_id} aborted during HLT wait"));
                        }
                        if cpu::now_nanos().saturating_sub(wait_t0) > 3_000_000_000 {
                            return Err(format!(
                                "vCPU {apic_id} timed out waiting in HLT for cross-vCPU IPI"
                            ));
                        }
                        core::hint::spin_loop();
                    }
                    continue;
                }
                VmxExitReason::Vmcall => {
                    let args = VmcallArgs::from_regs(
                        self.regs.rax,
                        self.regs.rdi,
                        self.regs.rsi,
                        self.regs.rdx,
                    );
                    if args.nr == done_vmcall {
                        return Ok((exits, args));
                    }
                }
                other => {
                    return Err(format!(
                        "vCPU {apic_id} unexpected VM-exit {other:?} rip={guest_rip:#x} qual={qual:#x}"
                    ));
                }
            }

            let next_rip = advance_guest_rip(guest_rip, inst_len)
                .ok_or_else(|| format!("vCPU {apic_id} invalid exit inst_len={inst_len}"))?;
            unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
        }
        Err(format!("vCPU {apic_id} exceeded 20,000 exits without DONE"))
    }

    pub(in crate::vtx) fn read_gpr_by_index(&self, idx: u8) -> u64 {
        match idx {
            0 => self.regs.rax,
            1 => self.regs.rcx,
            2 => self.regs.rdx,
            3 => self.regs.rbx,
            4 => unsafe { vmread(VmcsField::GuestRsp) }.unwrap_or(0),
            5 => self.regs.rbp,
            6 => self.regs.rsi,
            7 => self.regs.rdi,
            8 => self.regs.r8,
            9 => self.regs.r9,
            10 => self.regs.r10,
            11 => self.regs.r11,
            12 => self.regs.r12,
            13 => self.regs.r13,
            14 => self.regs.r14,
            15 => self.regs.r15,
            _ => 0,
        }
    }

    pub(in crate::vtx) fn write_gpr_by_index(&mut self, idx: u8, val: u64) {
        match idx {
            0 => self.regs.rax = val,
            1 => self.regs.rcx = val,
            2 => self.regs.rdx = val,
            3 => self.regs.rbx = val,
            4 => {
                let _ = unsafe { vmwrite(VmcsField::GuestRsp, val) };
            }
            5 => self.regs.rbp = val,
            6 => self.regs.rsi = val,
            7 => self.regs.rdi = val,
            8 => self.regs.r8 = val,
            9 => self.regs.r9 = val,
            10 => self.regs.r10 = val,
            11 => self.regs.r11 = val,
            12 => self.regs.r12 = val,
            13 => self.regs.r13 = val,
            14 => self.regs.r14 = val,
            15 => self.regs.r15 = val,
            _ => {}
        }
    }
}

impl Drop for ParallelSmpCoreVcpu {
    fn drop(&mut self) {
        if self.vmcs_loaded {
            if self.vpid != 0 {
                if self.caps.invvpid_single_context {
                    let _ = unsafe { invvpid(InvvpidKind::SingleContext, self.vpid, 0) };
                } else if self.caps.invvpid_all_context {
                    let _ = unsafe { invvpid(InvvpidKind::AllContext, 0, 0) };
                }
            }
            let _ = unsafe { vmclear(self.vmcs_region.phys_addr()) };
            self.vmcs_loaded = false;
        }
        release_vpid_after_invvpid(self.vpid);
        self.vpid = 0;
    }
}

pub(in crate::vtx) struct ParallelSmpWorkerOutcome {
    pub(in crate::vtx) host_apic_id: u32,
    pub(in crate::vtx) vpid: u16,
    pub(in crate::vtx) exits: u32,
    pub(in crate::vtx) done_args: Option<VmcallArgs>,
    pub(in crate::vtx) error: Option<String>,
}
