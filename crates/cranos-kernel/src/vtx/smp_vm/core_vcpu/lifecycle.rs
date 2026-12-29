use alloc::format;
use alloc::string::String;

use cranos_runtime::vtx_ept::{
    MSR_IA32_VMX_MISC, PIN_VMX_PREEMPTION_TIMER, PROC_PAUSE_EXITING, VmcallArgs, VmcsField,
    VmcsGuestState, VmcsPlanParams, VmcsRunConfig, VmxCapabilities,
};
use cranos_runtime::vtx_mmio::{PROC_INTERRUPT_WINDOW_EXITING, PROC_NMI_WINDOW_EXITING};

use super::super::super::vmx_ops::{
    InveptKind, InvvpidKind, VmxRegion, VmxRootGuard, VtxGuestRegs, allocate_vpid,
    capture_host_state, invept, invvpid, release_vpid_after_invvpid, vmclear, vmptrld, vmread,
    vmwrite,
};
use crate::{cpu, idt};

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
