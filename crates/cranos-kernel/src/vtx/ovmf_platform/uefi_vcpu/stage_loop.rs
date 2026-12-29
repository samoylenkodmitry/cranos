use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_ept::{VmcsField, VmxExitReason, advance_guest_rip};
use cranos_runtime::vtx_uefi_ovmf::VtxUefiPlatform;

use crate::vtx::vcpu::VtxVcpu;
use crate::vtx::vmx_ops::{IrqDisableGuard, VtxGuestRegs, vmread, vmwrite, vtx_enter_guest};

pub(in crate::vtx::ovmf_platform) enum UefiLoopStop {
    Checkpoint {
        exits: u32,
        guest_efer: u64,
        guest_cs_ar: u32,
    },
    Done {
        exits: u32,
        clone_tag: u64,
        lba4_magic: u64,
    },
}

impl VtxVcpu {
    pub(in crate::vtx::ovmf_platform) fn run_uefi_stage_loop(
        &mut self,
        plat: &mut VtxUefiPlatform,
        allow_cow: bool,
        max_exits: u32,
    ) -> Result<UefiLoopStop, String> {
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(4096);
        let mut exits = 0u32;
        let mut intr_exits = 0u32;

        while exits < max_exits {
            self.sync_ia32e_entry_control();
            let _ = self.prepare_irq_injection()?;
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
                    "UEFI VMLAUNCH/VMRESUME failed status={status} vm_err={vm_err:?} exits={exits}"
                ));
            }
            self.launched = true;
            self.requeue_idt_vectoring_if_aborted();

            let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }
                .map_err(|err| format!("VMREAD(VmExitReason) failed: {err:?}"))?
                as u32;
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                let cs_ar = unsafe { vmread(VmcsField::GuestCsAccessRights) }.unwrap_or(0);
                return Err(format!(
                    "UEFI VM-entry failure reason={:?} code={} qual={qual:#x} rip={guest_rip:#x} cr0={cr0:#x} efer={efer:#x} cs_ar={cs_ar:#x}",
                    decoded.reason, decoded.basic_code
                ));
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= max_intr_exits {
                    return Err(format!(
                        "UEFI excessive host ExternalInterrupt exits ({intr_exits}) at rip={guest_rip:#x}"
                    ));
                }
                continue;
            }

            exits += 1;
            let mut advance_rip = true;
            let mut custom_next_rip: Option<u64> = None;

            match decoded.reason {
                VmxExitReason::IoInstruction => self.handle_uefi_pio(plat, qual, guest_rip)?,
                VmxExitReason::Rdmsr => self.handle_uefi_rdmsr(),
                VmxExitReason::Wrmsr => self.handle_uefi_wrmsr(),
                VmxExitReason::CrAccess => self.handle_uefi_cr_access(qual, guest_rip)?,
                VmxExitReason::EptViolation => {
                    advance_rip = false;
                    custom_next_rip =
                        self.handle_uefi_ept_violation(plat, allow_cow, qual, guest_rip)?;
                }
                VmxExitReason::Hlt => {
                    self.handle_uefi_hlt(guest_rip, exits)?;
                    advance_rip = true;
                }
                VmxExitReason::InterruptWindow => {
                    self.set_window_exiting_bits(0)?;
                    advance_rip = false;
                }
                VmxExitReason::Vmcall => {
                    return self.handle_uefi_vmcall(guest_rip, inst_len, exits);
                }
                other => {
                    return Err(format!(
                        "UEFI unexpected VM-exit {other:?} (code={}) qual={qual:#x} rip={guest_rip:#x} exits={exits}",
                        decoded.basic_code
                    ));
                }
            }

            if let Some(next_rip) = custom_next_rip {
                unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                    .map_err(|err| format!("VMWRITE(GuestRip) failed: {err:?}"))?;
            } else if advance_rip {
                let next_rip = advance_guest_rip(guest_rip, inst_len)
                    .ok_or_else(|| format!("invalid VM-exit insn len={inst_len}"))?;
                unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                    .map_err(|err| format!("VMWRITE(GuestRip) failed: {err:?}"))?;
            }
        }
        Err(format!("UEFI stage exceeded max_exits ({max_exits})"))
    }
}
