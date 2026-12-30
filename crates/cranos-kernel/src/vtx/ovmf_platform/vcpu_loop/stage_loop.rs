use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_ept::{VmcsField, VmxExitReason, advance_guest_rip};
use cranos_runtime::vtx_mmio::INTR_BLOCK_STI;
use cranos_runtime::vtx_ovmf_platform::VtxOvmfPlatform;

use crate::vtx::vcpu::VtxVcpu;
use crate::vtx::vmx_ops::{IrqDisableGuard, VtxGuestRegs, vmread, vmwrite, vtx_enter_guest};

use super::super::devices::PlatformLoopStop;
use super::stage_exits::PlatformExitAction;

impl VtxVcpu {
    pub(in crate::vtx::ovmf_platform) fn run_platform_stage_loop(
        &mut self,
        plat: &mut VtxOvmfPlatform,
        allow_cow: bool,
        max_exits: u32,
    ) -> Result<PlatformLoopStop, String> {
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
                    "Platform VMLAUNCH/VMRESUME failed status={status} vm_err={vm_err:?} exits={exits}"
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
                return Err(format!(
                    "Platform VM-entry failure reason={:?} code={} qual={qual:#x} rip={guest_rip:#x} cr0={cr0:#x} efer={efer:#x}",
                    decoded.reason, decoded.basic_code
                ));
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= max_intr_exits {
                    return Err(format!(
                        "Platform excessive host ExternalInterrupt exits ({intr_exits}) at rip={guest_rip:#x}"
                    ));
                }
                continue;
            }

            exits += 1;
            let action = match decoded.reason {
                VmxExitReason::IoInstruction => {
                    self.handle_platform_io_exit(plat, allow_cow, qual, guest_rip)?;
                    PlatformExitAction::AdvanceRip
                }
                VmxExitReason::Rdmsr => {
                    self.handle_platform_rdmsr();
                    PlatformExitAction::AdvanceRip
                }
                VmxExitReason::Wrmsr => {
                    self.handle_platform_wrmsr();
                    PlatformExitAction::AdvanceRip
                }
                VmxExitReason::CrAccess => {
                    self.handle_platform_cr_access(qual, guest_rip)?;
                    PlatformExitAction::AdvanceRip
                }
                VmxExitReason::EptViolation => {
                    self.handle_platform_ept_violation(plat, allow_cow, qual, guest_rip)?
                }
                VmxExitReason::Hlt => {
                    if !self.irq_injector.has_pending() {
                        return Err(format!(
                            "Platform unexpected HLT with no pending MSI rip={guest_rip:#x} exits={exits}"
                        ));
                    }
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
                    PlatformExitAction::AdvanceRip
                }
                VmxExitReason::InterruptWindow => {
                    self.set_window_exiting_bits(0)?;
                    PlatformExitAction::KeepRip
                }
                VmxExitReason::Vmcall => {
                    self.handle_platform_vmcall(plat, guest_rip, inst_len, exits)?
                }
                other => {
                    return Err(format!(
                        "Platform unexpected VM-exit {other:?} (code={}) qual={qual:#x} rip={guest_rip:#x} exits={exits}",
                        decoded.basic_code
                    ));
                }
            };

            match action {
                PlatformExitAction::Stop(stop) => return Ok(stop),
                PlatformExitAction::KeepRip => {}
                PlatformExitAction::SetRip(next_rip) => {
                    unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                        .map_err(|err| format!("VMWRITE(GuestRip) failed: {err:?}"))?;
                }
                PlatformExitAction::AdvanceRip => {
                    let next_rip = advance_guest_rip(guest_rip, inst_len)
                        .ok_or_else(|| format!("invalid VM-exit insn len={inst_len}"))?;
                    unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                        .map_err(|err| format!("VMWRITE(GuestRip) failed: {err:?}"))?;
                }
            }
        }
        Err(format!("Platform stage exceeded max_exits ({max_exits})"))
    }
}
