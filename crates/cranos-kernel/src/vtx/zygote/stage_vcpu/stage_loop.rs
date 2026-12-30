use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{VmcallArgs, VmcsField, VmxExitReason, advance_guest_rip};
use cranos_runtime::vtx_virtio::VtxVirtioBlk;

use crate::cpu;
use crate::vtx::vcpu::VtxVcpu;
use crate::vtx::vmx_ops::{
    GuestSyscallMsrGuard, IrqDisableGuard, ShadowMsrMap, VTX_LINUX_MAX_WALL_NS, VtxGuestRegs,
    ZygoteStageConfig, vmread, vmwrite, vtx_enter_guest,
};

use super::exits::{ExitAction, StageExitCtx};

#[derive(Default)]
pub(in crate::vtx) struct ZygoteStageTelemetry {
    pub(in crate::vtx) exits: u32,
    pub(in crate::vtx) intr_exits: u32,
    pub(in crate::vtx) cow_faults: u32,
    pub(in crate::vtx) stopped_at_vmcall: bool,
    pub(in crate::vtx) vmcall_cpl: u8,
    pub(in crate::vtx) vmcall_args: Option<VmcallArgs>,
    pub(in crate::vtx) vm_error: Option<u32>,
    pub(in crate::vtx) error: Option<String>,
}

impl VtxVcpu {
    pub(in crate::vtx) fn run_linux_zygote_stage(
        &mut self,
        bus: &mut VtxDeviceBus,
        virtio_blk: &mut VtxVirtioBlk,
        syscall_msrs: &mut GuestSyscallMsrGuard,
        shadow_msrs: &mut ShadowMsrMap,
        cfg: ZygoteStageConfig,
    ) -> ZygoteStageTelemetry {
        let ZygoteStageConfig {
            stop_vmcall,
            allow_cow,
            max_exits,
        } = cfg;
        let irq_guard = IrqDisableGuard::acquire();
        let max_intr_exits = max_exits.saturating_mul(8).max(4096);
        let start_ns = cpu::now_nanos();
        let mut last_ns = start_ns;
        let mut t = ZygoteStageTelemetry::default();
        let mut last_exit_reason: Option<u16> = None;

        while t.exits < max_exits {
            let now = cpu::now_nanos();
            if now.saturating_sub(start_ns) >= VTX_LINUX_MAX_WALL_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                let cs = unsafe { vmread(VmcsField::GuestCsSelector) }.unwrap_or(0);
                t.error = Some(format!(
                    "VT-x Linux zygote stage exceeded wall timeout ({} ms) exits={} last_exit={last_exit_reason:?} rip={rip:#x} cs={cs:#x}",
                    VTX_LINUX_MAX_WALL_NS / 1_000_000,
                    t.exits
                ));
                break;
            }
            let elapsed = now.saturating_sub(last_ns);
            last_ns = now;
            bus.poll_interrupts(elapsed, &mut self.irq_injector);
            if let Err(err) = self.prepare_irq_injection() {
                t.error = Some(err);
                break;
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
                if status == 2 {
                    t.vm_error = unsafe { vmread(VmcsField::VmInstructionError) }
                        .ok()
                        .map(|v| v as u32);
                }
                t.error = Some(match status {
                    1 => String::from("VMLAUNCH/VMRESUME failed (VMfailInvalid, CF=1)"),
                    2 => format!(
                        "VMLAUNCH/VMRESUME failed (VMfailValid, err={:?})",
                        t.vm_error
                    ),
                    _ => format!("VMLAUNCH/VMRESUME unexpected status={status}"),
                });
                break;
            }
            self.launched = true;
            self.requeue_idt_vectoring_if_aborted();

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    t.error = Some(format!("VMREAD(VmExitReason) failed: {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);
            last_exit_reason = Some(decoded.basic_code);

            if decoded.vm_entry_failure {
                t.error = Some(format!(
                    "VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                    decoded.reason, decoded.basic_code
                ));
                break;
            }

            if decoded.reason == VmxExitReason::ExternalInterrupt {
                t.intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if t.intr_exits >= max_intr_exits {
                    t.error = Some(format!(
                        "excessive host ExternalInterrupt exits ({}) at rip={guest_rip:#x}",
                        t.intr_exits
                    ));
                    break;
                }
                continue;
            }

            t.exits += 1;
            match self.handle_zygote_vm_exit(StageExitCtx {
                bus,
                virtio_blk,
                syscall_msrs,
                shadow_msrs,
                last_ns: &mut last_ns,
                telemetry: &mut t,
                stop_vmcall,
                allow_cow,
                decoded,
                qual,
                inst_len,
                guest_rip,
            }) {
                ExitAction::AdvanceRip => {}
                ExitAction::Continue => continue,
                ExitAction::Break => break,
            }

            let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                t.error = Some(format!(
                    "invalid VM-exit instruction length {inst_len} at rip={guest_rip:#x}"
                ));
                break;
            };
            if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
                t.error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
                break;
            }
        }
        t
    }
}
