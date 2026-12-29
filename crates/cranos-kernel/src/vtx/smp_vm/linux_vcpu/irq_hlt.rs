use alloc::format;
use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::vtx_ept::{VmcsField, advance_guest_rip};
use cranos_runtime::vtx_mmio::{
    GuestIrqWindowState, INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, IrqInjectAction,
    PROC_INTERRUPT_WINDOW_EXITING, PROC_NMI_WINDOW_EXITING, RFLAGS_IF_BIT, VmEntryIntrInfo,
    VtxIrqInjector,
};

use super::super::super::vmx_ops::{VTX_HLT_TIMER_WAIT_CAP_NS, vmread, vmwrite};
use super::super::core_vcpu::ParallelSmpCoreVcpu;
use super::cpuid_pio::SmpVcpuCtx;
use crate::cpu;

impl ParallelSmpCoreVcpu {
    pub(super) fn prepare_linux_smp_irq_injection(
        &mut self,
        apic_id: u8,
        pending_lapic_vec: &mut Option<u8>,
        pic_injector: &mut VtxIrqInjector,
    ) -> Result<(), String> {
        let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
        let intr_state =
            unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0) as u32;
        let blocked = (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) != 0;
        let if_enabled = (rflags & RFLAGS_IF_BIT) != 0;

        if let Some(vec) = *pending_lapic_vec {
            if if_enabled && !blocked {
                let info = VmEntryIntrInfo::external_irq(vec)
                    .map_err(|err| format!("vCPU {apic_id} invalid vec {vec:#x}: {err:?}"))?
                    .encode();
                unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(info)) }
                    .map_err(|err| format!("vCPU {apic_id} VMWRITE(IntrInfo): {err:?}"))?;
                self.set_window_bits(0)?;
                *pending_lapic_vec = None;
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
        Ok(())
    }

    pub(super) fn handle_linux_smp_hlt(
        &mut self,
        ctx: &SmpVcpuCtx<'_>,
        guest_rip: u64,
        inst_len: u32,
        pending_lapic_vec: &mut Option<u8>,
        pic_injector: &mut VtxIrqInjector,
    ) -> Result<bool, String> {
        let apic_id = ctx.apic_id;
        let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
        if (rflags & RFLAGS_IF_BIT) == 0 {
            // Permanent HLT (e.g. panic or shutdown): break cleanly if done.
            if ctx.smp_done.load(Ordering::Acquire) {
                return Ok(true);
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
            return Ok(false);
        }
        ctx.smp.lock().mark_halted(apic_id);
        let wait_t0 = cpu::now_nanos();
        let mut wait_last = wait_t0;
        loop {
            if ctx.smp_done.load(Ordering::Acquire) {
                return Ok(true);
            }
            if ctx.abort.load(Ordering::Acquire) {
                return Err(format!("vCPU {apic_id} aborted during HLT"));
            }
            let t_now = cpu::now_nanos();
            let dt = t_now.saturating_sub(wait_last);
            if dt >= 2_000 {
                wait_last = t_now;
                {
                    let mut g = ctx.smp.lock();
                    if let Some(v) = g.vcpu_mut(apic_id) {
                        let _ = v.lapic.advance_timer(dt / 10);
                    }
                    if let Some(vec) = g.pop_pending_irq(apic_id) {
                        *pending_lapic_vec = Some(vec);
                        break;
                    }
                }
                if apic_id == 0 {
                    ctx.devs.lock().bus.poll_interrupts(dt, pic_injector);
                    if pic_injector.has_pending() {
                        break;
                    }
                }
            } else if let Some(vec) = ctx.smp.lock().pop_pending_irq(apic_id) {
                *pending_lapic_vec = Some(vec);
                break;
            }
            if t_now.saturating_sub(wait_t0) >= VTX_HLT_TIMER_WAIT_CAP_NS {
                break;
            }
            core::hint::spin_loop();
        }
        Ok(false)
    }
}
