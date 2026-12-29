use crate::cpu;
use crate::sync::SpinMutex;
use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::vtx_ept::{VmcsField, advance_guest_rip};
use cranos_runtime::vtx_mmio::{
    GuestIrqWindowState, INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, IrqInjectAction,
    PROC_INTERRUPT_WINDOW_EXITING, PROC_NMI_WINDOW_EXITING, RFLAGS_IF_BIT, VmEntryIntrInfo,
    VtxGuestSnapshot, VtxIrqInjector,
};
use cranos_runtime::vtx_smp_huge::VtxSmpGuest;

use super::super::super::ept::SparseVmFramesGuard;
use super::super::super::smp_vm::ParallelSmpCoreVcpu;
use super::super::super::vmx_ops::{VTX_HLT_TIMER_WAIT_CAP_NS, vmread, vmwrite};
use super::state::Phase20SharedDevices;

pub(super) fn prepare_irq_entry(
    vcpu: &mut ParallelSmpCoreVcpu,
    apic_id: u8,
    pending_lapic_vec: &mut Option<u8>,
    pic_injector: &mut VtxIrqInjector,
) -> Result<(), String> {
    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
    let intr_state = unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0) as u32;
    let blocked = (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) != 0;
    let if_enabled = (rflags & RFLAGS_IF_BIT) != 0;

    if let Some(vec) = *pending_lapic_vec {
        if if_enabled && !blocked {
            let info = VmEntryIntrInfo::external_irq(vec)
                .map_err(|err| format!("vCPU {apic_id} invalid vec {vec:#x}: {err:?}"))?
                .encode();
            unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(info)) }
                .map_err(|err| format!("vCPU {apic_id} VMWRITE(IntrInfo): {err:?}"))?;
            vcpu.set_window_bits(0)?;
            *pending_lapic_vec = None;
        } else {
            vcpu.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
        }
    } else if apic_id == 0 {
        let win = GuestIrqWindowState {
            guest_rflags: rflags,
            interruptibility_state: intr_state,
            activity_state: unsafe { vmread(VmcsField::GuestActivityState) }.unwrap_or(0) as u32,
        };
        match pic_injector.next_action(win) {
            IrqInjectAction::None => vcpu.set_window_bits(0)?,
            IrqInjectAction::Inject {
                info,
                more_pending_window_bits,
            } => {
                unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(info.encode())) }
                    .map_err(|err| format!("vCPU 0 VMWRITE(PIC IntrInfo): {err:?}"))?;
                vcpu.set_window_bits(more_pending_window_bits)?;
            }
            IrqInjectAction::RequestInterruptWindow => {
                vcpu.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING)?;
            }
            IrqInjectAction::RequestNmiWindow => {
                vcpu.set_window_bits(PROC_NMI_WINDOW_EXITING)?;
            }
        }
    } else {
        vcpu.set_window_bits(0)?;
    }
    Ok(())
}

pub(super) fn requeue_aborted_vectoring(
    apic_id: u8,
    pending_lapic_vec: &mut Option<u8>,
    smp: &SpinMutex<VtxSmpGuest>,
    pic_injector: &mut VtxIrqInjector,
) {
    let raw_vec = unsafe { vmread(VmcsField::IdtVectoringInfo) }.unwrap_or(0) as u32;
    if let Some(aborted) = VmEntryIntrInfo::decode(raw_vec) {
        if aborted.vector >= 0x30 {
            if pending_lapic_vec.is_none() {
                *pending_lapic_vec = Some(aborted.vector);
            } else {
                smp.lock().requeue_aborted_irq(apic_id, aborted.vector);
            }
        } else if apic_id == 0 {
            pic_injector.requeue_aborted_injection(aborted);
        }
    }
}

pub(super) struct HltExitCtx<'a> {
    pub(super) apic_id: u8,
    pub(super) guest_rip: u64,
    pub(super) inst_len: u32,
    pub(super) sparse: &'a SparseVmFramesGuard,
    pub(super) smp: &'a SpinMutex<VtxSmpGuest>,
    pub(super) devs: &'a SpinMutex<Phase20SharedDevices>,
    pub(super) pending_lapic_vec: &'a mut Option<u8>,
    pub(super) pic_injector: &'a mut VtxIrqInjector,
    pub(super) checkpoint_hit: &'a AtomicBool,
    pub(super) abort: &'a AtomicBool,
    pub(super) last_ns: &'a mut u64,
}

pub(super) fn handle_hlt_exit(
    vcpu: &mut ParallelSmpCoreVcpu,
    ctx: HltExitCtx<'_>,
) -> Result<Option<VtxGuestSnapshot>, String> {
    let apic_id = ctx.apic_id;
    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
    if (rflags & RFLAGS_IF_BIT) == 0 {
        if ctx.checkpoint_hit.load(Ordering::Acquire) {
            let snap = vcpu.capture_snapshot_shared(ctx.sparse.total_bytes())?;
            return Ok(Some(snap));
        }
        return Err(format!(
            "vCPU {apic_id} halted with IF=0 before CHECKPOINT at rip={:#x}",
            ctx.guest_rip
        ));
    }
    let next_rip = advance_guest_rip(ctx.guest_rip, ctx.inst_len)
        .ok_or_else(|| format!("vCPU {apic_id} invalid HLT inst_len={}", ctx.inst_len))?;
    unsafe {
        vmwrite(VmcsField::GuestRip, next_rip)
            .map_err(|err| format!("vCPU {apic_id} VMWRITE(GuestRip): {err:?}"))?;
        let is = vmread(VmcsField::GuestInterruptibilityState).unwrap_or(0);
        let _ = vmwrite(
            VmcsField::GuestInterruptibilityState,
            is & !u64::from(INTR_BLOCK_STI),
        );
    }
    if ctx.pending_lapic_vec.is_some() || (apic_id == 0 && ctx.pic_injector.has_pending()) {
        return Ok(None);
    }
    ctx.smp.lock().mark_halted(apic_id);
    let wait_t0 = cpu::now_nanos();
    let mut wait_last = wait_t0;
    loop {
        if ctx.checkpoint_hit.load(Ordering::Acquire) {
            let snap = vcpu.capture_snapshot_shared(ctx.sparse.total_bytes())?;
            return Ok(Some(snap));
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
                    *ctx.pending_lapic_vec = Some(vec);
                    break;
                }
            }
            if apic_id == 0 {
                ctx.devs.lock().bus.poll_interrupts(dt, ctx.pic_injector);
                if ctx.pic_injector.has_pending() {
                    break;
                }
            }
        } else if let Some(vec) = ctx.smp.lock().pop_pending_irq(apic_id) {
            *ctx.pending_lapic_vec = Some(vec);
            break;
        }
        if t_now.saturating_sub(wait_t0) >= VTX_HLT_TIMER_WAIT_CAP_NS {
            break;
        }
        core::hint::spin_loop();
    }
    *ctx.last_ns = cpu::now_nanos();
    Ok(None)
}
