use cranos_runtime::vtx_ept::VmcsField;
use cranos_runtime::vtx_mmio::{
    INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, PROC_INTERRUPT_WINDOW_EXITING, RFLAGS_IF_BIT,
    VmEntryIntrInfo,
};

use super::super::super::super::ovmf_platform::VtxOvmfDevices;
use super::super::super::super::smp_vm::ParallelSmpCoreVcpu;
use super::super::super::super::vmx_ops::{vmread, vmwrite};
use super::super::types::BaseBootCtx;

pub(super) fn deliver_pending_irqs(
    ctx: &BaseBootCtx<'_>,
    vcpu: &mut ParallelSmpCoreVcpu,
    dev: &mut VtxOvmfDevices,
    now_ns: u64,
    now_tsc: u64,
) {
    ctx.coord.drain_bsp_irr(&mut dev.irr);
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
                let _ =
                    unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(intr_info.encode())) };
                let _ = vcpu.set_window_bits(0);
            } else {
                let _ = vcpu.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING);
            }
        } else {
            let _ = vcpu.set_window_bits(0);
        }
    }
}
