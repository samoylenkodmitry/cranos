use cranos_runtime::ioapic::IOAPIC_MMIO_BASE;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::{
    push_capped_trace_with, write_eoi_retrigger_trace_into,
};
use cranos_runtime::win_platform::HPET_MMIO_BASE;

use crate::npt::NptTable;
use crate::svm::{VMCB_CLEAN_TPR_IRQ, VMCB_INT_CTL, rd_u32, wr_u32};
use crate::svm_uefi::api::LAPIC_BASE;
use crate::svm_uefi::guest_run::lazy_eoi::{assist_msr_for, sync_lazy_eoi_fields};

use super::context::MmioDispatchCtx;

pub(super) fn read_hpet64(addr: u64, ctx: &mut MmioDispatchCtx<'_>) -> u64 {
    ctx.exec
        .hpet
        .read64((addr - HPET_MMIO_BASE) & !7, ctx.mmio_now)
}

pub(super) fn write_hpet64(addr: u64, val64: u64, ctx: &mut MmioDispatchCtx<'_>) {
    ctx.exec
        .hpet
        .write64((addr - HPET_MMIO_BASE) & !7, val64, ctx.mmio_now);
}

pub(super) fn read_hpet(addr: u64, ctx: &mut MmioDispatchCtx<'_>) -> u32 {
    let off = addr - HPET_MMIO_BASE;
    let val64 = ctx.exec.hpet.read64(off & !7, ctx.mmio_now);
    if (off & 4) != 0 {
        (val64 >> 32) as u32
    } else {
        val64 as u32
    }
}

pub(super) fn write_hpet(addr: u64, val: u32, ctx: &mut MmioDispatchCtx<'_>) {
    let off = addr - HPET_MMIO_BASE;
    ctx.exec.hpet.write32(off, val, ctx.mmio_now);
}

pub(super) fn read_ioapic(addr: u64, ctx: &mut MmioDispatchCtx<'_>) -> u32 {
    ctx.exec.ioapic.read32(addr - IOAPIC_MMIO_BASE)
}

pub(super) fn write_ioapic(addr: u64, val: u32, ctx: &mut MmioDispatchCtx<'_>) {
    if let Some(deliv) = ctx.exec.ioapic.write32(addr - IOAPIC_MMIO_BASE, val) {
        ctx.apics.from_ioapic(deliv);
    }
}

fn sync_lazy_eoi_if_active(npt: &mut NptTable, ctx: &mut MmioDispatchCtx<'_>) {
    if *ctx.lazy_eoi_active {
        let msr = assist_msr_for(ctx.exec.hyperv.vp_assist_page_msr, ctx.me, ctx.assist_page);
        sync_lazy_eoi_fields(
            npt,
            ctx.guest_mem,
            ctx.vm_id,
            msr,
            &mut ctx.apics[ctx.me].lapic,
            ctx.lazy_eoi_active,
            true,
        );
    }
}

pub(super) fn read_lapic(addr: u64, npt: &mut NptTable, ctx: &mut MmioDispatchCtx<'_>) -> u32 {
    let off = (addr - LAPIC_BASE) as u32;
    sync_lazy_eoi_if_active(npt, ctx);
    if off == 0x80 {
        let v_tpr = unsafe { rd_u32(ctx.vmcb, VMCB_INT_CTL) } & 0xF;
        let _ = ctx.apics[ctx.me]
            .lapic
            .write32(0x80, v_tpr << 4, ctx.mmio_tsc);
    }
    ctx.apics[ctx.me]
        .lapic
        .read32(off, ctx.mmio_tsc, &ctx.apics[ctx.me].irr)
}

pub(super) fn write_lapic(addr: u64, val: u32, npt: &mut NptTable, ctx: &mut MmioDispatchCtx<'_>) {
    let off = (addr - LAPIC_BASE) as u32;
    sync_lazy_eoi_if_active(npt, ctx);
    if off == 0xB0
        && let Some(vec) = ctx.apics[ctx.me].lapic.highest_isr()
        && let Some(deliv) = ctx.exec.ioapic.eoi(vec)
    {
        ctx.apics.from_ioapic(deliv);
        push_capped_trace_with(ctx.nvme_trace, 64, |line| {
            write_eoi_retrigger_trace_into(line, ctx.exits, "mmio", deliv.vector);
        });
    }
    let act = ctx.apics[ctx.me].lapic.write32(off, val, ctx.mmio_tsc);
    ctx.apics.send(act);
    if off == 0x80 {
        unsafe {
            let cur = rd_u32(ctx.vmcb, VMCB_INT_CTL);
            wr_u32(ctx.vmcb, VMCB_INT_CTL, (cur & !0xFF) | ((val >> 4) & 0xF));
        }
        *ctx.vmcb_clean &= !VMCB_CLEAN_TPR_IRQ;
    }
}
