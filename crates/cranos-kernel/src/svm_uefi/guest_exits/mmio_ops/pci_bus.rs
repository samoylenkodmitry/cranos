use crate::npt::NptTable;
use crate::svm_uefi::device_events::{NvmeIrqCtx, sync_e1000_pci_write};
use crate::svm_uefi::disks::SharedNvmeMem;

use super::context::MmioDispatchCtx;

pub(super) fn read_ecam64(addr: u64, ctx: &mut MmioDispatchCtx<'_>) -> u64 {
    let lo = u64::from(ctx.exec.pci.read_ecam(addr - ctx.ecam_base, 4));
    let hi = u64::from(ctx.exec.pci.read_ecam(addr + 4 - ctx.ecam_base, 4));
    (hi << 32) | lo
}

pub(super) fn write_ecam64(
    addr: u64,
    val64: u64,
    npt: &mut NptTable,
    ctx: &mut MmioDispatchCtx<'_>,
) {
    let eoff = addr - ctx.ecam_base;
    ctx.exec.pci.write_ecam(eoff, 4, val64 as u32);
    ctx.exec.pci.write_ecam(eoff + 4, 4, (val64 >> 32) as u32);
    after_ecam_write(eoff, "ecam64_nvme", 8, val64, npt, ctx);
}

pub(super) fn read_ecam(addr: u64, w_bytes: u8, ctx: &mut MmioDispatchCtx<'_>) -> u32 {
    ctx.exec.pci.read_ecam(addr - ctx.ecam_base, w_bytes)
}

pub(super) fn write_ecam(
    addr: u64,
    w_bytes: u8,
    val: u32,
    npt: &mut NptTable,
    ctx: &mut MmioDispatchCtx<'_>,
) {
    let eoff = addr - ctx.ecam_base;
    ctx.exec.pci.write_ecam(eoff, w_bytes, val);
    after_ecam_write(eoff, "ecam_nvme", w_bytes, u64::from(val), npt, ctx);
}

fn after_ecam_write(
    eoff: u64,
    nvme_tag: &'static str,
    w_bytes: u8,
    val64: u64,
    npt: &mut NptTable,
    ctx: &mut MmioDispatchCtx<'_>,
) {
    *ctx.pci_bar_changed = true;
    let bus = (eoff >> 20) & 0xFF;
    let dev = (eoff >> 15) & 0x1F;
    let func = (eoff >> 12) & 0x07;
    if bus == 0 && func == 0 && dev == 5 {
        let mut e1000_mem = SharedNvmeMem {
            npt,
            mem: ctx.guest_mem,
            vm_id: ctx.vm_id,
        };
        sync_e1000_pci_write(
            &mut ctx.exec.pci,
            &mut ctx.exec.e1000,
            &mut ctx.exec.eth_bridge,
            ctx.agent_host,
            ctx.win_binding,
            ctx.net_lease,
            ctx.net_recovery,
            ctx.mmio_now,
            &mut e1000_mem,
            &mut ctx.exec.ioapic,
            ctx.apics,
        );
    } else if bus == 0 && func == 0 && (dev == 3 || dev == 4) {
        let mut irq_ctx = NvmeIrqCtx {
            pci: &mut ctx.exec.pci,
            nvme: &mut ctx.exec.nvme,
            xhci: &mut ctx.exec.xhci,
            ioapic: &mut ctx.exec.ioapic,
            apics: ctx.apics,
            nvme_trace: ctx.nvme_trace,
            exits: ctx.exits,
        };
        if dev == 3 {
            irq_ctx.after_pci_write(nvme_tag, (eoff & 0xFFF) as u16, w_bytes, val64);
        } else {
            irq_ctx.after_xhci_pci_write();
        }
    }
}

pub(super) fn read_nvme64(addr: u64, ctx: &mut MmioDispatchCtx<'_>) -> u64 {
    let off = (addr - ctx.nvme_bar) & !3;
    let lo = u64::from(ctx.exec.nvme.read32(off));
    let hi = u64::from(ctx.exec.nvme.read32(off + 4));
    (hi << 32) | lo
}

pub(super) fn write_nvme64(
    addr: u64,
    val64: u64,
    npt: &mut NptTable,
    ctx: &mut MmioDispatchCtx<'_>,
) {
    let off = (addr - ctx.nvme_bar) & !3;
    let mut nvme_mem = SharedNvmeMem {
        npt,
        mem: ctx.guest_mem,
        vm_id: ctx.vm_id,
    };
    NvmeIrqCtx {
        pci: &mut ctx.exec.pci,
        nvme: &mut ctx.exec.nvme,
        xhci: &mut ctx.exec.xhci,
        ioapic: &mut ctx.exec.ioapic,
        apics: ctx.apics,
        nvme_trace: ctx.nvme_trace,
        exits: ctx.exits,
    }
    .write_nvme_qword(off, val64, &mut nvme_mem, ctx.disk);
}

pub(super) fn read_nvme(addr: u64, ctx: &mut MmioDispatchCtx<'_>) -> u32 {
    let off = (addr - ctx.nvme_bar) & !3;
    let shift = ((addr & 3) * 8) as u32;
    ctx.exec.nvme.read32(off) >> shift
}

pub(super) fn write_nvme(addr: u64, val: u32, npt: &mut NptTable, ctx: &mut MmioDispatchCtx<'_>) {
    let off = (addr - ctx.nvme_bar) & !3;
    let mut nvme_mem = SharedNvmeMem {
        npt,
        mem: ctx.guest_mem,
        vm_id: ctx.vm_id,
    };
    NvmeIrqCtx {
        pci: &mut ctx.exec.pci,
        nvme: &mut ctx.exec.nvme,
        xhci: &mut ctx.exec.xhci,
        ioapic: &mut ctx.exec.ioapic,
        apics: ctx.apics,
        nvme_trace: ctx.nvme_trace,
        exits: ctx.exits,
    }
    .write_nvme_dword(off, val, &mut nvme_mem, ctx.disk);
}

pub(super) fn read_xhci64(addr: u64, ctx: &mut MmioDispatchCtx<'_>) -> u64 {
    let off = (addr - ctx.xhci_bar) & !3;
    let lo = u64::from(ctx.exec.xhci.read32(off, ctx.mmio_now));
    let hi = u64::from(ctx.exec.xhci.read32(off + 4, ctx.mmio_now));
    (hi << 32) | lo
}

pub(super) fn write_xhci64(
    addr: u64,
    val64: u64,
    npt: &mut NptTable,
    ctx: &mut MmioDispatchCtx<'_>,
) {
    let off = (addr - ctx.xhci_bar) & !7;
    let mut xhci_mem = SharedNvmeMem {
        npt,
        mem: ctx.guest_mem,
        vm_id: ctx.vm_id,
    };
    NvmeIrqCtx {
        pci: &mut ctx.exec.pci,
        nvme: &mut ctx.exec.nvme,
        xhci: &mut ctx.exec.xhci,
        ioapic: &mut ctx.exec.ioapic,
        apics: ctx.apics,
        nvme_trace: ctx.nvme_trace,
        exits: ctx.exits,
    }
    .write_xhci_qword(off, val64, &mut xhci_mem);
}

pub(super) fn read_xhci(addr: u64, ctx: &mut MmioDispatchCtx<'_>) -> u32 {
    let off = (addr - ctx.xhci_bar) & !3;
    let shift = ((addr & 3) * 8) as u32;
    ctx.exec.xhci.read32(off, ctx.mmio_now) >> shift
}

pub(super) fn write_xhci(addr: u64, val: u32, npt: &mut NptTable, ctx: &mut MmioDispatchCtx<'_>) {
    let off = (addr - ctx.xhci_bar) & !3;
    let mut xhci_mem = SharedNvmeMem {
        npt,
        mem: ctx.guest_mem,
        vm_id: ctx.vm_id,
    };
    NvmeIrqCtx {
        pci: &mut ctx.exec.pci,
        nvme: &mut ctx.exec.nvme,
        xhci: &mut ctx.exec.xhci,
        ioapic: &mut ctx.exec.ioapic,
        apics: ctx.apics,
        nvme_trace: ctx.nvme_trace,
        exits: ctx.exits,
    }
    .write_xhci_dword(off, val, &mut xhci_mem);
}

pub(super) fn read_bochs_mmio(addr: u64, ctx: &mut MmioDispatchCtx<'_>) -> u32 {
    let off = addr - ctx.bochs_mmio_bar;
    if (0x0500..0x0520).contains(&off) {
        let reg = ((off - 0x0500) / 2) as u16;
        ctx.exec.vbe.write_index(reg);
        u32::from(ctx.exec.vbe.read_data())
    } else {
        0
    }
}

pub(super) fn write_bochs_mmio(addr: u64, val: u32, ctx: &mut MmioDispatchCtx<'_>) {
    let off = addr - ctx.bochs_mmio_bar;
    if (0x0500..0x0520).contains(&off) {
        let reg = ((off - 0x0500) / 2) as u16;
        ctx.exec.vbe.write_index(reg);
        ctx.exec.vbe.write_data(val as u16);
    }
}
