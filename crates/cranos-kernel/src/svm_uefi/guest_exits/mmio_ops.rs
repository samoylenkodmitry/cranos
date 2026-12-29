use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_apics::Apics;
use cranos_runtime::guest_eth::GuestNetRecovery;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::ioapic::{IOAPIC_MMIO_BASE, IOAPIC_MMIO_SIZE};
use cranos_runtime::kernel_svm_smp_uefi_hotpath::{
    push_capped_trace_with, write_eoi_retrigger_trace_into,
};
use cranos_runtime::pci_passthrough::AccessWidth;
use cranos_runtime::surface::Binding;
use cranos_runtime::uefi_mmio::UefiMmioOp;
use cranos_runtime::virtual_e1000::VIRTUAL_E1000_BAR0_SIZE;
use cranos_runtime::virtual_nvme::VIRTUAL_NVME_BAR0_SIZE;
use cranos_runtime::virtual_pci::BOCHS_MMIO_SIZE;
use cranos_runtime::virtual_xhci::VIRTUAL_XHCI_BAR0_SIZE;
use cranos_runtime::win_platform::{HPET_MMIO_BASE, HPET_MMIO_SIZE};

use super::super::api::*;
use super::super::device_events::*;
use super::super::disks::*;
use super::super::guest_run::lazy_eoi::{assist_msr_for, sync_lazy_eoi_fields};
use crate::npt::NptTable;
use crate::svm::{VMCB_CLEAN_TPR_IRQ, VMCB_INT_CTL, rd_u32, wr_u32};

pub(super) struct MmioDispatchCtx<'a> {
    pub(super) vmcb: u64,
    pub(super) vmcb_clean: &'a mut u32,
    pub(super) me: usize,
    pub(super) assist_page: u64,
    pub(super) lazy_eoi_active: &'a mut bool,
    pub(super) vm_id: SparseVmId,
    pub(super) exits: u64,
    pub(super) mmio_now: u64,
    pub(super) mmio_tsc: u64,
    pub(super) nvme_bar: u64,
    pub(super) xhci_bar: u64,
    pub(super) e1000_bar: u64,
    pub(super) bochs_mmio_bar: u64,
    pub(super) ecam_base: u64,
    pub(super) ecam_size: u64,
    pub(super) win_binding: Option<Binding>,
    pub(super) exec: &'a mut UefiExecBox,
    pub(super) apics: &'a mut Apics,
    pub(super) guest_mem: &'a GuestMemTable,
    pub(super) disk: &'a mut UefiDiskSet,
    pub(super) agent_host: &'a mut crate::win_agent_host::WinAgentHost,
    pub(super) net_lease: &'a mut Option<crate::net::guest::Lease>,
    pub(super) net_recovery: &'a mut GuestNetRecovery,
    pub(super) nvme_trace: &'a mut Vec<String>,
    pub(super) mmio_counts: &'a mut MmioCounts,
    pub(super) pci_bar_changed: &'a mut bool,
}

#[inline]
fn record_mmio_hit(addr: u64, ctx: &mut MmioDispatchCtx<'_>) {
    if (LAPIC_BASE..LAPIC_END).contains(&addr) {
        ctx.mmio_counts.record_lapic((addr - LAPIC_BASE) as u32);
    } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
        ctx.mmio_counts.record_hpet(addr - HPET_MMIO_BASE);
    } else if ctx.nvme_bar != 0
        && (ctx.nvme_bar..ctx.nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
    {
        ctx.mmio_counts.nvme += 1;
    } else if ctx.e1000_bar != 0
        && (ctx.e1000_bar..ctx.e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
    {
        ctx.mmio_counts.e1000 += 1;
    } else if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&addr) {
        ctx.mmio_counts.ioapic += 1;
    } else if ctx.xhci_bar != 0
        && (ctx.xhci_bar..ctx.xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
    {
        ctx.mmio_counts.xhci += 1;
    } else if (ctx.ecam_base..ctx.ecam_base + ctx.ecam_size).contains(&addr) {
        ctx.mmio_counts.ecam += 1;
    } else {
        ctx.mmio_counts.other += 1;
    }
}

pub(super) fn dispatch_mmio_op(
    op: UefiMmioOp,
    npt: &mut NptTable,
    ctx: &mut MmioDispatchCtx<'_>,
) -> Option<u64> {
    let addr = match op {
        UefiMmioOp::Read64(addr)
        | UefiMmioOp::Write64(addr, _)
        | UefiMmioOp::Read(addr, _)
        | UefiMmioOp::Write(addr, _, _) => addr,
    };
    record_mmio_hit(addr, ctx);
    match op {
        UefiMmioOp::Read64(addr) => handle_read64(addr, ctx),
        UefiMmioOp::Write64(addr, val64) => handle_write64(addr, val64, npt, ctx),
        UefiMmioOp::Read(addr, width) => handle_read(addr, width, npt, ctx),
        UefiMmioOp::Write(addr, width, val) => handle_write(addr, width, val, npt, ctx),
    }
}

fn handle_read64(addr: u64, ctx: &mut MmioDispatchCtx<'_>) -> Option<u64> {
    if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
        Some(
            ctx.exec
                .hpet
                .read64((addr - HPET_MMIO_BASE) & !7, ctx.mmio_now),
        )
    } else if ctx.nvme_bar != 0
        && (ctx.nvme_bar..ctx.nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
    {
        let off = (addr - ctx.nvme_bar) & !3;
        let lo = u64::from(ctx.exec.nvme.read32(off));
        let hi = u64::from(ctx.exec.nvme.read32(off + 4));
        Some((hi << 32) | lo)
    } else if ctx.xhci_bar != 0
        && (ctx.xhci_bar..ctx.xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
    {
        let off = (addr - ctx.xhci_bar) & !3;
        let lo = u64::from(ctx.exec.xhci.read32(off, ctx.mmio_now));
        let hi = u64::from(ctx.exec.xhci.read32(off + 4, ctx.mmio_now));
        Some((hi << 32) | lo)
    } else if ctx.e1000_bar != 0
        && (ctx.e1000_bar..ctx.e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
    {
        let off = (addr - ctx.e1000_bar) & !3;
        let lo = u64::from(ctx.exec.e1000.read32(off));
        let hi = u64::from(ctx.exec.e1000.read32(off + 4));
        apply_e1000_irq(
            &mut ctx.exec.pci,
            &mut ctx.exec.e1000,
            &mut ctx.exec.ioapic,
            ctx.apics,
        );
        Some((hi << 32) | lo)
    } else if (ctx.ecam_base..ctx.ecam_base + ctx.ecam_size).contains(&addr) {
        let lo = u64::from(ctx.exec.pci.read_ecam(addr - ctx.ecam_base, 4));
        let hi = u64::from(ctx.exec.pci.read_ecam(addr + 4 - ctx.ecam_base, 4));
        Some((hi << 32) | lo)
    } else {
        Some(0)
    }
}

fn handle_write64(
    addr: u64,
    val64: u64,
    npt: &mut NptTable,
    ctx: &mut MmioDispatchCtx<'_>,
) -> Option<u64> {
    if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
        ctx.exec
            .hpet
            .write64((addr - HPET_MMIO_BASE) & !7, val64, ctx.mmio_now);
        Some(0)
    } else if ctx.nvme_bar != 0
        && (ctx.nvme_bar..ctx.nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
    {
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
        Some(0)
    } else if ctx.xhci_bar != 0
        && (ctx.xhci_bar..ctx.xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
    {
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
        Some(0)
    } else if ctx.e1000_bar != 0
        && (ctx.e1000_bar..ctx.e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
    {
        let off = (addr - ctx.e1000_bar) & !3;
        let mut e1000_mem = SharedNvmeMem {
            npt,
            mem: ctx.guest_mem,
            vm_id: ctx.vm_id,
        };
        let mut lease_lost = false;
        let mut on_tx = |frame: &[u8]| {
            if forward_e1000_tx_frame(
                frame,
                &mut ctx.exec.eth_bridge,
                ctx.agent_host,
                ctx.win_binding,
                ctx.net_lease,
                ctx.net_recovery,
                ctx.mmio_now,
            ) {
                lease_lost = true;
            }
        };
        ctx.exec
            .e1000
            .write32(off, val64 as u32, &mut e1000_mem, &mut on_tx);
        ctx.exec
            .e1000
            .write32(off + 4, (val64 >> 32) as u32, &mut e1000_mem, &mut on_tx);
        if lease_lost {
            ctx.exec.e1000.set_link_up(false);
        }
        apply_e1000_irq(
            &mut ctx.exec.pci,
            &mut ctx.exec.e1000,
            &mut ctx.exec.ioapic,
            ctx.apics,
        );
        Some(0)
    } else if (ctx.ecam_base..ctx.ecam_base + ctx.ecam_size).contains(&addr) {
        let eoff = addr - ctx.ecam_base;
        ctx.exec.pci.write_ecam(eoff, 4, val64 as u32);
        ctx.exec.pci.write_ecam(eoff + 4, 4, (val64 >> 32) as u32);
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
                irq_ctx.after_pci_write("ecam64_nvme", (eoff & 0xFFF) as u16, 8, val64);
            } else {
                irq_ctx.after_xhci_pci_write();
            }
        }
        Some(0)
    } else {
        Some(0)
    }
}

fn handle_read(
    addr: u64,
    width: AccessWidth,
    npt: &mut NptTable,
    ctx: &mut MmioDispatchCtx<'_>,
) -> Option<u64> {
    let w_bytes = match width {
        AccessWidth::Byte => 1,
        AccessWidth::Word => 2,
        AccessWidth::Dword => 4,
    };
    let v32 = if (ctx.ecam_base..ctx.ecam_base + ctx.ecam_size).contains(&addr) {
        ctx.exec.pci.read_ecam(addr - ctx.ecam_base, w_bytes)
    } else if ctx.nvme_bar != 0
        && (ctx.nvme_bar..ctx.nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
    {
        let off = (addr - ctx.nvme_bar) & !3;
        let shift = ((addr & 3) * 8) as u32;
        ctx.exec.nvme.read32(off) >> shift
    } else if ctx.xhci_bar != 0
        && (ctx.xhci_bar..ctx.xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
    {
        let off = (addr - ctx.xhci_bar) & !3;
        let shift = ((addr & 3) * 8) as u32;
        ctx.exec.xhci.read32(off, ctx.mmio_now) >> shift
    } else if ctx.e1000_bar != 0
        && (ctx.e1000_bar..ctx.e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
    {
        let off = (addr - ctx.e1000_bar) & !3;
        let shift = ((addr & 3) * 8) as u32;
        let v = ctx.exec.e1000.read32(off) >> shift;
        apply_e1000_irq(
            &mut ctx.exec.pci,
            &mut ctx.exec.e1000,
            &mut ctx.exec.ioapic,
            ctx.apics,
        );
        v
    } else if ctx.bochs_mmio_bar != 0
        && (ctx.bochs_mmio_bar..ctx.bochs_mmio_bar + BOCHS_MMIO_SIZE).contains(&addr)
    {
        let off = addr - ctx.bochs_mmio_bar;
        if (0x0500..0x0520).contains(&off) {
            let reg = ((off - 0x0500) / 2) as u16;
            ctx.exec.vbe.write_index(reg);
            u32::from(ctx.exec.vbe.read_data())
        } else {
            0
        }
    } else if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&addr) {
        ctx.exec.ioapic.read32(addr - IOAPIC_MMIO_BASE)
    } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
        let off = addr - HPET_MMIO_BASE;
        let val64 = ctx.exec.hpet.read64(off & !7, ctx.mmio_now);
        if (off & 4) != 0 {
            (val64 >> 32) as u32
        } else {
            val64 as u32
        }
    } else if (LAPIC_BASE..LAPIC_END).contains(&addr) {
        let off = (addr - LAPIC_BASE) as u32;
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
        if off == 0x80 {
            let v_tpr = unsafe { rd_u32(ctx.vmcb, VMCB_INT_CTL) } & 0xF;
            let _ = ctx.apics[ctx.me]
                .lapic
                .write32(0x80, v_tpr << 4, ctx.mmio_tsc);
        }
        ctx.apics[ctx.me]
            .lapic
            .read32(off, ctx.mmio_tsc, &ctx.apics[ctx.me].irr)
    } else if (0x000A_0000..0x000C_0000).contains(&addr) {
        0
    } else {
        0xFFFF_FFFF
    };
    Some(u64::from(v32))
}

fn handle_write(
    addr: u64,
    width: AccessWidth,
    val: u32,
    npt: &mut NptTable,
    ctx: &mut MmioDispatchCtx<'_>,
) -> Option<u64> {
    let w_bytes = match width {
        AccessWidth::Byte => 1,
        AccessWidth::Word => 2,
        AccessWidth::Dword => 4,
    };
    if (ctx.ecam_base..ctx.ecam_base + ctx.ecam_size).contains(&addr) {
        let eoff = addr - ctx.ecam_base;
        ctx.exec.pci.write_ecam(eoff, w_bytes, val);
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
                irq_ctx.after_pci_write(
                    "ecam_nvme",
                    (eoff & 0xFFF) as u16,
                    w_bytes,
                    u64::from(val),
                );
            } else {
                irq_ctx.after_xhci_pci_write();
            }
        }
        Some(0)
    } else if ctx.nvme_bar != 0
        && (ctx.nvme_bar..ctx.nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
    {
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
        Some(0)
    } else if ctx.xhci_bar != 0
        && (ctx.xhci_bar..ctx.xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
    {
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
        Some(0)
    } else if ctx.e1000_bar != 0
        && (ctx.e1000_bar..ctx.e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
    {
        let off = (addr - ctx.e1000_bar) & !3;
        let shift = ((addr & 3) * 8) as u32;
        let wval = match width {
            AccessWidth::Dword => val,
            AccessWidth::Byte | AccessWidth::Word => {
                let mask = if width == AccessWidth::Byte {
                    0xFFu32 << shift
                } else {
                    0xFFFFu32 << shift
                };
                if matches!(
                    off,
                    0x0014 | 0x0020 | 0x00C0 | 0x00C8 | 0x00D0 | 0x00D8 | 0x2818 | 0x3818
                ) {
                    (val << shift) & mask
                } else {
                    (ctx.exec.e1000.read32(off) & !mask) | ((val << shift) & mask)
                }
            }
        };
        let mut e1000_mem = SharedNvmeMem {
            npt,
            mem: ctx.guest_mem,
            vm_id: ctx.vm_id,
        };
        let mut lease_lost = false;
        ctx.exec.e1000.write32(off, wval, &mut e1000_mem, |frame| {
            if forward_e1000_tx_frame(
                frame,
                &mut ctx.exec.eth_bridge,
                ctx.agent_host,
                ctx.win_binding,
                ctx.net_lease,
                ctx.net_recovery,
                ctx.mmio_now,
            ) {
                lease_lost = true;
            }
        });
        if lease_lost {
            ctx.exec.e1000.set_link_up(false);
        }
        apply_e1000_irq(
            &mut ctx.exec.pci,
            &mut ctx.exec.e1000,
            &mut ctx.exec.ioapic,
            ctx.apics,
        );
        Some(0)
    } else if ctx.bochs_mmio_bar != 0
        && (ctx.bochs_mmio_bar..ctx.bochs_mmio_bar + BOCHS_MMIO_SIZE).contains(&addr)
    {
        let off = addr - ctx.bochs_mmio_bar;
        if (0x0500..0x0520).contains(&off) {
            let reg = ((off - 0x0500) / 2) as u16;
            ctx.exec.vbe.write_index(reg);
            ctx.exec.vbe.write_data(val as u16);
        }
        Some(0)
    } else if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&addr) {
        if let Some(deliv) = ctx.exec.ioapic.write32(addr - IOAPIC_MMIO_BASE, val) {
            ctx.apics.from_ioapic(deliv);
        }
        Some(0)
    } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
        let off = addr - HPET_MMIO_BASE;
        ctx.exec.hpet.write32(off, val, ctx.mmio_now);
        Some(0)
    } else if (LAPIC_BASE..LAPIC_END).contains(&addr) {
        let off = (addr - LAPIC_BASE) as u32;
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
        Some(0)
    } else {
        Some(0)
    }
}
