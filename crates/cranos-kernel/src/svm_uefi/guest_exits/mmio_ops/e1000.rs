use cranos_runtime::pci_passthrough::AccessWidth;

use crate::npt::NptTable;
use crate::svm_uefi::device_events::{apply_e1000_irq, forward_e1000_tx_frame};
use crate::svm_uefi::disks::SharedNvmeMem;

use super::context::MmioDispatchCtx;

fn write_e1000_dwords(writes: &[(u64, u32)], npt: &mut NptTable, ctx: &mut MmioDispatchCtx<'_>) {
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
    for &(off, val) in writes {
        ctx.exec.e1000.write32(off, val, &mut e1000_mem, &mut on_tx);
    }
    if lease_lost {
        ctx.exec.e1000.set_link_up(false);
    }
    apply_e1000_irq(
        &mut ctx.exec.pci,
        &mut ctx.exec.e1000,
        &mut ctx.exec.ioapic,
        ctx.apics,
    );
}

pub(super) fn read_e100064(addr: u64, ctx: &mut MmioDispatchCtx<'_>) -> u64 {
    let off = (addr - ctx.e1000_bar) & !3;
    let lo = u64::from(ctx.exec.e1000.read32(off));
    let hi = u64::from(ctx.exec.e1000.read32(off + 4));
    apply_e1000_irq(
        &mut ctx.exec.pci,
        &mut ctx.exec.e1000,
        &mut ctx.exec.ioapic,
        ctx.apics,
    );
    (hi << 32) | lo
}

pub(super) fn write_e100064(
    addr: u64,
    val64: u64,
    npt: &mut NptTable,
    ctx: &mut MmioDispatchCtx<'_>,
) {
    let off = (addr - ctx.e1000_bar) & !3;
    write_e1000_dwords(
        &[(off, val64 as u32), (off + 4, (val64 >> 32) as u32)],
        npt,
        ctx,
    );
}

pub(super) fn read_e1000(addr: u64, ctx: &mut MmioDispatchCtx<'_>) -> u32 {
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
}

pub(super) fn write_e1000(
    addr: u64,
    width: AccessWidth,
    val: u32,
    npt: &mut NptTable,
    ctx: &mut MmioDispatchCtx<'_>,
) {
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
    write_e1000_dwords(&[(off, wval)], npt, ctx);
}
