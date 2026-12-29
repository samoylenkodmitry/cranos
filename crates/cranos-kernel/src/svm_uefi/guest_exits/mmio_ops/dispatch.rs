use cranos_runtime::ioapic::{IOAPIC_MMIO_BASE, IOAPIC_MMIO_SIZE};
use cranos_runtime::pci_passthrough::AccessWidth;
use cranos_runtime::uefi_mmio::UefiMmioOp;
use cranos_runtime::virtual_e1000::VIRTUAL_E1000_BAR0_SIZE;
use cranos_runtime::virtual_nvme::VIRTUAL_NVME_BAR0_SIZE;
use cranos_runtime::virtual_pci::BOCHS_MMIO_SIZE;
use cranos_runtime::virtual_xhci::VIRTUAL_XHCI_BAR0_SIZE;
use cranos_runtime::win_platform::{HPET_MMIO_BASE, HPET_MMIO_SIZE};

use crate::npt::NptTable;
use crate::svm_uefi::api::{LAPIC_BASE, LAPIC_END};

use super::context::MmioDispatchCtx;
use super::e1000::{read_e1000, read_e100064, write_e1000, write_e100064};
use super::pci_bus::{
    read_bochs_mmio, read_ecam, read_ecam64, read_nvme, read_nvme64, read_xhci, read_xhci64,
    write_bochs_mmio, write_ecam, write_ecam64, write_nvme, write_nvme64, write_xhci, write_xhci64,
};
use super::platform::{
    read_hpet, read_hpet64, read_ioapic, read_lapic, write_hpet, write_hpet64, write_ioapic,
    write_lapic,
};

pub(in crate::svm_uefi::guest_exits) fn dispatch_mmio_op(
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
    ctx.record_hit(addr);
    match op {
        UefiMmioOp::Read64(addr) => handle_read64(addr, ctx),
        UefiMmioOp::Write64(addr, val64) => handle_write64(addr, val64, npt, ctx),
        UefiMmioOp::Read(addr, width) => handle_read(addr, width, npt, ctx),
        UefiMmioOp::Write(addr, width, val) => handle_write(addr, width, val, npt, ctx),
    }
}

fn handle_read64(addr: u64, ctx: &mut MmioDispatchCtx<'_>) -> Option<u64> {
    let val = if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
        read_hpet64(addr, ctx)
    } else if ctx.nvme_bar != 0
        && (ctx.nvme_bar..ctx.nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
    {
        read_nvme64(addr, ctx)
    } else if ctx.xhci_bar != 0
        && (ctx.xhci_bar..ctx.xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
    {
        read_xhci64(addr, ctx)
    } else if ctx.e1000_bar != 0
        && (ctx.e1000_bar..ctx.e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
    {
        read_e100064(addr, ctx)
    } else if (ctx.ecam_base..ctx.ecam_base + ctx.ecam_size).contains(&addr) {
        read_ecam64(addr, ctx)
    } else {
        0
    };
    Some(val)
}

fn handle_write64(
    addr: u64,
    val64: u64,
    npt: &mut NptTable,
    ctx: &mut MmioDispatchCtx<'_>,
) -> Option<u64> {
    if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
        write_hpet64(addr, val64, ctx);
    } else if ctx.nvme_bar != 0
        && (ctx.nvme_bar..ctx.nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
    {
        write_nvme64(addr, val64, npt, ctx);
    } else if ctx.xhci_bar != 0
        && (ctx.xhci_bar..ctx.xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
    {
        write_xhci64(addr, val64, npt, ctx);
    } else if ctx.e1000_bar != 0
        && (ctx.e1000_bar..ctx.e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
    {
        write_e100064(addr, val64, npt, ctx);
    } else if (ctx.ecam_base..ctx.ecam_base + ctx.ecam_size).contains(&addr) {
        write_ecam64(addr, val64, npt, ctx);
    }
    Some(0)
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
        read_ecam(addr, w_bytes, ctx)
    } else if ctx.nvme_bar != 0
        && (ctx.nvme_bar..ctx.nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
    {
        read_nvme(addr, ctx)
    } else if ctx.xhci_bar != 0
        && (ctx.xhci_bar..ctx.xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
    {
        read_xhci(addr, ctx)
    } else if ctx.e1000_bar != 0
        && (ctx.e1000_bar..ctx.e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
    {
        read_e1000(addr, ctx)
    } else if ctx.bochs_mmio_bar != 0
        && (ctx.bochs_mmio_bar..ctx.bochs_mmio_bar + BOCHS_MMIO_SIZE).contains(&addr)
    {
        read_bochs_mmio(addr, ctx)
    } else if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&addr) {
        read_ioapic(addr, ctx)
    } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
        read_hpet(addr, ctx)
    } else if (LAPIC_BASE..LAPIC_END).contains(&addr) {
        read_lapic(addr, npt, ctx)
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
        write_ecam(addr, w_bytes, val, npt, ctx);
    } else if ctx.nvme_bar != 0
        && (ctx.nvme_bar..ctx.nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
    {
        write_nvme(addr, val, npt, ctx);
    } else if ctx.xhci_bar != 0
        && (ctx.xhci_bar..ctx.xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
    {
        write_xhci(addr, val, npt, ctx);
    } else if ctx.e1000_bar != 0
        && (ctx.e1000_bar..ctx.e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
    {
        write_e1000(addr, width, val, npt, ctx);
    } else if ctx.bochs_mmio_bar != 0
        && (ctx.bochs_mmio_bar..ctx.bochs_mmio_bar + BOCHS_MMIO_SIZE).contains(&addr)
    {
        write_bochs_mmio(addr, val, ctx);
    } else if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&addr) {
        write_ioapic(addr, val, ctx);
    } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
        write_hpet(addr, val, ctx);
    } else if (LAPIC_BASE..LAPIC_END).contains(&addr) {
        write_lapic(addr, val, npt, ctx);
    }
    Some(0)
}
