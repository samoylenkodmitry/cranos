use core::cell::Cell;

use cranos_runtime::nvme_recovery::{BootPollState, Controller};
use cranos_runtime::sleeping_linux::Place;

use crate::pci::{Device, pci_read32, pci_write32};
use crate::{cpu, mem};

use super::super::controller::NvmeController;
use super::super::queue::NvmeQueue;
use super::super::state::{PendingController, rd32, rd64, wr32};

pub(super) const NO_MEMORY: &str = "CranOS has no memory for it";

pub(super) fn did_not_start(pci: (u8, u8, u8), why: impl core::fmt::Display) {
    crate::block::did_not_start(
        Place {
            pci,
            sata_port: None,
        },
        why,
    );
}

pub(super) fn prepare_nvme_disable(
    pci: &Device,
    pml4_phys: u64,
) -> Option<(PendingController, BootPollState)> {
    if pci.bar0_is_io || pci.bar0 == 0 {
        return None;
    }
    // Enable Memory Space (bit 1), Bus Master (bit 2), Interrupt Disable (bit 10)
    let cmd = pci_read32(pci.bus, pci.dev, pci.func, 0x04);
    pci_write32(pci.bus, pci.dev, pci.func, 0x04, (cmd | 0x0406) & !0x0001);

    // Map 16 KiB of NVMe MMIO BAR0 as Uncacheable (PAT UC)
    cpu::set_identity_range_cache_attr(pml4_phys, pci.bar0, 16 * 1024, cpu::PAT_UC_BITS);
    let bar = pci.bar0;

    let cap = rd64(bar);
    if cap == 0 || cap == u64::MAX {
        return None;
    }
    let dstrd = ((cap >> 32) & 0xF) as usize;
    let db_stride = (4usize << dstrd) as u64;
    let to_ms = ((cap >> 24) & 0xFF).max(2) * 500;

    // 1. Disable controller (CC.EN = 0) so all controllers reset concurrently.
    let cc = rd32(bar + 0x14);
    if (cc & 1) != 0 {
        wr32(bar + 0x14, cc & !1);
    }
    let began = cpu::now_nanos();
    let deadline = began.saturating_add(to_ms.saturating_mul(1_000_000));
    Some((
        PendingController {
            pci_loc: (pci.bus, pci.dev, pci.func),
            bar,
            db_stride,
            to_ms,
            ctrl: None,
            began,
            stopped: 0,
            ready: Cell::new(0),
        },
        BootPollState::Disabling { deadline },
    ))
}

pub(super) fn allocate_and_enable_nvme(pending: &mut PendingController) -> Option<u64> {
    pending.stopped = cpu::now_nanos();
    // 2. Allocate Admin + I/O queues and DMA buffers
    let asq_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let acq_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let iosq_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let iocq_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let bulk_sq_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let bulk_cq_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let id_buf = mem::alloc_dma_zeroed(4096, 4096)?;
    let prp_list_phys = mem::alloc_dma_zeroed(4096, 4096)?;

    let bar = pending.bar;
    let db_stride = pending.db_stride;
    let admin_q = NvmeQueue::new(asq_phys, acq_phys, bar + 0x1000, bar + 0x1000 + db_stride);
    let io_q = NvmeQueue::new(
        iosq_phys,
        iocq_phys,
        bar + 0x1000 + 2 * db_stride,
        bar + 0x1000 + 3 * db_stride,
    );
    let bulk_q = NvmeQueue::new(
        bulk_sq_phys,
        bulk_cq_phys,
        bar + 0x1000 + 4 * db_stride,
        bar + 0x1000 + 5 * db_stride,
    );
    let mut ctrl = NvmeController::new(
        pending.pci_loc,
        bar,
        pending.to_ms,
        admin_q,
        io_q,
        bulk_q,
        id_buf,
        prp_list_phys,
    );

    // 3. Configure AQA, ASQ, ACQ and enable controller (CC.EN = 1, MPS=0, IOSQES=6, IOCQES=4).
    // Measure the enable deadline after `ctrl.enable()` so allocations never eat the device timeout.
    ctrl.enable();
    let deadline = cpu::now_nanos().saturating_add(pending.to_ms.saturating_mul(1_000_000));
    pending.ctrl = Some(ctrl);
    Some(deadline)
}
