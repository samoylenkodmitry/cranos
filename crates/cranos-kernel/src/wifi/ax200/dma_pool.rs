use alloc::string::String;
use alloc::vec::Vec;
use core::mem::size_of;

use crate::mem;
use crate::sync::SpinMutex;
use crate::wifi::regs::{
    CMD_QUEUE_ID, MGMT_DATA_QUEUE_ID, RX_BUF_SIZE, RX_RING_COUNT, TX_RING_COUNT, TfhTfd,
};

use super::tx_ring::{TX_SLOT_SIZE, TxRing};

#[derive(Clone, Copy)]
pub(super) enum FwSectionBank {
    Lmac,
    Umac,
    Paging,
}

#[derive(Clone, Copy)]
pub(super) struct Ax200RingDma {
    pub(super) ctxt_info_phys: u64,
    pub(super) rx_free_desc_phys: u64,
    pub(super) rx_used_desc_phys: u64,
    pub(super) rx_stat_phys: u64,
    pub(super) rx_bufs_phys: u64,
    pub(super) txq: [TxRing; 2],
}

struct Ax200DmaPool {
    rings: Ax200RingDma,
    lmac_sec_dma: Vec<(u64, usize)>,
    umac_sec_dma: Vec<(u64, usize)>,
    paging_sec_dma: Vec<(u64, usize)>,
}

static AX200_DMA_POOL: SpinMutex<Option<Ax200DmaPool>> = SpinMutex::new(None);

fn zero_dma_phys(phys: u64, len: usize) {
    if phys != 0 && len > 0 {
        unsafe {
            core::ptr::write_bytes(phys as *mut u8, 0, len);
        }
    }
}

pub(super) fn acquire_ring_dma_pool() -> Result<Ax200RingDma, String> {
    let mut guard = AX200_DMA_POOL.lock();
    if let Some(pool) = guard.as_ref() {
        let r = pool.rings;
        zero_dma_phys(r.ctxt_info_phys, 4096);
        zero_dma_phys(r.rx_free_desc_phys, 4096);
        zero_dma_phys(r.rx_used_desc_phys, 4096);
        zero_dma_phys(r.rx_stat_phys, 4096);
        zero_dma_phys(r.rx_bufs_phys, RX_RING_COUNT * RX_BUF_SIZE);
        for q in &r.txq {
            zero_dma_phys(q.desc_phys, TX_RING_COUNT * size_of::<TfhTfd>());
            zero_dma_phys(q.bc_tbl_phys, 4096);
            zero_dma_phys(q.slot_bufs_phys, TX_RING_COUNT * TX_SLOT_SIZE);
        }
        return Ok(r);
    }

    let rings = Ax200RingDma {
        ctxt_info_phys: mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 context info"))?,
        rx_free_desc_phys: mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 RX free ring"))?,
        rx_used_desc_phys: mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 RX used ring"))?,
        rx_stat_phys: mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 RX status"))?,
        rx_bufs_phys: mem::alloc_dma_zeroed(RX_RING_COUNT * RX_BUF_SIZE, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 RX buffers"))?,
        txq: [
            TxRing::alloc(CMD_QUEUE_ID)?,
            TxRing::alloc(MGMT_DATA_QUEUE_ID)?,
        ],
    };

    *guard = Some(Ax200DmaPool {
        rings,
        lmac_sec_dma: Vec::new(),
        umac_sec_dma: Vec::new(),
        paging_sec_dma: Vec::new(),
    });

    Ok(rings)
}

pub(super) fn acquire_fw_section_dma(
    bank: FwSectionBank,
    idx: usize,
    min_bytes: usize,
) -> Result<u64, String> {
    let need = (min_bytes.max(4096) + 4095) & !4095;
    let mut guard = AX200_DMA_POOL.lock();
    if let Some(pool) = guard.as_mut() {
        let slots = match bank {
            FwSectionBank::Lmac => &mut pool.lmac_sec_dma,
            FwSectionBank::Umac => &mut pool.umac_sec_dma,
            FwSectionBank::Paging => &mut pool.paging_sec_dma,
        };
        if let Some(&(phys, cap)) = slots.get(idx)
            && cap >= need
        {
            zero_dma_phys(phys, need);
            return Ok(phys);
        }
        let phys = mem::alloc_dma_zeroed(need, 4096)
            .ok_or_else(|| String::from("DMA alloc failed for AX200 firmware section"))?;
        if idx < slots.len() {
            slots[idx] = (phys, need);
        } else {
            while slots.len() < idx {
                slots.push((0, 0));
            }
            slots.push((phys, need));
        }
        return Ok(phys);
    }
    mem::alloc_dma_zeroed(need, 4096)
        .ok_or_else(|| String::from("DMA alloc failed for AX200 firmware section"))
}
