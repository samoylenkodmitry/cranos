use alloc::string::String;
use core::mem::size_of;

use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::write_ax200_txq_dma_err_into;

use crate::mem;
use crate::wifi::regs::{TX_RING_COUNT, TfhTb, TfhTfd};

pub(super) const TX_SLOT_SIZE: usize = 4096;

#[derive(Clone, Copy)]
pub(super) struct TxRing {
    pub(super) desc_phys: u64,
    pub(super) bc_tbl_phys: u64,
    pub(super) slot_bufs_phys: u64,
}

impl TxRing {
    pub(super) fn alloc(qid: u8) -> Result<Self, String> {
        let dma_err = |what: &str| {
            let mut msg = String::with_capacity(44 + what.len());
            write_ax200_txq_dma_err_into(u16::from(qid), what, &mut msg);
            msg
        };
        let desc_phys = mem::alloc_dma_zeroed(TX_RING_COUNT * size_of::<TfhTfd>(), 4096)
            .ok_or_else(|| dma_err("descriptors"))?;
        let bc_tbl_phys =
            mem::alloc_dma_zeroed(4096, 4096).ok_or_else(|| dma_err("byte-count table"))?;
        let slot_bufs_phys = mem::alloc_dma_zeroed(TX_RING_COUNT * TX_SLOT_SIZE, 4096)
            .ok_or_else(|| dma_err("buffers"))?;
        Ok(Self {
            desc_phys,
            bc_tbl_phys,
            slot_bufs_phys,
        })
    }

    pub(super) fn reset(&mut self) {
        unsafe {
            core::ptr::write_bytes(
                self.desc_phys as *mut u8,
                0,
                TX_RING_COUNT * size_of::<TfhTfd>(),
            );
            core::ptr::write_bytes(self.bc_tbl_phys as *mut u8, 0, 4096);
        }
    }

    pub(super) fn desc_mut(&mut self, idx: usize) -> &mut TfhTfd {
        unsafe { &mut *(self.desc_phys as *mut TfhTfd).add(idx) }
    }

    pub(super) fn slot_phys(&self, idx: usize) -> u64 {
        self.slot_bufs_phys + (idx * TX_SLOT_SIZE) as u64
    }

    pub(super) fn slot_bytes_mut(&mut self, idx: usize) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.slot_phys(idx) as *mut u8, TX_SLOT_SIZE) }
    }

    pub(super) fn update_byte_cnt(&self, idx: usize, byte_cnt: u16, num_tbs: u16) {
        let filled_tfd_size =
            core::mem::offset_of!(TfhTfd, tbs) + (num_tbs as usize) * size_of::<TfhTb>();
        let num_fetch_chunks = filled_tfd_size.div_ceil(64).saturating_sub(1) as u16;
        let dws = byte_cnt.div_ceil(4);
        let entry = dws | (num_fetch_chunks << 12);
        unsafe {
            let tbl = self.bc_tbl_phys as *mut u16;
            tbl.add(idx).write_volatile(entry.to_le());
        }
    }

    pub(super) fn clear_desc(&mut self, idx: usize) {
        let desc = self.desc_mut(idx);
        let num_tbs = (u16::from_le(desc.num_tbs) & 0x1F) as usize;
        for tb in &mut desc.tbs[1..num_tbs.min(25)] {
            *tb = TfhTb { tb_len: 0, addr: 0 };
        }
        desc.num_tbs = 1u16.to_le();
    }
}
