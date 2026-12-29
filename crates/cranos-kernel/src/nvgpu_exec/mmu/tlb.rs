use core::sync::atomic::{Ordering, fence};

use cranos_runtime::gpu_vas::{TURING_MMU_INVALIDATE_ALL_PDB_CMD, encode_tlb_invalidate_pdb};

use crate::nvgpu::{rd32_pub, wr32_pub};
use crate::{cpu, kprintln};

use super::super::channel::fb_flush;
use super::alloc::GpuMmu;

const NV_VFN_PRIV_MMU_INVALIDATE_PDB: u32 = 0x00B8_30A0;
const NV_VFN_PRIV_MMU_INVALIDATE_PDB_HI: u32 = 0x00B8_30A4;
const NV_VFN_PRIV_MMU_INVALIDATE: u32 = 0x00B8_30B0;

impl GpuMmu {
    pub(in super::super) fn flush_tlb(&self) {
        flush_tlb_for_pdb(self.bar0, self.root.vram_paddr, true);
    }
}

pub(in super::super) fn flush_tlb_for_pdb(bar0: u64, pdb_phys: u64, all_pdb: bool) {
    fence(Ordering::SeqCst);
    fb_flush(bar0);
    let (pdb_lo, pdb_hi, targeted_cmd) = encode_tlb_invalidate_pdb(pdb_phys).unwrap_or((
        (pdb_phys >> 8) as u32,
        (pdb_phys >> 40) as u32,
        TURING_MMU_INVALIDATE_ALL_PDB_CMD,
    ));
    // Program PDB and invalidate VA/PDB entries with sysmembar (per tu102_vmm_flush).
    wr32_pub(bar0, NV_VFN_PRIV_MMU_INVALIDATE_PDB, pdb_lo);
    wr32_pub(bar0, NV_VFN_PRIV_MMU_INVALIDATE_PDB_HI, pdb_hi);
    // TRIGGER | ACK_GLOBALLY (1<<7) | SYS_MEMBAR (1<<6) | [ALL_PDB] | ALL_VA (tu102/dev_vm.h)
    // so GPC/TPC uTLBs finish invalidating before the next DMA or 3D draw executes.
    let cmd = if all_pdb {
        TURING_MMU_INVALIDATE_ALL_PDB_CMD
    } else {
        targeted_cmd
    };
    wr32_pub(bar0, NV_VFN_PRIV_MMU_INVALIDATE, cmd);
    let start = cpu::now_nanos();
    while (rd32_pub(bar0, NV_VFN_PRIV_MMU_INVALIDATE) & 0x8000_0000) != 0 {
        if cpu::now_nanos().saturating_sub(start) > 1_000_000_000 {
            kprintln!("[nvgpu] warn: MMU_INVALIDATE timeout");
            break;
        }
        cpu::busy_wait_us(2);
    }
}
