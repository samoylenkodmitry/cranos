use core::sync::atomic::{Ordering, fence};

use cranos_x86::iommu::{
    VTD_CCMD_ICC, VTD_FSTS_CLEAR_MASK, VTD_GCMD_WBF, VTD_GSTS_WBFS, VTD_IOTLB_IVT, VTD_REG_CCMD,
    VTD_REG_FSTS, VTD_REG_GCMD, VTD_REG_GSTS, VtdDriverUnitConfig, encode_vtd_global_context_inv,
    encode_vtd_global_iotlb_inv, vtd_gcmd_base_from_gsts,
};

use crate::cpu;

use super::super::state::{QuarantineCallback, mmio_rd32, mmio_rd64, mmio_wr32, mmio_wr64};
use super::tables::VtdTables;

pub(in super::super) struct BareMetalVtd {
    pub(super) cfg: VtdDriverUnitConfig,
    pub(super) tables: &'static VtdTables,
    pub(super) domid: u16,
    pub(super) saved_fectl: u32,
    pub(super) on_quarantine: Option<QuarantineCallback>,
}

impl BareMetalVtd {
    pub(in super::super) fn new(
        cfg: VtdDriverUnitConfig,
        tables: &'static VtdTables,
        domid: u16,
        on_quarantine: Option<QuarantineCallback>,
    ) -> Self {
        Self {
            cfg,
            tables,
            domid,
            saved_fectl: 0,
            on_quarantine,
        }
    }

    pub(super) fn wait_gsts_bit(&self, mask: u32, expect_set: bool) -> bool {
        let start = cpu::now_nanos();
        while cpu::now_nanos().saturating_sub(start) < 500_000_000 {
            let gsts = unsafe { mmio_rd32(self.cfg.register_base, VTD_REG_GSTS) };
            let is_set = (gsts & mask) != 0;
            if is_set == expect_set {
                return true;
            }
            core::hint::spin_loop();
        }
        false
    }

    pub(super) fn wbf_if_needed(&self) -> bool {
        if !self.cfg.rwbf {
            return true;
        }
        unsafe {
            let gsts = mmio_rd32(self.cfg.register_base, VTD_REG_GSTS);
            let cmd = vtd_gcmd_base_from_gsts(gsts) | VTD_GCMD_WBF;
            mmio_wr32(self.cfg.register_base, VTD_REG_GCMD, cmd);
        }
        self.wait_gsts_bit(VTD_GSTS_WBFS, false)
    }

    pub(super) fn global_context_invalidate(&self) -> bool {
        unsafe {
            mmio_wr64(
                self.cfg.register_base,
                VTD_REG_CCMD,
                encode_vtd_global_context_inv(),
            );
        }
        let start = cpu::now_nanos();
        while cpu::now_nanos().saturating_sub(start) < 500_000_000 {
            let v = unsafe { mmio_rd64(self.cfg.register_base, VTD_REG_CCMD) };
            if (v & VTD_CCMD_ICC) == 0 {
                return true;
            }
            core::hint::spin_loop();
        }
        false
    }

    pub(super) fn global_iotlb_invalidate(&self) -> bool {
        let iotlb_off = self.cfg.iro_bytes + 0x08;
        let val = encode_vtd_global_iotlb_inv(self.cfg.dwd, self.cfg.drd);
        unsafe {
            mmio_wr64(self.cfg.register_base, iotlb_off, val);
        }
        let start = cpu::now_nanos();
        while cpu::now_nanos().saturating_sub(start) < 500_000_000 {
            let v = unsafe { mmio_rd64(self.cfg.register_base, iotlb_off) };
            if (v & VTD_IOTLB_IVT) == 0 {
                return true;
            }
            core::hint::spin_loop();
        }
        false
    }

    pub(super) fn clear_fault_registers(&self) {
        for i in 0..self.cfg.nfr_count {
            let hi_off = self.cfg.fro_bytes + (i as u64) * 16 + 8;
            let hi = unsafe { mmio_rd64(self.cfg.register_base, hi_off) };
            if (hi & (1u64 << 63)) != 0 {
                unsafe { mmio_wr64(self.cfg.register_base, hi_off, 1u64 << 63) };
            }
        }
        unsafe {
            mmio_wr32(self.cfg.register_base, VTD_REG_FSTS, VTD_FSTS_CLEAR_MASK);
        }
        fence(Ordering::SeqCst);
    }

    pub(super) fn read_frcd(&self, idx: usize) -> [u32; 4] {
        let off = self.cfg.fro_bytes + (idx as u64) * 16;
        let lo = unsafe { mmio_rd64(self.cfg.register_base, off) };
        let hi = unsafe { mmio_rd64(self.cfg.register_base, off + 8) };
        [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32]
    }
}
