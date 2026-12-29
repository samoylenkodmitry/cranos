use alloc::string::String;
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::stbridge_vfs_iommu_hotpath::write_iommu_map_err_into;
use cranos_x86::iommu::{
    FlrResult, IommuEventLog, IommuHardware, PAGE_SIZE_4K, PciFuncInfo, QuarantineReason,
    ReadWindow, VTD_FECTL_IM, VTD_GCMD_SRTP, VTD_GCMD_TE, VTD_GSTS_RTPS, VTD_GSTS_TES,
    VTD_REG_FECTL, VTD_REG_FSTS, VTD_REG_GCMD, VTD_REG_GSTS, VTD_REG_RTADDR,
    encode_vtd_rtaddr_legacy, validate_vtd_driver_dma_hpa_width, vtd_context_passthrough,
    vtd_context_slpt, vtd_frcd_is_fault_valid, vtd_frcd_matches_devid, vtd_gcmd_base_from_gsts,
    vtd_root_entry,
};

use crate::ring0;

use super::super::pci_access::{pci_read16, pci_write16, pcie_flr_silenced, quiesce_pci_dma};
use super::super::state::{
    ACTIVE_DRIVER_BDF, IOMMU_OWNER, IOMMU_OWNER_FREE, IOMMU_QUARANTINED, is_quarantined, mmio_rd32,
    mmio_wr32, mmio_wr64,
};
use super::registers::BareMetalVtd;
use super::tables::{build_vtd_slpt_4kib, clflush_page_if_needed, write_vtd_pair, zero_vtd_slpt};

impl IommuHardware for BareMetalVtd {
    fn is_enabled(&self) -> bool {
        (unsafe { mmio_rd32(self.cfg.register_base, VTD_REG_GSTS) } & VTD_GSTS_TES) != 0
    }

    fn read_pci_command(&mut self, func: PciFuncInfo) -> u16 {
        pci_read16(func.bus, func.dev, func.func, 0x04)
    }

    fn write_pci_command(&mut self, func: PciFuncInfo, cmd: u16) {
        pci_write16(func.bus, func.dev, func.func, 0x04, cmd);
    }

    fn quiesce_dma(&mut self, func: PciFuncInfo) -> bool {
        quiesce_pci_dma(func.bus, func.dev, func.func)
    }

    fn flr_func_silenced(&mut self, func: PciFuncInfo) -> Result<FlrResult, String> {
        pcie_flr_silenced(func.bus, func.dev, func.func)
    }

    fn program_and_enable(
        &mut self,
        funcs: &[PciFuncInfo],
        guest_hpa: u64,
        guest_bytes: usize,
    ) -> Result<(), String> {
        let Some(first_func) = funcs.first() else {
            return Err(String::from(
                "Intel VT-d attach requires at least one PCI function",
            ));
        };
        if funcs.iter().any(|f| f.bus != first_func.bus) {
            return Err(String::from(
                "Intel VT-d per-driver isolation requires functions on a single PCI bus",
            ));
        }
        validate_vtd_driver_dma_hpa_width(guest_hpa, guest_bytes, self.cfg.host_addr_width)?;
        for pa in [
            self.tables.root_pa,
            self.tables.pt_ctx_pa,
            self.tables.drv_ctx_pa,
            self.tables.io_pml4_pa,
            self.tables.io_pdpt_pa,
            self.tables.io_pd_pa,
        ]
        .into_iter()
        .chain(self.tables.io_driver_pts.iter().copied())
        {
            validate_vtd_driver_dma_hpa_width(pa, PAGE_SIZE_4K, self.cfg.host_addr_width)?;
        }
        let map_len = self.cfg.size_bytes.clamp(4096, 64 * 1024);
        ring0::map_mmio_uc(self.cfg.register_base, map_len).map_err(|e| {
            let mut msg = String::new();
            write_iommu_map_err_into("map Intel VT-d DRHD ", self.cfg.register_base, e, &mut msg);
            msg
        })?;

        let slpt_root = if self.cfg.slpt_levels == 4 {
            self.tables.io_pml4_pa
        } else {
            self.tables.io_pdpt_pa
        };
        let pt_ctx = vtd_context_passthrough(self.cfg.aw);
        let iso_ctx = vtd_context_slpt(slpt_root, self.domid, self.cfg.aw);
        let pt_root = vtd_root_entry(self.tables.pt_ctx_pa);
        let drv_root = vtd_root_entry(self.tables.drv_ctx_pa);

        unsafe {
            build_vtd_slpt_4kib(self.tables, &self.cfg, guest_hpa, guest_bytes);
            for devfn in 0..256usize {
                write_vtd_pair(self.tables.pt_ctx_pa, devfn, pt_ctx);
                write_vtd_pair(self.tables.drv_ctx_pa, devfn, pt_ctx);
            }
            for func in funcs {
                let devfn = usize::from((func.dev << 3) | (func.func & 7));
                write_vtd_pair(self.tables.drv_ctx_pa, devfn, iso_ctx);
            }
            for bus in 0..256usize {
                write_vtd_pair(self.tables.root_pa, bus, pt_root);
            }
            for func in funcs {
                write_vtd_pair(self.tables.root_pa, usize::from(func.bus), drv_root);
            }
            clflush_page_if_needed(self.tables.pt_ctx_pa, self.cfg.coherent);
            clflush_page_if_needed(self.tables.drv_ctx_pa, self.cfg.coherent);
            clflush_page_if_needed(self.tables.root_pa, self.cfg.coherent);
            fence(Ordering::SeqCst);

            self.saved_fectl = mmio_rd32(self.cfg.register_base, VTD_REG_FECTL);
            mmio_wr32(
                self.cfg.register_base,
                VTD_REG_FECTL,
                self.saved_fectl | VTD_FECTL_IM,
            );
        }
        self.clear_fault_registers();

        unsafe {
            // Legacy root table mode (TTM bits [11:10] == 0).
            mmio_wr64(
                self.cfg.register_base,
                VTD_REG_RTADDR,
                encode_vtd_rtaddr_legacy(self.tables.root_pa),
            );
            let gsts = mmio_rd32(self.cfg.register_base, VTD_REG_GSTS);
            mmio_wr32(
                self.cfg.register_base,
                VTD_REG_GCMD,
                vtd_gcmd_base_from_gsts(gsts) | VTD_GCMD_SRTP,
            );
        }
        if !self.wait_gsts_bit(VTD_GSTS_RTPS, true) {
            unsafe { mmio_wr32(self.cfg.register_base, VTD_REG_FECTL, self.saved_fectl) };
            return Err(String::from("Intel VT-d SRTP acknowledgement timed out"));
        }
        if !self.wbf_if_needed()
            || !self.global_context_invalidate()
            || !self.global_iotlb_invalidate()
        {
            unsafe { mmio_wr32(self.cfg.register_base, VTD_REG_FECTL, self.saved_fectl) };
            return Err(String::from(
                "Intel VT-d pre-enable context/IOTLB invalidation timed out",
            ));
        }
        unsafe {
            let gsts = mmio_rd32(self.cfg.register_base, VTD_REG_GSTS);
            mmio_wr32(
                self.cfg.register_base,
                VTD_REG_GCMD,
                vtd_gcmd_base_from_gsts(gsts) | VTD_GCMD_TE,
            );
        }
        if !self.wait_gsts_bit(VTD_GSTS_TES, true) {
            unsafe {
                let gsts = mmio_rd32(self.cfg.register_base, VTD_REG_GSTS);
                mmio_wr32(
                    self.cfg.register_base,
                    VTD_REG_GCMD,
                    vtd_gcmd_base_from_gsts(gsts) & !VTD_GCMD_TE,
                );
            }
            let disabled = self.wait_gsts_bit(VTD_GSTS_TES, false);
            unsafe { mmio_wr32(self.cfg.register_base, VTD_REG_FECTL, self.saved_fectl) };
            if !disabled {
                IOMMU_QUARANTINED.store(true, Ordering::Release);
            }
            return Err(String::from("Intel VT-d Translation Enable timed out"));
        }
        Ok(())
    }

    fn flush_devids_sync(&mut self, _devids: &[u16]) -> bool {
        self.wbf_if_needed() && self.global_context_invalidate() && self.global_iotlb_invalidate()
    }

    fn write_passthrough_dtes(&mut self, devids: &[u16]) {
        let pt_ctx = vtd_context_passthrough(self.cfg.aw);
        unsafe {
            for &devid in devids {
                let devfn = usize::from((devid & 0xFF) as u8);
                write_vtd_pair(self.tables.drv_ctx_pa, devfn, pt_ctx);
            }
            clflush_page_if_needed(self.tables.drv_ctx_pa, self.cfg.coherent);
        }
        fence(Ordering::SeqCst);
    }

    fn read_event_log(&self) -> IommuEventLog {
        let mut count = 0u32;
        let mut first = None;
        for i in 0..self.cfg.nfr_count {
            let rec = self.read_frcd(i);
            if vtd_frcd_is_fault_valid(rec) {
                if first.is_none() {
                    first = Some(rec);
                }
                count = count.saturating_add(1);
            }
        }
        let fsts = unsafe { mmio_rd32(self.cfg.register_base, VTD_REG_FSTS) };
        if (fsts & 1) != 0 && count == 0 {
            count = 1;
        }
        IommuEventLog { count, first }
    }

    fn has_io_page_fault_for(&self, expected_devid: u16) -> bool {
        for i in 0..self.cfg.nfr_count {
            if vtd_frcd_matches_devid(self.read_frcd(i), expected_devid) {
                return true;
            }
        }
        false
    }

    fn write_read_window(&mut self, window: Option<ReadWindow>) -> Result<(), String> {
        match window {
            Some(_) => Err(String::from("only the IOMMU of AMD can show a window")),
            None => Ok(()),
        }
    }

    fn clear_io_page_tables(&mut self) {
        // Zero ONLY the SLPT pages here (already unreferenced after pass-through Context Entry +
        // synchronous CCMD/IOTLB flush). Root/Context tables stay live until `restore_iommu_registers`
        // disables `GCMD.TE` and confirms `GSTS.TES == 0`.
        unsafe { zero_vtd_slpt(self.tables, self.cfg.coherent) };
    }

    fn restore_iommu_registers(&mut self) {
        unsafe {
            let gsts = mmio_rd32(self.cfg.register_base, VTD_REG_GSTS);
            mmio_wr32(
                self.cfg.register_base,
                VTD_REG_GCMD,
                vtd_gcmd_base_from_gsts(gsts) & !VTD_GCMD_TE,
            );
        }
        let disabled = self.wait_gsts_bit(VTD_GSTS_TES, false);
        self.clear_fault_registers();
        unsafe {
            mmio_wr32(self.cfg.register_base, VTD_REG_FECTL, self.saved_fectl);
        }
        if disabled {
            unsafe {
                core::ptr::write_bytes(self.tables.root_pa as *mut u8, 0, 4096);
                core::ptr::write_bytes(self.tables.pt_ctx_pa as *mut u8, 0, 4096);
                core::ptr::write_bytes(self.tables.drv_ctx_pa as *mut u8, 0, 4096);
                clflush_page_if_needed(self.tables.root_pa, self.cfg.coherent);
                clflush_page_if_needed(self.tables.pt_ctx_pa, self.cfg.coherent);
                clflush_page_if_needed(self.tables.drv_ctx_pa, self.cfg.coherent);
            }
            fence(Ordering::SeqCst);
        } else {
            // Fail closed: keep live pass-through Root/Context tables intact and quarantine IOMMU.
            IOMMU_QUARANTINED.store(true, Ordering::Release);
        }
    }

    fn quarantine_ram(&mut self, guest_hpa: u64, guest_bytes: usize, reason: QuarantineReason) {
        ACTIVE_DRIVER_BDF.store(0, Ordering::Release);
        IOMMU_QUARANTINED.store(true, Ordering::Release);
        if let Some(hook) = self.on_quarantine.take() {
            hook(guest_hpa, guest_bytes, reason);
        }
    }

    fn release_busy_lock(&mut self) {
        ACTIVE_DRIVER_BDF.store(0, Ordering::Release);
        if !is_quarantined() {
            IOMMU_OWNER.store(IOMMU_OWNER_FREE, Ordering::Release);
        }
    }
}
