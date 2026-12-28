//! Bare-metal Intel VT-d (`DMAR`) discovery, SLPT 4 KiB per-driver root/context/page-table
//! programming, cache coherency (`CLFLUSH`), and `IommuHardware` implementation.

use alloc::string::String;
use alloc::vec::Vec;
use core::ptr::write_volatile;
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    write_iommu_map_err_into, write_iommu_vtd_unresponsive_err_into,
};
use cranos_x86::iommu::{
    DRIVER_DMA_IOVA_BASE, DmarDrhd, DmarTable, FlrResult, IommuEventLog, IommuHardware,
    MAX_DRIVER_IOPT_PT_PAGES, PAGE_SIZE_4K, PciDeviceTarget, PciFuncInfo, QuarantineReason,
    ReadWindow, VTD_CCMD_ICC, VTD_FECTL_IM, VTD_FSTS_CLEAR_MASK, VTD_GCMD_SRTP, VTD_GCMD_TE,
    VTD_GCMD_WBF, VTD_GSTS_RTPS, VTD_GSTS_TES, VTD_GSTS_WBFS, VTD_IOTLB_IVT, VTD_REG_CAP,
    VTD_REG_CCMD, VTD_REG_ECAP, VTD_REG_FECTL, VTD_REG_FSTS, VTD_REG_GCMD, VTD_REG_GSTS,
    VTD_REG_RTADDR, VTD_REG_VER, VtdDriverUnitConfig, VtdInfo, VtdRegSnapshot, VtdUnitInfo,
    encode_vtd_global_context_inv, encode_vtd_global_iotlb_inv, encode_vtd_rtaddr_legacy,
    parse_dmar, select_vtd_drhd_index_for_bdf_with_bridges, validate_vtd_driver_dma_hpa_width,
    validate_vtd_unit_for_driver_isolation, vtd_context_passthrough, vtd_context_slpt,
    vtd_frcd_is_fault_valid, vtd_frcd_matches_devid, vtd_gcmd_base_from_gsts, vtd_root_entry,
    vtd_slpt_branch, vtd_slpt_leaf_4k,
};

use crate::acpi;
use crate::cpu;
use crate::mem;
use crate::ring0;

use super::pci_access::{
    pci_bridge_bus_range, pci_read16, pci_write16, pcie_flr_silenced, quiesce_pci_dma,
};
use super::state::{
    ACTIVE_DRIVER_BDF, IOMMU_OWNER, IOMMU_OWNER_FREE, IOMMU_QUARANTINED, QuarantineCallback,
    is_quarantined, mmio_rd32, mmio_rd64, mmio_wr32, mmio_wr64,
};

pub(super) struct VtdTables {
    pub(super) root_pa: u64,
    pub(super) pt_ctx_pa: u64,
    pub(super) drv_ctx_pa: u64,
    pub(super) io_pml4_pa: u64,
    pub(super) io_pdpt_pa: u64,
    pub(super) io_pd_pa: u64,
    pub(super) io_driver_pts: [u64; MAX_DRIVER_IOPT_PT_PAGES],
    pub(super) probe_mapped_pa: u64,
    pub(super) probe_canary_pa: u64,
}

static mut VTD_TABLES: Option<VtdTables> = None;

pub(super) struct BareMetalVtd {
    cfg: VtdDriverUnitConfig,
    tables: &'static VtdTables,
    domid: u16,
    saved_fectl: u32,
    on_quarantine: Option<QuarantineCallback>,
}

impl BareMetalVtd {
    pub(super) fn new(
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

    fn wait_gsts_bit(&self, mask: u32, expect_set: bool) -> bool {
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

    fn wbf_if_needed(&self) -> bool {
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

    fn global_context_invalidate(&self) -> bool {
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

    fn global_iotlb_invalidate(&self) -> bool {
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

    fn clear_fault_registers(&self) {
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

    fn read_frcd(&self, idx: usize) -> [u32; 4] {
        let off = self.cfg.fro_bytes + (idx as u64) * 16;
        let lo = unsafe { mmio_rd64(self.cfg.register_base, off) };
        let hi = unsafe { mmio_rd64(self.cfg.register_base, off + 8) };
        [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32]
    }
}

fn probe_single_drhd_regs(drhd: &DmarDrhd) -> Result<VtdRegSnapshot, String> {
    let map_len = drhd.size_bytes.clamp(4096, 64 * 1024);
    ring0::map_mmio_uc(drhd.register_base, map_len).map_err(|e| {
        let mut msg = String::new();
        write_iommu_map_err_into("map Intel VT-d DRHD MMIO ", drhd.register_base, e, &mut msg);
        msg
    })?;
    let regs = unsafe {
        VtdRegSnapshot {
            ver: mmio_rd32(drhd.register_base, VTD_REG_VER),
            cap: mmio_rd64(drhd.register_base, VTD_REG_CAP),
            ecap: mmio_rd64(drhd.register_base, VTD_REG_ECAP),
            gsts: mmio_rd32(drhd.register_base, VTD_REG_GSTS),
        }
    };
    if regs.ver == 0 || regs.ver == 0xFFFF_FFFF || regs.cap == u64::MAX {
        let mut msg = String::new();
        write_iommu_vtd_unresponsive_err_into(drhd.register_base, regs.ver, regs.cap, &mut msg);
        return Err(msg);
    }
    Ok(regs)
}

fn probe_dmar_regs(table: &DmarTable, regs_out: &mut Vec<VtdRegSnapshot>) -> Result<(), String> {
    regs_out.clear();
    regs_out.reserve(table.drhds.len());
    for drhd in &table.drhds {
        regs_out.push(probe_single_drhd_regs(drhd)?);
    }
    Ok(())
}

pub(super) fn check_dmar_present() -> Result<(DmarTable, Vec<VtdRegSnapshot>), String> {
    let tbl = acpi::find_table_bytes(b"DMAR")
        .ok_or_else(|| String::from("ACPI DMAR table not advertised (Intel VT-d unavailable)"))?;
    let table = parse_dmar(&tbl)?;
    let mut regs = Vec::with_capacity(table.drhds.len());
    probe_dmar_regs(&table, &mut regs)?;
    Ok((table, regs))
}

/// Probes the firmware ACPI `DMAR` table (Intel VT-d) and snapshots MMIO capabilities for every DRHD.
pub fn probe_dmar() -> Result<VtdInfo, String> {
    let (table, regs) = check_dmar_present()?;
    let mut units = Vec::with_capacity(table.drhds.len());
    for (drhd, reg) in table.drhds.iter().zip(regs) {
        units.push(VtdUnitInfo {
            drhd: drhd.clone(),
            regs: reg,
        });
    }
    Ok(VtdInfo { table, units })
}

pub(super) fn check_vtd_any_isolatable() -> bool {
    let Some(tbl) = acpi::find_table_bytes(b"DMAR") else {
        return false;
    };
    let Ok(table) = parse_dmar(&tbl) else {
        return false;
    };
    let mut any_isolatable = false;
    for drhd in &table.drhds {
        let Ok(reg) = probe_single_drhd_regs(drhd) else {
            return false;
        };
        if validate_vtd_unit_for_driver_isolation(drhd, reg, table.host_addr_width).is_ok() {
            any_isolatable = true;
        }
    }
    any_isolatable
}

pub(super) fn resolve_vtd_unit_for_target(
    vtd: &VtdInfo,
    target: PciDeviceTarget,
) -> Result<VtdDriverUnitConfig, String> {
    let idx = select_vtd_drhd_index_for_bdf_with_bridges(
        &vtd.table,
        target.bus,
        target.dev,
        target.func,
        pci_bridge_bus_range,
    )?;
    let unit = vtd
        .units
        .get(idx)
        .ok_or_else(|| String::from("selected Intel VT-d DRHD index out of range"))?;
    validate_vtd_unit_for_driver_isolation(&unit.drhd, unit.regs, vtd.table.host_addr_width)
}

pub(super) fn get_or_alloc_vtd_tables() -> Result<&'static VtdTables, &'static str> {
    let slot = core::ptr::addr_of_mut!(VTD_TABLES);
    if let Some(t) = unsafe { (*slot).as_ref() } {
        return Ok(t);
    }
    let root_pa = mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc Intel VT-d root table failed")?;
    let pt_ctx_pa = mem::alloc_dma_zeroed(4096, 4096)
        .ok_or("alloc Intel VT-d passthrough context table failed")?;
    let drv_ctx_pa =
        mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc Intel VT-d driver context table failed")?;
    let io_pml4_pa =
        mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc Intel VT-d SLPT PML4 failed")?;
    let io_pdpt_pa =
        mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc Intel VT-d SLPT PDPT failed")?;
    let io_pd_pa = mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc Intel VT-d SLPT PD failed")?;
    let mut io_driver_pts = [0u64; MAX_DRIVER_IOPT_PT_PAGES];
    for pt in &mut io_driver_pts {
        *pt = mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc Intel VT-d 4 KiB SLPT PT failed")?;
    }
    let probe_mapped_pa =
        mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc Intel VT-d probe mapped DMA page failed")?;
    let probe_canary_pa =
        mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc Intel VT-d probe canary DMA page failed")?;
    unsafe {
        *slot = Some(VtdTables {
            root_pa,
            pt_ctx_pa,
            drv_ctx_pa,
            io_pml4_pa,
            io_pdpt_pa,
            io_pd_pa,
            io_driver_pts,
            probe_mapped_pa,
            probe_canary_pa,
        });
        Ok((*slot).as_ref().unwrap())
    }
}

#[inline]
unsafe fn clflush_page_if_needed(pa: u64, coherent: bool) {
    if coherent {
        return;
    }
    let mut off = 0u64;
    while off < 4096 {
        unsafe {
            core::arch::asm!(
                "clflush [{}]",
                in(reg) (pa + off),
                options(nostack, preserves_flags)
            );
        }
        off += 64;
    }
    unsafe {
        core::arch::asm!("mfence", options(nostack, preserves_flags));
    }
}

#[inline]
unsafe fn write_vtd_pair(base_pa: u64, index: usize, entry: [u64; 2]) {
    let ptr = (base_pa + (index as u64) * 16) as *mut u64;
    unsafe {
        write_volatile(ptr, entry[0]);
        write_volatile(ptr.add(1), entry[1]);
    }
}

unsafe fn zero_vtd_slpt(tables: &VtdTables, coherent: bool) {
    unsafe {
        core::ptr::write_bytes(tables.io_pml4_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(tables.io_pdpt_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(tables.io_pd_pa as *mut u8, 0, 4096);
        clflush_page_if_needed(tables.io_pml4_pa, coherent);
        clflush_page_if_needed(tables.io_pdpt_pa, coherent);
        clflush_page_if_needed(tables.io_pd_pa, coherent);
        for &pt_pa in &tables.io_driver_pts {
            core::ptr::write_bytes(pt_pa as *mut u8, 0, 4096);
            clflush_page_if_needed(pt_pa, coherent);
        }
    }
    fence(Ordering::SeqCst);
}

unsafe fn build_vtd_slpt_4kib(
    tables: &VtdTables,
    cfg: &VtdDriverUnitConfig,
    dma_hpa: u64,
    size_bytes: usize,
) {
    let pages = size_bytes >> 12;
    unsafe {
        zero_vtd_slpt(tables, cfg.coherent);
        if pages == 0 {
            return;
        }
        if cfg.slpt_levels == 4 {
            write_volatile(
                tables.io_pml4_pa as *mut u64,
                vtd_slpt_branch(tables.io_pdpt_pa),
            );
            clflush_page_if_needed(tables.io_pml4_pa, cfg.coherent);
        }
        write_volatile(
            tables.io_pdpt_pa as *mut u64,
            vtd_slpt_branch(tables.io_pd_pa),
        );
        clflush_page_if_needed(tables.io_pdpt_pa, cfg.coherent);
        let mut pt_enabled = [false; MAX_DRIVER_IOPT_PT_PAGES];
        for i in 0..pages {
            let iova = DRIVER_DMA_IOVA_BASE + (i as u64) * (PAGE_SIZE_4K as u64);
            let pd_slot = ((iova >> 21) & 0x1FF) as usize;
            let pt_slot = ((iova >> 12) & 0x1FF) as usize;
            if pd_slot >= MAX_DRIVER_IOPT_PT_PAGES {
                break;
            }
            let pt_pa = tables.io_driver_pts[pd_slot];
            if !pt_enabled[pd_slot] {
                write_volatile(
                    (tables.io_pd_pa as *mut u64).add(pd_slot),
                    vtd_slpt_branch(pt_pa),
                );
                pt_enabled[pd_slot] = true;
            }
            let hpa = dma_hpa + (i as u64) * (PAGE_SIZE_4K as u64);
            write_volatile((pt_pa as *mut u64).add(pt_slot), vtd_slpt_leaf_4k(hpa));
        }
        clflush_page_if_needed(tables.io_pd_pa, cfg.coherent);
        for (idx, enabled) in pt_enabled.iter().enumerate() {
            if *enabled {
                clflush_page_if_needed(tables.io_driver_pts[idx], cfg.coherent);
            }
        }
    }
    fence(Ordering::SeqCst);
}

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
