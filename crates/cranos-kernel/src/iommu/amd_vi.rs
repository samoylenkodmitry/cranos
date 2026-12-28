//! Bare-metal AMD-Vi (`IVRS`) IOMMU discovery, DMA ring allocation, v1 4-level I/O page-table
//! programming (2 MiB guest GPU & 4 KiB per-driver), and `IommuHardware` implementation.

use alloc::string::String;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    write_iommu_ivhd_cap_err_into, write_iommu_ivhd_vendor_err_into, write_iommu_map_err_into,
};
use cranos_x86::acpi::{IvrsIvhdHeader, parse_ivrs_first_ivhd};
use cranos_x86::iommu::{
    ADDR_MASK_4K, AMD_CONTROL_IOMMU_EN, AMD_CONTROL_MANAGED_MASK, AMD_DEV_TABLE_BYTES,
    AMD_MMIO_CMD_BUF_OFFSET, AMD_MMIO_CMD_HEAD_OFFSET, AMD_MMIO_CMD_TAIL_OFFSET,
    AMD_MMIO_CONTROL_OFFSET, AMD_MMIO_DEV_TABLE_OFFSET, AMD_MMIO_EVT_BUF_OFFSET,
    AMD_MMIO_EVT_HEAD_OFFSET, AMD_MMIO_EVT_TAIL_OFFSET, AMD_MMIO_EXT_FEATURES_OFFSET,
    AMD_MMIO_MAP_BYTES, AMD_MMIO_STATUS_OFFSET, AMD_RING_BYTES, DRIVER_DMA_IOVA_BASE,
    DRIVER_PCI_DOMID, DTE_FLAG_IR, DTE_FLAG_IW, FlrResult, IommuEventLog, IommuHardware, IommuInfo,
    MAX_DRIVER_IOPT_PT_PAGES, MAX_IOPT_PD_PAGES, MAX_READ_WINDOW_PD_PAGES, PAGE_SIZE_4K,
    PciFuncInfo, QuarantineReason, READ_WINDOW_GPA, ReadWindow, amd_cmd_tail_next,
    amd_event_ring_count, amd_event_ring_entry_offset, branch_iopt_entry, encode_amd_compl_wait,
    encode_amd_dev_table_reg, encode_amd_inv_all_pages, encode_amd_inv_dev_entry,
    encode_amd_ring_base_reg, is_io_page_fault_for_device, isolated_v1_dte, leaf_2m_pde,
    leaf_4k_pte, passthrough_dte,
};
use cranos_x86::pci::{AMD_VENDOR_ID, PCI_CAP_ID_SECDEV};

use crate::acpi;
use crate::cpu;
use crate::mem;
use crate::pci::pci_read32;
use crate::ring0;

use super::pci_access::{
    discover_nvidia_slot_funcs, pci_read16, pci_write16, pcie_flr_silenced, quiesce_pci_dma,
};
use super::state::{
    ACTIVE_DRIVER_BDF, COMPL_SEQ, IOMMU_OWNER, IOMMU_OWNER_FREE, IOMMU_QUARANTINED,
    QuarantineCallback, mmio_rd64, mmio_wr64,
};

pub(super) struct IommuRings {
    pub(super) dev_table_pa: u64,
    pub(super) cmd_buf_pa: u64,
    pub(super) evt_buf_pa: u64,
    pub(super) sem_pa: u64,
    pub(super) io_pml4_pa: u64,
    pub(super) io_pdpt_pa: u64,
    pub(super) io_pd_pas: [u64; MAX_IOPT_PD_PAGES],
    // The pages for a `ReadWindow`, one after the other.
    pub(super) io_window_pds_pa: u64,
    pub(super) io_driver_pts: [u64; MAX_DRIVER_IOPT_PT_PAGES],
    pub(super) driver_probe_mapped_pa: u64,
    pub(super) driver_probe_canary_pa: u64,
}

static mut RINGS: Option<IommuRings> = None;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum IoptMapping {
    Guest2Mib,
    Driver4Kib,
}

pub(super) struct BareMetalIommu {
    mmio_base: u64,
    rings: &'static IommuRings,
    domid: u16,
    mapping: IoptMapping,
    qemu_amdvi_devfn_quirk: bool,
    cmd_tail: u32,
    saved_devtab: u64,
    saved_cmd: u64,
    saved_evt: u64,
    saved_ctrl: u64,
    on_quarantine: Option<QuarantineCallback>,
}

impl BareMetalIommu {
    pub(super) fn new(
        mmio_base: u64,
        rings: &'static IommuRings,
        domid: u16,
        mapping: IoptMapping,
        qemu_amdvi_devfn_quirk: bool,
        on_quarantine: Option<QuarantineCallback>,
    ) -> Self {
        Self {
            mmio_base,
            rings,
            domid,
            mapping,
            qemu_amdvi_devfn_quirk,
            cmd_tail: 0,
            saved_devtab: 0,
            saved_cmd: 0,
            saved_evt: 0,
            saved_ctrl: 0,
            on_quarantine,
        }
    }

    fn push_cmd(&mut self, d: [u32; 4]) {
        let ptr = (self.rings.cmd_buf_pa + (self.cmd_tail as u64)) as *mut u32;
        unsafe {
            for (i, w) in d.iter().enumerate() {
                write_volatile(ptr.add(i), *w);
            }
        }
        self.cmd_tail = amd_cmd_tail_next(self.cmd_tail);
    }
}

pub(super) fn probe_ivrs_validated() -> Result<(IvrsIvhdHeader, u64, u64, u64), String> {
    let tbl = acpi::find_table_bytes(b"IVRS")
        .ok_or_else(|| String::from("ACPI IVRS table not advertised (AMD-Vi unavailable)"))?;
    let ivhd = parse_ivrs_first_ivhd(&tbl).map_err(|err| {
        let mut msg = String::new();
        err.write_message_into(&mut msg);
        msg
    })?;
    let (bus, dev, func) = ivhd.iommu_bdf;
    let vendor = (pci_read32(bus, dev, func, 0x00) & 0xFFFF) as u16;
    if vendor != AMD_VENDOR_ID {
        let mut msg = String::new();
        write_iommu_ivhd_vendor_err_into((bus, dev, func), vendor, &mut msg);
        return Err(msg);
    }
    let cap_id = (pci_read32(bus, dev, func, ivhd.cap_off) & 0xFF) as u8;
    if cap_id != PCI_CAP_ID_SECDEV {
        let mut msg = String::new();
        write_iommu_ivhd_cap_err_into(ivhd.cap_off, cap_id, &mut msg);
        return Err(msg);
    }
    ring0::map_mmio_uc(ivhd.mmio_base, AMD_MMIO_MAP_BYTES).map_err(|e| {
        let mut msg = String::new();
        write_iommu_map_err_into("map AMD-Vi MMIO ", ivhd.mmio_base, e, &mut msg);
        msg
    })?;
    let (ctrl, status, efr) = unsafe {
        (
            mmio_rd64(ivhd.mmio_base, AMD_MMIO_CONTROL_OFFSET),
            mmio_rd64(ivhd.mmio_base, AMD_MMIO_STATUS_OFFSET),
            if ivhd.efr_supported {
                mmio_rd64(ivhd.mmio_base, AMD_MMIO_EXT_FEATURES_OFFSET)
            } else {
                0
            },
        )
    };
    let qemu_amdvi_devfn_quirk = crate::power::snapshot().is_hypervisor && ivhd.qemu_ivrs_oem;
    Ok((
        IvrsIvhdHeader {
            qemu_ivrs_oem: qemu_amdvi_devfn_quirk,
            ..ivhd
        },
        ctrl,
        status,
        efr,
    ))
}

/// Probes the firmware ACPI `IVRS` table and maps the primary AMD-Vi MMIO aperture uncached.
pub fn probe_ivrs() -> Result<IommuInfo, String> {
    let (ivhd, ctrl, status, efr) = probe_ivrs_validated()?;
    Ok(IommuInfo {
        ivrs_len: ivhd.ivrs_len,
        ivhd_type: ivhd.ivhd_type,
        devid: ivhd.devid,
        cap_off: ivhd.cap_off,
        mmio_base: ivhd.mmio_base,
        va_bits: ivhd.va_bits,
        pa_bits: ivhd.pa_bits,
        efr_supported: ivhd.efr_supported,
        ctrl,
        status,
        efr,
        qemu_amdvi_devfn_quirk: ivhd.qemu_ivrs_oem,
        gpu_funcs: discover_nvidia_slot_funcs(),
    })
}

pub(super) fn get_or_alloc_rings() -> Result<&'static IommuRings, &'static str> {
    let slot = core::ptr::addr_of_mut!(RINGS);
    if let Some(r) = unsafe { (*slot).as_ref() } {
        return Ok(r);
    }
    let dev_table_pa = mem::alloc_dma_zeroed(AMD_DEV_TABLE_BYTES, 4096)
        .ok_or("alloc 2 MiB AMD-Vi device table failed")?;
    let cmd_buf_pa =
        mem::alloc_dma_zeroed(AMD_RING_BYTES, 4096).ok_or("alloc AMD-Vi command buffer failed")?;
    let evt_buf_pa =
        mem::alloc_dma_zeroed(AMD_RING_BYTES, 4096).ok_or("alloc AMD-Vi event buffer failed")?;
    let sem_pa =
        mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc AMD-Vi completion semaphore failed")?;
    let io_pml4_pa = mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc AMD-Vi IO PML4 failed")?;
    let io_pdpt_pa = mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc AMD-Vi IO PDPT failed")?;
    let mut io_pd_pas = [0u64; MAX_IOPT_PD_PAGES];
    for entry in &mut io_pd_pas {
        *entry = mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc AMD-Vi IO PD failed")?;
    }
    let io_window_pds_pa = mem::alloc_dma_zeroed(MAX_READ_WINDOW_PD_PAGES * PAGE_SIZE_4K, 4096)
        .ok_or("alloc AMD-Vi window tables failed")?;
    let mut io_driver_pts = [0u64; MAX_DRIVER_IOPT_PT_PAGES];
    for entry in &mut io_driver_pts {
        *entry =
            mem::alloc_dma_zeroed(4096, 4096).ok_or("alloc AMD-Vi 4 KiB driver IO PT failed")?;
    }
    let driver_probe_mapped_pa = mem::alloc_dma_zeroed(PAGE_SIZE_4K, 4096)
        .ok_or("alloc driver probe mapped DMA page failed")?;
    let driver_probe_canary_pa = mem::alloc_dma_zeroed(PAGE_SIZE_4K, 4096)
        .ok_or("alloc driver probe canary DMA page failed")?;
    unsafe {
        *slot = Some(IommuRings {
            dev_table_pa,
            cmd_buf_pa,
            evt_buf_pa,
            sem_pa,
            io_pml4_pa,
            io_pdpt_pa,
            io_pd_pas,
            io_window_pds_pa,
            io_driver_pts,
            driver_probe_mapped_pa,
            driver_probe_canary_pa,
        });
        Ok((*slot).as_ref().unwrap())
    }
}

#[inline]
unsafe fn write_dte_unlocked(dev_table_pa: u64, devid: u16, words: [u64; 4]) {
    let ptr = (dev_table_pa + (devid as u64) * 32) as *mut u64;
    unsafe {
        write_volatile(ptr.add(3), words[3]);
        write_volatile(ptr.add(2), words[2]);
        write_volatile(ptr.add(1), words[1]);
        write_volatile(ptr, words[0]);
    }
}

unsafe fn write_dte(dev_table_pa: u64, devid: u16, words: [u64; 4]) {
    let ptr = (dev_table_pa + (devid as u64) * 32) as *mut u64;
    unsafe {
        write_volatile(ptr.add(3), words[3]);
        write_volatile(ptr.add(2), words[2]);
        write_volatile(ptr.add(1), words[1]);
        fence(Ordering::Release);
        write_volatile(ptr, words[0]);
    }
}

unsafe fn build_io_pt_2mib(rings: &IommuRings, guest_hpa: u64, size_bytes: usize) {
    let rw_present = (1u64 << 0) | DTE_FLAG_IR | DTE_FLAG_IW;
    let layout = cranos_runtime::guest_memory::GuestRamLayout::new(size_bytes);
    unsafe {
        core::ptr::write_bytes(rings.io_pml4_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(rings.io_pdpt_pa as *mut u8, 0, 4096);
        for &pd_pa in &rings.io_pd_pas {
            core::ptr::write_bytes(pd_pa as *mut u8, 0, 4096);
        }
        write_volatile(
            rings.io_pml4_pa as *mut u64,
            rw_present | (3u64 << 9) | (rings.io_pdpt_pa & ADDR_MASK_4K),
        );
        let mut pd_enabled = [false; MAX_IOPT_PD_PAGES];
        let mut map_2m = |gpa: u64, hpa: u64| {
            let chunk = (gpa >> 21) as usize;
            let pd_i = chunk / 512;
            let slot = chunk % 512;
            if pd_i >= MAX_IOPT_PD_PAGES {
                return;
            }
            let pd_pa = rings.io_pd_pas[pd_i];
            if !pd_enabled[pd_i] {
                write_volatile(
                    (rings.io_pdpt_pa as *mut u64).add(pd_i),
                    rw_present | (2u64 << 9) | (pd_pa & ADDR_MASK_4K),
                );
                pd_enabled[pd_i] = true;
            }
            write_volatile((pd_pa as *mut u64).add(slot), leaf_2m_pde(hpa));
        };
        let low_chunks = (layout.low_bytes() >> 21) as usize;
        for i in 0..low_chunks {
            let off = (i as u64) << 21;
            map_2m(off, guest_hpa + off);
        }
        let high_chunks = (layout.high_bytes() >> 21) as usize;
        for i in 0..high_chunks {
            let off = (i as u64) << 21;
            map_2m(
                cranos_runtime::guest_memory::HIGH_RAM_GPA_BASE + off,
                guest_hpa + layout.low_bytes() + off,
            );
        }
    }
}

unsafe fn build_io_pt_4kib(rings: &IommuRings, dma_hpa: u64, size_bytes: usize) {
    let pages = size_bytes >> 12;
    unsafe {
        zero_io_pt(rings);
        if pages == 0 {
            return;
        }
        write_volatile(
            rings.io_pml4_pa as *mut u64,
            branch_iopt_entry(rings.io_pdpt_pa, 3),
        );
        write_volatile(
            rings.io_pdpt_pa as *mut u64,
            branch_iopt_entry(rings.io_pd_pas[0], 2),
        );
        let mut pt_enabled = [false; MAX_DRIVER_IOPT_PT_PAGES];
        for i in 0..pages {
            let iova = DRIVER_DMA_IOVA_BASE + (i as u64) * (PAGE_SIZE_4K as u64);
            let pd_slot = ((iova >> 21) & 0x1FF) as usize;
            let pt_slot = ((iova >> 12) & 0x1FF) as usize;
            if pd_slot >= MAX_DRIVER_IOPT_PT_PAGES {
                break;
            }
            let pt_pa = rings.io_driver_pts[pd_slot];
            if !pt_enabled[pd_slot] {
                write_volatile(
                    (rings.io_pd_pas[0] as *mut u64).add(pd_slot),
                    branch_iopt_entry(pt_pa, 1),
                );
                pt_enabled[pd_slot] = true;
            }
            let hpa = dma_hpa + (i as u64) * (PAGE_SIZE_4K as u64);
            write_volatile((pt_pa as *mut u64).add(pt_slot), leaf_4k_pte(hpa));
        }
    }
    fence(Ordering::SeqCst);
}

unsafe fn zero_io_pt(rings: &IommuRings) {
    unsafe {
        core::ptr::write_bytes(rings.io_pml4_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(rings.io_pdpt_pa as *mut u8, 0, 4096);
        for &pd_pa in &rings.io_pd_pas {
            core::ptr::write_bytes(pd_pa as *mut u8, 0, 4096);
        }
        for &pt_pa in &rings.io_driver_pts {
            core::ptr::write_bytes(pt_pa as *mut u8, 0, 4096);
        }
    }
    fence(Ordering::SeqCst);
}

// Writes the table of the window while the IOMMU works with it. The pages are complete before the first entry
// leads to them. `None` removes these entries, so the pages stay unreachable after the next flush.
unsafe fn write_window_tables(rings: &IommuRings, window: Option<ReadWindow>) {
    let first = (rings.io_pdpt_pa as *mut u64).wrapping_add((READ_WINDOW_GPA >> 30) as usize);
    unsafe {
        for page in 0..MAX_READ_WINDOW_PD_PAGES {
            write_volatile(first.add(page), 0);
        }
        let Some(window) = window else {
            return fence(Ordering::SeqCst);
        };
        core::ptr::write_bytes(
            rings.io_window_pds_pa as *mut u8,
            0,
            MAX_READ_WINDOW_PD_PAGES * PAGE_SIZE_4K,
        );
        for (page, slot, entry) in window.entries() {
            write_volatile(
                (rings.io_window_pds_pa as *mut u64).add(page * 512 + slot),
                entry,
            );
        }
        fence(Ordering::SeqCst);
        for page in 0..window.bytes().div_ceil(1 << 30) {
            let table = rings.io_window_pds_pa + page * PAGE_SIZE_4K as u64;
            write_volatile(
                first.add(page as usize),
                branch_iopt_entry(table, 2) & !DTE_FLAG_IW,
            );
        }
    }
    fence(Ordering::SeqCst);
}

impl IommuHardware for BareMetalIommu {
    fn is_enabled(&self) -> bool {
        (unsafe { mmio_rd64(self.mmio_base, AMD_MMIO_CONTROL_OFFSET) } & AMD_CONTROL_IOMMU_EN) != 0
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
        let pt_dte = passthrough_dte();
        let iso_dte = isolated_v1_dte(self.rings.io_pml4_pa, self.domid);
        unsafe {
            match self.mapping {
                IoptMapping::Guest2Mib => build_io_pt_2mib(self.rings, guest_hpa, guest_bytes),
                IoptMapping::Driver4Kib => build_io_pt_4kib(self.rings, guest_hpa, guest_bytes),
            }
            for id in 0..=u16::MAX {
                write_dte_unlocked(self.rings.dev_table_pa, id, pt_dte);
            }
            fence(Ordering::Release);
            for func in funcs {
                write_dte(self.rings.dev_table_pa, func.devid(), iso_dte);
            }
            fence(Ordering::SeqCst);
            self.saved_devtab = mmio_rd64(self.mmio_base, AMD_MMIO_DEV_TABLE_OFFSET);
            self.saved_cmd = mmio_rd64(self.mmio_base, AMD_MMIO_CMD_BUF_OFFSET);
            self.saved_evt = mmio_rd64(self.mmio_base, AMD_MMIO_EVT_BUF_OFFSET);
            self.saved_ctrl = mmio_rd64(self.mmio_base, AMD_MMIO_CONTROL_OFFSET);
            let base_ctrl = self.saved_ctrl & !AMD_CONTROL_MANAGED_MASK;
            mmio_wr64(self.mmio_base, AMD_MMIO_CONTROL_OFFSET, base_ctrl);
            mmio_wr64(
                self.mmio_base,
                AMD_MMIO_DEV_TABLE_OFFSET,
                encode_amd_dev_table_reg(self.rings.dev_table_pa),
            );
            mmio_wr64(
                self.mmio_base,
                AMD_MMIO_CMD_BUF_OFFSET,
                encode_amd_ring_base_reg(self.rings.cmd_buf_pa),
            );
            mmio_wr64(self.mmio_base, AMD_MMIO_CMD_HEAD_OFFSET, 0);
            mmio_wr64(self.mmio_base, AMD_MMIO_CMD_TAIL_OFFSET, 0);
            mmio_wr64(
                self.mmio_base,
                AMD_MMIO_EVT_BUF_OFFSET,
                encode_amd_ring_base_reg(self.rings.evt_buf_pa),
            );
            mmio_wr64(self.mmio_base, AMD_MMIO_EVT_HEAD_OFFSET, 0);
            mmio_wr64(self.mmio_base, AMD_MMIO_EVT_TAIL_OFFSET, 0);
            mmio_wr64(self.mmio_base, AMD_MMIO_STATUS_OFFSET, 0);
            fence(Ordering::SeqCst);
            mmio_wr64(
                self.mmio_base,
                AMD_MMIO_CONTROL_OFFSET,
                base_ctrl | AMD_CONTROL_MANAGED_MASK,
            );
        }
        self.cmd_tail = 0;
        Ok(())
    }

    fn flush_devids_sync(&mut self, devids: &[u16]) -> bool {
        for &devid in devids {
            self.push_cmd(encode_amd_inv_dev_entry(devid));
        }
        self.push_cmd(encode_amd_inv_all_pages(self.domid));
        let seq = COMPL_SEQ.fetch_add(1, Ordering::AcqRel);
        let sem_ptr = self.rings.sem_pa as *mut u64;
        unsafe { write_volatile(sem_ptr, 0) };
        self.push_cmd(encode_amd_compl_wait(self.rings.sem_pa, seq));
        fence(Ordering::SeqCst);
        unsafe {
            mmio_wr64(
                self.mmio_base,
                AMD_MMIO_CMD_TAIL_OFFSET,
                self.cmd_tail as u64,
            )
        };
        let start = cpu::now_nanos();
        while unsafe { read_volatile(sem_ptr) } != seq {
            if cpu::now_nanos().saturating_sub(start) > 500_000_000 {
                return false;
            }
            core::hint::spin_loop();
        }
        true
    }

    fn write_passthrough_dtes(&mut self, devids: &[u16]) {
        let pt_dte = passthrough_dte();
        for &devid in devids {
            unsafe { write_dte(self.rings.dev_table_pa, devid, pt_dte) };
        }
    }

    fn read_event_log(&self) -> IommuEventLog {
        let (evt_head, evt_tail) = unsafe {
            (
                mmio_rd64(self.mmio_base, AMD_MMIO_EVT_HEAD_OFFSET),
                mmio_rd64(self.mmio_base, AMD_MMIO_EVT_TAIL_OFFSET),
            )
        };
        let count = amd_event_ring_count(evt_head, evt_tail);
        let first = if count > 0 {
            let off = amd_event_ring_entry_offset(evt_head, 0);
            let p = (self.rings.evt_buf_pa + off) as *const u32;
            Some(unsafe {
                [
                    read_volatile(p),
                    read_volatile(p.add(1)),
                    read_volatile(p.add(2)),
                    read_volatile(p.add(3)),
                ]
            })
        } else {
            None
        };
        IommuEventLog { count, first }
    }

    fn has_io_page_fault_for(&self, expected_devid: u16) -> bool {
        let (evt_head, evt_tail) = unsafe {
            (
                mmio_rd64(self.mmio_base, AMD_MMIO_EVT_HEAD_OFFSET),
                mmio_rd64(self.mmio_base, AMD_MMIO_EVT_TAIL_OFFSET),
            )
        };
        let count = amd_event_ring_count(evt_head, evt_tail);
        for i in 0..count {
            let off = amd_event_ring_entry_offset(evt_head, i);
            let p = (self.rings.evt_buf_pa + off) as *const u32;
            let evt = unsafe {
                [
                    read_volatile(p),
                    read_volatile(p.add(1)),
                    read_volatile(p.add(2)),
                    read_volatile(p.add(3)),
                ]
            };
            if is_io_page_fault_for_device(evt, expected_devid, self.qemu_amdvi_devfn_quirk) {
                return true;
            }
        }
        false
    }

    fn write_read_window(&mut self, window: Option<ReadWindow>) -> Result<(), String> {
        unsafe { write_window_tables(self.rings, window) };
        Ok(())
    }

    fn clear_io_page_tables(&mut self) {
        unsafe { zero_io_pt(self.rings) };
    }

    fn restore_iommu_registers(&mut self) {
        unsafe {
            mmio_wr64(
                self.mmio_base,
                AMD_MMIO_CONTROL_OFFSET,
                self.saved_ctrl & !AMD_CONTROL_MANAGED_MASK,
            );
            mmio_wr64(self.mmio_base, AMD_MMIO_DEV_TABLE_OFFSET, self.saved_devtab);
            mmio_wr64(self.mmio_base, AMD_MMIO_CMD_BUF_OFFSET, self.saved_cmd);
            mmio_wr64(self.mmio_base, AMD_MMIO_EVT_BUF_OFFSET, self.saved_evt);
            mmio_wr64(self.mmio_base, AMD_MMIO_CONTROL_OFFSET, self.saved_ctrl);
        }
    }

    fn quarantine_ram(&mut self, guest_hpa: u64, guest_bytes: usize, reason: QuarantineReason) {
        if self.domid == DRIVER_PCI_DOMID {
            ACTIVE_DRIVER_BDF.store(0, Ordering::Release);
        }
        IOMMU_QUARANTINED.store(true, Ordering::Release);
        if let Some(hook) = self.on_quarantine.take() {
            hook(guest_hpa, guest_bytes, reason);
        }
    }

    fn release_busy_lock(&mut self) {
        if self.domid == DRIVER_PCI_DOMID {
            ACTIVE_DRIVER_BDF.store(0, Ordering::Release);
        }
        IOMMU_OWNER.store(IOMMU_OWNER_FREE, Ordering::Release);
    }
}
