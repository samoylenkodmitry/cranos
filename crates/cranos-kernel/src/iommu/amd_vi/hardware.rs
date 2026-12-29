use alloc::string::String;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{Ordering, fence};

use cranos_x86::iommu::{
    AMD_CONTROL_IOMMU_EN, AMD_CONTROL_MANAGED_MASK, AMD_MMIO_CMD_BUF_OFFSET,
    AMD_MMIO_CMD_HEAD_OFFSET, AMD_MMIO_CMD_TAIL_OFFSET, AMD_MMIO_CONTROL_OFFSET,
    AMD_MMIO_DEV_TABLE_OFFSET, AMD_MMIO_EVT_BUF_OFFSET, AMD_MMIO_EVT_HEAD_OFFSET,
    AMD_MMIO_EVT_TAIL_OFFSET, AMD_MMIO_STATUS_OFFSET, DRIVER_PCI_DOMID, FlrResult, IommuEventLog,
    IommuHardware, PciFuncInfo, QuarantineReason, ReadWindow, amd_cmd_tail_next,
    amd_event_ring_count, amd_event_ring_entry_offset, encode_amd_compl_wait,
    encode_amd_dev_table_reg, encode_amd_inv_all_pages, encode_amd_inv_dev_entry,
    encode_amd_ring_base_reg, is_io_page_fault_for_device, isolated_v1_dte, passthrough_dte,
};

use super::super::pci_access::{pci_read16, pci_write16, pcie_flr_silenced, quiesce_pci_dma};
use super::super::state::{
    ACTIVE_DRIVER_BDF, COMPL_SEQ, IOMMU_OWNER, IOMMU_OWNER_FREE, IOMMU_QUARANTINED,
    QuarantineCallback, mmio_rd64, mmio_wr64,
};
use super::iopt::{
    build_io_pt_2mib, build_io_pt_4kib, write_dte, write_dte_unlocked, write_window_tables,
    zero_io_pt,
};
use super::rings::IommuRings;
use crate::cpu;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in super::super) enum IoptMapping {
    Guest2Mib,
    Driver4Kib,
}

pub(in super::super) struct BareMetalIommu {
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
    pub(in super::super) fn new(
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
