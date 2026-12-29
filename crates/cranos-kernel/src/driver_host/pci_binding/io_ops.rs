use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::driver_sdk::{GrantTable, PciDmaInfo, PciMmioReq};
use cranos_runtime::iommu_domain::DRIVER_DMA_IOVA_BASE;
use cranos_runtime::worker::EACCES;

use crate::iommu;

use super::attach::PciDriverBinding;

impl PciDriverBinding {
    pub(in crate::driver_host) fn poll_pci_irq(
        &self,
        bus: u8,
        dev: u8,
        func: u8,
    ) -> Result<u32, i64> {
        if self.torn_down || self.iommu_guard.is_none() {
            return Err(EACCES);
        }
        let Some(msi) = self.msi_lease.as_ref() else {
            return Err(EACCES);
        };
        if msi.bdf() != (bus, dev, func) {
            return Err(EACCES);
        }
        Ok(msi.poll_count())
    }

    pub fn active_iommu_bdf(&self) -> Option<(u8, u8, u8)> {
        if self.torn_down || self.iommu_guard.is_none() || self.dma_buf.is_none() {
            return None;
        }
        let bdf = (self.target.bus, self.target.dev, self.target.func);
        (iommu::active_driver_domain_bdf() == Some(bdf)).then_some(bdf)
    }

    pub(crate) fn has_pending_irq(&self) -> bool {
        !self.torn_down
            && self
                .msi_lease
                .as_ref()
                .is_some_and(iommu::DriverMsiLease::has_pending)
    }

    pub(crate) fn has_active_iommu(&self) -> bool {
        !self.torn_down && self.iommu_guard.is_some()
    }

    pub(crate) fn has_iommu_fault(&self) -> bool {
        !self.torn_down
            && self
                .iommu_guard
                .as_ref()
                .is_some_and(|g| g.has_io_page_fault_for(self.target.to_func_info().devid()))
    }

    pub(in crate::driver_host) fn cfg_read32(
        &self,
        bus: u8,
        dev: u8,
        func: u8,
        offset: u32,
    ) -> Result<u32, i64> {
        if self.torn_down
            || (self.target.bus, self.target.dev, self.target.func) != (bus, dev, func)
        {
            return Err(EACCES);
        }
        GrantTable::validate_pci_cfg_offset(offset)?;
        Ok(iommu::read_leased_pci_cfg32(&self.pci_lease, offset as u8))
    }

    pub(in crate::driver_host) fn mmio_read(
        &self,
        bus: u8,
        dev: u8,
        func: u8,
        bar_index: u8,
        req: PciMmioReq,
    ) -> Result<u64, i64> {
        if self.torn_down
            || (self.target.bus, self.target.dev, self.target.func) != (bus, dev, func)
        {
            return Err(EACCES);
        }
        let addr = self.bars.validate_mmio(bar_index, req, false)?;
        if let Some(msix) = self.msix_guard
            && msix.overlaps_bar_range(bar_index, u64::from(req.offset), u64::from(req.width))
        {
            return Err(EACCES);
        }
        let val = unsafe {
            match req.width {
                1 => u64::from(read_volatile(addr as *const u8)),
                2 => u64::from(read_volatile(addr as *const u16)),
                4 => u64::from(read_volatile(addr as *const u32)),
                8 => read_volatile(addr as *const u64),
                _ => return Err(EACCES),
            }
        };
        Ok(val)
    }

    pub(in crate::driver_host) fn mmio_write(
        &mut self,
        bus: u8,
        dev: u8,
        func: u8,
        bar_index: u8,
        req: PciMmioReq,
    ) -> Result<(), i64> {
        if self.torn_down
            || (self.target.bus, self.target.dev, self.target.func) != (bus, dev, func)
        {
            return Err(EACCES);
        }
        let addr = self.bars.validate_mmio(bar_index, req, true)?;
        if let Some(msix) = self.msix_guard
            && msix.overlaps_bar_range(bar_index, u64::from(req.offset), u64::from(req.width))
        {
            return Err(EACCES);
        }
        self.mmio_writes = self.mmio_writes.saturating_add(1);
        fence(Ordering::SeqCst);
        unsafe {
            match req.width {
                1 => write_volatile(addr as *mut u8, req.value as u8),
                2 => write_volatile(addr as *mut u16, req.value as u16),
                4 => write_volatile(addr as *mut u32, req.value as u32),
                8 => write_volatile(addr as *mut u64, req.value),
                _ => return Err(EACCES),
            }
        }
        Ok(())
    }

    pub(in crate::driver_host) fn dma_info(
        &self,
        bus: u8,
        dev: u8,
        func: u8,
    ) -> Result<PciDmaInfo, i64> {
        if self.active_iommu_bdf() != Some((bus, dev, func)) {
            return Err(EACCES);
        }
        let Some(buf) = self.dma_buf.as_ref() else {
            return Err(EACCES);
        };
        Ok(PciDmaInfo {
            iova_base: DRIVER_DMA_IOVA_BASE,
            mapped_bytes: buf.bytes as u64,
            bdf_devid: self.target.to_func_info().devid(),
            flags: 1,
        })
    }

    pub(in crate::driver_host) fn dma_write(
        &mut self,
        bus: u8,
        dev: u8,
        func: u8,
        offset: usize,
        data: &[u8],
    ) -> Result<usize, i64> {
        if self.active_iommu_bdf() != Some((bus, dev, func)) {
            return Err(EACCES);
        }
        let Some(buf) = self.dma_buf.as_mut() else {
            return Err(EACCES);
        };
        let end = offset.checked_add(data.len()).ok_or(EACCES)?;
        if end > buf.bytes {
            return Err(EACCES);
        }
        unsafe {
            core::ptr::copy_nonoverlapping(data.as_ptr(), buf.ptr.add(offset), data.len());
        }
        fence(Ordering::SeqCst);
        Ok(data.len())
    }

    pub(in crate::driver_host) fn dma_read(
        &self,
        bus: u8,
        dev: u8,
        func: u8,
        offset: usize,
        out: &mut [u8],
    ) -> Result<usize, i64> {
        if self.active_iommu_bdf() != Some((bus, dev, func)) {
            return Err(EACCES);
        }
        let Some(buf) = self.dma_buf.as_ref() else {
            return Err(EACCES);
        };
        let end = offset.checked_add(out.len()).ok_or(EACCES)?;
        if end > buf.bytes {
            return Err(EACCES);
        }
        fence(Ordering::SeqCst);
        unsafe {
            core::ptr::copy_nonoverlapping(buf.ptr.add(offset), out.as_mut_ptr(), out.len());
        }
        Ok(out.len())
    }
}
