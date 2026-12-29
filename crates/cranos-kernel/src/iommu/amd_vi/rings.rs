use cranos_x86::iommu::{
    AMD_DEV_TABLE_BYTES, AMD_RING_BYTES, MAX_DRIVER_IOPT_PT_PAGES, MAX_IOPT_PD_PAGES,
    MAX_READ_WINDOW_PD_PAGES, PAGE_SIZE_4K,
};

use crate::mem;

pub(in super::super) struct IommuRings {
    pub(in super::super) dev_table_pa: u64,
    pub(in super::super) cmd_buf_pa: u64,
    pub(in super::super) evt_buf_pa: u64,
    pub(in super::super) sem_pa: u64,
    pub(in super::super) io_pml4_pa: u64,
    pub(in super::super) io_pdpt_pa: u64,
    pub(in super::super) io_pd_pas: [u64; MAX_IOPT_PD_PAGES],
    // The pages for a `ReadWindow`, one after the other.
    pub(in super::super) io_window_pds_pa: u64,
    pub(in super::super) io_driver_pts: [u64; MAX_DRIVER_IOPT_PT_PAGES],
    pub(in super::super) driver_probe_mapped_pa: u64,
    pub(in super::super) driver_probe_canary_pa: u64,
}

static mut RINGS: Option<IommuRings> = None;

pub(in super::super) fn get_or_alloc_rings() -> Result<&'static IommuRings, &'static str> {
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
