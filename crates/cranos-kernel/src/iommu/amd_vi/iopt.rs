use core::ptr::write_volatile;
use core::sync::atomic::{Ordering, fence};

use cranos_x86::iommu::{
    ADDR_MASK_4K, DRIVER_DMA_IOVA_BASE, DTE_FLAG_IR, DTE_FLAG_IW, MAX_DRIVER_IOPT_PT_PAGES,
    MAX_IOPT_PD_PAGES, MAX_READ_WINDOW_PD_PAGES, PAGE_SIZE_4K, READ_WINDOW_GPA, ReadWindow,
    branch_iopt_entry, leaf_2m_pde, leaf_4k_pte,
};

use super::rings::IommuRings;

#[inline]
pub(super) unsafe fn write_dte_unlocked(dev_table_pa: u64, devid: u16, words: [u64; 4]) {
    let ptr = (dev_table_pa + (devid as u64) * 32) as *mut u64;
    unsafe {
        write_volatile(ptr.add(3), words[3]);
        write_volatile(ptr.add(2), words[2]);
        write_volatile(ptr.add(1), words[1]);
        write_volatile(ptr, words[0]);
    }
}

pub(super) unsafe fn write_dte(dev_table_pa: u64, devid: u16, words: [u64; 4]) {
    let ptr = (dev_table_pa + (devid as u64) * 32) as *mut u64;
    unsafe {
        write_volatile(ptr.add(3), words[3]);
        write_volatile(ptr.add(2), words[2]);
        write_volatile(ptr.add(1), words[1]);
        fence(Ordering::Release);
        write_volatile(ptr, words[0]);
    }
}

pub(super) unsafe fn build_io_pt_2mib(rings: &IommuRings, guest_hpa: u64, size_bytes: usize) {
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

pub(super) unsafe fn build_io_pt_4kib(rings: &IommuRings, dma_hpa: u64, size_bytes: usize) {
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

pub(super) unsafe fn zero_io_pt(rings: &IommuRings) {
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
pub(super) unsafe fn write_window_tables(rings: &IommuRings, window: Option<ReadWindow>) {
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
