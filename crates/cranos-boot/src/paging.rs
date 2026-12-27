use core::arch::x86_64::__cpuid;

use cranos_boot_info::{KERNEL_STACK_PAGES, KERNEL_STACK_TOP};

use crate::elf::LoadedKernel;
use crate::uefi::{
    ALLOCATE_ANY_PAGES, ALLOCATE_MAX_ADDRESS, BootServices, EFI_LOADER_DATA, EFI_SUCCESS,
};

const PRESENT: u64 = 1 << 0;
const WRITABLE: u64 = 1 << 1;
const HUGE: u64 = 1 << 7;
const ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;

fn alloc_low_pages(bs: &BootServices, pages: usize) -> Result<u64, &'static str> {
    // Keep PML4 and boot page tables strictly below 4 GiB so the 32-bit
    // protected-mode AP startup trampoline can load CR3 without truncation on
    // high-RAM machines.
    let mut addr = 0xFFFF_F000u64;
    let st = (bs.allocate_pages)(ALLOCATE_MAX_ADDRESS, EFI_LOADER_DATA, pages, &mut addr);
    if st != EFI_SUCCESS {
        return Err("failed to allocate page table page below 4 GiB");
    }
    Ok(addr)
}

struct PageTablePool<'a> {
    bs: &'a BootServices,
    next: u64,
    remaining: usize,
}

impl<'a> PageTablePool<'a> {
    fn new(bs: &'a BootServices, pages: usize) -> Result<Self, &'static str> {
        let base = alloc_low_pages(bs, pages)?;
        Ok(Self {
            bs,
            next: base,
            remaining: pages,
        })
    }

    fn alloc_raw(&mut self) -> Result<u64, &'static str> {
        if self.remaining > 0 {
            let addr = self.next;
            self.next += 4096;
            self.remaining -= 1;
            return Ok(addr);
        }
        alloc_low_pages(self.bs, 1)
    }

    fn alloc_zero(&mut self) -> Result<u64, &'static str> {
        let addr = self.alloc_raw()?;
        unsafe {
            core::ptr::write_bytes(addr as *mut u8, 0, 4096);
        }
        Ok(addr)
    }
}

unsafe fn table_mut(phys: u64) -> &'static mut [u64; 512] {
    unsafe { &mut *(phys as *mut [u64; 512]) }
}

fn ensure_table(
    pool: &mut PageTablePool<'_>,
    entry: &mut u64,
    zero_new: bool,
) -> Result<u64, &'static str> {
    if (*entry & PRESENT) != 0 && (*entry & HUGE) == 0 {
        return Ok(*entry & ADDR_MASK);
    }
    let next = if zero_new {
        pool.alloc_zero()?
    } else {
        pool.alloc_raw()?
    };
    *entry = next | PRESENT | WRITABLE;
    Ok(next)
}

fn map_contiguous_4k(
    pool: &mut PageTablePool<'_>,
    pml4: u64,
    virt_base: u64,
    phys_base: u64,
    pages: u64,
    flags: u64,
) -> Result<(), &'static str> {
    let mut page = 0u64;
    while page < pages {
        let virt = virt_base + page * 4096;
        let phys = phys_base + page * 4096;
        let i4 = ((virt >> 39) & 0x1FF) as usize;
        let i3 = ((virt >> 30) & 0x1FF) as usize;
        let i2 = ((virt >> 21) & 0x1FF) as usize;
        let i1_start = ((virt >> 12) & 0x1FF) as usize;
        let chunk = (pages - page).min((512 - i1_start) as u64) as usize;

        let pdpt = ensure_table(pool, unsafe { &mut table_mut(pml4)[i4] }, true)?;
        let pd = ensure_table(pool, unsafe { &mut table_mut(pdpt)[i3] }, true)?;
        // When filling an entire brand-new 2 MiB PT slice (all 512 entries), skip dead zero-fill.
        let zero_pt = !(i1_start == 0 && chunk == 512);
        let pt = ensure_table(pool, unsafe { &mut table_mut(pd)[i2] }, zero_pt)?;
        let pt_tbl = unsafe { table_mut(pt) };
        for (step, slot) in pt_tbl[i1_start..i1_start + chunk].iter_mut().enumerate() {
            *slot = ((phys + (step as u64) * 4096) & ADDR_MASK) | flags;
        }
        page += chunk as u64;
    }
    Ok(())
}

pub fn cpu_supports_1gib_pages() -> bool {
    let ext = __cpuid(0x8000_0000);
    if ext.eax < 0x8000_0001 {
        return false;
    }
    let feat = __cpuid(0x8000_0001);
    (feat.edx & (1 << 26)) != 0
}

pub struct BuiltPageTables {
    pub pml4_phys: u64,
    pub has_1gib_pages: bool,
}

pub fn build_page_tables(
    bs: &BootServices,
    kernel: &LoadedKernel,
    max_phys_addr: u64,
) -> Result<BuiltPageTables, &'static str> {
    let has_1gib = cpu_supports_1gib_pages();
    let map_gib_usize = if has_1gib {
        0
    } else {
        (max_phys_addr
            .max(64 * 1024 * 1024 * 1024)
            .saturating_add((1 << 30) - 1)
            >> 30)
            .min(128) as usize
    };
    let kernel_pages = kernel.size / 4096;
    let kernel_pts = (kernel_pages as usize).div_ceil(512) + 2;
    let stack_pts = (KERNEL_STACK_PAGES as usize).div_ceil(512) + 2;
    // Batch PML4 + identity PDPT/PDs + higher-half PDPT/PD/PTs into one < 4 GiB UEFI allocation.
    let pool_pages = 2 + map_gib_usize + kernel_pts + stack_pts + 8;
    let mut pool = PageTablePool::new(bs, pool_pages)?;

    let pml4 = pool.alloc_zero()?;

    // Identity-map physical address space: when 1 GiB pages are available, map
    // the full 512 GiB slot 0 (costs just one 4 KiB PDPT page!) so high 64-bit
    // PCIe MMIO BARs (e.g. xHCI at 0x70_0000_0000) are always reachable.
    let id_pdpt = if has_1gib {
        pool.alloc_raw()?
    } else {
        pool.alloc_zero()?
    };
    unsafe {
        table_mut(pml4)[0] = id_pdpt | PRESENT | WRITABLE;
    }

    if has_1gib {
        let pdpt_tbl = unsafe { table_mut(id_pdpt) };
        for (g, slot) in pdpt_tbl.iter_mut().enumerate() {
            *slot = ((g as u64) << 30) | PRESENT | WRITABLE | HUGE;
        }
    } else {
        let id_pdpt_tbl = unsafe { table_mut(id_pdpt) };
        for (g, pdpt_slot) in id_pdpt_tbl[..map_gib_usize].iter_mut().enumerate() {
            let pd = pool.alloc_raw()?;
            *pdpt_slot = pd | PRESENT | WRITABLE;
            let pd_tbl = unsafe { table_mut(pd) };
            let gib_base = (g as u64) << 30;
            for (m, slot) in pd_tbl.iter_mut().enumerate() {
                *slot = (gib_base | ((m as u64) << 21)) | PRESENT | WRITABLE | HUGE;
            }
        }
    }

    // Map higher-half kernel image at 4 KiB granularity (walking PD/PT once per 2 MiB slice).
    map_contiguous_4k(
        &mut pool,
        pml4,
        kernel.virt_base,
        kernel.phys_base,
        kernel_pages,
        PRESENT | WRITABLE,
    )?;

    // Allocate and map 1 MiB kernel stack below KERNEL_STACK_TOP (leaving a
    // guard page unmapped directly beneath the stack).
    let mut stack_phys = 0u64;
    let st = (bs.allocate_pages)(
        ALLOCATE_ANY_PAGES,
        EFI_LOADER_DATA,
        KERNEL_STACK_PAGES as usize,
        &mut stack_phys,
    );
    if st != EFI_SUCCESS {
        return Err("failed to allocate kernel stack");
    }
    unsafe {
        core::ptr::write_bytes(
            stack_phys as *mut u8,
            0,
            (KERNEL_STACK_PAGES * 4096) as usize,
        );
    }
    let stack_bottom = KERNEL_STACK_TOP - KERNEL_STACK_PAGES * 4096;
    map_contiguous_4k(
        &mut pool,
        pml4,
        stack_bottom,
        stack_phys,
        KERNEL_STACK_PAGES,
        PRESENT | WRITABLE,
    )?;

    Ok(BuiltPageTables {
        pml4_phys: pml4,
        has_1gib_pages: has_1gib,
    })
}
