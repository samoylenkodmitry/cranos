use alloc::alloc::{Layout, alloc_zeroed, dealloc};
use alloc::string::String;
use core::arch::x86_64::__cpuid;

use cranos_boot_info::{KERNEL_STACK_PAGES, KERNEL_STACK_TOP};
use cranos_runtime::kernel_boot_s3_search_hotpath::write_warm_oom_error_into;
use cranos_runtime::warm_handoff::{PAGE_SIZE, WarmHandoffPlan};

const PTE_PRESENT: u64 = 1 << 0;
const PTE_WRITABLE: u64 = 1 << 1;
const PTE_HUGE: u64 = 1 << 7;
const PTE_ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;

pub(super) struct PageBlock {
    ptr: *mut u8,
    layout: Layout,
}

unsafe impl Send for PageBlock {}

impl PageBlock {
    pub(super) fn alloc_zeroed(size: usize) -> Result<Self, String> {
        let aligned = size
            .max(PAGE_SIZE as usize)
            .checked_next_multiple_of(PAGE_SIZE as usize)
            .ok_or_else(|| String::from("page block size overflow"))?;
        let layout = Layout::from_size_align(aligned, PAGE_SIZE as usize)
            .map_err(|_| String::from("invalid page block layout"))?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            let mut msg = String::with_capacity(64);
            write_warm_oom_error_into(&mut msg, aligned >> 10);
            return Err(msg);
        }
        Ok(Self { ptr, layout })
    }

    pub(super) fn phys_addr(&self) -> u64 {
        self.ptr as u64
    }

    pub(super) fn size(&self) -> u64 {
        self.layout.size() as u64
    }
}

impl Drop for PageBlock {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { dealloc(self.ptr, self.layout) };
        }
    }
}

pub(super) fn cpu_supports_1gib_pages() -> bool {
    let ext = __cpuid(0x8000_0000);
    if ext.eax < 0x8000_0001 {
        return false;
    }
    (__cpuid(0x8000_0001).edx & (1 << 26)) != 0
}

pub(super) struct LowPagePool {
    next_phys: u64,
    end_phys: u64,
}

impl LowPagePool {
    pub(super) fn new(start_phys: u64, bytes: u64) -> Self {
        Self {
            next_phys: start_phys,
            end_phys: start_phys + bytes,
        }
    }

    fn alloc_zero_page(&mut self) -> Result<u64, String> {
        if self.next_phys + PAGE_SIZE > self.end_phys {
            return Err(String::from(
                "exhausted <4 GiB warm-handoff page-table pool",
            ));
        }
        let page = self.next_phys;
        self.next_phys += PAGE_SIZE;
        unsafe { core::ptr::write_bytes(page as *mut u8, 0, PAGE_SIZE as usize) };
        Ok(page)
    }
}

unsafe fn table_mut(phys: u64) -> &'static mut [u64; 512] {
    unsafe { &mut *(phys as *mut [u64; 512]) }
}

fn ensure_table(pool: &mut LowPagePool, entry: &mut u64) -> Result<u64, String> {
    if (*entry & PTE_PRESENT) != 0 && (*entry & PTE_HUGE) == 0 {
        return Ok(*entry & PTE_ADDR_MASK);
    }
    let next = pool.alloc_zero_page()?;
    *entry = next | PTE_PRESENT | PTE_WRITABLE;
    Ok(next)
}

fn map_4k(
    pool: &mut LowPagePool,
    pml4: u64,
    virt: u64,
    phys: u64,
    flags: u64,
) -> Result<(), String> {
    let i4 = ((virt >> 39) & 0x1FF) as usize;
    let i3 = ((virt >> 30) & 0x1FF) as usize;
    let i2 = ((virt >> 21) & 0x1FF) as usize;
    let i1 = ((virt >> 12) & 0x1FF) as usize;

    let pdpt = ensure_table(pool, unsafe { &mut table_mut(pml4)[i4] })?;
    let pd = ensure_table(pool, unsafe { &mut table_mut(pdpt)[i3] })?;
    let pt = ensure_table(pool, unsafe { &mut table_mut(pd)[i2] })?;
    unsafe {
        table_mut(pt)[i1] = (phys & PTE_ADDR_MASK) | flags;
    }
    Ok(())
}

pub(super) fn build_handoff_page_tables(
    pool: &mut LowPagePool,
    plan: &WarmHandoffPlan,
    stack_phys: u64,
    max_phys_addr: u64,
    has_1gib: bool,
) -> Result<u64, String> {
    let pml4 = pool.alloc_zero_page()?;
    let id_pdpt = pool.alloc_zero_page()?;
    unsafe {
        table_mut(pml4)[0] = id_pdpt | PTE_PRESENT | PTE_WRITABLE;
    }

    if has_1gib {
        let pdpt_tbl = unsafe { table_mut(id_pdpt) };
        for (g, entry) in pdpt_tbl.iter_mut().enumerate() {
            *entry = ((g as u64) << 30) | PTE_PRESENT | PTE_WRITABLE | PTE_HUGE;
        }
    } else {
        let map_gib =
            ((max_phys_addr.max(64 * 1024 * 1024 * 1024) + (1 << 30) - 1) >> 30).clamp(1, 128);
        for g in 0..map_gib as usize {
            let pd = pool.alloc_zero_page()?;
            unsafe {
                table_mut(id_pdpt)[g] = pd | PTE_PRESENT | PTE_WRITABLE;
            }
            let pd_tbl = unsafe { table_mut(pd) };
            for (m, entry) in pd_tbl.iter_mut().enumerate() {
                let phys = ((g as u64) << 30) | ((m as u64) << 21);
                *entry = phys | PTE_PRESENT | PTE_WRITABLE | PTE_HUGE;
            }
        }
    }

    // Map every planned PT_LOAD segment at 4 KiB granularity (matching cranos-boot/src/paging.rs).
    for seg in &plan.segments {
        let v_start = seg.vaddr & !(PAGE_SIZE - 1);
        let p_start = seg.paddr & !(PAGE_SIZE - 1);
        let v_end = (seg.vaddr + seg.memsz + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        let pages = (v_end - v_start) / PAGE_SIZE;
        for p in 0..pages {
            let off = p * PAGE_SIZE;
            map_4k(
                pool,
                pml4,
                v_start + off,
                p_start + off,
                PTE_PRESENT | PTE_WRITABLE,
            )?;
        }
    }

    // Map 1 MiB higher-half kernel stack below KERNEL_STACK_TOP (leaving guard page unmapped).
    let stack_bottom = KERNEL_STACK_TOP - KERNEL_STACK_PAGES * PAGE_SIZE;
    for p in 0..KERNEL_STACK_PAGES {
        map_4k(
            pool,
            pml4,
            stack_bottom + p * PAGE_SIZE,
            stack_phys + p * PAGE_SIZE,
            PTE_PRESENT | PTE_WRITABLE,
        )?;
    }

    Ok(pml4)
}
