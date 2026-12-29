use core::arch::asm;
use core::sync::atomic::Ordering;

use super::layout::{
    CODE_PHYS, DATA_PHYS, PAGE_SIZE, PTE_NX, PTE_PRESENT, PTE_USER, PTE_WRITABLE,
    SANDBOX_CODE_PAGES, SANDBOX_CODE_SIZE, SANDBOX_DATA_PAGES, SANDBOX_DATA_SIZE, SANDBOX_FAULTS,
    SANDBOX_NX_ENABLED, SANDBOX_READY, SANDBOX_RUNS, SANDBOX_STACK_PAGES, SANDBOX_STACK_SIZE,
    STACK_PHYS,
};
use super::selftest::{check_exchange, verify_isolation};
use crate::cpu;
use crate::kprintln;
use crate::mem;

/// Set up the same protected mappings on every boot. Exercise the invocation
/// boundary before running applications. Diagnostic boots also run the
/// hardware fault suite, including a deliberate timer overrun.
pub fn init(pml4_phys: u64, diagnostics: bool) {
    if pml4_phys == 0 {
        return;
    }
    let nx_ok = cpu::enable_nxe_on_current_core();
    SANDBOX_NX_ENABLED.store(nx_ok, Ordering::Release);
    let nx_flag = if nx_ok { PTE_NX } else { 0 };

    // Firmware may place 64-bit PCI BARs in this 512 GiB slot. Keep the
    // supervisor-only sibling PDPT entries created during device discovery.
    // Never replace a live mapping at the sandbox's fixed ABI address.
    let parent = unsafe { (*(pml4_phys as *const [u64; 512]))[1] };
    let pdpt_phys = if parent & PTE_PRESENT != 0 {
        let phys = parent & 0x000F_FFFF_FFFF_F000;
        let table = unsafe { &*(phys as *const [u64; 512]) };
        if table[0] & PTE_PRESENT != 0 || table.iter().any(|e| e & PTE_USER != 0) {
            kprintln!("[sandbox] Address space occupied, leaving existing mappings intact");
            return;
        }
        phys
    } else if let Some(phys) = mem::alloc_zeroed_page_phys() {
        phys
    } else {
        kprintln!("[sandbox] Failed to allocate PDPT");
        return;
    };
    let Some(pd_phys) = mem::alloc_zeroed_page_phys() else {
        kprintln!("[sandbox] Failed to allocate PD");
        return;
    };
    let Some(pt_phys) = mem::alloc_zeroed_page_phys() else {
        kprintln!("[sandbox] Failed to allocate PT");
        return;
    };
    let Some(code_phys) = mem::alloc_dma_zeroed(SANDBOX_CODE_SIZE, PAGE_SIZE) else {
        kprintln!("[sandbox] Failed to allocate 64 KiB code buffer");
        return;
    };
    let Some(data_phys) = mem::alloc_dma_zeroed(SANDBOX_DATA_SIZE, PAGE_SIZE) else {
        kprintln!("[sandbox] Failed to allocate 64 KiB scratch buffer");
        return;
    };
    let Some(stack_phys) = mem::alloc_dma_zeroed(SANDBOX_STACK_SIZE, PAGE_SIZE) else {
        kprintln!("[sandbox] Failed to allocate 32 KiB stack buffer");
        return;
    };

    unsafe {
        let pml4 = &mut *(pml4_phys as *mut [u64; 512]);
        let pdpt = &mut *(pdpt_phys as *mut [u64; 512]);
        let pd = &mut *(pd_phys as *mut [u64; 512]);
        let pt = &mut *(pt_phys as *mut [u64; 512]);

        // PT[0]: unmapped guard page (0x80_0000_0000)
        // PT[1..17]: 64 KiB CODE (Read + Execute ONLY, W=0, NX=0)
        for i in 0..SANDBOX_CODE_PAGES {
            pt[1 + i] = (code_phys + (i * PAGE_SIZE) as u64) | PTE_PRESENT | PTE_USER;
        }
        // PT[17]: unmapped guard page (0x80_0001_1000)
        // PT[18..34]: 64 KiB DATA/SCRATCH (Read + Write + NX)
        for i in 0..SANDBOX_DATA_PAGES {
            pt[18 + i] = (data_phys + (i * PAGE_SIZE) as u64)
                | PTE_PRESENT
                | PTE_WRITABLE
                | PTE_USER
                | nx_flag;
        }
        // PT[34]: unmapped guard page (0x80_0002_2000, stack overflow guard)
        // PT[35..43]: 32 KiB USER STACK (Read + Write + NX)
        for i in 0..SANDBOX_STACK_PAGES {
            pt[35 + i] = (stack_phys + (i * PAGE_SIZE) as u64)
                | PTE_PRESENT
                | PTE_WRITABLE
                | PTE_USER
                | nx_flag;
        }
        // PT[43]: unmapped guard page (0x80_0002_B000, stack underflow guard)

        pd[0] = pt_phys | PTE_PRESENT | PTE_WRITABLE | PTE_USER;
        pdpt[0] = pd_phys | PTE_PRESENT | PTE_WRITABLE | PTE_USER;
        pml4[1] = parent | pdpt_phys | PTE_PRESENT | PTE_WRITABLE | PTE_USER;

        // Flush CR3 so PML4[1] mappings are immediately active.
        let cr3: u64;
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack));
        asm!("mov cr3, {}", in(reg) cr3, options(nomem, nostack));
    }

    CODE_PHYS.store(code_phys, Ordering::Release);
    DATA_PHYS.store(data_phys, Ordering::Release);
    STACK_PHYS.store(stack_phys, Ordering::Release);
    SANDBOX_READY.store(true, Ordering::Release);

    let ok_exchange = check_exchange();
    if ok_exchange {
        kprintln!("[sandbox] exchange verified owner=exclusive fault=discarded pages=clean");
    } else {
        kprintln!("[sandbox] exchange verification failed");
    }
    if diagnostics {
        verify_isolation(nx_ok, ok_exchange);
    }
    // User telemetry starts after all boot checks.
    SANDBOX_RUNS.store(0, Ordering::Release);
    SANDBOX_FAULTS.store(0, Ordering::Release);
}
