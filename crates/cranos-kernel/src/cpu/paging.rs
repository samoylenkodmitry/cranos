use core::arch::asm;
use core::arch::x86_64::__cpuid;

use cranos_x86::regs::IA32_PAT_MSR;

use super::features::wrmsr;

pub const PAT_WC_BITS: u64 = 1 << 3; // PWT=1, PCD=0, PAT=0 -> PAT1 = WC
pub const PAT_UC_BITS: u64 = (1 << 3) | (1 << 4); // PWT=1, PCD=1, PAT=0 -> PAT3 = UC

/// Configures IA32_PAT on the current core so:
///   PAT0 = WB (0x06), PAT1 = WC (0x01), PAT2 = UC- (0x07), PAT3 = UC (0x00)
///   PAT4 = WB (0x06), PAT5 = WC (0x01), PAT6 = UC- (0x07), PAT7 = UC (0x00)
/// This makes PWT=1, PCD=0 select Write-Combining for our linear framebuffer.
pub fn configure_pat_wc() {
    let leaf1 = __cpuid(1);
    if (leaf1.edx & (1 << 16)) == 0 {
        return;
    }
    let pat_val: u64 = 0x0007_0106_0007_0106;
    unsafe {
        wrmsr(IA32_PAT_MSR, pat_val);
    }
}

/// Splits any 1 GiB page containing `phys..phys+size` into 2 MiB pages inside
/// the identity map and applies `cache_bits` (e.g. `1 << 3` = PWT for PAT1=WC,
/// or `(1 << 3) | (1 << 4)` = PWT|PCD for PAT3=UC). Return false without memory for a table.
pub fn set_identity_range_cache_attr(
    pml4_phys: u64,
    phys: u64,
    size: u64,
    cache_bits: u64,
) -> bool {
    if pml4_phys == 0 || size == 0 {
        return false;
    }
    const PRESENT: u64 = 1 << 0;
    const WRITABLE: u64 = 1 << 1;
    const HUGE: u64 = 1 << 7;
    const CACHE_MASK: u64 = (1 << 3) | (1 << 4) | (1 << 12);
    const ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;

    let start = phys & !((2 << 20) - 1);
    let end = (phys.saturating_add(size) + (2 << 20) - 1) & !((2 << 20) - 1);

    unsafe {
        let pml4 = &mut *(pml4_phys as *mut [u64; 512]);
        let mut addr = start;
        while addr < end {
            let i4 = ((addr >> 39) & 0x1FF) as usize;
            let i3 = ((addr >> 30) & 0x1FF) as usize;
            let i2 = ((addr >> 21) & 0x1FF) as usize;

            if (pml4[i4] & PRESENT) == 0 {
                let Some(pdpt_phys) = crate::mem::alloc_zeroed_page_phys() else {
                    return false;
                };
                pml4[i4] = pdpt_phys | PRESENT | WRITABLE;
            }
            let pdpt = &mut *((pml4[i4] & ADDR_MASK) as *mut [u64; 512]);

            if (pdpt[i3] & PRESENT) == 0 {
                let Some(pd_phys) = crate::mem::alloc_zeroed_page_phys() else {
                    return false;
                };
                pdpt[i3] = pd_phys | PRESENT | WRITABLE;
            } else if (pdpt[i3] & HUGE) != 0 {
                let Some(pd_phys) = crate::mem::alloc_zeroed_page_phys() else {
                    return false;
                };
                let pd = &mut *(pd_phys as *mut [u64; 512]);
                let gib_base = ((i4 as u64) << 39) | ((i3 as u64) << 30);
                for (m, slot) in pd.iter_mut().enumerate() {
                    *slot = (gib_base | ((m as u64) << 21)) | PRESENT | WRITABLE | HUGE;
                }
                pdpt[i3] = pd_phys | PRESENT | WRITABLE;
            }

            let pd = &mut *((pdpt[i3] & ADDR_MASK) as *mut [u64; 512]);
            let phys_2m = addr;
            if (pd[i2] & PRESENT) == 0 {
                pd[i2] = phys_2m | PRESENT | WRITABLE | HUGE | (cache_bits & CACHE_MASK);
            } else if (pd[i2] & HUGE) != 0 {
                pd[i2] = (pd[i2] & !CACHE_MASK) | (cache_bits & CACHE_MASK);
            }
            addr += 2 << 20;
        }
    }
    reload_page_tables();
    true
}

fn reload_page_tables() {
    unsafe {
        let cr3: u64;
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack));
        asm!("mov cr3, {}", in(reg) cr3, options(nostack));
    }
}
