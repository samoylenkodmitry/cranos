use alloc::string::String;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::mem;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory::SLOTS;

use super::super::hypercalls::MAX_NPT_PD_PAGES;
use super::vmcb_io::wr_u64;

pub(crate) struct SvmProbePages {
    pub(crate) hsave_pa: u64,
    pub(crate) vmcb_pa: u64,
    pub(crate) host_vmcb_pa: u64,
    pub(crate) iopm_pa: u64,
    pub(crate) msrpm_pa: u64,
    pub(in crate::svm) npt_pml4_pa: u64,
    pub(in crate::svm) npt_pdpt_pa: u64,
    pub(in crate::svm) npt_pd_pas: [u64; MAX_NPT_PD_PAGES],
    pub(in crate::svm) guest_pa: u64,
}

// The small synchronous VMRUN probe never borrows a suspended VM's pages.
// All VMRUNs execute on the BSP. One allocation per slot avoids partial leaks.
static CONTROL: [std::sync::OnceLock<SvmProbePages>; SLOTS + 1] =
    [const { std::sync::OnceLock::new() }; SLOTS + 1];
static CONTROL_BUSY: [AtomicBool; SLOTS] = [const { AtomicBool::new(false) }; SLOTS];

pub(crate) struct ControlPagesLease {
    slot: usize,
    pub(crate) pages: &'static SvmProbePages,
}

impl ControlPagesLease {
    pub(crate) fn acquire() -> Result<Self, String> {
        for (slot, busy) in CONTROL_BUSY.iter().enumerate() {
            if busy
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                match get_or_alloc_pages(slot) {
                    Ok(pages) => return Ok(Self { slot, pages }),
                    Err(err) => {
                        busy.store(false, Ordering::Release);
                        return Err(err);
                    }
                }
            }
        }
        Err(String::from("all SVM control page slots are busy"))
    }
}

impl Drop for ControlPagesLease {
    fn drop(&mut self) {
        CONTROL_BUSY[self.slot].store(false, Ordering::Release);
    }
}

pub(crate) fn get_or_alloc_pages(slot: usize) -> Result<&'static SvmProbePages, String> {
    let cell = &CONTROL[slot];
    if cell.get().is_none() {
        let probe = slot == SLOTS;
        let size = if probe {
            4 << 20
        } else {
            (10 + MAX_NPT_PD_PAGES) * 4096
        };
        let align = if probe { 2 << 20 } else { 4096 };
        let base = mem::alloc_dma_zeroed(size, align).ok_or("alloc SVM control pages failed")?;
        let page = |i: usize| base + (i * 4096) as u64;
        let _ = cell.set(SvmProbePages {
            hsave_pa: page(0),
            vmcb_pa: page(1),
            host_vmcb_pa: page(2),
            iopm_pa: page(3),  // three pages
            msrpm_pa: page(6), // two pages
            npt_pml4_pa: page(8),
            npt_pdpt_pa: page(9),
            npt_pd_pas: core::array::from_fn(|i| page(10 + i)),
            guest_pa: if probe { base + (2 << 20) } else { 0 },
        });
    }
    Ok(cell.get().expect("SVM control pages initialized"))
}

pub(in crate::svm) unsafe fn write_mp_tables_to_guest(
    mem: &GuestMemTable,
    mp: &cranos_runtime::mp_table::MpTables,
) {
    unsafe {
        let _ = mem.write_bytes(cranos_runtime::mp_table::MP_FP_GPA, &mp.floating_pointer);
        let _ = mem.write_bytes(cranos_runtime::mp_table::MP_CFG_GPA, &mp.config_table);
    }
}

pub(in crate::svm) unsafe fn write_linux_e820(
    mem: &GuestMemTable,
    boot_params_gpa: u64,
    include_ecam: bool,
) {
    let layout = mem.layout();
    let (high_start, high_end) = layout
        .high_gpa_range()
        .map_or((0u64, 0u64), |r| (r.start, r.end));
    let (count, entries) = crate::ring3_vmm::build_linux_e820_ring3(
        layout.low_bytes(),
        high_start,
        high_end,
        include_ecam,
    )
    .unwrap_or_else(|| {
        let mut entries = [0u8; 20 * 4];
        let mut count = 0u8;
        let mut push = |addr: u64, size: u64, ty: u32| {
            let base = (count as usize) * 20;
            entries[base..base + 8].copy_from_slice(&addr.to_le_bytes());
            entries[base + 8..base + 16].copy_from_slice(&size.to_le_bytes());
            entries[base + 16..base + 20].copy_from_slice(&ty.to_le_bytes());
            count += 1;
        };
        push(0, 0x0009_FC00, 1);
        push(
            0x0010_0000,
            layout.low_bytes().saturating_sub(0x0010_0000),
            1,
        );
        if include_ecam {
            push(
                crate::pci_passthrough::VIRTUAL_ECAM_BASE,
                crate::pci_passthrough::VIRTUAL_ECAM_SIZE,
                2,
            );
        }
        if high_end > high_start {
            push(high_start, high_end - high_start, 1);
        }
        (count, entries)
    });
    unsafe {
        let _ = mem.write_bytes(boot_params_gpa + 0x2D0, &entries[..(count as usize) * 20]);
        let _ = mem.write_u8(boot_params_gpa + 0x1E8, count);
    }
}

pub(in crate::svm) unsafe fn map_npt_2mib(
    pages: &SvmProbePages,
    guest_hpa: u64,
    size_bytes: usize,
) {
    unsafe {
        core::ptr::write_bytes(pages.npt_pml4_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(pages.npt_pdpt_pa as *mut u8, 0, 4096);
        wr_u64(pages.npt_pml4_pa, 0, pages.npt_pdpt_pa | 0x07);
        let max_chunks = MAX_NPT_PD_PAGES * 512;
        let chunks = size_bytes.div_ceil(2 << 20).min(max_chunks);
        let pds_needed = chunks.div_ceil(512);
        for (pd_i, &pd_pa) in pages.npt_pd_pas.iter().take(pds_needed).enumerate() {
            core::ptr::write_bytes(pd_pa as *mut u8, 0, 4096);
            wr_u64(pages.npt_pdpt_pa, pd_i * 8, pd_pa | 0x07);
        }
        for i in 0..chunks {
            let pd_pa = pages.npt_pd_pas[i / 512];
            let slot = i % 512;
            wr_u64(pd_pa, slot * 8, (guest_hpa + (i as u64) * (2 << 20)) | 0x87);
        }
    }
}
