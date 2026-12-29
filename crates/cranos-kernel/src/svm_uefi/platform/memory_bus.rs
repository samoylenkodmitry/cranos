use crate::mem;
use crate::npt::NptTable;
use crate::svm::{EFER_LMA, GuestRegs};
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::uefi_mmio::{UefiMmioBus, UefiMmioOp};
use cranos_runtime::virtual_nvme::NvmeGuestMem;

use super::super::disks::SharedNvmeMem;

pub(super) unsafe fn read_phys_u8(
    mem: &GuestMemTable,
    flash_gpa: u64,
    flash_frames: &[u64],
    gpa: u64,
) -> Option<u8> {
    let flash_len = (flash_frames.len() as u64) * PAGE_2M;
    if gpa >= flash_gpa && gpa < flash_gpa + flash_len {
        let off = (gpa - flash_gpa) as usize;
        let hpa = flash_frames[off >> 21] + ((off as u64) & (PAGE_2M - 1));
        return Some(unsafe { core::ptr::read_volatile(hpa as *const u8) });
    }
    unsafe { mem.read_u8(gpa) }
}

pub(in crate::svm_uefi) unsafe fn translate_any_mode(
    mem: &GuestMemTable,
    cr0: u64,
    cr3: u64,
    cr4: u64,
    efer: u64,
    gva: u64,
) -> Option<u64> {
    if (cr0 & 0x8000_0000) == 0 {
        return Some(gva & 0xFFFF_FFFF);
    }
    if (efer & EFER_LMA) != 0 {
        return unsafe { crate::svm_mmio::translate_gva(mem, cr3, gva) };
    }
    let va32 = gva & 0xFFFF_FFFF;
    if (cr4 & (1 << 5)) != 0 {
        // 32-bit PAE
        const ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;
        let pdpt = cr3 & 0xFFFF_FFE0;
        let e3 = unsafe { mem.read_u64(pdpt + ((va32 >> 30) & 3) * 8)? };
        if (e3 & 1) == 0 {
            return None;
        }
        let e2 = unsafe { mem.read_u64((e3 & ADDR_MASK) + ((va32 >> 21) & 0x1FF) * 8)? };
        if (e2 & 1) == 0 {
            return None;
        }
        if (e2 & (1 << 7)) != 0 {
            return Some((e2 & 0x000F_FFFF_FFE0_0000) | (va32 & 0x001F_FFFF));
        }
        let e1 = unsafe { mem.read_u64((e2 & ADDR_MASK) + ((va32 >> 12) & 0x1FF) * 8)? };
        if (e1 & 1) == 0 {
            return None;
        }
        Some((e1 & ADDR_MASK) | (va32 & 0xFFF))
    } else {
        // Legacy 32-bit 2-level paging
        let pd = cr3 & 0xFFFF_F000;
        let pde = unsafe { mem.read_u32(pd + ((va32 >> 22) & 0x3FF) * 4)? } as u64;
        if (pde & 1) == 0 {
            return None;
        }
        if (pde & (1 << 7)) != 0 {
            return Some((pde & 0xFFC0_0000) | (va32 & 0x003F_FFFF));
        }
        let pte = unsafe { mem.read_u32((pde & 0xFFFF_F000) + ((va32 >> 12) & 0x3FF) * 4)? } as u64;
        if (pte & 1) == 0 {
            return None;
        }
        Some((pte & 0xFFFF_F000) | (va32 & 0xFFF))
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::svm_uefi) unsafe fn fetch_uefi_insn(
    mem: &GuestMemTable,
    flash_gpa: u64,
    flash_frames: &[u64],
    cr0: u64,
    cr3: u64,
    cr4: u64,
    efer: u64,
    cs_base: u64,
    rip: u64,
) -> Option<[u8; 15]> {
    let linear = if (efer & EFER_LMA) != 0 {
        rip
    } else {
        cs_base.wrapping_add(rip)
    };
    let flash_len = (flash_frames.len() as u64) * PAGE_2M;
    let mut buf = [0u8; 15];
    let mut copied = 0usize;
    while copied < 15 {
        let va = linear.wrapping_add(copied as u64);
        let Some(gpa) = (unsafe { translate_any_mode(mem, cr0, cr3, cr4, efer, va) }) else {
            if copied > 0 {
                break;
            }
            return None;
        };
        let page_rem = (4096 - (va & 0xFFF) as usize).min(15 - copied);
        if gpa >= flash_gpa && gpa < flash_gpa + flash_len {
            let mut flash_pos = 0usize;
            while flash_pos < page_rem {
                let cur_gpa = gpa + flash_pos as u64;
                if cur_gpa >= flash_gpa + flash_len {
                    if copied + flash_pos > 0 {
                        return Some(buf);
                    }
                    return None;
                }
                let off = (cur_gpa - flash_gpa) as usize;
                let frame_rem =
                    (PAGE_2M as usize - (off & (PAGE_2M as usize - 1))).min(page_rem - flash_pos);
                let hpa = flash_frames[off >> 21] + ((off as u64) & (PAGE_2M - 1));
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        hpa as *const u8,
                        buf[copied + flash_pos..].as_mut_ptr(),
                        frame_rem,
                    );
                }
                flash_pos += frame_rem;
            }
        } else if !unsafe { mem.read_bytes(gpa, &mut buf[copied..copied + page_rem]) } {
            if copied > 0 {
                break;
            }
            return None;
        }
        copied += page_rem;
    }
    Some(buf)
}

pub(in crate::svm_uefi) fn regs_to_array(rax: u64, rsp: u64, r: &GuestRegs) -> [u64; 16] {
    [
        rax, r.rcx, r.rdx, r.rbx, rsp, r.rbp, r.rsi, r.rdi, r.r8, r.r9, r.r10, r.r11, r.r12, r.r13,
        r.r14, r.r15,
    ]
}

pub(in crate::svm_uefi) fn array_to_regs(
    gprs: &[u64; 16],
    rax: &mut u64,
    rsp: &mut u64,
    r: &mut GuestRegs,
) {
    *rax = gprs[0];
    r.rcx = gprs[1];
    r.rdx = gprs[2];
    r.rbx = gprs[3];
    *rsp = gprs[4];
    r.rbp = gprs[5];
    r.rsi = gprs[6];
    r.rdi = gprs[7];
    r.r8 = gprs[8];
    r.r9 = gprs[9];
    r.r10 = gprs[10];
    r.r11 = gprs[11];
    r.r12 = gprs[12];
    r.r13 = gprs[13];
    r.r14 = gprs[14];
    r.r15 = gprs[15];
}

pub(in crate::svm_uefi) struct SvmUefiMmioBus<'a, F> {
    pub(in crate::svm_uefi) npt: &'a mut NptTable,
    pub(in crate::svm_uefi) guest_mem: &'a GuestMemTable,
    pub(in crate::svm_uefi) vm_id: SparseVmId,
    pub(in crate::svm_uefi) cr0: u64,
    pub(in crate::svm_uefi) cr3: u64,
    pub(in crate::svm_uefi) cr4: u64,
    pub(in crate::svm_uefi) efer: u64,
    pub(in crate::svm_uefi) ram_tlb_flush: bool,
    pub(in crate::svm_uefi) mmio_fn: F,
}

impl<F> UefiMmioBus for SvmUefiMmioBus<'_, F>
where
    F: FnMut(UefiMmioOp, &mut NptTable) -> Option<u64>,
{
    fn mmio(&mut self, op: UefiMmioOp) -> Option<u64> {
        (self.mmio_fn)(op, self.npt)
    }

    fn translate_gva(&self, gva: u64) -> Option<u64> {
        unsafe { translate_any_mode(self.guest_mem, self.cr0, self.cr3, self.cr4, self.efer, gva) }
    }

    fn read_ram_linear(&mut self, gva: u64, dst: &mut [u8]) -> bool {
        let mut off = 0usize;
        while off < dst.len() {
            let cur_va = gva.wrapping_add(off as u64);
            let chunk = (4096usize - ((cur_va as usize) & 0xFFF)).min(dst.len() - off);
            let Some(pa) = self.translate_gva(cur_va) else {
                return false;
            };
            let mem = SharedNvmeMem {
                npt: self.npt,
                mem: self.guest_mem,
                vm_id: self.vm_id,
            };
            if !mem.read_gpa(pa, &mut dst[off..off + chunk]) {
                return false;
            }
            off += chunk;
        }
        true
    }

    fn can_write_ram_linear(&self, gva: u64, len: usize) -> bool {
        let mut off = 0usize;
        while off < len {
            let cur_va = gva.wrapping_add(off as u64);
            let chunk = (4096usize - ((cur_va as usize) & 0xFFF)).min(len - off);
            let Some(pa) = self.translate_gva(cur_va) else {
                return false;
            };
            if self.guest_mem.layout().gpa_to_offset(pa, chunk).is_none() {
                return false;
            }
            off += chunk;
        }
        true
    }

    fn write_ram_linear(&mut self, gva: u64, src: &[u8]) -> bool {
        // Two-phase atomic page-straddling write: translate and ensure every spanned page is
        // backed in NPT before writing any byte to guest RAM.
        let mut segs: [(u64, usize, usize); 2] = [(0, 0, 0); 2];
        let mut n_segs = 0usize;
        let mut off = 0usize;
        while off < src.len() {
            if n_segs >= segs.len() {
                return false;
            }
            let cur_va = gva.wrapping_add(off as u64);
            let chunk = (4096usize - ((cur_va as usize) & 0xFFF)).min(src.len() - off);
            let Some(pa) = self.translate_gva(cur_va) else {
                return false;
            };
            if self.guest_mem.layout().gpa_to_offset(pa, chunk).is_none() {
                return false;
            }
            if self
                .npt
                .ensure_ram_range_writable_with(
                    pa,
                    chunk,
                    || mem::alloc_sparse_guest_frame(self.vm_id),
                    || {},
                )
                .is_err()
            {
                return false;
            }
            segs[n_segs] = (pa, off, chunk);
            n_segs += 1;
            off += chunk;
        }
        for &(pa, seg_off, chunk) in &segs[..n_segs] {
            if !unsafe {
                self.guest_mem
                    .write_bytes(pa, &src[seg_off..seg_off + chunk])
            } {
                return false;
            }
        }
        self.ram_tlb_flush = true;
        true
    }
}
