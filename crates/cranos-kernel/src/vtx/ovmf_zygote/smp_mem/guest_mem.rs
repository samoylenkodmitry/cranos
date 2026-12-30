use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::virtual_nvme::NvmeGuestMem;
use cranos_runtime::vtx_ept::{CR0_PG, EFER_LMA};

use super::super::super::ept::SparseVmFramesGuard;

pub(in crate::vtx::ovmf_zygote) struct FrameBackedGuestMem<'a> {
    pub(in crate::vtx::ovmf_zygote) frames: &'a SparseVmFramesGuard,
    pub(in crate::vtx::ovmf_zygote) ram_chunks: usize,
    pub(in crate::vtx::ovmf_zygote) fb_start: usize,
    pub(in crate::vtx::ovmf_zygote) fb_chunks: usize,
    pub(in crate::vtx::ovmf_zygote) bochs_fb_gpa: u64,
    pub(in crate::vtx::ovmf_zygote) flash_start: usize,
    pub(in crate::vtx::ovmf_zygote) flash_chunks: usize,
    pub(in crate::vtx::ovmf_zygote) flash_gpa: u64,
}

impl FrameBackedGuestMem<'_> {
    pub(in crate::vtx::ovmf_zygote) fn translate_gpa(&self, gpa: u64) -> Option<(u64, usize)> {
        let ram_end = (self.ram_chunks as u64) * PAGE_2M;
        if gpa < ram_end {
            let chunk = (gpa / PAGE_2M) as usize;
            let off = (gpa & (PAGE_2M - 1)) as usize;
            let hpa = self.frames.frames.get(chunk).copied().flatten()?;
            return Some((hpa + off as u64, (PAGE_2M as usize) - off));
        }
        let fb_end = self
            .bochs_fb_gpa
            .saturating_add((self.fb_chunks as u64) * PAGE_2M);
        if self.bochs_fb_gpa != 0 && gpa >= self.bochs_fb_gpa && gpa < fb_end {
            let rel = gpa - self.bochs_fb_gpa;
            let chunk = (rel / PAGE_2M) as usize;
            let off = (rel & (PAGE_2M - 1)) as usize;
            let hpa = self
                .frames
                .frames
                .get(self.fb_start + chunk)
                .copied()
                .flatten()?;
            return Some((hpa + off as u64, (PAGE_2M as usize) - off));
        }
        let flash_end = self
            .flash_gpa
            .saturating_add((self.flash_chunks as u64) * PAGE_2M);
        if gpa >= self.flash_gpa && gpa < flash_end {
            let rel = gpa - self.flash_gpa;
            let chunk = (rel / PAGE_2M) as usize;
            let off = (rel & (PAGE_2M - 1)) as usize;
            let hpa = self
                .frames
                .frames
                .get(self.flash_start + chunk)
                .copied()
                .flatten()?;
            return Some((hpa + off as u64, (PAGE_2M as usize) - off));
        }
        None
    }

    pub(in crate::vtx::ovmf_zygote) fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < dst.len() {
            let Some((hpa, avail)) = self.translate_gpa(gpa.wrapping_add(done as u64)) else {
                return false;
            };
            let take = (dst.len() - done).min(avail);
            unsafe {
                core::ptr::copy_nonoverlapping(hpa as *const u8, dst.as_mut_ptr().add(done), take);
            }
            done += take;
        }
        true
    }

    pub(in crate::vtx::ovmf_zygote) fn write_gpa(&self, gpa: u64, src: &[u8]) -> bool {
        let mut done = 0usize;
        while done < src.len() {
            let Some((hpa, avail)) = self.translate_gpa(gpa.wrapping_add(done as u64)) else {
                return false;
            };
            let take = (src.len() - done).min(avail);
            unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr().add(done), hpa as *mut u8, take);
            }
            done += take;
        }
        true
    }

    fn read_u32(&self, gpa: u64) -> Option<u32> {
        let mut b = [0u8; 4];
        self.read_gpa(gpa, &mut b).then(|| u32::from_le_bytes(b))
    }

    fn read_u64(&self, gpa: u64) -> Option<u64> {
        let mut b = [0u8; 8];
        self.read_gpa(gpa, &mut b).then(|| u64::from_le_bytes(b))
    }

    pub(in crate::vtx::ovmf_zygote) fn translate_gva(
        &self,
        cr0: u64,
        cr3: u64,
        cr4: u64,
        efer: u64,
        gva: u64,
    ) -> Option<u64> {
        if (cr0 & CR0_PG) == 0 {
            return Some(gva & 0xFFFF_FFFF);
        }
        if (efer & EFER_LMA) != 0 {
            const MASK: u64 = 0x000F_FFFF_FFFF_F000;
            let pml4 = cr3 & MASK;
            let e4 = self.read_u64(pml4 + (((gva >> 39) & 0x1FF) * 8))?;
            if (e4 & 1) == 0 {
                return None;
            }
            let e3 = self.read_u64((e4 & MASK) + (((gva >> 30) & 0x1FF) * 8))?;
            if (e3 & 1) == 0 {
                return None;
            }
            if (e3 & (1 << 7)) != 0 {
                return Some((e3 & 0x000F_FFFF_C000_0000) | (gva & 0x3FFF_FFFF));
            }
            let e2 = self.read_u64((e3 & MASK) + (((gva >> 21) & 0x1FF) * 8))?;
            if (e2 & 1) == 0 {
                return None;
            }
            if (e2 & (1 << 7)) != 0 {
                return Some((e2 & 0x000F_FFFF_FFE0_0000) | (gva & 0x1F_FFFF));
            }
            let e1 = self.read_u64((e2 & MASK) + (((gva >> 12) & 0x1FF) * 8))?;
            if (e1 & 1) == 0 {
                return None;
            }
            return Some((e1 & MASK) | (gva & 0xFFF));
        }
        let va32 = gva & 0xFFFF_FFFF;
        if (cr4 & (1 << 5)) != 0 {
            const MASK: u64 = 0x000F_FFFF_FFFF_F000;
            let pdpt = cr3 & 0xFFFF_FFE0;
            let e3 = self.read_u64(pdpt + ((va32 >> 30) & 3) * 8)?;
            if (e3 & 1) == 0 {
                return None;
            }
            let e2 = self.read_u64((e3 & MASK) + ((va32 >> 21) & 0x1FF) * 8)?;
            if (e2 & 1) == 0 {
                return None;
            }
            if (e2 & (1 << 7)) != 0 {
                return Some((e2 & 0x000F_FFFF_FFE0_0000) | (va32 & 0x001F_FFFF));
            }
            let e1 = self.read_u64((e2 & MASK) + ((va32 >> 12) & 0x1FF) * 8)?;
            if (e1 & 1) == 0 {
                return None;
            }
            Some((e1 & MASK) | (va32 & 0xFFF))
        } else {
            let pd = cr3 & 0xFFFF_F000;
            let pde = u64::from(self.read_u32(pd + ((va32 >> 22) & 0x3FF) * 4)?);
            if (pde & 1) == 0 {
                return None;
            }
            if (pde & (1 << 7)) != 0 {
                return Some((pde & 0xFFC0_0000) | (va32 & 0x003F_FFFF));
            }
            let pte = u64::from(self.read_u32((pde & 0xFFFF_F000) + ((va32 >> 12) & 0x3FF) * 4)?);
            if (pte & 1) == 0 {
                return None;
            }
            Some((pte & 0xFFFF_F000) | (va32 & 0xFFF))
        }
    }

    pub(in crate::vtx::ovmf_zygote) fn fetch_insn(
        &self,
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
            cs_base.wrapping_add(rip) & 0xFFFF_FFFF
        };
        let mut out = [0u8; 15];
        let mut got = 0usize;
        for (i, slot) in out.iter_mut().enumerate() {
            let Some(gpa) = self.translate_gva(cr0, cr3, cr4, efer, linear.wrapping_add(i as u64))
            else {
                break;
            };
            let mut b = [0u8; 1];
            if !self.read_gpa(gpa, &mut b) {
                break;
            }
            *slot = b[0];
            got += 1;
        }
        (got > 0).then_some(out)
    }
}

impl NvmeGuestMem for FrameBackedGuestMem<'_> {
    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        FrameBackedGuestMem::read_gpa(self, gpa, dst)
    }

    fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool {
        FrameBackedGuestMem::write_gpa(self, gpa, src)
    }
}
