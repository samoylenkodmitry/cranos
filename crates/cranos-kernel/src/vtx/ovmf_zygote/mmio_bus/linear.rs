use cranos_runtime::npt_plan::PAGE_4K;

use super::super::smp_mem::FrameBackedGuestMem;

#[derive(Clone, Copy)]
pub(super) struct LinearPaging {
    pub(super) cr0: u64,
    pub(super) cr3: u64,
    pub(super) cr4: u64,
    pub(super) efer: u64,
}

impl LinearPaging {
    pub(super) fn translate(self, mem: &FrameBackedGuestMem<'_>, gva: u64) -> Option<u64> {
        mem.translate_gva(self.cr0, self.cr3, self.cr4, self.efer, gva)
    }

    pub(super) fn read_ram(self, mem: &FrameBackedGuestMem<'_>, gva: u64, dst: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < dst.len() {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate(mem, cur) else {
                return false;
            };
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            let take = (dst.len() - done).min(rem);
            if !mem.read_gpa(gpa, &mut dst[done..done + take]) {
                return false;
            }
            done += take;
        }
        true
    }

    pub(super) fn can_write_ram(self, mem: &FrameBackedGuestMem<'_>, gva: u64, len: usize) -> bool {
        let mut done = 0usize;
        while done < len {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate(mem, cur) else {
                return false;
            };
            if mem.translate_gpa(gpa).is_none() {
                return false;
            }
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            done += (len - done).min(rem);
        }
        true
    }

    pub(super) fn write_ram(self, mem: &mut FrameBackedGuestMem<'_>, gva: u64, src: &[u8]) -> bool {
        if !self.can_write_ram(mem, gva, src.len()) {
            return false;
        }
        let mut done = 0usize;
        while done < src.len() {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate(mem, cur) else {
                return false;
            };
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            let take = (src.len() - done).min(rem);
            if !mem.write_gpa(gpa, &src[done..done + take]) {
                return false;
            }
            done += take;
        }
        true
    }
}
