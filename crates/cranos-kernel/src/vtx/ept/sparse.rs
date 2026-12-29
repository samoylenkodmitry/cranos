use crate::mem;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_ept::{EptMemoryType, EptPermissions, EptRangeRequest};

pub(in crate::vtx) struct SparseVmFramesGuard {
    pub(in crate::vtx) vm_id: cranos_runtime::frame_pool::SparseVmId,
    pub(in crate::vtx) frames: Vec<Option<u64>>,
}

impl SparseVmFramesGuard {
    pub(in crate::vtx) fn acquire(chunk_count: usize) -> Result<Self, String> {
        let vm_id = mem::next_sparse_vm_id();
        let mut guard = Self {
            vm_id,
            frames: Vec::with_capacity(chunk_count),
        };
        for idx in 0..chunk_count {
            let Some(hpa) = mem::alloc_sparse_guest_frame(vm_id) else {
                return Err(format!(
                    "failed allocating sparse 2 MiB frame {idx}/{chunk_count}"
                ));
            };
            unsafe {
                core::ptr::write_bytes(hpa as *mut u8, 0, PAGE_2M as usize);
            }
            guard.frames.push(Some(hpa));
        }
        Ok(guard)
    }

    pub(in crate::vtx) fn total_bytes(&self) -> u64 {
        (self.frames.len() as u64) * PAGE_2M
    }

    pub(in crate::vtx) fn build_ept_ranges(&self) -> Vec<EptRangeRequest> {
        let mut ranges = Vec::with_capacity(self.frames.len());
        for (idx, hpa_opt) in self.frames.iter().enumerate() {
            if let Some(hpa) = *hpa_opt {
                ranges.push(EptRangeRequest {
                    guest_gpa: (idx as u64) * PAGE_2M,
                    host_hpa: hpa,
                    size: PAGE_2M,
                    memory_type: EptMemoryType::WriteBack,
                    permissions: EptPermissions::RWX,
                    ignore_pat: false,
                });
            }
        }
        ranges
    }

    pub(in crate::vtx) fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < dst.len() {
            let Some(cur) = gpa.checked_add(done as u64) else {
                return false;
            };
            let chunk = (cur / PAGE_2M) as usize;
            let Some(Some(hpa)) = self.frames.get(chunk) else {
                return false;
            };
            let off = (cur & (PAGE_2M - 1)) as usize;
            let take = (dst.len() - done).min((PAGE_2M as usize) - off);
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (*hpa as *const u8).add(off),
                    dst.as_mut_ptr().add(done),
                    take,
                );
            }
            done += take;
        }
        true
    }

    pub(in crate::vtx) fn write_gpa(&self, gpa: u64, src: &[u8]) -> bool {
        let mut done = 0usize;
        while done < src.len() {
            let Some(cur) = gpa.checked_add(done as u64) else {
                return false;
            };
            let chunk = (cur / PAGE_2M) as usize;
            let Some(Some(hpa)) = self.frames.get(chunk) else {
                return false;
            };
            let off = (cur & (PAGE_2M - 1)) as usize;
            let take = (src.len() - done).min((PAGE_2M as usize) - off);
            unsafe {
                core::ptr::copy_nonoverlapping(
                    src.as_ptr().add(done),
                    (*hpa as *mut u8).add(off),
                    take,
                );
            }
            done += take;
        }
        true
    }

    pub(in crate::vtx) fn free_chunk_2m(&mut self, chunk_idx: usize) -> bool {
        let Some(slot) = self.frames.get_mut(chunk_idx) else {
            return false;
        };
        let Some(hpa) = slot.take() else {
            return false;
        };
        mem::free_sparse_guest_frame(self.vm_id, hpa)
    }

    pub(in crate::vtx) fn restore_chunk_2m(&mut self, chunk_idx: usize) -> Option<u64> {
        let slot = self.frames.get_mut(chunk_idx)?;
        if let Some(existing) = *slot {
            return Some(existing);
        }
        let hpa = mem::alloc_sparse_guest_frame(self.vm_id)?;
        unsafe {
            core::ptr::write_bytes(hpa as *mut u8, 0, PAGE_2M as usize);
        }
        *slot = Some(hpa);
        Some(hpa)
    }

    pub(in crate::vtx) fn translate_gva(&self, cr3: u64, gva: u64) -> Option<u64> {
        let read_u64 = |pa: u64| -> Option<u64> {
            let mut b = [0u8; 8];
            self.read_gpa(pa, &mut b).then(|| u64::from_le_bytes(b))
        };
        let pml4_pa = cr3 & 0x000F_FFFF_FFFF_F000;
        let pml4e = read_u64(pml4_pa + (((gva >> 39) & 0x1FF) * 8))?;
        if (pml4e & 1) == 0 {
            return None;
        }
        let pdpt_pa = pml4e & 0x000F_FFFF_FFFF_F000;
        let pdpte = read_u64(pdpt_pa + (((gva >> 30) & 0x1FF) * 8))?;
        if (pdpte & 1) == 0 {
            return None;
        }
        if (pdpte & 0x80) != 0 {
            return Some((pdpte & 0x000F_FFFF_C000_0000) | (gva & 0x3FFF_FFFF));
        }
        let pd_pa = pdpte & 0x000F_FFFF_FFFF_F000;
        let pde = read_u64(pd_pa + (((gva >> 21) & 0x1FF) * 8))?;
        if (pde & 1) == 0 {
            return None;
        }
        if (pde & 0x80) != 0 {
            return Some((pde & 0x000F_FFFF_FFE0_0000) | (gva & 0x1F_FFFF));
        }
        let pt_pa = pde & 0x000F_FFFF_FFFF_F000;
        let pte = read_u64(pt_pa + (((gva >> 12) & 0x1FF) * 8))?;
        if (pte & 1) == 0 {
            return None;
        }
        Some((pte & 0x000F_FFFF_FFFF_F000) | (gva & 0xFFF))
    }

    pub(in crate::vtx) fn read_gva_slice(&self, cr3: u64, gva: u64, dst: &mut [u8]) -> usize {
        let mut done = 0usize;
        while done < dst.len() {
            let Some(cur_gva) = gva.checked_add(done as u64) else {
                break;
            };
            let Some(gpa) = self.translate_gva(cr3, cur_gva) else {
                break;
            };
            let page_rem = (PAGE_4K as usize) - ((cur_gva as usize) & ((PAGE_4K as usize) - 1));
            let take = (dst.len() - done).min(page_rem);
            if !self.read_gpa(gpa, &mut dst[done..done + take]) {
                break;
            }
            done += take;
        }
        done
    }
}

impl Drop for SparseVmFramesGuard {
    fn drop(&mut self) {
        let _ = mem::release_all_sparse_guest_frames(self.vm_id);
        self.frames.clear();
    }
}
