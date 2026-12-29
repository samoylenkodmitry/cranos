use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::virtual_nvme::NvmeGuestMem;

use crate::mem;
use crate::npt::NptTable;

pub(in crate::svm_uefi) fn write_guest(
    npt: &mut NptTable,
    mem: &GuestMemTable,
    vm_id: SparseVmId,
    gpa: u64,
    bytes: &[u8],
) -> bool {
    const DISK_NT_MIN: usize = 32 * 1024;
    let frame = || mem::alloc_sparse_guest_frame(vm_id);
    npt.ensure_ram_range_writable_with(gpa, bytes.len(), frame, || {})
        .is_ok()
        && unsafe { mem::write_guest_bytes_nt(mem, gpa, bytes, DISK_NT_MIN) }
}

pub(in crate::svm_uefi) struct SharedNvmeMem<'a> {
    pub(in crate::svm_uefi) npt: &'a mut NptTable,
    pub(in crate::svm_uefi) mem: &'a GuestMemTable,
    pub(in crate::svm_uefi) vm_id: SparseVmId,
}

impl NvmeGuestMem for SharedNvmeMem<'_> {
    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        if self.mem.layout().gpa_to_offset(gpa, dst.len()).is_none() {
            return false;
        }
        let mut pos = 0usize;
        while pos < dst.len() {
            let cur = gpa + pos as u64;
            let rem = dst.len() - pos;
            if let Some((hpa, avail)) = self.mem.translate_chunk(cur, rem) {
                let take = avail.min(rem);
                unsafe {
                    core::ptr::copy_nonoverlapping(hpa as *const u8, dst[pos..].as_mut_ptr(), take);
                }
                pos += take;
            } else {
                let page_rem = (PAGE_2M - (cur & (PAGE_2M - 1))) as usize;
                let take = rem.min(page_rem);
                dst[pos..pos + take].fill(0);
                pos += take;
            }
        }
        true
    }

    fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool {
        if self.mem.layout().gpa_to_offset(gpa, src.len()).is_none() {
            return false;
        }
        write_guest(self.npt, self.mem, self.vm_id, gpa, src)
    }
}
