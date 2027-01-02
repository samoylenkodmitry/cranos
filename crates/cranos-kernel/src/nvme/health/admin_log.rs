use alloc::vec;
use alloc::vec::Vec;

use super::super::controller::NvmeController;
use super::super::queue::NvmeCmd;

// Reads one controller-level NVMe Admin `Get Log Page` directly into `dst` without heap
// allocation after preparing the queue.
pub(super) fn read_sync_admin_log_into(c: &mut NvmeController, lid: u8, dst: &mut [u8]) -> bool {
    let len = dst.len();
    if !c.admin_ready() || !(4..=4096).contains(&len) || !len.is_multiple_of(4) {
        return false;
    }
    unsafe {
        core::ptr::write_bytes(c.admin_buf_phys as *mut u8, 0, len);
        let mut cmd = NvmeCmd::ZERO;
        cmd.cdw0 = 0x02; // Admin Get Log Page
        cmd.nsid = 0xFFFF_FFFF;
        cmd.prp1 = c.admin_buf_phys;
        cmd.cdw10 = (((len / 4 - 1) as u32) << 16) | lid as u32;
        if c.admin_q.submit_and_wait(cmd, 2_000).is_ok() {
            dst.copy_from_slice(core::slice::from_raw_parts(
                c.admin_buf_phys as *const u8,
                len,
            ));
            true
        } else {
            false
        }
    }
}

// Reads one controller-level NVMe Admin `Get Log Page` synchronously after preparing the queue.
pub(super) fn read_sync_admin_log(c: &mut NvmeController, lid: u8, len: usize) -> Option<Vec<u8>> {
    if len <= 1024 {
        let mut stack = [0u8; 1024];
        if read_sync_admin_log_into(c, lid, &mut stack[..len]) {
            return Some(stack[..len].to_vec());
        }
        return None;
    }
    let mut out = vec![0u8; len];
    if read_sync_admin_log_into(c, lid, &mut out) {
        Some(out)
    } else {
        None
    }
}
