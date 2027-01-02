use alloc::vec::Vec;

use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    VenusRespDescs, venus_chain_sizes_valid, venus_reply_chunk_len,
};
use cranos_runtime::venus_bridge::CTRL_HDR_BYTES;

use super::super::{SplitQueue, VRING_DESC_F_NEXT, VRING_DESC_F_WRITE};

const MAX_VENUS_REQ_BYTES: usize = 1024 * 1024;

pub(super) unsafe fn read_venus_chain(
    q: &SplitQueue,
    head: u16,
    mem: &GuestMemTable,
    req: &mut Vec<u8>,
) -> Option<(VenusRespDescs, usize)> {
    let layout = mem.layout();
    req.clear();
    let mut resp_descs = VenusRespDescs::new();
    let mut resp_cap = 0usize;
    let mut seen_write = false;
    let mut idx = head;
    for _ in 0..q.num {
        let (addr, len, flags, next) = unsafe { q.read_desc(mem, idx) }?;
        let len_usize = len as usize;
        if len_usize == 0 {
            return None;
        }
        layout.gpa_to_offset(addr, len_usize)?;
        let is_write = (flags & VRING_DESC_F_WRITE) != 0;
        if is_write {
            seen_write = true;
            resp_cap = resp_cap.checked_add(len_usize)?;
            resp_descs.push(addr, len_usize);
        } else {
            if seen_write || req.len().checked_add(len_usize)? > MAX_VENUS_REQ_BYTES {
                return None;
            }
            let start = req.len();
            req.resize(start + len_usize, 0);
            if !unsafe { mem.read_bytes(addr, &mut req[start..]) } {
                return None;
            }
        }
        if (flags & VRING_DESC_F_NEXT) == 0 {
            break;
        }
        idx = next;
    }
    if !venus_chain_sizes_valid(req.len(), resp_cap, CTRL_HDR_BYTES) {
        return None;
    }
    Some((resp_descs, resp_cap))
}

pub(super) unsafe fn write_reply_descs(
    descs: &[(u64, usize)],
    reply: &[u8],
    mem: &GuestMemTable,
) -> u32 {
    let mut off = 0usize;
    for &(addr, len) in descs {
        if off >= reply.len() {
            break;
        }
        let chunk = venus_reply_chunk_len(reply.len(), off, len);
        if unsafe { mem.write_bytes(addr, &reply[off..off + chunk]) } {
            off += chunk;
        } else {
            break;
        }
    }
    off as u32
}
