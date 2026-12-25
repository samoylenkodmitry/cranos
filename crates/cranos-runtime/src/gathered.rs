//! Changes that the file bridge of a guest collects and sends together.
//!
//! The list holds ordinary requests one after the other, each with its header. The desktop checks each of
//! them like a request alone, and the storage service runs them in their order. The answer has a status for
//! each of them.
//!
//! The bridge tells the program that a change is done before the service has it. So only one guest may do this
//! in a folder. Its right lasts for a short time after each answer. A request of another guest waits for this
//! time, and then the first guest collects nothing more.

use alloc::string::String;
use alloc::vec::Vec;

use crate::home_mark::origin;
use crate::surface::Binding;
use crate::vfs_bridge::{
    HEADER_BYTES, MAX_VFS_BULK_PAYLOAD_BYTES, OP_CLAIM_FILE, OP_FALLOCATE, OP_FSYNC, OP_GATHERED, OP_HOME_MARK, OP_READ,
    OP_OPEN_VOLUME, OP_READDIR, OP_READLINK, OP_RENAME, OP_REPLACE, OP_STAT, OP_STATFS, OP_SYMLINK, OP_SYNC_UNMOUNT,
    OP_SYNC_VOLUME, OP_WRITE, STATUS_EINVAL, VFS2_MAGIC, Vfs2Request, decode_request_v2,
};

/// The most requests in one list. `vfs_gather.h` and `storage_svc.c` have the same number.
pub const MAX_REQUESTS: usize = 1024;

/// The right of a guest lasts this long after its request. The bridge stops 0.1 s earlier.
pub const LEASE_NS: u64 = 1_000_000_000;

/// Reads the requests of a list.
pub fn decode(mut list: &[u8]) -> Result<Vec<Vfs2Request>, i16> {
    let mut requests = Vec::new();
    while !list.is_empty() {
        let len = list.get(20..24).ok_or(STATUS_EINVAL)?;
        let len = u32::from_le_bytes([len[0], len[1], len[2], len[3]]) as usize;
        if len > MAX_VFS_BULK_PAYLOAD_BYTES || requests.len() == MAX_REQUESTS {
            return Err(STATUS_EINVAL);
        }
        let (one, rest) = list.split_at_checked(HEADER_BYTES + len).ok_or(STATUS_EINVAL)?;
        let (magic, request) = decode_request_v2(one, len)?;
        let known = matches!(
            request,
            Vfs2Request::Write { .. } | Vfs2Request::Create { .. } | Vfs2Request::Mkdir { .. } | Vfs2Request::Unlink { .. }
        );
        if magic != VFS2_MAGIC || !known {
            return Err(STATUS_EINVAL);
        }
        requests.push(request);
        list = rest;
    }
    Ok(requests)
}

/// Reads the status of each request in an answer.
pub fn statuses(answer: &[u8]) -> impl Iterator<Item = i16> + '_ {
    answer.chunks_exact(2).map(|status| i16::from_le_bytes([status[0], status[1]]))
}

/// Tells if two folders are the same or if one of them holds the other.
pub fn overlap(a: &str, b: &str) -> bool {
    holds(a, b) || holds(b, a)
}

fn holds(folder: &str, path: &str) -> bool {
    path.strip_prefix(folder.trim_end_matches('/')).is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

struct Lease {
    guest: Binding,
    /// The path in the storage service. It starts with the volume.
    folder: String,
    until_ns: u64,
    /// Grows with the changes of others in this folder. A saved memory goes on as a new guest, so its first
    /// number is a random one.
    others: u32,
}

/// The guests that collect changes.
#[derive(Default)]
pub struct Leases(Vec<Lease>);

impl Leases {
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    /// Gives a guest the right for one more second. The caller knows that no other guest can write there.
    pub fn renew(&mut self, guest: Binding, folder: &str, now_ns: u64, random: u32) {
        let until_ns = now_ns + LEASE_NS;
        match self.0.iter_mut().find(|lease| lease.guest == guest && lease.folder == folder) {
            Some(lease) => lease.until_ns = until_ns,
            None => self.0.push(Lease { guest, folder: folder.into(), until_ns, others: random }),
        }
    }

    /// This number changes with each change of others in this folder.
    pub fn others(&self, guest: Binding, folder: &str) -> u32 {
        self.0.iter().find(|lease| lease.guest == guest && lease.folder == folder).map_or(0, |lease| lease.others)
    }

    /// The storage service gets this request. `from` is the guest behind it, see [`origin`].
    pub fn sent(&mut self, from: u16, op: u16, aux0: u32, payload: &[u8]) {
        for path in changed_paths(op, aux0, payload) {
            for lease in &mut self.0 {
                if from != origin(lease.guest) && overlap(&lease.folder, path) {
                    lease.others = lease.others.wrapping_add(1);
                }
            }
        }
    }

    /// Tells if this guest must wait, because another one can still have changes for this path.
    pub fn is_taken(&self, guest: Binding, path: &str, now_ns: u64) -> bool {
        self.0.iter().any(|lease| lease.guest != guest && now_ns < lease.until_ns && overlap(&lease.folder, path))
    }

    pub fn close(&mut self, guest: Binding) {
        self.0.retain(|lease| lease.guest != guest);
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// The paths that a request for the storage service changes.
fn changed_paths(op: u16, aux0: u32, payload: &[u8]) -> impl Iterator<Item = &str> {
    let cut = (aux0 as usize).min(payload.len());
    let [first, second] = match op {
        OP_STAT | OP_READDIR | OP_READ | OP_READLINK | OP_STATFS | OP_FSYNC | OP_HOME_MARK | OP_CLAIM_FILE | OP_GATHERED
        | OP_SYNC_UNMOUNT | OP_SYNC_VOLUME | OP_OPEN_VOLUME => [&[][..]; 2],
        OP_RENAME | OP_REPLACE => [&payload[..cut], &payload[cut..]],
        OP_WRITE | OP_SYMLINK | OP_FALLOCATE => [&payload[..cut], &[]],
        _ => [payload, &[]],
    };
    [first, second].into_iter().filter(|path| !path.is_empty()).filter_map(|path| core::str::from_utf8(path).ok())
}
