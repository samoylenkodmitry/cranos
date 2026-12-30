use alloc::{boxed::Box, vec::Vec};

use cranos_runtime::storage_rpc::VfsMessage;

use super::super::remembered::Remembered;

/// Decoded host reply fields for one `VFS1`/`VFS2` hypercall.
pub struct VfsReply {
    pub op: u16,
    pub status: i16,
    pub arg0: u64,
    pub arg1: u32,
    pub aux0: u32,
    pub aux1: u32,
    pub payload: Vec<u8>,
}

impl VfsReply {
    pub fn error(op: u16, status: i16) -> Self {
        Self {
            op,
            status,
            arg0: 0,
            arg1: 0,
            aux0: 0,
            aux1: 0,
            payload: Vec::new(),
        }
    }

    pub(in crate::vfs_ro) fn from_raw(op: u16, res: Result<VfsMessage, i16>) -> Self {
        match res {
            Ok(r) => Self {
                op,
                status: r.status,
                arg0: r.arg0,
                arg1: r.arg1,
                aux0: r.aux0,
                aux1: r.aux1,
                payload: r.payload,
            },
            Err(st) => Self::error(op, st),
        }
    }
}

pub(in crate::vfs_ro) enum StorageReplyKind {
    Raw,
    Changed,
    Stat {
        writable: bool,
        one_writer: bool,
    },
    Read,
    /// A file of an earlier session.
    Remembered(Box<Remembered>),
}
