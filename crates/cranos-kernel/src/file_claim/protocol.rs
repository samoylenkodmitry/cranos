use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::fb_kvm_stream_hotpath::build_claim_payload;
use cranos_runtime::storage_rpc::VfsMessage;
use cranos_runtime::vfs_bridge::{
    OP_CLAIM_FILE, STATUS_EBUSY, STATUS_EINVAL, STATUS_EIO, STATUS_EOPNOTSUPP, STATUS_EROFS,
    STATUS_OK,
};

use crate::storage_bridge::{self, LEASES};

/// A later try can have another result.
pub const LATER: &str = "The storage service is busy with this disk. Try again in a moment.";
/// The journal holds changes. The service puts them in their place when it mounts the volume.
pub const NEEDS_SERVICE: &str =
    "This disk was not unmounted. The storage service must open it first.";
/// The file must change before CranOS can use it.
pub const UNSUITABLE: &str =
    "This file has empty or shared blocks. Create it again with all its blocks.";
pub(super) const READ_ONLY: &str =
    "This disk is read-only now, so CranOS cannot write to the file on it.";
const OTHER_SYSTEM: &str = "CranOS cannot read this file system itself.";
/// Running `STORAGE.CPO` does not support protecting claimed files.
pub const TOO_OLD: &str =
    "STORAGE.CPO is too old for this file. Update it or eject the disks first.";

pub(super) const IN_USE: &str = "the file is already in use";

// The two steps of a claim: the question and the release.
pub(super) struct Steps {
    pub(super) take: u32,
    pub(super) leave: u32,
    // A question without a claim ends with a release of the path, so only one question runs at a time.
    pub(super) asking: AtomicBool,
}

pub(super) static WRITES: Steps = Steps {
    take: 1,
    leave: 0,
    asking: AtomicBool::new(false),
};

pub(super) static READS: Steps = Steps {
    take: 2,
    leave: 3,
    asking: AtomicBool::new(false),
};

/// Returns true when the active `storage-service` generation supports `file-claim-v1`.
pub fn service_protects_files() -> bool {
    LEASES.lock().has_protector()
}

pub(super) fn release(generation: u64, path: &str, steps: &Steps) {
    let protects = LEASES.lock().protects_files(generation);
    if protects {
        let message = message(path, 0, steps.leave, &[]);
        storage_bridge::leave_message(generation, OP_CLAIM_FILE, message);
    }
}

pub(super) fn message(path: &str, bytes: u64, step: u32, parts: &[u8]) -> VfsMessage {
    let payload = build_claim_payload(path, parts);
    VfsMessage {
        status: STATUS_OK,
        arg0: bytes,
        arg1: step,
        aux0: path.len() as u32,
        aux1: 0,
        payload,
    }
}

pub(super) struct Question<'a> {
    generation: u64,
    path: &'a str,
    steps: &'static Steps,
    pub(super) claimed: bool,
}

impl<'a> Question<'a> {
    pub(super) fn new(
        generation: u64,
        path: &'a str,
        steps: &'static Steps,
    ) -> Result<Self, &'static str> {
        if !LEASES.lock().protects_files(generation) {
            return Err(TOO_OLD);
        }
        if steps.asking.swap(true, Ordering::AcqRel) {
            return Err(LATER);
        }
        Ok(Self {
            generation,
            path,
            steps,
            claimed: false,
        })
    }

    // Returns the parts of the file in the form of the service.
    pub(super) async fn ask(&self, vol: &str, bytes: u64) -> Result<Vec<u8>, &'static str> {
        let question = message(self.path, bytes, self.steps.take, &[]);
        let (len, name) = (question.aux0, question.payload);
        let reply = storage_bridge::execute_vfs2_rpc_async(
            vol,
            true,
            OP_CLAIM_FILE,
            bytes,
            self.steps.take,
            len,
            0,
            name,
        )
        .await;
        // A lost request has an error of this kernel. The service sends its own error in a reply.
        match reply.map_or_else(
            |status| (status, Vec::new()),
            |reply| (reply.status, reply.payload),
        ) {
            (STATUS_OK, parts) => Ok(parts),
            // Somebody still reads the file, or the service gives no answer.
            (STATUS_EBUSY | STATUS_EIO, _) => Err(LATER),
            (STATUS_EINVAL, _) => Err(UNSUITABLE),
            (STATUS_EROFS, _) => Err(READ_ONLY),
            (STATUS_EOPNOTSUPP, _) => Err(OTHER_SYSTEM),
            _ => Err("The storage service cannot open this file."),
        }
    }
}

impl Drop for Question<'_> {
    fn drop(&mut self) {
        if !self.claimed {
            release(self.generation, self.path, self.steps);
        }
        self.steps.asking.store(false, Ordering::Release);
    }
}
