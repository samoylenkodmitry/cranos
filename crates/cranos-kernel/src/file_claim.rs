//! Files on ext4 that CranOS writes past their file system, as Linux writes a swap file.
//!
//! The snapshot store and the homes in image files need the speed of the disk. Each file has fixed
//! blocks and no hole. The storage service can have the volume mounted at the same time. It then tells
//! the blocks, and it refuses each request that reads, changes or moves a claimed file.

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::block_volume::PhysicalExtent;
use cranos_runtime::fb_kvm_stream_hotpath::{
    build_claim_payload, claim_path_volume, join_volume_path_into,
};
use cranos_runtime::storage_rpc::{RpcTicket, StorageRpcBroker, VfsMessage};
use cranos_runtime::storage_service::{FileMap, PartitionDesc, parts_from_bytes};
use cranos_runtime::vfs_bridge::{
    OP_CLAIM_FILE, STATUS_EBUSY, STATUS_EINVAL, STATUS_EIO, STATUS_EROFS, STATUS_OK,
};

use crate::ext4;
use crate::read_later::read_later;
use crate::storage_bridge::{self, LEASES};

/// A later try can have another result.
pub const LATER: &str = "The storage service is busy with this disk. Try again in a moment.";
/// The journal holds changes. The service puts them in their place when it mounts the volume.
pub const NEEDS_SERVICE: &str =
    "This disk was not unmounted. The storage service must open it first.";
/// The file must change before CranOS can use it.
pub const UNSUITABLE: &str =
    "This file has empty or shared blocks. Create it again with all its blocks.";
const READ_ONLY: &str = "This disk is read-only now, so CranOS cannot write to the file on it.";
/// Running `STORAGE.CPO` does not support protecting claimed files.
pub const TOO_OLD: &str =
    "STORAGE.CPO is too old for this file. Update it or eject the disks first.";

const RELEASE: u32 = 0;
const CLAIM: u32 = 1;

static ASKING: AtomicBool = AtomicBool::new(false);

pub struct FileClaim {
    id: u64,
    pub disk: usize,
    /// The place of the claimed bytes on the disk.
    pub extents: Vec<PhysicalExtent>,
}

/// Returns true when the active `storage-service` generation supports `file-claim-v1`.
pub fn service_protects_files() -> bool {
    LEASES.lock().has_protector()
}

impl FileClaim {
    /// Claims the first `bytes` of a canonical path (`rel_path`, starting with `'/'`) directly
    /// through an active writable `storage-service` mount of `vol_name`.
    ///
    /// Used when the file was created or recovered inside `storage-service` and its ext4 journal
    /// entry has not yet been checkpointed to raw disk blocks for `ext4::locate`.
    pub async fn take_from_service(
        vol_name: &str,
        rel_path: &str,
        bytes: u64,
    ) -> Result<Self, &'static str> {
        let find = || LEASES.lock().file_map_by_vol(vol_name);
        let (partition, map) = find().ok_or("the partition of the file is unknown")?;
        let mut name = String::with_capacity(partition.vol_name.len() + 1 + rel_path.len());
        join_volume_path_into(&partition.vol_name, rel_path, &mut name);
        if LEASES.lock().has_file(&name) {
            return Err("the file is already in use");
        }
        let generation = match map {
            FileMap::Service(generation) => generation,
            FileMap::Later => return Err(LATER),
            FileMap::ReadOnly => {
                return Err(LEASES.lock().closed.why().unwrap_or(READ_ONLY));
            }
            FileMap::Host => return Err(NEEDS_SERVICE),
        };
        let mut question = Question::new(generation, &name)?;
        let extents = question.ask(&partition, bytes).await?;
        if find().is_none_or(|(_, now)| now != map) {
            return Err(LATER);
        }
        let id = LEASES
            .lock()
            .claim_file(partition.disk_idx, &name, extents.clone())?;
        question.claimed = true;
        Ok(Self {
            id,
            disk: partition.disk_idx,
            extents,
        })
    }

    /// Claims the first `bytes` of a file, like `vol0:/cranos/snapshots.img`.
    pub async fn take(path: &str, bytes: u64) -> Result<Self, &'static str> {
        let (disk, start, real) = read_later(|| ext4::locate(path)).await?;
        let find = || LEASES.lock().file_map(disk, start);
        let (partition, map) = find().ok_or("the partition of the file is unknown")?;
        let mut name = String::with_capacity(partition.vol_name.len() + 1 + real.len());
        join_volume_path_into(&partition.vol_name, &real, &mut name);
        if LEASES.lock().has_file(&name) {
            return Err("the file is already in use");
        }
        let mut question = None;
        let extents = match map {
            FileMap::Later => return Err(LATER),
            FileMap::Host | FileMap::ReadOnly => {
                if !read_later(|| ext4::is_settled(disk, start)).await? {
                    let closed = LEASES.lock().closed;
                    return Err(match map {
                        FileMap::Host => NEEDS_SERVICE,
                        _ => closed.why().unwrap_or(READ_ONLY),
                    });
                }
                let found = read_later(|| ext4::OpenFile::open(path)?.verified_nvme_extents(bytes))
                    .await?
                    .2;
                // The service can start while the disk works.
                if find().is_none_or(|(_, now)| now != map) {
                    return Err(LATER);
                }
                found
            }
            FileMap::Service(generation) => {
                let asked = question.insert(Question::new(generation, &name)?);
                let extents = asked.ask(&partition, bytes).await?;
                // The service can stop and start again before this core sees the answer.
                if find().is_none_or(|(_, now)| now != map) {
                    return Err(LATER);
                }
                extents
            }
        };
        let id = LEASES.lock().claim_file(disk, &name, extents.clone())?;
        if let Some(question) = &mut question {
            question.claimed = true;
        }
        Ok(Self { id, disk, extents })
    }
}

impl Drop for FileClaim {
    fn drop(&mut self) {
        // `release` needs the lock again, so it must end before the condition.
        let released = {
            let mut leases = LEASES.lock();
            leases
                .release_file(self.id)
                .and_then(|path| Some((leases.protector_of(&path)?, path)))
        };
        if let Some((generation, path)) = released {
            release(generation, &path);
        }
    }
}

fn release(generation: u64, path: &str) {
    let protects = LEASES.lock().protects_files(generation);
    if protects {
        storage_bridge::leave_message(generation, OP_CLAIM_FILE, message(path, 0, RELEASE, &[]));
    }
}

fn message(path: &str, bytes: u64, step: u32, parts: &[u8]) -> VfsMessage {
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

struct Question<'a> {
    generation: u64,
    path: &'a str,
    claimed: bool,
}

impl<'a> Question<'a> {
    fn new(generation: u64, path: &'a str) -> Result<Self, &'static str> {
        if !LEASES.lock().protects_files(generation) {
            return Err(TOO_OLD);
        }
        if ASKING.swap(true, Ordering::AcqRel) {
            return Err(LATER);
        }
        Ok(Self {
            generation,
            path,
            claimed: false,
        })
    }

    async fn ask(
        &self,
        partition: &PartitionDesc,
        bytes: u64,
    ) -> Result<Vec<PhysicalExtent>, &'static str> {
        let question = message(self.path, bytes, CLAIM, &[]);
        let (vol, len, name) = (&partition.vol_name, question.aux0, question.payload);
        let reply = storage_bridge::execute_vfs2_rpc_async(
            vol,
            true,
            OP_CLAIM_FILE,
            bytes,
            CLAIM,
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
            (STATUS_OK, parts) => parts_from_bytes(partition, bytes, &parts).ok_or(UNSUITABLE),
            // Somebody still reads the file, or the service gives no answer.
            (STATUS_EBUSY | STATUS_EIO, _) => Err(LATER),
            (STATUS_EINVAL, _) => Err(UNSUITABLE),
            (STATUS_EROFS, _) => Err(READ_ONLY),
            _ => Err("The storage service cannot open this file."),
        }
    }
}

impl Drop for Question<'_> {
    fn drop(&mut self) {
        if !self.claimed {
            release(self.generation, self.path);
        }
        ASKING.store(false, Ordering::Release);
    }
}

/// The volumes of a service that just started. They stay closed for requests until the service knows
/// each open claim and its blocks. Without a good answer nobody writes to the volume of the claim.
pub struct Opening {
    generation: u64,
    volumes: Vec<(String, bool)>,
    claims: Vec<(RpcTicket, String)>,
}

impl Opening {
    /// Sends the open claims. The caller holds the queue, so a release cannot overtake its claim.
    pub fn new(
        broker: &mut StorageRpcBroker,
        generation: u64,
        protects_files: bool,
        volumes: Vec<(String, bool)>,
        now_ns: u64,
    ) -> Self {
        if protects_files {
            LEASES.lock().add_protector(generation);
        } else {
            crate::kprintln!(
                "[storage] STORAGE.CPO is too old. A disk with a home in a file is read-only for programs."
            );
        }
        let mut files = LEASES.lock().files_of_service(generation);
        // The service changes nothing on a volume for reading, so a claim there has no use.
        let needs_claim = |path: &str| {
            volumes
                .iter()
                .any(|(vol, rw)| *rw && claim_path_volume(path) == Some(vol.as_str()))
        };
        files.retain(|(path, ..)| needs_claim(path));
        let mut opening = Self {
            generation,
            volumes,
            claims: Vec::with_capacity(files.len()),
        };
        // Each request waits for the ones before it.
        let mut deadline = now_ns;
        for (path, bytes, parts) in files {
            deadline = deadline.saturating_add(storage_bridge::VFS2_RPC_TIMEOUT_NS);
            if !protects_files {
                opening.close(&path);
                continue;
            }
            match broker.enqueue(
                generation,
                OP_CLAIM_FILE,
                message(&path, bytes, CLAIM, &parts),
                deadline,
            ) {
                Ok(ticket) => opening.claims.push((ticket, path)),
                Err(_) => opening.fault(&path),
            }
        }
        opening
    }

    fn close(&mut self, path: &str) {
        let vol = claim_path_volume(path);
        for (_, writable) in self
            .volumes
            .iter_mut()
            .filter(|(name, _)| Some(name.as_str()) == vol)
        {
            *writable = false;
        }
    }

    fn fault(&mut self, path: &str) {
        crate::kprintln!(
            "[storage] fault: the storage service does not protect {path}. Its disk is read-only now."
        );
        self.close(path);
    }

    /// Returns true after the last answer.
    pub fn poll(&mut self, broker: &mut StorageRpcBroker) -> bool {
        let mut i = 0usize;
        while i < self.claims.len() {
            let ticket = self.claims[i].0;
            match broker.take_completed(ticket) {
                None => i += 1,
                Some(Ok(reply)) if reply.status == STATUS_OK => {
                    self.claims.swap_remove(i);
                }
                Some(_) => {
                    let (_, path) = self.claims.swap_remove(i);
                    self.fault(&path);
                }
            }
        }
        self.claims.is_empty()
    }

    /// Opens the volumes for requests.
    pub fn finish(self) {
        let mut leases = LEASES.lock();
        for (vol, writable) in &self.volumes {
            leases.confirm_mounted(self.generation, vol, *writable);
        }
    }

    /// The service ended first.
    pub fn cancel(self, broker: &mut StorageRpcBroker) {
        for (ticket, _) in self.claims {
            broker.cancel(ticket);
        }
    }
}
