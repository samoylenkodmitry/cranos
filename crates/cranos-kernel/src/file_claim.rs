//! Files on ext4 that CranOS reads or writes past their file system, as Linux writes a swap file.
//!
//! The snapshot store and the homes in image files need the speed of the disk. Each file has fixed
//! blocks and no hole. The storage service can have the volume mounted at the same time. It then tells
//! the blocks, and it refuses each request that reads, changes or moves a claimed file.
//!
//! CranOS only reads the image of a program. Others can read this file too, and it can have holes. See [`ReadClaim`].

use alloc::string::String;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::block_volume::PhysicalExtent;
use cranos_runtime::fb_kvm_stream_hotpath::{
    build_claim_payload, claim_path_volume, join_volume_path_into,
};
use cranos_runtime::storage_rpc::{RpcTicket, StorageRpcBroker, VfsMessage};
use cranos_runtime::storage_service::{FileMap, ReadFile, parts_from_bytes, parts_with_holes};
use cranos_runtime::vfs_bridge::{
    OP_CLAIM_FILE, STATUS_EBUSY, STATUS_EINVAL, STATUS_EIO, STATUS_EOPNOTSUPP, STATUS_EROFS,
    STATUS_OK,
};

use crate::ext4;
use crate::read_later::read_later;
use crate::storage_bridge::{self, LEASES};
use crate::sync::SpinMutex;

/// A later try can have another result.
pub const LATER: &str = "The storage service is busy with this disk. Try again in a moment.";
/// The journal holds changes. The service puts them in their place when it mounts the volume.
pub const NEEDS_SERVICE: &str =
    "This disk was not unmounted. The storage service must open it first.";
/// The file must change before CranOS can use it.
pub const UNSUITABLE: &str =
    "This file has empty or shared blocks. Create it again with all its blocks.";
const READ_ONLY: &str = "This disk is read-only now, so CranOS cannot write to the file on it.";
const OTHER_SYSTEM: &str = "CranOS cannot read this file system itself.";
/// Running `STORAGE.CPO` does not support protecting claimed files.
pub const TOO_OLD: &str =
    "STORAGE.CPO is too old for this file. Update it or eject the disks first.";

const IN_USE: &str = "the file is already in use";

// The two steps of a claim: the question and the release.
struct Steps {
    take: u32,
    leave: u32,
    // A question without a claim ends with a release of the path, so only one question runs at a time.
    asking: AtomicBool,
}
static WRITES: Steps = Steps {
    take: 1,
    leave: 0,
    asking: AtomicBool::new(false),
};
static READS: Steps = Steps {
    take: 2,
    leave: 3,
    asking: AtomicBool::new(false),
};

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
            return Err(IN_USE);
        }
        let generation = match map {
            FileMap::Service(generation) => generation,
            FileMap::Later => return Err(LATER),
            FileMap::ReadOnly => {
                return Err(LEASES.lock().closed.why().unwrap_or(READ_ONLY));
            }
            FileMap::Host => return Err(NEEDS_SERVICE),
        };
        let mut question = Question::new(generation, &name, &WRITES)?;
        let parts = question.ask(&partition.vol_name, bytes).await?;
        let extents = parts_from_bytes(&partition, bytes, &parts).ok_or(UNSUITABLE)?;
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
            return Err(IN_USE);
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
                let asked = question.insert(Question::new(generation, &name, &WRITES)?);
                let parts = asked.ask(&partition.vol_name, bytes).await?;
                let extents = parts_from_bytes(&partition, bytes, &parts).ok_or(UNSUITABLE)?;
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
            release(generation, &path, &WRITES);
        }
    }
}

/// A file that CranOS only reads, for example the image of a program. All programs of one image share it. The
/// storage service can have the volume mounted. It lets others read the file, and it refuses each change.
pub struct ReadClaim {
    id: u64,
    path: String,
    pub disk: usize,
    pub bytes: u64,
    /// The place of the bytes on the disk. A gap reads as zeros.
    pub extents: Vec<PhysicalExtent>,
}

// The last program of an image can end on another core. This lock keeps its release before the next question.
static READERS: SpinMutex<Vec<(String, Weak<ReadClaim>)>> = SpinMutex::new(Vec::new());

impl ReadClaim {
    /// Claims the first `bytes` of a file, like `/vol0/cranos/images/first.img`. Only a service with this volume
    /// can give the claim.
    pub async fn take(vol: &str, path: &str, bytes: u64) -> Result<Arc<Self>, &'static str> {
        while READS.asking.load(Ordering::Acquire) {
            cranos_runtime::checkpoint().await;
        }
        let find = || LEASES.lock().file_map_by_vol(vol);
        let (partition, map) = find().ok_or("the partition of the file is unknown")?;
        let FileMap::Service(generation) = map else {
            return Err(LATER);
        };
        let known = {
            let readers = READERS.lock();
            let entry = readers.iter().find(|(name, _)| name == path);
            let known = entry.and_then(|(_, claim)| claim.upgrade());
            if known.is_none() && LEASES.lock().has_file(path) {
                return Err(IN_USE);
            }
            known
        };
        // The end of a claim needs the lock, so it ended above.
        if let Some(claim) = known.filter(|claim| claim.is_safe()) {
            return if claim.bytes == bytes {
                Ok(claim)
            } else {
                Err(IN_USE)
            };
        }
        let mut question = Question::new(generation, path, &READS)?;
        let parts = question.ask(vol, bytes).await?;
        // A service that knows no readers takes the question for a release.
        if parts.is_empty() {
            return Err(TOO_OLD);
        }
        let extents = parts_with_holes(&partition, bytes, &parts).ok_or(UNSUITABLE)?;
        // The service can stop and start again before this core sees the answer.
        if find().is_none_or(|(_, now)| now != map) {
            return Err(LATER);
        }
        let disk = partition.disk_idx;
        let id = LEASES
            .lock()
            .claim_for_reading(disk, path, bytes, extents.clone())?;
        question.claimed = true;
        let claim = Arc::new(Self {
            id,
            path: String::from(path),
            disk,
            bytes,
            extents,
        });
        let mut readers = READERS.lock();
        readers.retain(|(name, other)| name != path && other.strong_count() > 0);
        readers.push((String::from(path), Arc::downgrade(&claim)));
        Ok(claim)
    }

    /// Returns false after a start of the service that does not protect the file. Then the file can move.
    pub fn is_safe(&self) -> bool {
        LEASES.lock().holds_claim(self.id)
    }
}

impl Drop for ReadClaim {
    fn drop(&mut self) {
        let _next_question_waits = READERS.lock();
        let protector = {
            let mut leases = LEASES.lock();
            leases
                .release_file(self.id)
                .and_then(|path| leases.protector_of(&path))
        };
        if let Some(generation) = protector {
            release(generation, &self.path, &READS);
        }
    }
}

fn release(generation: u64, path: &str, steps: &Steps) {
    let protects = LEASES.lock().protects_files(generation);
    if protects {
        let message = message(path, 0, steps.leave, &[]);
        storage_bridge::leave_message(generation, OP_CLAIM_FILE, message);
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
    steps: &'static Steps,
    claimed: bool,
}

impl<'a> Question<'a> {
    fn new(generation: u64, path: &'a str, steps: &'static Steps) -> Result<Self, &'static str> {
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

    /// Returns the parts of the file in the form of the service.
    async fn ask(&self, vol: &str, bytes: u64) -> Result<Vec<u8>, &'static str> {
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

/// The volumes of a service that just started. They stay closed for requests until the service knows
/// each open claim and its blocks. Without a good answer nobody writes to the volume of the claim.
pub struct Opening {
    generation: u64,
    volumes: Vec<(String, bool)>,
    claims: Vec<(RpcTicket, String)>,
    reads: Vec<(RpcTicket, ReadFile)>,
    // The time limit for a release after the last claim.
    limit_ns: u64,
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
        let mut reads = LEASES.lock().read_files_of_service(generation);
        reads.retain(|file| needs_claim(&file.path));
        let mut opening = Self {
            generation,
            volumes,
            claims: Vec::with_capacity(files.len()),
            reads: Vec::with_capacity(reads.len()),
            limit_ns: 0,
        };
        // Each request waits for the ones before it.
        let mut deadline = now_ns;
        for file in reads {
            if !protects_files {
                leave_places(&file);
                continue;
            }
            deadline = deadline.saturating_add(storage_bridge::VFS2_RPC_TIMEOUT_NS);
            let question = message(&file.path, file.bytes, READS.take, &[]);
            match broker.enqueue(generation, OP_CLAIM_FILE, question, deadline) {
                Ok(ticket) => opening.reads.push((ticket, file)),
                Err(_) => leave_places(&file),
            }
        }
        for (path, bytes, parts) in files {
            deadline = deadline.saturating_add(storage_bridge::VFS2_RPC_TIMEOUT_NS);
            if !protects_files {
                opening.close(&path);
                continue;
            }
            match broker.enqueue(
                generation,
                OP_CLAIM_FILE,
                message(&path, bytes, WRITES.take, &parts),
                deadline,
            ) {
                Ok(ticket) => opening.claims.push((ticket, path)),
                Err(_) => opening.fault(&path),
            }
        }
        opening.limit_ns = deadline.saturating_add(storage_bridge::VFS2_RPC_TIMEOUT_NS);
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
        self.reads.retain(|(ticket, file)| {
            let Some(reply) = broker.take_completed(*ticket) else {
                return true;
            };
            if !reply.is_ok_and(|it| it.status == STATUS_OK && it.payload == file.parts) {
                leave_places(file);
                let release = message(&file.path, 0, READS.leave, &[]);
                let (generation, limit) = (self.generation, self.limit_ns);
                if let Ok(ticket) = broker.enqueue(generation, OP_CLAIM_FILE, release, limit) {
                    broker.leave(ticket);
                }
            }
            false
        });
        self.claims.is_empty() && self.reads.is_empty()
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
        let reads = self.reads.into_iter().map(|(ticket, _)| ticket);
        for ticket in self
            .claims
            .into_iter()
            .map(|(ticket, _)| ticket)
            .chain(reads)
        {
            broker.cancel(ticket);
        }
    }
}

// The programs of this file go on with requests to the service.
fn leave_places(file: &ReadFile) {
    LEASES.lock().release_file(file.id);
    crate::kprintln!(
        "[storage] the storage service does not protect {}. It reads this file for the programs now.",
        file.path
    );
}
