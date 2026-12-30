use alloc::string::String;
use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::block_volume::PhysicalExtent;
use cranos_runtime::storage_service::{FileMap, parts_with_holes};

use crate::storage_bridge::LEASES;
use crate::sync::SpinMutex;

use super::protocol::{IN_USE, LATER, Question, READS, TOO_OLD, UNSUITABLE, release};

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
