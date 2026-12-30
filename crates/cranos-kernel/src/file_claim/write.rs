use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::block_volume::PhysicalExtent;
use cranos_runtime::fb_kvm_stream_hotpath::join_volume_path_into;
use cranos_runtime::storage_service::{FileMap, parts_from_bytes};

use crate::ext4;
use crate::read_later::read_later;
use crate::storage_bridge::LEASES;

use super::protocol::{
    IN_USE, LATER, NEEDS_SERVICE, Question, READ_ONLY, UNSUITABLE, WRITES, release,
};

pub struct FileClaim {
    id: u64,
    pub disk: usize,
    /// The place of the claimed bytes on the disk.
    pub extents: Vec<PhysicalExtent>,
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
