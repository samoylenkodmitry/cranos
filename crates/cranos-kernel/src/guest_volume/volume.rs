use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::blk_channel::Request;
use crate::file_claim;
use crate::nvme;
use crate::read_later::read_later;
use cranos_runtime::block_volume::{Id, VolumeBacking, discover_unique_volume};
use cranos_runtime::kernel_session_docs_hotpath::{
    format_space_joined_into, visit_volume_backing_ranges,
};

use super::closing::{CLOSE_WAIT, enqueue_closing};
use super::discover::{HomeSource, scan_file_backed_homes};
use super::grant::{Claim, Grant, claim_file};

/// Opens a volume for a program. The storage service can hold the disk of a home in a file for a moment,
/// or it must first open a disk that nobody unmounted.
pub async fn ready(id: Id) -> Result<Volume, String> {
    const PAUSE: u64 = 100_000_000;
    super::closed(id).await?;
    let limit = crate::cpu::now_nanos() + CLOSE_WAIT;
    loop {
        let error = match Volume::open(id).await {
            Err(error @ (file_claim::LATER | file_claim::NEEDS_SERVICE)) => error,
            result => return result.map_err(String::from),
        };
        if error == file_claim::NEEDS_SERVICE {
            let started = crate::storage_bridge::ensure_service_ready().await;
            started.map_err(|reason| {
                let mut msg = String::with_capacity(error.len() + reason.len() + 2);
                format_space_joined_into(error, &reason, &mut msg);
                msg
            })?;
        }
        let next = crate::cpu::now_nanos() + PAUSE;
        if next > limit {
            return Err(String::from(error));
        }
        while crate::cpu::now_nanos() < next {
            cranos_runtime::checkpoint().await;
        }
    }
}

pub struct Volume {
    grant: Option<Grant>,
    disk: nvme::OpenDisk,
    pub len: u64,
    failed: bool,
    changes: bool,
}

impl Volume {
    async fn open(id: Id) -> Result<Self, &'static str> {
        let count = nvme::disk_count();
        let mut disks = Vec::with_capacity(count);
        for disk in 0..count {
            let info = nvme::disk_info(disk).ok_or("missing NVMe namespace")?;
            disks.push((info.sector_size, info.total_sectors));
        }
        let mut selected =
            match read_later(|| discover_unique_volume(id, &disks, nvme::read_bytes)).await {
                Ok(range) => Some((VolumeBacking::Range(range), None)),
                Err("Linux home volume unavailable") => None,
                Err(err) => return Err(err),
            };
        let (files, failed) = read_later(scan_file_backed_homes).await;
        if let Some(error) = failed {
            // The missing file can hold a second volume with this identifier.
            return Err(error);
        }
        for (file_id, backing, source) in files {
            if file_id == id {
                let path = match source {
                    HomeSource::File { path, .. } => Some(path),
                    _ => None,
                };
                if selected.replace((backing, path)).is_some() {
                    return Err("duplicate Linux home volume");
                }
            }
        }
        match selected.ok_or("Linux home volume unavailable")? {
            (backing, Some(path)) => {
                let (backing, claim) = claim_file(id, &path, backing.len()).await?;
                Self::with_claim(id, backing, claim)
            }
            (backing, None) => Self::new(id, backing),
        }
    }

    pub(crate) fn new(id: Id, backing: VolumeBacking) -> Result<Self, &'static str> {
        let claim = Claim::partition(&backing)?;
        Self::with_claim(id, backing, claim)
    }

    fn with_claim(id: Id, backing: VolumeBacking, claim: Claim) -> Result<Self, &'static str> {
        Ok(Self {
            disk: nvme::OpenDisk::new(backing.disk())?,
            len: backing.len(),
            grant: Some(Grant::new(id, backing, claim)?),
            failed: false,
            changes: false,
        })
    }

    fn ranges(&self, offset: u64, len: usize) -> Option<Vec<(u64, usize)>> {
        match &self.grant.as_ref()?.backing {
            VolumeBacking::Range(range) => Some(vec![(range.translate(offset, len)?, len)]),
            VolumeBacking::Extents(map) => map.translate_slices(offset, len),
        }
    }

    pub fn read(&mut self, offset: u64, mut dst: &mut [u8]) -> bool {
        let Some(grant) = self.grant.as_ref() else {
            return false;
        };
        let disk = &mut self.disk;
        visit_volume_backing_ranges(&grant.backing, offset, dst.len(), |at, len| {
            let (part, rest) = core::mem::take(&mut dst).split_at_mut(len);
            dst = rest;
            disk.read(at, part).is_ok()
        })
        .unwrap_or(false)
    }

    // Writes go to the NVMe write cache without per-sector flushes; durability is enforced on
    // explicit `VIRTIO_BLK_T_FLUSH` barriers (`flush()`) and after the close (`Closing`).
    pub fn write(&mut self, offset: u64, mut src: &[u8]) -> bool {
        let Some(grant) = self.grant.as_ref() else {
            return false;
        };
        let disk = &mut self.disk;
        let failed = &mut self.failed;
        if visit_volume_backing_ranges(&grant.backing, offset, src.len(), |at, len| {
            let (part, rest) = src.split_at(len);
            src = rest;
            *failed = *failed || disk.write(at, part).is_err();
            true
        })
        .is_none()
        {
            return false;
        }
        !self.failed
    }

    pub fn flush(&mut self) -> bool {
        self.failed = self.failed || self.disk.flush().is_err();
        !self.failed
    }

    /// Starts a request of a guest. A volume with a lost write accepts no other write.
    pub fn start(&mut self, request: Request) -> Option<nvme::Job> {
        self.changes = !matches!(request, Request::Read(..));
        match request {
            Request::Read(offset, len) => {
                Some(nvme::Job::read(self.disk, self.ranges(offset, len)?))
            }
            _ if self.failed => None,
            Request::Write(offset, src) => Some(nvme::Job::write(
                self.disk,
                self.ranges(offset, src.len())?,
                src,
            )),
            Request::Flush => Some(nvme::Job::flush(self.disk)),
        }
    }

    /// Takes the disk back at the end of the request.
    pub fn finish(&mut self, disk: nvme::OpenDisk, ok: bool) {
        self.disk = disk;
        self.failed |= core::mem::take(&mut self.changes) && !ok;
    }

    pub fn failed(&self) -> bool {
        self.failed
    }

    async fn run(&mut self, request: Request) -> Option<Vec<u8>> {
        let mut job = self.start(request)?;
        loop {
            if let Some((disk, result)) = job.poll() {
                self.finish(disk, result.is_ok());
                return result.ok();
            }
            cranos_runtime::checkpoint().await;
        }
    }

    /// Makes the writes of a frozen guest durable and returns the fingerprint of the volume.
    pub async fn save(&mut self) -> Option<u64> {
        self.run(Request::Flush).await?;
        self.read_fingerprint().await
    }

    /// See [`Self::superblock_fingerprint`]. The desktop goes on during the read.
    pub async fn read_fingerprint(&mut self) -> Option<u64> {
        Some(fingerprint(&self.run(SUPERBLOCK).await?))
    }

    /// Saves the volume before a snapshot. The program can close during the save. Then `ended`
    /// returns `true` and the snapshot must not start.
    pub async fn save_for_snapshot(&mut self, ended: impl Fn() -> bool) -> Option<u64> {
        let fingerprint = self.save().await?;
        (!ended()).then_some(fingerprint)
    }

    /// Computes a fast 64-bit SHA-256 fingerprint of the guest volume's ext4 superblock
    /// to detect any mutation to the saved home across boots.
    pub fn superblock_fingerprint(&mut self) -> u64 {
        let mut sb = [0u8; 1024];
        if self.read(1024, &mut sb) {
            fingerprint(&sb)
        } else {
            0
        }
    }
}

const SUPERBLOCK: Request = Request::Read(1024, 1024);

fn fingerprint(superblock: &[u8]) -> u64 {
    let digest = cranos_runtime::vm_snapshot::sha256_chunk(superblock);
    let first = digest
        .first_chunk()
        .map_or(0, |first| u64::from_le_bytes(*first));
    first.max(1)
}

impl Drop for Volume {
    fn drop(&mut self) {
        if (self.changes || self.disk.needs_flush())
            && let Some(grant) = self.grant.take()
        {
            let flush = nvme::Job::flush(self.disk);
            enqueue_closing(grant, flush);
        }
    }
}
