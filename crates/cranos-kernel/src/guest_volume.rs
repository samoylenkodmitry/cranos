//! Writable block grant for one provisioned NVMe namespace, verified GPT partition,
//! or verified non-sparse extent-mapped `CRANVOL1` file under `volN:/cranos/homes/*.img`.
//! This path never formats media and never mutates host ext4 filesystem metadata.
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::blk_channel::Request;
use crate::ext4;
use crate::file_claim::{self, FileClaim};
use crate::nvme;
use crate::read_later::read_later;
use crate::sync::SpinMutex;
use cranos_runtime::block_volume::{
    ExtentMap, HEADER, Id, Reservations, VolumeBacking, discover_all_volumes,
    discover_unique_volume, parse_header,
};
use cranos_runtime::kernel_session_docs_hotpath::{
    HomeLocationView, format_home_dir_into, format_home_display_location_into,
    format_home_file_path_into, format_home_short_name_into, format_space_joined_into,
    mark_duplicate_home_ids_in, visit_volume_backing_ranges,
};

static WRITERS: SpinMutex<Reservations> = SpinMutex::new(Reservations::new());
/// The closed volumes with a write that still needs a flush.
static CLOSING: SpinMutex<Vec<Closing>> = SpinMutex::new(Vec::new());
static HAS_CLOSING: AtomicBool = AtomicBool::new(false);
/// A new guest waits this long for the last flush of the old one.
const CLOSE_WAIT: u64 = 12_000_000_000;

/// Physical origin of one discovered verified `CRANVOL1` writable guest home volume.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HomeSource {
    Raw { disk: usize },
    Gpt { disk: usize, part: usize },
    File { disk: usize, path: String },
}

impl HomeSource {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Raw { .. } => "raw",
            Self::Gpt { .. } => "gpt",
            Self::File { .. } => "file",
        }
    }

    pub fn disk_idx(&self) -> usize {
        match self {
            Self::Raw { disk } | Self::Gpt { disk, .. } | Self::File { disk, .. } => *disk,
        }
    }

    pub fn gpt_part(&self) -> Option<usize> {
        match self {
            Self::Gpt { part, .. } => Some(*part),
            _ => None,
        }
    }

    pub fn file_path(&self) -> Option<&str> {
        match self {
            Self::File { path, .. } => Some(path.as_str()),
            _ => None,
        }
    }

    fn location_view(&self) -> HomeLocationView<'_> {
        match self {
            Self::Raw { disk } => HomeLocationView::Raw { disk: *disk },
            Self::Gpt { disk, part } => HomeLocationView::Gpt { disk: *disk, part: *part },
            Self::File { path, .. } => HomeLocationView::File { path: path.as_str() },
        }
    }

    pub fn display_location(&self) -> String {
        let mut out = String::with_capacity(32);
        format_home_display_location_into(self.location_view(), &mut out);
        out
    }

    pub fn short_name(&self) -> String {
        let mut out = String::with_capacity(32);
        format_home_short_name_into(self.location_view(), &mut out);
        out
    }
}

/// Summary of one discovered verified `CRANVOL1` home volume across raw, GPT, and file backing.
#[derive(Clone, Debug)]
pub struct DiscoveredHome {
    pub id: Id,
    pub source: HomeSource,
    pub size_mib: u64,
    pub duplicate: bool,
}

type FileHome = (Id, VolumeBacking, HomeSource);

/// Returns the homes in files and the last error of a disk. After an error the list can lack a home.
fn scan_file_backed_homes() -> (Vec<FileHome>, Option<&'static str>) {
    let mut found = Vec::new();
    let mut failed = None;
    let mut dir = String::with_capacity(32);
    let mut full_path = String::with_capacity(80);
    let mut skip = |error| {
        if !matches!(error, "path not found" | "not a directory" | "not a regular file") {
            failed = Some(error);
        }
    };
    for vol_idx in ext4::nvme_vol_indices() {
        format_home_dir_into(vol_idx, &mut dir);
        let entries = match ext4::list_dir(&dir) {
            Ok(entries) => entries,
            Err(error) => {
                skip(error);
                continue;
            }
        };
        for entry in entries {
            if entry.is_dir || !entry.name.ends_with(".img") {
                continue;
            }
            format_home_file_path_into(&dir, &entry.name, &mut full_path);
            let mut file = match ext4::OpenFile::open(&full_path) {
                Ok(file) => file,
                Err(error) => {
                    skip(error);
                    continue;
                }
            };
            let file_size = file.size();
            if file_size < (HEADER as u64) + (64 << 20) {
                continue;
            }
            let mut hdr = [0u8; HEADER];
            match file.read_at(0, &mut hdr) {
                Ok(HEADER) => {}
                Ok(_) => continue,
                Err(error) => {
                    skip(error);
                    continue;
                }
            }
            let Some((_, cap)) = parse_header(&hdr, file_size) else {
                continue;
            };
            let Some(required) = (HEADER as u64).checked_add(cap) else {
                continue;
            };
            let Ok((nvme_disk, sector_size, raw_extents)) = file.verified_nvme_extents(required)
            else {
                continue;
            };
            let Some((id, map)) = ExtentMap::new(nvme_disk, &hdr, file_size, sector_size, &raw_extents)
            else {
                continue;
            };
            found.push((
                id,
                VolumeBacking::Extents(map),
                HomeSource::File {
                    disk: nvme_disk,
                    path: full_path.clone(),
                },
            ));
        }
    }
    (found, failed)
}

/// Lists all verified `CRANVOL1` home volumes (raw NVMe, GPT partitions, and non-sparse
/// extent-mapped files under `volN:/cranos/homes/*.img`), marking duplicate UUIDs across all sources.
pub fn discover_all_homes() -> Vec<DiscoveredHome> {
    let count = nvme::disk_count();
    let mut raw_specs = Vec::with_capacity(count);
    for idx in 0..count {
        if let Some(info) = nvme::disk_info(idx) {
            raw_specs.push((info.sector_size, info.total_sectors));
        } else {
            raw_specs.push((0, 0));
        }
    }

    let mut out: Vec<DiscoveredHome> = discover_all_volumes(&raw_specs, nvme::read_bytes)
        .into_iter()
        .map(|v| DiscoveredHome {
            id: v.id,
            source: match v.gpt_part {
                Some(part) => HomeSource::Gpt {
                    disk: v.range.disk,
                    part,
                },
                None => HomeSource::Raw { disk: v.range.disk },
            },
            size_mib: v.range.len >> 20,
            duplicate: v.duplicate,
        })
        .collect();

    let file_homes = scan_file_backed_homes().0;
    out.reserve(file_homes.len());
    for (id, backing, source) in file_homes {
        out.push(DiscoveredHome {
            id,
            source,
            size_mib: backing.len() >> 20,
            duplicate: false,
        });
    }

    mark_duplicate_home_ids_in(&mut out, |home| home.id, |home| home.duplicate = true);
    out
}

/// The right of one program to use the volume. The right ends with this value.
struct Grant {
    id: Id,
    backing: VolumeBacking,
    _claim: Claim,
}

/// Keeps the storage service away from the blocks of a home.
enum Claim {
    /// The service does not mount this partition.
    Partition(usize, u64, u64),
    File(#[allow(dead_code)] FileClaim),
}

impl Claim {
    fn partition(backing: &VolumeBacking) -> Result<Self, &'static str> {
        let VolumeBacking::Range(range) = backing else {
            return Err("a home in a file has another claim");
        };
        crate::storage_bridge::claim_legacy_range(range.disk, range.base_byte, range.len)?;
        Ok(Self::Partition(range.disk, range.base_byte, range.len))
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        if let Self::Partition(disk, start, len) = *self {
            crate::storage_bridge::release_legacy_range(disk, start, len);
        }
    }
}

impl Grant {
    fn new(id: Id, backing: VolumeBacking, claim: Claim) -> Result<Self, &'static str> {
        WRITERS.lock().acquire_backing(backing.clone())?;
        Ok(Self { id, backing, _claim: claim })
    }
}

impl Drop for Grant {
    fn drop(&mut self) {
        WRITERS.lock().release_backing(&self.backing);
    }
}

/// The last flush of a closed volume. No other program gets the volume before its end.
struct Closing {
    grant: Grant,
    flush: nvme::Job,
}

impl Closing {
    /// Returns `true` at the end.
    fn poll(&mut self) -> bool {
        let Some((disk, result)) = self.flush.poll() else {
            return false;
        };
        let Err(error) = result else {
            return true;
        };
        if disk.is_recovering() {
            // A slow drive can still finish its command. Then it still has the earlier writes.
            self.flush = nvme::Job::flush(disk);
            return false;
        }
        crate::kprintln!(
            "[home] nvme{}: the last writes of a closed volume may be lost: {error}",
            disk.index
        );
        true
    }
}

/// Advances the last flush of each closed volume. The desktop core calls this in its loop.
pub fn poll_closing() {
    if !HAS_CLOSING.load(Ordering::Acquire) {
        return;
    }
    let mut closing = {
        let mut guard = CLOSING.lock();
        if guard.is_empty() {
            HAS_CLOSING.store(false, Ordering::Release);
            return;
        }
        core::mem::take(&mut *guard)
    };
    closing.retain_mut(|volume| !volume.poll());
    let mut guard = CLOSING.lock();
    if !closing.is_empty() {
        guard.append(&mut closing);
    }
    HAS_CLOSING.store(!guard.is_empty(), Ordering::Release);
}

/// Returns true while a closed volume still saves its last changes.
pub fn is_closing() -> bool {
    HAS_CLOSING.load(Ordering::Acquire) && !CLOSING.lock().is_empty()
}

/// Waits for the last flush of a program that used this volume before.
pub async fn closed(id: Id) -> Result<(), &'static str> {
    let limit = crate::cpu::now_nanos() + CLOSE_WAIT;
    while CLOSING.lock().iter().any(|volume| volume.grant.id == id) {
        if crate::cpu::now_nanos() >= limit {
            return Err("the last program still saves its files to this Linux home");
        }
        cranos_runtime::checkpoint().await;
    }
    Ok(())
}

/// Opens a volume for a program. The storage service can hold the disk of a home in a file for a moment,
/// or it must first open a disk that nobody unmounted.
pub async fn ready(id: Id) -> Result<Volume, String> {
    const PAUSE: u64 = 100_000_000;
    closed(id).await?;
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

/// Claims the file of a home. The storage service can have changed the file system since the search, so
/// only the blocks of the claim count.
async fn claim_file(id: Id, path: &str, len: u64) -> Result<(VolumeBacking, Claim), &'static str> {
    const GONE: &str = "Linux home volume unavailable";
    let size = len.checked_add(HEADER as u64).ok_or(GONE)?;
    let claim = FileClaim::take(path, size).await?;
    let first = claim.extents.first().ok_or(GONE)?;
    let sector_size = nvme::disk_info(claim.disk).ok_or(GONE)?.sector_size;
    let header = read_later(|| {
        let mut header = [0u8; HEADER];
        nvme::read_bytes(claim.disk, first.phys_start, &mut header).map(|()| header)
    })
    .await?;
    match ExtentMap::new(claim.disk, &header, size, sector_size, &claim.extents) {
        Some((found, map)) if found == id => Ok((VolumeBacking::Extents(map), Claim::File(claim))),
        _ => Err(GONE),
    }
}

pub struct Volume {
    /// `None` only after the close.
    grant: Option<Grant>,
    disk: nvme::OpenDisk,
    pub len: u64,
    failed: bool,
    /// The guest has a write or a flush without a result.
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
        let mut selected = match read_later(|| discover_unique_volume(id, &disks, nvme::read_bytes)).await {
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

    /// Opens a volume that is a whole disk or a partition.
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

    /// The ranges of the disk behind a range of the volume.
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
            Request::Read(offset, len) => Some(nvme::Job::read(self.disk, self.ranges(offset, len)?)),
            _ if self.failed => None,
            Request::Write(offset, src) => {
                Some(nvme::Job::write(self.disk, self.ranges(offset, src.len())?, src))
            }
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

    /// Runs one request to its end. The desktop core continues with its other work meanwhile.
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
        if self.read(1024, &mut sb) { fingerprint(&sb) } else { 0 }
    }
}

const SUPERBLOCK: Request = Request::Read(1024, 1024);

fn fingerprint(superblock: &[u8]) -> u64 {
    let digest = cranos_runtime::vm_snapshot::sha256_chunk(superblock);
    let first = digest.first_chunk().map_or(0, |first| u64::from_le_bytes(*first));
    first.max(1)
}

/// The desktop core closes a volume. It never waits for the disk here.
impl Drop for Volume {
    fn drop(&mut self) {
        if (self.changes || self.disk.needs_flush())
            && let Some(grant) = self.grant.take()
        {
            let flush = nvme::Job::flush(self.disk);
            CLOSING.lock().push(Closing { grant, flush });
            HAS_CLOSING.store(true, Ordering::Release);
        }
    }
}
