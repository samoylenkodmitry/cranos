//! Writable block grant for one provisioned NVMe namespace, verified GPT partition,
//! or verified non-sparse extent-mapped `CRANVOL1` file under `volN:/cranos/homes/*.img`.
//! This path never formats media and never mutates host ext4 filesystem metadata.
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::ext4;
use crate::nvme;
use crate::sync::SpinMutex;
use cranos_runtime::block_volume::{
    ExtentMap, HEADER, Id, Reservations, VolumeBacking, discover_all_volumes,
    discover_unique_volume, parse_header,
};

static WRITERS: SpinMutex<Reservations> = SpinMutex::new(Reservations::new());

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

    pub fn display_location(&self) -> String {
        match self {
            Self::Raw { disk } => format!("nvme{disk} (raw)"),
            Self::Gpt { disk, part } => format!("nvme{disk}p{part} (GPT)"),
            Self::File { path, .. } => format!("{path} (file)"),
        }
    }

    pub fn short_name(&self) -> String {
        match self {
            Self::Raw { disk } => format!("nvme{disk}"),
            Self::Gpt { disk, part } => format!("nvme{disk}p{part}"),
            Self::File { path, .. } => path
                .rsplit('/')
                .next()
                .unwrap_or(path.as_str())
                .strip_suffix(".img")
                .unwrap_or(path.as_str())
                .into(),
        }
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
    let mut skip = |error| {
        if !matches!(error, "path not found" | "not a directory" | "not a regular file") {
            failed = Some(error);
        }
    };
    for vol_idx in ext4::nvme_vol_indices() {
        let dir = format!("vol{vol_idx}:/cranos/homes");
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
            let full_path = format!("{dir}/{}", entry.name);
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
                    path: full_path,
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

    for (id, backing, source) in scan_file_backed_homes().0 {
        out.push(DiscoveredHome {
            id,
            source,
            size_mib: backing.len() >> 20,
            duplicate: false,
        });
    }

    for i in 0..out.len() {
        for j in (i + 1)..out.len() {
            if out[i].id == out[j].id {
                out[i].duplicate = true;
                out[j].duplicate = true;
            }
        }
    }
    out
}

pub struct Volume {
    backing: VolumeBacking,
    disk: nvme::OpenDisk,
    pub len: u64,
    failed: bool,
    legacy_claim: Option<(usize, u64, u64)>,
}

fn backing_physical_claim(backing: &VolumeBacking) -> Option<(usize, u64, u64)> {
    match backing {
        VolumeBacking::Range(r) => Some((r.disk, r.base_byte, r.len)),
        VolumeBacking::Extents(map) => {
            let (start, len) = map.physical_bounds()?;
            Some((map.disk, start, len))
        }
    }
}

impl Volume {
    pub fn open(id: Id) -> Result<Self, &'static str> {
        let count = nvme::disk_count();
        let mut disks = Vec::with_capacity(count);
        for disk in 0..count {
            let info = nvme::disk_info(disk).ok_or("missing NVMe namespace")?;
            disks.push((info.sector_size, info.total_sectors));
        }
        let mut selected: Option<VolumeBacking> = match discover_unique_volume(id, &disks, nvme::read_bytes) {
            Ok(range) => Some(VolumeBacking::Range(range)),
            Err("Linux home volume unavailable") => None,
            Err(err) => return Err(err),
        };
        let (files, failed) = scan_file_backed_homes();
        if let Some(error) = failed {
            // The missing file can hold a second volume with this identifier.
            return Err(error);
        }
        for (file_id, backing, _) in files {
            if file_id == id && selected.replace(backing).is_some() {
                return Err("duplicate Linux home volume");
            }
        }
        let backing = selected.ok_or("Linux home volume unavailable")?;
        let len = backing.len();
        let disk = nvme::OpenDisk::new(backing.disk())?;
        let legacy_claim = backing_physical_claim(&backing);
        if let Some((disk, start, claim_len)) = legacy_claim {
            crate::storage_bridge::claim_legacy_range(disk, start, claim_len)?;
        }
        if let Err(err) = WRITERS.lock().acquire_backing(backing.clone()) {
            if let Some((disk, start, claim_len)) = legacy_claim {
                crate::storage_bridge::release_legacy_range(disk, start, claim_len);
            }
            return Err(err);
        }
        Ok(Self {
            backing,
            disk,
            len,
            failed: false,
            legacy_claim,
        })
    }

    pub fn read(&mut self, offset: u64, dst: &mut [u8]) -> bool {
        match &self.backing {
            VolumeBacking::Range(range) => {
                let Some(off) = range.translate(offset, dst.len()) else {
                    return false;
                };
                self.disk.read(off, dst).is_ok()
            }
            VolumeBacking::Extents(map) => {
                let Some(slices) = map.translate_slices(offset, dst.len()) else {
                    return false;
                };
                let mut pos = 0usize;
                for (phys, chunk_len) in slices {
                    if self.disk.read(phys, &mut dst[pos..pos + chunk_len]).is_err() {
                        return false;
                    }
                    pos += chunk_len;
                }
                pos == dst.len()
            }
        }
    }

    // Writes go to the NVMe write cache without per-sector flushes; durability is enforced on
    // explicit `VIRTIO_BLK_T_FLUSH` barriers (`flush()`) and when the volume closes (`Drop`).
    pub fn write(&mut self, offset: u64, src: &[u8]) -> bool {
        match &self.backing {
            VolumeBacking::Range(range) => {
                let Some(off) = range.translate(offset, src.len()) else {
                    return false;
                };
                if !self.failed {
                    self.failed = self.disk.write(off, src).is_err();
                }
                !self.failed
            }
            VolumeBacking::Extents(map) => {
                let Some(slices) = map.translate_slices(offset, src.len()) else {
                    return false;
                };
                if !self.failed {
                    let mut pos = 0usize;
                    for (phys, chunk_len) in slices {
                        if self.disk.write(phys, &src[pos..pos + chunk_len]).is_err() {
                            self.failed = true;
                            break;
                        }
                        pos += chunk_len;
                    }
                }
                !self.failed
            }
        }
    }

    pub fn flush(&mut self) -> bool {
        if self.failed {
            return false;
        }
        if self.disk.flush().is_err() {
            self.failed = true;
        }
        !self.failed
    }

    pub fn failed(&self) -> bool {
        self.failed
    }

    /// Computes a fast 64-bit SHA-256 fingerprint of the guest volume's ext4 superblock
    /// (`offset = 1024`, 1024 bytes) to detect any mutation to the saved home across boots.
    pub fn superblock_fingerprint(&mut self) -> u64 {
        let mut sb = [0u8; 1024];
        if !self.read(1024, &mut sb) {
            return 0;
        }
        let digest = cranos_runtime::vm_snapshot::sha256_chunk(&sb);
        let fp = u64::from_le_bytes([
            digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
        ]);
        fp.max(1)
    }
}

impl Drop for Volume {
    fn drop(&mut self) {
        let _ = self.flush();
        WRITERS.lock().release_backing(&self.backing);
        if let Some((disk, start, claim_len)) = self.legacy_claim.take() {
            crate::storage_bridge::release_legacy_range(disk, start, claim_len);
        }
    }
}
