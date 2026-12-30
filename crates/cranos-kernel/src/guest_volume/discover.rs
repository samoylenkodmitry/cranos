use alloc::string::String;
use alloc::vec::Vec;

use crate::ext4;
use crate::nvme;
use crate::sync::SpinMutex;
use cranos_runtime::block_volume::{
    DiscoveredVolume, ExtentMap, HEADER, Id, VolumeBacking, discover_all_volumes, parse_header,
};
use cranos_runtime::kernel_session_docs_hotpath::{
    HomeLocationView, format_home_dir_into, format_home_display_location_into,
    format_home_file_path_into, format_home_short_name_into, mark_duplicate_home_ids_in,
};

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
            Self::Gpt { disk, part } => HomeLocationView::Gpt {
                disk: *disk,
                part: *part,
            },
            Self::File { path, .. } => HomeLocationView::File {
                path: path.as_str(),
            },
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

pub(super) fn scan_file_backed_homes() -> (Vec<FileHome>, Option<&'static str>) {
    let mut found = Vec::new();
    let mut failed = None;
    let mut dir = String::with_capacity(32);
    let mut full_path = String::with_capacity(80);
    let mut skip = |error| {
        if !matches!(
            error,
            "path not found" | "not a directory" | "not a regular file"
        ) {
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
            let Some((id, map)) =
                ExtentMap::new(nvme_disk, &hdr, file_size, sector_size, &raw_extents)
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

static RAW_VOLUMES_CACHE: SpinMutex<Option<(usize, Vec<DiscoveredVolume>)>> = SpinMutex::new(None);

/// Lists all verified `CRANVOL1` home volumes (raw NVMe, GPT partitions, and non-sparse
/// extent-mapped files under `volN:/cranos/homes/*.img`), marking duplicate UUIDs across all sources.
pub fn discover_all_homes() -> Vec<DiscoveredHome> {
    let count = nvme::disk_count();
    let raw_vols = if let Some((cached_count, cached)) = RAW_VOLUMES_CACHE.lock().as_ref()
        && *cached_count == count
    {
        cached.clone()
    } else {
        let mut raw_specs = Vec::with_capacity(count);
        for idx in 0..count {
            if let Some(info) = nvme::disk_info(idx) {
                raw_specs.push((info.sector_size, info.total_sectors));
            } else {
                raw_specs.push((0, 0));
            }
        }
        let failures = crate::read_later::failures();
        let scanned = discover_all_volumes(&raw_specs, nvme::read_bytes);
        if failures.is_none() || failures == crate::read_later::failures() {
            *RAW_VOLUMES_CACHE.lock() = Some((count, scanned.clone()));
        }
        scanned
    };
    let file_homes = scan_file_backed_homes().0;
    let mut out = Vec::with_capacity(raw_vols.len() + file_homes.len());
    for v in raw_vols {
        out.push(DiscoveredHome {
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
        });
    }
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
