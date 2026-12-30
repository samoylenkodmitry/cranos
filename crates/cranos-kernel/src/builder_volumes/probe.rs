use cranos_runtime::builder_volumes::{
    BUILDER_CACHE_CANDIDATE_PATHS, BUILDER_CACHE_MAX_BYTES, BUILDER_CACHE_MIN_BYTES,
    BUILDER_TOOLCHAIN_CANDIDATE_PATHS, BuilderExtentMap, BuilderVolumeStatusView,
};

use crate::ext4;

use super::attach::open_toolchain_at;

pub struct ProbedVolume {
    pub available: bool,
    pub path: &'static str,
    pub bytes: u64,
    pub writable: bool,
    pub extents: usize,
    pub note: &'static str,
}

impl ProbedVolume {
    pub fn as_view(&self) -> BuilderVolumeStatusView<'_> {
        BuilderVolumeStatusView {
            available: self.available,
            path: self.path,
            bytes: self.bytes,
            writable: self.writable,
            extents: self.extents,
            note: self.note,
        }
    }
}

pub fn probe_scratch_cache_status() -> ProbedVolume {
    for candidate in BUILDER_CACHE_CANDIDATE_PATHS {
        let Ok(mut file) = ext4::OpenFile::open(candidate) else {
            continue;
        };
        let aligned_len = file.size() & !4095u64;
        if !(BUILDER_CACHE_MIN_BYTES..=BUILDER_CACHE_MAX_BYTES).contains(&aligned_len) {
            return ProbedVolume {
                available: false,
                path: candidate,
                bytes: file.size(),
                writable: true,
                extents: 0,
                note: "image size outside supported 4 MiB..64 GiB range",
            };
        }
        match file.verified_nvme_extents(aligned_len) {
            Ok((disk_idx, sector_size, extents)) => {
                if let Ok(map) = BuilderExtentMap::new(disk_idx, sector_size, aligned_len, extents)
                {
                    return ProbedVolume {
                        available: true,
                        path: candidate,
                        bytes: map.byte_len(),
                        writable: true,
                        extents: map.extent_count(),
                        note: "persistent writable ext4 cache ready",
                    };
                }
            }
            Err(why) => {
                return ProbedVolume {
                    available: false,
                    path: candidate,
                    bytes: aligned_len,
                    writable: true,
                    extents: 0,
                    note: why,
                };
            }
        }
    }
    ProbedVolume {
        available: false,
        path: "",
        bytes: 0,
        writable: true,
        extents: 0,
        note: "optional scratch cache not present; using dynamic tmpfs",
    }
}

pub fn probe_offline_toolchain_status() -> ProbedVolume {
    for candidate in BUILDER_TOOLCHAIN_CANDIDATE_PATHS {
        if let Ok(file) = open_toolchain_at(candidate) {
            return ProbedVolume {
                available: true,
                path: candidate,
                bytes: file.size(),
                writable: false,
                extents: 0,
                note: "optional read-only offline toolchain volume ready",
            };
        }
    }
    ProbedVolume {
        available: false,
        path: "",
        bytes: 0,
        writable: false,
        extents: 0,
        note: "optional toolchain volume not present; base ISO runs independently",
    }
}
