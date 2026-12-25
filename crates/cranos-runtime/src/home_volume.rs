//! Ext4-first home volume ranking, fallback selection, and plain-language NTFS status clarity
//! for container home directories (`#415` item `#98`).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Reverse;

use crate::storage_service::FsKind;
use crate::vfs_bridge::parse_host_path;
use crate::windows_disk::WindowsDisk;

/// Minimum partition size (2 GiB) preferred by the Settings UI to filter out small EFI/recovery
/// or `/boot` partitions when full-sized data partitions are available.
pub const MIN_UI_HOME_VOLUME_MIB: u64 = 2048;

/// Plain-language explanation of what keeping a container home on Windows NTFS means.
pub const NTFS_HOME_EXPLANATION: &str =
    "A home on Windows NTFS stays writable only when Windows was shut down completely. Fast Startup, sleep, or a crash opens NTFS read-only until Windows checks the disk and shuts down. An ext4 Linux disk keeps a journal that repairs itself automatically.";

/// Plain-language explanation shown before the storage service probes Windows Fast Startup state.
pub const NTFS_UNCHECKED_EXPLANATION: &str =
    "CranOS checks Windows NTFS disks for Fast Startup or an unclean log when opening storage. A home on NTFS cannot save changes while Windows sleeps or after a crash until Windows checks the disk and shuts down completely.";

/// Plain-language notice when no writable ext4 disk exists and CranOS falls back to clean NTFS.
pub const NO_EXT4_FALLBACK_NOTICE: &str =
    "No writable ext4 disk was found; using a clean Windows NTFS disk instead. Homes on NTFS stay writable only when Windows shuts down completely (no Fast Startup) and need Windows for crash recovery.";

/// Plain-language error when neither a writable ext4 disk nor a clean NTFS fallback exists.
pub const NO_WRITABLE_HOME_VOLUME: &str =
    "No writable ext4 or clean NTFS volume was found for a saved home. Attach a Linux ext4 disk, shut Windows down completely, or use a temporary session.";

/// Preference tier for container home filesystems (`Ext4` < `OtherLinux` < `Ntfs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HomeFsTier {
    /// Journaled ext4 volume (auto-repairs after power loss and preserves kept-memory marks).
    Ext4 = 0,
    /// Other writable Linux filesystems (`btrfs`, `xfs`, `f2fs`).
    OtherLinux = 1,
    /// Windows NTFS fallback (writable only when Windows shut down cleanly).
    Ntfs = 2,
}

impl HomeFsTier {
    /// Maps a partition filesystem kind to a container home tier, or `None` when unsuitable for
    /// Linux container POSIX homes (e.g. FAT32, exFAT, ISO-9660).
    pub const fn from_fs(fs: FsKind) -> Option<Self> {
        match fs {
            FsKind::Ext4 => Some(Self::Ext4),
            FsKind::Btrfs | FsKind::Xfs | FsKind::F2fs => Some(Self::OtherLinux),
            FsKind::Ntfs => Some(Self::Ntfs),
            FsKind::Exfat | FsKind::Vfat | FsKind::Iso9660 | FsKind::Unknown => None,
        }
    }
}

/// Snapshot of one physical partition considered for a container home directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HomeVolumeCandidate {
    pub vol: String,
    pub fs: FsKind,
    pub mib: u64,
    pub is_esp: bool,
    pub writable_backing: bool,
    pub service_running: bool,
    pub mounted_by_service: bool,
    pub service_rw: bool,
    pub legacy_cranvol: bool,
    pub linux_closed: Option<String>,
    pub windows_state: Option<WindowsDisk>,
}

/// Ranked partition outcome with explicit writability and plain-language read-only explanation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankedHomeVolume {
    pub vol: String,
    pub fs: FsKind,
    pub mib: u64,
    pub tier: HomeFsTier,
    pub writable: bool,
    pub ntfs_unchecked: bool,
    pub read_only_reason: Option<String>,
}

/// Result of ext4-first ranking and NTFS constraint evaluation across discovered partitions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HomeVolumePlan {
    pub preferred: Option<RankedHomeVolume>,
    pub ranked: Vec<RankedHomeVolume>,
    pub has_ext4: bool,
    pub has_writable_ext4: bool,
    pub has_ntfs: bool,
    pub has_read_only_ntfs: bool,
    pub ntfs_notice: Option<String>,
    pub fallback_notice: Option<String>,
}

impl HomeVolumePlan {
    /// Returns the preferred writable volume name, or `default` when none is available.
    pub fn preferred_vol_or(&self, default: &str) -> String {
        self.preferred
            .as_ref()
            .map_or_else(|| String::from(default), |v| v.vol.clone())
    }

    /// Plain-language reason why no writable volume is available for saved homes.
    pub fn unavailable_reason(&self) -> String {
        if let Some(ro_ntfs) = self
            .ranked
            .iter()
            .find(|v| v.fs == FsKind::Ntfs && !v.writable && v.read_only_reason.is_some())
            && let Some(ref why) = ro_ntfs.read_only_reason
        {
            return if !self.has_writable_ext4 {
                format!("No writable ext4 disk was found. {why}")
            } else {
                why.clone()
            };
        }
        if let Some(ro_other) = self
            .ranked
            .iter()
            .find(|v| !v.writable && v.read_only_reason.is_some())
            && let Some(ref why) = ro_other.read_only_reason
        {
            return why.clone();
        }
        String::from(NO_WRITABLE_HOME_VOLUME)
    }

    /// Plain-language status or explanation for a configured `+home=dir:<path>` location.
    pub fn explain_home_dir(&self, home_dir: &str) -> Option<String> {
        let vol = volume_of_home_dir(home_dir)?;
        if let Some(entry) = self.ranked.iter().find(|v| v.vol == vol) {
            if !entry.writable {
                return entry.read_only_reason.clone();
            }
            if entry.fs == FsKind::Ntfs {
                return Some(String::from(if entry.ntfs_unchecked {
                    NTFS_UNCHECKED_EXPLANATION
                } else {
                    NTFS_HOME_EXPLANATION
                }));
            }
            return None;
        }
        if vol.starts_with("ntfs") {
            return Some(String::from(NTFS_HOME_EXPLANATION));
        }
        None
    }

    /// Returns `true` when `vol` is currently recorded as read-only or Windows-closed.
    pub fn is_read_only_vol(&self, vol: &str) -> bool {
        self.ranked.iter().any(|v| v.vol == vol && !v.writable)
    }

    /// Concise notice for App Installer when falling back to NTFS or blocked on read-only NTFS.
    pub fn installer_notice(&self) -> Option<String> {
        if self.preferred.is_none() {
            return Some(self.unavailable_reason());
        }
        if !self.has_writable_ext4 && self.preferred.as_ref().is_some_and(|p| p.fs == FsKind::Ntfs)
        {
            return self.fallback_notice.clone();
        }
        None
    }
}

/// Extracts the canonical volume name (e.g. `"vol0"`, `"ntfs0"`) from a host directory path.
pub fn volume_of_home_dir(home_dir: &str) -> Option<String> {
    let trimmed = home_dir.trim();
    let normalized = if let Some((vol, rel)) = trimmed.split_once(':') {
        let rel = rel.trim_start_matches('/');
        if rel.is_empty() {
            format!("/{vol}")
        } else {
            format!("/{vol}/{rel}")
        }
    } else {
        String::from(trimmed)
    };
    parse_host_path(&normalized)
        .ok()
        .and_then(|target| target.service_path().map(|(vol, _)| vol))
}

/// Plain-language reason why an NTFS volume is open read-only and requires Windows to repair or
/// shut down completely before CranOS can write there.
pub const fn ntfs_read_only_reason(state: WindowsDisk) -> &'static str {
    match state {
        WindowsDisk::Asleep => {
            "Windows Fast Startup or sleep was detected on this NTFS disk, so it is open for reading only. Start Windows and shut it down completely to write here, or copy the home folder in Files to an ext4 disk."
        }
        WindowsDisk::NotClosed => {
            "Windows left a dirty log on this NTFS disk (not closed cleanly), so it is open for reading only. Crash recovery needs Windows: start Windows, let it check the disk and shut it down, or copy the home folder in Files to an ext4 disk."
        }
        WindowsDisk::CutOff => {
            "CranOS or Linux stopped during a write on this NTFS disk, leaving a dirty log. Crash recovery needs Windows: start Windows, let it check the disk and shut it down, or copy the home folder in Files to an ext4 disk."
        }
        WindowsDisk::Unknown => {
            "CranOS could not verify that Windows closed this NTFS disk cleanly, so it is open for reading only. Crash recovery needs Windows: start Windows to check the disk and shut it down, or copy the home folder in Files to an ext4 disk."
        }
        WindowsDisk::Closed => NTFS_HOME_EXPLANATION,
    }
}

fn evaluate_candidate(c: &HomeVolumeCandidate, tier: HomeFsTier) -> RankedHomeVolume {
    let mut ntfs_unchecked = false;
    let read_only_reason = if !c.writable_backing {
        Some(String::from("This disk does not allow changes (read-only)."))
    } else if let Some(ref why) = c.linux_closed {
        Some(why.clone())
    } else if c.fs == FsKind::Ntfs {
        match c.windows_state {
            Some(
                ws @ (WindowsDisk::Asleep
                | WindowsDisk::NotClosed
                | WindowsDisk::CutOff
                | WindowsDisk::Unknown),
            ) => Some(String::from(ntfs_read_only_reason(ws))),
            Some(WindowsDisk::Closed) => {
                if c.service_running && c.mounted_by_service && !c.service_rw {
                    Some(String::from(ntfs_read_only_reason(WindowsDisk::Unknown)))
                } else {
                    None
                }
            }
            None => {
                if c.service_running && c.mounted_by_service && !c.service_rw {
                    Some(String::from(ntfs_read_only_reason(WindowsDisk::Unknown)))
                } else if c.service_running && c.mounted_by_service && c.service_rw {
                    None
                } else {
                    ntfs_unchecked = true;
                    None
                }
            }
        }
    } else if c.service_running && c.mounted_by_service && !c.service_rw {
        Some(String::from(
            "This disk is open for reading only and needs a filesystem check.",
        ))
    } else if c.service_running && !c.mounted_by_service {
        Some(String::from(
            "The storage service did not open this disk for writing.",
        ))
    } else {
        None
    };

    RankedHomeVolume {
        vol: c.vol.clone(),
        fs: c.fs,
        mib: c.mib,
        tier,
        writable: read_only_reason.is_none(),
        ntfs_unchecked,
        read_only_reason,
    }
}

/// Ranks home-capable volumes ext4-first (`Ext4` > `OtherLinux` > clean `Ntfs`), placing
/// partitions `>= min_mib` first (or filtering `< min_mib` when `enforce_min_mib` is `true`).
pub fn plan_home_volumes(
    candidates: &[HomeVolumeCandidate],
    min_mib: u64,
) -> HomeVolumePlan {
    plan_with_filter(candidates, min_mib, min_mib > 0)
}

/// UI-oriented plan that hides tiny `/boot` (`ext4 < 2 GiB`) and Windows Recovery (`ntfs < 2 GiB`)
/// partitions whenever a full-sized `>= 2 GiB` partition exists, while still working on small test
/// disks that only have `< 2 GiB` volumes.
pub fn plan_ui_home_volumes(candidates: &[HomeVolumeCandidate]) -> HomeVolumePlan {
    let has_large_any = candidates.iter().any(|c| {
        !c.is_esp
            && !c.legacy_cranvol
            && HomeFsTier::from_fs(c.fs).is_some()
            && c.mib >= MIN_UI_HOME_VOLUME_MIB
    });
    let filtered: Vec<HomeVolumeCandidate> = candidates
        .iter()
        .filter(|c| {
            if c.is_esp || c.legacy_cranvol || HomeFsTier::from_fs(c.fs).is_none() {
                return false;
            }
            !has_large_any || c.mib >= MIN_UI_HOME_VOLUME_MIB
        })
        .cloned()
        .collect();
    plan_with_filter(&filtered, MIN_UI_HOME_VOLUME_MIB, false)
}

fn plan_with_filter(
    candidates: &[HomeVolumeCandidate],
    min_mib: u64,
    enforce_min_mib: bool,
) -> HomeVolumePlan {
    let mut ranked = Vec::new();
    for c in candidates {
        if c.is_esp || c.legacy_cranvol {
            continue;
        }
        if enforce_min_mib && c.mib < min_mib {
            continue;
        }
        let Some(tier) = HomeFsTier::from_fs(c.fs) else {
            continue;
        };
        ranked.push(evaluate_candidate(c, tier));
    }

    let has_full_sized = ranked.iter().any(|v| v.mib >= MIN_UI_HOME_VOLUME_MIB);
    let pref_mib = if enforce_min_mib {
        min_mib
    } else if has_full_sized {
        min_mib.max(MIN_UI_HOME_VOLUME_MIB)
    } else {
        0
    };
    ranked.sort_by(|a, b| {
        (
            !a.writable,
            a.mib < pref_mib,
            a.tier,
            Reverse(a.mib),
            a.vol.as_str(),
        )
            .cmp(&(
                !b.writable,
                b.mib < pref_mib,
                b.tier,
                Reverse(b.mib),
                b.vol.as_str(),
            ))
    });

    let has_ext4 = ranked.iter().any(|v| v.fs == FsKind::Ext4 && v.mib >= pref_mib);
    let has_writable_ext4 = ranked
        .iter()
        .any(|v| v.fs == FsKind::Ext4 && v.writable && v.mib >= pref_mib);
    let has_ntfs = ranked.iter().any(|v| v.fs == FsKind::Ntfs);
    let has_read_only_ntfs = ranked.iter().any(|v| v.fs == FsKind::Ntfs && !v.writable);
    let preferred = ranked.iter().find(|v| v.writable).cloned();

    let ntfs_notice = if has_read_only_ntfs {
        ranked
            .iter()
            .find(|v| v.fs == FsKind::Ntfs && !v.writable)
            .and_then(|v| v.read_only_reason.clone())
    } else if has_ntfs {
        let unchecked = ranked
            .iter()
            .any(|v| v.fs == FsKind::Ntfs && v.writable && v.ntfs_unchecked);
        Some(String::from(if unchecked {
            NTFS_UNCHECKED_EXPLANATION
        } else {
            NTFS_HOME_EXPLANATION
        }))
    } else {
        None
    };

    let mut plan = HomeVolumePlan {
        preferred: preferred.clone(),
        ranked,
        has_ext4,
        has_writable_ext4,
        has_ntfs,
        has_read_only_ntfs,
        ntfs_notice,
        fallback_notice: None,
    };

    if !plan.has_writable_ext4 {
        plan.fallback_notice = Some(match preferred {
            Some(ref p) if p.fs == FsKind::Ntfs => {
                if p.ntfs_unchecked {
                    format!(
                        "No writable ext4 disk was found; using Windows NTFS ({}) as fallback. {NTFS_UNCHECKED_EXPLANATION}",
                        p.vol
                    )
                } else {
                    String::from(NO_EXT4_FALLBACK_NOTICE)
                }
            }
            Some(ref p) => format!(
                "No writable ext4 disk was found; using {} ({}) for saved homes.",
                p.vol,
                p.fs.label()
            ),
            None => plan.unavailable_reason(),
        });
    }

    plan
}
