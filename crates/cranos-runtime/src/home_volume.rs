#![forbid(unsafe_code)]
//! Ext4-first home volume ranking, fallback selection, and plain-language NTFS status clarity
//! for container home directories (`#415` item `#98`).

use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Reverse;
use core::fmt::Write as _;

use crate::storage_service::FsKind;
use crate::vfs_bridge::MAX_VFS_PATH_BYTES;
use crate::wifi::storage::is_restricted_secret_segments;
use crate::windows_disk::WindowsDisk;

/// Minimum partition size (2 GiB) preferred by the Settings UI to filter out small EFI/recovery
/// or `/boot` partitions when full-sized data partitions are available.
pub const MIN_UI_HOME_VOLUME_MIB: u64 = 2048;

/// Plain-language explanation of what keeping a container home on Windows NTFS means.
pub const NTFS_HOME_EXPLANATION: &str = "A home on Windows NTFS stays writable only when Windows was shut down completely. Fast Startup, sleep, or a crash opens NTFS read-only until Windows checks the disk and shuts down. An ext4 Linux disk keeps a journal that repairs itself automatically.";

/// Plain-language explanation shown before the storage service probes Windows Fast Startup state.
pub const NTFS_UNCHECKED_EXPLANATION: &str = "CranOS checks Windows NTFS disks for Fast Startup or an unclean log when opening storage. A home on NTFS cannot save changes while Windows sleeps or after a crash until Windows checks the disk and shuts down completely.";

/// Plain-language notice when no writable ext4 disk exists and CranOS falls back to clean NTFS.
pub const NO_EXT4_FALLBACK_NOTICE: &str = "No writable ext4 disk was found; using a clean Windows NTFS disk instead. Homes on NTFS stay writable only when Windows shuts down completely (no Fast Startup) and need Windows for crash recovery.";

/// Plain-language error when neither a writable ext4 disk nor a clean NTFS fallback exists.
pub const NO_WRITABLE_HOME_VOLUME: &str = "No writable ext4 or clean NTFS volume was found for a saved home. Attach a Linux ext4 disk, shut Windows down completely, or use a temporary session.";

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
#[derive(Clone, Debug, Default, PartialEq, Eq)]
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
    /// Returns the preferred writable volume name as a borrowed slice, or `default` when none is
    /// available (zero heap allocations).
    pub fn preferred_vol_or_str<'a>(&'a self, default: &'a str) -> &'a str {
        self.preferred.as_ref().map_or(default, |v| v.vol.as_str())
    }

    /// Returns the preferred writable volume name, or `default` when none is available.
    pub fn preferred_vol_or(&self, default: &str) -> String {
        String::from(self.preferred_vol_or_str(default))
    }

    /// Writes the plain-language reason why no writable volume is available into `out` with zero
    /// heap allocations once `out` has capacity.
    pub fn unavailable_reason_into(&self, out: &mut String) {
        out.clear();
        if let Some(ro_ntfs) = self
            .ranked
            .iter()
            .find(|v| v.fs == FsKind::Ntfs && !v.writable && v.read_only_reason.is_some())
            && let Some(ref why) = ro_ntfs.read_only_reason
        {
            if !self.has_writable_ext4 {
                out.push_str("No writable ext4 disk was found. ");
            }
            out.push_str(why);
            return;
        }
        if let Some(ro_other) = self
            .ranked
            .iter()
            .find(|v| !v.writable && v.read_only_reason.is_some())
            && let Some(ref why) = ro_other.read_only_reason
        {
            out.push_str(why);
            return;
        }
        out.push_str(NO_WRITABLE_HOME_VOLUME);
    }

    /// Plain-language reason why no writable volume is available for saved homes.
    pub fn unavailable_reason(&self) -> String {
        let mut out = String::new();
        self.unavailable_reason_into(&mut out);
        out
    }

    /// Borrowed plain-language status or explanation for a configured `+home=dir:<path>` location
    /// with zero heap allocations.
    pub fn explain_home_dir_str(&self, home_dir: &str) -> Option<&str> {
        let vol = volume_of_home_dir_str(home_dir)?;
        if let Some(entry) = self.ranked.iter().find(|v| v.vol == vol) {
            if !entry.writable {
                return entry.read_only_reason.as_deref();
            }
            if entry.fs == FsKind::Ntfs {
                return Some(if entry.ntfs_unchecked {
                    NTFS_UNCHECKED_EXPLANATION
                } else {
                    NTFS_HOME_EXPLANATION
                });
            }
            return None;
        }
        if vol.starts_with("ntfs") {
            return Some(NTFS_HOME_EXPLANATION);
        }
        None
    }

    /// Writes the explanation for `home_dir` into `out` (returns `false` when no notice applies)
    /// with zero heap allocations once `out` has capacity.
    pub fn explain_home_dir_into(&self, home_dir: &str, out: &mut String) -> bool {
        out.clear();
        if let Some(msg) = self.explain_home_dir_str(home_dir) {
            out.push_str(msg);
            true
        } else {
            false
        }
    }

    /// Plain-language status or explanation for a configured `+home=dir:<path>` location.
    pub fn explain_home_dir(&self, home_dir: &str) -> Option<String> {
        self.explain_home_dir_str(home_dir).map(String::from)
    }

    /// Returns `true` when `vol` is currently recorded as read-only or Windows-closed.
    pub fn is_read_only_vol(&self, vol: &str) -> bool {
        self.ranked.iter().any(|v| v.vol == vol && !v.writable)
    }

    /// Writes the App Installer notice into `out` (returns `false` when none applies) with zero
    /// heap allocations once `out` has capacity.
    pub fn installer_notice_into(&self, out: &mut String) -> bool {
        out.clear();
        if self.preferred.is_none() {
            self.unavailable_reason_into(out);
            return true;
        }
        if !self.has_writable_ext4
            && self
                .preferred
                .as_ref()
                .is_some_and(|p| p.fs == FsKind::Ntfs)
            && let Some(ref notice) = self.fallback_notice
        {
            out.push_str(notice);
            return true;
        }
        false
    }

    /// Concise notice for App Installer when falling back to NTFS or blocked on read-only NTFS.
    pub fn installer_notice(&self) -> Option<String> {
        if self.preferred.is_none() {
            return Some(self.unavailable_reason());
        }
        if !self.has_writable_ext4
            && self
                .preferred
                .as_ref()
                .is_some_and(|p| p.fs == FsKind::Ntfs)
        {
            return self.fallback_notice.clone();
        }
        None
    }
}

const MAX_INLINE_HOME_SEGS: usize = 8;

struct HomeSegments<'a> {
    inline: [&'a str; MAX_INLINE_HOME_SEGS],
    len: usize,
    heap: Vec<&'a str>,
}

impl<'a> HomeSegments<'a> {
    const fn new() -> Self {
        Self {
            inline: [""; MAX_INLINE_HOME_SEGS],
            len: 0,
            heap: Vec::new(),
        }
    }

    fn as_slice(&self) -> &[&'a str] {
        if self.heap.is_empty() {
            &self.inline[..self.len]
        } else {
            self.heap.as_slice()
        }
    }

    fn push(&mut self, seg: &'a str) {
        if self.heap.is_empty() && self.len < MAX_INLINE_HOME_SEGS {
            self.inline[self.len] = seg;
            self.len += 1;
        } else {
            if self.heap.is_empty() {
                self.heap.reserve(self.len + 8);
                self.heap.extend_from_slice(&self.inline[..self.len]);
            }
            self.heap.push(seg);
        }
    }
}

fn push_clean_home_segments<'a>(src: &'a str, out: &mut HomeSegments<'a>) -> bool {
    for seg in src.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return false;
        }
        out.push(seg);
    }
    true
}

fn is_ascii_vol_digits(s: &str) -> bool {
    !s.is_empty() && s.len() <= 3 && s.bytes().all(|b| b.is_ascii_digit())
}

fn is_service_mount(mount: &str) -> bool {
    let valid_prefix = |prefix: &str| mount.strip_prefix(prefix).is_some_and(is_ascii_vol_digits);
    valid_prefix("vol")
        || valid_prefix("ntfs")
        || valid_prefix("btrfs")
        || valid_prefix("xfs")
        || valid_prefix("vfat")
        || valid_prefix("f2fs")
        || valid_prefix("exfat")
        || valid_prefix("iso")
        || valid_prefix(crate::sticks::PREFIX)
}

/// Extracts the canonical volume name slice (e.g. `"vol0"`, `"ntfs0"`) directly from `home_dir`
/// with zero heap allocations.
pub fn volume_of_home_dir_str(home_dir: &str) -> Option<&str> {
    let trimmed = home_dir.trim();
    if trimmed.is_empty() || trimmed.bytes().any(|b| b == 0 || b == b'\\') {
        return None;
    }

    let mut segs = HomeSegments::new();
    if let Some((prefix, raw_rel)) = trimmed.split_once(':') {
        let rel = raw_rel.trim_start_matches('/');
        let norm_len = 1 + prefix.len() + if rel.is_empty() { 0 } else { 1 + rel.len() };
        if norm_len > MAX_VFS_PATH_BYTES {
            return None;
        }
        if let Some((before_colon, after_colon)) = rel.split_once(':') {
            let tail = after_colon.trim_start_matches('/');
            let split_len = 1
                + (1 + prefix.len() + 1 + before_colon.len())
                + if tail.is_empty() { 0 } else { 1 + tail.len() };
            if split_len > MAX_VFS_PATH_BYTES {
                return None;
            }
            if !push_clean_home_segments(prefix, &mut segs)
                || !push_clean_home_segments(before_colon, &mut segs)
                || (!tail.is_empty() && !push_clean_home_segments(tail, &mut segs))
            {
                return None;
            }
        } else if !push_clean_home_segments(prefix, &mut segs)
            || (!rel.is_empty() && !push_clean_home_segments(rel, &mut segs))
        {
            return None;
        }
    } else {
        if trimmed.len() > MAX_VFS_PATH_BYTES {
            return None;
        }
        if let Some(rest) = trimmed.strip_prefix("/ntfs/")
            && rest.starts_with("ntfs")
        {
            if !push_clean_home_segments(rest, &mut segs) {
                return None;
            }
        } else if trimmed == "/esp" || trimmed.starts_with("/esp/") {
            // ESP has no storage-service volume root.
            return None;
        } else if !trimmed.starts_with('/') || !push_clean_home_segments(trimmed, &mut segs) {
            return None;
        }
    }

    let slice = segs.as_slice();
    let mount = *slice.first()?;
    if is_restricted_secret_segments(&slice[1..]) || !is_service_mount(mount) {
        return None;
    }
    Some(mount)
}

/// Extracts the canonical volume name (e.g. `"vol0"`, `"ntfs0"`) from a host directory path.
pub fn volume_of_home_dir(home_dir: &str) -> Option<String> {
    volume_of_home_dir_str(home_dir).map(String::from)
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

fn read_only_reason_str<'a>(
    c: &'a HomeVolumeCandidate,
    ntfs_unchecked: &mut bool,
) -> Option<&'a str> {
    *ntfs_unchecked = false;
    if !c.writable_backing {
        Some("This disk does not allow changes (read-only).")
    } else if let Some(ref why) = c.linux_closed {
        Some(why.as_str())
    } else if c.fs == FsKind::Ntfs {
        match c.windows_state {
            Some(
                ws @ (WindowsDisk::Asleep
                | WindowsDisk::NotClosed
                | WindowsDisk::CutOff
                | WindowsDisk::Unknown),
            ) => Some(ntfs_read_only_reason(ws)),
            Some(WindowsDisk::Closed) => {
                if c.service_running && c.mounted_by_service && !c.service_rw {
                    Some(ntfs_read_only_reason(WindowsDisk::Unknown))
                } else {
                    None
                }
            }
            None => {
                if c.service_running && c.mounted_by_service && !c.service_rw {
                    Some(ntfs_read_only_reason(WindowsDisk::Unknown))
                } else if c.service_running && c.mounted_by_service && c.service_rw {
                    None
                } else {
                    *ntfs_unchecked = true;
                    None
                }
            }
        }
    } else if c.service_running && c.mounted_by_service && !c.service_rw {
        Some("This disk is open for reading only and needs a filesystem check.")
    } else if c.service_running && !c.mounted_by_service {
        Some("The storage service did not open this disk for writing.")
    } else {
        None
    }
}

fn assign_opt_str(dst: &mut Option<String>, src: Option<&str>) {
    match (dst, src) {
        (Some(buf), Some(s)) => {
            buf.clear();
            buf.push_str(s);
        }
        (dst @ None, Some(s)) => *dst = Some(String::from(s)),
        (dst, None) => *dst = None,
    }
}

fn update_ranked_from_candidate(
    dst: &mut RankedHomeVolume,
    c: &HomeVolumeCandidate,
    tier: HomeFsTier,
) {
    let mut ntfs_unchecked = false;
    let reason = read_only_reason_str(c, &mut ntfs_unchecked);
    if dst.vol != c.vol {
        dst.vol.clear();
        dst.vol.push_str(&c.vol);
    }
    dst.fs = c.fs;
    dst.mib = c.mib;
    dst.tier = tier;
    dst.writable = reason.is_none();
    dst.ntfs_unchecked = ntfs_unchecked;
    if dst.read_only_reason.as_deref() != reason {
        assign_opt_str(&mut dst.read_only_reason, reason);
    }
}

fn copy_ranked_in_place(dst: &mut Option<RankedHomeVolume>, src: Option<&RankedHomeVolume>) {
    match (dst, src) {
        (Some(d), Some(s)) => {
            if d.vol != s.vol {
                d.vol.clear();
                d.vol.push_str(&s.vol);
            }
            d.fs = s.fs;
            d.mib = s.mib;
            d.tier = s.tier;
            d.writable = s.writable;
            d.ntfs_unchecked = s.ntfs_unchecked;
            if d.read_only_reason.as_deref() != s.read_only_reason.as_deref() {
                assign_opt_str(&mut d.read_only_reason, s.read_only_reason.as_deref());
            }
        }
        (dst @ None, Some(s)) => *dst = Some(s.clone()),
        (dst, None) => *dst = None,
    }
}

/// Evaluates and ranks home-capable volumes ext4-first in place inside `out`, reusing existing
/// allocations across repeated probes.
pub fn plan_home_volumes_into(
    candidates: &[HomeVolumeCandidate],
    min_mib: u64,
    out: &mut HomeVolumePlan,
) {
    plan_with_filter_into(candidates, min_mib, min_mib > 0, false, out);
}

/// Ranks home-capable volumes ext4-first (`Ext4` > `OtherLinux` > clean `Ntfs`), placing
/// partitions `>= min_mib` first (or filtering `< min_mib` when `enforce_min_mib` is `true`).
pub fn plan_home_volumes(candidates: &[HomeVolumeCandidate], min_mib: u64) -> HomeVolumePlan {
    let mut plan = HomeVolumePlan::default();
    plan_home_volumes_into(candidates, min_mib, &mut plan);
    plan
}

/// UI-oriented plan written in place inside `out`, reusing existing allocations across refreshes.
pub fn plan_ui_home_volumes_into(candidates: &[HomeVolumeCandidate], out: &mut HomeVolumePlan) {
    plan_with_filter_into(candidates, MIN_UI_HOME_VOLUME_MIB, false, true, out);
}

/// UI-oriented plan that hides tiny `/boot` (`ext4 < 2 GiB`) and Windows Recovery (`ntfs < 2 GiB`)
/// partitions whenever a full-sized `>= 2 GiB` partition exists, while still working on small test
/// disks that only have `< 2 GiB` volumes.
pub fn plan_ui_home_volumes(candidates: &[HomeVolumeCandidate]) -> HomeVolumePlan {
    let mut plan = HomeVolumePlan::default();
    plan_ui_home_volumes_into(candidates, &mut plan);
    plan
}

fn plan_with_filter_into(
    candidates: &[HomeVolumeCandidate],
    min_mib: u64,
    enforce_min_mib: bool,
    ui_hide_small_when_large_exists: bool,
    out: &mut HomeVolumePlan,
) {
    let hide_small = ui_hide_small_when_large_exists
        && candidates.iter().any(|c| {
            !c.is_esp
                && !c.legacy_cranvol
                && HomeFsTier::from_fs(c.fs).is_some()
                && c.mib >= MIN_UI_HOME_VOLUME_MIB
        });

    let mut count = 0usize;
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
        if hide_small && c.mib < MIN_UI_HOME_VOLUME_MIB {
            continue;
        }
        if count < out.ranked.len() {
            let mut unchecked = false;
            let has_reason = read_only_reason_str(c, &mut unchecked).is_some();
            let cur = &out.ranked[count];
            if cur.vol != c.vol
                && (cur.read_only_reason.is_some() != has_reason
                    || cur.vol.capacity() < c.vol.len())
            {
                let rest = &out.ranked[count + 1..];
                if let Some(rel) = rest.iter().position(|r| r.vol == c.vol).or_else(|| {
                    rest.iter().position(|r| {
                        r.read_only_reason.is_some() == has_reason
                            && r.vol.capacity() >= c.vol.len()
                    })
                }) {
                    out.ranked.swap(count, count + 1 + rel);
                }
            }
            update_ranked_from_candidate(&mut out.ranked[count], c, tier);
        } else {
            let mut ntfs_unchecked = false;
            let reason = read_only_reason_str(c, &mut ntfs_unchecked).map(String::from);
            out.ranked.push(RankedHomeVolume {
                vol: c.vol.clone(),
                fs: c.fs,
                mib: c.mib,
                tier,
                writable: reason.is_none(),
                ntfs_unchecked,
                read_only_reason: reason,
            });
        }
        count += 1;
    }
    out.ranked.truncate(count);

    let has_full_sized = out.ranked.iter().any(|v| v.mib >= MIN_UI_HOME_VOLUME_MIB);
    let pref_mib = if enforce_min_mib {
        min_mib
    } else if has_full_sized {
        min_mib.max(MIN_UI_HOME_VOLUME_MIB)
    } else {
        0
    };
    out.ranked.sort_by(|a, b| {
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

    let mut has_ext4 = false;
    let mut has_writable_ext4 = false;
    let mut has_ntfs = false;
    let mut has_read_only_ntfs = false;
    let mut pref_idx: Option<usize> = None;
    let mut first_ro_ntfs_idx: Option<usize> = None;
    let mut unchecked_rw_ntfs = false;

    for (idx, v) in out.ranked.iter().enumerate() {
        if v.writable && pref_idx.is_none() {
            pref_idx = Some(idx);
        }
        if v.fs == FsKind::Ext4 && v.mib >= pref_mib {
            has_ext4 = true;
            if v.writable {
                has_writable_ext4 = true;
            }
        } else if v.fs == FsKind::Ntfs {
            has_ntfs = true;
            if !v.writable {
                has_read_only_ntfs = true;
                if first_ro_ntfs_idx.is_none() {
                    first_ro_ntfs_idx = Some(idx);
                }
            } else if v.ntfs_unchecked {
                unchecked_rw_ntfs = true;
            }
        }
    }

    out.has_ext4 = has_ext4;
    out.has_writable_ext4 = has_writable_ext4;
    out.has_ntfs = has_ntfs;
    out.has_read_only_ntfs = has_read_only_ntfs;

    copy_ranked_in_place(&mut out.preferred, pref_idx.map(|i| &out.ranked[i]));

    if out.has_read_only_ntfs {
        let msg = first_ro_ntfs_idx.and_then(|i| out.ranked[i].read_only_reason.as_deref());
        if out.ntfs_notice.as_deref() != msg {
            assign_opt_str(&mut out.ntfs_notice, msg);
        }
    } else if out.has_ntfs {
        let msg = Some(if unchecked_rw_ntfs {
            NTFS_UNCHECKED_EXPLANATION
        } else {
            NTFS_HOME_EXPLANATION
        });
        if out.ntfs_notice.as_deref() != msg {
            assign_opt_str(&mut out.ntfs_notice, msg);
        }
    } else {
        out.ntfs_notice = None;
    }

    if !out.has_writable_ext4 {
        let mut fb = out.fallback_notice.take().unwrap_or_default();
        fb.clear();
        if let Some(ref p) = out.preferred {
            if p.fs == FsKind::Ntfs {
                if p.ntfs_unchecked {
                    let _ = write!(
                        fb,
                        "No writable ext4 disk was found; using Windows NTFS ({}) as fallback. {NTFS_UNCHECKED_EXPLANATION}",
                        p.vol
                    );
                } else {
                    fb.push_str(NO_EXT4_FALLBACK_NOTICE);
                }
            } else {
                let _ = write!(
                    fb,
                    "No writable ext4 disk was found; using {} ({}) for saved homes.",
                    p.vol,
                    p.fs.label()
                );
            }
        } else {
            out.unavailable_reason_into(&mut fb);
        }
        out.fallback_notice = Some(fb);
    } else {
        out.fallback_notice = None;
    }
}
