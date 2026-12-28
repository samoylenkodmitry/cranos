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
pub const NTFS_HOME_EXPLANATION: &str = "A home on Windows NTFS has no Linux crash journal. After a power cut, crash, or Windows Fast Startup, NTFS opens read-only until Windows checks the disk, so a program there will not start. Files can still copy the home to an ext4 disk without Windows; ext4 repairs itself.";

/// Plain-language explanation for a writable NTFS home when a writable ext4 disk is also available.
pub const NTFS_HOME_WITH_EXT4_EXPLANATION: &str = "A home on Windows NTFS has no Linux crash journal. After a power cut, crash, or Windows Fast Startup, NTFS opens read-only until Windows checks the disk, so a program there will not start. Files can still copy it to an ext4 disk without Windows. Choose an ext4 disk above to avoid this.";

/// Plain-language explanation shown before the storage service probes Windows Fast Startup state.
pub const NTFS_UNCHECKED_EXPLANATION: &str = "CranOS checks Windows NTFS disks for Fast Startup or a dirty log when opening storage. A home on NTFS has no Linux crash journal and will not start while Windows sleeps or after a power cut until Windows checks the disk. Files can still copy it to an ext4 disk without Windows.";

/// Plain-language explanation for an unchecked NTFS home when a writable ext4 disk is also available.
pub const NTFS_UNCHECKED_WITH_EXT4_EXPLANATION: &str = "CranOS checks Windows NTFS disks for Fast Startup or a dirty log when opening storage. A home on NTFS has no Linux crash journal and will not start while Windows sleeps or after a power cut until Windows checks the disk. Files can still copy it to an ext4 disk without Windows. Choose an ext4 disk above to avoid this.";

/// Plain-language notice when no writable ext4 disk exists and CranOS falls back to clean NTFS.
pub const NO_EXT4_FALLBACK_NOTICE: &str = "No writable ext4 disk was found; using a clean Windows NTFS disk instead. Homes on NTFS stay writable only when Windows shuts down completely (no Fast Startup) and need Windows for crash recovery after a power cut; Files can still copy them to an ext4 disk.";

/// Plain-language error when neither a writable ext4 disk nor a clean NTFS fallback exists.
pub const NO_WRITABLE_HOME_VOLUME: &str = "No writable ext4 or clean NTFS volume was found for a saved home. Attach a Linux ext4 disk, shut Windows down completely, or use a temporary session.";

/// Severity of a plain-language home volume notice shown in Settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HomeNoticeSeverity {
    /// Informational guidance explaining NTFS behavior or ext4 fallback.
    Info,
    /// Actionable warning when a home volume is read-only or no writable home volume exists.
    Warning,
}

/// Borrowed plain-language notice explaining a home location or volume policy in Settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HomeVolumeNotice<'a> {
    pub severity: HomeNoticeSeverity,
    pub text: &'a str,
}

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

    /// Borrowed structured notice for a configured `+home=dir:<path>` location with zero heap
    /// allocations. Returns `None` for writable non-NTFS homes (such as `ext4`).
    pub fn home_dir_notice(&self, home_dir: &str) -> Option<HomeVolumeNotice<'_>> {
        let vol = volume_of_home_dir_str(home_dir)?;
        if let Some(entry) = self.ranked.iter().find(|v| v.vol.eq_ignore_ascii_case(vol)) {
            if !entry.writable {
                return entry
                    .read_only_reason
                    .as_deref()
                    .map(|text| HomeVolumeNotice {
                        severity: HomeNoticeSeverity::Warning,
                        text,
                    });
            }
            if entry.fs == FsKind::Ntfs {
                let text = match (entry.ntfs_unchecked, self.has_writable_ext4) {
                    (true, true) => NTFS_UNCHECKED_WITH_EXT4_EXPLANATION,
                    (true, false) => NTFS_UNCHECKED_EXPLANATION,
                    (false, true) => NTFS_HOME_WITH_EXT4_EXPLANATION,
                    (false, false) => NTFS_HOME_EXPLANATION,
                };
                return Some(HomeVolumeNotice {
                    severity: HomeNoticeSeverity::Info,
                    text,
                });
            }
            return None;
        }
        if starts_with_ascii_ci(vol, "ntfs") {
            return Some(HomeVolumeNotice {
                severity: HomeNoticeSeverity::Info,
                text: if self.has_writable_ext4 {
                    NTFS_HOME_WITH_EXT4_EXPLANATION
                } else {
                    NTFS_HOME_EXPLANATION
                },
            });
        }
        None
    }

    /// Borrowed plain-language status or explanation for a configured `+home=dir:<path>` location
    /// with zero heap allocations.
    pub fn explain_home_dir_str(&self, home_dir: &str) -> Option<&str> {
        self.home_dir_notice(home_dir).map(|notice| notice.text)
    }

    /// Borrowed notice for the Home section of Container Settings with zero heap allocations.
    ///
    /// Explains the selected home path directly when it is read-only or on NTFS, avoids showing a
    /// read-only NTFS disk error when the container already lives on `ext4`, and still explains
    /// what choosing an NTFS volume means whenever NTFS volumes are present in the picker.
    pub fn settings_notice(&self, home_dir: Option<&str>) -> Option<HomeVolumeNotice<'_>> {
        if let Some(dir) = home_dir {
            if let Some(notice) = self.home_dir_notice(dir) {
                return Some(notice);
            }
            return self.has_ntfs.then_some(HomeVolumeNotice {
                severity: HomeNoticeSeverity::Info,
                text: NTFS_HOME_EXPLANATION,
            });
        }
        if !self.has_writable_ext4
            && let Some(text) = self.fallback_notice.as_deref()
        {
            return Some(HomeVolumeNotice {
                severity: if self.preferred.is_none() {
                    HomeNoticeSeverity::Warning
                } else {
                    HomeNoticeSeverity::Info
                },
                text,
            });
        }
        self.has_ntfs.then_some(HomeVolumeNotice {
            severity: HomeNoticeSeverity::Info,
            text: NTFS_HOME_EXPLANATION,
        })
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
        self.ranked
            .iter()
            .any(|v| v.vol.eq_ignore_ascii_case(vol) && !v.writable)
    }

    /// Returns the filesystem kind for `vol` from the ranked plan (ASCII case-insensitive), or
    /// infers it from canonical CranOS storage-service mount prefixes.
    pub fn fs_of_vol(&self, vol: &str) -> Option<FsKind> {
        if let Some(entry) = self.ranked.iter().find(|v| v.vol.eq_ignore_ascii_case(vol)) {
            return Some(entry.fs);
        }
        if strip_ascii_prefix_ci(vol, "vol").is_some_and(is_ascii_vol_digits) {
            Some(FsKind::Ext4)
        } else if strip_ascii_prefix_ci(vol, "ntfs").is_some_and(is_ascii_vol_digits) {
            Some(FsKind::Ntfs)
        } else if strip_ascii_prefix_ci(vol, "btrfs").is_some_and(is_ascii_vol_digits) {
            Some(FsKind::Btrfs)
        } else if strip_ascii_prefix_ci(vol, "xfs").is_some_and(is_ascii_vol_digits) {
            Some(FsKind::Xfs)
        } else if strip_ascii_prefix_ci(vol, "f2fs").is_some_and(is_ascii_vol_digits) {
            Some(FsKind::F2fs)
        } else {
            None
        }
    }

    /// Returns `true` when `home_dir` resolves to a Windows NTFS volume (ASCII case-insensitive).
    pub fn is_ntfs_home_dir(&self, home_dir: &str) -> bool {
        volume_of_home_dir_str(home_dir)
            .and_then(|vol| self.fs_of_vol(vol))
            .is_some_and(|fs| fs == FsKind::Ntfs)
    }

    /// Returns the picker filesystem tag for `vol`, adding a `recommended` cue on writable `ext4`
    /// volumes whenever non-`ext4` volumes are also present in the plan.
    pub fn picker_fs_tag(&self, vol: &RankedHomeVolume) -> &'static str {
        let has_non_ext4 = self.ranked.iter().any(|r| r.fs != FsKind::Ext4);
        match vol.fs {
            FsKind::Ext4 if vol.writable && has_non_ext4 => "ext4, recommended",
            FsKind::Ext4 => "ext4",
            FsKind::Ntfs => "NTFS",
            other => other.label(),
        }
    }

    /// Writes `"/{vol}/cranos/homes/{program}"` into `out` when a writable `ext4` volume is the
    /// preferred home target and `program` is a valid single path segment (zero heap allocations
    /// once `out` has capacity). Returns `false` and clears `out` otherwise.
    pub fn default_ext4_home_dir_into(&self, program: &str, out: &mut String) -> bool {
        out.clear();
        let Some(pref) = self.preferred.as_ref() else {
            return false;
        };
        if !pref.writable || pref.fs != FsKind::Ext4 || !is_valid_home_program_segment(program) {
            return false;
        }
        out.reserve(15 + pref.vol.len() + program.len());
        out.push('/');
        out.push_str(&pref.vol);
        out.push_str("/cranos/homes/");
        out.push_str(program);
        true
    }

    /// Returns the default `ext4` home directory path `"/{vol}/cranos/homes/{program}"` when a
    /// writable `ext4` volume is preferred, or `None` when no writable `ext4` volume is available.
    pub fn default_ext4_home_dir(&self, program: &str) -> Option<String> {
        let mut out = String::new();
        self.default_ext4_home_dir_into(program, &mut out)
            .then_some(out)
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

fn strip_ascii_prefix_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let bytes = s.as_bytes();
    let pbytes = prefix.as_bytes();
    if bytes.len() >= pbytes.len() && bytes[..pbytes.len()].eq_ignore_ascii_case(pbytes) {
        Some(&s[pbytes.len()..])
    } else {
        None
    }
}

fn starts_with_ascii_ci(s: &str, prefix: &str) -> bool {
    strip_ascii_prefix_ci(s, prefix).is_some()
}

fn is_valid_home_program_segment(program: &str) -> bool {
    !program.is_empty()
        && program != "."
        && program != ".."
        && !program
            .bytes()
            .any(|b| b == b'/' || b == b'\\' || b == b':' || b == 0)
}

fn is_service_mount(mount: &str) -> bool {
    let valid_prefix =
        |prefix: &str| strip_ascii_prefix_ci(mount, prefix).is_some_and(is_ascii_vol_digits);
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
        if let Some(rest) = strip_ascii_prefix_ci(trimmed, "/ntfs/")
            && starts_with_ascii_ci(rest, "ntfs")
        {
            if !push_clean_home_segments(rest, &mut segs) {
                return None;
            }
        } else if trimmed.eq_ignore_ascii_case("/esp")
            || strip_ascii_prefix_ci(trimmed, "/esp/").is_some()
        {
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
            "Windows Fast Startup or sleep was detected on this NTFS disk, so it is open for reading only and a program with its home here will not start. Start Windows and shut it down completely to write here, or copy the home folder in Files to an ext4 disk without Windows."
        }
        WindowsDisk::NotClosed => {
            "Windows left a dirty log on this NTFS disk (not closed cleanly), so it is open for reading only and a program with its home here will not start. Crash recovery needs Windows: start Windows, let it check the disk and shut it down, or copy the home folder in Files to an ext4 disk without Windows."
        }
        WindowsDisk::CutOff => {
            "A power cut or stop left a dirty log on this NTFS disk, so it is open for reading only and a program with its home here will not start. Crash recovery needs Windows: start Windows, let it check the disk and shut it down, or copy the home folder in Files to an ext4 disk without Windows."
        }
        WindowsDisk::Unknown => {
            "CranOS could not verify that Windows closed this NTFS disk cleanly, so it is open for reading only and a program with its home here will not start. Crash recovery needs Windows: start Windows to check the disk and shut it down, or copy the home folder in Files to an ext4 disk without Windows."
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
