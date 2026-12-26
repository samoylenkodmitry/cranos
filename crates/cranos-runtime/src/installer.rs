#![forbid(unsafe_code)]
//! App Installer readiness checks, progress stage parsing, and job-scoped install lifecycle.
//!
//! Pure-Rust state shared by the bare-metal kernel and host integration tests so builder
//! capability checks, serial progress parsing, and cancel-vs-publish races are verified
//! deterministically without touching hardware or running a full guest VM.

use alloc::string::String;
use core::fmt;

/// Where the package builder image (`pkgbuilder.img`) was found on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuilderPresence {
    /// The look at the disk did not end yet.
    Unknown,
    /// Neither `LINUX.CFG` nor any mounted volume contains a readable `pkgbuilder.img`.
    Missing,
    /// `LINUX.CFG` lists a `pkgbuilder` container, but its disk image could not be opened.
    CatalogMissingDisk,
    /// A readable `pkgbuilder.img` is available (via `LINUX.CFG` or auto-discovered on disk).
    Ready,
}

/// Cached probe of the host package builder's disk and capability markers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuilderCapabilities {
    /// Whether a readable `pkgbuilder.img` is present.
    pub presence: BuilderPresence,
    /// `true` when `pkgbuilder.img` was found on disk even though `LINUX.CFG` has no row for it.
    pub auto_discovered: bool,
    /// Builder includes `/cran-install-names-v1` (custom image/program names).
    pub supports_names: bool,
    /// Builder includes `/cran-install-list-v1` (adding packages to existing containers).
    pub supports_list: bool,
    /// Builder includes `/cran-install-aur-v1` (building AUR packages).
    pub supports_aur: bool,
    /// Builder includes `/venus` (Venus Vulkan driver for GPU containers).
    pub supports_venus: bool,
    /// `storage-service` micro-VM is currently running and ready.
    pub storage_ready: bool,
    /// Active `storage-service` enforces guest folder containment (`guest-base-v1`).
    pub guests_stay_in_folder: bool,
    /// Human-readable disk path when present or referenced by a stale `LINUX.CFG` row.
    pub disk_path: Option<String>,
}

impl Default for BuilderCapabilities {
    fn default() -> Self {
        Self {
            presence: BuilderPresence::Missing,
            auto_discovered: false,
            supports_names: false,
            supports_list: false,
            supports_aur: false,
            supports_venus: false,
            storage_ready: false,
            guests_stay_in_folder: false,
            disk_path: None,
        }
    }
}

/// Formats an internal disk path (stripping `vol0:`) for user-facing messages.
pub fn display_disk_path(path: Option<&str>) -> &str {
    match path {
        Some(p) => p.strip_prefix("vol0:").unwrap_or(p),
        None => "pkgbuilder.img",
    }
}

impl BuilderCapabilities {
    /// Returns `true` when a readable `pkgbuilder.img` disk is available.
    pub const fn is_ready(&self) -> bool {
        matches!(self.presence, BuilderPresence::Ready)
    }

    /// Static readiness notice without heap allocation, or `None` when [`BuilderPresence::Ready`].
    pub const fn readiness_notice_static(&self) -> Option<&'static str> {
        let text = match self.presence {
            BuilderPresence::Unknown => "App Installer looks for its file on the disks.",
            BuilderPresence::Missing => {
                "App Installer needs one more file before it can install programs."
            }
            BuilderPresence::CatalogMissingDisk => {
                "The file of App Installer is no longer on the disk."
            }
            BuilderPresence::Ready => return None,
        };
        Some(text)
    }

    /// Says why the page cannot install, in words of a person. [`Self::file_note`] names the file.
    pub fn readiness_notice(&self) -> Option<String> {
        self.readiness_notice_static().map(String::from)
    }

    /// Writes the file hint note directly into `out` with zero extra allocations.
    pub fn write_file_note(&self, out: &mut impl fmt::Write) -> fmt::Result {
        match self.presence {
            BuilderPresence::CatalogMissingDisk => {
                out.write_str("LINUX.CFG names ")?;
                out.write_str(display_disk_path(self.disk_path.as_deref()))?;
                out.write_str(". This file is missing.")?;
            }
            _ => out.write_str(
                "The file is pkgbuilder.img. Its place is the folder /cranos of an ext4 volume.",
            )?,
        }
        out.write_str(
            " scripts/linux_app/build_pkgbuilder.py in the source of CranOS builds it on a computer with Arch Linux. docs/linux-window.md has the steps.",
        )
    }

    /// Writes the file hint note into a reusable `String` buffer (0 allocs when capacity fits).
    pub fn file_note_into(&self, out: &mut String) {
        out.clear();
        let _ = self.write_file_note(out);
    }

    /// The file that the installer needs, for the place behind "Details".
    pub fn file_note(&self) -> String {
        let mut out = String::with_capacity(256);
        let _ = self.write_file_note(&mut out);
        out
    }

    /// Constant zero-allocation blocking reason check returning a static explanation slice.
    pub const fn block_reason_static(
        &self,
        is_aur: bool,
        target_in_use: bool,
        target_has_aur: bool,
        non_pkg_image_name: bool,
    ) -> Option<&'static str> {
        match self.presence {
            BuilderPresence::Unknown
            | BuilderPresence::Missing
            | BuilderPresence::CatalogMissingDisk => {
                return self.readiness_notice_static();
            }
            BuilderPresence::Ready => {}
        }

        let needs_aur = is_aur || target_has_aur;
        if needs_aur && self.storage_ready && !self.guests_stay_in_folder {
            return Some(
                "The storage service is too old for programs from the AUR. It needs a newer STORAGE.CPO.",
            );
        }
        if target_in_use && !self.supports_list {
            return Some(
                "App Installer cannot add a program to a container yet. It needs a newer pkgbuilder.img.",
            );
        }
        if non_pkg_image_name && !self.supports_names {
            return Some(
                "App Installer cannot use this container yet. It needs a newer pkgbuilder.img.",
            );
        }
        if needs_aur && !self.supports_aur {
            if is_aur {
                return Some(
                    "App Installer cannot install programs from the AUR yet. It needs a newer pkgbuilder.img.",
                );
            }
            return Some(
                "This container has programs from the AUR. App Installer needs a newer pkgbuilder.img before it can add to it.",
            );
        }
        None
    }

    /// Returns a plain-language blocking reason if the selected install cannot run with the
    /// currently probed builder and storage capabilities, or `None` when Install may proceed.
    pub fn block_reason(
        &self,
        is_aur: bool,
        target_in_use: bool,
        target_has_aur: bool,
        non_pkg_image_name: bool,
    ) -> Option<String> {
        self.block_reason_static(is_aur, target_in_use, target_has_aur, non_pkg_image_name)
            .map(String::from)
    }
}

/// Returns `true` if a `/cran-packages-v1` package list contains any package built from the AUR.
pub fn package_list_has_aur(package_list: &str) -> bool {
    package_list
        .lines()
        .any(|line| line.split_whitespace().nth(1) == Some("aur"))
}

/// Real execution stage of an active package install.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum InstallStage {
    /// Builder VM is booting and launching `pkgbuilder.sh`.
    Starting = 0,
    /// Planning package list and preparing the Arch keyring.
    Preparing = 1,
    /// Downloading and installing official Arch packages via pacman.
    Downloading = 2,
    /// Building AUR packages via makepkg.
    BuildingAur = 3,
    /// Packaging the new container ext4 image via `arch_pkg.py`.
    Packaging = 4,
    /// Writing and syncing the finished `.img` into the staging folder.
    Saving = 5,
    /// Kernel has claimed the finished receipt and is moving the image + updating `LINUX.CFG`.
    Publishing = 6,
    /// Cancel has been requested; waiting for the builder guest to stop before releasing locks.
    Cancelling = 7,
    /// The install needs files that only the storage service can read. The service starts first.
    StartingStorage = 8,
}

impl InstallStage {
    /// Decodes a raw `u8` stage value from atomic storage.
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Starting),
            1 => Some(Self::Preparing),
            2 => Some(Self::Downloading),
            3 => Some(Self::BuildingAur),
            4 => Some(Self::Packaging),
            5 => Some(Self::Saving),
            6 => Some(Self::Publishing),
            7 => Some(Self::Cancelling),
            8 => Some(Self::StartingStorage),
            _ => None,
        }
    }

    /// Machine-readable identifier exposed in `/apps/install/status`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Starting => "starting",
            Self::Preparing => "preparing",
            Self::Downloading => "downloading",
            Self::BuildingAur => "building_aur",
            Self::Packaging => "packaging",
            Self::Saving => "saving",
            Self::Publishing => "publishing",
            Self::Cancelling => "cancelling",
            Self::StartingStorage => "starting_storage",
        }
    }

    /// Plain-language stage label shown in the App Installer UI.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Starting => "Starting package builder",
            Self::Preparing => "Preparing package list",
            Self::Downloading => "Downloading Arch packages",
            Self::BuildingAur => "Building AUR packages",
            Self::Packaging => "Packaging container image",
            Self::Saving => "Saving image to disk",
            Self::Publishing => "Finishing install",
            Self::Cancelling => "Cancelling install",
            Self::StartingStorage => "Starting the storage service",
        }
    }

    /// Returns `true` when Cancel is allowed in this stage (disabled once publication starts).
    pub const fn can_cancel(self) -> bool {
        !matches!(self, Self::Publishing | Self::Cancelling)
    }

    /// Writes the formatted stage description directly into `out` without intermediate allocations.
    pub fn write_describe(
        self,
        package: &str,
        item_count: u16,
        elapsed_secs: u64,
        out: &mut impl fmt::Write,
    ) -> fmt::Result {
        match (self, item_count) {
            (Self::Downloading, n) if n > 0 => {
                out.write_str("Installing '")?;
                out.write_str(package)?;
                out.write_str("': downloading ")?;
                write_u64_dec(out, u64::from(n))?;
                out.write_str(" Arch package(s) (")?;
            }
            (Self::BuildingAur, n) if n > 0 => {
                out.write_str("Installing '")?;
                out.write_str(package)?;
                out.write_str("': building ")?;
                write_u64_dec(out, u64::from(n))?;
                out.write_str(" AUR package(s) (")?;
            }
            (Self::Cancelling, _) => {
                out.write_str("Cancelling install of '")?;
                out.write_str(package)?;
                out.write_str("' (")?;
            }
            (Self::Publishing, _) => {
                out.write_str("Finishing install of '")?;
                out.write_str(package)?;
                out.write_str("' (")?;
            }
            _ => {
                out.write_str("Installing '")?;
                out.write_str(package)?;
                out.write_str("': ")?;
                out.write_str(self.label())?;
                out.write_str(" (")?;
            }
        }
        write_elapsed(elapsed_secs, out)?;
        out.write_str(")")
    }

    /// Formats the stage label into a reusable `String` buffer (0 allocs when capacity fits).
    pub fn describe_into(
        self,
        package: &str,
        item_count: u16,
        elapsed_secs: u64,
        out: &mut String,
    ) {
        out.clear();
        let _ = self.write_describe(package, item_count, elapsed_secs, out);
    }

    /// Formats the stage label together with an optional real item count and elapsed time.
    pub fn describe(self, package: &str, item_count: u16, elapsed_secs: u64) -> String {
        let mut out = String::with_capacity(64 + package.len());
        let _ = self.write_describe(package, item_count, elapsed_secs, &mut out);
        out
    }
}

fn write_u64_dec(out: &mut impl fmt::Write, mut val: u64) -> fmt::Result {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (val % 10) as u8;
        val /= 10;
        if val == 0 {
            break;
        }
    }
    let s = core::str::from_utf8(&buf[pos..]).unwrap_or("0");
    out.write_str(s)
}

/// Writes formatted elapsed duration directly into `out` without heap allocation.
pub fn write_elapsed(elapsed_secs: u64, out: &mut impl fmt::Write) -> fmt::Result {
    if elapsed_secs < 60 {
        write_u64_dec(out, elapsed_secs)?;
        out.write_str("s")
    } else {
        write_u64_dec(out, elapsed_secs / 60)?;
        out.write_str("m ")?;
        let rem = (elapsed_secs % 60) as u8;
        let pair = [b'0' + rem / 10, b'0' + rem % 10];
        let s = core::str::from_utf8(&pair).unwrap_or("00");
        out.write_str(s)?;
        out.write_str("s")
    }
}

/// Formats an elapsed duration into a reusable `String` buffer (0 allocs when capacity fits).
pub fn format_elapsed_into(elapsed_secs: u64, out: &mut String) {
    out.clear();
    let _ = write_elapsed(elapsed_secs, out);
}

/// Formats an elapsed duration in seconds without fabricating percentages.
pub fn format_elapsed(elapsed_secs: u64) -> String {
    let mut out = String::with_capacity(12);
    let _ = write_elapsed(elapsed_secs, &mut out);
    out
}

/// Packs `(stage, count)` into a single `u32` for lock-free AP-to-BSP progress reporting.
pub const fn pack_progress(stage: InstallStage, item_count: u16) -> u32 {
    ((stage as u32) << 16) | (item_count as u32)
}

/// Unpacks a `u32` produced by [`pack_progress`].
pub const fn unpack_progress(raw: u32) -> (InstallStage, u16) {
    let stage = match InstallStage::from_u8((raw >> 16) as u8) {
        Some(s) => s,
        None => InstallStage::Starting,
    };
    (stage, (raw & 0xFFFF) as u16)
}

/// Parses a single builder COM1 line (`[pkgbuilder] ...`) into a trusted [`InstallStage`] and
/// optional item count, with zero heap allocation and no untrusted free-form UI text.
pub fn parse_builder_progress_line(line: &[u8]) -> Option<(InstallStage, u16)> {
    let trimmed = trim_ascii_bytes(line);
    let body = trimmed.strip_prefix(b"[pkgbuilder] ")?;
    if body.starts_with(b"starting ") {
        Some((InstallStage::Preparing, 0))
    } else if let Some(rest) = body.strip_prefix(b"downloading ") {
        Some((InstallStage::Downloading, parse_leading_u16(rest)))
    } else if let Some(rest) = body.strip_prefix(b"building ") {
        Some((InstallStage::BuildingAur, parse_leading_u16(rest)))
    } else if body.starts_with(b"packaging ") {
        Some((InstallStage::Packaging, 0))
    } else if body.starts_with(b"writing ") || body.starts_with(b"installed ") {
        Some((InstallStage::Saving, 0))
    } else {
        None
    }
}

fn trim_ascii_bytes(mut s: &[u8]) -> &[u8] {
    while let Some((&b, rest)) = s.split_first() {
        if b.is_ascii_whitespace() {
            s = rest;
        } else {
            break;
        }
    }
    while let Some((&b, rest)) = s.split_last() {
        if b.is_ascii_whitespace() {
            s = rest;
        } else {
            break;
        }
    }
    s
}

fn parse_leading_u16(bytes: &[u8]) -> u16 {
    let mut val: u32 = 0;
    let mut seen = false;
    for &b in bytes {
        if b.is_ascii_digit() {
            seen = true;
            val = val.saturating_mul(10).saturating_add((b - b'0') as u32);
            if val > u16::MAX as u32 {
                return u16::MAX;
            }
        } else {
            break;
        }
    }
    if seen { val as u16 } else { 0 }
}

/// Zero-allocation constant decimal `u64` job ID parser rejecting empty, zero, and overflowing values.
pub const fn parse_job_id_bytes(raw: &[u8]) -> Result<u64, &'static str> {
    if raw.is_empty() {
        return Err("Invalid job_id: expected non-zero decimal u64.");
    }
    let mut i = 0;
    let mut val = 0u64;
    while i < raw.len() {
        let b = raw[i];
        if !b.is_ascii_digit() {
            return Err("Invalid job_id: expected non-zero decimal u64.");
        }
        let digit = (b - b'0') as u64;
        let Some(mul) = val.checked_mul(10) else {
            return Err("Invalid job_id: u64 overflow.");
        };
        let Some(next) = mul.checked_add(digit) else {
            return Err("Invalid job_id: u64 overflow.");
        };
        val = next;
        i += 1;
    }
    if val == 0 {
        return Err("Invalid job_id: must be non-zero.");
    }
    Ok(val)
}

/// Validates a decimal string (e.g. from a JSON client avoiding 2^53 float rounding) as a
/// non-zero `u64` install job ID.
pub fn parse_job_id_str(raw: &str) -> Result<u64, String> {
    parse_job_id_bytes(raw.as_bytes()).map_err(String::from)
}

/// Active install job managed by [`InstallLifecycle`].
#[derive(Clone, Debug)]
pub struct ActiveInstallJob<T> {
    pub job_id: u64,
    pub package: String,
    pub started_ns: u64,
    pub stage: InstallStage,
    pub item_count: u16,
    pub payload: T,
}

/// Result of requesting cancellation of an active install job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CancelDecision<T> {
    /// Transitioned to [`InstallStage::Cancelling`]; caller must stop the builder guest and keep
    /// the image lock alive until the builder exits and cleanup runs.
    StopBuilder {
        job_id: u64,
        package: String,
        payload: T,
    },
    /// Cancellation for this job is already in progress.
    AlreadyCancelling { job_id: u64, package: String },
}

/// Action the host must take when polling the active install job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExitDecision<T> {
    /// No active install, or the builder is still running.
    Wait,
    /// Cancel won before publication (via Cancel request or builder guest abort). Caller MUST
    /// skip `finish_install` even if a successful receipt exists, clean up the staging folder,
    /// and then call [`InstallLifecycle::finish_cleanup`] to release the image lock.
    CleanUpCancelled {
        job_id: u64,
        package: String,
        payload: T,
    },
    /// Builder exited cleanly without cancellation; lifecycle is now in [`InstallStage::Publishing`]
    /// (Cancel is disabled/rejected). Caller publishes the receipt, cleans up the staging folder,
    /// and then calls [`InstallLifecycle::finish_cleanup`].
    Publish { job_id: u64, payload: T },
}

/// Zero-clone borrowed cancel decision emitted by [`InstallLifecycle::request_cancel_ref`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CancelDecisionRef<'a, T> {
    /// Transitioned to [`InstallStage::Cancelling`]; caller must stop the builder guest.
    StopBuilder {
        job_id: u64,
        package: &'a str,
        payload: &'a T,
    },
    /// Cancellation for this job is already in progress.
    AlreadyCancelling { job_id: u64, package: &'a str },
}

/// Zero-clone borrowed exit decision emitted by [`InstallLifecycle::poll_exit_ref`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExitDecisionRef<'a, T> {
    /// No active install, or the builder is still running.
    Wait,
    /// Cancel won before publication; caller cleans up staging and calls `finish_cleanup`.
    CleanUpCancelled {
        job_id: u64,
        package: &'a str,
        payload: &'a T,
    },
    /// Builder exited cleanly without cancellation; caller publishes receipt and calls `finish_cleanup`.
    Publish { job_id: u64, payload: &'a T },
}

/// Job-scoped install lifecycle enforcing image reservation through cancel cleanup and atomic
/// handoff into [`InstallStage::Publishing`].
#[derive(Debug)]
pub struct InstallLifecycle<T> {
    active: Option<ActiveInstallJob<T>>,
}

impl<T> Default for InstallLifecycle<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> InstallLifecycle<T> {
    /// Creates an idle lifecycle with no active install.
    pub const fn new() -> Self {
        Self { active: None }
    }

    /// Borrows the currently active job (including while `Cancelling` or `Publishing`).
    pub fn active(&self) -> Option<&ActiveInstallJob<T>> {
        self.active.as_ref()
    }

    /// Returns the currently active job ID without cloning payloads.
    pub const fn active_job_id(&self) -> Option<u64> {
        match &self.active {
            Some(cur) => Some(cur.job_id),
            None => None,
        }
    }

    /// Returns the current stage of the active job without cloning payloads.
    pub const fn active_stage(&self) -> Option<InstallStage> {
        match &self.active {
            Some(cur) => Some(cur.stage),
            None => None,
        }
    }

    /// Returns the active package name without cloning payloads.
    pub fn active_package(&self) -> Option<&str> {
        self.active.as_ref().map(|cur| cur.package.as_str())
    }

    /// Returns the current item count for the active job, or `0` when idle.
    pub const fn active_item_count(&self) -> u16 {
        match &self.active {
            Some(cur) => cur.item_count,
            None => 0,
        }
    }

    /// Returns the start timestamp (`started_ns`) of the active job without cloning payloads.
    pub const fn active_started_ns(&self) -> Option<u64> {
        match &self.active {
            Some(cur) => Some(cur.started_ns),
            None => None,
        }
    }

    /// Formats the active job description into `out` after clearing it, returning `false` when idle.
    pub fn describe_active_into(&self, now_ns: u64, out: &mut String) -> bool {
        let Some(cur) = self.active.as_ref() else {
            out.clear();
            return false;
        };
        let elapsed_secs = now_ns.saturating_sub(cur.started_ns) / 1_000_000_000;
        cur.stage
            .describe_into(&cur.package, cur.item_count, elapsed_secs, out);
        true
    }

    /// Starts a new install job unless another install is still running, publishing, or stopping.
    pub fn begin(
        &mut self,
        job_id: u64,
        package: String,
        started_ns: u64,
        payload: T,
    ) -> Result<(), String> {
        if let Some(cur) = &self.active {
            if cur.stage == InstallStage::Cancelling {
                let mut err = String::with_capacity(68 + cur.package.len());
                err.push_str("Previous install of '");
                err.push_str(&cur.package);
                err.push_str("' is still stopping. Try again in a moment.");
                return Err(err);
            }
            let mut err = String::with_capacity(22 + cur.package.len());
            err.push_str("Already installing '");
            err.push_str(&cur.package);
            err.push_str("'.");
            return Err(err);
        }
        self.active = Some(ActiveInstallJob {
            job_id,
            package,
            started_ns,
            stage: InstallStage::Starting,
            item_count: 0,
            payload,
        });
        Ok(())
    }

    /// Applies an observed progress stage from the builder guest for `job_id`.
    /// Ignored once the job enters `Publishing` or `Cancelling`, or if `job_id` does not match.
    pub fn update_progress(&mut self, job_id: u64, stage: InstallStage, item_count: u16) {
        let Some(cur) = self.active.as_mut() else {
            return;
        };
        if cur.job_id != job_id || !cur.stage.can_cancel() {
            return;
        }
        if matches!(stage, InstallStage::Publishing | InstallStage::Cancelling) {
            return;
        }
        cur.stage = stage;
        cur.item_count = item_count;
    }

    /// Requests cancellation of the active job identified by `target_job_id` without cloning `package` or `payload`.
    pub fn request_cancel_ref(
        &mut self,
        target_job_id: u64,
    ) -> Result<CancelDecisionRef<'_, T>, &'static str> {
        if target_job_id == 0 {
            return Err("Invalid job_id: must be non-zero.");
        }
        let Some(cur) = self.active.as_mut() else {
            return Err("No package install is running.");
        };
        if cur.job_id != target_job_id {
            return Err("That install is no longer active.");
        }
        match cur.stage {
            InstallStage::Publishing => {
                Err("Install is already finishing and cannot be cancelled.")
            }
            InstallStage::Cancelling => Ok(CancelDecisionRef::AlreadyCancelling {
                job_id: cur.job_id,
                package: &cur.package,
            }),
            _ => {
                cur.stage = InstallStage::Cancelling;
                Ok(CancelDecisionRef::StopBuilder {
                    job_id: cur.job_id,
                    package: &cur.package,
                    payload: &cur.payload,
                })
            }
        }
    }

    /// Requests cancellation of the active job identified by exact `target_job_id`.
    ///
    /// A zero, mismatched, or stale job ID is rejected cleanly without disturbing the active job.
    /// Once the job has entered [`InstallStage::Publishing`], cancellation is rejected.
    /// The active job (and any image lock stored in `T`) remains held until the builder exits
    /// and [`Self::finish_cleanup`] completes.
    pub fn request_cancel(&mut self, target_job_id: u64) -> Result<CancelDecision<T>, String>
    where
        T: Clone,
    {
        match self.request_cancel_ref(target_job_id) {
            Ok(CancelDecisionRef::AlreadyCancelling { job_id, package }) => {
                Ok(CancelDecision::AlreadyCancelling {
                    job_id,
                    package: String::from(package),
                })
            }
            Ok(CancelDecisionRef::StopBuilder {
                job_id,
                package,
                payload,
            }) => Ok(CancelDecision::StopBuilder {
                job_id,
                package: String::from(package),
                payload: payload.clone(),
            }),
            Err(msg) => Err(String::from(msg)),
        }
    }

    /// Polls whether the active builder guest has exited without cloning `package` or `payload`.
    pub fn poll_exit_ref(
        &mut self,
        builder_running: bool,
        builder_aborted: bool,
    ) -> ExitDecisionRef<'_, T> {
        let Some(cur) = self.active.as_mut() else {
            return ExitDecisionRef::Wait;
        };
        if builder_running || cur.stage == InstallStage::Publishing {
            return ExitDecisionRef::Wait;
        }
        if cur.stage == InstallStage::Cancelling || builder_aborted {
            cur.stage = InstallStage::Cancelling;
            return ExitDecisionRef::CleanUpCancelled {
                job_id: cur.job_id,
                package: &cur.package,
                payload: &cur.payload,
            };
        }
        cur.stage = InstallStage::Publishing;
        ExitDecisionRef::Publish {
            job_id: cur.job_id,
            payload: &cur.payload,
        }
    }

    /// Polls whether the active builder guest has exited and decides whether to publish or discard.
    ///
    /// - While `builder_running` is `true`, always returns [`ExitDecision::Wait`] (keeping the
    ///   image reserved even while `Cancelling`).
    /// - Once `builder_running` is `false`:
    ///   - If the job was cancelled (`Cancelling`) or the builder was aborted externally
    ///     (`builder_aborted`), transitions/stays in `Cancelling` and returns
    ///     [`ExitDecision::CleanUpCancelled`] so the host skips publication completely.
    ///   - Otherwise transitions atomically to [`InstallStage::Publishing`] and returns
    ///     [`ExitDecision::Publish`].
    pub fn poll_exit(&mut self, builder_running: bool, builder_aborted: bool) -> ExitDecision<T>
    where
        T: Clone,
    {
        match self.poll_exit_ref(builder_running, builder_aborted) {
            ExitDecisionRef::Wait => ExitDecision::Wait,
            ExitDecisionRef::CleanUpCancelled {
                job_id,
                package,
                payload,
            } => ExitDecision::CleanUpCancelled {
                job_id,
                package: String::from(package),
                payload: payload.clone(),
            },
            ExitDecisionRef::Publish { job_id, payload } => ExitDecision::Publish {
                job_id,
                payload: payload.clone(),
            },
        }
    }

    /// Releases the active job (and its image lock in `T`) after publication or cancel cleanup.
    pub fn finish_cleanup(&mut self, job_id: u64) -> Option<ActiveInstallJob<T>> {
        if self.active.as_ref().is_some_and(|cur| cur.job_id == job_id) {
            self.active.take()
        } else {
            None
        }
    }
}

/// An install that waits for the storage service. The person presses the button once.
#[derive(Debug)]
pub struct StorageWait<T> {
    pub job_id: u64,
    pub package: String,
    pub started_ns: u64,
    pub payload: T,
}

/// The next step of a [`StorageWait`].
#[derive(Debug, PartialEq, Eq)]
pub enum StorageWaitStep<T> {
    Wait,
    /// The service is ready, so the install can start.
    Install(T),
    /// The text tells the person why the install did not start.
    Failed(String),
}

impl<T> StorageWait<T> {
    /// The service needs a few seconds. A disk with many errors can need more.
    pub const LIMIT_NS: u64 = 60_000_000_000;

    /// Looks at the service. Every answer except [`StorageWaitStep::Wait`] empties the slot.
    pub fn step(
        slot: &mut Option<Self>,
        ready: bool,
        running: bool,
        now_ns: u64,
    ) -> StorageWaitStep<T> {
        let Some(wait) = slot.as_ref() else {
            return StorageWaitStep::Wait;
        };
        let late = now_ns.saturating_sub(wait.started_ns) >= Self::LIMIT_NS;
        if !ready && running && !late {
            return StorageWaitStep::Wait;
        }
        let Some(wait) = slot.take() else {
            return StorageWaitStep::Wait;
        };
        match (ready, running) {
            (true, _) => StorageWaitStep::Install(wait.payload),
            (false, false) => {
                let mut msg = String::with_capacity(50 + wait.package.len());
                msg.push_str("Cannot install '");
                msg.push_str(&wait.package);
                msg.push_str("': the storage service did not start.");
                StorageWaitStep::Failed(msg)
            }
            (false, true) => {
                let mut msg = String::with_capacity(64 + wait.package.len());
                msg.push_str("Cannot install '");
                msg.push_str(&wait.package);
                msg.push_str("': the storage service is not ready after ");
                crate::openai_sse::push_u64_dec(&mut msg, Self::LIMIT_NS / 1_000_000_000);
                msg.push_str(" s.");
                StorageWaitStep::Failed(msg)
            }
        }
    }

    /// Ends the wait with the number `job_id`. Returns the name of its package.
    pub fn cancel(slot: &mut Option<Self>, job_id: u64) -> Option<String> {
        slot.take_if(|wait| wait.job_id == job_id)
            .map(|wait| wait.package)
    }
}

/// The container of the next install. A new container is the default, so a package joins a container
/// only after a choice of the person for this package.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TargetChoice {
    container: Option<String>,
    asks: bool,
}

impl TargetChoice {
    pub const fn new() -> Self {
        Self {
            container: None,
            asks: false,
        }
    }

    /// The identifier of a container, or nothing for a new one.
    pub fn container(&self) -> Option<&str> {
        self.container.as_deref()
    }

    /// True while the page shows the question about a package from the AUR.
    pub fn asks(&self) -> bool {
        self.asks
    }

    pub fn choose(&mut self, container: Option<String>) {
        *self = Self {
            container,
            asks: false,
        };
    }

    /// Selects a target container from `&str` while reusing existing `String` buffer capacity.
    pub fn choose_str(&mut self, container: Option<&str>) {
        self.asks = false;
        match container {
            Some(c) => {
                if let Some(existing) = self.container.as_mut() {
                    existing.clear();
                    existing.push_str(c);
                } else {
                    self.container = Some(String::from(c));
                }
            }
            None => self.container = None,
        }
    }

    /// The person or a search selected another package. A package from the AUR runs the code of its
    /// author, so it starts again with a new container.
    pub fn package_selected(&mut self, aur: bool) {
        self.asks = false;
        if aur {
            self.container = None;
        }
    }

    /// An install ended with a success, a failure or a cancel.
    pub fn install_ended(&mut self) {
        *self = Self::new();
    }

    /// A click on the install button. Returns true when the install can start. A package from the AUR
    /// needs a second click for a container that exists. `confirmed`: the click was on the button of
    /// the question. A fast second click on the first button confirms nothing.
    pub fn install_pressed(&mut self, aur: bool, confirmed: bool) -> bool {
        let starts = !aur || self.container.is_none() || (confirmed && self.asks);
        self.asks = !starts;
        starts
    }
}

/// Writes the AUR confirmation question directly into `out` with zero intermediate heap allocations.
pub fn write_aur_question(
    package: &str,
    programs: &[&str],
    container: &str,
    out: &mut impl fmt::Write,
) -> fmt::Result {
    const SHOWN: usize = 3;
    out.write_str(package)?;
    out.write_str(" from the AUR can change ")?;
    if programs.is_empty() {
        out.write_str("every program in this container")?;
    } else if programs.len() == 1 {
        out.write_str(programs[0])?;
    } else if programs.len() <= SHOWN {
        let last = programs.len() - 1;
        for (idx, name) in programs[..last].iter().enumerate() {
            if idx > 0 {
                out.write_str(", ")?;
            }
            out.write_str(name)?;
        }
        out.write_str(" and ")?;
        out.write_str(programs[last])?;
    } else {
        for (idx, name) in programs[..SHOWN].iter().enumerate() {
            if idx > 0 {
                out.write_str(", ")?;
            }
            out.write_str(name)?;
        }
        out.write_str(" and ")?;
        write_u64_dec(out, (programs.len() - SHOWN) as u64)?;
        out.write_str(" more")?;
    }
    out.write_str(". Install into ")?;
    out.write_str(container)?;
    out.write_str("?")
}

/// Formats the AUR confirmation question into a reusable `String` buffer (0 allocs when capacity fits).
pub fn aur_question_into(package: &str, programs: &[&str], container: &str, out: &mut String) {
    out.clear();
    let _ = write_aur_question(package, programs, container, out);
}

/// The question before a package from the AUR joins a container. `programs`: the programs that use
/// the image of the container.
pub fn aur_question(package: &str, programs: &[&str], container: &str) -> String {
    let mut out = String::with_capacity(80 + package.len() + container.len());
    let _ = write_aur_question(package, programs, container, &mut out);
    out
}
