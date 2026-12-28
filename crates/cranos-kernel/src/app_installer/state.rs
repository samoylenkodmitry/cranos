use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use cranos_runtime::app_model::ContainerProfile;
use cranos_runtime::home_volume::{HomeVolumePlan, plan_home_volumes};
use cranos_runtime::installer::{
    BuilderCapabilities, InstallLifecycle, InstallStage, StorageWait, TargetChoice, pack_progress,
    parse_builder_progress_line,
};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::is_valid_arch_package_name;
use cranos_runtime::linux_app::{ImageUse, package_image, plan_install};
use cranos_runtime::net_tasks::DesktopSearchState;
use cranos_runtime::ui_apps_drvhost_hotpath::{write_image_path_into, write_images_dir_into};

use crate::net::HttpClient;
use crate::read_later::Look;
use crate::svm_mmio::ImageReplacement;
use crate::sync::SpinMutex;
use crate::{live_window, system_config};

use super::http::Found;

pub(super) const BUILDER_NAMES_MARKER: &str = "cran-install-names-v1";
pub(super) const BUILDER_LIST_MARKER: &str = "cran-install-list-v1";
pub(super) const BUILDER_AUR_MARKER: &str = "cran-install-aur-v1";
pub(super) const PACKAGE_LIST: &str = "cran-packages-v1";
pub(super) const MAX_LEFT_FILES: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackageSource {
    Official,
    Aur,
}

impl PackageSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Official => "official",
            Self::Aur => "aur",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Official => "Arch",
            Self::Aur => "AUR",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "official" | "arch" | "core" | "extra" | "multilib" => Some(Self::Official),
            "aur" => Some(Self::Aur),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageSearchHit {
    pub name: String,
    pub version: String,
    pub repo: String,
    pub source: PackageSource,
    pub description: String,
    pub votes: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstallOptions {
    pub package: String,
    pub source: PackageSource,
    /// `None` creates a new isolated container image; `Some(profile_id)` installs into an
    /// existing user-selected container profile without hardcoding any specific app.
    pub target_container: Option<String>,
    pub web: bool,
    pub gpu: bool,
    pub audio: bool,
    pub persistent_home: bool,
    pub auto_clipboard: bool,
}

impl Default for InstallOptions {
    fn default() -> Self {
        Self {
            package: String::new(),
            source: PackageSource::Official,
            target_container: None,
            web: true,
            gpu: true,
            audio: true,
            persistent_home: true,
            auto_clipboard: false,
        }
    }
}

/// Live progress snapshot of an in-flight (or cancelling / publishing) install.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveInstallSnapshot {
    pub job_id: u64,
    pub package: String,
    pub stage: InstallStage,
    pub item_count: u16,
    pub elapsed_secs: u64,
    pub can_cancel: bool,
    pub description: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstallerSnapshot {
    pub query: String,
    pub searching: bool,
    pub status: String,
    pub error: Option<String>,
    pub results: Vec<PackageSearchHit>,
    pub selected_pkg: Option<String>,
    pub target_container: Option<String>,
    /// The page shows [`target_question`].
    pub asks_target: bool,
    pub web: bool,
    pub gpu: bool,
    pub audio: bool,
    pub persistent_home: bool,
    pub auto_clipboard: bool,
    pub installing: Option<String>,
    pub builder_available: bool,
    pub builder_notice: Option<String>,
    pub builder_caps: BuilderCapabilities,
    pub home_notice: Option<String>,
    pub install_block_reason: Option<String>,
    pub active_install: Option<ActiveInstallSnapshot>,
}

pub(super) type Catalog = Arc<[cranos_runtime::linux_app::Entry]>;

#[derive(Clone, PartialEq, Eq)]
pub(super) struct BuilderProbeKey {
    pub(super) catalog: Catalog,
    pub(super) storage_ready: bool,
    pub(super) guests_stay_in_folder: bool,
    pub(super) probe_epoch: u64,
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct TargetProbeKey {
    pub(super) image: String,
    pub(super) has_explicit_target: bool,
    pub(super) storage_ready: bool,
    pub(super) catalog: Catalog,
    pub(super) probe_epoch: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct TargetProbeResult {
    pub(super) has_aur: bool,
    pub(super) not_installer_built: bool,
    pub(super) missing_target_disk: bool,
}

#[derive(Default)]
pub(super) struct Wanted {
    pub(super) builder: Option<BuilderProbeKey>,
    pub(super) target: Option<TargetProbeKey>,
}

pub(super) struct Probed {
    pub(super) builder: Option<(BuilderProbeKey, BuilderCapabilities)>,
    pub(super) target: Option<(TargetProbeKey, TargetProbeResult)>,
}

pub(super) static LOOK: SpinMutex<Look<Probed>> = SpinMutex::new(Look::new());

pub(super) struct InstallerState {
    pub(super) search: DesktopSearchState<PackageSearchHit, PackageSource>,
    pub(super) target: TargetChoice,
    pub(super) web: bool,
    pub(super) gpu: bool,
    pub(super) audio: bool,
    pub(super) persistent_home: bool,
    pub(super) auto_clipboard: bool,
    pub(super) lifecycle: InstallLifecycle<Arc<ActiveInstall>>,
    pub(super) storage_wait: Option<StorageWait<InstallOptions>>,
    pub(super) reads: Option<Reads>,
    pub(super) status_clients: Vec<(HttpClient, Option<Found>)>,
    pub(super) probe_epoch: u64,
    pub(super) builder_cache: Option<(BuilderProbeKey, BuilderCapabilities)>,
    pub(super) target_cache: Option<(TargetProbeKey, TargetProbeResult)>,
    pub(super) wanted: Wanted,
    pub(super) last_ui_tick: (u64, u8, u16, u64),
}

impl InstallerState {
    pub(super) fn package_selected(&mut self) {
        let aur = matches!(self.search.selected, Some((_, PackageSource::Aur)));
        self.target.package_selected(aur);
    }
}

pub(super) struct Reads {
    pub(super) job_id: u64,
    pub(super) package: String,
    pub(super) started_ns: u64,
    pub(super) client: Option<HttpClient>,
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Plan {
    pub(super) out_vol: String,
    pub(super) home_error: Option<String>,
    pub(super) needs_storage_service: bool,
    pub(super) image: String,
    pub(super) target: Option<ContainerProfile>,
    pub(super) used: ImageUse,
}

impl Plan {
    pub(super) fn new(opts: &InstallOptions) -> Result<Self, String> {
        let target = match opts.target_container.as_deref() {
            Some(wanted) => Some(crate::app_registry::install_target_profile(wanted)?),
            None => None,
        };
        let added = target
            .as_ref()
            .map(|t| t.added_entry("app", "App"))
            .transpose()?;
        let image = target
            .as_ref()
            .map_or_else(|| package_image(&opts.package), |t| t.image.clone());
        let used = plan_install(&live_window::catalog(), &image, added.as_ref())?;
        let home_plan = home_volume_plan();
        let out_vol = home_plan.preferred_vol_or("vol0");
        let needs_storage_service = home_plan
            .preferred
            .as_ref()
            .is_some_and(|v| v.ntfs_unchecked);
        let home_error = home_plan
            .preferred
            .is_none()
            .then(|| home_plan.unavailable_reason());
        Ok(Self {
            out_vol,
            home_error,
            needs_storage_service,
            image,
            target,
            used,
        })
    }

    pub(super) fn in_use(&self) -> bool {
        self.target.is_some() || !self.used.programs.is_empty()
    }
}

pub(super) struct Images {
    pub(super) builder: cranos_runtime::linux_app::Entry,
    pub(super) packages: Option<String>,
    pub(super) aur: bool,
    pub(super) without_gpu: bool,
}

pub(super) struct ReadOutcome {
    pub(super) opts: InstallOptions,
    pub(super) plan: Plan,
    pub(super) images: Result<Images, String>,
}

pub(super) enum Done {
    Read(Box<ReadOutcome>),
    Ended {
        job_id: u64,
        message: String,
        error: Option<String>,
    },
}

pub(super) static WORK: SpinMutex<Look<Done>> = SpinMutex::new(Look::new());
pub(super) static INSTALL_ACTIVE: AtomicBool = AtomicBool::new(false);
pub(super) static INSTALL_POLL_PENDING: AtomicBool = AtomicBool::new(false);

pub(super) struct ActiveInstall {
    pub(super) opts: InstallOptions,
    pub(super) out_vol: String,
    pub(super) image: String,
    pub(super) target: Option<ContainerProfile>,
    pub(super) replaces: ImageReplacement,
    pub(super) without_gpu: bool,
    pub(super) session_id: u64,
}

pub(super) static BUILDER_JOB: AtomicU64 = AtomicU64::new(0);
pub(super) static BUILDER_SESSION: AtomicU64 = AtomicU64::new(0);
pub(super) static BUILDER_PROGRESS: AtomicU32 = AtomicU32::new(0);
pub(super) static BUILDER_ABORTED_JOB: AtomicU64 = AtomicU64::new(0);

/// The builder guest holds this value while it runs.
pub struct BuilderRun {
    job_id: u64,
    exited_naturally: bool,
}

impl BuilderRun {
    pub(super) fn new(job_id: u64) -> Self {
        BUILDER_ABORTED_JOB.store(0, Ordering::Release);
        BUILDER_PROGRESS.store(pack_progress(InstallStage::Starting, 0), Ordering::Release);
        BUILDER_SESSION.store(0, Ordering::Release);
        BUILDER_JOB.store(job_id, Ordering::Release);
        Self {
            job_id,
            exited_naturally: false,
        }
    }

    /// Binds the builder guest's allocated session ID so Cancel and COM1 progress target only this guest.
    pub fn attach_session(&self, session_id: u64) {
        if BUILDER_JOB.load(Ordering::Acquire) == self.job_id {
            BUILDER_SESSION.store(session_id, Ordering::Release);
        }
    }

    /// Records that the builder guest exited on its own rather than being cancelled/dropped early.
    pub fn mark_exited(&mut self) {
        self.exited_naturally = true;
    }
}

impl Drop for BuilderRun {
    fn drop(&mut self) {
        if !self.exited_naturally {
            BUILDER_ABORTED_JOB.store(self.job_id, Ordering::Release);
        }
        let _ = BUILDER_JOB.compare_exchange(self.job_id, 0, Ordering::AcqRel, Ordering::Acquire);
        BUILDER_SESSION.store(0, Ordering::Release);
    }
}

/// Returns the active builder `job_id` when `session_id` belongs to the package builder guest.
pub fn builder_job_for_session(session_id: u64) -> u64 {
    if session_id == 0 {
        return 0;
    }
    let job = BUILDER_JOB.load(Ordering::Acquire);
    if job != 0 && BUILDER_SESSION.load(Ordering::Acquire) == session_id {
        job
    } else {
        0
    }
}

/// Lock-free, allocation-free COM1 progress hook called on newlines from the builder guest only.
pub fn observe_builder_serial_line(job_id: u64, line: &[u8]) {
    if job_id == 0 || BUILDER_JOB.load(Ordering::Acquire) != job_id {
        return;
    }
    if let Some((stage, count)) = parse_builder_progress_line(line) {
        BUILDER_PROGRESS.store(pack_progress(stage, count), Ordering::Release);
    }
}

pub(super) static STATE: SpinMutex<InstallerState> = SpinMutex::new(InstallerState {
    search: DesktopSearchState::new(),
    target: TargetChoice::new(),
    web: true,
    gpu: true,
    audio: true,
    persistent_home: true,
    auto_clipboard: false,
    lifecycle: InstallLifecycle::new(),
    storage_wait: None,
    reads: None,
    status_clients: Vec::new(),
    probe_epoch: 1,
    builder_cache: None,
    target_cache: None,
    wanted: Wanted {
        builder: None,
        target: None,
    },
    last_ui_tick: (0, 0, 0, 0),
});

pub(super) struct FeaturedSpec {
    pub(super) name: &'static str,
    pub(super) version: &'static str,
    pub(super) repo: &'static str,
    pub(super) source: PackageSource,
    pub(super) description: &'static str,
    pub(super) votes: u32,
}

pub(super) const FEATURED_SPECS: [FeaturedSpec; 8] = [
    FeaturedSpec {
        name: "keepassxc",
        version: "extra",
        repo: "extra",
        source: PackageSource::Official,
        description: "Cross-platform password manager (supports Chrome KeePassXC-Browser plugin in shared container)",
        votes: 0,
    },
    FeaturedSpec {
        name: "keepassxc-git",
        version: "aur",
        repo: "aur",
        source: PackageSource::Aur,
        description: "KeePassXC password manager built from AUR git",
        votes: 120,
    },
    FeaturedSpec {
        name: "firefox",
        version: "extra",
        repo: "extra",
        source: PackageSource::Official,
        description: "Fast, private web browser with GPU acceleration",
        votes: 0,
    },
    FeaturedSpec {
        name: "vlc",
        version: "extra",
        repo: "extra",
        source: PackageSource::Official,
        description: "Multi-format video and audio player",
        votes: 0,
    },
    FeaturedSpec {
        name: "gimp",
        version: "extra",
        repo: "extra",
        source: PackageSource::Official,
        description: "GNU Image Manipulation Program",
        votes: 0,
    },
    FeaturedSpec {
        name: "obsidian",
        version: "extra",
        repo: "extra",
        source: PackageSource::Official,
        description: "Markdown knowledge base and notes",
        votes: 0,
    },
    FeaturedSpec {
        name: "libreoffice-fresh",
        version: "extra",
        repo: "extra",
        source: PackageSource::Official,
        description: "Full office productivity suite",
        votes: 0,
    },
    FeaturedSpec {
        name: "telegram-desktop",
        version: "extra",
        repo: "extra",
        source: PackageSource::Official,
        description: "Official Telegram messaging app",
        votes: 0,
    },
];

pub(super) fn featured_packages() -> Vec<PackageSearchHit> {
    let mut out = Vec::with_capacity(FEATURED_SPECS.len());
    for spec in &FEATURED_SPECS {
        out.push(PackageSearchHit {
            name: String::from(spec.name),
            version: String::from(spec.version),
            repo: String::from(spec.repo),
            source: spec.source,
            description: String::from(spec.description),
            votes: spec.votes,
        });
    }
    out
}

pub(super) fn valid_package_name(name: &str) -> bool {
    is_valid_arch_package_name(name)
}

pub(super) fn sync_install_flags(st: &InstallerState) {
    let active = st.lifecycle.active().is_some() || st.storage_wait.is_some() || st.reads.is_some();
    INSTALL_ACTIVE.store(active, Ordering::Release);
    if active || st.last_ui_tick != (0, 0, 0, 0) {
        INSTALL_POLL_PENDING.store(true, Ordering::Release);
    }
}

/// Cheap enough for each pass of the desktop. [`snapshot`] looks for the image of the package builder.
pub fn is_installing() -> bool {
    INSTALL_ACTIVE.load(Ordering::Acquire)
}

pub(super) fn home_volume_plan() -> HomeVolumePlan {
    let candidates = system_config::home_volume_candidates();
    plan_home_volumes(&candidates, 0)
}

pub(super) fn preferred_native_home_vol() -> String {
    home_volume_plan().preferred_vol_or("vol0")
}

pub(super) fn images_dir(out_vol: &str) -> String {
    let mut out = String::with_capacity(out_vol.len() + 15);
    write_images_dir_into(&mut out, out_vol);
    out
}

pub(super) fn image_path(out_vol: &str, image: &str) -> String {
    let mut out = String::with_capacity(out_vol.len() + image.len() + 20);
    write_image_path_into(&mut out, out_vol, image);
    out
}
