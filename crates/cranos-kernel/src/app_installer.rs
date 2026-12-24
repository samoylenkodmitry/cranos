//! Self-service Arch Linux Official & AUR App Installer for CranOS.
//!
//! Searches live Arch official repositories (`archlinux.org/packages/search/json/`) and
//! AUR RPC v5 (`aur.archlinux.org/rpc/v5/search/`) directly from bare-metal CranOS over
//! TLS 1.3 (`crate::web::fetch_url`), then dispatches a disposable `pkgbuilder` container
//! to package either a new isolated container image or add the package to an existing
//! user-selected container, and hot-reloads `LINUX.CFG`.
//!
//! A package can run foreign code in the builder. The builder reaches the internet and one empty
//! folder. The kernel checks the result, moves the image into place and registers it.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use cranos_runtime::app_model::{
    ContainerProfile, ContainerTarget, add_app_to_container, install_target, joins_container,
    matches_linux_install,
};
use cranos_runtime::system_config::LaunchPersistence;
use cranos_runtime::installer::{
    BuilderCapabilities, BuilderPresence, CancelDecision, ExitDecision, InstallLifecycle,
    InstallStage, StorageWait, StorageWaitStep, TargetChoice, aur_question, display_disk_path,
    pack_progress, package_list_has_aur, parse_builder_progress_line, unpack_progress,
};
use cranos_runtime::linux_app::{
    InstalledEntry, format_catalog, install_folder, is_install_folder, package_app, package_image,
    plan_install, register_install,
};
use cranos_runtime::net_tasks::DesktopSearchState;
use cranos_runtime::vfs_bridge::{ContainerMount, MountMode};

use crate::read_later::{Look, read_later};
use crate::storage_bridge::GuestFolder;
use crate::svm_mmio::{GuestDiskFile, ImageReplacement};
use crate::sync::SpinMutex;
use crate::ui::UiShared;
use crate::{ext4, live_window, system_config, web};

/// `build_pkgbuilder.py` adds this file with a `pkgbuilder.sh` that obeys the names in a job.
const BUILDER_NAMES_MARKER: &str = "cran-install-names-v1";
/// A builder with this file takes the package list of the installed image from the job. An older one
/// looks for the image in its output folder and finds none there.
const BUILDER_LIST_MARKER: &str = "cran-install-list-v1";
/// A builder with this file can build packages from the AUR.
const BUILDER_AUR_MARKER: &str = "cran-install-aur-v1";
/// `arch_pkg.py` adds this file with the packages of an image.
const PACKAGE_LIST: &str = "cran-packages-v1";
/// The most files that the kernel removes from the folder of an install in one step.
const MAX_LEFT_FILES: usize = 4096;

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
    pub install_block_reason: Option<String>,
    pub active_install: Option<ActiveInstallSnapshot>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct BuilderProbeKey {
    catalog_ptr: usize,
    catalog_len: usize,
    storage_ready: bool,
    guests_stay_in_folder: bool,
    probe_epoch: u64,
}

#[derive(Clone, PartialEq, Eq)]
struct TargetProbeKey {
    image: String,
    has_explicit_target: bool,
    storage_ready: bool,
    catalog_ptr: usize,
    catalog_len: usize,
    probe_epoch: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TargetProbeResult {
    has_aur: bool,
    not_installer_built: bool,
    missing_target_disk: bool,
}

/// Images that the page of the installer has to know, with the catalog of this moment.
#[derive(Default)]
struct Wanted {
    builder: Option<(BuilderProbeKey, Arc<[cranos_runtime::linux_app::Entry]>)>,
    target: Option<TargetProbeKey>,
}

struct Probed {
    builder: Option<(BuilderProbeKey, BuilderCapabilities)>,
    target: Option<(TargetProbeKey, TargetProbeResult)>,
}

/// The page shows the last look at the images until this one ends.
static LOOK: SpinMutex<Look<Probed>> = SpinMutex::new(Look::new());

struct InstallerState {
    search: DesktopSearchState<PackageSearchHit, PackageSource>,
    target: TargetChoice,
    web: bool,
    gpu: bool,
    audio: bool,
    persistent_home: bool,
    auto_clipboard: bool,
    lifecycle: InstallLifecycle<Arc<ActiveInstall>>,
    /// An install that starts as soon as the storage service is ready.
    storage_wait: Option<StorageWait<InstallOptions>>,
    probe_epoch: u64,
    builder_cache: Option<(BuilderProbeKey, BuilderCapabilities)>,
    target_cache: Option<(TargetProbeKey, TargetProbeResult)>,
    wanted: Wanted,
    last_ui_tick: (u64, u8, u16, u64),
}

impl InstallerState {
    /// The choice of the container belongs to one package.
    fn package_selected(&mut self) {
        let aur = matches!(self.search.selected, Some((_, PackageSource::Aur)));
        self.target.package_selected(aur);
    }
}

/// An install from the start of the builder guest to the entry in the catalog.
struct ActiveInstall {
    opts: InstallOptions,
    out_vol: String,
    image: String,
    target: Option<ContainerProfile>,
    /// No guest opens the image before the catalog has its entry.
    replaces: ImageReplacement,
    /// The user wanted the GPU, but the builder has no driver for a new image.
    without_gpu: bool,
    /// App session ID allocated by `tools::start_entry`, used by Cancel to stop the builder.
    session_id: u64,
}

/// The job of the builder guest, or 0. A job number is random and never 0.
static BUILDER_JOB: AtomicU64 = AtomicU64::new(0);
/// The app session ID (`tools::start_entry` instance ID) of the running builder guest, or 0.
static BUILDER_SESSION: AtomicU64 = AtomicU64::new(0);
/// Packed `(InstallStage, item_count)` updated lock-free from the builder guest's COM1 output.
static BUILDER_PROGRESS: AtomicU32 = AtomicU32::new(0);
/// Set if `BuilderRun` drops without `mark_exited()` (cancelled or builder window closed).
static BUILDER_ABORTED_JOB: AtomicU64 = AtomicU64::new(0);

/// The builder guest holds this value while it runs.
pub struct BuilderRun {
    job_id: u64,
    exited_naturally: bool,
}

impl BuilderRun {
    fn new(job_id: u64) -> Self {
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

static STATE: SpinMutex<InstallerState> = SpinMutex::new(InstallerState {
    search: DesktopSearchState::new(),
    target: TargetChoice::new(),
    web: true,
    gpu: true,
    audio: true,
    persistent_home: true,
    auto_clipboard: false,
    lifecycle: InstallLifecycle::new(),
    storage_wait: None,
    probe_epoch: 1,
    builder_cache: None,
    target_cache: None,
    wanted: Wanted { builder: None, target: None },
    last_ui_tick: (0, 0, 0, 0),
});

/// Curated daily-driver packages shown before any live search query is typed.
pub fn featured_packages() -> Vec<PackageSearchHit> {
    vec![
        PackageSearchHit {
            name: String::from("keepassxc"),
            version: String::from("extra"),
            repo: String::from("extra"),
            source: PackageSource::Official,
            description: String::from(
                "Cross-platform password manager (supports Chrome KeePassXC-Browser plugin in shared container)",
            ),
            votes: 0,
        },
        PackageSearchHit {
            name: String::from("keepassxc-git"),
            version: String::from("aur"),
            repo: String::from("aur"),
            source: PackageSource::Aur,
            description: String::from("KeePassXC password manager built from AUR git"),
            votes: 120,
        },
        PackageSearchHit {
            name: String::from("firefox"),
            version: String::from("extra"),
            repo: String::from("extra"),
            source: PackageSource::Official,
            description: String::from("Fast, private web browser with GPU acceleration"),
            votes: 0,
        },
        PackageSearchHit {
            name: String::from("vlc"),
            version: String::from("extra"),
            repo: String::from("extra"),
            source: PackageSource::Official,
            description: String::from("Multi-format video and audio player"),
            votes: 0,
        },
        PackageSearchHit {
            name: String::from("gimp"),
            version: String::from("extra"),
            repo: String::from("extra"),
            source: PackageSource::Official,
            description: String::from("GNU Image Manipulation Program"),
            votes: 0,
        },
        PackageSearchHit {
            name: String::from("obsidian"),
            version: String::from("extra"),
            repo: String::from("extra"),
            source: PackageSource::Official,
            description: String::from("Markdown knowledge base and notes"),
            votes: 0,
        },
        PackageSearchHit {
            name: String::from("libreoffice-fresh"),
            version: String::from("extra"),
            repo: String::from("extra"),
            source: PackageSource::Official,
            description: String::from("Full office productivity suite"),
            votes: 0,
        },
        PackageSearchHit {
            name: String::from("telegram-desktop"),
            version: String::from("extra"),
            repo: String::from("extra"),
            source: PackageSource::Official,
            description: String::from("Official Telegram messaging app"),
            votes: 0,
        },
    ]
}

pub fn valid_package_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_alphanumeric())
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_' | b'.' | b'+' | b'@'))
}

fn percent_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

/// Forces a fresh disk and capability probe of `pkgbuilder.img` and target images.
pub fn rescan_builder() {
    let mut st = STATE.lock();
    st.probe_epoch = st.probe_epoch.wrapping_add(1).max(1);
    st.builder_cache = None;
    st.target_cache = None;
}

fn default_autodiscovered_builder_entry() -> Option<cranos_runtime::linux_app::Entry> {
    cranos_runtime::linux_app::parse(
        b"pkgbuilder pkgbuilder+web+ram=8192+vcpus=4 Arch Package Builder\n",
    )
    .ok()?
    .pop()
}

fn probe_builder_capabilities_uncached(
    catalog: &[cranos_runtime::linux_app::Entry],
    storage_ready: bool,
    guests_stay_in_folder: bool,
) -> BuilderCapabilities {
    let catalog_entry = catalog
        .iter()
        .find(|e| e.image() == "pkgbuilder" || e.program() == "pkgbuilder");
    let (disk, auto_discovered, from_catalog) = match catalog_entry {
        Some(entry) => (entry.disk(), false, true),
        None => (String::from("vol0:/cranos/pkgbuilder.img"), true, false),
    };
    if GuestDiskFile::open(&disk).is_err() {
        return BuilderCapabilities {
            presence: if from_catalog {
                BuilderPresence::CatalogMissingDisk
            } else {
                BuilderPresence::Missing
            },
            auto_discovered: false,
            storage_ready,
            guests_stay_in_folder,
            disk_path: from_catalog.then_some(disk),
            ..BuilderCapabilities::default()
        };
    }
    BuilderCapabilities {
        presence: BuilderPresence::Ready,
        auto_discovered,
        supports_names: ext4::container_image_has_root_file(&disk, BUILDER_NAMES_MARKER),
        supports_list: ext4::container_image_has_root_file(&disk, BUILDER_LIST_MARKER),
        supports_aur: ext4::container_image_has_root_file(&disk, BUILDER_AUR_MARKER),
        supports_venus: ext4::container_image_has_root_file(&disk, "venus"),
        storage_ready,
        guests_stay_in_folder,
        disk_path: Some(disk),
    }
}

fn cached_builder_capabilities(
    catalog: &Arc<[cranos_runtime::linux_app::Entry]>,
) -> (BuilderCapabilities, u64) {
    let storage_ready = crate::storage_bridge::is_service_ready();
    let guests_stay_in_folder = crate::storage_bridge::guests_stay_in_folder();
    let probe_epoch = STATE.lock().probe_epoch;
    let key = BuilderProbeKey {
        catalog_ptr: Arc::as_ptr(catalog) as *const () as usize,
        catalog_len: catalog.len(),
        storage_ready,
        guests_stay_in_folder,
        probe_epoch,
    };
    let mut st = STATE.lock();
    let known = st.builder_cache.clone();
    if known.as_ref().is_none_or(|(known, _)| *known != key) {
        st.wanted.builder = Some((key, Arc::clone(catalog)));
    }
    let unknown = || BuilderCapabilities { presence: BuilderPresence::Unknown, ..Default::default() };
    (known.map_or_else(unknown, |(_, caps)| caps), probe_epoch)
}

impl Wanted {
    fn is_empty(&self) -> bool {
        self.builder.is_none() && self.target.is_none()
    }
}

fn probe_builder((key, catalog): &(BuilderProbeKey, Arc<[cranos_runtime::linux_app::Entry]>)) -> BuilderCapabilities {
    probe_builder_capabilities_uncached(catalog, key.storage_ready, key.guests_stay_in_folder)
}

fn show(probed: Probed) {
    let mut st = STATE.lock();
    st.builder_cache = probed.builder.or(st.builder_cache.take());
    st.target_cache = probed.target.or(st.target_cache.take());
}

/// Looks at the images that the page asked for. Returns `true` while it looks.
pub fn poll(shared: &Rc<RefCell<UiShared>>) -> bool {
    let mut look = LOOK.lock();
    if let Some(probed) = look.poll() {
        show(probed);
        shared.borrow_mut().notify();
    }
    if !look.is_running() {
        let Wanted { builder, target } = core::mem::take(&mut STATE.lock().wanted);
        if builder.is_none() && target.is_none() {
            return false;
        }
        look.start(async move {
            let mut probed = Probed { builder: None, target: None };
            if let Some(builder) = builder {
                let caps = read_later(|| probe_builder(&builder)).await;
                probed.builder = Some((builder.0, caps));
            }
            if let Some(key) = target {
                let result = read_later(|| probe_target(&key)).await;
                probed.target = Some((key, result));
            }
            probed
        });
    }
    true
}

/// The state for a remote program. It waits for the disk, because it has only one answer.
fn snapshot_now() -> InstallerSnapshot {
    let known = snapshot();
    let wanted = core::mem::take(&mut STATE.lock().wanted);
    if wanted.is_empty() {
        return known;
    }
    show(Probed {
        builder: wanted.builder.map(|builder| (builder.0, probe_builder(&builder))),
        target: wanted.target.map(|key| (key.clone(), probe_target(&key))),
    });
    snapshot()
}

/// `None`: the look at this image did not end yet.
fn cached_target_probe(
    image: &str,
    in_use: bool,
    has_explicit_target: bool,
    catalog: &Arc<[cranos_runtime::linux_app::Entry]>,
    probe_epoch: u64,
) -> Option<TargetProbeResult> {
    if !in_use {
        return Some(TargetProbeResult::default());
    }
    let key = TargetProbeKey {
        image: String::from(image),
        has_explicit_target,
        storage_ready: crate::storage_bridge::is_service_ready(),
        catalog_ptr: Arc::as_ptr(catalog) as *const () as usize,
        catalog_len: catalog.len(),
        probe_epoch,
    };
    let mut st = STATE.lock();
    if let Some((_, result)) = st.target_cache.as_ref().filter(|(known, _)| *known == key) {
        return Some(*result);
    }
    st.wanted.target = Some(key);
    None
}

fn probe_target(key: &TargetProbeKey) -> TargetProbeResult {
    let out_vol = preferred_native_home_vol();
    let disk = cranos_runtime::linux_app::image_disk(&key.image);
    match GuestDiskFile::open(&disk) {
        Ok(GuestDiskFile::Storage { vol, .. }) if vol == out_vol => {
            let has_aur = ext4::read_container_root_file(&disk, PACKAGE_LIST)
                .ok()
                .flatten()
                .is_some_and(|list| package_list_has_aur(&list));
            TargetProbeResult { has_aur, ..TargetProbeResult::default() }
        }
        Ok(_) => TargetProbeResult { not_installer_built: true, ..TargetProbeResult::default() },
        // Installer-built images live under storage-service (`/cranos/images/`); before the
        // storage service starts we cannot distinguish absent from unmounted yet.
        Err(_) => TargetProbeResult {
            missing_target_disk: key.has_explicit_target && key.storage_ready,
            ..TargetProbeResult::default()
        },
    }
}

fn compute_install_block_reason(
    builder_caps: &BuilderCapabilities,
    selected: Option<&(String, PackageSource)>,
    target_container: Option<&str>,
    catalog: &Arc<[cranos_runtime::linux_app::Entry]>,
    probe_epoch: u64,
) -> Option<String> {
    let (pkg, source) = selected?;
    let profiles = crate::app_registry::snapshot().0;
    let target = match target_container {
        Some(wanted) => match install_target(&profiles, wanted) {
            Ok(profile) => {
                if let Err(reason) = profile.check_can_add_app() {
                    return Some(reason);
                }
                Some(profile.clone())
            }
            Err(reason) => return Some(reason),
        },
        None => None,
    };
    let image = target
        .as_ref()
        .map_or_else(|| package_image(pkg), |t| t.image.clone());
    let in_use = target.is_some()
        || plan_install(catalog, &image, None).is_ok_and(|used| !used.programs.is_empty());
    let Some(probe) = cached_target_probe(&image, in_use, target.is_some(), catalog, probe_epoch) else {
        return Some(format!("CranOS reads {image}.img."));
    };
    if probe.not_installer_built {
        return Some(format!(
            "The installer did not build {image}.img. Add the package on a host."
        ));
    }
    if probe.missing_target_disk {
        return Some(format!("Container image {image}.img was not found on disk."));
    }
    builder_caps.block_reason(
        *source == PackageSource::Aur,
        in_use,
        probe.has_aur,
        !image.starts_with("pkg_"),
    )
}

pub fn snapshot() -> InstallerSnapshot {
    let catalog = live_window::catalog();
    let (builder_caps, probe_epoch) = cached_builder_capabilities(&catalog);
    let now_ns = crate::cpu::now_nanos();
    let (selected, target_container) = {
        let st = STATE.lock();
        (st.search.selected.clone(), st.target.container().map(String::from))
    };
    let install_block_reason = compute_install_block_reason(
        &builder_caps,
        selected.as_ref(),
        target_container.as_deref(),
        &catalog,
        probe_epoch,
    );
    let st = STATE.lock();
    let results = st.search.visible_results(featured_packages);
    let shown = |job_id, package: &String, stage: InstallStage, item_count, started_ns| {
        let elapsed_secs = now_ns.saturating_sub(started_ns) / 1_000_000_000;
        ActiveInstallSnapshot {
            job_id,
            package: package.clone(),
            stage,
            item_count,
            elapsed_secs,
            can_cancel: stage.can_cancel(),
            description: stage.describe(package, item_count, elapsed_secs),
        }
    };
    let waits = st.storage_wait.as_ref();
    let active_install = st
        .lifecycle
        .active()
        .map(|job| shown(job.job_id, &job.package, job.stage, job.item_count, job.started_ns))
        .or_else(|| waits.map(|w| shown(w.job_id, &w.package, InstallStage::StartingStorage, 0, w.started_ns)));
    InstallerSnapshot {
        query: st.search.query.clone(),
        searching: st.search.searching,
        status: st.search.status.clone(),
        error: st.search.error.clone(),
        results,
        selected_pkg: st.search.selected.as_ref().map(|(name, _)| name.clone()),
        target_container: st.target.container().map(String::from),
        asks_target: st.target.asks(),
        web: st.web,
        gpu: st.gpu,
        audio: st.audio,
        persistent_home: st.persistent_home,
        auto_clipboard: st.auto_clipboard,
        installing: active_install.as_ref().map(|a| a.package.clone()),
        builder_available: builder_caps.is_ready(),
        builder_notice: builder_caps.readiness_notice(),
        builder_caps,
        install_block_reason,
        active_install,
    }
}

pub fn select_package(name: &str, source: PackageSource) {
    let mut st = STATE.lock();
    if st.search.select(name, source, featured_packages, |h, n, s| h.name == n && h.source == s) {
        st.package_selected();
    }
}

/// Tells the user what an install into `target` changes.
pub fn target_note(target: &ContainerProfile, profiles: &[ContainerProfile]) -> String {
    let others: Vec<&str> = profiles
        .iter()
        .filter(|p| p.image == target.image && p.id != target.id)
        .map(|p| p.label.as_str())
        .collect();
    let mut note = format!("Adds the package to {}.img. The settings come from '{}'.", target.image, target.label);
    if !others.is_empty() {
        note.push_str(&format!(" The image is also used by {}.", others.join(", ")));
    }
    if target.persistence == LaunchPersistence::Saved && target.home_dir.is_some() {
        note.push_str(" The applications of this container share one session and one home.");
    } else if target.persistence == LaunchPersistence::Temporary && target.mounts.is_empty() {
        note.push_str(" The applications of this container share one session.");
    }
    if STATE
        .lock()
        .search
        .selected
        .as_ref()
        .is_some_and(|(_, src)| *src == PackageSource::Aur)
    {
        note.push_str(" The author of an AUR package can change every program in this image.");
    }
    note
}

pub fn set_target_container(profile_id: Option<String>) {
    let mut st = STATE.lock();
    st.target.choose(profile_id);
}

pub fn toggle_option(opt: &str) {
    let mut st = STATE.lock();
    match opt {
        "web" => st.web = !st.web,
        "gpu" => st.gpu = !st.gpu,
        "audio" => st.audio = !st.audio,
        "home" => st.persistent_home = !st.persistent_home,
        "clipboard" => st.auto_clipboard = !st.auto_clipboard,
        _ => {}
    }
}

/// The question about a package from the AUR that joins the container `target`.
pub fn target_question(package: &str, target: &ContainerProfile) -> String {
    let catalog = live_window::catalog();
    let programs: Vec<&str> = catalog.iter().filter(|e| e.image() == target.image).map(|e| e.label.as_str()).collect();
    aur_question(package, &programs, &target.label)
}

/// Installs the selected package. Returns the message for the person, or nothing when the page asks
/// about the container first. See [`TargetChoice::install_pressed`].
pub fn install_selected(confirmed: bool) -> Option<String> {
    let Some(opts) = selected_options() else {
        return Some(String::from("Select an Arch or AUR package first."));
    };
    if !STATE.lock().target.install_pressed(opts.source == PackageSource::Aur, confirmed) {
        return None;
    }
    let (Ok(message) | Err(message)) = start_install(opts);
    Some(message)
}

fn selected_options() -> Option<InstallOptions> {
    let st = STATE.lock();
    let (pkg, source) = st.search.selected.as_ref()?;
    Some(InstallOptions {
        package: pkg.clone(),
        source: *source,
        target_container: st.target.container().map(String::from),
        web: st.web,
        gpu: st.gpu,
        audio: st.audio,
        persistent_home: st.persistent_home,
        auto_clipboard: st.auto_clipboard,
    })
}

/// Validates `raw_query`, sets immediate UI searching state, clears any prior selection, and
/// returns a generation + trimmed query for [`fetch_packages_async`], or `Ok(None)` when reset
/// to featured packages.
pub fn begin_search(raw_query: &str) -> Result<Option<(u64, String)>, String> {
    STATE
        .lock()
        .search
        .begin(raw_query, featured_packages)
        .map_err(String::from)
}

/// Queries live Arch Official JSON API and AUR RPC v5 concurrently over non-blocking TLS 1.3.
pub async fn fetch_packages_async(query: String) -> (Vec<PackageSearchHit>, Vec<String>) {
    let encoded = percent_encode(&query);
    let official_url = format!("https://archlinux.org/packages/search/json/?q={encoded}");
    let aur_url = format!("https://aur.archlinux.org/rpc/v5/search/{encoded}");
    let (official_res, aur_res) = cranos_runtime::net_tasks::join2(
        web::fetch_url_async(&official_url, 256 * 1024, 6000),
        web::fetch_url_async(&aur_url, 256 * 1024, 6000),
    )
    .await;

    let mut hits: Vec<PackageSearchHit> = Vec::new();
    let mut errors: Vec<String> = Vec::new();

    match official_res {
        Ok(resp) if resp.status == 200 => {
            if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&resp.body)
                && let Some(arr) = val.get("results").and_then(|v| v.as_array())
            {
                for item in arr.iter().take(24) {
                    let Some(name) = item.get("pkgname").and_then(|v| v.as_str()) else {
                        continue;
                    };
                    if hits.iter().any(|h| h.name == name) {
                        continue;
                    }
                    let repo = item
                        .get("repo")
                        .and_then(|v| v.as_str())
                        .unwrap_or("extra");
                    let ver = item
                        .get("pkgver")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let desc = item
                        .get("pkgdesc")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    hits.push(PackageSearchHit {
                        name: String::from(name),
                        version: String::from(ver),
                        repo: String::from(repo),
                        source: PackageSource::Official,
                        description: String::from(desc),
                        votes: 0,
                    });
                }
            }
        }
        Ok(resp) => errors.push(format!("Arch API HTTP {}", resp.status)),
        Err(e) => errors.push(format!("Arch API: {e}")),
    }

    match aur_res {
        Ok(resp) if resp.status == 200 => {
            if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&resp.body)
                && let Some(arr) = val.get("results").and_then(|v| v.as_array())
            {
                let mut aur_hits: Vec<PackageSearchHit> = Vec::new();
                for item in arr.iter().take(48) {
                    let Some(name) = item.get("Name").and_then(|v| v.as_str()) else {
                        continue;
                    };
                    if hits.iter().any(|h| h.name == name) {
                        continue;
                    }
                    let ver = item
                        .get("Version")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let desc = item
                        .get("Description")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let votes = item
                        .get("NumVotes")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0) as u32;
                    aur_hits.push(PackageSearchHit {
                        name: String::from(name),
                        version: String::from(ver),
                        repo: String::from("aur"),
                        source: PackageSource::Aur,
                        description: String::from(desc),
                        votes,
                    });
                }
                aur_hits.sort_by(|a, b| b.votes.cmp(&a.votes));
                hits.extend(aur_hits.into_iter().take(12));
            }
        }
        Ok(resp) => errors.push(format!("AUR API HTTP {}", resp.status)),
        Err(e) => errors.push(format!("AUR API: {e}")),
    }

    // Prioritize exact package name match first.
    let q_low = query.to_ascii_lowercase();
    hits.sort_by_key(|h| {
        let exact = h.name.eq_ignore_ascii_case(&q_low);
        let prefix = h.name.to_ascii_lowercase().starts_with(&q_low);
        let official = h.source == PackageSource::Official;
        (!exact, !prefix, !official)
    });
    hits.truncate(24);
    (hits, errors)
}

/// Applies completed desktop search results only if `search_gen` is still active.
pub fn finish_search(
    search_gen: u64,
    query: &str,
    hits: Vec<PackageSearchHit>,
    errors: Vec<String>,
) -> Option<Result<Vec<PackageSearchHit>, String>> {
    let mut st = STATE.lock();
    let found = st.search.finish(search_gen, query, hits, errors, |h| (h.name.clone(), h.source))?;
    st.package_selected();
    Some(found)
}

fn find_pkgbuilder_entry() -> Option<cranos_runtime::linux_app::Entry> {
    if let Some(entry) = live_window::catalog()
        .iter()
        .find(|e| e.image() == "pkgbuilder" || e.program() == "pkgbuilder")
        .cloned()
    {
        return Some(entry);
    }
    if GuestDiskFile::open("vol0:/cranos/pkgbuilder.img").is_ok() {
        return default_autodiscovered_builder_entry();
    }
    None
}

/// Starts the builder guest for a package. [`poll_install_completion`] finishes the install.
/// An install that needs the storage service waits for it, see [`StorageWait`].
pub fn start_install(mut opts: InstallOptions) -> Result<String, String> {
    if !valid_package_name(&opts.package) {
        return Err(format!("Invalid Arch/AUR package name '{}'", opts.package));
    }
    if let Some(wait) = &STATE.lock().storage_wait {
        return Err(format!("Already installing '{}'.", wait.package));
    }
    if let Some(cur) = STATE.lock().lifecycle.active() {
        if cur.stage == InstallStage::Cancelling {
            return Err(format!(
                "Previous install of '{}' is still stopping. Try again in a moment.",
                cur.package
            ));
        }
        return Err(format!("Already installing '{}'.", cur.package));
    }
    let target = match opts.target_container.as_deref() {
        Some(wanted) => Some(install_target(&crate::app_registry::snapshot().0, wanted)?.clone()),
        None => None,
    };
    let added = target.as_ref().map(|t| t.added_entry("app", "App")).transpose()?;
    let image = target.as_ref().map_or_else(|| package_image(&opts.package), |t| t.image.clone());
    let used = plan_install(&live_window::catalog(), &image, added.as_ref())?;
    // A new build keeps the packages of an image that a container uses.
    let in_use = target.is_some() || !used.programs.is_empty();
    if (in_use || opts.source == PackageSource::Aur) && !crate::storage_bridge::is_service_ready() {
        crate::tools::start_storage_service_vm()?;
        let job_id = getrandom::u64().map_err(|_| "no random number for the install")?.max(1);
        let status = format!("Starting the storage service for the install of '{}'.", opts.package);
        let mut st = STATE.lock();
        st.search.status = status.clone();
        st.search.error = None;
        st.storage_wait = Some(StorageWait {
            job_id,
            package: opts.package.clone(),
            started_ns: crate::cpu::now_nanos(),
            payload: opts,
        });
        return Ok(status);
    }
    let out_vol = preferred_native_home_vol();
    let disk = cranos_runtime::linux_app::image_disk(&image);
    let packages = match GuestDiskFile::open(&disk) {
        Ok(GuestDiskFile::Storage { vol, .. }) if vol == out_vol => {
            if in_use { ext4::read_container_root_file(&disk, PACKAGE_LIST)? } else { None }
        }
        // A guest prefers an image from a host build. The installer writes to one folder only.
        Ok(_) => return Err(format!("The installer did not build {image}.img. Add the package on a host.")),
        Err(error) if target.is_some() => return Err(error),
        Err(_) => None,
    };

    let builder = find_pkgbuilder_entry()
        .ok_or("Package builder (pkgbuilder.img) is not installed on this device.")?;
    let builder_disk = builder.disk();
    if GuestDiskFile::open(&builder_disk).is_err() {
        return Err(format!(
            "LINUX.CFG lists pkgbuilder, but {} was not found on disk.",
            display_disk_path(Some(&builder_disk))
        ));
    }
    // The line of an AUR package has the source `aur` after the name.
    let aur = opts.source == PackageSource::Aur || packages.as_deref().is_some_and(package_list_has_aur);
    // A build script of the AUR is foreign code. The storage service must keep it in its folder.
    if aur && !crate::storage_bridge::guests_stay_in_folder() {
        return Err(String::from("STORAGE.CPO is too old for a package from the AUR. Install a new one."));
    }
    // An older builder ignores the names in the job. It could build the image of another package, or
    // an image without the packages that are there.
    let needed = [
        (in_use, BUILDER_LIST_MARKER),
        (!image.starts_with("pkg_"), BUILDER_NAMES_MARKER),
        (aur, BUILDER_AUR_MARKER),
    ];
    if needed.iter().any(|&(need, file)| need && !ext4::container_image_has_root_file(&builder_disk, file)) {
        return Err(String::from("pkgbuilder.img is too old for this install. Build a new one."));
    }
    // Without a driver in the builder the new image has none, so its entry must not ask for the GPU.
    let without_gpu = opts.gpu && !in_use && !ext4::container_image_has_root_file(&builder_disk, "venus");
    opts.gpu &= !without_gpu;

    let replaces = ImageReplacement::new(&image_path(&out_vol, &image))
        .map_err(|e| format!("Cannot install '{}': {e}", opts.package))?;
    // The builder repeats this number in its result.
    let job_id = replaces.id();
    // The settings of an existing container replace the choices for a new one.
    let choice = |chosen: bool| chosen && target.is_none();
    let job = serde_json::json!({
        "job_id": job_id,
        "package": opts.package,
        "source": opts.source.as_str(),
        "image": image,
        "program": used.programs.first(),
        "programs": used.programs,
        "add": target.is_some(),
        "installed": packages,
        "web": choice(opts.web) || used.web,
        "gpu": choice(opts.gpu) || used.venus,
        "gpu_in_use": used.venus,
        "audio": choice(opts.audio) || used.audio,
    });

    // The guest gets no other right from its row in the catalog.
    let row = format!("{} {}+web {}", builder.image(), builder.program(), builder.label);
    let mut guest = cranos_runtime::linux_app::parse(row.as_bytes())?
        .pop()
        .ok_or("the pkgbuilder row is empty")?;
    guest.allow_grants = false;
    guest.memory_mib = builder.memory_mib.max(8192);
    guest.vcpus = builder.vcpus.max(4);
    guest.mounts.push(ContainerMount {
        alias: String::from("pkgout"),
        host_path: format!("{}/{}", images_dir(&out_vol), install_folder(job_id)),
        mode: MountMode::ReadWrite,
    });
    let started = crate::tools::start_builder_guest(
        guest,
        (String::from("open/craninst.json"), job.to_string().into_bytes()),
        BuilderRun::new(job_id),
    );
    if started.starts_with("error:") {
        return Err(format!("Failed to start pkgbuilder container: {started}"));
    }
    let session_id = if BUILDER_JOB.load(Ordering::Acquire) == job_id {
        BUILDER_SESSION.load(Ordering::Acquire)
    } else {
        0
    };

    let place = target.as_ref().map_or_else(
        || String::from("new isolated container"),
        |t| format!("{image}.img of '{}'", t.label),
    );
    let again = if aur && in_use { " It builds the AUR packages of this container again." } else { "" };
    let msg = format!("Installing '{}' ({}) into {place}...{again}", opts.package, opts.source.label());
    let package = opts.package.clone();
    let started_ns = crate::cpu::now_nanos();
    let active = Arc::new(ActiveInstall {
        opts,
        out_vol,
        image,
        target,
        replaces,
        without_gpu,
        session_id,
    });
    let mut st = STATE.lock();
    if let Err(err) = st.lifecycle.begin(job_id, package, started_ns, active) {
        drop(st);
        if session_id != 0 {
            crate::tools::close_guest(session_id, true);
        }
        return Err(err);
    }
    st.search.status = msg.clone();
    st.search.error = None;
    Ok(msg)
}

/// Requests job-scoped cancellation of the active package install for exact `job_id`.
///
/// The image lock stays reserved until the cancelled builder guest exits and cleanup finishes.
/// Rejected when `job_id` is zero/mismatched or once publication has started (`InstallStage::Publishing`).
pub fn cancel_install(job_id: u64) -> Result<String, String> {
    let decision = {
        let mut st = STATE.lock();
        if let Some(package) = StorageWait::cancel(&mut st.storage_wait, job_id) {
            let msg = format!("Cancelled install of '{package}'");
            st.target.install_ended();
            st.search.status = msg.clone();
            return Ok(msg);
        }
        let res = st.lifecycle.request_cancel(job_id)?;
        if let CancelDecision::StopBuilder { ref package, .. } = res {
            st.search.status = format!("Cancelling install of '{package}'...");
            st.search.error = None;
        }
        res
    };
    match decision {
        CancelDecision::StopBuilder {
            job_id,
            package,
            payload,
        } => {
            let session_id = if payload.session_id != 0 {
                payload.session_id
            } else if BUILDER_JOB.load(Ordering::Acquire) == job_id {
                BUILDER_SESSION.load(Ordering::Acquire)
            } else {
                0
            };
            if session_id != 0 {
                crate::tools::close_guest(session_id, true);
            }
            Ok(format!("Cancelling install of '{package}'..."))
        }
        CancelDecision::AlreadyCancelling { package, .. } => {
            Ok(format!("Already cancelling install of '{package}'..."))
        }
    }
}

/// The volume for new programs.
pub(crate) fn preferred_native_home_vol() -> String {
    let snap = crate::storage_bridge::snapshot_status();
    if snap
        .partitions
        .iter()
        .any(|p| p.vol == "vol0" && p.owner == "storage_service" && p.rw)
    {
        return String::from("vol0");
    }
    if let Some(rw_part) = snap
        .partitions
        .iter()
        .filter(|p| p.owner == "storage_service" && p.rw && !p.esp)
        .max_by_key(|p| p.mib)
    {
        return rw_part.vol.clone();
    }
    if snap
        .partitions
        .iter()
        .any(|p| p.vol == "vol0" && p.owner == "legacy_cranvol")
        && let Some(alt) = snap
            .partitions
            .iter()
            .filter(|p| {
                !p.esp
                    && p.vol != "vol0"
                    && p.owner != "legacy_cranvol"
                    && crate::block::is_writable(p.disk)
            })
            .max_by_key(|p| p.mib)
    {
        return alt.vol.clone();
    }
    String::from("vol0")
}

fn homes_dir() -> String {
    format!("/{}/cranos/homes", preferred_native_home_vol())
}

fn images_dir(out_vol: &str) -> String {
    format!("/{out_vol}/cranos/images")
}

fn image_path(out_vol: &str, image: &str) -> String {
    format!("{}/{image}.img", images_dir(out_vol))
}

/// Reads what the builder left. The error says why there is no usable result.
fn read_receipt(folder: &GuestFolder, package: &str, job_id: u64) -> Result<serde_json::Value, String> {
    let raw = folder
        .read_text("CRANINST.OK", 4096)
        .map_err(|e| format!("the builder ended without a result ({e})"))?;
    let val: serde_json::Value =
        serde_json::from_str(&raw).map_err(|_| String::from("the builder left a broken result"))?;
    if val["package"].as_str() != Some(package) || val["job_id"].as_u64() != Some(job_id) {
        return Err(String::from("the builder left the result of another install"));
    }
    if val["ok"].as_bool() != Some(true) {
        let error = val["error"].as_str().unwrap_or("package build failed");
        return Err(error.chars().filter(|c| !c.is_control()).take(400).collect());
    }
    Ok(val)
}

/// Returns `true` when an active install's displayed stage, count, or elapsed second changed.
pub fn poll_progress_ui_tick(now_ns: u64) -> bool {
    let mut st = STATE.lock();
    let Some(job_id) = st.lifecycle.active().map(|j| j.job_id) else {
        let tick = st.storage_wait.as_ref().map_or((0, 0, 0, 0), |wait| {
            let elapsed_secs = now_ns.saturating_sub(wait.started_ns) / 1_000_000_000;
            (wait.job_id, InstallStage::StartingStorage as u8, 0, elapsed_secs)
        });
        return core::mem::replace(&mut st.last_ui_tick, tick) != tick && tick.0 != 0;
    };
    if BUILDER_JOB.load(Ordering::Acquire) == job_id {
        let (stage, count) = unpack_progress(BUILDER_PROGRESS.load(Ordering::Acquire));
        st.lifecycle.update_progress(job_id, stage, count);
    }
    let Some(job) = st.lifecycle.active() else {
        return false;
    };
    let elapsed_secs = now_ns.saturating_sub(job.started_ns) / 1_000_000_000;
    let tick = (job.job_id, job.stage as u8, job.item_count, elapsed_secs);
    if st.last_ui_tick != tick {
        st.last_ui_tick = tick;
        true
    } else {
        false
    }
}

/// Waits for the end of the builder guest. Then it either discards a cancelled build (skipping
/// `finish_install` even if a receipt exists) or moves the new image into place and updates
/// `LINUX.CFG` and the launcher.
pub fn poll_install_completion() -> Option<String> {
    let ready = crate::storage_bridge::is_service_ready();
    let running = crate::tools::is_storage_service_running();
    let step = StorageWait::step(&mut STATE.lock().storage_wait, ready, running, crate::cpu::now_nanos());
    let started = match step {
        StorageWaitStep::Wait => None,
        StorageWaitStep::Install(opts) => Some(start_install(opts)),
        StorageWaitStep::Failed(error) => Some(Err(error)),
    };
    if let Some(started) = started {
        return Some(started.unwrap_or_else(|error| {
            let mut st = STATE.lock();
            st.target.install_ended();
            st.search.status = String::new();
            st.search.error = Some(error.clone());
            error
        }));
    }
    let decision = {
        let mut st = STATE.lock();
        let job_id = st.lifecycle.active()?.job_id;
        let running = BUILDER_JOB.load(Ordering::Acquire) == job_id;
        if running {
            let (stage, count) = unpack_progress(BUILDER_PROGRESS.load(Ordering::Acquire));
            st.lifecycle.update_progress(job_id, stage, count);
        }
        let aborted = BUILDER_ABORTED_JOB.load(Ordering::Acquire) == job_id;
        st.lifecycle.poll_exit(running, aborted)
    };
    match decision {
        ExitDecision::Wait => None,
        ExitDecision::CleanUpCancelled {
            job_id,
            package,
            payload,
        } => {
            remove_install_folders(&payload.out_vol);
            let msg = format!("Cancelled install of '{package}'");
            let mut st = STATE.lock();
            let _ = st.lifecycle.finish_cleanup(job_id);
            st.target.install_ended();
            st.target_cache = None;
            st.search.error = None;
            st.search.status = msg.clone();
            Some(msg)
        }
        ExitDecision::Publish { job_id, payload } => {
            let result = finish_install(&payload);
            remove_install_folders(&payload.out_vol);
            let mut st = STATE.lock();
            let _ = st.lifecycle.finish_cleanup(job_id);
            st.target.install_ended();
            st.target_cache = None;
            let msg = match result {
                Ok(msg) => {
                    st.search.error = None;
                    st.search.status = msg.clone();
                    msg
                }
                Err(error) => {
                    st.search.status = format!("Install failed for '{}'", payload.opts.package);
                    let msg = format!("Install failed: {error}");
                    st.search.error = Some(error);
                    msg
                }
            };
            Some(msg)
        }
    }
}

fn finish_install(active: &ActiveInstall) -> Result<String, String> {
    let ActiveInstall { opts, out_vol, image, target, replaces, without_gpu, session_id: _ } = active;
    let path = format!("{}/{}", images_dir(out_vol), install_folder(replaces.id()));
    let folder = GuestFolder::new(out_vol, path);
    let receipt = read_receipt(&folder, &opts.package, replaces.id())?;
    // A dictionary has no application, so the catalog gets no entry.
    let app = match receipt["program"].as_str().unwrap_or(&opts.package) {
        "" => None,
        program => {
            let label = receipt["label"].as_str().unwrap_or(&opts.package);
            let (program, label) = package_app(&opts.package, program, label)?;
            let new_container_entry = match target {
                Some(target) => {
                    target.check_can_add_app()?;
                    None
                }
                None => Some(new_entry(opts, image, &program, &label)?),
            };
            Some((program, label, new_container_entry))
        }
    };
    if let Some((program, label, entry)) = &app {
        // A full catalog or conflict must stop the install before the image changes.
        let mut next = live_window::catalog().to_vec();
        match target {
            Some(target) => {
                let saved = system_config::snapshot();
                add_app_to_container(&mut next, &saved, target, program, label)?;
            }
            None => {
                if let Some(entry) = entry {
                    register_install(&mut next, entry.clone());
                }
            }
        }
        format_catalog(&next).map_err(|e| format!("LINUX.CFG cannot take the new entry: {e}"))?;
    }
    // The new image has the programs of all entries that use the old one. The entries work before
    // and after the move, so a power loss needs no repair.
    folder.publish(&format!("{image}.img"), &image_path(out_vol, image))?;
    let Some((program, label, entry)) = app else {
        return Ok(format!("Added '{}' to {image}.img. It has no application of its own.", opts.package));
    };
    let done = match target {
        Some(target) => {
            let added = system_config::register_installed_in_container(target, &program, &label)
                .map_err(|e| format!("Built '{image}.img' but LINUX.CFG update failed: {e}"))?;
            join_container_profile(
                &added.profile_id,
                &target.image,
                &program,
                matches!(added.installed, InstalledEntry::Added(_)),
            )
            .map_err(|e| {
                format!(
                    "'{program}' is not in the container '{}' yet: {e}. Install again.",
                    target.label
                )
            })?;
            added.installed
        }
        None => system_config::register_installed_entry(
            entry.expect("new container install must construct a catalog entry"),
        )
        .map_err(|e| format!("Built '{image}.img' but LINUX.CFG update failed: {e}"))?,
    };
    // The author of an AUR package chooses the label.
    let from = match opts.source {
        PackageSource::Aur => format!(" from the AUR package {}", opts.package),
        PackageSource::Official => String::new(),
    };
    Ok(match done {
        InstalledEntry::Added(label) if *without_gpu => {
            format!("Installed '{label}'{from} without the GPU, because pkgbuilder.img has no Venus driver")
        }
        InstalledEntry::Added(label) => format!("Installed '{label}'{from} — ready to launch in Apps"),
        InstalledEntry::Kept(label) => format!("Reinstalled '{label}'{from} with its existing container settings"),
    })
}

/// Returns the entry of a package in a container of its own.
fn new_entry(
    opts: &InstallOptions,
    image: &str,
    program: &str,
    label: &str,
) -> Result<cranos_runtime::linux_app::Entry, String> {
    let mut row = format!("{image} {program}");
    if opts.web {
        row.push_str("+web");
    }
    if opts.audio {
        row.push_str("+audio");
    }
    if opts.gpu {
        row.push_str("+render=venus");
    }
    if opts.auto_clipboard {
        row.push_str("+clip=auto");
    }
    if opts.persistent_home {
        row.push_str(&format!("+home=dir:{}/{image}", homes_dir()));
    }
    row.push(' ');
    row.push_str(label);
    cranos_runtime::linux_app::parse(row.as_bytes())?.pop().ok_or_else(|| String::from("empty catalog row"))
}

/// Removes the folder of the last install, and of an earlier one after a power loss. No builder runs
/// now.
fn remove_install_folders(out_vol: &str) {
    let images = images_dir(out_vol);
    let Some(Ok(entries)) = crate::storage_bridge::try_list_dir_live(&images) else {
        return;
    };
    for entry in entries.iter().filter(|e| e.is_dir && is_install_folder(&e.name)) {
        let path = format!("{images}/{}", entry.name);
        if let Err(error) = GuestFolder::new(out_vol, path.clone()).remove(MAX_LEFT_FILES) {
            crate::kprintln!("[installer] cannot remove {path}: {error}");
        }
    }
}

/// Assigns the application to its container profile. The catalog names a container after its
/// image and group, so a container with a custom profile ID needs a saved choice.
fn join_container_profile(
    profile_id: &str,
    image: &str,
    program: &str,
    added: bool,
) -> Result<(), String> {
    let assigned = ContainerTarget::Assigned(String::from(profile_id));
    let Some(mut app) =
        crate::app_registry::snapshot().1.into_iter().find(|a| matches_linux_install(a, image, program))
    else {
        return Err(format!("the launcher has no entry for {program}"));
    };
    if joins_container(&system_config::snapshot().apps, &app, &assigned, added) {
        app.container_target = assigned;
        system_config::apply_change(system_config::ConfigChange::UpsertApp(app))?;
        crate::app_registry::refresh();
    }
    Ok(())
}

pub fn status_json() -> String {
    format_snapshot_json(&snapshot_now())
}

/// Formats a read-only `GET /apps/search` response without mutating desktop search state.
pub fn http_search_json(
    query: &str,
    hits: &[PackageSearchHit],
    errors: &[String],
) -> String {
    let mut s = snapshot_now();
    s.searching = false;
    s.query = String::from(query);
    if query.is_empty() {
        s.results = featured_packages();
        s.error = None;
        s.status = String::from("Showing featured Arch & AUR packages");
    } else {
        s.results = hits.to_vec();
        s.error = (!errors.is_empty()).then(|| errors.join("; "));
        s.status = format!("Found {} Arch/AUR package(s) for '{}'", hits.len(), query);
    }
    format_snapshot_json(&s)
}

fn format_snapshot_json(s: &InstallerSnapshot) -> String {
    let results: Vec<serde_json::Value> = s
        .results
        .iter()
        .map(|h| {
            serde_json::json!({
                "name": h.name,
                "version": h.version,
                "repo": h.repo,
                "source": h.source.as_str(),
                "description": h.description,
                "votes": h.votes,
            })
        })
        .collect();
    let active_install = s.active_install.as_ref().map(|a| {
        serde_json::json!({
            "job_id": a.job_id,
            "job_id_str": format!("{}", a.job_id),
            "package": a.package,
            "stage": a.stage.as_str(),
            "stage_label": a.stage.label(),
            "item_count": a.item_count,
            "elapsed_secs": a.elapsed_secs,
            "can_cancel": a.can_cancel,
            "description": a.description,
        })
    });
    let builder_caps = serde_json::json!({
        "presence": match s.builder_caps.presence {
            BuilderPresence::Unknown => "unknown",
            BuilderPresence::Missing => "missing",
            BuilderPresence::CatalogMissingDisk => "catalog_missing_disk",
            BuilderPresence::Ready => "ready",
        },
        "auto_discovered": s.builder_caps.auto_discovered,
        "names": s.builder_caps.supports_names,
        "list": s.builder_caps.supports_list,
        "aur": s.builder_caps.supports_aur,
        "venus": s.builder_caps.supports_venus,
        "disk_path": s.builder_caps.disk_path,
    });
    serde_json::json!({
        "query": s.query,
        "searching": s.searching,
        "status": s.status,
        "error": s.error,
        "selected_pkg": s.selected_pkg,
        "installing": s.installing,
        "active_install": active_install,
        "builder_available": s.builder_available,
        "builder_notice": s.builder_notice,
        "builder_capabilities": builder_caps,
        "install_block_reason": s.install_block_reason,
        "options": {
            "target_container": s.target_container,
            "asks_target": s.asks_target,
            "web": s.web,
            "gpu": s.gpu,
            "audio": s.audio,
            "persistent_home": s.persistent_home,
            "auto_clipboard": s.auto_clipboard,
        },
        "results": results,
    })
    .to_string()
}
