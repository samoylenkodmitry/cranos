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

pub mod revisions;

use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use cranos_runtime::app_config_bridge_hotpath::{
    ActiveInstallView, InstallerHitView, InstallerJobView, InstallerSnapshotView,
    starts_with_ascii_ignore_case, write_installer_job_json, write_installer_snapshot_json,
    write_json_err_message_line, write_json_ok_message_line, write_percent_encoded_into,
    write_target_note_into,
};
use cranos_runtime::app_model::{ContainerProfile, ContainerTarget, add_app_to_container};
use cranos_runtime::home_volume::{HomeVolumePlan, plan_home_volumes};
use cranos_runtime::installer::{
    BuilderCapabilities, BuilderPresence, CancelDecision, ExitDecision, InstallLifecycle,
    InstallStage, StorageWait, StorageWaitStep, TargetChoice, aur_question, display_disk_path,
    pack_progress, package_list_has_aur, parse_builder_progress_line, unpack_progress,
};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::parse_installer_request_json;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    BuilderReceiptOutcome, is_valid_arch_package_name, parse_builder_receipt_json,
    scan_arch_official_results, scan_aur_rpc_results, write_installer_added_no_app_ok_into,
    write_installer_already_installing_err_into, write_installer_builder_missing_disk_err_into,
    write_installer_builder_row_into, write_installer_cannot_install_err_into,
    write_installer_cfg_reject_err_into, write_installer_cfg_update_failed_err_into,
    write_installer_containers_changed_err_into, write_installer_invalid_pkg_err_into,
    write_installer_no_result_err_into, write_installer_not_built_err_into,
    write_installer_not_in_container_err_into, write_installer_starting_storage_status_into,
    write_installer_stopping_err_into,
};
use cranos_runtime::kernel_pass4_reg_inst_zim_host_hotpath::{
    TopAurSlots, write_installing_status_for_target_into,
};
use cranos_runtime::linux_app::{
    ImageUse, InstalledEntry, format_catalog, install_folder, is_install_folder, package_app,
    package_image, plan_install, register_install,
};
use cranos_runtime::net_tasks::DesktopSearchState;
use cranos_runtime::ui_apps_drvhost_hotpath::{
    InstallerCatalogRowSpec, write_api_http_err_into, write_image_path_into, write_images_dir_into,
    write_install_complete_notice_into, write_install_folder_path_into,
    write_installer_catalog_row_into, write_installer_found_status_into, write_joined_slice_into,
    write_joined2_into, write_prefixed_str_into, write_suffixed_str_into, write_wrapped_str_into,
};
use cranos_runtime::vfs_bridge::{ContainerMount, MountMode};

use crate::net::HttpClient;
use crate::read_later::{Look, read_later};
use crate::storage_bridge::GuestFolder;
use crate::svm_mmio::{GuestDiskFile, ImageReplacement};
use crate::sync::SpinMutex;
use crate::ui::UiShared;
use crate::{ext4, live_window, system_config, web};

const BUILDER_NAMES_MARKER: &str = "cran-install-names-v1";
const BUILDER_LIST_MARKER: &str = "cran-install-list-v1";
const BUILDER_AUR_MARKER: &str = "cran-install-aur-v1";
const PACKAGE_LIST: &str = "cran-packages-v1";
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
    pub home_notice: Option<String>,
    pub install_block_reason: Option<String>,
    pub active_install: Option<ActiveInstallSnapshot>,
}

type Catalog = Arc<[cranos_runtime::linux_app::Entry]>;

#[derive(Clone, PartialEq, Eq)]
struct BuilderProbeKey {
    catalog: Catalog,
    storage_ready: bool,
    guests_stay_in_folder: bool,
    probe_epoch: u64,
}

#[derive(Clone, PartialEq, Eq)]
struct TargetProbeKey {
    image: String,
    has_explicit_target: bool,
    storage_ready: bool,
    catalog: Catalog,
    probe_epoch: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TargetProbeResult {
    has_aur: bool,
    not_installer_built: bool,
    missing_target_disk: bool,
}

#[derive(Default)]
struct Wanted {
    builder: Option<BuilderProbeKey>,
    target: Option<TargetProbeKey>,
}

struct Probed {
    builder: Option<(BuilderProbeKey, BuilderCapabilities)>,
    target: Option<(TargetProbeKey, TargetProbeResult)>,
}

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
    storage_wait: Option<StorageWait<InstallOptions>>,
    reads: Option<Reads>,
    status_clients: Vec<(HttpClient, Option<Found>)>,
    probe_epoch: u64,
    builder_cache: Option<(BuilderProbeKey, BuilderCapabilities)>,
    target_cache: Option<(TargetProbeKey, TargetProbeResult)>,
    wanted: Wanted,
    last_ui_tick: (u64, u8, u16, u64),
}

impl InstallerState {
    fn package_selected(&mut self) {
        let aur = matches!(self.search.selected, Some((_, PackageSource::Aur)));
        self.target.package_selected(aur);
    }
}

struct Reads {
    job_id: u64,
    package: String,
    started_ns: u64,
    client: Option<HttpClient>,
}

#[derive(Clone, PartialEq, Eq)]
struct Plan {
    out_vol: String,
    home_error: Option<String>,
    needs_storage_service: bool,
    image: String,
    target: Option<ContainerProfile>,
    used: ImageUse,
}

impl Plan {
    fn new(opts: &InstallOptions) -> Result<Self, String> {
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

    fn in_use(&self) -> bool {
        self.target.is_some() || !self.used.programs.is_empty()
    }
}

struct Images {
    builder: cranos_runtime::linux_app::Entry,
    packages: Option<String>,
    aur: bool,
    without_gpu: bool,
}

struct ReadOutcome {
    opts: InstallOptions,
    plan: Plan,
    images: Result<Images, String>,
}

enum Done {
    Read(Box<ReadOutcome>),
    Ended {
        job_id: u64,
        message: String,
        error: Option<String>,
    },
}

static WORK: SpinMutex<Look<Done>> = SpinMutex::new(Look::new());
static INSTALL_ACTIVE: AtomicBool = AtomicBool::new(false);
static INSTALL_POLL_PENDING: AtomicBool = AtomicBool::new(false);

struct ActiveInstall {
    opts: InstallOptions,
    out_vol: String,
    image: String,
    target: Option<ContainerProfile>,
    replaces: ImageReplacement,
    without_gpu: bool,
    session_id: u64,
}

static BUILDER_JOB: AtomicU64 = AtomicU64::new(0);
static BUILDER_SESSION: AtomicU64 = AtomicU64::new(0);
static BUILDER_PROGRESS: AtomicU32 = AtomicU32::new(0);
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

struct FeaturedSpec {
    name: &'static str,
    version: &'static str,
    repo: &'static str,
    source: PackageSource,
    description: &'static str,
    votes: u32,
}

const FEATURED_SPECS: [FeaturedSpec; 8] = [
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

/// Curated daily-driver packages shown before any live search query is typed.
pub fn featured_packages() -> Vec<PackageSearchHit> {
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

pub fn valid_package_name(name: &str) -> bool {
    is_valid_arch_package_name(name)
}

fn percent_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    write_percent_encoded_into(s, &mut out);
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

fn cached_builder_capabilities(catalog: &Catalog) -> (BuilderCapabilities, u64) {
    let storage_ready = crate::storage_bridge::is_service_ready();
    let guests_stay_in_folder = crate::storage_bridge::guests_stay_in_folder();
    let mut st = STATE.lock();
    let probe_epoch = st.probe_epoch;
    if let Some((_, caps)) = st.builder_cache.as_ref().filter(|(known, _)| {
        known.storage_ready == storage_ready
            && known.guests_stay_in_folder == guests_stay_in_folder
            && known.probe_epoch == probe_epoch
            && known.catalog == *catalog
    }) {
        return (caps.clone(), probe_epoch);
    }
    st.wanted.builder = Some(BuilderProbeKey {
        catalog: Arc::clone(catalog),
        storage_ready,
        guests_stay_in_folder,
        probe_epoch,
    });
    (
        BuilderCapabilities {
            presence: BuilderPresence::Unknown,
            ..Default::default()
        },
        probe_epoch,
    )
}

impl Wanted {
    fn is_empty(&self) -> bool {
        self.builder.is_none() && self.target.is_none()
    }
}

fn probe_builder(key: &BuilderProbeKey) -> BuilderCapabilities {
    probe_builder_capabilities_uncached(&key.catalog, key.storage_ready, key.guests_stay_in_folder)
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
        answer_status_clients();
        let Wanted { builder, target } = core::mem::take(&mut STATE.lock().wanted);
        if builder.is_none() && target.is_none() {
            return WORK.lock().is_running();
        }
        look.start(async move {
            let mut probed = Probed {
                builder: None,
                target: None,
            };
            if let Some(key) = builder {
                let caps = read_later(|| probe_builder(&key)).await;
                probed.builder = Some((key, caps));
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

/// Gives a remote client the state after the next look at the images.
pub fn answer_status(client: HttpClient) {
    STATE.lock().status_clients.push((client, None));
}

/// Gives a remote client the packages for its search, together with the state.
pub fn answer_search(
    client: HttpClient,
    query: String,
    hits: Vec<PackageSearchHit>,
    errors: Vec<String>,
) {
    STATE.lock().status_clients.push((
        client,
        Some(Found {
            query,
            hits,
            errors,
        }),
    ));
}

fn answer_status_clients() {
    if STATE.lock().status_clients.is_empty() {
        return;
    }
    let state = snapshot();
    let mut clients = {
        let mut st = STATE.lock();
        if !st.wanted.is_empty() {
            return;
        }
        core::mem::take(&mut st.status_clients)
    };
    let mut buf = String::with_capacity(1024 + state.results.len() * 192);
    let mut status_scratch = String::new();
    let mut err_scratch = String::new();
    for (client, found) in clients.drain(..) {
        buf.clear();
        match found {
            Some(found) => write_snapshot_json_with_found_into(
                &mut buf,
                &state,
                &found,
                &mut status_scratch,
                &mut err_scratch,
            ),
            None => write_snapshot_json_into(&mut buf, &state),
        }
        buf.push('\n');
        client.answer(&buf);
    }
}

struct Found {
    query: String,
    hits: Vec<PackageSearchHit>,
    errors: Vec<String>,
}

fn cached_target_probe(
    image: &str,
    in_use: bool,
    has_explicit_target: bool,
    catalog: &Catalog,
    probe_epoch: u64,
) -> Option<TargetProbeResult> {
    if !in_use {
        return Some(TargetProbeResult::default());
    }
    let storage_ready = crate::storage_bridge::is_service_ready();
    let mut st = STATE.lock();
    if let Some((_, result)) = st.target_cache.as_ref().filter(|(known, _)| {
        known.image == image
            && known.has_explicit_target == has_explicit_target
            && known.storage_ready == storage_ready
            && known.probe_epoch == probe_epoch
            && known.catalog == *catalog
    }) {
        return Some(*result);
    }
    st.wanted.target = Some(TargetProbeKey {
        image: String::from(image),
        has_explicit_target,
        storage_ready,
        catalog: Arc::clone(catalog),
        probe_epoch,
    });
    None
}

fn probe_target(key: &TargetProbeKey) -> TargetProbeResult {
    let out_vol = preferred_native_home_vol();
    let disk = cranos_runtime::linux_app::image_disk(&key.image);
    match GuestDiskFile::open(&disk) {
        Ok(file) if file.service_volume() == Some(&*out_vol) => {
            let has_aur = ext4::read_container_root_file(&disk, PACKAGE_LIST)
                .ok()
                .flatten()
                .is_some_and(|list| package_list_has_aur(&list));
            TargetProbeResult {
                has_aur,
                ..TargetProbeResult::default()
            }
        }
        Ok(_) => TargetProbeResult {
            not_installer_built: true,
            ..TargetProbeResult::default()
        },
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
    home_plan: &HomeVolumePlan,
    persistent_home: bool,
    selected: Option<&(String, PackageSource)>,
    target_container: Option<&str>,
    catalog: &Catalog,
    probe_epoch: u64,
) -> Option<String> {
    let (pkg, source) = selected?;
    let target = match target_container {
        Some(wanted) => match crate::app_registry::install_target_profile(wanted) {
            Ok(profile) => {
                if let Err(reason) = profile.check_can_add_app() {
                    return Some(reason);
                }
                Some(profile)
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
    let Some(probe) = cached_target_probe(&image, in_use, target.is_some(), catalog, probe_epoch)
    else {
        let mut msg = String::with_capacity(18 + image.len());
        write_wrapped_str_into(&mut msg, "CranOS reads ", &image, ".img.");
        return Some(msg);
    };
    if probe.not_installer_built {
        let mut msg = String::with_capacity(64 + image.len());
        write_wrapped_str_into(
            &mut msg,
            "The installer did not build ",
            &image,
            ".img. Add the package on a host.",
        );
        return Some(msg);
    }
    if probe.missing_target_disk {
        let mut msg = String::with_capacity(44 + image.len());
        write_wrapped_str_into(
            &mut msg,
            "Container image ",
            &image,
            ".img was not found on disk.",
        );
        return Some(msg);
    }
    if let Some(reason) = builder_caps.block_reason(
        *source == PackageSource::Aur,
        in_use,
        probe.has_aur,
        !image.starts_with("pkg_"),
    ) {
        return Some(reason);
    }
    if (persistent_home || target.is_none()) && home_plan.preferred.is_none() {
        return Some(home_plan.unavailable_reason());
    }
    None
}

fn sync_install_flags(st: &InstallerState) {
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

/// Returns an allocation-free empty [`InstallerSnapshot`] for non-Installer Settings tabs.
pub fn empty_snapshot() -> InstallerSnapshot {
    InstallerSnapshot {
        query: String::new(),
        searching: false,
        status: String::new(),
        error: None,
        results: Vec::new(),
        selected_pkg: None,
        target_container: None,
        asks_target: false,
        web: true,
        gpu: true,
        audio: true,
        persistent_home: true,
        auto_clipboard: false,
        installing: None,
        builder_available: false,
        builder_notice: None,
        builder_caps: BuilderCapabilities::default(),
        home_notice: None,
        install_block_reason: None,
        active_install: None,
    }
}

pub fn snapshot() -> InstallerSnapshot {
    let catalog = live_window::catalog();
    let (builder_caps, probe_epoch) = cached_builder_capabilities(&catalog);
    let home_plan = home_volume_plan();
    let now_ns = crate::cpu::now_nanos();
    let (selected, target_container, persistent_home) = {
        let st = STATE.lock();
        (
            st.search.selected.clone(),
            st.target.container().map(String::from),
            st.persistent_home,
        )
    };
    let install_block_reason = compute_install_block_reason(
        &builder_caps,
        &home_plan,
        persistent_home,
        selected.as_ref(),
        target_container.as_deref(),
        &catalog,
        probe_epoch,
    );
    let target_home_dir = target_container
        .as_deref()
        .and_then(|wanted| crate::app_registry::install_target_profile(wanted).ok())
        .and_then(|profile| profile.home_dir);
    let home_notice = if let Some(ref dir) = target_home_dir {
        home_plan.explain_home_dir(dir).or_else(|| {
            home_plan
                .preferred
                .is_none()
                .then(|| home_plan.unavailable_reason())
        })
    } else if persistent_home || home_plan.preferred.is_none() {
        home_plan.installer_notice()
    } else {
        None
    };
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
        .map(|job| {
            shown(
                job.job_id,
                &job.package,
                job.stage,
                job.item_count,
                job.started_ns,
            )
        })
        .or_else(|| {
            waits.map(|w| {
                shown(
                    w.job_id,
                    &w.package,
                    InstallStage::StartingStorage,
                    0,
                    w.started_ns,
                )
            })
        })
        .or_else(|| {
            st.reads.as_ref().map(|r| {
                shown(
                    r.job_id,
                    &r.package,
                    InstallStage::Starting,
                    0,
                    r.started_ns,
                )
            })
        });
    InstallerSnapshot {
        query: st.search.query.clone(),
        searching: st.search.searching,
        status: st.search.status.clone(),
        error: st.search.error.clone(),
        results,
        selected_pkg: selected.map(|(name, _)| name),
        target_container,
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
        home_notice,
        install_block_reason,
        active_install,
    }
}

pub fn select_package(name: &str, source: PackageSource) {
    let mut st = STATE.lock();
    if st.search.results.is_empty() && st.search.query.is_empty() {
        let Some(spec) = FEATURED_SPECS
            .iter()
            .find(|s| s.name == name && s.source == source)
        else {
            return;
        };
        let single = [PackageSearchHit {
            name: String::from(spec.name),
            version: String::new(),
            repo: String::new(),
            source: spec.source,
            description: String::new(),
            votes: 0,
        }];
        if st.search.select_ref(name, source, &single, |h, n, s| {
            h.name == n && h.source == s
        }) {
            st.package_selected();
        }
        return;
    }
    if st
        .search
        .select_ref(name, source, &[], |h, n, s| h.name == n && h.source == s)
    {
        st.package_selected();
    }
}

/// Tells the user what an install into `target` changes.
pub fn target_note(target: &ContainerProfile, profiles: &[ContainerProfile]) -> String {
    let is_aur = STATE
        .lock()
        .search
        .selected
        .as_ref()
        .is_some_and(|(_, src)| *src == PackageSource::Aur);
    let others = profiles
        .iter()
        .filter(|p| p.image == target.image && p.id != target.id)
        .map(|p| p.label.as_str());
    let mut note = String::with_capacity(192);
    write_target_note_into(target, others, is_aur, &mut note);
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
    let mut inline = [""; 16];
    let mut n = 0usize;
    let mut spill: Option<Vec<&str>> = None;
    for entry in catalog.iter().filter(|e| e.image() == target.image) {
        let label = entry.label.as_str();
        if let Some(ref mut v) = spill {
            v.push(label);
        } else if n < inline.len() {
            inline[n] = label;
            n += 1;
        } else {
            let mut v = Vec::with_capacity(inline.len() * 2);
            v.extend_from_slice(&inline);
            v.push(label);
            spill = Some(v);
        }
    }
    let programs: &[&str] = match &spill {
        Some(v) => v.as_slice(),
        None => &inline[..n],
    };
    aur_question(package, programs, &target.label)
}

/// Installs the selected package. Returns the message for the person. There is none when the page asks
/// about the container first, see [`TargetChoice::install_pressed`], and while the install reads its images.
pub fn install_selected(confirmed: bool) -> Option<String> {
    let Some(opts) = selected_options() else {
        return Some(String::from("Select an Arch or AUR package first."));
    };
    if !STATE
        .lock()
        .target
        .install_pressed(opts.source == PackageSource::Aur, confirmed)
    {
        return None;
    }
    match start_install(opts, None) {
        Ok(message) => message,
        Err(message) => Some(message),
    }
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
pub async fn fetch_packages_async(query: &str) -> (Vec<PackageSearchHit>, Vec<String>) {
    let encoded = percent_encode(query);
    let mut official_url = String::with_capacity(48 + encoded.len());
    write_prefixed_str_into(
        &mut official_url,
        "https://archlinux.org/packages/search/json/?q=",
        &encoded,
    );
    let mut aur_url = String::with_capacity(48 + encoded.len());
    write_prefixed_str_into(
        &mut aur_url,
        "https://aur.archlinux.org/rpc/v5/search/",
        &encoded,
    );
    let (official_res, aur_res) = cranos_runtime::net_tasks::join2(
        web::fetch_url_async(&official_url, 256 * 1024, 6000),
        web::fetch_url_async(&aur_url, 256 * 1024, 6000),
    )
    .await;

    let mut hits: Vec<PackageSearchHit> = Vec::with_capacity(24);
    let mut errors: Vec<String> = Vec::new();

    match official_res {
        Ok(resp) if resp.status == 200 => {
            scan_arch_official_results(&resp.body, 24, |name, repo, ver, desc| {
                if hits.iter().any(|h| h.name == name) {
                    return;
                }
                hits.push(PackageSearchHit {
                    name: String::from(name),
                    version: String::from(ver),
                    repo: String::from(repo),
                    source: PackageSource::Official,
                    description: String::from(desc),
                    votes: 0,
                });
            });
        }
        Ok(resp) => {
            let mut err = String::with_capacity(20);
            write_api_http_err_into(&mut err, "Arch", resp.status);
            errors.push(err);
        }
        Err(e) => {
            let mut err = String::with_capacity(10 + e.len());
            write_prefixed_str_into(&mut err, "Arch API: ", &e);
            errors.push(err);
        }
    }

    match aur_res {
        Ok(resp) if resp.status == 200 => {
            let mut top_aur: TopAurSlots<12> = TopAurSlots::new();
            scan_aur_rpc_results(&resp.body, 48, |name, ver, desc, votes| {
                if hits.iter().any(|h| h.name == name) {
                    return;
                }
                top_aur.push(name, ver, desc, votes);
            });
            hits.reserve(top_aur.len());
            top_aur.drain_each(|hit| {
                hits.push(PackageSearchHit {
                    name: hit.name,
                    version: hit.version,
                    repo: String::from("aur"),
                    source: PackageSource::Aur,
                    description: hit.description,
                    votes: hit.votes,
                });
            });
        }
        Ok(resp) => {
            let mut err = String::with_capacity(20);
            write_api_http_err_into(&mut err, "AUR", resp.status);
            errors.push(err);
        }
        Err(e) => {
            let mut err = String::with_capacity(9 + e.len());
            write_prefixed_str_into(&mut err, "AUR API: ", &e);
            errors.push(err);
        }
    }

    // Prioritize exact package name match first.
    hits.sort_by_key(|h| {
        let exact = h.name.eq_ignore_ascii_case(query);
        let prefix = starts_with_ascii_ignore_case(&h.name, query);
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
    let found = st.search.finish(search_gen, query, hits, errors, |h| {
        (h.name.clone(), h.source)
    })?;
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

fn start_install(
    opts: InstallOptions,
    client: Option<HttpClient>,
) -> Result<Option<String>, String> {
    if !valid_package_name(&opts.package) {
        let mut err = String::with_capacity(32 + opts.package.len());
        write_installer_invalid_pkg_err_into(&mut err, &opts.package);
        return Err(err);
    }
    {
        let st = STATE.lock();
        let waits = st.storage_wait.as_ref().map(|wait| &wait.package);
        if let Some(package) = waits.or(st.reads.as_ref().map(|reads| &reads.package)) {
            let mut err = String::with_capacity(24 + package.len());
            write_installer_already_installing_err_into(&mut err, package);
            return Err(err);
        }
        if let Some(cur) = st.lifecycle.active() {
            if cur.stage == InstallStage::Cancelling {
                let mut err = String::with_capacity(72 + cur.package.len());
                write_installer_stopping_err_into(&mut err, &cur.package);
                return Err(err);
            }
            let mut err = String::with_capacity(24 + cur.package.len());
            write_installer_already_installing_err_into(&mut err, &cur.package);
            return Err(err);
        }
    }
    let plan = Plan::new(&opts)?;
    let job_id = getrandom::u64()
        .map_err(|_| "no random number for the install")?
        .max(1);
    let (package, started_ns) = (opts.package.clone(), crate::cpu::now_nanos());
    if (plan.in_use() || opts.source == PackageSource::Aur || plan.needs_storage_service)
        && !crate::storage_bridge::is_service_ready()
    {
        crate::tools::start_storage_service_vm()?;
        let mut status = String::with_capacity(56 + package.len());
        write_installer_starting_storage_status_into(&mut status, &package);
        let mut st = STATE.lock();
        st.search.status = status.clone();
        st.search.error = None;
        st.storage_wait = Some(StorageWait {
            job_id,
            package,
            started_ns,
            payload: opts,
        });
        sync_install_flags(&st);
        return Ok(Some(status));
    }
    {
        let mut st = STATE.lock();
        st.reads = Some(Reads {
            job_id,
            package,
            started_ns,
            client,
        });
        sync_install_flags(&st);
    }
    WORK.lock().start(async move {
        let images = read_later(|| read_images(&opts, &plan)).await;
        Done::Read(Box::new(ReadOutcome { opts, plan, images }))
    });
    Ok(None)
}

fn read_images(opts: &InstallOptions, plan: &Plan) -> Result<Images, String> {
    let Plan {
        out_vol,
        image,
        target,
        ..
    } = plan;
    let in_use = plan.in_use();
    let disk = cranos_runtime::linux_app::image_disk(image);
    let packages = match GuestDiskFile::open(&disk) {
        Ok(file) if file.service_volume() == Some(&**out_vol) => {
            if in_use {
                ext4::read_container_root_file(&disk, PACKAGE_LIST)?
            } else {
                None
            }
        }
        // A guest prefers an image from a host build. The installer writes to one folder only.
        Ok(_) => {
            let mut err = String::with_capacity(64 + image.len());
            write_installer_not_built_err_into(&mut err, image);
            return Err(err);
        }
        Err(error) if target.is_some() => return Err(error),
        Err(_) => None,
    };

    let builder = find_pkgbuilder_entry()
        .ok_or("Package builder (pkgbuilder.img) is not installed on this device.")?;
    let builder_disk = builder.disk();
    if GuestDiskFile::open(&builder_disk).is_err() {
        let shown = display_disk_path(Some(&builder_disk));
        let mut err = String::with_capacity(56 + shown.len());
        write_installer_builder_missing_disk_err_into(&mut err, shown);
        return Err(err);
    }
    if (opts.persistent_home || target.is_none())
        && let Some(ref home_error) = plan.home_error
    {
        return Err(home_error.clone());
    }
    // The line of an AUR package has the source `aur` after the name.
    let aur =
        opts.source == PackageSource::Aur || packages.as_deref().is_some_and(package_list_has_aur);
    // A build script of the AUR is foreign code. The storage service must keep it in its folder.
    if aur && !crate::storage_bridge::guests_stay_in_folder() {
        return Err(String::from(
            "STORAGE.CPO is too old for a package from the AUR. Install a new one.",
        ));
    }
    // An older builder ignores the names in the job. It could build the image of another package, or
    // an image without the packages that are there.
    let needed = [
        (in_use, BUILDER_LIST_MARKER),
        (!image.starts_with("pkg_"), BUILDER_NAMES_MARKER),
        (aur, BUILDER_AUR_MARKER),
    ];
    if needed
        .iter()
        .any(|&(need, file)| need && !ext4::container_image_has_root_file(&builder_disk, file))
    {
        return Err(String::from(
            "pkgbuilder.img is too old for this install. Build a new one.",
        ));
    }
    // Without a driver in the builder the new image has none, so its entry must not ask for the GPU.
    let without_gpu =
        opts.gpu && !in_use && !ext4::container_image_has_root_file(&builder_disk, "venus");
    Ok(Images {
        builder,
        packages,
        aur,
        without_gpu,
    })
}

fn start_builder(mut opts: InstallOptions, plan: Plan, images: Images) -> Result<String, String> {
    if Plan::new(&opts)? != plan {
        let mut err = String::with_capacity(72 + opts.package.len());
        write_installer_containers_changed_err_into(&mut err, &opts.package);
        return Err(err);
    }
    let in_use = plan.in_use();
    let Plan {
        out_vol,
        image,
        target,
        used,
        ..
    } = plan;
    let Images {
        builder,
        packages,
        aur,
        without_gpu,
    } = images;
    opts.gpu &= !without_gpu;

    let replaces = ImageReplacement::new(&image_path(&out_vol, &image)).map_err(|e| {
        let mut err = String::with_capacity(20 + opts.package.len() + e.len());
        write_installer_cannot_install_err_into(&mut err, &opts.package, &e);
        err
    })?;
    // The builder repeats this number in its result.
    let job_id = replaces.id();
    // The settings of an existing container replace the choices for a new one.
    let choice = |chosen: bool| chosen && target.is_none();
    let mut job_json = String::with_capacity(256 + packages.as_ref().map_or(0, String::len));
    write_installer_job_json(
        &mut job_json,
        &InstallerJobView {
            job_id,
            package: &opts.package,
            source: opts.source.as_str(),
            image: &image,
            programs: &used.programs,
            add: target.is_some(),
            installed: packages.as_deref(),
            web: choice(opts.web) || used.web,
            gpu: choice(opts.gpu) || used.venus,
            gpu_in_use: used.venus,
            audio: choice(opts.audio) || used.audio,
        },
    );

    // The guest gets no other right from its row in the catalog.
    let mut row = String::with_capacity(
        builder.image().len() + builder.program().len() + builder.label.len() + 8,
    );
    write_installer_builder_row_into(&mut row, builder.image(), builder.program(), &builder.label);
    let mut guest = cranos_runtime::linux_app::parse(row.as_bytes())?
        .pop()
        .ok_or("the pkgbuilder row is empty")?;
    guest.allow_grants = false;
    guest.memory_mib = builder.memory_mib.max(8192);
    guest.vcpus = builder.vcpus.max(4);
    let folder_name = install_folder(job_id);
    let mut host_path = String::with_capacity(out_vol.len() + folder_name.len() + 18);
    write_install_folder_path_into(&mut host_path, &out_vol, &folder_name);
    guest.mounts.push(ContainerMount {
        alias: String::from("pkgout"),
        host_path,
        mode: MountMode::ReadWrite,
    });
    let started = crate::tools::start_builder_guest(
        guest,
        (String::from("open/craninst.json"), job_json.into_bytes()),
        BuilderRun::new(job_id),
    );
    if started.starts_with("error:") {
        let mut err = String::with_capacity(38 + started.len());
        write_prefixed_str_into(&mut err, "Failed to start pkgbuilder container: ", &started);
        return Err(err);
    }
    let session_id = if BUILDER_JOB.load(Ordering::Acquire) == job_id {
        BUILDER_SESSION.load(Ordering::Acquire)
    } else {
        0
    };

    let again = if aur && in_use {
        " It builds the AUR packages of this container again."
    } else {
        ""
    };
    let target_pair = target.as_ref().map(|t| (image.as_str(), t.label.as_str()));
    let place_len = target_pair.map_or(22, |(img, lbl)| img.len() + lbl.len() + 10);
    let mut msg = String::with_capacity(40 + opts.package.len() + place_len + again.len());
    write_installing_status_for_target_into(
        &mut msg,
        &opts.package,
        opts.source.label(),
        target_pair,
        again,
    );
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
    sync_install_flags(&st);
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
            let mut msg = String::with_capacity(24 + package.len());
            write_wrapped_str_into(&mut msg, "Cancelled install of '", &package, "'");
            st.target.install_ended();
            st.search.status = msg.clone();
            sync_install_flags(&st);
            return Ok(msg);
        }
        if let Some(reads) = st.reads.take_if(|reads| reads.job_id == job_id) {
            let mut msg = String::with_capacity(24 + reads.package.len());
            write_wrapped_str_into(&mut msg, "Cancelled install of '", &reads.package, "'");
            st.search.status = msg.clone();
            sync_install_flags(&st);
            drop(st);
            *WORK.lock() = Look::new();
            if let Some(client) = reads.client {
                answer(client, Err(msg.clone()));
            }
            return Ok(msg);
        }
        let res = st.lifecycle.request_cancel(job_id)?;
        let stop_msg = if let CancelDecision::StopBuilder { ref package, .. } = res {
            let mut status = String::with_capacity(28 + package.len());
            write_wrapped_str_into(&mut status, "Cancelling install of '", package, "'...");
            st.search.status = status.clone();
            st.search.error = None;
            Some(status)
        } else {
            None
        };
        (res, stop_msg)
    };
    match decision {
        (
            CancelDecision::StopBuilder {
                job_id,
                package: _,
                payload,
            },
            stop_msg,
        ) => {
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
            Ok(stop_msg.expect("stop_msg populated for StopBuilder"))
        }
        (CancelDecision::AlreadyCancelling { package, .. }, _) => {
            let mut msg = String::with_capacity(36 + package.len());
            write_wrapped_str_into(
                &mut msg,
                "Already cancelling install of '",
                &package,
                "'...",
            );
            Ok(msg)
        }
    }
}

fn home_volume_plan() -> HomeVolumePlan {
    let candidates = system_config::home_volume_candidates();
    plan_home_volumes(&candidates, 0)
}

fn preferred_native_home_vol() -> String {
    home_volume_plan().preferred_vol_or("vol0")
}

fn images_dir(out_vol: &str) -> String {
    let mut out = String::with_capacity(out_vol.len() + 15);
    write_images_dir_into(&mut out, out_vol);
    out
}

fn image_path(out_vol: &str, image: &str) -> String {
    let mut out = String::with_capacity(out_vol.len() + image.len() + 20);
    write_image_path_into(&mut out, out_vol, image);
    out
}

struct ParsedReceipt {
    program: Option<String>,
    label: Option<String>,
}

async fn read_receipt(
    folder: &GuestFolder,
    package: &str,
    job_id: u64,
) -> Result<ParsedReceipt, String> {
    let raw = folder.read_text("CRANINST.OK", 4096).await.map_err(|e| {
        let mut err = String::with_capacity(40 + e.len());
        write_installer_no_result_err_into(&mut err, &e);
        err
    })?;
    let mut program = String::new();
    let mut label = String::new();
    let mut err_buf = String::new();
    match parse_builder_receipt_json(
        &raw,
        package,
        job_id,
        &mut program,
        &mut label,
        &mut err_buf,
    ) {
        BuilderReceiptOutcome::Ok {
            has_program,
            has_label,
        } => Ok(ParsedReceipt {
            program: has_program.then_some(program),
            label: has_label.then_some(label),
        }),
        BuilderReceiptOutcome::BrokenJson => Err(String::from("the builder left a broken result")),
        BuilderReceiptOutcome::WrongInstall => Err(String::from(
            "the builder left the result of another install",
        )),
        BuilderReceiptOutcome::BuildFailed => Err(err_buf),
    }
}

/// Returns `true` when an active install's displayed stage, count, or elapsed second changed.
pub fn poll_progress_ui_tick(now_ns: u64) -> bool {
    if !INSTALL_POLL_PENDING.load(Ordering::Acquire) {
        return false;
    }
    let mut st = STATE.lock();
    let Some(job_id) = st.lifecycle.active().map(|j| j.job_id) else {
        let waits = st
            .storage_wait
            .as_ref()
            .map(|w| (w.job_id, InstallStage::StartingStorage, w.started_ns));
        let reads = || {
            st.reads
                .as_ref()
                .map(|r| (r.job_id, InstallStage::Starting, r.started_ns))
        };
        let tick = waits
            .or_else(reads)
            .map_or((0, 0, 0, 0), |(job_id, stage, started_ns)| {
                (
                    job_id,
                    stage as u8,
                    0,
                    now_ns.saturating_sub(started_ns) / 1_000_000_000,
                )
            });
        return core::mem::replace(&mut st.last_ui_tick, tick) != tick;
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

fn show_start(started: Result<String, String>, client: Option<HttpClient>) -> Option<String> {
    if let Some(client) = client {
        answer(client, started);
        return None;
    }
    Some(started.unwrap_or_else(|error| {
        let mut st = STATE.lock();
        st.search.status = String::new();
        st.search.error = Some(error.clone());
        error
    }))
}

/// Goes on with the install: the storage service, the look at the images, the builder guest and the end.
/// The end either discards a cancelled build, also with a result of the builder, or moves the new image
/// into place and updates `LINUX.CFG` and the launcher. Returns a message for the person.
pub fn poll_install_completion() -> Option<String> {
    if !INSTALL_POLL_PENDING.load(Ordering::Acquire) {
        return None;
    }
    let ready = crate::storage_bridge::is_service_ready();
    let running = crate::tools::is_storage_service_running();
    let step = {
        let mut st = STATE.lock();
        let step = StorageWait::step(
            &mut st.storage_wait,
            ready,
            running,
            crate::cpu::now_nanos(),
        );
        sync_install_flags(&st);
        step
    };
    let started = match step {
        StorageWaitStep::Wait => None,
        StorageWaitStep::Install(opts) => start_install(opts, None).transpose(),
        StorageWaitStep::Failed(error) => Some(Err(error)),
    };
    if let Some(started) = started {
        if started.is_err() {
            STATE.lock().target.install_ended();
        }
        return show_start(started, None);
    }
    let mut work = WORK.lock();
    if work.is_running() {
        let done = work.poll()?;
        drop(work);
        return match done {
            Done::Read(read) => {
                let ReadOutcome { opts, plan, images } = *read;
                let client = {
                    let mut st = STATE.lock();
                    let client = st.reads.take().and_then(|reads| reads.client);
                    sync_install_flags(&st);
                    client
                };
                show_start(
                    images.and_then(|images| start_builder(opts, plan, images)),
                    client,
                )
            }
            Done::Ended {
                job_id,
                message,
                error,
            } => {
                let mut st = STATE.lock();
                let _ = st.lifecycle.finish_cleanup(job_id);
                st.target.install_ended();
                st.target_cache = None;
                st.search.status = message.clone();
                st.search.error = error;
                sync_install_flags(&st);
                Some(match &st.search.error {
                    Some(error) => {
                        let mut out = String::with_capacity(16 + error.len());
                        write_prefixed_str_into(&mut out, "Install failed: ", error);
                        out
                    }
                    None => message,
                })
            }
        };
    }
    let decision = {
        let mut st = STATE.lock();
        let Some(job_id) = st.lifecycle.active().map(|j| j.job_id) else {
            let idle =
                st.storage_wait.is_none() && st.reads.is_none() && st.last_ui_tick == (0, 0, 0, 0);
            if idle {
                INSTALL_ACTIVE.store(false, Ordering::Release);
                INSTALL_POLL_PENDING.store(false, Ordering::Release);
            }
            return None;
        };
        let running = BUILDER_JOB.load(Ordering::Acquire) == job_id;
        if running {
            let (stage, count) = unpack_progress(BUILDER_PROGRESS.load(Ordering::Acquire));
            st.lifecycle.update_progress(job_id, stage, count);
        }
        let aborted = BUILDER_ABORTED_JOB.load(Ordering::Acquire) == job_id;
        st.lifecycle.poll_exit(running, aborted)
    };
    match decision {
        ExitDecision::Wait => {}
        ExitDecision::CleanUpCancelled {
            job_id,
            package,
            payload,
        } => work.start(async move {
            remove_install_folders(&payload.out_vol).await;
            let mut message = String::with_capacity(24 + package.len());
            write_wrapped_str_into(&mut message, "Cancelled install of '", &package, "'");
            Done::Ended {
                job_id,
                message,
                error: None,
            }
        }),
        ExitDecision::Publish { job_id, payload } => work.start(async move {
            let result = finish_install(&payload).await;
            remove_install_folders(&payload.out_vol).await;
            let (message, error) = match result {
                Ok(message) => (message, None),
                Err(error) => {
                    let mut msg = String::with_capacity(24 + payload.opts.package.len());
                    write_wrapped_str_into(
                        &mut msg,
                        "Install failed for '",
                        &payload.opts.package,
                        "'",
                    );
                    (msg, Some(error))
                }
            };
            Done::Ended {
                job_id,
                message,
                error,
            }
        }),
    }
    None
}

async fn finish_install(active: &ActiveInstall) -> Result<String, String> {
    let ActiveInstall {
        opts,
        out_vol,
        image,
        target,
        replaces,
        without_gpu,
        session_id: _,
    } = active;
    let folder_name = install_folder(replaces.id());
    let mut path = String::with_capacity(out_vol.len() + folder_name.len() + 18);
    write_install_folder_path_into(&mut path, out_vol, &folder_name);
    let folder = GuestFolder::new(out_vol, path);
    let receipt = read_receipt(&folder, &opts.package, replaces.id()).await?;
    // A dictionary has no application, so the catalog gets no entry.
    let app = match receipt.program.as_deref().unwrap_or(&opts.package) {
        "" => None,
        program => {
            let label = receipt.label.as_deref().unwrap_or(&opts.package);
            let (program, label) = package_app(&opts.package, program, label)?;
            let new_container_entry = match target {
                Some(target) => {
                    target.check_can_add_app()?;
                    None
                }
                None => Some(new_entry(opts, out_vol, image, &program, &label)?),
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
        format_catalog(&next).map_err(|e| {
            let mut err = String::with_capacity(40 + e.len());
            write_installer_cfg_reject_err_into(&mut err, e);
            err
        })?;
    }
    // The new image has the programs of all entries that use the old one. The entries work before
    // and after the move, so a power loss needs no repair.
    let mut img_file = String::with_capacity(image.len() + 4);
    write_suffixed_str_into(&mut img_file, image, ".img");
    folder
        .publish(&img_file, &image_path(out_vol, image))
        .await?;
    let Some((program, label, entry)) = app else {
        let mut ok = String::with_capacity(56 + opts.package.len() + image.len());
        write_installer_added_no_app_ok_into(&mut ok, &opts.package, image);
        return Ok(ok);
    };
    let done = match target {
        Some(target) => {
            let added = system_config::register_installed_in_container(target, &program, &label)
                .map_err(|e| {
                    let mut err = String::with_capacity(48 + image.len() + e.len());
                    write_installer_cfg_update_failed_err_into(&mut err, image, &e);
                    err
                })?;
            join_container_profile(
                &added.profile_id,
                &target.image,
                &program,
                matches!(added.installed, InstalledEntry::Added(_)),
            )
            .map_err(|e| {
                let mut err =
                    String::with_capacity(52 + program.len() + target.label.len() + e.len());
                write_installer_not_in_container_err_into(&mut err, &program, &target.label, &e);
                err
            })?;
            added.installed
        }
        None => system_config::register_installed_entry(
            entry.expect("new container install must construct a catalog entry"),
        )
        .map_err(|e| {
            let mut err = String::with_capacity(48 + image.len() + e.len());
            write_installer_cfg_update_failed_err_into(&mut err, image, &e);
            err
        })?,
    };
    // The author of an AUR package chooses the label.
    let aur_pkg = matches!(opts.source, PackageSource::Aur).then_some(opts.package.as_str());
    let (done_label, kept) = match &done {
        InstalledEntry::Added(label) => (label.as_str(), false),
        InstalledEntry::Kept(label) => (label.as_str(), true),
    };
    let mut notice = String::with_capacity(96 + done_label.len() + opts.package.len());
    write_install_complete_notice_into(&mut notice, done_label, aur_pkg, kept, *without_gpu);
    Ok(notice)
}

fn new_entry(
    opts: &InstallOptions,
    out_vol: &str,
    image: &str,
    program: &str,
    label: &str,
) -> Result<cranos_runtime::linux_app::Entry, String> {
    let mut row =
        String::with_capacity(image.len() + program.len() + label.len() + out_vol.len() + 64);
    write_installer_catalog_row_into(
        &mut row,
        &InstallerCatalogRowSpec {
            image,
            program,
            label,
            out_vol,
            web: opts.web,
            audio: opts.audio,
            gpu: opts.gpu,
            auto_clipboard: opts.auto_clipboard,
            persistent_home: opts.persistent_home,
        },
    );
    cranos_runtime::linux_app::parse(row.as_bytes())?
        .pop()
        .ok_or_else(|| String::from("empty catalog row"))
}

async fn remove_install_folders(out_vol: &str) {
    let images = images_dir(out_vol);
    let list = read_later(|| crate::storage_bridge::try_list_dir_live(&images)).await;
    let Some(Ok(entries)) = list else {
        return;
    };
    let mut path = String::with_capacity(images.len() + 32);
    for entry in entries
        .iter()
        .filter(|e| e.is_dir && is_install_folder(&e.name))
    {
        write_joined2_into(&mut path, &images, "/", &entry.name);
        if let Err(error) = GuestFolder::new(out_vol, path.clone())
            .remove(MAX_LEFT_FILES)
            .await
        {
            crate::kprintln!("[installer] cannot remove {path}: {error}");
        }
    }
}

fn join_container_profile(
    profile_id: &str,
    image: &str,
    program: &str,
    added: bool,
) -> Result<(), String> {
    let assigned = ContainerTarget::Assigned(String::from(profile_id));
    let Some(mut app) = crate::app_registry::find_linux_install_app(image, program) else {
        let mut err = String::with_capacity(30 + program.len());
        write_prefixed_str_into(&mut err, "the launcher has no entry for ", program);
        return Err(err);
    };
    if system_config::joins_container_app(&app, &assigned, added) {
        app.container_target = assigned;
        system_config::apply_change(system_config::ConfigChange::UpsertApp(app))?;
        crate::app_registry::refresh();
    }
    Ok(())
}

/// Starts the install of a remote client.
pub fn http_install(client: HttpClient, payload: &str) {
    let started = parse_install(payload).and_then(|opts| start_install(opts, Some(client)));
    if let Some(started) = started.transpose() {
        answer(client, started);
    }
}

fn parse_install(payload: &str) -> Result<InstallOptions, String> {
    let spec = parse_installer_request_json(payload)?;
    Ok(InstallOptions {
        package: spec.package.into_owned(),
        source: spec
            .source
            .as_deref()
            .and_then(PackageSource::parse)
            .unwrap_or(PackageSource::Official),
        target_container: spec.target_container.map(alloc::borrow::Cow::into_owned),
        web: spec.web,
        gpu: spec.gpu,
        audio: spec.audio,
        persistent_home: spec.persistent_home,
        auto_clipboard: spec.auto_clipboard,
    })
}

fn answer(client: HttpClient, started: Result<String, String>) {
    match started {
        Ok(message) => {
            let mut body = String::with_capacity(28 + message.len());
            write_json_ok_message_line(&mut body, &message);
            client.answer(&body);
        }
        Err(error) => {
            let mut body = String::with_capacity(28 + error.len());
            write_json_err_message_line(&mut body, &error);
            client.answer_status("400 Bad Request", &body);
        }
    }
}

fn write_snapshot_json_with_found_into(
    out: &mut String,
    s: &InstallerSnapshot,
    found: &Found,
    status_scratch: &mut String,
    err_scratch: &mut String,
) {
    let active_install = s.active_install.as_ref().map(|a| ActiveInstallView {
        job_id: a.job_id,
        package: &a.package,
        stage: a.stage,
        item_count: a.item_count,
        elapsed_secs: a.elapsed_secs,
        can_cancel: a.can_cancel,
        description: &a.description,
    });
    if found.query.is_empty() {
        write_installer_snapshot_json(
            out,
            InstallerSnapshotView {
                query: "",
                searching: false,
                status: "Showing featured Arch & AUR packages",
                error: None,
                selected_pkg: s.selected_pkg.as_deref(),
                target_container: s.target_container.as_deref(),
                asks_target: s.asks_target,
                web: s.web,
                gpu: s.gpu,
                audio: s.audio,
                persistent_home: s.persistent_home,
                auto_clipboard: s.auto_clipboard,
                installing: s.installing.as_deref(),
                builder_available: s.builder_available,
                builder_notice: s.builder_notice.as_deref(),
                builder_caps: &s.builder_caps,
                home_notice: s.home_notice.as_deref(),
                install_block_reason: s.install_block_reason.as_deref(),
                active_install,
                results: FEATURED_SPECS.iter().map(|spec| InstallerHitView {
                    name: spec.name,
                    version: spec.version,
                    repo: spec.repo,
                    source: spec.source.as_str(),
                    description: spec.description,
                    votes: spec.votes,
                }),
            },
        );
    } else {
        write_installer_found_status_into(status_scratch, found.hits.len(), &found.query);
        let error = if found.errors.is_empty() {
            None
        } else {
            write_joined_slice_into(err_scratch, &found.errors, "; ");
            Some(err_scratch.as_str())
        };
        write_installer_snapshot_json(
            out,
            InstallerSnapshotView {
                query: &found.query,
                searching: false,
                status: status_scratch,
                error,
                selected_pkg: s.selected_pkg.as_deref(),
                target_container: s.target_container.as_deref(),
                asks_target: s.asks_target,
                web: s.web,
                gpu: s.gpu,
                audio: s.audio,
                persistent_home: s.persistent_home,
                auto_clipboard: s.auto_clipboard,
                installing: s.installing.as_deref(),
                builder_available: s.builder_available,
                builder_notice: s.builder_notice.as_deref(),
                builder_caps: &s.builder_caps,
                home_notice: s.home_notice.as_deref(),
                install_block_reason: s.install_block_reason.as_deref(),
                active_install,
                results: found.hits.iter().map(|h| InstallerHitView {
                    name: &h.name,
                    version: &h.version,
                    repo: &h.repo,
                    source: h.source.as_str(),
                    description: &h.description,
                    votes: h.votes,
                }),
            },
        );
    }
}

fn write_snapshot_json_into(out: &mut String, s: &InstallerSnapshot) {
    let active_install = s.active_install.as_ref().map(|a| ActiveInstallView {
        job_id: a.job_id,
        package: &a.package,
        stage: a.stage,
        item_count: a.item_count,
        elapsed_secs: a.elapsed_secs,
        can_cancel: a.can_cancel,
        description: &a.description,
    });
    write_installer_snapshot_json(
        out,
        InstallerSnapshotView {
            query: &s.query,
            searching: s.searching,
            status: &s.status,
            error: s.error.as_deref(),
            selected_pkg: s.selected_pkg.as_deref(),
            target_container: s.target_container.as_deref(),
            asks_target: s.asks_target,
            web: s.web,
            gpu: s.gpu,
            audio: s.audio,
            persistent_home: s.persistent_home,
            auto_clipboard: s.auto_clipboard,
            installing: s.installing.as_deref(),
            builder_available: s.builder_available,
            builder_notice: s.builder_notice.as_deref(),
            builder_caps: &s.builder_caps,
            home_notice: s.home_notice.as_deref(),
            install_block_reason: s.install_block_reason.as_deref(),
            active_install,
            results: s.results.iter().map(|h| InstallerHitView {
                name: &h.name,
                version: &h.version,
                repo: &h.repo,
                source: h.source.as_str(),
                description: &h.description,
                votes: h.votes,
            }),
        },
    );
}
