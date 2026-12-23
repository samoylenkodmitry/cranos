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
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::app_model::{
    ContainerProfile, ContainerTarget, install_target, joins_container, matches_linux_install,
};
use cranos_runtime::linux_app::{
    InstalledEntry, format_catalog, install_folder, is_install_folder, package_app, package_image,
    plan_install, register_install,
};
use cranos_runtime::net_tasks::DesktopSearchState;
use cranos_runtime::vfs_bridge::{ContainerMount, MountMode};

use crate::storage_bridge::GuestFolder;
use crate::svm_mmio::{GuestDiskFile, ImageReplacement};
use crate::sync::SpinMutex;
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstallerSnapshot {
    pub query: String,
    pub searching: bool,
    pub status: String,
    pub error: Option<String>,
    pub results: Vec<PackageSearchHit>,
    pub selected_pkg: Option<String>,
    pub target_container: Option<String>,
    pub web: bool,
    pub gpu: bool,
    pub audio: bool,
    pub persistent_home: bool,
    pub auto_clipboard: bool,
    pub installing: Option<String>,
    pub builder_available: bool,
}

struct InstallerState {
    search: DesktopSearchState<PackageSearchHit, PackageSource>,
    target_container: Option<String>,
    web: bool,
    gpu: bool,
    audio: bool,
    persistent_home: bool,
    auto_clipboard: bool,
    active: Option<Arc<ActiveInstall>>,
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
}

/// The job of the builder guest, or 0. A job number is random and never 0.
static BUILDER_JOB: AtomicU64 = AtomicU64::new(0);

/// The builder guest holds this value while it runs.
pub struct BuilderRun(u64);

impl BuilderRun {
    fn new(job_id: u64) -> Self {
        BUILDER_JOB.store(job_id, Ordering::Release);
        Self(job_id)
    }
}

impl Drop for BuilderRun {
    fn drop(&mut self) {
        let _ = BUILDER_JOB.compare_exchange(self.0, 0, Ordering::AcqRel, Ordering::Acquire);
    }
}

static STATE: SpinMutex<InstallerState> = SpinMutex::new(InstallerState {
    search: DesktopSearchState::new(),
    target_container: None,
    web: true,
    gpu: true,
    audio: true,
    persistent_home: true,
    auto_clipboard: false,
    active: None,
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

pub fn snapshot() -> InstallerSnapshot {
    let builder_available = find_pkgbuilder_entry().is_some();
    let st = STATE.lock();
    let results = st.search.visible_results(featured_packages);
    InstallerSnapshot {
        query: st.search.query.clone(),
        searching: st.search.searching,
        status: st.search.status.clone(),
        error: st.search.error.clone(),
        results,
        selected_pkg: st.search.selected.as_ref().map(|(name, _)| name.clone()),
        target_container: st.target_container.clone(),
        web: st.web,
        gpu: st.gpu,
        audio: st.audio,
        persistent_home: st.persistent_home,
        auto_clipboard: st.auto_clipboard,
        installing: st.active.as_ref().map(|a| a.opts.package.clone()),
        builder_available,
    }
}

pub fn select_package(name: &str, source: PackageSource) {
    STATE
        .lock()
        .search
        .select(name, source, featured_packages, |h, n, s| {
            h.name == n && h.source == s
        });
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
    if !target.shared {
        note.push_str(" The application gets its own session and its own home.");
    } else if target.home_dir.is_some() {
        note.push_str(" The applications of this container use one home.");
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
    st.target_container = profile_id;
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

pub fn selected_options() -> Option<InstallOptions> {
    let st = STATE.lock();
    let (pkg, source) = st.search.selected.as_ref()?;
    Some(InstallOptions {
        package: pkg.clone(),
        source: *source,
        target_container: st.target_container.clone(),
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
    STATE
        .lock()
        .search
        .finish(search_gen, query, hits, errors, |h| {
            (h.name.clone(), h.source)
        })
}

fn find_pkgbuilder_entry() -> Option<cranos_runtime::linux_app::Entry> {
    live_window::catalog()
        .iter()
        .find(|e| e.image() == "pkgbuilder" || e.program() == "pkgbuilder")
        .cloned()
}

/// Starts the builder guest for a package. [`poll_install_completion`] finishes the install.
pub fn start_install(mut opts: InstallOptions) -> Result<String, String> {
    if !valid_package_name(&opts.package) {
        return Err(format!("Invalid Arch/AUR package name '{}'", opts.package));
    }
    let target = match opts.target_container.as_deref() {
        Some(wanted) => Some(install_target(&crate::app_registry::snapshot().0, wanted)?.clone()),
        None => None,
    };
    let added = target.as_ref().map(|t| t.added_entry("app", "App", &homes_dir())).transpose()?;
    let image = target.as_ref().map_or_else(|| package_image(&opts.package), |t| t.image.clone());
    let used = plan_install(&live_window::catalog(), &image, added.as_ref())?;
    // A new build keeps the packages of an image that a container uses.
    let in_use = target.is_some() || !used.programs.is_empty();
    if (in_use || opts.source == PackageSource::Aur) && !crate::storage_bridge::is_service_ready() {
        crate::tools::start_storage_service_vm()?;
        return Err(String::from("The storage service starts now. Install again in a few seconds."));
    }
    let out_vol = preferred_native_home_vol();
    let disk = format!("vol0:/cranos/{image}.img");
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
        .ok_or("LINUX.CFG has no pkgbuilder container. Build pkgbuilder.img on a host first.")?;
    // The line of an AUR package has the source `aur` after the name.
    let from_aur = |list: &String| list.lines().any(|l| l.split_whitespace().nth(1) == Some("aur"));
    let aur = opts.source == PackageSource::Aur || packages.as_ref().is_some_and(from_aur);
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
    let disk = builder.disk();
    if needed.iter().any(|&(need, file)| need && !ext4::container_image_has_root_file(&disk, file)) {
        return Err(String::from("pkgbuilder.img is too old for this install. Build a new one."));
    }
    // Without a driver in the builder the new image has none, so its entry must not ask for the GPU.
    let without_gpu = opts.gpu && !in_use && !ext4::container_image_has_root_file(&disk, "venus");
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

    let place = target.as_ref().map_or_else(
        || String::from("new isolated container"),
        |t| format!("{image}.img of '{}'", t.label),
    );
    let again = if aur && in_use { " It builds the AUR packages of this container again." } else { "" };
    let msg = format!("Installing '{}' ({}) into {place}...{again}", opts.package, opts.source.label());
    let mut st = STATE.lock();
    st.active = Some(Arc::new(ActiveInstall { opts, out_vol, image, target, replaces, without_gpu }));
    st.search.status = msg.clone();
    st.search.error = None;
    Ok(msg)
}

fn preferred_native_home_vol() -> String {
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

/// Waits for the end of the builder guest. Then it moves the new image into place and adds it to
/// `LINUX.CFG` and the launcher.
pub fn poll_install_completion() -> Option<String> {
    let active = STATE.lock().active.clone()?;
    if active.replaces.id() == BUILDER_JOB.load(Ordering::Acquire) {
        return None;
    }
    let result = finish_install(&active);
    remove_install_folders(&active.out_vol);
    let mut st = STATE.lock();
    st.active = None;
    let msg = match result {
        Ok(msg) => {
            st.search.error = None;
            st.search.status = msg.clone();
            msg
        }
        Err(error) => {
            st.search.status = format!("Install failed for '{}'", active.opts.package);
            let msg = format!("Install failed: {error}");
            st.search.error = Some(error);
            msg
        }
    };
    Some(msg)
}

fn finish_install(active: &ActiveInstall) -> Result<String, String> {
    let ActiveInstall { opts, out_vol, image, target, replaces, without_gpu } = active;
    let path = format!("{}/{}", images_dir(out_vol), install_folder(replaces.id()));
    let folder = GuestFolder::new(out_vol, path);
    let receipt = read_receipt(&folder, &opts.package, replaces.id())?;
    // A dictionary has no application, so the catalog gets no entry.
    let app = match receipt["program"].as_str().unwrap_or(&opts.package) {
        "" => None,
        program => {
            let label = receipt["label"].as_str().unwrap_or(&opts.package);
            let (program, label) = package_app(&opts.package, program, label)?;
            let entry = match target {
                Some(target) => target.added_entry(&program, &label, &homes_dir())?,
                None => new_entry(opts, image, &program, &label)?,
            };
            Some((program, entry))
        }
    };
    if let Some((_, entry)) = &app {
        // A full catalog must stop the install before the image changes.
        let mut next = live_window::catalog().to_vec();
        register_install(&mut next, entry.clone());
        format_catalog(&next).map_err(|e| format!("LINUX.CFG cannot take the new entry: {e}"))?;
    }
    // The new image has the programs of all entries that use the old one. The entries work before
    // and after the move, so a power loss needs no repair.
    folder.publish(&format!("{image}.img"), &image_path(out_vol, image))?;
    let Some((program, entry)) = app else {
        return Ok(format!("Added '{}' to {image}.img. It has no application of its own.", opts.package));
    };
    let done = system_config::register_installed_entry(entry)
        .map_err(|e| format!("Built '{image}.img' but LINUX.CFG update failed: {e}"))?;
    if let Some(target) = target.as_ref().filter(|t| t.shared) {
        join_container(target, &program, matches!(done, InstalledEntry::Added(_)))
            .map_err(|e| format!("'{program}' is not in the container '{}' yet: {e}. Install again.", target.label))?;
    }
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

/// Assigns the application to a shared container. The catalog names a container after its image and
/// group, so a container with a name from the user needs a saved choice.
fn join_container(target: &ContainerProfile, program: &str, added: bool) -> Result<(), String> {
    let assigned = ContainerTarget::Assigned(target.id.clone());
    let Some(mut app) =
        crate::app_registry::snapshot().1.into_iter().find(|a| matches_linux_install(a, &target.image, program))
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
    let s = snapshot();
    format_snapshot_json(&s)
}

/// Formats a read-only `GET /apps/search` response without mutating desktop search state.
pub fn http_search_json(
    query: &str,
    hits: &[PackageSearchHit],
    errors: &[String],
) -> String {
    let mut s = snapshot();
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
    serde_json::json!({
        "query": s.query,
        "searching": s.searching,
        "status": s.status,
        "error": s.error,
        "installing": s.installing,
        "builder_available": s.builder_available,
        "options": {
            "target_container": s.target_container,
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
