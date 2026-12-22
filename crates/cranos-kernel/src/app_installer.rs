//! Self-service Arch Linux Official & AUR App Installer for CranOS.
//!
//! Searches live Arch official repositories (`archlinux.org/packages/search/json/`) and
//! AUR RPC v5 (`aur.archlinux.org/rpc/v5/search/`) directly from bare-metal CranOS over
//! TLS 1.3 (`crate::web::fetch_url`), then dispatches a disposable `pkgbuilder` container
//! (with writable `/vol0/cranos` access via `storage-service`) to package either a new
//! isolated container image or add the package to an existing user-selected container,
//! and hot-reloads `LINUX.CFG`.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::linux_app::{InstalledEntry, package_image, plan_install};

use crate::svm_mmio::ImageReplacement;
use crate::sync::SpinMutex;
use crate::{ext4, fat32, live_window, system_config, web};

/// `build_pkgbuilder.py` adds this file with a `pkgbuilder.sh` that obeys the names in a job.
const BUILDER_NAMES_MARKER: &str = "cran-install-names-v1";
pub const INSTALL_JOB_ESP_PATH: &str = "/esp/CRANINST.JSN";
pub const INSTALL_DONE_ESP_PATH: &str = "/esp/CRANINST.OK";
pub const INSTALL_DONE_VOL_PATH: &str = "/vol0/cranos/CRANINST.OK";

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
    query: String,
    status: String,
    error: Option<String>,
    results: Vec<PackageSearchHit>,
    selected_pkg: Option<String>,
    selected_source: PackageSource,
    target_container: Option<String>,
    web: bool,
    gpu: bool,
    audio: bool,
    persistent_home: bool,
    auto_clipboard: bool,
    installing: Option<InstallOptions>,
    active_out_vol: String,
    active_job_id: u64,
}

static STATE: SpinMutex<InstallerState> = SpinMutex::new(InstallerState {
    query: String::new(),
    status: String::new(),
    error: None,
    results: Vec::new(),
    selected_pkg: None,
    selected_source: PackageSource::Official,
    target_container: None,
    web: true,
    gpu: true,
    audio: true,
    persistent_home: true,
    auto_clipboard: false,
    installing: None,
    active_out_vol: String::new(),
    active_job_id: 0,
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
    let results = if st.results.is_empty() && st.query.is_empty() {
        featured_packages()
    } else {
        st.results.clone()
    };
    InstallerSnapshot {
        query: st.query.clone(),
        searching: false,
        status: st.status.clone(),
        error: st.error.clone(),
        results,
        selected_pkg: st.selected_pkg.clone(),
        target_container: st.target_container.clone(),
        web: st.web,
        gpu: st.gpu,
        audio: st.audio,
        persistent_home: st.persistent_home,
        auto_clipboard: st.auto_clipboard,
        installing: st.installing.as_ref().map(|i| i.package.clone()),
        builder_available,
    }
}

pub fn select_package(name: &str, source: PackageSource) {
    let mut st = STATE.lock();
    st.selected_pkg = Some(String::from(name));
    st.selected_source = source;
    st.error = None;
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
    let pkg = st.selected_pkg.as_ref()?.clone();
    Some(InstallOptions {
        package: pkg,
        source: st.selected_source,
        target_container: st.target_container.clone(),
        web: st.web,
        gpu: st.gpu,
        audio: st.audio,
        persistent_home: st.persistent_home,
        auto_clipboard: st.auto_clipboard,
    })
}

/// Queries live Arch Official JSON API and AUR RPC v5 directly over bare-metal TLS 1.3.
pub fn search_packages(raw_query: &str) -> Result<Vec<PackageSearchHit>, String> {
    let query = raw_query.trim();
    if query.is_empty() {
        let feat = featured_packages();
        let mut st = STATE.lock();
        st.query.clear();
        st.results = feat.clone();
        st.status = String::from("Showing featured Arch & AUR packages");
        st.error = None;
        return Ok(feat);
    }
    if query.len() > 64 {
        return Err(String::from("Search query too long"));
    }
    let encoded = percent_encode(query);
    let mut hits: Vec<PackageSearchHit> = Vec::new();
    let mut errors: Vec<String> = Vec::new();

    // 1. Arch Linux Official Repositories JSON API
    let official_url = format!("https://archlinux.org/packages/search/json/?q={encoded}");
    match web::fetch_url(&official_url, 256 * 1024, 6000) {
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

    // 2. AUR RPC v5 Search API
    let aur_url = format!("https://aur.archlinux.org/rpc/v5/search/{encoded}");
    match web::fetch_url(&aur_url, 256 * 1024, 6000) {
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

    let mut st = STATE.lock();
    st.query = String::from(query);
    st.results = hits.clone();
    if let Some(first) = hits.first() {
        st.selected_pkg = Some(first.name.clone());
        st.selected_source = first.source;
    }
    if hits.is_empty() && !errors.is_empty() {
        let msg = errors.join("; ");
        st.error = Some(msg.clone());
        st.status = String::from("Search failed");
        return Err(msg);
    }
    st.error = if errors.is_empty() {
        None
    } else {
        Some(errors.join("; "))
    };
    st.status = format!("Found {} Arch/AUR package(s) for '{}'", hits.len(), query);
    Ok(hits)
}

fn find_pkgbuilder_entry() -> Option<usize> {
    let cat = live_window::catalog();
    cat.iter()
        .position(|e| e.image() == "pkgbuilder" || e.program() == "pkgbuilder")
}

/// Stages an Arch/AUR container package build job on ESP and launches the disposable
/// `pkgbuilder` container so the new app image is built and registered live into `LINUX.CFG`.
pub fn start_install(opts: InstallOptions) -> Result<String, String> {
    if !valid_package_name(&opts.package) {
        return Err(format!("Invalid Arch/AUR package name '{}'", opts.package));
    }
    let image = package_image(&opts.package);
    let used = plan_install(&live_window::catalog(), &image)?;
    let needs_names = used.program.is_some() || !image.starts_with("pkg_");
    let out_vol = preferred_native_home_vol();
    let replaces = ImageReplacement::new(&format!("/{out_vol}/cranos/images/{image}.img"))
        .map_err(|e| format!("Cannot install '{}': {e}", opts.package))?;
    let job_id = replaces.id();
    let target_profile = opts.target_container.as_deref().and_then(|pid| {
        crate::app_registry::snapshot()
            .0
            .into_iter()
            .find(|p| p.id == pid || p.image == pid)
    });
    let target_image = target_profile.as_ref().map(|p| p.image.clone());
    let target_label = target_profile.as_ref().map(|p| p.label.clone());
    let job = serde_json::json!({
        "job_id": job_id,
        "package": opts.package,
        "source": opts.source.as_str(),
        "image": image,
        "program": used.program,
        "target_container": opts.target_container,
        "target_image": target_image,
        "web": opts.web || used.web,
        "gpu": opts.gpu || used.venus,
        "gpu_in_use": used.venus,
        "audio": opts.audio || used.audio,
        "persistent_home": opts.persistent_home,
        "auto_clipboard": opts.auto_clipboard,
    });
    let payload = job.to_string();
    let Some(builder_idx) = find_pkgbuilder_entry() else {
        let _ = fat32::write_file_safe(INSTALL_JOB_ESP_PATH, payload.as_bytes());
        let mut st = STATE.lock();
        st.status = format!(
            "Job staged for '{}' — stage pkgbuilder.img in /cranos to build inside CranOS",
            opts.package
        );
        st.error = Some(String::from(
            "pkgbuilder container not present in LINUX.CFG yet",
        ));
        return Err(String::from(
            "pkgbuilder container not found in LINUX.CFG (job written to /esp/CRANINST.JSN)",
        ));
    };

    let mut builder_entry = live_window::catalog()
        .get(builder_idx)
        .cloned()
        .ok_or_else(|| String::from("pkgbuilder catalog entry missing"))?;
    // An older builder ignores the image and program names in the job. It could replace the image
    // of another package, or build an image without the program of the existing entry.
    if needs_names && !ext4::container_image_has_root_file(&builder_entry.disk(), BUILDER_NAMES_MARKER) {
        return Err(String::from("pkgbuilder.img is too old for this install. Build a new one."));
    }
    // The builder falls back to this file, so a refused job must not reach it.
    let _ = fat32::write_file_safe(INSTALL_JOB_ESP_PATH, payload.as_bytes());
    // The job numbers start again at each boot, so an old receipt could match this job.
    clear_receipts(&out_vol);
    builder_entry.memory_mib = builder_entry.memory_mib.max(8192);
    builder_entry.vcpus = builder_entry.vcpus.max(4);
    builder_entry
        .mounts
        .retain(|m| m.alias != "cranos" && m.alias != "pkgout" && m.alias != "esp");
    builder_entry.mounts.push(cranos_runtime::vfs_bridge::ContainerMount {
        alias: String::from("pkgout"),
        host_path: format!("/{out_vol}/cranos/images"),
        mode: cranos_runtime::vfs_bridge::MountMode::ReadWrite,
    });
    builder_entry.mounts.push(cranos_runtime::vfs_bridge::ContainerMount {
        alias: String::from("esp"),
        host_path: String::from("/esp"),
        mode: cranos_runtime::vfs_bridge::MountMode::ReadOnly,
    });

    let started = crate::tools::start_builder_guest(
        builder_entry,
        (String::from("open/craninst.json"), payload.into_bytes()),
        replaces,
    );
    if started.starts_with("error:") {
        return Err(format!("Failed to start pkgbuilder container: {started}"));
    }

    let msg = if let Some(lbl) = target_label {
        format!(
            "Installing '{}' ({}) into container '{}'...",
            opts.package,
            opts.source.label(),
            lbl
        )
    } else {
        format!(
            "Installing '{}' ({}) into new isolated container...",
            opts.package,
            opts.source.label()
        )
    };
    let mut st = STATE.lock();
    st.installing = Some(opts);
    st.active_out_vol = out_vol;
    st.active_job_id = job_id;
    st.status = msg.clone();
    st.error = None;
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

fn receipt_path(out_vol: &str) -> String {
    format!("/{out_vol}/cranos/images/CRANINST.OK")
}

fn clear_receipts(out_vol: &str) {
    let _ = crate::storage_bridge::host_vfs_op("unlink", &receipt_path(out_vol), None, &[]);
    let _ = fat32::write_file_safe(INSTALL_DONE_ESP_PATH, b"{}");
}

fn read_receipt(out_vol: &str, package: &str, job_id: u64) -> Option<serde_json::Value> {
    let raw = crate::storage_bridge::try_read_text_live(&receipt_path(out_vol), 4096)
        .and_then(|r| r.ok())
        .map(|s| s.into_bytes())
        .or_else(|| ext4::read_file_all(INSTALL_DONE_VOL_PATH, 4096).ok())
        .or_else(|| fat32::read_file(INSTALL_DONE_ESP_PATH, 4096).ok())?;
    let val: serde_json::Value = serde_json::from_slice(&raw).ok()?;
    let same_job = val.get("job_id").and_then(|v| v.as_u64()).is_none_or(|id| id == job_id);
    (val.get("package").and_then(|v| v.as_str()) == Some(package) && same_job).then_some(val)
}

/// Polls `/vol0/cranos/CRANINST.OK` (and ESP fallback) for a completed `pkgbuilder`
/// installation receipt and hot-registers the newly built image into `LINUX.CFG` + Launcher.
pub fn poll_install_completion() -> Option<String> {
    let (pending, active_out_vol, active_job_id) = {
        let st = STATE.lock();
        (
            st.installing.clone()?,
            st.active_out_vol.clone(),
            st.active_job_id,
        )
    };
    // The builder writes the receipt before it ends, so look at the guest first.
    let builder_runs = ImageReplacement::is_running(active_job_id);
    let Some(val) = read_receipt(&active_out_vol, &pending.package, active_job_id) else {
        if builder_runs {
            return None;
        }
        let msg = format!("Install failed for '{}': the builder ended without a result", pending.package);
        let mut st = STATE.lock();
        st.installing = None;
        st.status = msg.clone();
        st.error = Some(msg.clone());
        return Some(msg);
    };
    clear_receipts(&active_out_vol);
    ImageReplacement::end(active_job_id);
    let ok = val.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
    if !ok {
        let err = val
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("package build failed");
        let mut st = STATE.lock();
        st.installing = None;
        st.status = format!("Install failed for '{}'", pending.package);
        st.error = Some(String::from(err));
        return Some(format!("Install failed: {err}"));
    }

    let image = val
        .get("image")
        .and_then(|v| v.as_str())
        .unwrap_or("pkg_app");
    let program = val
        .get("program")
        .and_then(|v| v.as_str())
        .unwrap_or(&pending.package);
    let label = val
        .get("label")
        .and_then(|v| v.as_str())
        .unwrap_or(&pending.package);

    let mut row = format!("{image} {program}");
    if pending.web {
        row.push_str("+web");
    }
    if pending.audio {
        row.push_str("+audio");
    }
    if pending.gpu {
        row.push_str("+render=venus");
    }
    if pending.auto_clipboard {
        row.push_str("+clip=auto");
    }
    if pending.persistent_home {
        let home_vol = preferred_native_home_vol();
        row.push_str(&format!("+home=dir:/{home_vol}/cranos/homes/{image}"));
    }
    row.push(' ');
    row.push_str(label);

    let registered = cranos_runtime::linux_app::parse(row.as_bytes())
        .map_err(String::from)
        .and_then(|mut parsed| parsed.pop().ok_or_else(|| String::from("empty catalog row")))
        .and_then(system_config::register_installed_entry);
    let (result_msg, error) = match registered {
        Ok(InstalledEntry::Added(label)) => {
            (format!("Installed '{label}' — ready to launch in Apps"), None)
        }
        Ok(InstalledEntry::Kept(label)) => {
            (format!("Reinstalled '{label}' with its existing container settings"), None)
        }
        Err(e) => {
            let msg = format!("Built '{image}.img' but LINUX.CFG update failed: {e}");
            (msg.clone(), Some(msg))
        }
    };

    let mut st = STATE.lock();
    st.installing = None;
    st.status = result_msg.clone();
    st.error = error;
    Some(result_msg)
}

pub fn status_json() -> String {
    let s = snapshot();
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
