//! Cleanly separated Apps vs. Containers configuration model (`#3`, `#4`, `#14`).
//!
//! - A [`ContainerProfile`] defines an execution sandbox (image, shared vs. isolated,
//!   persistence/home, host mounts, GPU/audio/web/clipboard/VR capabilities, dynamic RAM/vCPUs).
//! - An [`AppRecord`] defines a single launchable application (Native, Linux/AUR, or Windows)
//!   with its command/executable, runtime backend (`Native`, `LinuxContainer`, `LinuxWine`,
//!   `Windows11Vm`), and container assignment (`Assigned(profile_id)`, `AnyShared`, or `Dedicated`).
//! - Combo `"x+y"` entries and dev demos are explicitly filtered out of the user-facing model.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::block_volume;
use crate::clipboard::ClipboardPolicy;
use crate::linux_app::{Entry, OpenVrRuntime, WineLaunchSpec};
use crate::render::Backend;
use crate::system_config::LaunchPersistence;
use crate::vfs_bridge::{ContainerMount, MAX_CONTAINER_MOUNTS, MountMode};

pub const MAX_CONTAINER_PROFILES: usize = 32;
pub const MAX_APP_RECORDS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppSource {
    Native,
    Linux,
    Windows,
}

impl AppSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Linux => "linux",
            Self::Windows => "windows",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Native => "Part of CranOS",
            Self::Linux => "Linux / AUR",
            Self::Windows => "Windows",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "native" => Some(Self::Native),
            "linux" | "aur" => Some(Self::Linux),
            "windows" | "win" => Some(Self::Windows),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppBackend {
    Native,
    LinuxContainer,
    LinuxWine,
    Windows11Vm,
}

impl AppBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::LinuxContainer => "linux_container",
            Self::LinuxWine => "linux_wine",
            Self::Windows11Vm => "win11_vm",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Native => "Part of CranOS",
            Self::LinuxContainer => "Linux Container",
            Self::LinuxWine => "Linux + Wine",
            Self::Windows11Vm => "Windows 11 VM",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "native" => Some(Self::Native),
            "linux_container" | "linux" => Some(Self::LinuxContainer),
            "linux_wine" | "wine" => Some(Self::LinuxWine),
            "win11_vm" | "win11" | "windows11" => Some(Self::Windows11Vm),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContainerTarget {
    /// Launches inside the named [`ContainerProfile`] (attaching if already running).
    Assigned(String),
    /// Attaches to any running shared container matching the backend, or starts a shared one.
    AnyShared,
    /// Runs in a dedicated container of its own.
    Dedicated,
}

impl ContainerTarget {
    pub fn encode(&self) -> Result<String, &'static str> {
        match self {
            Self::Assigned(id) => {
                if !valid_id(id) {
                    return Err("invalid assigned container profile id");
                }
                Ok(format!("assigned:{id}"))
            }
            Self::AnyShared => Ok(String::from("any_shared")),
            Self::Dedicated => Ok(String::from("dedicated")),
        }
    }

    pub fn parse(s: &str) -> Result<Self, &'static str> {
        match s.trim() {
            "any_shared" | "any" => Ok(Self::AnyShared),
            "dedicated" => Ok(Self::Dedicated),
            other => {
                if let Some(id) = other.strip_prefix("assigned:") {
                    if !valid_id(id) {
                        return Err("invalid assigned container profile id");
                    }
                    Ok(Self::Assigned(String::from(id)))
                } else {
                    Err("invalid container target")
                }
            }
        }
    }

    pub fn label(&self) -> String {
        match self {
            Self::Assigned(id) => format!("Container: {id}"),
            Self::AnyShared => String::from("Any Shared Container"),
            Self::Dedicated => String::from("Dedicated Container"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContainerProfile {
    pub id: String,
    pub label: String,
    pub image: String,
    pub shared: bool,
    pub share_group: Option<String>,
    pub persistence: LaunchPersistence,
    pub home: Option<block_volume::Id>,
    pub home_dir: Option<String>,
    pub mounts: Vec<ContainerMount>,
    pub web: bool,
    pub audio: bool,
    pub vfs_ro: bool,
    pub allow_grants: bool,
    pub clipboard_policy: ClipboardPolicy,
    pub render: Option<Backend>,
    pub nvenc: bool,
    pub vrbus: bool,
    pub openvr: Option<OpenVrRuntime>,
    /// `0` = automatic host-scaled dynamic ceiling.
    pub memory_mib: usize,
    /// `0` = automatic pool-balanced vCPU budget.
    pub vcpus: usize,
    /// The switch "Keep programs after a close".
    pub keep_memory: bool,
}

impl ContainerProfile {
    pub fn new_default(id: String, label: String, image: String) -> Self {
        Self {
            id,
            label,
            image,
            shared: true,
            share_group: Some(String::from("desktop")),
            persistence: LaunchPersistence::Saved,
            home: None,
            home_dir: None,
            mounts: Vec::new(),
            web: true,
            audio: true,
            vfs_ro: false,
            allow_grants: true,
            clipboard_policy: ClipboardPolicy::Manual,
            render: Some(Backend::Venus),
            nvenc: false,
            vrbus: false,
            openvr: None,
            memory_mib: 0,
            vcpus: 0,
            keep_memory: true,
        }
    }

    /// Converts this profile + a concrete program into an executable [`Entry`].
    pub fn to_launch_entry(&self, program: &str, app_label: &str) -> Result<Entry, &'static str> {
        let mut entry = Entry::new(
            self.image.clone(),
            String::from(program),
            String::from(app_label),
            self.web,
            self.audio,
            self.vfs_ro,
            self.home,
            self.render,
            self.nvenc,
            self.vrbus,
            self.openvr,
            None,
            None,
            self.memory_mib,
            self.vcpus,
        )?;
        entry = entry.with_clipboard_policy(self.clipboard_policy);
        entry = entry.with_policy(
            self.allow_grants,
            self.mounts.clone(),
            if self.shared {
                self.share_group.clone().or_else(|| Some(self.id.clone()))
            } else {
                None
            },
        )?;
        if let Some(ref hd) = self.home_dir {
            entry = entry.with_home_dir(Some(hd.clone()))?;
        }
        Ok(entry.with_keep_memory(self.keep_memory))
    }

    /// Returns the catalog entry of an application in this container.
    pub fn app_entry(&self, program: &str, app_label: &str) -> Result<Entry, &'static str> {
        let mut entry = self.to_launch_entry(program, app_label)?;
        if self.persistence == LaunchPersistence::Temporary {
            entry.home = None;
            entry.home_dir = None;
        }
        Ok(entry)
    }

    /// Checks whether this container can accept another application sharing its session and home.
    pub fn check_can_add_app(&self) -> Result<(), String> {
        let has_home_dir = self.persistence == LaunchPersistence::Saved && self.home_dir.is_some();
        let has_volume_home =
            self.persistence == LaunchPersistence::Saved && self.home.is_some() && !has_home_dir;
        if has_volume_home {
            return Err(format!(
                "'{}' uses a home volume, which only one application can use. Switch its home to a folder in System Settings first.",
                self.label
            ));
        }
        if !has_home_dir && !self.mounts.is_empty() {
            return Err(format!(
                "'{}' has a mounted folder without a folder home. Switch its home to a folder in System Settings first.",
                self.label
            ));
        }
        Ok(())
    }

    /// Returns the catalog entry of an application that a package adds to this container. The
    /// applications of one container share one session and one folder home.
    pub fn added_entry(&self, program: &str, app_label: &str) -> Result<Entry, String> {
        self.check_can_add_app()?;
        let mut shared_profile = self.clone();
        shared_profile.shared = true;
        if !shared_profile
            .share_group
            .as_deref()
            .is_some_and(crate::linux_app::valid_share_group)
        {
            shared_profile.share_group = Some(String::from("desktop"));
        }
        shared_profile
            .app_entry(program, app_label)
            .map_err(String::from)
    }
}

fn is_catalog_user_entry(entry: &Entry) -> bool {
    !is_demo_or_combo_entry(entry)
        && entry.image() != "pkgbuilder"
        && entry.program() != "pkgbuilder"
}

/// Result of registering a package application inside an existing container profile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddedToContainer {
    /// What happened to the catalog (`Added(label)` or `Kept(label)`).
    pub installed: crate::linux_app::InstalledEntry,
    /// `true` when `entries` changed (a new row was added or existing container rows were promoted).
    pub catalog_changed: bool,
    /// Effective share group of the container after the install.
    pub share_group: Option<String>,
    /// Effective container profile ID for both existing and added applications.
    pub profile_id: String,
    /// `true` when an unshared container was promoted to a shared container during this install.
    pub promoted: bool,
}

fn target_member_indices(
    entries: &[Entry],
    saved: &crate::system_config::SystemConfig,
    target: &ContainerProfile,
) -> Vec<usize> {
    let mut ids = LinuxIds::new(saved);
    let mut members = Vec::new();
    for (idx, entry) in entries.iter().enumerate() {
        if !is_catalog_user_entry(entry) {
            continue;
        }
        let prof_id = ids.profile_id(entry);
        let matches_home = target.home_dir.is_some()
            && entry.home_dir == target.home_dir
            && entry.share_group == target.share_group;
        if entry.image() == target.image && (prof_id == target.id || matches_home) {
            members.push(idx);
        }
    }
    members
}

fn pick_container_share_group(
    entries: &[Entry],
    target: &ContainerProfile,
    members: &[usize],
) -> String {
    if target.shared {
        if let Some(ref group) = target.share_group
            && crate::linux_app::valid_share_group(group)
        {
            return group.clone();
        }
        if crate::linux_app::valid_share_group(&target.id) {
            return target.id.clone();
        }
    }
    let taken: Vec<&str> = entries
        .iter()
        .enumerate()
        .filter(|(idx, e)| e.image() == target.image && !members.contains(idx))
        .filter_map(|(_, e)| e.share_group.as_deref())
        .collect();
    if let Some(&first_idx) = members.first() {
        let prog = entries[first_idx].program();
        if members.iter().all(|&i| entries[i].program() == prog)
            && crate::linux_app::valid_share_group(prog)
            && !taken.contains(&prog)
        {
            return String::from(prog);
        }
    }
    if !taken.contains(&"desktop") {
        return String::from("desktop");
    }
    for n in 2..=64u32 {
        let candidate = format!("group{n}");
        if !taken.contains(&candidate.as_str()) {
            return candidate;
        }
    }
    String::from("desktop")
}

/// Adds a package application to an existing container in `entries`, promoting an unshared
/// container (and its existing rows) into a shared group so all applications in the container
/// share one session and one folder home.
///
/// Reinstalling a program that already exists in `target.image` keeps the existing catalog
/// entries untouched.
pub fn add_app_to_container(
    entries: &mut Vec<Entry>,
    saved: &crate::system_config::SystemConfig,
    target: &ContainerProfile,
    program: &str,
    app_label: &str,
) -> Result<AddedToContainer, String> {
    target.check_can_add_app()?;
    if let Some(existing) = entries
        .iter()
        .find(|e| e.image() == target.image && e.program() == program)
    {
        return Ok(AddedToContainer {
            installed: crate::linux_app::InstalledEntry::Kept(existing.label.clone()),
            catalog_changed: false,
            share_group: existing.share_group.clone(),
            profile_id: target.id.clone(),
            promoted: false,
        });
    }
    let members = target_member_indices(entries, saved, target);
    let group = pick_container_share_group(entries, target, &members);
    let mut shared_target = target.clone();
    shared_target.shared = true;
    shared_target.share_group = Some(group.clone());
    // The row in the catalog decides, see [`entry_matches_profile_boundary`].
    shared_target.keep_memory = members.first().map_or(target.keep_memory, |&index| entries[index].keep_memory);
    let added = shared_target.app_entry(program, app_label).map_err(String::from)?;

    let mut promoted = !target.shared;
    for &idx in &members {
        if entries[idx].share_group.as_deref() != Some(group.as_str()) {
            entries[idx].share_group = Some(group.clone());
            promoted = true;
        }
        if entries[idx].home_dir.is_none() && entries[idx].home.is_none() && added.home_dir.is_some() {
            entries[idx].home_dir.clone_from(&added.home_dir);
        }
    }
    let installed = crate::linux_app::register_install(entries, added);
    let has_saved_profile = saved.profiles.iter().any(|p| p.id == target.id);
    let profile_id = if has_saved_profile {
        target.id.clone()
    } else {
        let mut ids = LinuxIds::new(saved);
        let mut resolved = None;
        for entry in entries.iter() {
            if !is_catalog_user_entry(entry) {
                continue;
            }
            let pid = ids.profile_id(entry);
            if entry.image() == target.image && entry.program() == program {
                resolved = Some(pid);
            }
        }
        resolved.unwrap_or_else(|| target.id.clone())
    };
    Ok(AddedToContainer {
        installed,
        catalog_changed: true,
        share_group: Some(group),
        profile_id,
        promoted,
    })
}

/// Updates persisted `CRANCFG.DAT` profile and app assignments when an existing container is
/// promoted to shared or receives a new synthesized profile ID. Returns `true` if `cfg` changed.
pub fn reconcile_promoted_container_config(
    cfg: &mut crate::system_config::SystemConfig,
    old_profile_id: &str,
    added: &AddedToContainer,
) -> bool {
    let mut changed = false;
    if let Some(ref group) = added.share_group
        && let Some(profile) = cfg.profiles.iter_mut().find(|p| p.id == old_profile_id)
        && (!profile.shared || profile.share_group.as_deref() != Some(group.as_str()))
    {
        profile.shared = true;
        profile.share_group = Some(group.clone());
        changed = true;
    }
    if added.profile_id != old_profile_id {
        for app in &mut cfg.apps {
            if matches!(&app.container_target, ContainerTarget::Assigned(id) if id == old_profile_id)
            {
                app.container_target = ContainerTarget::Assigned(added.profile_id.clone());
                changed = true;
            }
        }
    }
    changed
}

/// Finds the container for a new package: the one with the ID `wanted`, or the only one with an
/// image of that name.
pub fn install_target<'a>(
    profiles: &'a [ContainerProfile],
    wanted: &str,
) -> Result<&'a ContainerProfile, String> {
    let found = profiles.iter().find(|p| p.id == wanted).map_or_else(
        || {
            let mut same_image = profiles.iter().filter(|p| p.image == wanted);
            match (same_image.next(), same_image.next()) {
                (Some(_), Some(_)) => Err(format!("More than one container uses {wanted}.img. Choose one of them.")),
                (Some(only), None) => Ok(only),
                (None, _) => Err(format!("There is no container '{wanted}'")),
            }
        },
        Ok,
    )?;
    if found.image == "pkgbuilder" {
        return Err(String::from("The package builder cannot take an application"));
    }
    Ok(found)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppRecord {
    pub id: String,
    pub label: String,
    pub source: AppSource,
    /// Linux program name (`/mnt/apps/<command>.sh`), native app id, or Windows `.exe` host path.
    pub command: String,
    pub backend: AppBackend,
    pub container_target: ContainerTarget,
    pub steam_app_id: Option<String>,
    /// Optional host library root (e.g. `/ntfs2/steamwin`) for auto-mounting Windows games.
    pub library_root: Option<String>,
}

impl AppRecord {
    fn unquoted_command(&self) -> &str {
        self.command.trim().trim_matches('"').trim()
    }

    /// Settings and Windows launch must agree on host paths, including quoted
    /// NTFS paths and volume names such as vol0:. A drive letter belongs to the guest.
    pub fn uses_host_path(&self) -> bool {
        let path = self.unquoted_command();
        path.starts_with('/')
            || path.split_once(':').is_some_and(|(drive, _)| {
                drive.len() != 1 || !drive.as_bytes()[0].is_ascii_alphabetic()
            })
    }
}

pub fn valid_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

/// Identifies legacy demo entries, `"x+y"` combo entries, and internal tooling helpers
/// that must never clutter the user app list.
pub fn is_demo_or_combo_program(prog: &str) -> bool {
    matches!(prog, "venuscheck" | "nvencprobe" | "shared" | "calc" | "pkgbuilder")
}

/// Running-session persistence mode that a launch trigger is allowed to focus instead of
/// starting a new container session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FocusRunningSession {
    /// Always start a new session; never bring an existing session to front.
    Never,
    /// Focus an existing session only if its `saved` flag equals this value (`true` for Saved,
    /// `false` for Temporary); otherwise start a new session in the requested mode.
    MatchingMode { saved: bool },
}

/// Launch surface deciding whether to focus an already-running session or start a new one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchTrigger {
    /// Explicit `Open` action on an app row (e.g. System Settings -> Apps -> Open).
    /// Opening in Temporary mode always starts a fresh temporary session.
    AppOpen { has_open_file: bool },
    /// Explicit `StartGuest(entry, temporary)` (All Containers, context menu, VR menu).
    /// Temporary always starts a fresh temporary session; Saved focuses only a running Saved
    /// session.
    ExplicitGuestStart,
    /// Container launcher or dock icon (`OpenOrResumeContainer`): focuses a running session only
    /// when its persistence mode matches the configured mode (`saved == !temporary`).
    ContainerIcon,
}

/// Decides whether `trigger` for a container launching in `temporary` mode may focus a running
/// session or must start a new session.
pub fn focus_rule_for_launch(trigger: LaunchTrigger, temporary: bool) -> FocusRunningSession {
    match trigger {
        LaunchTrigger::AppOpen { has_open_file } => {
            if has_open_file || temporary {
                FocusRunningSession::Never
            } else {
                FocusRunningSession::MatchingMode { saved: true }
            }
        }
        LaunchTrigger::ExplicitGuestStart => {
            if temporary {
                FocusRunningSession::Never
            } else {
                FocusRunningSession::MatchingMode { saved: true }
            }
        }
        LaunchTrigger::ContainerIcon => FocusRunningSession::MatchingMode { saved: !temporary },
    }
}

/// Returns `true` when launching `entry` with `temporary = true` is an ephemeral override of a
/// container that owns a persistent home.
///
/// Such sessions must neither restore, capture, overwrite, nor delete the container's saved
/// close-snapshot (`app:<key>`). Stateless containers without a persistent home keep their own
/// close-snapshot lifecycle.
pub fn is_ephemeral_session(entry: &Entry, temporary: bool) -> bool {
    temporary && entry.has_persistent_home()
}

pub fn is_demo_or_combo_entry(entry: &Entry) -> bool {
    let prog = entry.program();
    if is_demo_or_combo_program(prog) {
        return true;
    }
    let lower = entry.label.to_ascii_lowercase();
    lower.contains(" + ")
        || lower.contains("chrome,calc")
        || lower.contains("gpu check")
        || lower.contains("venus check")
        || lower.contains("nvenc probe")
        || lower.contains("demo")
}

/// Assign Linux IDs once per discovery pass. The saved settings can still
/// refer to a 64-byte prefix from an older installation. Only one full name
/// can own that prefix. Several programs may name the same shared profile.
pub struct LinuxIds<'a> {
    saved: &'a crate::system_config::SystemConfig,
    app_prefixes: Vec<(String, String)>,
    profile_prefixes: Vec<(String, String)>,
}

impl<'a> LinuxIds<'a> {
    pub fn new(saved: &'a crate::system_config::SystemConfig) -> Self {
        Self { saved, app_prefixes: Vec::new(), profile_prefixes: Vec::new() }
    }

    pub fn app_id(&mut self, image: &str, program: &str) -> String {
        use crate::hotkeys::HotkeyAction;
        use crate::system_config::BootApp;

        let raw = format!("linux_{image}_{program}");
        linux_id(&raw, image, &mut self.app_prefixes, |old| {
            // A saved command identifies the original app even after a reorder.
            if let Some(app) = self.saved.apps.iter().find(|a| a.id == old) {
                return app.source == AppSource::Linux && app.command == program;
            }
            raw.len() == 64
                || self.saved.boot_apps.iter().any(|b| matches!(b, BootApp::App(id) if id == old))
                || self.saved.hotkeys.iter().any(|h| {
                    matches!(&h.action, HotkeyAction::LaunchApp(id) if id == old)
                })
        })
    }

    fn profile_id(&mut self, entry: &Entry) -> String {
        let name = entry.share_group.as_deref().unwrap_or_else(|| {
            if entry.vrbus { "vr" } else { entry.program() }
        });
        let raw = format!("{}_{name}", entry.image());
        linux_id(&raw, entry.image(), &mut self.profile_prefixes, |old| {
            let assigned = |a: &AppRecord| {
                matches!(&a.container_target, ContainerTarget::Assigned(id) if id == old)
            };
            // A dedicated profile belongs to one program. Keep its home with that
            // program even when another row now precedes it in the catalog.
            if entry.share_group.is_none() && !entry.vrbus
                && let Some(owner) = self.saved.apps.iter().find(|a| {
                    assigned(a) && a.source == AppSource::Linux
                        && sanitize_id(&format!("{}_{}", entry.image(), a.command)) == old
                })
            {
                return owner.command == entry.program();
            }
            raw.len() == 64
                || self.saved.profiles.iter().any(|p| p.id == old && p.image == entry.image())
                || self.saved.apps.iter().any(assigned)
        })
    }
}

fn linux_id(
    raw: &str,
    image: &str,
    prefixes: &mut Vec<(String, String)>,
    referenced: impl FnOnce(&str) -> bool,
) -> String {
    let id = sanitize_id(raw);
    if raw.len() < 64 {
        return id;
    }
    let compact = compact_linux_id(raw, image);
    if let Some((_, owner)) = prefixes.iter().find(|(key, _)| *key == id) {
        if *owner == compact {
            return id;
        }
    } else if referenced(&id) {
        prefixes.push((id.clone(), compact));
        return id;
    }

    compact
}

fn compact_linux_id(raw: &str, image: &str) -> String {
    use sha2::{Digest, Sha256};

    // Include the image boundary because both components can contain underscores.
    let digest = Sha256::new().chain_update(image).chain_update([0]).chain_update(raw).finalize();
    let suffix = u64::from_be_bytes(digest[..8].try_into().unwrap());
    // Linux names exclude dots. Keep three bytes free for the "hk_" prefix.
    format!("{:.44}.{suffix:016x}", sanitize_id(raw))
}

/// The installer can encounter either a retained ID or the new form.
pub fn matches_linux_install(app: &AppRecord, image: &str, program: &str) -> bool {
    if app.source != AppSource::Linux || app.command != program {
        return false;
    }
    let raw = format!("linux_{image}_{program}");
    let old = sanitize_id(&raw);
    app.id == old || (raw.len() >= 64 && app.id == compact_linux_id(&raw, image))
}

/// Synthesizes clean separated [`ContainerProfile`] and [`AppRecord`] lists from legacy `LINUX.CFG`
/// entries, filtering out all dev demos and `"x+y"` combo entries.
pub fn synthesize_from_linux_entries(
    entries: &[Entry],
) -> (Vec<ContainerProfile>, Vec<AppRecord>) {
    let saved = crate::system_config::SystemConfig::default();
    synthesize_linux_catalog(entries, &mut LinuxIds::new(&saved))
}

pub fn synthesize_linux_catalog(
    entries: &[Entry],
    ids: &mut LinuxIds<'_>,
) -> (Vec<ContainerProfile>, Vec<AppRecord>) {
    let mut profiles: Vec<ContainerProfile> = Vec::new();
    let mut apps: Vec<AppRecord> = Vec::new();

    for entry in entries {
        if !is_catalog_user_entry(entry) {
            continue;
        }
        let prof_id = ids.profile_id(entry);
        if !profiles.iter().any(|p| p.id == prof_id) && profiles.len() < MAX_CONTAINER_PROFILES {
            let prof_label = if entry.vrbus {
                format!("VR Container ({})", entry.image())
            } else if let Some(ref grp) = entry.share_group {
                format!("Shared: {grp} ({})", entry.image())
            } else {
                format!("{} Container", entry.label)
            };
            profiles.push(ContainerProfile {
                id: prof_id.clone(),
                label: prof_label,
                image: String::from(entry.image()),
                shared: entry.share_group.is_some(),
                share_group: entry.share_group.clone(),
                persistence: if entry.has_persistent_home() {
                    LaunchPersistence::Saved
                } else {
                    LaunchPersistence::Temporary
                },
                home: entry.home,
                home_dir: entry.home_dir.clone(),
                mounts: entry.mounts.clone(),
                web: entry.web,
                audio: entry.audio,
                vfs_ro: entry.vfs_ro,
                allow_grants: entry.allow_grants,
                clipboard_policy: entry.clipboard_policy,
                render: entry.render,
                nvenc: entry.nvenc,
                vrbus: entry.vrbus,
                openvr: entry.openvr,
                memory_mib: entry.memory_mib,
                vcpus: entry.vcpus,
                keep_memory: entry.keep_memory,
            });
        }
        let app_id = ids.app_id(entry.image(), entry.program());
        if !apps.iter().any(|a| a.id == app_id) && apps.len() < MAX_APP_RECORDS {
            let backend = if entry.program() == "steam" || entry.program().contains("wine") {
                AppBackend::LinuxWine
            } else {
                AppBackend::LinuxContainer
            };
            let target = ContainerTarget::Assigned(prof_id);
            apps.push(AppRecord {
                id: app_id,
                label: entry.label.clone(),
                source: AppSource::Linux,
                command: String::from(entry.program()),
                backend,
                container_target: target,
                steam_app_id: None,
                library_root: None,
            });
        }
    }
    (profiles, apps)
}

pub fn sanitize_id(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(64));
    for b in raw.bytes() {
        if out.len() >= 64 {
            break;
        }
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.') {
            out.push(b.to_ascii_lowercase() as char);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        String::from("item")
    } else {
        out
    }
}

fn sanitize_single_line(s: &str) -> Result<&str, &'static str> {
    if s.bytes().any(|b| b == b'\n' || b == b'\r') {
        return Err("config value must be single-line");
    }
    Ok(s)
}

pub fn encode_profiles(profiles: &[ContainerProfile], out: &mut String) -> Result<(), &'static str> {
    if profiles.len() > MAX_CONTAINER_PROFILES {
        return Err("too many container profiles");
    }
    for (i, p) in profiles.iter().enumerate() {
        if !valid_id(&p.id) || !valid_id(&p.image) {
            return Err("invalid container profile id or image");
        }
        if profiles[..i].iter().any(|prev| prev.id == p.id) {
            return Err("duplicate container profile id");
        }
        let label = sanitize_single_line(&p.label)?;
        out.push_str(&format!("profile.{}.label={}\n", p.id, label));
        out.push_str(&format!("profile.{}.image={}\n", p.id, p.image));
        out.push_str(&format!(
            "profile.{}.shared={}\n",
            p.id,
            if p.shared { "on" } else { "off" }
        ));
        if let Some(ref sg) = p.share_group {
            out.push_str(&format!("profile.{}.share_group={}\n", p.id, sanitize_single_line(sg)?));
        }
        out.push_str(&format!(
            "profile.{}.persistence={}\n",
            p.id,
            p.persistence.as_str()
        ));
        if let Some(ref hd) = p.home_dir {
            out.push_str(&format!("profile.{}.home_dir={}\n", p.id, sanitize_single_line(hd)?));
        }
        if let Some(id) = p.home {
            out.push_str(&format!("profile.{}.home={}\n", p.id, id.to_hex()));
        }
        if !p.mounts.is_empty() {
            let list: Vec<String> = p
                .mounts
                .iter()
                .map(|m| format!("{}={}:{}", m.alias, m.host_path, m.mode.as_str()))
                .collect();
            out.push_str(&format!("profile.{}.mounts={}\n", p.id, list.join(",")));
        }
        let mut caps: Vec<&str> = Vec::new();
        if p.web { caps.push("web"); }
        if p.audio { caps.push("audio"); }
        if p.vfs_ro { caps.push("vfs_ro"); }
        if p.allow_grants { caps.push("grants"); }
        if p.clipboard_policy == ClipboardPolicy::Auto { caps.push("clip_auto"); }
        if p.nvenc { caps.push("nvenc"); }
        if p.vrbus { caps.push("vrbus"); }
        out.push_str(&format!("profile.{}.caps={}\n", p.id, caps.join(",")));
        if let Some(r) = p.render {
            let rs = match r {
                Backend::Venus => "venus",
                Backend::DirectGpu => "direct",
                Backend::Hardware => "hardware",
                Backend::Reference => "reference",
            };
            out.push_str(&format!("profile.{}.render={rs}\n", p.id));
        }
        if let Some(ovr) = p.openvr {
            let os = match ovr {
                OpenVrRuntime::OpenComposite => "opencomposite",
                OpenVrRuntime::SteamVr => "steamvr",
            };
            out.push_str(&format!("profile.{}.openvr={os}\n", p.id));
        }
        if p.memory_mib > 0 {
            out.push_str(&format!("profile.{}.ram={}\n", p.id, p.memory_mib));
        }
        if p.vcpus > 0 {
            out.push_str(&format!("profile.{}.vcpus={}\n", p.id, p.vcpus));
        }
        if !p.keep_memory {
            out.push_str(&format!("profile.{}.keep_memory=off\n", p.id));
        }
    }
    Ok(())
}

/// Returns `false` for a field that this version does not know.
pub fn decode_profile_field(
    profiles: &mut Vec<ContainerProfile>,
    rest: &str,
    value: &str,
) -> Result<bool, &'static str> {
    let (id, field) = rest.rsplit_once('.').ok_or("malformed profile key")?;
    if !valid_id(id) {
        return Err("invalid profile id");
    }
    let mut added = None;
    let p = match profiles.iter().position(|p| p.id == id) {
        Some(at) => &mut profiles[at],
        None => added.insert(ContainerProfile::new_default(
            String::from(id),
            String::from(id),
            String::from("desktop"),
        )),
    };
    match field {
        "label" => p.label = String::from(value),
        "image" => {
            if !valid_id(value) {
                return Err("invalid profile image");
            }
            p.image = String::from(value);
        }
        "shared" => {
            p.shared = match value {
                "on" | "true" | "1" => true,
                "off" | "false" | "0" => false,
                _ => return Err("invalid profile shared flag"),
            };
        }
        "share_group" => p.share_group = if value.is_empty() { None } else { Some(String::from(value)) },
        "persistence" => {
            p.persistence = LaunchPersistence::parse(value).ok_or("invalid profile persistence")?;
        }
        "home_dir" => p.home_dir = if value.is_empty() { None } else { Some(String::from(value)) },
        "home" => {
            p.home = if value.is_empty() {
                None
            } else {
                Some(block_volume::Id::parse(value).ok_or("invalid profile home id")?)
            };
        }
        "mounts" => {
            p.mounts.clear();
            if !value.is_empty() {
                for spec in value.split(',') {
                    if p.mounts.len() >= MAX_CONTAINER_MOUNTS {
                        return Err("too many profile mounts");
                    }
                    let (alias, rhs) = spec.split_once('=').ok_or("malformed profile mount")?;
                    let (host_path, mode_s) = rhs.rsplit_once(':').ok_or("malformed profile mount mode")?;
                    let mode = MountMode::parse(mode_s).ok_or("invalid profile mount mode")?;
                    p.mounts.push(ContainerMount {
                        alias: String::from(alias),
                        host_path: String::from(host_path),
                        mode,
                    });
                }
            }
        }
        "caps" => {
            p.web = false;
            p.audio = false;
            p.vfs_ro = false;
            p.allow_grants = false;
            p.clipboard_policy = ClipboardPolicy::Manual;
            p.nvenc = false;
            p.vrbus = false;
            for tok in value.split(',').filter(|s| !s.is_empty()) {
                match tok {
                    "web" => p.web = true,
                    "audio" => p.audio = true,
                    "vfs_ro" => p.vfs_ro = true,
                    "grants" => p.allow_grants = true,
                    "clip_auto" => p.clipboard_policy = ClipboardPolicy::Auto,
                    "nvenc" => p.nvenc = true,
                    "vrbus" => p.vrbus = true,
                    _ => return Err("unknown profile capability"),
                }
            }
        }
        "render" => {
            p.render = match value {
                "" | "none" | "cpu" => None,
                "venus" => Some(Backend::Venus),
                "direct" => Some(Backend::DirectGpu),
                "hardware" => Some(Backend::Hardware),
                "reference" => Some(Backend::Reference),
                _ => return Err("invalid profile render backend"),
            };
        }
        "openvr" => {
            p.openvr = match value {
                "" | "none" => None,
                "opencomposite" => Some(OpenVrRuntime::OpenComposite),
                "steamvr" => Some(OpenVrRuntime::SteamVr),
                _ => return Err("invalid profile openvr"),
            };
        }
        "ram" => p.memory_mib = value.parse().map_err(|_| "invalid profile ram")?,
        "vcpus" => p.vcpus = value.parse().map_err(|_| "invalid profile vcpus")?,
        "keep_memory" => {
            p.keep_memory = match value {
                "on" => true,
                "off" => false,
                _ => return Err("invalid profile memory switch"),
            };
        }
        _ => return Ok(false),
    }
    if let Some(profile) = added {
        if profiles.len() >= MAX_CONTAINER_PROFILES {
            return Err("too many container profiles");
        }
        profiles.push(profile);
    }
    Ok(true)
}

pub fn encode_apps(apps: &[AppRecord], out: &mut String) -> Result<(), &'static str> {
    if apps.len() > MAX_APP_RECORDS {
        return Err("too many app records");
    }
    for (i, a) in apps.iter().enumerate() {
        if !valid_id(&a.id) {
            return Err("invalid app id");
        }
        if apps[..i].iter().any(|prev| prev.id == a.id) {
            return Err("duplicate app id");
        }
        out.push_str(&format!("app.{}.label={}\n", a.id, sanitize_single_line(&a.label)?));
        out.push_str(&format!("app.{}.source={}\n", a.id, a.source.as_str()));
        out.push_str(&format!("app.{}.backend={}\n", a.id, a.backend.as_str()));
        out.push_str(&format!("app.{}.target={}\n", a.id, a.container_target.encode()?));
        out.push_str(&format!("app.{}.cmd={}\n", a.id, sanitize_single_line(&a.command)?));
        if let Some(ref sid) = a.steam_app_id {
            out.push_str(&format!("app.{}.steam_appid={}\n", a.id, sanitize_single_line(sid)?));
        }
        if let Some(ref root) = a.library_root {
            out.push_str(&format!("app.{}.lib_root={}\n", a.id, sanitize_single_line(root)?));
        }
    }
    Ok(())
}

/// Returns `false` for a field that this version does not know.
pub fn decode_app_field(
    apps: &mut Vec<AppRecord>,
    rest: &str,
    value: &str,
) -> Result<bool, &'static str> {
    let (id, field) = rest.rsplit_once('.').ok_or("malformed app key")?;
    if !valid_id(id) {
        return Err("invalid app id");
    }
    let mut added = None;
    let a = match apps.iter().position(|a| a.id == id) {
        Some(at) => &mut apps[at],
        None => added.insert(AppRecord {
            id: String::from(id),
            label: String::from(id),
            source: AppSource::Linux,
            command: String::new(),
            backend: AppBackend::LinuxContainer,
            container_target: ContainerTarget::AnyShared,
            steam_app_id: None,
            library_root: None,
        }),
    };
    match field {
        "label" => a.label = String::from(value),
        "source" => a.source = AppSource::parse(value).ok_or("invalid app source")?,
        "backend" => a.backend = AppBackend::parse(value).ok_or("invalid app backend")?,
        "target" => a.container_target = ContainerTarget::parse(value)?,
        "cmd" => a.command = String::from(value),
        "steam_appid" => {
            a.steam_app_id = if value.is_empty() { None } else { Some(String::from(value)) };
        }
        "lib_root" => {
            a.library_root = if value.is_empty() { None } else { Some(String::from(value)) };
        }
        _ => return Ok(false),
    }
    if let Some(app) = added {
        if apps.len() >= MAX_APP_RECORDS {
            return Err("too many app records");
        }
        apps.push(app);
    }
    Ok(true)
}

/// Default managed Windows 11 disk image path used for unassigned/dedicated Windows apps.
pub const DEFAULT_WIN11_IMAGE_PATH: &str = "vol0:/cranos/win11.img";

/// Authoritative resolved placement for a Windows 11 VM application launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedWindowsPlacement {
    /// Executable in the selected guest. A host install has no implicit guest drive.
    pub exe_path: String,
    pub profile_id: String,
    pub image_path: String,
    pub overlay_id: String,
    pub shared: bool,
    pub temporary: bool,
}

fn normalize_windows_image_path(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.contains(":/") {
        String::from(trimmed)
    } else {
        format!("vol0:/cranos/{trimmed}")
    }
}

/// Returns `true` strictly when `profile` represents a managed Windows VM disk image
/// (not a Linux container image, not a Wine profile, and not a physical/mixed disk spec).
pub fn is_windows_vm_profile(profile: &ContainerProfile) -> bool {
    let raw = profile.image.trim();
    if raw.is_empty() || raw.contains(',') || profile.vrbus || profile.openvr.is_some() {
        return false;
    }
    let lower = raw.to_ascii_lowercase();
    if lower == "auto" || lower.starts_with("disk:") || lower.starts_with("nvme") {
        return false;
    }
    if !lower.ends_with(".img") {
        return false;
    }
    let file_name = lower.rsplit('/').next().unwrap_or(&lower);
    let stem = file_name.strip_suffix(".img").unwrap_or(file_name);
    stem == "win11"
        || stem.starts_with("win11_")
        || stem.starts_with("win11-")
        || stem == "windows"
        || stem.starts_with("windows_")
        || stem.starts_with("windows-")
        || stem.starts_with("windows11")
}

/// Resolves the exact managed Windows 11 VM placement for `app`:
/// - `Assigned(pid)` MUST resolve an existing, Windows-compatible profile and preserves `profile.shared`.
/// - `AnyShared` selects the first shared managed Windows profile (never a Linux/Wine profile),
///   falling back to the explicit default shared `vol0:/cranos/win11.img` when none is configured.
/// - `Dedicated` always yields `shared: false` with an app-scoped profile & overlay ID.
pub fn resolve_windows_placement(
    app: &AppRecord,
    profiles: &[ContainerProfile],
) -> Result<ResolvedWindowsPlacement, String> {
    if app.backend != AppBackend::Windows11Vm {
        return Err(format!(
            "Application '{}' is not configured for the Windows 11 VM backend.",
            app.label
        ));
    }
    // A saved backend override can pair a discovered host path with a Windows VM.
    // Check the path before selecting an image or reusing a running guest.
    if app.unquoted_command().is_empty() {
        return Err(format!(
            "Application '{}' has no Windows executable command configured.",
            app.label
        ));
    }
    if app.uses_host_path() {
        return Err(format!(
            "Use {} for this host app.",
            AppBackend::LinuxWine.label()
        ));
    }
    let exe_path = String::from(app.command.trim());
    match &app.container_target {
        ContainerTarget::Assigned(pid) => {
            let Some(prof) = profiles.iter().find(|p| p.id == *pid) else {
                return Err(format!(
                    "Assigned Windows container profile '{pid}' does not exist."
                ));
            };
            if !is_windows_vm_profile(prof) {
                return Err(format!(
                    "Assigned profile '{pid}' ('{}') is not a compatible managed Windows 11 image.",
                    prof.image
                ));
            }
            let temporary = prof.persistence == LaunchPersistence::Temporary;
            let overlay_id = if temporary {
                format!("ephemeral:{}", prof.id)
            } else {
                format!("{}.overlay", prof.id)
            };
            Ok(ResolvedWindowsPlacement {
                exe_path,
                profile_id: prof.id.clone(),
                image_path: normalize_windows_image_path(&prof.image),
                overlay_id,
                shared: prof.shared,
                temporary,
            })
        }
        ContainerTarget::AnyShared => {
            if let Some(prof) = profiles
                .iter()
                .find(|p| p.shared && is_windows_vm_profile(p))
            {
                let temporary = prof.persistence == LaunchPersistence::Temporary;
                let overlay_id = if temporary {
                    format!("ephemeral:{}", prof.id)
                } else {
                    format!("{}.overlay", prof.id)
                };
                Ok(ResolvedWindowsPlacement {
                    exe_path,
                    profile_id: prof.id.clone(),
                    image_path: normalize_windows_image_path(&prof.image),
                    overlay_id,
                    shared: true,
                    temporary,
                })
            } else {
                Ok(ResolvedWindowsPlacement {
                    exe_path,
                    profile_id: String::from("win11_shared"),
                    image_path: String::from(DEFAULT_WIN11_IMAGE_PATH),
                    overlay_id: String::from("win11_shared.overlay"),
                    shared: true,
                    temporary: false,
                })
            }
        }
        ContainerTarget::Dedicated => {
            let pid = format!("win11_ded_{}", app.id);
            let overlay_id = format!("{pid}.overlay");
            Ok(ResolvedWindowsPlacement {
                exe_path,
                profile_id: pid,
                image_path: String::from(DEFAULT_WIN11_IMAGE_PATH),
                overlay_id,
                shared: false,
                temporary: false,
            })
        }
    }
}

/// Authoritative resolved placement for a Linux or Wine application launch.
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(clippy::large_enum_variant)]
pub enum ResolvedLinuxPlacement {
    /// Exact match against an existing `LINUX.CFG` entry (image, program, sharing, home, mounts, caps).
    CatalogEntry {
        catalog_index: usize,
        profile_id: String,
        profile_label: String,
        share_group: Option<String>,
        image: String,
    },
    /// Clean synthesized entry carrying the resolved profile's exact boundary (and optional Wine spec).
    Synthesized {
        entry: Entry,
        profile_id: String,
        profile_label: String,
        temporary: bool,
    },
}

/// Resolved Wine executable + workdir + Copy-on-Write library mount for a Windows [`AppRecord`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedWineLaunch {
    pub mount: Option<ContainerMount>,
    pub spec: WineLaunchSpec,
}

fn image_supports_program(
    image: &str,
    program: &str,
    catalog: &[Entry],
    discovered_image_programs: &[(String, Vec<String>)],
) -> bool {
    catalog
        .iter()
        .any(|e| !is_demo_or_combo_entry(e) && e.image() == image && e.program() == program)
        || discovered_image_programs
            .iter()
            .any(|(img, progs)| img == image && progs.iter().any(|p| p == program))
}

fn image_supports_wine(
    image: &str,
    catalog: &[Entry],
    discovered_image_programs: &[(String, Vec<String>)],
) -> bool {
    catalog.iter().any(|e| {
        !is_demo_or_combo_entry(e)
            && e.image() == image
            && (e.program() == "wine" || e.program() == "steam" || e.program().contains("wine"))
    }) || discovered_image_programs.iter().any(|(img, progs)| {
        img == image
            && progs
                .iter()
                .any(|p| p == "wine" || p == "steam" || p.contains("wine"))
    })
}

fn has_unsafe_path_segments(path: &str) -> bool {
    path.is_empty()
        || path.bytes().any(|b| b == 0 || b == b'\n' || b == b'\r')
        || path
            .split(['/', '\\'])
            .any(|seg| seg == "..")
}

/// Resolves a non-Steam Windows [`AppRecord`]'s executable strictly inside its granted
/// `library_root` (mapped at `/host/winapp/...`), keeping executable + workdir + args completely
/// separate from any document handoff (`CRANOS_OPEN_FILE`).
pub fn resolve_wine_app_launch(app: &AppRecord) -> Result<ResolvedWineLaunch, &'static str> {
    let cmd = app.command.trim();
    if has_unsafe_path_segments(cmd) {
        return Err("invalid Wine executable path");
    }
    if let Some(ref root) = app.library_root {
        let clean_root = root.trim().trim_end_matches('/');
        if !clean_root.starts_with('/') || has_unsafe_path_segments(clean_root) {
            return Err("invalid Wine library root");
        }
        let prefix = format!("{clean_root}/");
        let Some(rel) = cmd.strip_prefix(&prefix) else {
            return Err("Wine executable escapes its granted library root");
        };
        if rel.is_empty() || has_unsafe_path_segments(rel) {
            return Err("invalid relative Wine executable path");
        }
        let guest_exe = format!("/host/winapp/{rel}");
        let guest_workdir = guest_exe
            .rfind('/')
            .filter(|&pos| pos > 0)
            .map(|pos| String::from(&guest_exe[..pos]));
        let spec = WineLaunchSpec {
            exe: guest_exe,
            workdir: guest_workdir,
            args: Vec::new(),
        };
        spec.validate()?;
        Ok(ResolvedWineLaunch {
            mount: Some(ContainerMount {
                alias: String::from("winapp"),
                host_path: String::from(clean_root),
                mode: MountMode::CopyOnWrite,
            }),
            spec,
        })
    } else {
        let bytes = cmd.as_bytes();
        let is_win_drive = bytes.len() >= 3 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
        if !is_win_drive {
            return Err("Wine executable requires a granted library root or Windows drive path");
        }
        let spec = WineLaunchSpec {
            exe: String::from(cmd),
            workdir: None,
            args: Vec::new(),
        };
        spec.validate()?;
        Ok(ResolvedWineLaunch { mount: None, spec })
    }
}

/// The switch "Keep programs after a close" limits nothing that the program may do. The row in the catalog
/// decides it, so a profile with another switch still finds its row.
fn entry_matches_profile_boundary(catalog_entry: &Entry, expected: &Entry) -> bool {
    !is_demo_or_combo_entry(catalog_entry)
        && catalog_entry.program() == expected.program()
        && catalog_entry.image() == expected.image()
        && catalog_entry.share_group == expected.share_group
        && catalog_entry.home == expected.home
        && catalog_entry.home_dir == expected.home_dir
        && catalog_entry.mounts == expected.mounts
        && catalog_entry.web == expected.web
        && catalog_entry.audio == expected.audio
        && catalog_entry.vfs_ro == expected.vfs_ro
        && catalog_entry.allow_grants == expected.allow_grants
        && catalog_entry.clipboard_policy == expected.clipboard_policy
        && catalog_entry.render == expected.render
        && catalog_entry.nvenc == expected.nvenc
        && catalog_entry.vrbus == expected.vrbus
        && catalog_entry.openvr == expected.openvr
        && catalog_entry.memory_mib == expected.memory_mib
        && catalog_entry.vcpus == expected.vcpus
        && catalog_entry.wine_launch == expected.wine_launch
}

/// Returns `true` when another application uses the saved home of `entry`. Only one guest can open a
/// home, so these applications start in the guest of their share group. Some programs need the setup
/// of their own guest.
pub fn shares_home(entry: &Entry, profiles: &[ContainerProfile], apps: &[AppRecord]) -> bool {
    entry.share_group.is_some()
        && entry.home_dir.is_some()
        && !entry.vrbus
        && !matches!(entry.program(), "wine" | "steam" | "beatsaber" | "shared" | "pkgbuilder")
        && profiles
            .iter()
            .filter(|p| {
                p.image == entry.image()
                    && p.share_group == entry.share_group
                    && p.home_dir == entry.home_dir
            })
            .any(|p| {
                apps.iter().any(|a| {
                    a.backend == AppBackend::LinuxContainer
                        && a.command != entry.program()
                        && matches!(&a.container_target, ContainerTarget::Assigned(id) if *id == p.id)
                })
            })
}

/// Returns `true` ONLY when a warm shared Zygote host VM with `host_caps` can faithfully honor
/// every VM-level capability, storage boundary, and file handoff of `entry` without widening
/// permissions (`web`, `audio`, `vfs_ro`, `allow_grants`, `clipboard_policy`, `render`, `nvenc`,
/// `vrbus`, `openvr`) or dropping profile mounts, persistent home, or copied file bytes. The host
/// must have the same mounts and the same home folder.
pub fn can_dispatch_to_warm_zygote(
    entry: &Entry,
    has_copied_open_file: bool,
    host_caps: &crate::zygote::ZygoteHostCaps,
) -> bool {
    entry.share_group.is_some()
        && !has_copied_open_file
        && entry.home.is_none()
        && host_caps.matches_entry(entry)
}

/// Resolves container placement for a [`AppBackend::LinuxContainer`] app BEFORE any direct
/// catalog lookup:
/// - Missing/deleted `Assigned(pid)` fails closed immediately (never falls back to row 0).
/// - Two profiles sharing the same image with different sharing/home/mounts never collide.
/// - `Dedicated` never matches a shared catalog entry and never inherits a shared home/mounts.
pub fn resolve_linux_placement(
    app: &AppRecord,
    profiles: &[ContainerProfile],
    catalog: &[Entry],
    discovered_image_programs: &[(String, Vec<String>)],
) -> Result<ResolvedLinuxPlacement, String> {
    let prof = match &app.container_target {
        ContainerTarget::Assigned(pid) => profiles.iter().find(|p| p.id == *pid).ok_or_else(|| {
            format!("Assigned container profile '{pid}' not found for {}", app.label)
        })?,
        ContainerTarget::AnyShared => profiles
            .iter()
            .find(|p| p.shared && image_supports_program(&p.image, &app.command, catalog, discovered_image_programs))
            .or_else(|| profiles.iter().find(|p| p.shared))
            .ok_or_else(|| format!("No compatible shared container profile found for {}", app.label))?,
        ContainerTarget::Dedicated => profiles
            .iter()
            .find(|p| image_supports_program(&p.image, &app.command, catalog, discovered_image_programs))
            .ok_or_else(|| format!("No compatible container image/profile found for {}", app.label))?,
    };

    let mut expected = prof
        .app_entry(&app.command, &app.label)
        .map_err(String::from)?;
    let temporary = prof.persistence == LaunchPersistence::Temporary;
    if matches!(app.container_target, ContainerTarget::Dedicated) {
        expected.share_group = None;
        if prof.shared {
            expected.home = None;
            expected.home_dir = None;
            expected.mounts.clear();
        }
    }

    let allow_catalog = !matches!(app.container_target, ContainerTarget::Dedicated) || !prof.shared;
    if allow_catalog
        && let Some(idx) = catalog
            .iter()
            .position(|e| entry_matches_profile_boundary(e, &expected))
    {
        return Ok(ResolvedLinuxPlacement::CatalogEntry {
            catalog_index: idx,
            profile_id: prof.id.clone(),
            profile_label: prof.label.clone(),
            share_group: expected.share_group,
            image: prof.image.clone(),
        });
    }

    Ok(ResolvedLinuxPlacement::Synthesized {
        entry: expected,
        profile_id: prof.id.clone(),
        profile_label: prof.label.clone(),
        temporary,
    })
}

/// Resolves container placement + separated Wine executable launch spec for a
/// [`AppBackend::LinuxWine`] app using the exact same fail-closed profile contract.
pub fn resolve_wine_placement(
    app: &AppRecord,
    profiles: &[ContainerProfile],
    catalog: &[Entry],
    discovered_image_programs: &[(String, Vec<String>)],
) -> Result<ResolvedLinuxPlacement, String> {
    let prof = match &app.container_target {
        ContainerTarget::Assigned(pid) => profiles.iter().find(|p| p.id == *pid).ok_or_else(|| {
            format!("Assigned Wine container profile '{pid}' not found for {}", app.label)
        })?,
        ContainerTarget::AnyShared => profiles
            .iter()
            .find(|p| p.shared && image_supports_wine(&p.image, catalog, discovered_image_programs))
            .or_else(|| {
                profiles
                    .iter()
                    .find(|p| image_supports_wine(&p.image, catalog, discovered_image_programs))
            })
            .ok_or_else(|| {
                String::from(
                    "No Linux+Wine container configured; switch backend to Windows 11 VM or add a Wine image.",
                )
            })?,
        ContainerTarget::Dedicated => profiles
            .iter()
            .find(|p| image_supports_wine(&p.image, catalog, discovered_image_programs))
            .ok_or_else(|| {
                String::from(
                    "No Linux+Wine container configured; switch backend to Windows 11 VM or add a Wine image.",
                )
            })?,
    };

    let program = if app.steam_app_id.is_some() || app.command == "steam" {
        "steam"
    } else {
        "wine"
    };
    let mut expected = prof
        .to_launch_entry(program, &app.label)
        .map_err(String::from)?;
    let temporary = prof.persistence == LaunchPersistence::Temporary;
    if matches!(app.container_target, ContainerTarget::Dedicated) {
        expected.share_group = None;
        if prof.shared {
            expected.home = None;
            expected.home_dir = None;
            expected.mounts.clear();
        }
    }
    if temporary {
        expected.home = None;
        expected.home_dir = None;
    }

    if program == "wine" && app.command != "wine" && !app.command.is_empty() {
        let mut resolved = resolve_wine_app_launch(app).map_err(String::from)?;
        if let Some(m) = resolved.mount.take() {
            let req_path = m.host_path.trim_end_matches('/');
            if let Some(existing_alias) = expected.mounts.iter().find(|e| e.alias == m.alias) {
                if existing_alias.host_path.trim_end_matches('/') != req_path
                    || existing_alias.mode != m.mode
                {
                    return Err(format!(
                        "Container profile '{}' mount alias '{}' ({}:{:?}) conflicts with required Wine root '{req_path}'",
                        prof.id, existing_alias.alias, existing_alias.host_path, existing_alias.mode
                    ));
                }
            } else if let Some(existing_path) = expected
                .mounts
                .iter()
                .find(|e| e.host_path.trim_end_matches('/') == req_path && e.mode == m.mode)
            {
                let old_prefix = format!("/host/{}/", m.alias);
                let new_prefix = format!("/host/{}/", existing_path.alias);
                if let Some(rel) = resolved.spec.exe.strip_prefix(&old_prefix) {
                    resolved.spec.exe = format!("{new_prefix}{rel}");
                    resolved.spec.workdir = resolved
                        .spec
                        .exe
                        .rfind('/')
                        .filter(|&p| p > 0)
                        .map(|p| String::from(&resolved.spec.exe[..p]));
                }
            } else if expected.mounts.len() >= MAX_CONTAINER_MOUNTS {
                return Err(format!(
                    "Container profile '{}' mount table is full ({MAX_CONTAINER_MOUNTS}); cannot mount Wine root '{req_path}'",
                    prof.id
                ));
            } else {
                expected.mounts.push(m);
            }
        }
        expected = expected
            .with_wine_launch(resolved.spec)
            .map_err(String::from)?;
    } else if let Some(ref root) = app.library_root {
        let clean = root.trim().trim_end_matches('/');
        if !clean.is_empty() {
            let m = ContainerMount {
                alias: String::from("winapp"),
                host_path: String::from(clean),
                mode: MountMode::CopyOnWrite,
            };
            if let Some(existing_alias) = expected.mounts.iter().find(|e| e.alias == m.alias) {
                if existing_alias.host_path.trim_end_matches('/') != clean
                    || existing_alias.mode != m.mode
                {
                    return Err(format!(
                        "Container profile '{}' mount alias '{}' conflicts with required Windows library root '{clean}'",
                        prof.id, existing_alias.alias
                    ));
                }
            } else if !expected
                .mounts
                .iter()
                .any(|e| e.host_path.trim_end_matches('/') == clean && e.mode == m.mode)
            {
                if expected.mounts.len() >= MAX_CONTAINER_MOUNTS {
                    return Err(format!(
                        "Container profile '{}' mount table is full ({MAX_CONTAINER_MOUNTS}); cannot mount Windows library root '{clean}'",
                        prof.id
                    ));
                }
                expected.mounts.push(m);
            }
        }
    }

    Ok(ResolvedLinuxPlacement::Synthesized {
        entry: expected,
        profile_id: prof.id.clone(),
        profile_label: prof.label.clone(),
        temporary,
    })
}

/// Tells whether an install into `container` must save it as the container of `app`.
///
/// A new entry always gets it. An existing entry keeps the choice of the user. Without a saved choice
/// an earlier install stopped before it could save the container, so the next one does it.
pub fn joins_container(saved: &[AppRecord], app: &AppRecord, container: &ContainerTarget, added: bool) -> bool {
    app.container_target != *container && (added || !saved.iter().any(|a| a.id == app.id))
}

/// Overlays persisted `CRANCFG.DAT` [`AppRecord`] overrides onto freshly discovered apps.
///
/// For any app that was freshly discovered on this boot, only user-configurable launch
/// overrides (`backend` within the source's valid backends and `container_target`) are
/// applied, preserving freshly discovered `command`, `label`, `steam_app_id`, and
/// `library_root` so improved discovery (for example replacing a stale helper `.exe`
/// with the real application executable) is never clobbered by an older saved snapshot.
/// Non-native saved apps that were not discovered (such as custom entries or apps on a
/// temporarily unmounted drive) are appended unchanged.
pub fn apply_saved_app_overrides(discovered: &mut Vec<AppRecord>, saved_apps: Vec<AppRecord>) {
    for saved in saved_apps {
        if let Some(existing) = discovered.iter_mut().find(|a| a.id == saved.id) {
            if saved.source != existing.source {
                continue;
            }
            match existing.source {
                AppSource::Native => {}
                AppSource::Linux => {
                    if matches!(saved.backend, AppBackend::LinuxContainer | AppBackend::LinuxWine) {
                        existing.backend = saved.backend;
                    }
                    existing.container_target = saved.container_target;
                }
                AppSource::Windows => {
                    if matches!(saved.backend, AppBackend::LinuxWine | AppBackend::Windows11Vm) {
                        existing.backend = saved.backend;
                    }
                    existing.container_target = saved.container_target;
                }
            }
        } else if saved.source != AppSource::Native {
            discovered.push(saved);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_package_finds_its_container_by_id_or_by_a_unique_image() {
        let entries = crate::linux_app::parse(
            b"pkg_a one A\npkg_a two B\npkg_b app C\npkg_c app+share=work D\npkg_c other+share=work E",
        )
        .unwrap();
        let (mut profiles, _) = synthesize_from_linux_entries(&entries);
        let id = |wanted: &str| install_target(&profiles, wanted).map(|p| p.id.as_str());
        assert_eq!(id("pkg_a_two"), Ok("pkg_a_two"));
        assert_eq!(id("pkg_b"), Ok("pkg_b_app"));
        assert_eq!(id("pkg_c"), Ok("pkg_c_work"));
        assert!(id("pkg_a").unwrap_err().contains("More than one container"));
        assert!(id("pkg_").is_err() && id("").is_err());
        // A container can have the image name of another one as its ID.
        profiles[2].id = String::from("pkg_c");
        assert_eq!(install_target(&profiles, "pkg_c").unwrap().image, "pkg_b");
        profiles[2].image = String::from("pkgbuilder");
        assert!(install_target(&profiles, "pkg_c").is_err());
    }

    #[test]
    fn an_added_application_starts_with_the_settings_of_its_container() {
        for (row, expected_group, home) in [
            (
                "pkg_a one+web+audio+vfs=ro+share=work+render=venus+clip=auto+ram=2048+vcpus=2 A",
                "work",
                None,
            ),
            (
                "pkg_a one+web+mount=docs=/vol0/docs:ro+home=dir:/vol0/homes/pkg_a A",
                "one",
                Some("/vol0/homes/pkg_a"),
            ),
            (
                "pkg_a one+web+audio+render=venus A",
                "one",
                None,
            ),
            (
                "pkg_a one+share=work+mount=docs=/vol0/docs:ro+home=dir:/vol0/homes/pkg_a A",
                "work",
                Some("/vol0/homes/pkg_a"),
            ),
        ] {
            let mut entries = crate::linux_app::parse(row.as_bytes()).unwrap();
            let before = entries[0].clone();
            let saved_cfg = crate::system_config::SystemConfig::default();
            let (profiles, _) = synthesize_from_linux_entries(&entries);
            let target = install_target(&profiles, "pkg_a").unwrap();
            assert!(target.added_entry("two", "B").is_ok());
            let added = add_app_to_container(&mut entries, &saved_cfg, target, "two", "B").unwrap();
            assert_eq!(added.installed, crate::linux_app::InstalledEntry::Added(String::from("B")));
            assert!(added.catalog_changed);
            assert_eq!(added.share_group.as_deref(), Some(expected_group));
            assert_eq!(added.promoted, before.share_group.is_none());

            let saved = crate::linux_app::format_catalog(&entries).unwrap();
            if home.is_some() {
                assert!(saved.contains("#group-home\n"), "expected #group-home in:\n{saved}");
            }
            assert_eq!(crate::linux_app::parse(saved.as_bytes()).unwrap(), entries);
            assert_eq!(entries[0].share_group.as_deref(), Some(expected_group));
            assert_eq!(entries[1].share_group.as_deref(), Some(expected_group));
            assert_eq!((entries[0].home, entries[0].home_dir.as_deref()), (None, home));
            assert_eq!((entries[1].home, entries[1].home_dir.as_deref()), (None, home));
            let settings = |e: &Entry| (e.web, e.audio, e.vfs_ro, e.allow_grants, e.render, e.memory_mib, e.vcpus);
            assert_eq!(settings(&entries[1]), settings(&before));
            assert_eq!(entries[1].mounts, before.mounts);
            assert_eq!(entries[1].clipboard_policy, before.clipboard_policy);

            // Both applications share one container profile, and one guest when they have a folder home.
            let (after, apps) = synthesize_from_linux_entries(&entries);
            assert_eq!(after.len(), 1);
            assert!(after[0].shared);
            assert_eq!(after[0].id, added.profile_id);
            let placed = resolve_linux_placement(&apps[1], &after, &entries, &[]).unwrap();
            let ResolvedLinuxPlacement::CatalogEntry { catalog_index, profile_id, .. } = placed else {
                panic!("no catalog entry: {placed:?}");
            };
            assert_eq!(catalog_index, 1);
            assert_eq!(profile_id, after[0].id);
            for entry in &entries {
                assert_eq!(shares_home(entry, &after, &apps), home.is_some());
            }
        }

        // Switching a saved profile to Temporary clears home_dir on the added entry.
        let entries = crate::linux_app::parse(b"pkg_a one+share=work+home=dir:/vol0/homes/pkg_a A").unwrap();
        let (mut profiles, _) = synthesize_from_linux_entries(&entries);
        profiles[0].persistence = LaunchPersistence::Temporary;
        assert_eq!(profiles[0].added_entry("two", "B").unwrap().home_dir, None);

        // Containers with a legacy CRANVOL1 home volume or a mount without a folder home are rejected.
        for row in [
            "pkg_a one+share=work+mount=docs=/vol0/docs:ro A",
            "pkg_a one+mount=docs=/vol0/docs:ro A",
            "pkg_a one+share=work+home=00112233445566778899aabbccddeeff A",
            "pkg_a one+home=00112233445566778899aabbccddeeff A",
        ] {
            let entries = crate::linux_app::parse(row.as_bytes()).unwrap();
            let (profiles, _) = synthesize_from_linux_entries(&entries);
            assert!(profiles[0].added_entry("two", "B").is_err(), "{row}");
        }
    }

    #[test]
    fn a_repeated_install_saves_a_container_that_the_first_one_did_not_save() {
        let entries = crate::linux_app::parse(b"pkg_a one+share=work A\npkg_a two+share=work B").unwrap();
        let (_, mut apps) = synthesize_from_linux_entries(&entries);
        let mine = ContainerTarget::Assigned(String::from("mine"));
        assert!(joins_container(&[], &apps[1], &mine, true));
        assert!(joins_container(&[], &apps[1], &mine, false));

        // The user moved the application to another container after the first install.
        apps[1].container_target = ContainerTarget::Dedicated;
        let saved = [apps[1].clone()];
        assert!(!joins_container(&saved, &apps[1], &mine, false));
        assert!(joins_container(&saved, &apps[1], &mine, true));
        apps[1].container_target = mine.clone();
        assert!(!joins_container(&saved, &apps[1], &mine, true));
    }

    #[test]
    fn only_applications_with_one_home_need_one_guest() {
        let place = |rows: &str| {
            let entries = crate::linux_app::parse(rows.as_bytes()).unwrap();
            let (profiles, apps) = synthesize_from_linux_entries(&entries);
            // The launcher gives an application the home of its container.
            apps.iter()
                .map(|app| match resolve_linux_placement(app, &profiles, &entries, &[]).unwrap() {
                    ResolvedLinuxPlacement::CatalogEntry { catalog_index, .. } => {
                        shares_home(&entries[catalog_index], &profiles, &apps)
                    }
                    ResolvedLinuxPlacement::Synthesized { entry, .. } => shares_home(&entry, &profiles, &apps),
                })
                .collect::<Vec<_>>()
        };
        const HOME: &str = "home=dir:/vol0/homes/a";
        for line in ["", "#group-home\n"] {
            assert_eq!(place(&format!("a one+share=work+{HOME} A\n{line}a two+share=work B\n")), [true, true]);
        }
        // One application, another image, another group or no home.
        assert_eq!(place(&format!("a one+share=work+{HOME} A\n")), [false]);
        assert_eq!(place(&format!("a one+share=work+{HOME} A\nb two+share=work B\n")), [false, false]);
        assert_eq!(place(&format!("a one+share=work+{HOME} A\na two+share=play B\n")), [false, false]);
        assert_eq!(place("a one+share=work A\na two+share=work B\n"), [false, false]);
        assert_eq!(place(&format!("a one+{HOME} A\na two+share=work B\n")), [false, false]);
        // Wine keeps its own guest, so it does not change the other application.
        assert_eq!(place(&format!("a one+share=work+{HOME} A\na steam+share=work B\n")), [false, false]);

        // A dedicated launch and a temporary launch do not use the home of the group.
        let rows = format!("a one+share=work+{HOME} A\na two+share=work B\n");
        let entries = crate::linux_app::parse(rows.as_bytes()).unwrap();
        let (profiles, mut apps) = synthesize_from_linux_entries(&entries);
        apps[1].container_target = ContainerTarget::Dedicated;
        let placed = resolve_linux_placement(&apps[1], &profiles, &entries, &[]).unwrap();
        let ResolvedLinuxPlacement::Synthesized { entry, .. } = placed else { panic!("{placed:?}") };
        assert_eq!((entry.home_dir.as_deref(), entry.share_group.as_deref()), (None, None));
        assert!(!shares_home(&entry, &profiles, &apps));
        assert!(!shares_home(&entries[0], &profiles, &apps));
    }

    #[test]
    fn filters_combos_and_demos_cleanly() {
        let demo = Entry::new(
            "venus".into(),
            "venuscheck".into(),
            "Venus GPU Check".into(),
            false, false, false, None, Some(Backend::Venus), false, false, None, None, None, 0, 0,
        ).unwrap();
        let combo = Entry::new(
            "shared_chrome_keepassxc".into(),
            "shared".into(),
            "Chrome + KeePassXC".into(),
            true, true, false, None, Some(Backend::Venus), false, false, None, None, None, 0, 0,
        ).unwrap();
        let chrome = Entry::new(
            "chrome".into(),
            "chrome".into(),
            "Google Chrome".into(),
            true, true, false, None, Some(Backend::Venus), false, false, None, None, None, 0, 0,
        ).unwrap();
        assert!(is_demo_or_combo_entry(&demo));
        assert!(is_demo_or_combo_entry(&combo));
        assert!(!is_demo_or_combo_entry(&chrome));

        let (profs, apps) = synthesize_from_linux_entries(&[demo, combo, chrome]);
        assert_eq!(profs.len(), 1);
        assert_eq!(apps.len(), 1);
        assert_eq!(apps[0].label, "Google Chrome");
    }

    #[test]
    fn focus_rule_distinguishes_saved_and_temporary_across_launch_triggers() {
        // App Open (System Settings -> Apps -> Open):
        // Temporary never focuses a running Saved (or Temporary) session; Saved focuses only Saved.
        assert_eq!(
            focus_rule_for_launch(LaunchTrigger::AppOpen { has_open_file: false }, true),
            FocusRunningSession::Never
        );
        assert_eq!(
            focus_rule_for_launch(LaunchTrigger::AppOpen { has_open_file: false }, false),
            FocusRunningSession::MatchingMode { saved: true }
        );
        assert_eq!(
            focus_rule_for_launch(LaunchTrigger::AppOpen { has_open_file: true }, false),
            FocusRunningSession::Never
        );

        // Explicit StartGuest (All Containers / context menu / VR):
        // Temporary always starts fresh; Saved focuses only a running Saved session (never Temporary).
        assert_eq!(
            focus_rule_for_launch(LaunchTrigger::ExplicitGuestStart, true),
            FocusRunningSession::Never
        );
        assert_eq!(
            focus_rule_for_launch(LaunchTrigger::ExplicitGuestStart, false),
            FocusRunningSession::MatchingMode { saved: true }
        );

        // Launcher / Dock icon (OpenOrResumeContainer):
        // Only focuses a running session matching the configured mode; switching Saved <-> Temporary
        // never raises the opposite mode.
        assert_eq!(
            focus_rule_for_launch(LaunchTrigger::ContainerIcon, true),
            FocusRunningSession::MatchingMode { saved: false }
        );
        assert_eq!(
            focus_rule_for_launch(LaunchTrigger::ContainerIcon, false),
            FocusRunningSession::MatchingMode { saved: true }
        );
    }

    #[test]
    fn ephemeral_session_applies_only_to_temporary_override_of_persistent_home() {
        let entries = crate::linux_app::parse(
            b"desktop note_dir+home=dir:/vol0/homes/note NoteDir\n\
              desktop note_vol+home=00112233445566778899aabbccddeeff NoteVol\n\
              desktop calc Calc\n",
        )
        .unwrap();
        let (persistent_dir, persistent_vol, stateless) = (&entries[0], &entries[1], &entries[2]);
        assert!(persistent_dir.has_persistent_home());
        assert!(persistent_vol.has_persistent_home());
        assert!(!stateless.has_persistent_home());

        assert!(is_ephemeral_session(persistent_dir, true));
        assert!(!is_ephemeral_session(persistent_dir, false));
        assert!(is_ephemeral_session(persistent_vol, true));
        assert!(!is_ephemeral_session(persistent_vol, false));
        assert!(!is_ephemeral_session(stateless, true));
        assert!(!is_ephemeral_session(stateless, false));
    }
}
