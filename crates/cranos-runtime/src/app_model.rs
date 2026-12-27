#![forbid(unsafe_code)]
//! Cleanly separated Apps vs. Containers configuration model (`#3`, `#4`, `#14`).
//!
//! - A [`ContainerProfile`] defines an execution sandbox (image, shared vs. isolated,
//!   persistence/home, host mounts, GPU/audio/web/clipboard/VR capabilities, dynamic RAM/vCPUs).
//! - An [`AppRecord`] defines a single launchable application (Native, Linux/AUR, or Windows)
//!   with its command/executable, runtime backend (`Native`, `LinuxContainer`, `LinuxWine`,
//!   `Windows11Vm`), and container assignment (`Assigned(profile_id)`, `AnyShared`, or `Dedicated`).
//! - Combo `"x+y"` entries and dev demos are explicitly filtered out of the user-facing model.

use alloc::string::String;
use alloc::vec::Vec;

use crate::block_volume;
use crate::clipboard::ClipboardPolicy;
use crate::linux_app::{Entry, EntryParts, OpenVrRuntime, WineLaunchSpec};
use crate::notices::push_u64_dec;
use crate::render::Backend;
use crate::system_config::LaunchPersistence;
use crate::vfs_bridge::{ContainerMount, MAX_CONTAINER_MOUNTS, MountMode};

fn join_parts(parts: &[&str]) -> String {
    let total: usize = parts.iter().map(|s| s.len()).sum();
    let mut out = String::with_capacity(total);
    for p in parts {
        out.push_str(p);
    }
    out
}

const fn mount_mode_debug_str(mode: MountMode) -> &'static str {
    match mode {
        MountMode::ReadOnly => "ReadOnly",
        MountMode::CopyOnWrite => "CopyOnWrite",
        MountMode::ReadWrite => "ReadWrite",
    }
}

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
    /// Writes the encoded target string directly into `out` without allocating an intermediate `String`.
    pub fn write_encoded(&self, out: &mut impl core::fmt::Write) -> Result<(), &'static str> {
        match self {
            Self::Assigned(id) => {
                if !valid_id(id) {
                    return Err("invalid assigned container profile id");
                }
                out.write_str("assigned:").map_err(|_| "format failed")?;
                out.write_str(id).map_err(|_| "format failed")
            }
            Self::AnyShared => out.write_str("any_shared").map_err(|_| "format failed"),
            Self::Dedicated => out.write_str("dedicated").map_err(|_| "format failed"),
        }
    }

    pub fn encode(&self) -> Result<String, &'static str> {
        let mut out = String::with_capacity(match self {
            Self::Assigned(id) => 9 + id.len(),
            Self::AnyShared | Self::Dedicated => 10,
        });
        self.write_encoded(&mut out)?;
        Ok(out)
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

    /// Writes the human-readable target label into `out` without allocating.
    pub fn write_label(&self, out: &mut impl core::fmt::Write) {
        let _ = match self {
            Self::Assigned(id) => out
                .write_str("Container: ")
                .and_then(|()| out.write_str(id)),
            Self::AnyShared => out.write_str("Any Shared Container"),
            Self::Dedicated => out.write_str("Dedicated Container"),
        };
    }

    pub fn label(&self) -> String {
        let mut out = String::with_capacity(match self {
            Self::Assigned(id) => 11 + id.len(),
            Self::AnyShared | Self::Dedicated => 20,
        });
        self.write_label(&mut out);
        out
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

#[derive(Clone, Copy)]
struct LaunchEntrySpec<'a> {
    program: &'a str,
    app_label: &'a str,
    shared: bool,
    share_group: Option<&'a str>,
    include_home: bool,
    include_mounts: bool,
    keep_memory: bool,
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

    fn build_launch_entry(&self, spec: LaunchEntrySpec<'_>) -> Result<Entry, &'static str> {
        if self.home.is_some() && self.home_dir.is_some() {
            return Err("choose either CRANVOL1 home or native directory home");
        }
        let resolved_group = if spec.shared {
            Some(String::from(spec.share_group.unwrap_or(self.id.as_str())))
        } else {
            None
        };
        let (home, home_dir) = if spec.include_home {
            if let Some(ref hd) = self.home_dir {
                (None, Some(hd.clone()))
            } else {
                (self.home, None)
            }
        } else {
            if let Some(ref hd) = self.home_dir {
                crate::linux_app::validate_home_dir(hd)?;
            }
            (None, None)
        };
        let mounts = if spec.include_mounts {
            self.mounts.clone()
        } else {
            for (idx, m) in self.mounts.iter().enumerate() {
                m.validate()?;
                if self.mounts[..idx].iter().any(|prev| prev.alias == m.alias) {
                    return Err("duplicate container mount alias");
                }
            }
            Vec::new()
        };
        Entry::from_parts(EntryParts {
            image: &self.image,
            program: spec.program,
            label: spec.app_label,
            web: self.web,
            audio: self.audio,
            vfs_ro: self.vfs_ro,
            allow_grants: self.allow_grants,
            clipboard_policy: self.clipboard_policy,
            mounts,
            share_group: resolved_group,
            home,
            home_dir,
            render: self.render,
            nvenc: self.nvenc,
            vrbus: self.vrbus,
            openvr: self.openvr,
            extra: None,
            vr_grant: None,
            memory_mib: self.memory_mib,
            vcpus: self.vcpus,
            keep_memory: spec.keep_memory,
        })
    }

    /// Converts this profile + a concrete program into an executable [`Entry`].
    pub fn to_launch_entry(&self, program: &str, app_label: &str) -> Result<Entry, &'static str> {
        self.build_launch_entry(LaunchEntrySpec {
            program,
            app_label,
            shared: self.shared,
            share_group: self.share_group.as_deref(),
            include_home: true,
            include_mounts: true,
            keep_memory: self.keep_memory,
        })
    }

    /// Returns the catalog entry of an application in this container.
    pub fn app_entry(&self, program: &str, app_label: &str) -> Result<Entry, &'static str> {
        self.build_launch_entry(LaunchEntrySpec {
            program,
            app_label,
            shared: self.shared,
            share_group: self.share_group.as_deref(),
            include_home: self.persistence != LaunchPersistence::Temporary,
            include_mounts: true,
            keep_memory: self.keep_memory,
        })
    }

    /// Checks whether this container can accept another application sharing its session and home.
    pub fn check_can_add_app(&self) -> Result<(), String> {
        let has_home_dir = self.persistence == LaunchPersistence::Saved && self.home_dir.is_some();
        let has_volume_home =
            self.persistence == LaunchPersistence::Saved && self.home.is_some() && !has_home_dir;
        if has_volume_home {
            return Err(join_parts(&[
                "'",
                &self.label,
                "' uses a home volume, which only one application can use. Switch its home to a folder in System Settings first.",
            ]));
        }
        if !has_home_dir && !self.mounts.is_empty() {
            return Err(join_parts(&[
                "'",
                &self.label,
                "' has a mounted folder without a folder home. Switch its home to a folder in System Settings first.",
            ]));
        }
        Ok(())
    }

    /// Returns the catalog entry of an application that a package adds to this container. The
    /// applications of one container share one session and one folder home.
    pub fn added_entry(&self, program: &str, app_label: &str) -> Result<Entry, String> {
        self.check_can_add_app()?;
        let group = self
            .share_group
            .as_deref()
            .filter(|g| crate::linux_app::valid_share_group(g))
            .unwrap_or("desktop");
        self.build_launch_entry(LaunchEntrySpec {
            program,
            app_label,
            shared: true,
            share_group: Some(group),
            include_home: self.persistence != LaunchPersistence::Temporary,
            include_mounts: true,
            keep_memory: self.keep_memory,
        })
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
        let matches_id = ids.profile_id_eq(entry, &target.id);
        let matches_home = target.home_dir.is_some()
            && entry.home_dir == target.home_dir
            && entry.share_group == target.share_group;
        if entry.image() == target.image && (matches_id || matches_home) {
            members.push(idx);
        }
    }
    members
}

fn share_group_taken(entries: &[Entry], image: &str, members: &[usize], candidate: &str) -> bool {
    entries.iter().enumerate().any(|(idx, e)| {
        e.image() == image && !members.contains(&idx) && e.share_group.as_deref() == Some(candidate)
    })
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
    if let Some(&first_idx) = members.first() {
        let prog = entries[first_idx].program();
        if members.iter().all(|&i| entries[i].program() == prog)
            && crate::linux_app::valid_share_group(prog)
            && !share_group_taken(entries, &target.image, members, prog)
        {
            return String::from(prog);
        }
    }
    if !share_group_taken(entries, &target.image, members, "desktop") {
        return String::from("desktop");
    }
    let mut candidate = String::with_capacity(8);
    for n in 2..=64u32 {
        candidate.clear();
        candidate.push_str("group");
        push_u64_dec(&mut candidate, u64::from(n));
        if !share_group_taken(entries, &target.image, members, &candidate) {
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
    // The row in the catalog decides, see [`entry_matches_profile_boundary`].
    let keep_memory = members
        .first()
        .map_or(target.keep_memory, |&index| entries[index].keep_memory);
    let added = target
        .build_launch_entry(LaunchEntrySpec {
            program,
            app_label,
            shared: true,
            share_group: Some(&group),
            include_home: target.persistence != LaunchPersistence::Temporary,
            include_mounts: true,
            keep_memory,
        })
        .map_err(String::from)?;

    let mut promoted = !target.shared;
    for &idx in &members {
        if entries[idx].share_group.as_deref() != Some(group.as_str()) {
            match entries[idx].share_group.as_mut() {
                Some(existing) => assign_str(existing, &group),
                None => entries[idx].share_group = Some(group.clone()),
            }
            promoted = true;
        }
        if entries[idx].home_dir.is_none()
            && entries[idx].home.is_none()
            && added.home_dir.is_some()
        {
            entries[idx].home_dir.clone_from(&added.home_dir);
        }
    }
    let installed = crate::linux_app::register_install(entries, added);
    let has_saved_profile = saved.profiles.iter().any(|p| p.id == target.id);
    let profile_id = if has_saved_profile {
        target.id.clone()
    } else {
        let mut ids = LinuxIds::new(saved);
        let mut resolved: Option<String> = None;
        for entry in entries.iter() {
            if !is_catalog_user_entry(entry) {
                continue;
            }
            let is_match = entry.image() == target.image && entry.program() == program;
            ids.with_profile_id(entry, |pid| {
                if is_match {
                    match resolved.as_mut() {
                        Some(dst) => assign_str(dst, pid),
                        None => resolved = Some(String::from(pid)),
                    }
                }
            });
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
        match profile.share_group.as_mut() {
            Some(existing) => assign_str(existing, group),
            None => profile.share_group = Some(group.clone()),
        }
        changed = true;
    }
    if added.profile_id != old_profile_id {
        for app in &mut cfg.apps {
            if let ContainerTarget::Assigned(ref mut id) = app.container_target
                && id == old_profile_id
            {
                assign_str(id, &added.profile_id);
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
                (Some(_), Some(_)) => Err(join_parts(&[
                    "More than one container uses ",
                    wanted,
                    ".img. Choose one of them.",
                ])),
                (Some(only), None) => Ok(only),
                (None, _) => Err(join_parts(&["There is no container '", wanted, "'"])),
            }
        },
        Ok,
    )?;
    if found.image == "pkgbuilder" {
        return Err(String::from(
            "The package builder cannot take an application",
        ));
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
    matches!(
        prog,
        "venuscheck" | "nvencprobe" | "shared" | "calc" | "pkgbuilder"
    )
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

#[inline]
fn contains_ascii_ignore_case(haystack: &str, needle: &[u8]) -> bool {
    crate::desktop_services_hotpath::find_ascii_ci_pos(haystack.as_bytes(), needle).is_some()
}

#[inline]
fn ends_with_ascii_ignore_case(haystack: &[u8], lower_suffix: &[u8]) -> bool {
    haystack.len() >= lower_suffix.len()
        && haystack[haystack.len() - lower_suffix.len()..].eq_ignore_ascii_case(lower_suffix)
}

#[inline]
fn starts_with_ascii_ignore_case(haystack: &[u8], lower_prefix: &[u8]) -> bool {
    haystack.len() >= lower_prefix.len()
        && haystack[..lower_prefix.len()].eq_ignore_ascii_case(lower_prefix)
}

pub fn is_demo_or_combo_entry(entry: &Entry) -> bool {
    let prog = entry.program();
    if is_demo_or_combo_program(prog) {
        return true;
    }
    entry.label.contains(" + ")
        || contains_ascii_ignore_case(&entry.label, b"demo")
        || contains_ascii_ignore_case(&entry.label, b"gpu check")
        || contains_ascii_ignore_case(&entry.label, b"venus check")
        || contains_ascii_ignore_case(&entry.label, b"nvenc probe")
        || contains_ascii_ignore_case(&entry.label, b"chrome,calc")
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
        Self {
            saved,
            app_prefixes: Vec::new(),
            profile_prefixes: Vec::new(),
        }
    }

    pub fn app_id(&mut self, image: &str, program: &str) -> String {
        use crate::hotkeys::HotkeyAction;
        use crate::system_config::BootApp;

        let parts = ["linux_", image, "_", program];
        let raw_len = 6 + image.len() + 1 + program.len();
        linux_id_parts(&parts, raw_len, image, &mut self.app_prefixes, |old| {
            // A saved command identifies the original app even after a reorder.
            if let Some(app) = self.saved.apps.iter().find(|a| a.id == old) {
                return app.source == AppSource::Linux && app.command == program;
            }
            raw_len == 64
                || self
                    .saved
                    .boot_apps
                    .iter()
                    .any(|b| matches!(b, BootApp::App(id) if id == old))
                || self
                    .saved
                    .hotkeys
                    .iter()
                    .any(|h| matches!(&h.action, HotkeyAction::LaunchApp(id) if id == old))
        })
    }

    fn with_profile_id<R>(&mut self, entry: &Entry, f: impl FnOnce(&str) -> R) -> R {
        let name = entry
            .share_group
            .as_deref()
            .unwrap_or_else(|| if entry.vrbus { "vr" } else { entry.program() });
        let img = entry.image();
        let parts = [img, "_", name];
        let raw_len = img.len() + 1 + name.len();
        with_linux_id_parts(
            &parts,
            raw_len,
            img,
            &mut self.profile_prefixes,
            |old| {
                let assigned = |a: &AppRecord| matches!(&a.container_target, ContainerTarget::Assigned(id) if id == old);
                // A dedicated profile belongs to one program. Keep its home with that
                // program even when another row now precedes it in the catalog.
                if entry.share_group.is_none()
                    && !entry.vrbus
                    && let Some(owner) = self.saved.apps.iter().find(|a| {
                        assigned(a)
                            && a.source == AppSource::Linux
                            && sanitized_parts_eq(&[img, "_", &a.command], old)
                    })
                {
                    return owner.command == entry.program();
                }
                raw_len == 64
                    || self
                        .saved
                        .profiles
                        .iter()
                        .any(|p| p.id == old && p.image == img)
                    || self.saved.apps.iter().any(assigned)
            },
            f,
        )
    }

    fn profile_id(&mut self, entry: &Entry) -> String {
        self.with_profile_id(entry, |s| String::from(s))
    }

    fn profile_id_eq(&mut self, entry: &Entry, expected: &str) -> bool {
        self.with_profile_id(entry, |id| id == expected)
    }
}

fn sanitize_parts(parts: &[&str], _out_len_hint: usize) -> String {
    let mut buf = [0u8; 64];
    let len = sanitize_parts_to_stack(parts, &mut buf);
    let s = core::str::from_utf8(&buf[..len]).unwrap_or("item");
    String::from(s)
}

#[inline]
fn sanitize_byte(b: u8) -> u8 {
    if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.') {
        b.to_ascii_lowercase()
    } else {
        b'_'
    }
}

fn sanitize_parts_to_stack(parts: &[&str], buf: &mut [u8; 64]) -> usize {
    let mut len = 0usize;
    for part in parts {
        for b in part.bytes() {
            if len >= 64 {
                return len;
            }
            buf[len] = sanitize_byte(b);
            len += 1;
        }
    }
    if len == 0 {
        buf[..4].copy_from_slice(b"item");
        return 4;
    }
    len
}

fn sanitized_parts_eq(parts: &[&str], target: &str) -> bool {
    let mut buf = [0u8; 64];
    let len = sanitize_parts_to_stack(parts, &mut buf);
    target.as_bytes() == &buf[..len]
}

fn compact_linux_id_to_stack(parts: &[&str], image: &str, buf: &mut [u8; 61]) -> usize {
    use sha2::{Digest, Sha256};

    let mut hasher = Sha256::new().chain_update(image).chain_update([0]);
    for part in parts {
        hasher.update(part.as_bytes());
    }
    let digest = hasher.finalize();
    let suffix = u64::from_be_bytes(digest[..8].try_into().unwrap());

    let mut san = [0u8; 64];
    let san_len = sanitize_parts_to_stack(parts, &mut san);
    let prefix_len = san_len.min(44);
    buf[..prefix_len].copy_from_slice(&san[..prefix_len]);
    buf[prefix_len] = b'.';
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for i in 0..16 {
        let shift = (15 - i) * 4;
        buf[prefix_len + 1 + i] = HEX[((suffix >> shift) & 0xF) as usize];
    }
    prefix_len + 17
}

fn with_linux_id_parts<R>(
    parts: &[&str],
    raw_len: usize,
    image: &str,
    prefixes: &mut Vec<(String, String)>,
    referenced: impl FnOnce(&str) -> bool,
    f: impl FnOnce(&str) -> R,
) -> R {
    let mut san_buf = [0u8; 64];
    let san_len = sanitize_parts_to_stack(parts, &mut san_buf);
    let san_str = core::str::from_utf8(&san_buf[..san_len]).unwrap_or("item");
    if raw_len < 64 {
        return f(san_str);
    }
    let mut compact_buf = [0u8; 61];
    let compact_len = compact_linux_id_to_stack(parts, image, &mut compact_buf);
    let compact = core::str::from_utf8(&compact_buf[..compact_len]).unwrap_or("item");
    if let Some((_, owner)) = prefixes.iter().find(|(key, _)| key.as_str() == san_str) {
        if owner.as_str() == compact {
            return f(san_str);
        }
    } else if referenced(san_str) {
        prefixes.push((String::from(san_str), String::from(compact)));
        return f(san_str);
    }
    f(compact)
}

fn linux_id_parts(
    parts: &[&str],
    raw_len: usize,
    image: &str,
    prefixes: &mut Vec<(String, String)>,
    referenced: impl FnOnce(&str) -> bool,
) -> String {
    with_linux_id_parts(parts, raw_len, image, prefixes, referenced, |s| {
        String::from(s)
    })
}

/// The installer can encounter either a retained ID or the new form.
pub fn matches_linux_install(app: &AppRecord, image: &str, program: &str) -> bool {
    if app.source != AppSource::Linux || app.command != program {
        return false;
    }
    let parts = ["linux_", image, "_", program];
    let raw_len = 6 + image.len() + 1 + program.len();
    if sanitized_parts_eq(&parts, &app.id) {
        return true;
    }
    if raw_len >= 64 {
        let mut compact_buf = [0u8; 61];
        let compact_len = compact_linux_id_to_stack(&parts, image, &mut compact_buf);
        return app.id.as_bytes() == &compact_buf[..compact_len];
    }
    false
}

/// Synthesizes clean separated [`ContainerProfile`] and [`AppRecord`] lists from legacy `LINUX.CFG`
/// entries, filtering out all dev demos and `"x+y"` combo entries.
pub fn synthesize_from_linux_entries(entries: &[Entry]) -> (Vec<ContainerProfile>, Vec<AppRecord>) {
    let saved = crate::system_config::SystemConfig::default();
    synthesize_linux_catalog(entries, &mut LinuxIds::new(&saved))
}

fn format_profile_label(entry: &Entry) -> String {
    if entry.vrbus {
        let img = entry.image();
        let mut s = String::with_capacity(15 + img.len());
        s.push_str("VR Container (");
        s.push_str(img);
        s.push(')');
        s
    } else if let Some(ref grp) = entry.share_group {
        let img = entry.image();
        let mut s = String::with_capacity(11 + grp.len() + img.len());
        s.push_str("Shared: ");
        s.push_str(grp);
        s.push_str(" (");
        s.push_str(img);
        s.push(')');
        s
    } else {
        let mut s = String::with_capacity(entry.label.len() + 10);
        s.push_str(&entry.label);
        s.push_str(" Container");
        s
    }
}

pub fn synthesize_linux_catalog(
    entries: &[Entry],
    ids: &mut LinuxIds<'_>,
) -> (Vec<ContainerProfile>, Vec<AppRecord>) {
    let cap = entries.len();
    let mut profiles: Vec<ContainerProfile> = Vec::with_capacity(cap.min(MAX_CONTAINER_PROFILES));
    let mut apps: Vec<AppRecord> = Vec::with_capacity(cap.min(MAX_APP_RECORDS));
    let mut prof_slots = [HashSlot::EMPTY; 64];
    let mut app_slots = [HashSlot::EMPTY; 256];
    let prof_mask = prof_slots.len() - 1;
    let app_mask = app_slots.len() - 1;

    for entry in entries {
        if !is_catalog_user_entry(entry) {
            continue;
        }
        let prof_id = ids.profile_id(entry);
        let prof_hash = fnv1a_32(&[prof_id.as_bytes()]);
        if profiles.len() < MAX_CONTAINER_PROFILES
            && find_slot(&prof_slots, prof_mask, prof_hash, |i| {
                profiles[i].id == prof_id
            })
            .is_none()
        {
            let new_idx = profiles.len();
            let prof_label = format_profile_label(entry);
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
            insert_first_slot(&mut prof_slots, prof_mask, prof_hash, new_idx, |_| false);
        }
        let app_id = ids.app_id(entry.image(), entry.program());
        let app_hash = fnv1a_32(&[app_id.as_bytes()]);
        if apps.len() < MAX_APP_RECORDS
            && find_slot(&app_slots, app_mask, app_hash, |i| apps[i].id == app_id).is_none()
        {
            let new_idx = apps.len();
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
            insert_first_slot(&mut app_slots, app_mask, app_hash, new_idx, |_| false);
        }
    }
    (profiles, apps)
}

pub fn sanitize_id(raw: &str) -> String {
    sanitize_parts(&[raw], raw.len())
}

fn sanitize_single_line(s: &str) -> Result<&str, &'static str> {
    if s.bytes().any(|b| b == b'\n' || b == b'\r') {
        return Err("config value must be single-line");
    }
    Ok(s)
}

#[inline]
fn push_profile_kv(out: &mut String, id: &str, field: &str, value: &str) {
    out.push_str("profile.");
    out.push_str(id);
    out.push('.');
    out.push_str(field);
    out.push('=');
    out.push_str(value);
    out.push('\n');
}

#[inline]
fn push_app_kv(out: &mut String, id: &str, field: &str, value: &str) {
    out.push_str("app.");
    out.push_str(id);
    out.push('.');
    out.push_str(field);
    out.push('=');
    out.push_str(value);
    out.push('\n');
}

pub fn encode_profiles(
    profiles: &[ContainerProfile],
    out: &mut String,
) -> Result<(), &'static str> {
    if profiles.len() > MAX_CONTAINER_PROFILES {
        return Err("too many container profiles");
    }
    out.reserve(profiles.len() * 192);
    let use_hash = profiles.len() > 8;
    let mut dup_slots = [HashSlot::EMPTY; 64];
    let dup_mask = dup_slots.len() - 1;

    for (i, p) in profiles.iter().enumerate() {
        if !valid_id(&p.id) || !valid_id(&p.image) {
            return Err("invalid container profile id or image");
        }
        if use_hash {
            let h = fnv1a_32(&[p.id.as_bytes()]);
            if find_slot(&dup_slots, dup_mask, h, |prev| profiles[prev].id == p.id).is_some() {
                return Err("duplicate container profile id");
            }
            insert_first_slot(&mut dup_slots, dup_mask, h, i, |_| false);
        } else if profiles[..i].iter().any(|prev| prev.id == p.id) {
            return Err("duplicate container profile id");
        }
        let label = sanitize_single_line(&p.label)?;
        push_profile_kv(out, &p.id, "label", label);
        push_profile_kv(out, &p.id, "image", &p.image);
        push_profile_kv(out, &p.id, "shared", if p.shared { "on" } else { "off" });
        if let Some(ref sg) = p.share_group {
            push_profile_kv(out, &p.id, "share_group", sanitize_single_line(sg)?);
        }
        push_profile_kv(out, &p.id, "persistence", p.persistence.as_str());
        if let Some(ref hd) = p.home_dir {
            push_profile_kv(out, &p.id, "home_dir", sanitize_single_line(hd)?);
        }
        if let Some(id) = p.home {
            out.push_str("profile.");
            out.push_str(&p.id);
            out.push_str(".home=");
            crate::linux_app::write_block_volume_hex(id, out);
            out.push('\n');
        }
        if !p.mounts.is_empty() {
            out.push_str("profile.");
            out.push_str(&p.id);
            out.push_str(".mounts=");
            for (idx, m) in p.mounts.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push_str(&m.alias);
                out.push('=');
                out.push_str(&m.host_path);
                out.push(':');
                out.push_str(m.mode.as_str());
            }
            out.push('\n');
        }
        out.push_str("profile.");
        out.push_str(&p.id);
        out.push_str(".caps=");
        let mut first_cap = true;
        for (enabled, tok) in [
            (p.web, "web"),
            (p.audio, "audio"),
            (p.vfs_ro, "vfs_ro"),
            (p.allow_grants, "grants"),
            (p.clipboard_policy == ClipboardPolicy::Auto, "clip_auto"),
            (p.nvenc, "nvenc"),
            (p.vrbus, "vrbus"),
        ] {
            if enabled {
                if !first_cap {
                    out.push(',');
                }
                out.push_str(tok);
                first_cap = false;
            }
        }
        out.push('\n');
        if let Some(r) = p.render {
            let rs = match r {
                Backend::Venus => "venus",
                Backend::DirectGpu => "direct",
                Backend::Hardware => "hardware",
                Backend::Reference => "reference",
            };
            push_profile_kv(out, &p.id, "render", rs);
        }
        if let Some(ovr) = p.openvr {
            let os = match ovr {
                OpenVrRuntime::OpenComposite => "opencomposite",
                OpenVrRuntime::SteamVr => "steamvr",
            };
            push_profile_kv(out, &p.id, "openvr", os);
        }
        if p.memory_mib > 0 {
            out.push_str("profile.");
            out.push_str(&p.id);
            out.push_str(".ram=");
            crate::openai_sse::push_u64_dec(out, p.memory_mib as u64);
            out.push('\n');
        }
        if p.vcpus > 0 {
            out.push_str("profile.");
            out.push_str(&p.id);
            out.push_str(".vcpus=");
            crate::openai_sse::push_u64_dec(out, p.vcpus as u64);
            out.push('\n');
        }
        if !p.keep_memory {
            push_profile_kv(out, &p.id, "keep_memory", "off");
        }
    }
    Ok(())
}

fn assign_str(dst: &mut String, value: &str) {
    dst.clear();
    dst.push_str(value);
}

fn assign_opt_str(dst: &mut Option<String>, value: &str) {
    if value.is_empty() {
        *dst = None;
    } else if let Some(existing) = dst {
        assign_str(existing, value);
    } else {
        *dst = Some(String::from(value));
    }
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
        "label" => assign_str(&mut p.label, value),
        "image" => {
            if !valid_id(value) {
                return Err("invalid profile image");
            }
            assign_str(&mut p.image, value);
        }
        "shared" => {
            p.shared = match value {
                "on" | "true" | "1" => true,
                "off" | "false" | "0" => false,
                _ => return Err("invalid profile shared flag"),
            };
        }
        "share_group" => assign_opt_str(&mut p.share_group, value),
        "persistence" => {
            p.persistence = LaunchPersistence::parse(value).ok_or("invalid profile persistence")?;
        }
        "home_dir" => assign_opt_str(&mut p.home_dir, value),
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
                    let (host_path, mode_s) =
                        rhs.rsplit_once(':').ok_or("malformed profile mount mode")?;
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
    out.reserve(apps.len() * 160);
    let use_hash = apps.len() > 8;
    let mut dup_slots = [HashSlot::EMPTY; 256];
    let dup_mask = dup_slots.len() - 1;

    for (i, a) in apps.iter().enumerate() {
        if !valid_id(&a.id) {
            return Err("invalid app id");
        }
        if use_hash {
            let h = fnv1a_32(&[a.id.as_bytes()]);
            if find_slot(&dup_slots, dup_mask, h, |prev| apps[prev].id == a.id).is_some() {
                return Err("duplicate app id");
            }
            insert_first_slot(&mut dup_slots, dup_mask, h, i, |_| false);
        } else if apps[..i].iter().any(|prev| prev.id == a.id) {
            return Err("duplicate app id");
        }
        push_app_kv(out, &a.id, "label", sanitize_single_line(&a.label)?);
        push_app_kv(out, &a.id, "source", a.source.as_str());
        push_app_kv(out, &a.id, "backend", a.backend.as_str());
        out.push_str("app.");
        out.push_str(&a.id);
        out.push_str(".target=");
        a.container_target.write_encoded(out)?;
        out.push('\n');
        push_app_kv(out, &a.id, "cmd", sanitize_single_line(&a.command)?);
        if let Some(ref sid) = a.steam_app_id {
            push_app_kv(out, &a.id, "steam_appid", sanitize_single_line(sid)?);
        }
        if let Some(ref root) = a.library_root {
            push_app_kv(out, &a.id, "lib_root", sanitize_single_line(root)?);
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
        "label" => assign_str(&mut a.label, value),
        "source" => a.source = AppSource::parse(value).ok_or("invalid app source")?,
        "backend" => a.backend = AppBackend::parse(value).ok_or("invalid app backend")?,
        "target" => a.container_target = ContainerTarget::parse(value)?,
        "cmd" => assign_str(&mut a.command, value),
        "steam_appid" => assign_opt_str(&mut a.steam_app_id, value),
        "lib_root" => assign_opt_str(&mut a.library_root, value),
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

/// Formats the managed Windows 11 image path for `raw` into `out` with zero heap
/// allocations when `out` has capacity.
pub fn normalize_windows_image_path_into(raw: &str, out: &mut String) {
    out.clear();
    let trimmed = raw.trim();
    if trimmed.contains(":/") {
        out.push_str(trimmed);
    } else {
        out.push_str("vol0:/cranos/");
        out.push_str(trimmed);
    }
}

/// Formats the Windows 11 overlay identifier for `(profile_id, temporary)` into `out` with zero
/// heap allocations when `out` has capacity.
pub fn write_windows_overlay_id_into(profile_id: &str, temporary: bool, out: &mut String) {
    out.clear();
    if temporary {
        out.push_str("ephemeral:");
        out.push_str(profile_id);
    } else {
        out.push_str(profile_id);
        out.push_str(".overlay");
    }
}

fn normalize_windows_image_path(raw: &str) -> String {
    let trimmed = raw.trim();
    let cap = if trimmed.contains(":/") {
        trimmed.len()
    } else {
        13 + trimmed.len()
    };
    let mut out = String::with_capacity(cap);
    normalize_windows_image_path_into(raw, &mut out);
    out
}

fn alloc_overlay_id(profile_id: &str, temporary: bool) -> String {
    let cap = if temporary {
        10 + profile_id.len()
    } else {
        profile_id.len() + 8
    };
    let mut out = String::with_capacity(cap);
    write_windows_overlay_id_into(profile_id, temporary, &mut out);
    out
}

/// Returns `true` strictly when `profile` represents a managed Windows VM disk image
/// (not a Linux container image, not a Wine profile, and not a physical/mixed disk spec).
pub fn is_windows_vm_profile(profile: &ContainerProfile) -> bool {
    let raw = profile.image.trim();
    if raw.is_empty() || raw.contains(',') || profile.vrbus || profile.openvr.is_some() {
        return false;
    }
    let b = raw.as_bytes();
    if b.eq_ignore_ascii_case(b"auto")
        || starts_with_ascii_ignore_case(b, b"disk:")
        || starts_with_ascii_ignore_case(b, b"nvme")
    {
        return false;
    }
    if !ends_with_ascii_ignore_case(b, b".img") {
        return false;
    }
    let file_name = raw.rsplit('/').next().unwrap_or(raw).as_bytes();
    let stem_len = file_name.len().saturating_sub(4);
    let stem = if ends_with_ascii_ignore_case(file_name, b".img") {
        &file_name[..stem_len]
    } else {
        file_name
    };
    stem.eq_ignore_ascii_case(b"win11")
        || starts_with_ascii_ignore_case(stem, b"win11_")
        || starts_with_ascii_ignore_case(stem, b"win11-")
        || stem.eq_ignore_ascii_case(b"windows")
        || starts_with_ascii_ignore_case(stem, b"windows_")
        || starts_with_ascii_ignore_case(stem, b"windows-")
        || starts_with_ascii_ignore_case(stem, b"windows11")
}

fn validate_windows_app_command(app: &AppRecord) -> Result<&str, String> {
    if app.backend != AppBackend::Windows11Vm {
        return Err(join_parts(&[
            "Application '",
            &app.label,
            "' is not configured for the Windows 11 VM backend.",
        ]));
    }
    // A saved backend override can pair a discovered host path with a Windows VM.
    // Check the path before selecting an image or reusing a running guest.
    if app.unquoted_command().is_empty() {
        return Err(join_parts(&[
            "Application '",
            &app.label,
            "' has no Windows executable command configured.",
        ]));
    }
    if app.uses_host_path() {
        return Err(join_parts(&[
            "Use ",
            AppBackend::LinuxWine.label(),
            " for this host app.",
        ]));
    }
    Ok(app.command.trim())
}

fn validate_assigned_windows_profile<'a>(
    pid: &str,
    prof: Option<&'a ContainerProfile>,
) -> Result<&'a ContainerProfile, String> {
    let Some(prof) = prof else {
        return Err(join_parts(&[
            "Assigned Windows container profile '",
            pid,
            "' does not exist.",
        ]));
    };
    if !is_windows_vm_profile(prof) {
        return Err(join_parts(&[
            "Assigned profile '",
            pid,
            "' ('",
            &prof.image,
            "') is not a compatible managed Windows 11 image.",
        ]));
    }
    Ok(prof)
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
    let exe_path = String::from(validate_windows_app_command(app)?);
    match &app.container_target {
        ContainerTarget::Assigned(pid) => {
            let prof =
                validate_assigned_windows_profile(pid, profiles.iter().find(|p| p.id == *pid))?;
            let temporary = prof.persistence == LaunchPersistence::Temporary;
            let overlay_id = alloc_overlay_id(&prof.id, temporary);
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
                let overlay_id = alloc_overlay_id(&prof.id, temporary);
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
            let mut pid = String::with_capacity(10 + app.id.len());
            pid.push_str("win11_ded_");
            pid.push_str(&app.id);
            let overlay_id = alloc_overlay_id(&pid, false);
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
        || path.split(['/', '\\']).any(|seg| seg == "..")
}

/// Zero-allocation borrowed validation view of a non-Steam Windows [`AppRecord`]'s Wine launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WineLaunchRef<'a> {
    /// Executable inside a granted host library root, mapped at `/host/<alias>/<relative_exe>`.
    LibraryMounted {
        host_root: &'a str,
        relative_exe: &'a str,
    },
    /// Guest-internal Windows drive-letter executable path (e.g. `C:\Program Files\...\app.exe`).
    GuestDrive { exe: &'a str },
}

/// Validates a non-Steam Windows [`AppRecord`]'s Wine executable path and optional `library_root`
/// confinement with zero heap allocations.
pub fn validate_wine_app_launch_ref<'a>(
    app: &'a AppRecord,
) -> Result<WineLaunchRef<'a>, &'static str> {
    let cmd = app.command.trim();
    if has_unsafe_path_segments(cmd) {
        return Err("invalid Wine executable path");
    }
    if let Some(ref root) = app.library_root {
        let clean_root = root.trim().trim_end_matches('/');
        if !clean_root.starts_with('/') || has_unsafe_path_segments(clean_root) {
            return Err("invalid Wine library root");
        }
        let Some(rel) = cmd
            .strip_prefix(clean_root)
            .and_then(|rest| rest.strip_prefix('/'))
        else {
            return Err("Wine executable escapes its granted library root");
        };
        if rel.is_empty() || has_unsafe_path_segments(rel) {
            return Err("invalid relative Wine executable path");
        }
        Ok(WineLaunchRef::LibraryMounted {
            host_root: clean_root,
            relative_exe: rel,
        })
    } else {
        let bytes = cmd.as_bytes();
        let is_win_drive = bytes.len() >= 3 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
        if !is_win_drive {
            return Err("Wine executable requires a granted library root or Windows drive path");
        }
        Ok(WineLaunchRef::GuestDrive { exe: cmd })
    }
}

fn build_mounted_wine_spec(alias: &str, rel: &str) -> Result<WineLaunchSpec, &'static str> {
    let mut guest_exe = String::with_capacity(7 + alias.len() + rel.len());
    guest_exe.push_str("/host/");
    guest_exe.push_str(alias);
    guest_exe.push('/');
    guest_exe.push_str(rel);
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
    Ok(spec)
}

/// Resolves a non-Steam Windows [`AppRecord`]'s executable strictly inside its granted
/// `library_root` (mapped at `/host/winapp/...`), keeping executable + workdir + args completely
/// separate from any document handoff (`CRANOS_OPEN_FILE`).
pub fn resolve_wine_app_launch(app: &AppRecord) -> Result<ResolvedWineLaunch, &'static str> {
    match validate_wine_app_launch_ref(app)? {
        WineLaunchRef::LibraryMounted {
            host_root,
            relative_exe,
        } => {
            let spec = build_mounted_wine_spec("winapp", relative_exe)?;
            Ok(ResolvedWineLaunch {
                mount: Some(ContainerMount {
                    alias: String::from("winapp"),
                    host_path: String::from(host_root),
                    mode: MountMode::CopyOnWrite,
                }),
                spec,
            })
        }
        WineLaunchRef::GuestDrive { exe } => {
            let spec = WineLaunchSpec {
                exe: String::from(exe),
                workdir: None,
                args: Vec::new(),
            };
            spec.validate()?;
            Ok(ResolvedWineLaunch { mount: None, spec })
        }
    }
}

fn entry_matches_profile_fields(
    catalog_entry: &Entry,
    prof: &ContainerProfile,
    program: &str,
    dedicated: bool,
) -> bool {
    let temporary = prof.persistence == LaunchPersistence::Temporary;
    let include_home = !temporary && !(dedicated && prof.shared);
    let expected_group = if dedicated || !prof.shared {
        None
    } else {
        Some(prof.share_group.as_deref().unwrap_or(prof.id.as_str()))
    };
    let expected_home_dir = if include_home {
        prof.home_dir.as_deref()
    } else {
        None
    };
    let expected_home = if include_home && expected_home_dir.is_none() {
        prof.home
    } else {
        None
    };
    let expected_mounts = if dedicated && prof.shared {
        &[][..]
    } else {
        prof.mounts.as_slice()
    };

    !is_demo_or_combo_entry(catalog_entry)
        && catalog_entry.program() == program
        && catalog_entry.image() == prof.image
        && catalog_entry.share_group.as_deref() == expected_group
        && catalog_entry.home == expected_home
        && catalog_entry.home_dir.as_deref() == expected_home_dir
        && catalog_entry.mounts.as_slice() == expected_mounts
        && catalog_entry.web == prof.web
        && catalog_entry.audio == prof.audio
        && catalog_entry.vfs_ro == prof.vfs_ro
        && catalog_entry.allow_grants == prof.allow_grants
        && catalog_entry.clipboard_policy == prof.clipboard_policy
        && catalog_entry.render == prof.render
        && catalog_entry.nvenc == prof.nvenc
        && catalog_entry.vrbus == prof.vrbus
        && catalog_entry.openvr == prof.openvr
        && catalog_entry.memory_mib == prof.memory_mib
        && catalog_entry.vcpus == prof.vcpus
        && catalog_entry.wine_launch.is_none()
}

fn validate_linux_app_scalars(
    prof: &ContainerProfile,
    program: &str,
    app_label: &str,
    dedicated: bool,
) -> Result<(), &'static str> {
    crate::linux_app::validate_entry_scalars(&crate::linux_app::EntryScalars {
        image: &prof.image,
        program,
        label: app_label.trim(),
        memory_mib: prof.memory_mib,
        vcpus: prof.vcpus,
        web: prof.web,
        render: prof.render,
        nvenc: prof.nvenc,
        vrbus: prof.vrbus,
        openvr: prof.openvr,
        extra: None,
        vr_grant: None,
    })?;
    if prof.mounts.len() > MAX_CONTAINER_MOUNTS {
        return Err("too many container mounts");
    }
    if !dedicated && prof.shared {
        let group = prof.share_group.as_deref().unwrap_or(prof.id.as_str());
        if !crate::linux_app::valid_share_group(group) {
            return Err("invalid container share group");
        }
    }
    if prof.persistence == LaunchPersistence::Temporary
        && let Some(ref hd) = prof.home_dir
    {
        crate::linux_app::validate_home_dir(hd)?;
    }
    Ok(())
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

fn err_assigned_profile_not_found(kind: &str, pid: &str, app_label: &str) -> String {
    join_parts(&[
        "Assigned ",
        kind,
        "container profile '",
        pid,
        "' not found for ",
        app_label,
    ])
}

fn err_no_shared_linux_profile(app_label: &str) -> String {
    join_parts(&[
        "No compatible shared container profile found for ",
        app_label,
    ])
}

fn err_no_linux_profile(app_label: &str) -> String {
    join_parts(&[
        "No compatible container image/profile found for ",
        app_label,
    ])
}

fn err_mount_table_full(prof_id: &str, what: &str, path: &str) -> String {
    let mut out = String::with_capacity(64 + prof_id.len() + what.len() + path.len());
    out.push_str("Container profile '");
    out.push_str(prof_id);
    out.push_str("' mount table is full (");
    push_u64_dec(&mut out, MAX_CONTAINER_MOUNTS as u64);
    out.push_str("); cannot mount ");
    out.push_str(what);
    out.push_str(" '");
    out.push_str(path);
    out.push('\'');
    out
}

fn select_linux_profile<'a>(
    app: &AppRecord,
    profiles: &'a [ContainerProfile],
    catalog: &[Entry],
    discovered_image_programs: &[(String, Vec<String>)],
) -> Result<&'a ContainerProfile, String> {
    match &app.container_target {
        ContainerTarget::Assigned(pid) => profiles
            .iter()
            .find(|p| p.id == *pid)
            .ok_or_else(|| err_assigned_profile_not_found("", pid, &app.label)),
        ContainerTarget::AnyShared => profiles
            .iter()
            .find(|p| {
                p.shared
                    && image_supports_program(
                        &p.image,
                        &app.command,
                        catalog,
                        discovered_image_programs,
                    )
            })
            .or_else(|| profiles.iter().find(|p| p.shared))
            .ok_or_else(|| err_no_shared_linux_profile(&app.label)),
        ContainerTarget::Dedicated => profiles
            .iter()
            .find(|p| {
                image_supports_program(&p.image, &app.command, catalog, discovered_image_programs)
            })
            .ok_or_else(|| err_no_linux_profile(&app.label)),
    }
}

/// Zero-allocation lookup helper resolving an existing matching catalog index and profile reference
/// for a [`AppBackend::LinuxContainer`] app (`None` if synthesis would be required).
pub fn resolve_linux_catalog_entry<'a>(
    app: &AppRecord,
    profiles: &'a [ContainerProfile],
    catalog: &[Entry],
    discovered_image_programs: &[(String, Vec<String>)],
) -> Result<Option<(usize, &'a ContainerProfile)>, String> {
    let prof = select_linux_profile(app, profiles, catalog, discovered_image_programs)?;
    let is_dedicated = matches!(app.container_target, ContainerTarget::Dedicated);
    validate_linux_app_scalars(prof, &app.command, &app.label, is_dedicated)
        .map_err(String::from)?;
    if is_dedicated && prof.shared {
        return Ok(None);
    }
    Ok(catalog
        .iter()
        .position(|e| entry_matches_profile_fields(e, prof, &app.command, is_dedicated))
        .map(|idx| (idx, prof)))
}

fn build_placement_entry(
    prof: &ContainerProfile,
    program: &str,
    app_label: &str,
    is_dedicated: bool,
) -> Result<(Entry, bool), String> {
    let temporary = prof.persistence == LaunchPersistence::Temporary;
    let include_home = !temporary && !(is_dedicated && prof.shared);
    let shared = !is_dedicated && prof.shared;
    let entry = prof
        .build_launch_entry(LaunchEntrySpec {
            program,
            app_label,
            shared,
            share_group: prof.share_group.as_deref(),
            include_home,
            include_mounts: !(is_dedicated && prof.shared),
            keep_memory: prof.keep_memory,
        })
        .map_err(String::from)?;
    Ok((entry, temporary))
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
    let prof = select_linux_profile(app, profiles, catalog, discovered_image_programs)?;
    let is_dedicated = matches!(app.container_target, ContainerTarget::Dedicated);
    validate_linux_app_scalars(prof, &app.command, &app.label, is_dedicated)
        .map_err(String::from)?;

    let allow_catalog = !is_dedicated || !prof.shared;
    if allow_catalog
        && let Some(idx) = catalog
            .iter()
            .position(|e| entry_matches_profile_fields(e, prof, &app.command, is_dedicated))
    {
        let share_group = if is_dedicated || !prof.shared {
            None
        } else {
            Some(String::from(
                prof.share_group.as_deref().unwrap_or(prof.id.as_str()),
            ))
        };
        return Ok(ResolvedLinuxPlacement::CatalogEntry {
            catalog_index: idx,
            profile_id: prof.id.clone(),
            profile_label: prof.label.clone(),
            share_group,
            image: prof.image.clone(),
        });
    }

    let (expected, temporary) =
        build_placement_entry(prof, &app.command, &app.label, is_dedicated)?;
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
        ContainerTarget::Assigned(pid) => profiles
            .iter()
            .find(|p| p.id == *pid)
            .ok_or_else(|| err_assigned_profile_not_found("Wine ", pid, &app.label))?,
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
    let is_dedicated = matches!(app.container_target, ContainerTarget::Dedicated);
    let (mut expected, temporary) = build_placement_entry(prof, program, &app.label, is_dedicated)?;

    if program == "wine" && app.command != "wine" && !app.command.is_empty() {
        let launch_ref = validate_wine_app_launch_ref(app).map_err(String::from)?;
        let spec = match launch_ref {
            WineLaunchRef::LibraryMounted {
                host_root: req_path,
                relative_exe,
            } => {
                let effective_alias: &str;
                if let Some(existing_alias) = expected.mounts.iter().find(|e| e.alias == "winapp") {
                    if existing_alias.host_path.trim_end_matches('/') != req_path
                        || existing_alias.mode != MountMode::CopyOnWrite
                    {
                        return Err(join_parts(&[
                            "Container profile '",
                            &prof.id,
                            "' mount alias '",
                            &existing_alias.alias,
                            "' (",
                            &existing_alias.host_path,
                            ":",
                            mount_mode_debug_str(existing_alias.mode),
                            ") conflicts with required Wine root '",
                            req_path,
                            "'",
                        ]));
                    }
                    effective_alias = "winapp";
                    build_mounted_wine_spec(effective_alias, relative_exe).map_err(String::from)?
                } else if let Some(existing_path) = expected.mounts.iter().find(|e| {
                    e.host_path.trim_end_matches('/') == req_path
                        && e.mode == MountMode::CopyOnWrite
                }) {
                    effective_alias = existing_path.alias.as_str();
                    build_mounted_wine_spec(effective_alias, relative_exe).map_err(String::from)?
                } else if expected.mounts.len() >= MAX_CONTAINER_MOUNTS {
                    return Err(err_mount_table_full(&prof.id, "Wine root", req_path));
                } else {
                    let spec =
                        build_mounted_wine_spec("winapp", relative_exe).map_err(String::from)?;
                    expected.mounts.push(ContainerMount {
                        alias: String::from("winapp"),
                        host_path: String::from(req_path),
                        mode: MountMode::CopyOnWrite,
                    });
                    spec
                }
            }
            WineLaunchRef::GuestDrive { exe } => {
                let spec = WineLaunchSpec {
                    exe: String::from(exe),
                    workdir: None,
                    args: Vec::new(),
                };
                spec.validate().map_err(String::from)?;
                spec
            }
        };
        expected = expected.with_wine_launch(spec).map_err(String::from)?;
    } else if let Some(ref root) = app.library_root {
        let clean = root.trim().trim_end_matches('/');
        if !clean.is_empty() {
            if let Some(existing_alias) = expected.mounts.iter().find(|e| e.alias == "winapp") {
                if existing_alias.host_path.trim_end_matches('/') != clean
                    || existing_alias.mode != MountMode::CopyOnWrite
                {
                    return Err(join_parts(&[
                        "Container profile '",
                        &prof.id,
                        "' mount alias '",
                        &existing_alias.alias,
                        "' conflicts with required Windows library root '",
                        clean,
                        "'",
                    ]));
                }
            } else if !expected.mounts.iter().any(|e| {
                e.host_path.trim_end_matches('/') == clean && e.mode == MountMode::CopyOnWrite
            }) {
                if expected.mounts.len() >= MAX_CONTAINER_MOUNTS {
                    return Err(err_mount_table_full(
                        &prof.id,
                        "Windows library root",
                        clean,
                    ));
                }
                expected.mounts.push(ContainerMount {
                    alias: String::from("winapp"),
                    host_path: String::from(clean),
                    mode: MountMode::CopyOnWrite,
                });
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
pub fn joins_container(
    saved: &[AppRecord],
    app: &AppRecord,
    container: &ContainerTarget,
    added: bool,
) -> bool {
    app.container_target != *container && (added || !saved.iter().any(|a| a.id == app.id))
}

#[inline]
fn apply_override_fields(existing: &mut AppRecord, saved: AppRecord) {
    if saved.source != existing.source {
        return;
    }
    match existing.source {
        AppSource::Native => {}
        AppSource::Linux => {
            if matches!(
                saved.backend,
                AppBackend::LinuxContainer | AppBackend::LinuxWine
            ) {
                existing.backend = saved.backend;
            }
            existing.container_target = saved.container_target;
        }
        AppSource::Windows => {
            if matches!(
                saved.backend,
                AppBackend::LinuxWine | AppBackend::Windows11Vm
            ) {
                existing.backend = saved.backend;
            }
            existing.container_target = saved.container_target;
        }
    }
}

#[inline]
fn index_and_apply_saved(
    discovered: &mut Vec<AppRecord>,
    saved_apps: Vec<AppRecord>,
    table: &mut [HashSlot],
) {
    let mask = table.len() - 1;
    for (idx, app) in discovered.iter().enumerate() {
        let h = fnv1a_32(&[app.id.as_bytes()]);
        insert_first_slot(table, mask, h, idx, |existing_idx| {
            discovered[existing_idx].id == app.id
        });
    }
    for saved in saved_apps {
        let h = fnv1a_32(&[saved.id.as_bytes()]);
        if let Some(existing_idx) = find_slot(table, mask, h, |idx| discovered[idx].id == saved.id)
        {
            apply_override_fields(&mut discovered[existing_idx], saved);
        } else if saved.source != AppSource::Native {
            let new_idx = discovered.len();
            discovered.push(saved);
            insert_first_slot(table, mask, h, new_idx, |_| false);
        }
    }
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
    if discovered.len().saturating_mul(saved_apps.len()) <= 2_048 {
        for saved in saved_apps {
            if let Some(existing) = discovered.iter_mut().find(|a| a.id == saved.id) {
                apply_override_fields(existing, saved);
            } else if saved.source != AppSource::Native {
                discovered.push(saved);
            }
        }
        return;
    }

    let cap = (discovered.len() + saved_apps.len())
        .saturating_mul(2)
        .next_power_of_two()
        .max(64);
    if cap <= 1024 {
        let mut stack_table = [HashSlot::EMPTY; 1024];
        index_and_apply_saved(discovered, saved_apps, &mut stack_table[..cap]);
    } else {
        let mut table = alloc::vec![HashSlot::EMPTY; cap];
        index_and_apply_saved(discovered, saved_apps, &mut table);
    }
}

/// Zero-allocation borrowed resolution summary for a Windows 11 VM placement lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowsTargetRef<'a> {
    /// Trimmed executable path configured for the guest.
    pub exe_path: &'a str,
    /// Matched managed Windows 11 profile, when assigned or resolved to a shared profile.
    pub profile: Option<&'a ContainerProfile>,
    /// Whether this target uses a shared guest session.
    pub shared: bool,
    /// Whether the target profile launches ephemerally.
    pub temporary: bool,
}

#[derive(Clone, Copy, Debug)]
struct HashSlot {
    hash: u32,
    index_plus_1: u32,
}

impl HashSlot {
    const EMPTY: Self = Self {
        hash: 0,
        index_plus_1: 0,
    };
}

#[inline]
fn fnv1a_32(parts: &[&[u8]]) -> u32 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for part in parts {
        for &b in *part {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    ((h >> 32) as u32) ^ (h as u32)
}

#[inline]
fn insert_first_slot(
    table: &mut [HashSlot],
    mask: usize,
    hash: u32,
    index: usize,
    mut matches: impl FnMut(usize) -> bool,
) {
    let mut pos = (hash as usize) & mask;
    loop {
        let slot = table[pos];
        if slot.index_plus_1 == 0 {
            table[pos] = HashSlot {
                hash,
                index_plus_1: (index + 1) as u32,
            };
            return;
        }
        if slot.hash == hash && matches((slot.index_plus_1 - 1) as usize) {
            return;
        }
        pos = (pos + 1) & mask;
    }
}

#[inline]
fn find_slot(
    table: &[HashSlot],
    mask: usize,
    hash: u32,
    mut matches: impl FnMut(usize) -> bool,
) -> Option<usize> {
    if table.is_empty() {
        return None;
    }
    let mut pos = (hash as usize) & mask;
    loop {
        let slot = table[pos];
        if slot.index_plus_1 == 0 {
            return None;
        }
        let idx = (slot.index_plus_1 - 1) as usize;
        if slot.hash == hash && matches(idx) {
            return Some(idx);
        }
        pos = (pos + 1) & mask;
    }
}

#[inline]
fn reset_slot_table(table: &mut Vec<HashSlot>, item_count: usize) -> usize {
    let cap = (item_count.max(1) * 2).next_power_of_two().max(16);
    table.clear();
    table.resize(cap, HashSlot::EMPTY);
    cap - 1
}

/// Flat open-addressed O(1) index accelerating profile/app/catalog lookups and zero-allocation
/// launcher queries across 100–500-app catalogs.
#[derive(Clone, Debug, Default)]
pub struct CatalogIndex {
    profile_slots: Vec<HashSlot>,
    app_slots: Vec<HashSlot>,
    steam_slots: Vec<HashSlot>,
    catalog_heads: Vec<u32>,
    catalog_next: Vec<u32>,
}

impl CatalogIndex {
    /// Creates an empty index whose backing vectors can be populated via [`Self::rebuild`].
    pub const fn new() -> Self {
        Self {
            profile_slots: Vec::new(),
            app_slots: Vec::new(),
            steam_slots: Vec::new(),
            catalog_heads: Vec::new(),
            catalog_next: Vec::new(),
        }
    }

    /// Builds a new index over `profiles`, `apps`, and `catalog`.
    pub fn build(profiles: &[ContainerProfile], apps: &[AppRecord], catalog: &[Entry]) -> Self {
        let mut idx = Self::new();
        idx.rebuild(profiles, apps, catalog);
        idx
    }

    /// Rebuilds the index in-place over updated slices, reusing existing vector capacities.
    pub fn rebuild(
        &mut self,
        profiles: &[ContainerProfile],
        apps: &[AppRecord],
        catalog: &[Entry],
    ) {
        let prof_mask = reset_slot_table(&mut self.profile_slots, profiles.len());
        for (i, p) in profiles.iter().enumerate() {
            let h = fnv1a_32(&[p.id.as_bytes()]);
            insert_first_slot(&mut self.profile_slots, prof_mask, h, i, |k| {
                profiles[k].id == p.id
            });
        }

        let app_mask = reset_slot_table(&mut self.app_slots, apps.len());
        let steam_count = apps.iter().filter(|a| a.steam_app_id.is_some()).count();
        let steam_mask = reset_slot_table(&mut self.steam_slots, steam_count);
        for (i, a) in apps.iter().enumerate() {
            let h = fnv1a_32(&[a.id.as_bytes()]);
            insert_first_slot(&mut self.app_slots, app_mask, h, i, |k| apps[k].id == a.id);
            if let Some(ref sid) = a.steam_app_id {
                let sh = fnv1a_32(&[sid.as_bytes()]);
                insert_first_slot(&mut self.steam_slots, steam_mask, sh, i, |k| {
                    apps[k].steam_app_id.as_deref() == Some(sid.as_str())
                });
            }
        }

        let cat_cap = (catalog.len().max(1) * 2).next_power_of_two().max(16);
        let cat_mask = cat_cap - 1;
        self.catalog_heads.clear();
        self.catalog_heads.resize(cat_cap, 0);
        self.catalog_next.clear();
        self.catalog_next.resize(catalog.len(), 0);
        // Walk backwards so linked lists preserve ascending catalog index order.
        for (i, entry) in catalog.iter().enumerate().rev() {
            let bucket = (fnv1a_32(&[entry.image().as_bytes(), b"\0", entry.program().as_bytes()])
                as usize)
                & cat_mask;
            self.catalog_next[i] = self.catalog_heads[bucket];
            self.catalog_heads[bucket] = (i + 1) as u32;
        }
    }

    /// Looks up a container profile by exact ID in O(1) average time with zero allocations.
    pub fn find_profile<'a>(
        &self,
        profiles: &'a [ContainerProfile],
        id: &str,
    ) -> Option<&'a ContainerProfile> {
        let mask = self.profile_slots.len().checked_sub(1)?;
        let h = fnv1a_32(&[id.as_bytes()]);
        find_slot(&self.profile_slots, mask, h, |idx| {
            profiles.get(idx).is_some_and(|p| p.id == id)
        })
        .and_then(|idx| profiles.get(idx))
    }

    /// Looks up an application record by exact ID in O(1) average time with zero allocations.
    pub fn find_app<'a>(&self, apps: &'a [AppRecord], id: &str) -> Option<&'a AppRecord> {
        let mask = self.app_slots.len().checked_sub(1)?;
        let h = fnv1a_32(&[id.as_bytes()]);
        find_slot(&self.app_slots, mask, h, |idx| {
            apps.get(idx).is_some_and(|a| a.id == id)
        })
        .and_then(|idx| apps.get(idx))
    }

    /// Looks up an application record by `steam_app_id` in O(1) average time with zero allocations.
    pub fn find_app_by_steam_id<'a>(
        &self,
        apps: &'a [AppRecord],
        steam_app_id: &str,
    ) -> Option<&'a AppRecord> {
        let mask = self.steam_slots.len().checked_sub(1)?;
        let h = fnv1a_32(&[steam_app_id.as_bytes()]);
        find_slot(&self.steam_slots, mask, h, |idx| {
            apps.get(idx)
                .is_some_and(|a| a.steam_app_id.as_deref() == Some(steam_app_id))
        })
        .and_then(|idx| apps.get(idx))
    }

    /// Looks up a synthesized/migrated Linux app for `(image, program)` matching
    /// [`matches_linux_install`] in O(1) time with zero heap allocations.
    pub fn find_linux_app<'a>(
        &self,
        apps: &'a [AppRecord],
        image: &str,
        program: &str,
    ) -> Option<&'a AppRecord> {
        let mask = self.app_slots.len().checked_sub(1)?;
        let parts = ["linux_", image, "_", program];
        let mut buf = [0u8; 64];
        let san_len = sanitize_parts_to_stack(&parts, &mut buf);
        let h1 = fnv1a_32(&[&buf[..san_len]]);
        if let Some(idx) = find_slot(&self.app_slots, mask, h1, |idx| {
            apps.get(idx)
                .is_some_and(|a| matches_linux_install(a, image, program))
        }) {
            return apps.get(idx);
        }
        let raw_len = 6 + image.len() + 1 + program.len();
        if raw_len >= 64 {
            let mut cbuf = [0u8; 61];
            let clen = compact_linux_id_to_stack(&parts, image, &mut cbuf);
            let h2 = fnv1a_32(&[&cbuf[..clen]]);
            if let Some(idx) = find_slot(&self.app_slots, mask, h2, |idx| {
                apps.get(idx)
                    .is_some_and(|a| matches_linux_install(a, image, program))
            }) {
                return apps.get(idx);
            }
        }
        None
    }

    /// Appends matching app indices into `out` filtering by optional backend, source, and
    /// case-insensitive ASCII substring query across label/command/id with zero heap allocations.
    pub fn filter_apps_into(
        &self,
        apps: &[AppRecord],
        backend: Option<AppBackend>,
        source: Option<AppSource>,
        query: &str,
        out: &mut Vec<usize>,
    ) {
        out.clear();
        let trimmed = query.trim();
        let qlen = trimmed.len().min(64);
        let needle = &trimmed.as_bytes()[..qlen];
        for (idx, app) in apps.iter().enumerate() {
            if let Some(b) = backend
                && app.backend != b
            {
                continue;
            }
            if let Some(s) = source
                && app.source != s
            {
                continue;
            }
            if !needle.is_empty()
                && !contains_ascii_ignore_case(&app.label, needle)
                && !contains_ascii_ignore_case(&app.command, needle)
                && !contains_ascii_ignore_case(&app.id, needle)
            {
                continue;
            }
            out.push(idx);
        }
    }

    fn image_supports_program_indexed(
        &self,
        image: &str,
        program: &str,
        catalog: &[Entry],
        discovered_image_programs: &[(String, Vec<String>)],
    ) -> bool {
        if let Some(mask) = self.catalog_heads.len().checked_sub(1) {
            let bucket = (fnv1a_32(&[image.as_bytes(), b"\0", program.as_bytes()]) as usize) & mask;
            let mut head = self.catalog_heads[bucket];
            while head != 0 {
                let idx = (head - 1) as usize;
                let entry = &catalog[idx];
                if !is_demo_or_combo_entry(entry)
                    && entry.image() == image
                    && entry.program() == program
                {
                    return true;
                }
                head = self.catalog_next[idx];
            }
        }
        discovered_image_programs
            .iter()
            .any(|(img, progs)| img == image && progs.iter().any(|p| p == program))
    }

    /// Resolves an existing catalog index + borrowed profile reference using the O(1) index
    /// (`0` heap allocations on hit).
    pub fn resolve_linux_catalog_entry<'a>(
        &self,
        app: &AppRecord,
        profiles: &'a [ContainerProfile],
        catalog: &[Entry],
        discovered_image_programs: &[(String, Vec<String>)],
    ) -> Result<Option<(usize, &'a ContainerProfile)>, String> {
        let prof = match &app.container_target {
            ContainerTarget::Assigned(pid) => self
                .find_profile(profiles, pid)
                .ok_or_else(|| err_assigned_profile_not_found("", pid, &app.label))?,
            ContainerTarget::AnyShared => profiles
                .iter()
                .find(|p| {
                    p.shared
                        && self.image_supports_program_indexed(
                            &p.image,
                            &app.command,
                            catalog,
                            discovered_image_programs,
                        )
                })
                .or_else(|| profiles.iter().find(|p| p.shared))
                .ok_or_else(|| err_no_shared_linux_profile(&app.label))?,
            ContainerTarget::Dedicated => profiles
                .iter()
                .find(|p| {
                    self.image_supports_program_indexed(
                        &p.image,
                        &app.command,
                        catalog,
                        discovered_image_programs,
                    )
                })
                .ok_or_else(|| err_no_linux_profile(&app.label))?,
        };
        let is_dedicated = matches!(app.container_target, ContainerTarget::Dedicated);
        validate_linux_app_scalars(prof, &app.command, &app.label, is_dedicated)
            .map_err(String::from)?;
        if is_dedicated && prof.shared {
            return Ok(None);
        }
        if let Some(mask) = self.catalog_heads.len().checked_sub(1) {
            let bucket =
                (fnv1a_32(&[prof.image.as_bytes(), b"\0", app.command.as_bytes()]) as usize) & mask;
            let mut head = self.catalog_heads[bucket];
            while head != 0 {
                let idx = (head - 1) as usize;
                if entry_matches_profile_fields(&catalog[idx], prof, &app.command, is_dedicated) {
                    return Ok(Some((idx, prof)));
                }
                head = self.catalog_next[idx];
            }
        }
        Ok(None)
    }

    /// Resolves full Windows 11 VM placement directly into `out`, reusing all four internal
    /// `String` capacities for zero heap allocations in steady state.
    pub fn resolve_windows_placement_into(
        &self,
        app: &AppRecord,
        profiles: &[ContainerProfile],
        out: &mut ResolvedWindowsPlacement,
    ) -> Result<(), String> {
        let target = self.resolve_windows_target_ref(app, profiles)?;
        assign_str(&mut out.exe_path, target.exe_path);
        out.shared = target.shared;
        out.temporary = target.temporary;
        match target.profile {
            Some(prof) => {
                assign_str(&mut out.profile_id, &prof.id);
                normalize_windows_image_path_into(&prof.image, &mut out.image_path);
                write_windows_overlay_id_into(&prof.id, target.temporary, &mut out.overlay_id);
            }
            None if matches!(app.container_target, ContainerTarget::AnyShared) => {
                assign_str(&mut out.profile_id, "win11_shared");
                assign_str(&mut out.image_path, DEFAULT_WIN11_IMAGE_PATH);
                assign_str(&mut out.overlay_id, "win11_shared.overlay");
            }
            None => {
                out.profile_id.clear();
                out.profile_id.push_str("win11_ded_");
                out.profile_id.push_str(&app.id);
                assign_str(&mut out.image_path, DEFAULT_WIN11_IMAGE_PATH);
                out.overlay_id.clear();
                out.overlay_id.push_str(&out.profile_id);
                out.overlay_id.push_str(".overlay");
            }
        }
        Ok(())
    }

    /// Returns `true` when another Linux app shares `entry`'s persistent folder home in O(apps)
    /// time with zero heap allocations.
    pub fn shares_home(
        &self,
        entry: &Entry,
        profiles: &[ContainerProfile],
        apps: &[AppRecord],
    ) -> bool {
        if entry.share_group.is_none()
            || entry.home_dir.is_none()
            || entry.vrbus
            || matches!(
                entry.program(),
                "wine" | "steam" | "beatsaber" | "shared" | "pkgbuilder"
            )
        {
            return false;
        }
        apps.iter().any(|a| {
            a.backend == AppBackend::LinuxContainer
                && a.command != entry.program()
                && matches!(&a.container_target, ContainerTarget::Assigned(id) if self.find_profile(profiles, id).is_some_and(|p| {
                    p.image == entry.image()
                        && p.share_group == entry.share_group
                        && p.home_dir == entry.home_dir
                }))
        })
    }

    /// Resolves the managed Linux+Wine container profile for `app` using the O(1) profile &
    /// catalog indices with zero heap allocations on hit.
    pub fn resolve_wine_profile<'a>(
        &self,
        app: &AppRecord,
        profiles: &'a [ContainerProfile],
        catalog: &[Entry],
        discovered_image_programs: &[(String, Vec<String>)],
    ) -> Result<&'a ContainerProfile, String> {
        let supports_wine = |image: &str| {
            self.image_supports_program_indexed(image, "wine", catalog, discovered_image_programs)
                || self.image_supports_program_indexed(
                    image,
                    "steam",
                    catalog,
                    discovered_image_programs,
                )
                || image_supports_wine(image, catalog, discovered_image_programs)
        };
        match &app.container_target {
            ContainerTarget::Assigned(pid) => self
                .find_profile(profiles, pid)
                .ok_or_else(|| err_assigned_profile_not_found("Wine ", pid, &app.label)),
            ContainerTarget::AnyShared => profiles
                .iter()
                .find(|p| p.shared && supports_wine(&p.image))
                .or_else(|| profiles.iter().find(|p| supports_wine(&p.image)))
                .ok_or_else(|| {
                    String::from(
                        "No Linux+Wine container configured; switch backend to Windows 11 VM or add a Wine image.",
                    )
                }),
            ContainerTarget::Dedicated => profiles
                .iter()
                .find(|p| supports_wine(&p.image))
                .ok_or_else(|| {
                    String::from(
                        "No Linux+Wine container configured; switch backend to Windows 11 VM or add a Wine image.",
                    )
                }),
        }
    }

    /// Resolves a borrowed Windows 11 VM placement target in O(1) time with zero heap allocations.
    pub fn resolve_windows_target_ref<'a>(
        &self,
        app: &'a AppRecord,
        profiles: &'a [ContainerProfile],
    ) -> Result<WindowsTargetRef<'a>, String> {
        let exe_path = validate_windows_app_command(app)?;
        match &app.container_target {
            ContainerTarget::Assigned(pid) => {
                let prof =
                    validate_assigned_windows_profile(pid, self.find_profile(profiles, pid))?;
                Ok(WindowsTargetRef {
                    exe_path,
                    profile: Some(prof),
                    shared: prof.shared,
                    temporary: prof.persistence == LaunchPersistence::Temporary,
                })
            }
            ContainerTarget::AnyShared => {
                if let Some(prof) = profiles
                    .iter()
                    .find(|p| p.shared && is_windows_vm_profile(p))
                {
                    Ok(WindowsTargetRef {
                        exe_path,
                        profile: Some(prof),
                        shared: true,
                        temporary: prof.persistence == LaunchPersistence::Temporary,
                    })
                } else {
                    Ok(WindowsTargetRef {
                        exe_path,
                        profile: None,
                        shared: true,
                        temporary: false,
                    })
                }
            }
            ContainerTarget::Dedicated => Ok(WindowsTargetRef {
                exe_path,
                profile: None,
                shared: false,
                temporary: false,
            }),
        }
    }
}

#[cfg(test)]
use alloc::format;

#[cfg(test)]
#[path = "tests/app_model_tests.rs"]
mod tests;
