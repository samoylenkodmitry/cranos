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
use crate::linux_app::{Entry, OpenVrRuntime};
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
            Self::Native => "Native",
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
            Self::Native => "Native",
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
        Ok(entry)
    }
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

pub fn is_demo_or_combo_entry(entry: &Entry) -> bool {
    let prog = entry.program();
    if is_demo_or_combo_program(prog) {
        return true;
    }
    let lower = entry.label.to_ascii_lowercase();
    if lower.contains(" + ")
        || lower.contains("chrome,calc")
        || lower.contains("gpu check")
        || lower.contains("venus check")
        || lower.contains("nvenc probe")
        || lower.contains("demo")
    {
        return true;
    }
    false
}

/// Synthesizes clean separated [`ContainerProfile`] and [`AppRecord`] lists from legacy `LINUX.CFG`
/// entries, filtering out all dev demos and `"x+y"` combo entries.
pub fn synthesize_from_linux_entries(
    entries: &[Entry],
) -> (Vec<ContainerProfile>, Vec<AppRecord>) {
    let mut profiles: Vec<ContainerProfile> = Vec::new();
    let mut apps: Vec<AppRecord> = Vec::new();

    for entry in entries {
        if is_demo_or_combo_entry(entry)
            || entry.image() == "pkgbuilder"
            || entry.program() == "pkgbuilder"
        {
            continue;
        }
        let prof_id = sanitize_id(&if let Some(ref grp) = entry.share_group {
            format!("{}_{}", entry.image(), grp)
        } else if entry.vrbus {
            format!("{}_vr", entry.image())
        } else {
            format!("{}_{}", entry.image(), entry.program())
        });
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
            });
        }
        let app_id = sanitize_id(&format!("linux_{}_{}", entry.image(), entry.program()));
        if !apps.iter().any(|a| a.id == app_id) && apps.len() < MAX_APP_RECORDS {
            let backend = if entry.program() == "steam" || entry.program().contains("wine") {
                AppBackend::LinuxWine
            } else {
                AppBackend::LinuxContainer
            };
            let target = if entry.share_group.is_some() {
                ContainerTarget::Assigned(prof_id)
            } else {
                ContainerTarget::Assigned(prof_id)
            };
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
    }
    Ok(())
}

pub fn decode_profile_field(
    profiles: &mut Vec<ContainerProfile>,
    rest: &str,
    value: &str,
) -> Result<(), &'static str> {
    let (id, field) = rest.rsplit_once('.').ok_or("malformed profile key")?;
    if !valid_id(id) {
        return Err("invalid profile id");
    }
    let idx = if let Some(pos) = profiles.iter().position(|p| p.id == id) {
        pos
    } else {
        if profiles.len() >= MAX_CONTAINER_PROFILES {
            return Err("too many container profiles");
        }
        profiles.push(ContainerProfile::new_default(
            String::from(id),
            String::from(id),
            String::from("desktop"),
        ));
        profiles.len() - 1
    };
    let p = &mut profiles[idx];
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
        _ => return Err("unknown profile field"),
    }
    Ok(())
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

pub fn decode_app_field(
    apps: &mut Vec<AppRecord>,
    rest: &str,
    value: &str,
) -> Result<(), &'static str> {
    let (id, field) = rest.rsplit_once('.').ok_or("malformed app key")?;
    if !valid_id(id) {
        return Err("invalid app id");
    }
    let idx = if let Some(pos) = apps.iter().position(|a| a.id == id) {
        pos
    } else {
        if apps.len() >= MAX_APP_RECORDS {
            return Err("too many app records");
        }
        apps.push(AppRecord {
            id: String::from(id),
            label: String::from(id),
            source: AppSource::Linux,
            command: String::new(),
            backend: AppBackend::LinuxContainer,
            container_target: ContainerTarget::AnyShared,
            steam_app_id: None,
            library_root: None,
        });
        apps.len() - 1
    };
    let a = &mut apps[idx];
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
        _ => return Err("unknown app field"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
