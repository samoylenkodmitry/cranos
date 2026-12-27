//! Zero-hardcode cross-source app catalog, container group placement, and auto-discovery policy.
//!
//! Unifies applications discovered from bare-metal Rust/Cranpose sources, Linux AUR or `.desktop`
//! entries, Windows PE executables, Steam app manifests, and locally generated LLM apps behind one
//! canonical catalog (`AppCatalog`), while enforcing:
//! - strict metadata sanitization against control characters, Unicode bidirectional overrides, shell
//!   metacharacters, and directory traversal,
//! - origin/backend compatibility (`WindowsPeBinary` and `WindowsSteamApp` may switch freely
//!   between `Windows11Container` and `LinuxWineContainer`; incompatible combos fail closed),
//! - zero-hardcode `ContainerPlacement` (`DedicatedIsolated`, `NamedGroup`, `AnyRunningCompatible`,
//!   `EphemeralDisposable`) with multi-window tracking inside shared running containers,
//! - idempotent re-discovery preserving user overrides, `boot_autostart`, and dock pins,
//! - CRC32-authenticated persistence (`CRNCAT01`) with fail-closed corruption recovery.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::borrow::Borrow;
use core::fmt;

use crate::block_volume::crc32_ieee;
use crate::desktop_services_hotpath::find_ascii_ci_pos;
use crate::openai_sse::push_u64_dec;

/// Maximum number of discovered apps retained simultaneously in one [`AppCatalog`].
pub const MAX_CATALOG_APPS: usize = 1024;
/// Maximum number of user-defined [`ContainerGroup`] definitions tracked in one catalog.
pub const MAX_CONTAINER_GROUPS: usize = 64;
/// Maximum number of apps allowed in the bounded `boot_autostart` queue.
pub const MAX_BOOT_AUTOSTART_APPS: usize = 16;
/// Maximum concurrent windows allowed in one container group by default.
pub const DEFAULT_GROUP_MAX_WINDOWS: usize = 16;
/// Maximum canonical app identifier UTF-8 length.
pub const MAX_APP_ID_BYTES: usize = 96;
/// Maximum container group identifier UTF-8 length.
pub const MAX_GROUP_ID_BYTES: usize = 48;
/// Maximum sanitized app title byte length.
pub const MAX_TITLE_BYTES: usize = 80;
/// Maximum sanitized exec/path specification byte length.
pub const MAX_EXEC_SPEC_BYTES: usize = 512;
/// Maximum number of sanitized launch arguments per app descriptor.
pub const MAX_EXEC_ARGS: usize = 16;

const LEDGER_MAGIC: &str = "CRNCAT01";

/// Typed error returned by [`AppCatalog`] validation, planning, and persistence operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CatalogPolicyError {
    /// App identifier failed canonical character or length rules.
    InvalidAppId,
    /// Container group identifier failed character or length rules.
    InvalidGroupId,
    /// Window slot or container instance ID was zero.
    InvalidHandleId,
    /// Discovered descriptor metadata contained unsafe, malformed, or traversal content.
    UnsafeMetadata(&'static str),
    /// Selected execution backend is incompatible with the app's [`AppOrigin`].
    IncompatibleOriginRuntime {
        /// Discovered application origin kind.
        origin_kind: &'static str,
        /// Rejected target runtime backend.
        runtime: RuntimeKind,
    },
    /// Container group cannot host `NativeHost` apps or mix incompatible container runtimes.
    GroupRuntimeMismatch {
        /// Effective runtime of the app being placed.
        app_runtime: RuntimeKind,
        /// Runtime pinned to the target container group.
        group_runtime: RuntimeKind,
    },
    /// Container placements other than isolated native execution cannot bind to `NativeHost`.
    NativeRuntimePlacementRejected,
    /// Group runtime must be containerized (`LinuxContainer`, `Windows11Container`, `LinuxWineContainer`).
    InvalidGroupRuntime,
    /// App catalog capacity reached [`MAX_CATALOG_APPS`].
    CatalogFull,
    /// Container group table reached [`MAX_CONTAINER_GROUPS`].
    TooManyGroups,
    /// Target app ID does not exist in the catalog.
    UnknownApp,
    /// Target container group ID does not exist.
    UnknownContainerGroup,
    /// Target running window slot does not exist.
    UnknownWindow,
    /// Named group reached its maximum concurrent window limit.
    GroupWindowLimitReached {
        /// Full container group identifier.
        group_id: ContainerGroupId,
        /// Configured window limit for that group.
        limit: usize,
    },
    /// Enabling `boot_autostart` would exceed [`MAX_BOOT_AUTOSTART_APPS`].
    TooManyBootAutostartApps,
    /// Group configuration has invalid window cap.
    InvalidGroupConfig(&'static str),
    /// `CRNCAT01` persistence payload failed header, CRC32 checksum, or schema validation.
    CorruptLedger(&'static str),
}

impl fmt::Display for CatalogPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAppId => write!(f, "invalid canonical app id"),
            Self::InvalidGroupId => write!(f, "invalid container group id"),
            Self::InvalidHandleId => write!(f, "invalid container or window handle id"),
            Self::UnsafeMetadata(reason) => write!(f, "unsafe app metadata: {reason}"),
            Self::IncompatibleOriginRuntime {
                origin_kind,
                runtime,
            } => write!(
                f,
                "origin '{origin_kind}' does not support runtime '{}'",
                runtime.as_str()
            ),
            Self::GroupRuntimeMismatch {
                app_runtime,
                group_runtime,
            } => write!(
                f,
                "app runtime '{}' cannot run in container group pinned to '{}'",
                app_runtime.as_str(),
                group_runtime.as_str()
            ),
            Self::NativeRuntimePlacementRejected => {
                write!(
                    f,
                    "native host apps cannot use container placement policies"
                )
            }
            Self::InvalidGroupRuntime => write!(f, "container group runtime must be containerized"),
            Self::CatalogFull => write!(f, "app catalog capacity exceeded"),
            Self::TooManyGroups => write!(f, "container group capacity exceeded"),
            Self::UnknownApp => write!(f, "unknown app in catalog"),
            Self::UnknownContainerGroup => write!(f, "unknown container group"),
            Self::UnknownWindow => write!(f, "unknown running window"),
            Self::GroupWindowLimitReached { group_id, limit } => write!(
                f,
                "container group '{}' reached concurrent window limit {}",
                group_id.as_str(),
                limit
            ),
            Self::TooManyBootAutostartApps => {
                write!(
                    f,
                    "boot autostart queue limit ({MAX_BOOT_AUTOSTART_APPS}) exceeded"
                )
            }
            Self::InvalidGroupConfig(reason) => write!(f, "invalid group config: {reason}"),
            Self::CorruptLedger(reason) => write!(f, "corrupt catalog ledger: {reason}"),
        }
    }
}

impl core::error::Error for CatalogPolicyError {}

/// Writes the exact `Display` representation of `err` directly into `out` after clearing it,
/// without `core::fmt` overhead or intermediate heap allocations.
pub fn write_catalog_policy_error_into(err: &CatalogPolicyError, out: &mut String) {
    out.clear();
    match err {
        CatalogPolicyError::InvalidAppId => out.push_str("invalid canonical app id"),
        CatalogPolicyError::InvalidGroupId => out.push_str("invalid container group id"),
        CatalogPolicyError::InvalidHandleId => {
            out.push_str("invalid container or window handle id");
        }
        CatalogPolicyError::UnsafeMetadata(reason) => {
            out.push_str("unsafe app metadata: ");
            out.push_str(reason);
        }
        CatalogPolicyError::IncompatibleOriginRuntime {
            origin_kind,
            runtime,
        } => {
            out.push_str("origin '");
            out.push_str(origin_kind);
            out.push_str("' does not support runtime '");
            out.push_str(runtime.as_str());
            out.push('\'');
        }
        CatalogPolicyError::GroupRuntimeMismatch {
            app_runtime,
            group_runtime,
        } => {
            out.push_str("app runtime '");
            out.push_str(app_runtime.as_str());
            out.push_str("' cannot run in container group pinned to '");
            out.push_str(group_runtime.as_str());
            out.push('\'');
        }
        CatalogPolicyError::NativeRuntimePlacementRejected => {
            out.push_str("native host apps cannot use container placement policies");
        }
        CatalogPolicyError::InvalidGroupRuntime => {
            out.push_str("container group runtime must be containerized");
        }
        CatalogPolicyError::CatalogFull => out.push_str("app catalog capacity exceeded"),
        CatalogPolicyError::TooManyGroups => out.push_str("container group capacity exceeded"),
        CatalogPolicyError::UnknownApp => out.push_str("unknown app in catalog"),
        CatalogPolicyError::UnknownContainerGroup => {
            out.push_str("unknown container group");
        }
        CatalogPolicyError::UnknownWindow => out.push_str("unknown running window"),
        CatalogPolicyError::GroupWindowLimitReached { group_id, limit } => {
            out.push_str("container group '");
            out.push_str(group_id.as_str());
            out.push_str("' reached concurrent window limit ");
            push_u64_dec(out, *limit as u64);
        }
        CatalogPolicyError::TooManyBootAutostartApps => {
            out.push_str("boot autostart queue limit (");
            push_u64_dec(out, MAX_BOOT_AUTOSTART_APPS as u64);
            out.push_str(") exceeded");
        }
        CatalogPolicyError::InvalidGroupConfig(reason) => {
            out.push_str("invalid group config: ");
            out.push_str(reason);
        }
        CatalogPolicyError::CorruptLedger(reason) => {
            out.push_str("corrupt catalog ledger: ");
            out.push_str(reason);
        }
    }
}

/// Canonical lowercase identifier (`1..=96` ASCII `[a-z0-9._:-]`, no leading `.`, no `..`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CanonicalAppId(String);

impl CanonicalAppId {
    /// Validates and normalizes `raw` (ASCII lowercased) into a [`CanonicalAppId`].
    pub fn new(raw: &str) -> Result<Self, CatalogPolicyError> {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.len() > MAX_APP_ID_BYTES
            || trimmed.starts_with('.')
            || trimmed.contains("..")
            || !trimmed
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b':'))
        {
            return Err(CatalogPolicyError::InvalidAppId);
        }
        Ok(Self(trimmed.to_ascii_lowercase()))
    }

    /// Returns the canonical identifier slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Borrow<str> for CanonicalAppId {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for CanonicalAppId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Validated user-defined container group identifier (`1..=48` ASCII `[A-Za-z0-9._-]`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContainerGroupId(String);

impl ContainerGroupId {
    /// Validates and constructs a [`ContainerGroupId`].
    pub fn new(raw: &str) -> Result<Self, CatalogPolicyError> {
        if raw.is_empty()
            || raw.len() > MAX_GROUP_ID_BYTES
            || raw.starts_with('.')
            || raw.contains("..")
            || !raw
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        {
            return Err(CatalogPolicyError::InvalidGroupId);
        }
        Ok(Self(String::from(raw)))
    }

    /// Returns the group identifier slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Borrow<str> for ContainerGroupId {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ContainerGroupId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Non-zero runtime handle identifying a live container VM instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContainerInstanceId(u64);

impl ContainerInstanceId {
    /// Validates and wraps a non-zero container instance ID.
    pub const fn new(raw: u64) -> Result<Self, CatalogPolicyError> {
        if raw == 0 {
            return Err(CatalogPolicyError::InvalidHandleId);
        }
        Ok(Self(raw))
    }

    /// Returns the raw integer handle.
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Non-zero handle identifying an independent top-level CranOS window bound to an app launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WindowSlotId(u64);

impl WindowSlotId {
    /// Validates and wraps a non-zero window slot ID.
    pub const fn new(raw: u64) -> Result<Self, CatalogPolicyError> {
        if raw == 0 {
            return Err(CatalogPolicyError::InvalidHandleId);
        }
        Ok(Self(raw))
    }

    /// Returns the raw integer handle.
    pub const fn as_u64(self) -> u64 {
        self.0
    }
}

/// Discovery source that produced an application descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AppOrigin {
    /// Native Rust binary built into or shipped directly on CranOS.
    BareMetalNative,
    /// Native Cranpose UI application.
    CranposeApp,
    /// Package installed from Arch/AUR source inside the Linux builder/rootfs.
    LinuxAurPackage,
    /// XDG `.desktop` entry discovered inside a Linux image.
    LinuxDesktopEntry,
    /// Standalone Windows PE executable discovered on NTFS/exFAT/container disk.
    WindowsPeBinary,
    /// Steam application manifest entry indexed by numeric Steam App ID.
    WindowsSteamApp {
        /// Positive Steam AppID parsed from `appmanifest_<id>.acf`.
        app_id: u32,
    },
    /// App synthesized dynamically by the on-device LLM studio.
    GeneratedLlmApp,
}

impl AppOrigin {
    /// Returns the static origin category string label.
    pub const fn kind_str(self) -> &'static str {
        match self {
            Self::BareMetalNative => "bare_metal_native",
            Self::CranposeApp => "cranpose_app",
            Self::LinuxAurPackage => "linux_aur_package",
            Self::LinuxDesktopEntry => "linux_desktop_entry",
            Self::WindowsPeBinary => "windows_pe_binary",
            Self::WindowsSteamApp { .. } => "windows_steam_app",
            Self::GeneratedLlmApp => "generated_llm_app",
        }
    }

    /// Returns the default execution backend selected on initial discovery.
    pub const fn default_runtime(self) -> RuntimeKind {
        match self {
            Self::BareMetalNative | Self::CranposeApp | Self::GeneratedLlmApp => {
                RuntimeKind::NativeHost
            }
            Self::LinuxAurPackage | Self::LinuxDesktopEntry => RuntimeKind::LinuxContainer,
            Self::WindowsPeBinary | Self::WindowsSteamApp { .. } => RuntimeKind::Windows11Container,
        }
    }

    /// Returns `true` when `runtime` is a supported execution backend for this origin.
    pub const fn supports_runtime(self, runtime: RuntimeKind) -> bool {
        match self {
            Self::BareMetalNative | Self::CranposeApp | Self::GeneratedLlmApp => {
                matches!(runtime, RuntimeKind::NativeHost)
            }
            Self::LinuxAurPackage | Self::LinuxDesktopEntry => {
                matches!(runtime, RuntimeKind::LinuxContainer)
            }
            Self::WindowsPeBinary | Self::WindowsSteamApp { .. } => {
                matches!(
                    runtime,
                    RuntimeKind::Windows11Container | RuntimeKind::LinuxWineContainer
                )
            }
        }
    }

    fn validate(self) -> Result<(), CatalogPolicyError> {
        if matches!(self, Self::WindowsSteamApp { app_id: 0 }) {
            return Err(CatalogPolicyError::UnsafeMetadata(
                "WindowsSteamApp app_id must be non-zero",
            ));
        }
        Ok(())
    }
}

/// Execution backend chosen for running a cataloged application.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RuntimeKind {
    /// Runs directly in native CranOS host context without a guest VM.
    NativeHost,
    /// Runs inside an isolated CranOS Linux guest container.
    LinuxContainer,
    /// Runs inside a Windows 11 guest container with the CranOS WinAgent.
    Windows11Container,
    /// Runs a Windows binary under Wine inside a Linux guest container.
    LinuxWineContainer,
}

impl RuntimeKind {
    /// All supported execution runtime variants.
    pub const ALL: [Self; 4] = [
        Self::NativeHost,
        Self::LinuxContainer,
        Self::Windows11Container,
        Self::LinuxWineContainer,
    ];

    /// Returns the canonical lowercase string label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NativeHost => "native_host",
            Self::LinuxContainer => "linux_container",
            Self::Windows11Container => "windows11_container",
            Self::LinuxWineContainer => "linux_wine_container",
        }
    }

    /// Parses a canonical [`RuntimeKind`] label.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "native_host" => Some(Self::NativeHost),
            "linux_container" => Some(Self::LinuxContainer),
            "windows11_container" => Some(Self::Windows11Container),
            "linux_wine_container" => Some(Self::LinuxWineContainer),
            _ => None,
        }
    }

    /// Returns `true` when this backend executes inside a VM container.
    pub const fn is_containerized(self) -> bool {
        !matches!(self, Self::NativeHost)
    }

    /// Returns the prewarmed VM snapshot family backing cold container startup for this runtime.
    pub const fn prewarm_snapshot(self) -> PrewarmSnapshotKind {
        match self {
            Self::NativeHost => PrewarmSnapshotKind::None,
            Self::LinuxContainer | Self::LinuxWineContainer => PrewarmSnapshotKind::LinuxPrewarmed,
            Self::Windows11Container => PrewarmSnapshotKind::WindowsPrewarmed,
        }
    }
}

/// Prewarmed snapshot source used when starting a fresh container instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrewarmSnapshotKind {
    /// Native launch does not use a VM snapshot.
    None,
    /// Prewarmed Linux base template snapshot.
    LinuxPrewarmed,
    /// Prewarmed Windows guest snapshot with WinAgent ready.
    WindowsPrewarmed,
}

/// User-configurable container placement strategy for containerized applications.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ContainerPlacement {
    /// Launches in its own exclusive container spawned from the prewarmed snapshot.
    DedicatedIsolated,
    /// Runs inside a user-defined compatible named container group (multi-window capable).
    NamedGroup(ContainerGroupId),
    /// Attaches a new window to any compatible non-exclusive running container, else spawns one.
    AnyRunningCompatible,
    /// Starts cleanly from the prewarmed snapshot and discards all state when its window closes.
    EphemeralDisposable,
}

impl ContainerPlacement {
    fn write_encoded(&self, out: &mut String) {
        match self {
            Self::DedicatedIsolated => out.push_str("dedicated -"),
            Self::NamedGroup(id) => {
                out.push_str("named_group ");
                write_percent_encoded(out, id.as_str());
            }
            Self::AnyRunningCompatible => out.push_str("any_running -"),
            Self::EphemeralDisposable => out.push_str("ephemeral -"),
        }
    }
}

/// User-defined container isolation group pinned strictly to one [`RuntimeKind`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContainerGroup {
    /// User-defined group identifier (for example `"Personal"`, `"Gaming"`, or `"Dev"`).
    pub group_id: ContainerGroupId,
    /// Container runtime backend enforced across every app in this group.
    pub runtime: RuntimeKind,
    /// Whether closing the last window quiesces persistent home state instead of discarding.
    pub persist_home: bool,
    /// Maximum simultaneous top-level app windows allowed inside this running container.
    pub max_concurrent_apps: usize,
}

impl ContainerGroup {
    /// Validates and constructs a new containerized [`ContainerGroup`].
    pub fn new(
        group_id: ContainerGroupId,
        runtime: RuntimeKind,
        persist_home: bool,
        max_concurrent_apps: usize,
    ) -> Result<Self, CatalogPolicyError> {
        if !runtime.is_containerized() {
            return Err(CatalogPolicyError::InvalidGroupRuntime);
        }
        if max_concurrent_apps == 0 || max_concurrent_apps > 64 {
            return Err(CatalogPolicyError::InvalidGroupConfig(
                "max_concurrent_apps must be within 1..=64",
            ));
        }
        Ok(Self {
            group_id,
            runtime,
            persist_home,
            max_concurrent_apps,
        })
    }
}

/// Unvalidated discovery input ingested from a package index, `.desktop` file, manifest, or builder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppDescriptorInput {
    /// Canonical app ID string.
    pub app_id: String,
    /// Discovery origin classification.
    pub origin: AppOrigin,
    /// Display title presented in launcher/dock/window headers.
    pub title: String,
    /// Optional discovered version string.
    pub version: Option<String>,
    /// Execution binary path or command identifier.
    pub exec_spec: String,
    /// Sanitized static arguments passed to `exec_spec`.
    pub args: Vec<String>,
    /// Optional working directory path.
    pub workdir: Option<String>,
    /// Optional icon path.
    pub icon_path: Option<String>,
    /// Whether the app appears in user launcher lists by default (`false` for system helpers).
    pub default_show_in_launcher: bool,
}

/// Validated, sanitized application metadata produced by auto-discovery ingestion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppDescriptor {
    /// Validated canonical lowercase identifier.
    pub app_id: CanonicalAppId,
    /// Discovery source.
    pub origin: AppOrigin,
    /// Sanitized display title (`1..=80` chars, zero bidi/control bytes).
    pub title: String,
    /// Optional sanitized version string.
    pub version: Option<String>,
    /// Sanitized execution specification without traversal or shell injection tokens.
    pub exec_spec: String,
    /// Sanitized argument list.
    pub args: Vec<String>,
    /// Optional sanitized working directory.
    pub workdir: Option<String>,
    /// Optional sanitized icon asset path.
    pub icon_path: Option<String>,
    /// Default launcher visibility suggested by discovery.
    pub default_show_in_launcher: bool,
    /// Monotonic discovery ingestion sequence incremented on every re-discovery update.
    pub discovery_epoch: u64,
}

/// Persistent user policy overrides preserved across app re-discovery updates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppUserPolicy {
    /// Explicit runtime override (`None` tracks `origin.default_runtime()`).
    pub runtime_override: Option<RuntimeKind>,
    /// Container placement strategy for containerized backends.
    pub placement: ContainerPlacement,
    /// Whether the app launches automatically at CranOS boot (bounded queue).
    pub boot_autostart: bool,
    /// Monotonic sequence capturing boot autostart enablement order.
    pub boot_autostart_seq: Option<u64>,
    /// Whether the app appears pinned in the desktop dock.
    pub pinned_to_dock: bool,
    /// Optional explicit override for launcher visibility (`None` tracks `default_show_in_launcher`).
    pub show_in_launcher_override: Option<bool>,
}

impl Default for AppUserPolicy {
    fn default() -> Self {
        Self {
            runtime_override: None,
            placement: ContainerPlacement::DedicatedIsolated,
            boot_autostart: false,
            boot_autostart_seq: None,
            pinned_to_dock: false,
            show_in_launcher_override: None,
        }
    }
}

/// Combined catalog record pairing sanitized discovery metadata with persistent user policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogEntry {
    /// Latest sanitized application descriptor from discovery.
    pub descriptor: AppDescriptor,
    /// Persistent user policy overrides preserved across updates.
    pub policy: AppUserPolicy,
}

impl CatalogEntry {
    /// Effective runtime backend (`policy.runtime_override` or `origin.default_runtime()`).
    pub fn effective_runtime(&self) -> RuntimeKind {
        self.policy
            .runtime_override
            .unwrap_or_else(|| self.descriptor.origin.default_runtime())
    }

    /// Effective launcher visibility (`show_in_launcher_override` or `default_show_in_launcher`).
    pub fn show_in_launcher(&self) -> bool {
        self.policy
            .show_in_launcher_override
            .unwrap_or(self.descriptor.default_show_in_launcher)
    }
}

/// Disposition applied to a running container when its final active window closes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContainerTeardownPolicy {
    /// Quiesce persistent container memory/disk changes cleanly for instant future reuse.
    QuiesceToSnapshot,
    /// Discard ephemeral container delta immediately on exit.
    DiscardEphemeral,
}

/// Borrowed zero-allocation launch target resolved by [`AppCatalog::plan_launch_ref`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchPlanRef<'a> {
    /// Focus an existing open top-level window for `app_id` instead of spawning another.
    ReuseFocusedWindow {
        /// Target canonical app identifier slice.
        app_id: &'a CanonicalAppId,
        /// Existing open window handle to focus.
        window_id: WindowSlotId,
        /// Owning container instance handle when containerized.
        container_id: Option<ContainerInstanceId>,
    },
    /// Spawn directly as a native bare-metal / Cranpose / LLM host window.
    SpawnNative {
        /// Target canonical app identifier.
        app_id: &'a CanonicalAppId,
        /// Discovery origin.
        origin: AppOrigin,
        /// Sanitized exec spec slice.
        exec_spec: &'a str,
    },
    /// Start a fresh container from `prewarm` and open the app's first top-level window inside it.
    SpawnContainerAndApp {
        /// Target canonical app identifier.
        app_id: &'a CanonicalAppId,
        /// Effective container runtime.
        runtime: RuntimeKind,
        /// Prewarmed VM snapshot family backing container startup.
        prewarm: PrewarmSnapshotKind,
        /// Placement strategy applied to the spawned container.
        placement: &'a ContainerPlacement,
        /// Whether other apps are prevented from attaching windows to this container.
        exclusive: bool,
        /// Lifecycle disposition when the last active window in this container closes.
        teardown: ContainerTeardownPolicy,
    },
    /// Attach an independent new CranOS window for `app_id` onto an existing running container.
    AttachWindowToRunningContainer {
        /// Target canonical app identifier.
        app_id: &'a CanonicalAppId,
        /// Effective container runtime.
        runtime: RuntimeKind,
        /// Existing compatible running container receiving the new window.
        container_id: ContainerInstanceId,
        /// Associated named container group, if applicable.
        group_id: Option<&'a ContainerGroupId>,
    },
}

/// Concrete launch plan emitted by [`AppCatalog::plan_launch`] with zero side effects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LaunchPlan {
    /// Focus an existing open top-level window for `app_id` instead of spawning another.
    ReuseFocusedWindow {
        /// Target app identifier.
        app_id: CanonicalAppId,
        /// Existing open window handle to focus.
        window_id: WindowSlotId,
        /// Owning container instance handle when containerized.
        container_id: Option<ContainerInstanceId>,
    },
    /// Spawn directly as a native bare-metal / Cranpose / LLM host window.
    SpawnNative {
        /// Target app identifier.
        app_id: CanonicalAppId,
        /// Discovery origin.
        origin: AppOrigin,
        /// Sanitized exec spec.
        exec_spec: String,
    },
    /// Start a fresh container from `prewarm` and open the app's first top-level window inside it.
    SpawnContainerAndApp {
        /// Target app identifier.
        app_id: CanonicalAppId,
        /// Effective container runtime.
        runtime: RuntimeKind,
        /// Prewarmed VM snapshot family backing container startup.
        prewarm: PrewarmSnapshotKind,
        /// Placement strategy applied to the spawned container.
        placement: ContainerPlacement,
        /// Whether other apps are prevented from attaching windows to this container.
        exclusive: bool,
        /// Lifecycle disposition when the last active window in this container closes.
        teardown: ContainerTeardownPolicy,
    },
    /// Attach an independent new CranOS window for `app_id` onto an existing running container.
    AttachWindowToRunningContainer {
        /// Target app identifier.
        app_id: CanonicalAppId,
        /// Effective container runtime.
        runtime: RuntimeKind,
        /// Existing compatible running container receiving the new window.
        container_id: ContainerInstanceId,
        /// Associated named container group, if applicable.
        group_id: Option<ContainerGroupId>,
    },
}

/// State tracked for a currently running container instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunningContainer {
    /// Container instance handle.
    pub container_id: ContainerInstanceId,
    /// Execution runtime running inside this container.
    pub runtime: RuntimeKind,
    /// Placement strategy under which the container was created.
    pub placement: ContainerPlacement,
    /// Whether this container forbids attaching other apps' windows.
    pub exclusive: bool,
    /// Bound group ID when created under `NamedGroup`.
    pub group_id: Option<ContainerGroupId>,
    /// Independent top-level CranOS windows currently hosted inside this container.
    pub windows: Vec<WindowSlotId>,
    /// Teardown action applied once `windows` becomes empty.
    pub teardown: ContainerTeardownPolicy,
}

/// State tracked for a single open CranOS window slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunningWindow {
    /// Unique top-level window handle.
    pub window_id: WindowSlotId,
    /// Catalog app displayed in this window.
    pub app_id: CanonicalAppId,
    /// Hosting container handle (`None` for `NativeHost` windows).
    pub container_id: Option<ContainerInstanceId>,
    /// Runtime powering this window.
    pub runtime: RuntimeKind,
    /// Whether this window currently holds desktop focus.
    pub focused: bool,
}

/// Result returned by [`AppCatalog::execute_launch`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaunchExecution {
    /// Concrete plan that was executed.
    pub plan: LaunchPlan,
    /// Open or newly focused top-level window slot.
    pub window_id: WindowSlotId,
    /// Hosting container handle when containerized (`None` for `NativeHost`).
    pub container_id: Option<ContainerInstanceId>,
}

/// Lifecycle outcome returned when closing one window via [`AppCatalog::close_window`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WindowCloseOutcome {
    /// Closed window belonged to a native host process with no container instance.
    NativeWindowClosed {
        /// Closed window handle.
        window_id: WindowSlotId,
    },
    /// Closed one window inside a multi-window container; sibling windows stay active.
    ContainerStillActive {
        /// Hosting container handle.
        container_id: ContainerInstanceId,
        /// Count of remaining active windows still open in `container_id`.
        remaining_windows: usize,
    },
    /// Last window closed; container is ready for snapshot-quiesce preservation.
    ContainerEligibleForQuiesce {
        /// Container ready for quiesce.
        container_id: ContainerInstanceId,
    },
    /// Last window closed in an ephemeral disposable container; discard delta immediately.
    ContainerDiscarded {
        /// Discarded ephemeral container handle.
        container_id: ContainerInstanceId,
    },
}

/// Result of a batch auto-discovery ingestion pass distinguishing accepted updates from rejections.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveryBatchReport {
    /// Count of descriptors validated and upserted idempotently.
    pub accepted: usize,
    /// Malformed or unsafe entries rejected cleanly as `(raw_app_id, error)`.
    pub rejected: Vec<(String, CatalogPolicyError)>,
}

/// Recovery result produced by [`decode_or_default`] when loading persisted `CRNCAT01` policy state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CatalogRecoveryOutcome {
    /// Persisted `CRNCAT01` document passed CRC32 and schema checks.
    Recovered,
    /// Document failed verification and fell back cleanly to an empty default catalog.
    ResetToDefault {
        /// Diagnostic failure reason.
        reason: String,
    },
}

/// Verified telemetry returned by [`run_selftest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppCatalogSelftestSummary {
    /// Total apps ingested cleanly across native, AUR, `.desktop`, PE, Steam, and LLM sources.
    pub ingested_apps: u32,
    /// Unsafe/bidi/traversal discovery inputs rejected fail-closed.
    pub rejected_unsafe_entries: u32,
    /// Multi-window shared container attachments verified.
    pub multi_window_attachments: u32,
    /// User-defined policy overrides preserved across re-discovery updates.
    pub preserved_overrides_on_rediscovery: u32,
    /// Verified `CRNCAT01` CRC32 persistence round-trips and corruption resets.
    pub ledger_roundtrips: u32,
    /// Always `true`: zero hardcoded app-name pairing shortcuts exist anywhere.
    pub zero_hardcoded_app_names: bool,
}

/// Central app-agnostic catalog, container group registry, launch planner, and window coordinator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppCatalog {
    groups: BTreeMap<ContainerGroupId, ContainerGroup>,
    entries: BTreeMap<CanonicalAppId, CatalogEntry>,
    running_containers: BTreeMap<ContainerInstanceId, RunningContainer>,
    running_windows: BTreeMap<WindowSlotId, RunningWindow>,
    next_discovery_epoch: u64,
    next_autostart_seq: u64,
    next_container_id: u64,
    next_window_id: u64,
}

impl Default for AppCatalog {
    fn default() -> Self {
        Self::new()
    }
}

impl AppCatalog {
    /// Constructs an empty zero-hardcode app catalog.
    pub const fn new() -> Self {
        Self {
            groups: BTreeMap::new(),
            entries: BTreeMap::new(),
            running_containers: BTreeMap::new(),
            running_windows: BTreeMap::new(),
            next_discovery_epoch: 1,
            next_autostart_seq: 1,
            next_container_id: 1,
            next_window_id: 1,
        }
    }

    /// Registers or updates a user-defined [`ContainerGroup`] without breaking running assignments.
    pub fn upsert_group(&mut self, group: ContainerGroup) -> Result<(), CatalogPolicyError> {
        let validated = ContainerGroup::new(
            group.group_id,
            group.runtime,
            group.persist_home,
            group.max_concurrent_apps,
        )?;
        if !self.groups.contains_key(&validated.group_id)
            && self.groups.len() >= MAX_CONTAINER_GROUPS
        {
            return Err(CatalogPolicyError::TooManyGroups);
        }
        // Reject narrowing a group's runtime while any assigned app targets a different backend.
        for entry in self.entries.values() {
            if let ContainerPlacement::NamedGroup(ref gid) = entry.policy.placement
                && gid == &validated.group_id
                && entry.effective_runtime() != validated.runtime
            {
                return Err(CatalogPolicyError::GroupRuntimeMismatch {
                    app_runtime: entry.effective_runtime(),
                    group_runtime: validated.runtime,
                });
            }
        }
        self.groups.insert(validated.group_id.clone(), validated);
        Ok(())
    }

    /// Returns a registered [`ContainerGroup`] by identifier.
    pub fn group(&self, group_id: &ContainerGroupId) -> Option<&ContainerGroup> {
        self.groups.get(group_id)
    }

    /// Sanitizes and idempotently upserts one discovered app descriptor, preserving user overrides.
    pub fn upsert_discovered(
        &mut self,
        input: AppDescriptorInput,
    ) -> Result<CanonicalAppId, CatalogPolicyError> {
        self.upsert_discovered_inner(input).map_err(|(_, e)| e)
    }

    fn upsert_discovered_inner(
        &mut self,
        mut input: AppDescriptorInput,
    ) -> Result<CanonicalAppId, (String, CatalogPolicyError)> {
        if let Err(err) = validate_raw_app_id(&input.app_id) {
            return Err((input.app_id, err));
        }
        if let Err(err) = input.origin.validate() {
            return Err((input.app_id, err));
        }
        let title = match sanitize_owned_title(input.title) {
            Ok(t) => t,
            Err(err) => return Err((input.app_id, err)),
        };
        let version = match input.version {
            Some(v) => match sanitize_owned_version(v) {
                Ok(sv) => Some(sv),
                Err(err) => return Err((input.app_id, err)),
            },
            None => None,
        };
        let exec_spec = match sanitize_owned_exec_or_path(input.exec_spec, MAX_EXEC_SPEC_BYTES) {
            Ok(es) => es,
            Err(err) => return Err((input.app_id, err)),
        };
        if input.args.len() > MAX_EXEC_ARGS {
            return Err((
                input.app_id,
                CatalogPolicyError::UnsafeMetadata("too many launch args"),
            ));
        }
        for arg in &mut input.args {
            if let Err(err) = validate_arg(arg) {
                return Err((input.app_id, err));
            }
        }
        let workdir = match input.workdir {
            Some(w) => match sanitize_owned_exec_or_path(w, MAX_EXEC_SPEC_BYTES) {
                Ok(sw) => Some(sw),
                Err(err) => return Err((input.app_id, err)),
            },
            None => None,
        };
        let icon_path = match input.icon_path {
            Some(p) => match sanitize_owned_exec_or_path(p, MAX_EXEC_SPEC_BYTES) {
                Ok(sp) => Some(sp),
                Err(err) => return Err((input.app_id, err)),
            },
            None => None,
        };

        trim_string_in_place(&mut input.app_id);
        input.app_id.make_ascii_lowercase();

        if !self.entries.contains_key(input.app_id.as_str())
            && self.entries.len() >= MAX_CATALOG_APPS
        {
            return Err((input.app_id, CatalogPolicyError::CatalogFull));
        }

        let app_id = CanonicalAppId(input.app_id);
        let epoch = self.next_discovery_epoch;
        self.next_discovery_epoch = self.next_discovery_epoch.saturating_add(1);

        let descriptor = AppDescriptor {
            app_id: app_id.clone(),
            origin: input.origin,
            title,
            version,
            exec_spec,
            args: input.args,
            workdir,
            icon_path,
            default_show_in_launcher: input.default_show_in_launcher,
            discovery_epoch: epoch,
        };

        match self.entries.get_mut(&app_id) {
            Some(existing) => {
                // Re-discovery preserves valid user policy overrides; clear override only if an origin change made it incompatible.
                if let Some(rt) = existing.policy.runtime_override
                    && !descriptor.origin.supports_runtime(rt)
                {
                    existing.policy.runtime_override = None;
                }
                existing.descriptor = descriptor;
            }
            None => {
                self.entries.insert(
                    app_id.clone(),
                    CatalogEntry {
                        descriptor,
                        policy: AppUserPolicy::default(),
                    },
                );
            }
        }
        Ok(app_id)
    }

    /// Runs fail-closed sanitization across a discovery batch, isolating bad entries without aborting valid ones.
    pub fn ingest_discovered_apps(
        &mut self,
        inputs: Vec<AppDescriptorInput>,
    ) -> DiscoveryBatchReport {
        let mut accepted = 0usize;
        let mut rejected = Vec::new();
        for item in inputs {
            match self.upsert_discovered_inner(item) {
                Ok(_) => accepted += 1,
                Err((raw_id, err)) => rejected.push((raw_id, err)),
            }
        }
        DiscoveryBatchReport { accepted, rejected }
    }

    /// Selects an explicit execution runtime backend for `app_id` after validating origin & group compatibility.
    pub fn set_app_runtime(
        &mut self,
        app_id: &CanonicalAppId,
        runtime: RuntimeKind,
    ) -> Result<(), CatalogPolicyError> {
        let entry = self
            .entries
            .get(app_id)
            .ok_or(CatalogPolicyError::UnknownApp)?;
        if !entry.descriptor.origin.supports_runtime(runtime) {
            return Err(CatalogPolicyError::IncompatibleOriginRuntime {
                origin_kind: entry.descriptor.origin.kind_str(),
                runtime,
            });
        }
        if let ContainerPlacement::NamedGroup(ref gid) = entry.policy.placement {
            let group = self
                .groups
                .get(gid)
                .ok_or(CatalogPolicyError::UnknownContainerGroup)?;
            if group.runtime != runtime {
                return Err(CatalogPolicyError::GroupRuntimeMismatch {
                    app_runtime: runtime,
                    group_runtime: group.runtime,
                });
            }
        }
        if let Some(mut_entry) = self.entries.get_mut(app_id) {
            mut_entry.policy.runtime_override = Some(runtime);
        }
        Ok(())
    }

    /// Sets container placement for a containerized app, verifying `NamedGroup` runtime compatibility.
    pub fn set_app_placement(
        &mut self,
        app_id: &CanonicalAppId,
        placement: ContainerPlacement,
    ) -> Result<(), CatalogPolicyError> {
        let entry = self
            .entries
            .get(app_id)
            .ok_or(CatalogPolicyError::UnknownApp)?;
        let effective_runtime = entry.effective_runtime();
        if !effective_runtime.is_containerized() {
            return Err(CatalogPolicyError::NativeRuntimePlacementRejected);
        }
        if let ContainerPlacement::NamedGroup(ref gid) = placement {
            let group = self
                .groups
                .get(gid)
                .ok_or(CatalogPolicyError::UnknownContainerGroup)?;
            if group.runtime != effective_runtime {
                return Err(CatalogPolicyError::GroupRuntimeMismatch {
                    app_runtime: effective_runtime,
                    group_runtime: group.runtime,
                });
            }
        }
        if let Some(mut_entry) = self.entries.get_mut(app_id) {
            mut_entry.policy.placement = placement;
        }
        Ok(())
    }

    /// Configures `boot_autostart` while enforcing [`MAX_BOOT_AUTOSTART_APPS`].
    pub fn set_boot_autostart(
        &mut self,
        app_id: &CanonicalAppId,
        enabled: bool,
    ) -> Result<(), CatalogPolicyError> {
        if !self.entries.contains_key(app_id) {
            return Err(CatalogPolicyError::UnknownApp);
        }
        let currently_enabled = self
            .entries
            .get(app_id)
            .is_some_and(|e| e.policy.boot_autostart);
        if enabled && !currently_enabled {
            let count = self
                .entries
                .values()
                .filter(|e| e.policy.boot_autostart)
                .count();
            if count >= MAX_BOOT_AUTOSTART_APPS {
                return Err(CatalogPolicyError::TooManyBootAutostartApps);
            }
            let seq = self.next_autostart_seq;
            self.next_autostart_seq = self.next_autostart_seq.saturating_add(1);
            if let Some(entry) = self.entries.get_mut(app_id) {
                entry.policy.boot_autostart = true;
                entry.policy.boot_autostart_seq = Some(seq);
            }
        } else if !enabled && let Some(entry) = self.entries.get_mut(app_id) {
            entry.policy.boot_autostart = false;
            entry.policy.boot_autostart_seq = None;
        }
        Ok(())
    }

    /// Pins or unpins `app_id` on the desktop dock.
    pub fn set_dock_pin(
        &mut self,
        app_id: &CanonicalAppId,
        pinned: bool,
    ) -> Result<(), CatalogPolicyError> {
        let entry = self
            .entries
            .get_mut(app_id)
            .ok_or(CatalogPolicyError::UnknownApp)?;
        entry.policy.pinned_to_dock = pinned;
        Ok(())
    }

    /// Overrides whether `app_id` appears in user launcher listings.
    pub fn set_launcher_visibility(
        &mut self,
        app_id: &CanonicalAppId,
        visible: Option<bool>,
    ) -> Result<(), CatalogPolicyError> {
        let entry = self
            .entries
            .get_mut(app_id)
            .ok_or(CatalogPolicyError::UnknownApp)?;
        entry.policy.show_in_launcher_override = visible;
        Ok(())
    }

    /// Returns a catalog entry by canonical ID.
    pub fn get(&self, app_id: &CanonicalAppId) -> Option<&CatalogEntry> {
        self.entries.get(app_id)
    }

    /// Looks up a catalog entry from a raw ID string (trimming and folding ASCII case on stack with zero heap allocations).
    pub fn find_entry(&self, raw_app_id: &str) -> Option<&CatalogEntry> {
        let trimmed = raw_app_id.trim();
        let has_upper = validate_raw_app_id_and_case(trimmed).ok()?;
        if !has_upper {
            return self.entries.get(trimmed);
        }
        let mut buf = [0u8; MAX_APP_ID_BYTES];
        for (dst, &src) in buf.iter_mut().zip(trimmed.as_bytes()) {
            *dst = src.to_ascii_lowercase();
        }
        let canon = core::str::from_utf8(&buf[..trimmed.len()]).ok()?;
        self.entries.get(canon)
    }

    /// Looks up a mutable catalog entry from a raw ID string on stack with zero heap allocations.
    pub fn find_entry_mut(&mut self, raw_app_id: &str) -> Option<&mut CatalogEntry> {
        let trimmed = raw_app_id.trim();
        let has_upper = validate_raw_app_id_and_case(trimmed).ok()?;
        if !has_upper {
            return self.entries.get_mut(trimmed);
        }
        let mut buf = [0u8; MAX_APP_ID_BYTES];
        for (dst, &src) in buf.iter_mut().zip(trimmed.as_bytes()) {
            *dst = src.to_ascii_lowercase();
        }
        let canon = core::str::from_utf8(&buf[..trimmed.len()]).ok()?;
        self.entries.get_mut(canon)
    }

    /// Looks up a registered [`ContainerGroup`] by raw group ID slice with zero heap allocations.
    pub fn group_by_str(&self, group_id: &str) -> Option<&ContainerGroup> {
        self.groups.get(group_id)
    }

    /// Returns all catalog entries in deterministic canonical order.
    pub fn entries(&self) -> impl Iterator<Item = &CatalogEntry> {
        self.entries.values()
    }

    /// Returns all registered container groups.
    pub fn groups(&self) -> impl Iterator<Item = &ContainerGroup> {
        self.groups.values()
    }

    /// Populates `out` after clearing it with launcher-visible entries sorted by title then ID (0 heap allocs when reused).
    pub fn launcher_visible_apps_into<'a>(&'a self, out: &mut Vec<&'a CatalogEntry>) {
        out.clear();
        for e in self.entries.values() {
            if e.show_in_launcher() {
                out.push(e);
            }
        }
        out.sort_unstable_by(|a, b| {
            a.descriptor
                .title
                .cmp(&b.descriptor.title)
                .then_with(|| a.descriptor.app_id.cmp(&b.descriptor.app_id))
        });
    }

    /// Returns all launcher-visible entries sorted deterministically by title then canonical ID.
    pub fn launcher_visible_apps(&self) -> Vec<&CatalogEntry> {
        let mut list = Vec::with_capacity(self.entries.len());
        self.launcher_visible_apps_into(&mut list);
        list
    }

    /// Populates `out` with launcher-visible entries matching ASCII-case-insensitive `query` (0 heap allocations when reused).
    pub fn search_apps_into<'a>(&'a self, query: &str, out: &mut Vec<&'a CatalogEntry>) {
        out.clear();
        let needle = query.trim();
        for e in self.entries.values() {
            if !e.show_in_launcher() {
                continue;
            }
            if needle.is_empty()
                || contains_ascii_ignore_case(&e.descriptor.title, needle)
                || contains_ascii_ignore_case(e.descriptor.app_id.as_str(), needle)
            {
                out.push(e);
            }
        }
        out.sort_unstable_by(|a, b| {
            a.descriptor
                .title
                .cmp(&b.descriptor.title)
                .then_with(|| a.descriptor.app_id.cmp(&b.descriptor.app_id))
        });
    }

    /// Populates `out` after clearing it with dock-pinned entries sorted by canonical ID (0 heap allocs when reused).
    pub fn dock_pinned_apps_into<'a>(&'a self, out: &mut Vec<&'a CatalogEntry>) {
        out.clear();
        for e in self.entries.values() {
            if e.policy.pinned_to_dock {
                out.push(e);
            }
        }
    }

    /// Returns all dock-pinned entries sorted cleanly by canonical ID.
    pub fn dock_pinned_apps(&self) -> Vec<&CatalogEntry> {
        let mut list = Vec::with_capacity(self.entries.len().min(16));
        self.dock_pinned_apps_into(&mut list);
        list
    }

    fn collect_boot_autostart_stack(
        &self,
    ) -> (
        [(u64, Option<&CanonicalAppId>); MAX_BOOT_AUTOSTART_APPS],
        usize,
    ) {
        let mut items: [(u64, Option<&CanonicalAppId>); MAX_BOOT_AUTOSTART_APPS] =
            [(u64::MAX, None); MAX_BOOT_AUTOSTART_APPS];
        let mut count = 0usize;
        for e in self.entries.values() {
            if !e.policy.boot_autostart {
                continue;
            }
            let seq = e.policy.boot_autostart_seq.unwrap_or(u64::MAX);
            let id = &e.descriptor.app_id;
            if count < MAX_BOOT_AUTOSTART_APPS {
                items[count] = (seq, Some(id));
                count += 1;
            } else {
                // Keep the smallest (seq, id) entries if invariant were ever exceeded.
                let mut max_idx = 0usize;
                for i in 1..count {
                    if (items[i].0, items[i].1) > (items[max_idx].0, items[max_idx].1) {
                        max_idx = i;
                    }
                }
                if (seq, Some(id)) < (items[max_idx].0, items[max_idx].1) {
                    items[max_idx] = (seq, Some(id));
                }
            }
        }
        items[..count].sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        (items, count)
    }

    /// Populates `out` after clearing it with the bounded ordered boot-autostart queue (0 heap allocations when reused).
    pub fn boot_autostart_queue_into<'a>(&'a self, out: &mut Vec<&'a CanonicalAppId>) {
        out.clear();
        let (items, count) = self.collect_boot_autostart_stack();
        for item in &items[..count] {
            if let Some(id) = item.1 {
                out.push(id);
            }
        }
    }

    /// Returns the bounded ordered queue of apps configured for automatic start at boot.
    pub fn boot_autostart_queue(&self) -> Vec<CanonicalAppId> {
        let (items, count) = self.collect_boot_autostart_stack();
        let mut out = Vec::with_capacity(count);
        for item in &items[..count] {
            if let Some(id) = item.1 {
                out.push((*id).clone());
            }
        }
        out
    }

    /// Computes a borrowed zero-allocation [`LaunchPlanRef`] for `raw_app_id` against live running containers/windows.
    pub fn plan_launch_ref<'a>(
        &'a self,
        raw_app_id: &str,
        focus_existing_if_running: bool,
    ) -> Result<LaunchPlanRef<'a>, CatalogPolicyError> {
        let entry = self
            .find_entry(raw_app_id)
            .ok_or(CatalogPolicyError::UnknownApp)?;
        let app_id = &entry.descriptor.app_id;
        let runtime = entry.effective_runtime();

        if focus_existing_if_running
            && let Some(existing) = self.running_windows.values().find(|w| &w.app_id == app_id)
        {
            return Ok(LaunchPlanRef::ReuseFocusedWindow {
                app_id,
                window_id: existing.window_id,
                container_id: existing.container_id,
            });
        }

        if !runtime.is_containerized() {
            return Ok(LaunchPlanRef::SpawnNative {
                app_id,
                origin: entry.descriptor.origin,
                exec_spec: entry.descriptor.exec_spec.as_str(),
            });
        }

        let prewarm = runtime.prewarm_snapshot();
        match &entry.policy.placement {
            ContainerPlacement::DedicatedIsolated => Ok(LaunchPlanRef::SpawnContainerAndApp {
                app_id,
                runtime,
                prewarm,
                placement: &entry.policy.placement,
                exclusive: true,
                teardown: ContainerTeardownPolicy::QuiesceToSnapshot,
            }),
            ContainerPlacement::EphemeralDisposable => Ok(LaunchPlanRef::SpawnContainerAndApp {
                app_id,
                runtime,
                prewarm,
                placement: &entry.policy.placement,
                exclusive: true,
                teardown: ContainerTeardownPolicy::DiscardEphemeral,
            }),
            ContainerPlacement::NamedGroup(gid) => {
                let group = self
                    .groups
                    .get(gid)
                    .ok_or(CatalogPolicyError::UnknownContainerGroup)?;
                if group.runtime != runtime {
                    return Err(CatalogPolicyError::GroupRuntimeMismatch {
                        app_runtime: runtime,
                        group_runtime: group.runtime,
                    });
                }
                if let Some(running) = self.running_containers.values().find(|c| {
                    !c.exclusive && c.runtime == runtime && c.group_id.as_ref() == Some(gid)
                }) {
                    if running.windows.len() >= group.max_concurrent_apps {
                        return Err(CatalogPolicyError::GroupWindowLimitReached {
                            group_id: gid.clone(),
                            limit: group.max_concurrent_apps,
                        });
                    }
                    Ok(LaunchPlanRef::AttachWindowToRunningContainer {
                        app_id,
                        runtime,
                        container_id: running.container_id,
                        group_id: Some(gid),
                    })
                } else {
                    let teardown = if group.persist_home {
                        ContainerTeardownPolicy::QuiesceToSnapshot
                    } else {
                        ContainerTeardownPolicy::DiscardEphemeral
                    };
                    Ok(LaunchPlanRef::SpawnContainerAndApp {
                        app_id,
                        runtime,
                        prewarm,
                        placement: &entry.policy.placement,
                        exclusive: false,
                        teardown,
                    })
                }
            }
            ContainerPlacement::AnyRunningCompatible => {
                if let Some(running) = self.running_containers.values().find(|c| {
                    !c.exclusive
                        && c.runtime == runtime
                        && c.group_id.as_ref().is_none_or(|gid| {
                            self.groups
                                .get(gid)
                                .is_some_and(|g| c.windows.len() < g.max_concurrent_apps)
                        })
                        && c.windows.len() < DEFAULT_GROUP_MAX_WINDOWS
                }) {
                    Ok(LaunchPlanRef::AttachWindowToRunningContainer {
                        app_id,
                        runtime,
                        container_id: running.container_id,
                        group_id: running.group_id.as_ref(),
                    })
                } else {
                    Ok(LaunchPlanRef::SpawnContainerAndApp {
                        app_id,
                        runtime,
                        prewarm,
                        placement: &entry.policy.placement,
                        exclusive: false,
                        teardown: ContainerTeardownPolicy::QuiesceToSnapshot,
                    })
                }
            }
        }
    }

    /// Computes the pure [`LaunchPlan`] for opening `app_id` against live running containers/windows.
    pub fn plan_launch(
        &self,
        app_id: &CanonicalAppId,
        focus_existing_if_running: bool,
    ) -> Result<LaunchPlan, CatalogPolicyError> {
        let plan_ref = self.plan_launch_ref(app_id.as_str(), focus_existing_if_running)?;
        Ok(match plan_ref {
            LaunchPlanRef::ReuseFocusedWindow {
                app_id,
                window_id,
                container_id,
            } => LaunchPlan::ReuseFocusedWindow {
                app_id: app_id.clone(),
                window_id,
                container_id,
            },
            LaunchPlanRef::SpawnNative {
                app_id,
                origin,
                exec_spec,
            } => LaunchPlan::SpawnNative {
                app_id: app_id.clone(),
                origin,
                exec_spec: String::from(exec_spec),
            },
            LaunchPlanRef::SpawnContainerAndApp {
                app_id,
                runtime,
                prewarm,
                placement,
                exclusive,
                teardown,
            } => LaunchPlan::SpawnContainerAndApp {
                app_id: app_id.clone(),
                runtime,
                prewarm,
                placement: placement.clone(),
                exclusive,
                teardown,
            },
            LaunchPlanRef::AttachWindowToRunningContainer {
                app_id,
                runtime,
                container_id,
                group_id,
            } => LaunchPlan::AttachWindowToRunningContainer {
                app_id: app_id.clone(),
                runtime,
                container_id,
                group_id: group_id.cloned(),
            },
        })
    }

    /// Applies [`Self::plan_launch`] atomically to running container and multi-window tracking state.
    pub fn execute_launch(
        &mut self,
        app_id: &CanonicalAppId,
        focus_existing_if_running: bool,
    ) -> Result<LaunchExecution, CatalogPolicyError> {
        let plan = self.plan_launch(app_id, focus_existing_if_running)?;
        match &plan {
            LaunchPlan::ReuseFocusedWindow {
                window_id,
                container_id,
                ..
            } => {
                let wid = *window_id;
                let cid = *container_id;
                self.set_focus(wid);
                Ok(LaunchExecution {
                    plan,
                    window_id: wid,
                    container_id: cid,
                })
            }
            LaunchPlan::SpawnNative { .. } => {
                let window_id = self.allocate_window_id()?;
                self.set_focus_clear();
                self.running_windows.insert(
                    window_id,
                    RunningWindow {
                        window_id,
                        app_id: app_id.clone(),
                        container_id: None,
                        runtime: RuntimeKind::NativeHost,
                        focused: true,
                    },
                );
                Ok(LaunchExecution {
                    plan,
                    window_id,
                    container_id: None,
                })
            }
            LaunchPlan::SpawnContainerAndApp {
                runtime,
                placement,
                exclusive,
                teardown,
                ..
            } => {
                let container_id = self.allocate_container_id()?;
                let window_id = self.allocate_window_id()?;
                let group_id = match placement {
                    ContainerPlacement::NamedGroup(gid) => Some(gid.clone()),
                    _ => None,
                };
                self.running_containers.insert(
                    container_id,
                    RunningContainer {
                        container_id,
                        runtime: *runtime,
                        placement: placement.clone(),
                        exclusive: *exclusive,
                        group_id,
                        windows: alloc::vec![window_id],
                        teardown: *teardown,
                    },
                );
                self.set_focus_clear();
                self.running_windows.insert(
                    window_id,
                    RunningWindow {
                        window_id,
                        app_id: app_id.clone(),
                        container_id: Some(container_id),
                        runtime: *runtime,
                        focused: true,
                    },
                );
                Ok(LaunchExecution {
                    plan,
                    window_id,
                    container_id: Some(container_id),
                })
            }
            LaunchPlan::AttachWindowToRunningContainer {
                runtime,
                container_id,
                ..
            } => {
                let rt = *runtime;
                let cid = *container_id;
                let window_id = self.allocate_window_id()?;
                let container = self
                    .running_containers
                    .get_mut(&cid)
                    .ok_or(CatalogPolicyError::InvalidHandleId)?;
                container.windows.push(window_id);
                self.set_focus_clear();
                self.running_windows.insert(
                    window_id,
                    RunningWindow {
                        window_id,
                        app_id: app_id.clone(),
                        container_id: Some(cid),
                        runtime: rt,
                        focused: true,
                    },
                );
                Ok(LaunchExecution {
                    plan,
                    window_id,
                    container_id: Some(cid),
                })
            }
        }
    }

    /// Closes one window; sibling windows stay active, while closing the last window tears down or quiesces the container.
    pub fn close_window(
        &mut self,
        window_id: WindowSlotId,
    ) -> Result<WindowCloseOutcome, CatalogPolicyError> {
        let win = self
            .running_windows
            .remove(&window_id)
            .ok_or(CatalogPolicyError::UnknownWindow)?;
        let Some(cid) = win.container_id else {
            return Ok(WindowCloseOutcome::NativeWindowClosed { window_id });
        };

        let Some(container) = self.running_containers.get_mut(&cid) else {
            return Ok(WindowCloseOutcome::NativeWindowClosed { window_id });
        };
        container.windows.retain(|&w| w != window_id);
        if !container.windows.is_empty() {
            return Ok(WindowCloseOutcome::ContainerStillActive {
                container_id: cid,
                remaining_windows: container.windows.len(),
            });
        }
        let closed = self
            .running_containers
            .remove(&cid)
            .ok_or(CatalogPolicyError::InvalidHandleId)?;
        match closed.teardown {
            ContainerTeardownPolicy::QuiesceToSnapshot => {
                Ok(WindowCloseOutcome::ContainerEligibleForQuiesce { container_id: cid })
            }
            ContainerTeardownPolicy::DiscardEphemeral => {
                Ok(WindowCloseOutcome::ContainerDiscarded { container_id: cid })
            }
        }
    }

    /// Returns a running container snapshot by handle.
    pub fn running_container(&self, id: ContainerInstanceId) -> Option<&RunningContainer> {
        self.running_containers.get(&id)
    }

    /// Returns a running top-level window snapshot by handle.
    pub fn running_window(&self, id: WindowSlotId) -> Option<&RunningWindow> {
        self.running_windows.get(&id)
    }

    /// Returns all active running container instances.
    pub fn running_containers(&self) -> impl Iterator<Item = &RunningContainer> {
        self.running_containers.values()
    }

    /// Returns all currently open top-level windows.
    pub fn running_windows(&self) -> impl Iterator<Item = &RunningWindow> {
        self.running_windows.values()
    }

    /// Encodes all user-defined container groups and app overrides into CRC32-signed `CRNCAT01` `out` reusing `body_scratch`.
    pub fn encode_policy_into(&self, body_scratch: &mut String, out: &mut String) {
        body_scratch.clear();
        let want_body = 32 + self.groups.len() * 64 + self.entries.len() * 64;
        if body_scratch.capacity() < want_body {
            body_scratch.reserve(want_body - body_scratch.capacity());
        }
        body_scratch.push_str("NEXT_AUTOSTART_SEQ ");
        push_u64_dec(body_scratch, self.next_autostart_seq.max(1));
        body_scratch.push('\n');
        for grp in self.groups.values() {
            body_scratch.push_str("GROUP ");
            body_scratch.push_str(grp.group_id.as_str());
            body_scratch.push(' ');
            body_scratch.push_str(grp.runtime.as_str());
            body_scratch.push(' ');
            body_scratch.push_str(bool_bit(grp.persist_home));
            body_scratch.push(' ');
            push_u64_dec(body_scratch, grp.max_concurrent_apps as u64);
            body_scratch.push('\n');
        }
        let default_policy = AppUserPolicy::default();
        for entry in self.entries.values() {
            let p = &entry.policy;
            if p == &default_policy {
                continue;
            }
            let rt = p.runtime_override.map_or("auto", |r| r.as_str());
            let launcher_vis = match p.show_in_launcher_override {
                Some(true) => "show",
                Some(false) => "hide",
                None => "auto",
            };
            body_scratch.push_str("OVERRIDE ");
            body_scratch.push_str(entry.descriptor.app_id.as_str());
            body_scratch.push(' ');
            body_scratch.push_str(entry.descriptor.origin.kind_str());
            body_scratch.push(' ');
            body_scratch.push_str(rt);
            body_scratch.push(' ');
            p.placement.write_encoded(body_scratch);
            body_scratch.push(' ');
            body_scratch.push_str(bool_bit(p.boot_autostart));
            body_scratch.push(' ');
            push_u64_dec(body_scratch, p.boot_autostart_seq.unwrap_or(0));
            body_scratch.push(' ');
            body_scratch.push_str(bool_bit(p.pinned_to_dock));
            body_scratch.push(' ');
            body_scratch.push_str(launcher_vis);
            body_scratch.push('\n');
        }
        let crc = crc32_ieee(body_scratch.as_bytes());
        out.clear();
        let want_out = 24 + body_scratch.len();
        if out.capacity() < want_out {
            out.reserve(want_out - out.capacity());
        }
        out.push_str(LEDGER_MAGIC);
        out.push_str("\ncrc32=");
        push_u32_hex8(out, crc);
        out.push('\n');
        out.push_str(body_scratch);
    }

    /// Encodes all user-defined container groups and app overrides into CRC32-signed `CRNCAT01` format.
    pub fn encode_policy(&self) -> String {
        let mut body = String::with_capacity(32 + self.groups.len() * 64 + self.entries.len() * 64);
        let mut out = String::with_capacity(64 + self.groups.len() * 64 + self.entries.len() * 64);
        self.encode_policy_into(&mut body, &mut out);
        out
    }

    /// Decodes a CRC32-verified `CRNCAT01` policy document and applies groups/overrides onto `self`
    /// atomically without temporary tree/set allocations.
    pub fn apply_persisted_policy(&mut self, raw: &str) -> Result<(), CatalogPolicyError> {
        let (next_autostart_seq, header_lines) = parse_crncat01_header(raw)?;

        // Pass 1: Read-only validation across all GROUP and OVERRIDE records using stack storage.
        let mut group_metas: [(&str, RuntimeKind); MAX_CONTAINER_GROUPS] =
            [("", RuntimeKind::NativeHost); MAX_CONTAINER_GROUPS];
        let mut group_meta_len = 0usize;
        let mut new_group_count = 0usize;
        let mut group_rt_changed = false;
        let mut autostart_seen = StackAutostartSet::new();
        let mut overrides_sorted = true;
        let mut prev_id = [0u8; MAX_APP_ID_BYTES];
        let mut prev_len = 0usize;
        let mut entries_iter = self.entries.iter().peekable();

        let mut file_override_count = 0usize;
        let mut file_autostart_count = 0usize;
        let mut app_id_buf = [0u8; MAX_APP_ID_BYTES];
        let mut gid_buf = [0u8; MAX_GROUP_ID_BYTES + 8];
        for line in header_lines.clone() {
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split(' ');
            match parts.next() {
                Some("GROUP") => {
                    let (gid, rt, _, _) = parse_group_parts(&mut parts)?;
                    if group_meta_len >= MAX_CONTAINER_GROUPS {
                        return Err(CatalogPolicyError::TooManyGroups);
                    }
                    if group_metas[..group_meta_len]
                        .iter()
                        .any(|(existing, _)| *existing == gid)
                    {
                        return Err(CatalogPolicyError::CorruptLedger("duplicate GROUP record"));
                    }
                    if let Some(existing) = self.groups.get(gid) {
                        if existing.runtime != rt {
                            group_rt_changed = true;
                        }
                    } else {
                        new_group_count += 1;
                        if self.groups.len() + new_group_count > MAX_CONTAINER_GROUPS {
                            return Err(CatalogPolicyError::TooManyGroups);
                        }
                    }
                    group_metas[group_meta_len] = (gid, rt);
                    group_meta_len += 1;
                }
                Some("OVERRIDE") => {
                    file_override_count += 1;
                    if file_override_count > MAX_CATALOG_APPS {
                        return Err(CatalogPolicyError::CatalogFull);
                    }
                    let rec = parse_override_parts_stack(
                        &mut parts,
                        &mut app_id_buf,
                        &mut gid_buf,
                        &mut |gid| {
                            group_metas[..group_meta_len]
                                .iter()
                                .find(|(g, _)| *g == gid)
                                .map(|(_, rt)| *rt)
                        },
                    )?;
                    let id_bytes = rec.app_id.as_bytes();
                    if overrides_sorted && prev_len > 0 && id_bytes <= &prev_id[..prev_len] {
                        overrides_sorted = false;
                        for (eid, e) in entries_iter.by_ref() {
                            if e.policy.boot_autostart && !autostart_seen.insert(eid.as_str()) {
                                return Err(CatalogPolicyError::TooManyBootAutostartApps);
                            }
                        }
                    }
                    let matched_entry = if overrides_sorted {
                        prev_id[..id_bytes.len()].copy_from_slice(id_bytes);
                        prev_len = id_bytes.len();
                        while let Some(&(eid, e)) = entries_iter.peek() {
                            if eid.as_str() >= rec.app_id {
                                break;
                            }
                            let _ = entries_iter.next();
                            if e.policy.boot_autostart && !autostart_seen.insert(eid.as_str()) {
                                return Err(CatalogPolicyError::TooManyBootAutostartApps);
                            }
                        }
                        if entries_iter
                            .peek()
                            .is_some_and(|&(eid, _)| eid.as_str() == rec.app_id)
                        {
                            entries_iter.next().map(|(_, e)| e)
                        } else {
                            None
                        }
                    } else {
                        self.entries.get(rec.app_id)
                    };
                    if rec.boot_autostart {
                        file_autostart_count += 1;
                        if file_autostart_count > MAX_BOOT_AUTOSTART_APPS
                            || !autostart_seen.insert(rec.app_id)
                        {
                            return Err(CatalogPolicyError::TooManyBootAutostartApps);
                        }
                    } else if !overrides_sorted {
                        autostart_seen.remove(rec.app_id);
                    }
                    if let Some(entry) = matched_entry {
                        if let Some(rt) = rec.runtime_override
                            && !entry.descriptor.origin.supports_runtime(rt)
                        {
                            return Err(CatalogPolicyError::IncompatibleOriginRuntime {
                                origin_kind: entry.descriptor.origin.kind_str(),
                                runtime: rt,
                            });
                        }
                        let effective_rt = rec
                            .runtime_override
                            .unwrap_or_else(|| entry.descriptor.origin.default_runtime());
                        if !effective_rt.is_containerized() && rec.placement_tag != "dedicated" {
                            return Err(CatalogPolicyError::NativeRuntimePlacementRejected);
                        }
                        if let Some((_, grp_rt)) = rec.named_group
                            && grp_rt != effective_rt
                        {
                            return Err(CatalogPolicyError::GroupRuntimeMismatch {
                                app_runtime: effective_rt,
                                group_runtime: grp_rt,
                            });
                        }
                    }
                }
                _ => return Err(CatalogPolicyError::CorruptLedger("unknown CRNCAT01 tag")),
            }
        }
        if overrides_sorted {
            for (eid, e) in entries_iter {
                if e.policy.boot_autostart && !autostart_seen.insert(eid.as_str()) {
                    return Err(CatalogPolicyError::TooManyBootAutostartApps);
                }
            }
        }
        if group_rt_changed {
            for entry in self.entries.values() {
                if let ContainerPlacement::NamedGroup(ref app_gid) = entry.policy.placement
                    && let Some((_, rt)) = group_metas[..group_meta_len]
                        .iter()
                        .find(|(g, _)| *g == app_gid.as_str())
                    && entry.effective_runtime() != *rt
                {
                    return Err(CatalogPolicyError::GroupRuntimeMismatch {
                        app_runtime: entry.effective_runtime(),
                        group_runtime: *rt,
                    });
                }
            }
        }
        if autostart_seen.len() > MAX_BOOT_AUTOSTART_APPS {
            return Err(CatalogPolicyError::TooManyBootAutostartApps);
        }

        // Pass 2: Apply validated records in place reusing existing allocations and a sorted cursor when ordered.
        self.next_autostart_seq = self.next_autostart_seq.max(next_autostart_seq);
        if overrides_sorted {
            let mut cursor = self.entries.iter_mut();
            let mut next_mut = cursor.next();
            apply_validated_policy_lines(
                &mut self.groups,
                header_lines,
                &mut app_id_buf,
                &mut gid_buf,
                &mut |app_id, parts, gid_scratch| {
                    while next_mut.as_ref().is_some_and(|(k, _)| k.as_str() < app_id) {
                        next_mut = cursor.next();
                    }
                    if next_mut.as_ref().is_some_and(|(k, _)| k.as_str() == app_id)
                        && let Some((_, entry)) = next_mut.take()
                    {
                        apply_override_line_to_entry(entry, parts, gid_scratch)?;
                        next_mut = cursor.next();
                    }
                    Ok(())
                },
            )?;
        } else {
            apply_validated_policy_lines(
                &mut self.groups,
                header_lines,
                &mut app_id_buf,
                &mut gid_buf,
                &mut |app_id, parts, gid_scratch| {
                    if let Some(entry) = self.entries.get_mut(app_id) {
                        apply_override_line_to_entry(entry, parts, gid_scratch)?;
                    }
                    Ok(())
                },
            )?;
        }
        Ok(())
    }

    fn set_focus(&mut self, focus_id: WindowSlotId) {
        for (id, win) in &mut self.running_windows {
            win.focused = *id == focus_id;
        }
    }

    fn set_focus_clear(&mut self) {
        for win in self.running_windows.values_mut() {
            win.focused = false;
        }
    }

    fn allocate_container_id(&mut self) -> Result<ContainerInstanceId, CatalogPolicyError> {
        let id = ContainerInstanceId::new(self.next_container_id)?;
        self.next_container_id = self.next_container_id.saturating_add(1);
        Ok(id)
    }

    fn allocate_window_id(&mut self) -> Result<WindowSlotId, CatalogPolicyError> {
        let id = WindowSlotId::new(self.next_window_id)?;
        self.next_window_id = self.next_window_id.saturating_add(1);
        Ok(id)
    }
}

/// Decoded `CRNCAT01` persistence snapshot before merging with discovered app descriptors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogPolicySnapshot {
    /// Next monotonic autostart sequence watermark.
    pub next_autostart_seq: u64,
    /// Validated user container groups.
    pub groups: Vec<ContainerGroup>,
    /// Validated per-app user overrides.
    pub overrides: Vec<PersistedAppOverride>,
}

/// Single persisted user policy override entry from a `CRNCAT01` store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PersistedAppOverride {
    /// Target canonical app identifier.
    pub app_id: CanonicalAppId,
    /// Recorded origin category for audit consistency.
    pub origin_kind: String,
    /// Restored user policy fields.
    pub policy: AppUserPolicy,
}

/// Decodes a CRC32-signed `CRNCAT01` persistence payload into `out`, reusing existing `groups`
/// and `overrides` buffer capacities for zero steady-state allocations.
pub fn decode_policy_snapshot_into(
    raw: &str,
    out: &mut CatalogPolicySnapshot,
) -> Result<(), CatalogPolicyError> {
    let res = (|| -> Result<(usize, usize), CatalogPolicyError> {
        let (next_autostart_seq, lines) = parse_crncat01_header(raw)?;
        out.next_autostart_seq = next_autostart_seq;

        let mut g_count = 0usize;
        let mut o_count = 0usize;
        let mut autostart_count = 0usize;
        let mut app_id_buf = [0u8; MAX_APP_ID_BYTES];
        let mut gid_buf = [0u8; MAX_GROUP_ID_BYTES + 8];

        for line in lines {
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split(' ');
            match parts.next() {
                Some("GROUP") => {
                    let (gid, rt, persist_home, max_concurrent) = parse_group_parts(&mut parts)?;
                    if g_count >= MAX_CONTAINER_GROUPS {
                        return Err(CatalogPolicyError::TooManyGroups);
                    }
                    if out.groups[..g_count]
                        .iter()
                        .any(|g| g.group_id.as_str() == gid)
                    {
                        return Err(CatalogPolicyError::CorruptLedger("duplicate GROUP record"));
                    }
                    if g_count < out.groups.len() {
                        let slot = &mut out.groups[g_count];
                        slot.group_id.0.clear();
                        slot.group_id.0.push_str(gid);
                        slot.runtime = rt;
                        slot.persist_home = persist_home;
                        slot.max_concurrent_apps = max_concurrent;
                    } else {
                        out.groups.push(ContainerGroup::new(
                            ContainerGroupId::new(gid)?,
                            rt,
                            persist_home,
                            max_concurrent,
                        )?);
                    }
                    g_count += 1;
                }
                Some("OVERRIDE") => {
                    if o_count >= MAX_CATALOG_APPS {
                        return Err(CatalogPolicyError::CatalogFull);
                    }
                    let rec = parse_override_parts_stack(
                        &mut parts,
                        &mut app_id_buf,
                        &mut gid_buf,
                        &mut |gid| {
                            out.groups[..g_count]
                                .iter()
                                .find(|g| g.group_id.as_str() == gid)
                                .map(|g| g.runtime)
                        },
                    )?;
                    if rec.boot_autostart {
                        autostart_count += 1;
                        if autostart_count > MAX_BOOT_AUTOSTART_APPS {
                            return Err(CatalogPolicyError::TooManyBootAutostartApps);
                        }
                    }
                    if o_count < out.overrides.len() {
                        let slot = &mut out.overrides[o_count];
                        slot.app_id.0.clear();
                        slot.app_id.0.push_str(rec.app_id);
                        slot.origin_kind.clear();
                        slot.origin_kind.push_str(rec.origin_kind);
                        slot.policy.runtime_override = rec.runtime_override;
                        slot.policy.boot_autostart = rec.boot_autostart;
                        slot.policy.boot_autostart_seq = rec.boot_autostart_seq;
                        slot.policy.pinned_to_dock = rec.pinned_to_dock;
                        slot.policy.show_in_launcher_override = rec.show_in_launcher_override;
                        match rec.placement_tag {
                            "dedicated" => {
                                slot.policy.placement = ContainerPlacement::DedicatedIsolated;
                            }
                            "any_running" => {
                                slot.policy.placement = ContainerPlacement::AnyRunningCompatible;
                            }
                            "ephemeral" => {
                                slot.policy.placement = ContainerPlacement::EphemeralDisposable;
                            }
                            "named_group" => {
                                let (gid_str, _) = rec
                                    .named_group
                                    .ok_or(CatalogPolicyError::UnknownContainerGroup)?;
                                if let ContainerPlacement::NamedGroup(ref mut existing_gid) =
                                    slot.policy.placement
                                {
                                    existing_gid.0.clear();
                                    existing_gid.0.push_str(gid_str);
                                } else {
                                    slot.policy.placement = ContainerPlacement::NamedGroup(
                                        ContainerGroupId::new(gid_str)?,
                                    );
                                }
                            }
                            _ => {
                                return Err(CatalogPolicyError::CorruptLedger(
                                    "invalid placement record",
                                ));
                            }
                        }
                    } else {
                        let placement = match rec.placement_tag {
                            "dedicated" => ContainerPlacement::DedicatedIsolated,
                            "any_running" => ContainerPlacement::AnyRunningCompatible,
                            "ephemeral" => ContainerPlacement::EphemeralDisposable,
                            "named_group" => ContainerPlacement::NamedGroup(ContainerGroupId::new(
                                rec.named_group
                                    .ok_or(CatalogPolicyError::UnknownContainerGroup)?
                                    .0,
                            )?),
                            _ => {
                                return Err(CatalogPolicyError::CorruptLedger(
                                    "invalid placement record",
                                ));
                            }
                        };
                        out.overrides.push(PersistedAppOverride {
                            app_id: CanonicalAppId::new(rec.app_id)?,
                            origin_kind: String::from(rec.origin_kind),
                            policy: AppUserPolicy {
                                runtime_override: rec.runtime_override,
                                placement,
                                boot_autostart: rec.boot_autostart,
                                boot_autostart_seq: rec.boot_autostart_seq,
                                pinned_to_dock: rec.pinned_to_dock,
                                show_in_launcher_override: rec.show_in_launcher_override,
                            },
                        });
                    }
                    o_count += 1;
                }
                _ => return Err(CatalogPolicyError::CorruptLedger("unknown CRNCAT01 tag")),
            }
        }

        Ok((g_count, o_count))
    })();

    match res {
        Ok((g_count, o_count)) => {
            out.groups.truncate(g_count);
            out.overrides.truncate(o_count);
            Ok(())
        }
        Err(err) => {
            out.groups.clear();
            out.overrides.clear();
            Err(err)
        }
    }
}

/// Parses and validates a CRC32-signed `CRNCAT01` persistence payload without mutating a live catalog.
pub fn decode_policy_snapshot(raw: &str) -> Result<CatalogPolicySnapshot, CatalogPolicyError> {
    let mut out = CatalogPolicySnapshot {
        next_autostart_seq: 1,
        groups: Vec::new(),
        overrides: Vec::new(),
    };
    decode_policy_snapshot_into(raw, &mut out)?;
    Ok(out)
}

/// Applies persisted `CRNCAT01` state to `catalog` or resets cleanly to defaults if corrupt.
pub fn decode_or_default(catalog: &mut AppCatalog, raw: &str) -> CatalogRecoveryOutcome {
    match catalog.apply_persisted_policy(raw) {
        Ok(()) => CatalogRecoveryOutcome::Recovered,
        Err(err) => {
            let mut reason = String::with_capacity(80);
            write_catalog_policy_error_into(&err, &mut reason);
            CatalogRecoveryOutcome::ResetToDefault { reason }
        }
    }
}

/// Runs an offline self-test verifying multi-source ingestion, backend toggles, group placement,
/// multi-window container sharing, re-discovery override preservation, and `CRNCAT01` persistence.
pub fn run_selftest() -> Result<AppCatalogSelftestSummary, CatalogPolicyError> {
    let mut catalog = AppCatalog::new();
    let batch = vec![
        AppDescriptorInput {
            app_id: String::from("aur:text-pad"),
            origin: AppOrigin::LinuxAurPackage,
            title: String::from("Text Pad"),
            version: Some(String::from("1.4.0")),
            exec_spec: String::from("/bin/text-pad"),
            args: Vec::new(),
            workdir: None,
            icon_path: None,
            default_show_in_launcher: true,
        },
        AppDescriptorInput {
            app_id: String::from("desktop:term-tool"),
            origin: AppOrigin::LinuxDesktopEntry,
            title: String::from("Terminal Tool"),
            version: Some(String::from("2.0.1")),
            exec_spec: String::from("/bin/term-tool"),
            args: Vec::new(),
            workdir: None,
            icon_path: None,
            default_show_in_launcher: true,
        },
        AppDescriptorInput {
            app_id: String::from("steam:900101"),
            origin: AppOrigin::WindowsSteamApp { app_id: 900101 },
            title: String::from("Space Sim"),
            version: Some(String::from("1.0")),
            exec_spec: String::from("C:/Games/SpaceSim/sim.exe"),
            args: Vec::new(),
            workdir: Some(String::from("C:/Games/SpaceSim")),
            icon_path: None,
            default_show_in_launcher: true,
        },
        AppDescriptorInput {
            app_id: String::from("llm:unit-helper"),
            origin: AppOrigin::GeneratedLlmApp,
            title: String::from("Unit Helper"),
            version: Some(String::from("1")),
            exec_spec: String::from("cranscript:unit-helper"),
            args: Vec::new(),
            workdir: None,
            icon_path: None,
            default_show_in_launcher: true,
        },
        AppDescriptorInput {
            app_id: String::from("bad:bidi"),
            origin: AppOrigin::LinuxDesktopEntry,
            title: String::from("Evil\u{202E}App"),
            version: None,
            exec_spec: String::from("/bin/ok"),
            args: Vec::new(),
            workdir: None,
            icon_path: None,
            default_show_in_launcher: true,
        },
        AppDescriptorInput {
            app_id: String::from("bad:trav"),
            origin: AppOrigin::WindowsPeBinary,
            title: String::from("Bad Exec"),
            version: None,
            exec_spec: String::from("../../secret.exe"),
            args: Vec::new(),
            workdir: None,
            icon_path: None,
            default_show_in_launcher: true,
        },
    ];
    let report = catalog.ingest_discovered_apps(batch);
    if report.accepted != 4 || report.rejected.len() != 2 {
        return Err(CatalogPolicyError::UnsafeMetadata(
            "selftest ingestion counts mismatch",
        ));
    }

    // Switch Windows Steam app to Wine, place Linux apps into named group "Personal".
    let steam_id = CanonicalAppId::new("steam:900101")?;
    catalog.set_app_runtime(&steam_id, RuntimeKind::LinuxWineContainer)?;
    let personal = ContainerGroupId::new("Personal")?;
    catalog.upsert_group(ContainerGroup::new(
        personal.clone(),
        RuntimeKind::LinuxContainer,
        true,
        8,
    )?)?;
    let pad_id = CanonicalAppId::new("aur:text-pad")?;
    let term_id = CanonicalAppId::new("desktop:term-tool")?;
    catalog.set_app_placement(&pad_id, ContainerPlacement::NamedGroup(personal.clone()))?;
    catalog.set_app_placement(&term_id, ContainerPlacement::NamedGroup(personal))?;
    catalog.set_boot_autostart(&pad_id, true)?;

    // Multi-window execution inside the shared "Personal" container.
    let w1 = catalog.execute_launch(&pad_id, false)?;
    let w2 = catalog.execute_launch(&term_id, false)?;
    if w1.window_id == w2.window_id || w1.container_id != w2.container_id {
        return Err(CatalogPolicyError::InvalidHandleId);
    }
    if !matches!(
        catalog.close_window(w1.window_id)?,
        WindowCloseOutcome::ContainerStillActive {
            remaining_windows: 1,
            ..
        }
    ) {
        return Err(CatalogPolicyError::InvalidHandleId);
    }
    if !matches!(
        catalog.close_window(w2.window_id)?,
        WindowCloseOutcome::ContainerEligibleForQuiesce { .. }
    ) {
        return Err(CatalogPolicyError::InvalidHandleId);
    }

    // Re-discovery updates version while preserving runtime override and boot_autostart.
    catalog.upsert_discovered(AppDescriptorInput {
        app_id: String::from("aur:text-pad"),
        origin: AppOrigin::LinuxAurPackage,
        title: String::from("Text Pad"),
        version: Some(String::from("1.5.0")),
        exec_spec: String::from("/bin/text-pad"),
        args: Vec::new(),
        workdir: None,
        icon_path: None,
        default_show_in_launcher: true,
    })?;
    let mut autostart_refs = Vec::new();
    catalog.boot_autostart_queue_into(&mut autostart_refs);
    if autostart_refs.as_slice() != [&pad_id] {
        return Err(CatalogPolicyError::UnsafeMetadata(
            "boot_autostart lost across re-discovery",
        ));
    }

    let encoded = catalog.encode_policy();
    let mut restored = AppCatalog::new();
    restored.upsert_discovered(AppDescriptorInput {
        app_id: String::from("aur:text-pad"),
        origin: AppOrigin::LinuxAurPackage,
        title: String::from("Text Pad"),
        version: Some(String::from("1.5.0")),
        exec_spec: String::from("/bin/text-pad"),
        args: Vec::new(),
        workdir: None,
        icon_path: None,
        default_show_in_launcher: true,
    })?;
    if decode_or_default(&mut restored, &encoded) != CatalogRecoveryOutcome::Recovered {
        return Err(CatalogPolicyError::CorruptLedger("selftest decode failure"));
    }
    if restored.boot_autostart_queue() != [pad_id] {
        return Err(CatalogPolicyError::CorruptLedger(
            "selftest restored policy mismatch",
        ));
    }

    Ok(AppCatalogSelftestSummary {
        ingested_apps: 4,
        rejected_unsafe_entries: 2,
        multi_window_attachments: 1,
        preserved_overrides_on_rediscovery: 2,
        ledger_roundtrips: 1,
        zero_hardcoded_app_names: true,
    })
}

fn validate_raw_app_id_and_case(trimmed: &str) -> Result<bool, CatalogPolicyError> {
    if trimmed.is_empty()
        || trimmed.len() > MAX_APP_ID_BYTES
        || trimmed.starts_with('.')
        || trimmed.contains("..")
    {
        return Err(CatalogPolicyError::InvalidAppId);
    }
    let mut has_upper = false;
    for &b in trimmed.as_bytes() {
        if !(b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b':')) {
            return Err(CatalogPolicyError::InvalidAppId);
        }
        has_upper |= b.is_ascii_uppercase();
    }
    Ok(has_upper)
}

fn validate_raw_app_id(raw: &str) -> Result<(), CatalogPolicyError> {
    validate_raw_app_id_and_case(raw.trim()).map(|_| ())
}

fn canonical_app_id_stack<'buf, 'raw: 'buf>(
    raw: &'raw str,
    buf: &'buf mut [u8; MAX_APP_ID_BYTES],
) -> Result<&'buf str, CatalogPolicyError> {
    let trimmed = raw.trim();
    let has_upper = validate_raw_app_id_and_case(trimmed)?;
    if !has_upper {
        return Ok(trimmed);
    }
    for (dst, &src) in buf.iter_mut().zip(trimmed.as_bytes()) {
        *dst = src.to_ascii_lowercase();
    }
    core::str::from_utf8(&buf[..trimmed.len()]).map_err(|_| CatalogPolicyError::InvalidAppId)
}

fn validate_container_group_id_str(raw: &str) -> Result<(), CatalogPolicyError> {
    if raw.is_empty()
        || raw.len() > MAX_GROUP_ID_BYTES
        || raw.starts_with('.')
        || raw.contains("..")
        || !raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(CatalogPolicyError::InvalidGroupId);
    }
    Ok(())
}

fn push_u32_hex8(out: &mut String, val: u32) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let bytes = [
        HEX[((val >> 28) & 0xf) as usize],
        HEX[((val >> 24) & 0xf) as usize],
        HEX[((val >> 20) & 0xf) as usize],
        HEX[((val >> 16) & 0xf) as usize],
        HEX[((val >> 12) & 0xf) as usize],
        HEX[((val >> 8) & 0xf) as usize],
        HEX[((val >> 4) & 0xf) as usize],
        HEX[(val & 0xf) as usize],
    ];
    if let Ok(s) = core::str::from_utf8(&bytes) {
        out.push_str(s);
    }
}

struct StackAutostartSet {
    lens: [u8; MAX_BOOT_AUTOSTART_APPS * 2],
    ids: [[u8; MAX_APP_ID_BYTES]; MAX_BOOT_AUTOSTART_APPS * 2],
    count: usize,
}

impl StackAutostartSet {
    const fn new() -> Self {
        Self {
            lens: [0; MAX_BOOT_AUTOSTART_APPS * 2],
            ids: [[0; MAX_APP_ID_BYTES]; MAX_BOOT_AUTOSTART_APPS * 2],
            count: 0,
        }
    }

    const fn len(&self) -> usize {
        self.count
    }

    fn contains(&self, id: &str) -> bool {
        let bytes = id.as_bytes();
        self.ids[..self.count]
            .iter()
            .zip(&self.lens[..self.count])
            .any(|(buf, &len)| &buf[..usize::from(len)] == bytes)
    }

    fn insert(&mut self, id: &str) -> bool {
        if self.contains(id) {
            return true;
        }
        if self.count >= MAX_BOOT_AUTOSTART_APPS * 2 || id.len() > MAX_APP_ID_BYTES {
            return false;
        }
        self.ids[self.count][..id.len()].copy_from_slice(id.as_bytes());
        self.lens[self.count] = id.len() as u8;
        self.count += 1;
        true
    }

    fn remove(&mut self, id: &str) {
        let bytes = id.as_bytes();
        if let Some(pos) = self.ids[..self.count]
            .iter()
            .zip(&self.lens[..self.count])
            .position(|(buf, &len)| &buf[..usize::from(len)] == bytes)
        {
            self.count -= 1;
            if pos != self.count {
                self.ids[pos] = self.ids[self.count];
                self.lens[pos] = self.lens[self.count];
            }
        }
    }
}

struct ParsedOverrideRef<'raw, 'buf> {
    app_id: &'buf str,
    origin_kind: &'raw str,
    runtime_override: Option<RuntimeKind>,
    placement_tag: &'raw str,
    named_group: Option<(&'buf str, RuntimeKind)>,
    boot_autostart: bool,
    boot_autostart_seq: Option<u64>,
    pinned_to_dock: bool,
    show_in_launcher_override: Option<bool>,
}

fn parse_crncat01_header(raw: &str) -> Result<(u64, core::str::Lines<'_>), CatalogPolicyError> {
    let mut lines = raw.lines();
    let Some(magic) = lines.next() else {
        return Err(CatalogPolicyError::CorruptLedger("empty CRNCAT01 ledger"));
    };
    if magic != LEDGER_MAGIC {
        return Err(CatalogPolicyError::CorruptLedger("bad CRNCAT01 magic"));
    }
    let Some(crc_line) = lines.next() else {
        return Err(CatalogPolicyError::CorruptLedger("missing crc32 header"));
    };
    let Some(crc_hex) = crc_line.strip_prefix("crc32=") else {
        return Err(CatalogPolicyError::CorruptLedger("malformed crc32 header"));
    };
    let expected_crc = u32::from_str_radix(crc_hex, 16)
        .map_err(|_| CatalogPolicyError::CorruptLedger("invalid crc32 hex"))?;
    let body_start = raw
        .find('\n')
        .and_then(|i| raw[i + 1..].find('\n').map(|j| i + 1 + j + 1))
        .unwrap_or(raw.len());
    if crc32_ieee(&raw.as_bytes()[body_start..]) != expected_crc {
        return Err(CatalogPolicyError::CorruptLedger("CRC32 checksum mismatch"));
    }
    let Some(seq_line) = lines.next() else {
        return Err(CatalogPolicyError::CorruptLedger(
            "missing NEXT_AUTOSTART_SEQ",
        ));
    };
    let Some(seq_raw) = seq_line.strip_prefix("NEXT_AUTOSTART_SEQ ") else {
        return Err(CatalogPolicyError::CorruptLedger(
            "invalid NEXT_AUTOSTART_SEQ record",
        ));
    };
    let next_autostart_seq = seq_raw
        .parse::<u64>()
        .map_err(|_| CatalogPolicyError::CorruptLedger("invalid NEXT_AUTOSTART_SEQ integer"))?;
    if next_autostart_seq == 0 {
        return Err(CatalogPolicyError::CorruptLedger(
            "NEXT_AUTOSTART_SEQ must be non-zero",
        ));
    }
    Ok((next_autostart_seq, lines))
}

fn parse_group_parts<'a>(
    parts: &mut core::str::Split<'a, char>,
) -> Result<(&'a str, RuntimeKind, bool, usize), CatalogPolicyError> {
    let gid = parts
        .next()
        .ok_or(CatalogPolicyError::CorruptLedger("invalid GROUP arity"))?;
    let rt_s = parts
        .next()
        .ok_or(CatalogPolicyError::CorruptLedger("invalid GROUP arity"))?;
    let persist_s = parts
        .next()
        .ok_or(CatalogPolicyError::CorruptLedger("invalid GROUP arity"))?;
    let max_s = parts
        .next()
        .ok_or(CatalogPolicyError::CorruptLedger("invalid GROUP arity"))?;
    if parts.next().is_some() {
        return Err(CatalogPolicyError::CorruptLedger("invalid GROUP arity"));
    }
    validate_container_group_id_str(gid)?;
    let rt = RuntimeKind::parse(rt_s)
        .ok_or(CatalogPolicyError::CorruptLedger("unknown GROUP runtime"))?;
    if !rt.is_containerized() {
        return Err(CatalogPolicyError::InvalidGroupRuntime);
    }
    let persist_home = parse_bool_bit(persist_s)?;
    let max_concurrent = max_s
        .parse::<usize>()
        .map_err(|_| CatalogPolicyError::CorruptLedger("invalid group max_concurrent_apps"))?;
    if max_concurrent == 0 || max_concurrent > 64 {
        return Err(CatalogPolicyError::InvalidGroupConfig(
            "max_concurrent_apps must be within 1..=64",
        ));
    }
    Ok((gid, rt, persist_home, max_concurrent))
}

fn parse_override_parts_stack<'raw, 'buf>(
    parts: &mut core::str::Split<'raw, char>,
    app_id_buf: &'buf mut [u8; MAX_APP_ID_BYTES],
    gid_buf: &'buf mut [u8; MAX_GROUP_ID_BYTES + 8],
    group_lookup: &mut impl FnMut(&str) -> Option<RuntimeKind>,
) -> Result<ParsedOverrideRef<'raw, 'buf>, CatalogPolicyError>
where
    'raw: 'buf,
{
    let raw_id = parts
        .next()
        .ok_or(CatalogPolicyError::CorruptLedger("invalid OVERRIDE arity"))?;
    let origin_kind = parts
        .next()
        .ok_or(CatalogPolicyError::CorruptLedger("invalid OVERRIDE arity"))?;
    let rt_s = parts
        .next()
        .ok_or(CatalogPolicyError::CorruptLedger("invalid OVERRIDE arity"))?;
    let place_tag = parts
        .next()
        .ok_or(CatalogPolicyError::CorruptLedger("invalid OVERRIDE arity"))?;
    let place_arg = parts
        .next()
        .ok_or(CatalogPolicyError::CorruptLedger("invalid OVERRIDE arity"))?;
    let boot_s = parts
        .next()
        .ok_or(CatalogPolicyError::CorruptLedger("invalid OVERRIDE arity"))?;
    let seq_s = parts
        .next()
        .ok_or(CatalogPolicyError::CorruptLedger("invalid OVERRIDE arity"))?;
    let pin_s = parts
        .next()
        .ok_or(CatalogPolicyError::CorruptLedger("invalid OVERRIDE arity"))?;
    let vis_s = parts
        .next()
        .ok_or(CatalogPolicyError::CorruptLedger("invalid OVERRIDE arity"))?;
    if parts.next().is_some() {
        return Err(CatalogPolicyError::CorruptLedger("invalid OVERRIDE arity"));
    }
    let app_id = canonical_app_id_stack(raw_id, app_id_buf)?;
    let runtime_override = if rt_s == "auto" {
        None
    } else {
        Some(
            RuntimeKind::parse(rt_s).ok_or(CatalogPolicyError::CorruptLedger(
                "unknown OVERRIDE runtime",
            ))?,
        )
    };
    let named_group = match place_tag {
        "dedicated" | "any_running" | "ephemeral" if place_arg == "-" => None,
        "named_group" => {
            let gid_raw = percent_decode_group_id_stack(place_arg, gid_buf)?;
            validate_container_group_id_str(gid_raw)?;
            let grp_rt = group_lookup(gid_raw).ok_or(CatalogPolicyError::UnknownContainerGroup)?;
            if let Some(rt) = runtime_override
                && rt != grp_rt
            {
                return Err(CatalogPolicyError::GroupRuntimeMismatch {
                    app_runtime: rt,
                    group_runtime: grp_rt,
                });
            }
            Some((gid_raw, grp_rt))
        }
        _ => {
            return Err(CatalogPolicyError::CorruptLedger(
                "invalid placement record",
            ));
        }
    };
    let boot_autostart = parse_bool_bit(boot_s)?;
    let seq_raw = seq_s
        .parse::<u64>()
        .map_err(|_| CatalogPolicyError::CorruptLedger("invalid boot_autostart_seq"))?;
    let boot_autostart_seq = if boot_autostart {
        Some(seq_raw.max(1))
    } else {
        None
    };
    let pinned_to_dock = parse_bool_bit(pin_s)?;
    let show_in_launcher_override = match vis_s {
        "auto" => None,
        "show" => Some(true),
        "hide" => Some(false),
        _ => {
            return Err(CatalogPolicyError::CorruptLedger(
                "invalid launcher visibility override",
            ));
        }
    };
    Ok(ParsedOverrideRef {
        app_id,
        origin_kind,
        runtime_override,
        placement_tag: place_tag,
        named_group,
        boot_autostart,
        boot_autostart_seq,
        pinned_to_dock,
        show_in_launcher_override,
    })
}

fn apply_validated_policy_lines(
    groups: &mut BTreeMap<ContainerGroupId, ContainerGroup>,
    header_lines: core::str::Lines<'_>,
    app_id_buf: &mut [u8; MAX_APP_ID_BYTES],
    gid_buf: &mut [u8; MAX_GROUP_ID_BYTES + 8],
    apply_override: &mut impl FnMut(
        &str,
        &mut core::str::Split<'_, char>,
        &mut [u8; MAX_GROUP_ID_BYTES + 8],
    ) -> Result<(), CatalogPolicyError>,
) -> Result<(), CatalogPolicyError> {
    for line in header_lines {
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split(' ');
        match parts.next() {
            Some("GROUP") => {
                let (gid, rt, persist_home, max_concurrent) = parse_group_parts(&mut parts)?;
                if let Some(existing) = groups.get_mut(gid) {
                    existing.runtime = rt;
                    existing.persist_home = persist_home;
                    existing.max_concurrent_apps = max_concurrent;
                } else {
                    let group_id = ContainerGroupId::new(gid)?;
                    groups.insert(
                        group_id.clone(),
                        ContainerGroup::new(group_id, rt, persist_home, max_concurrent)?,
                    );
                }
            }
            Some("OVERRIDE") => {
                let raw_id = parts
                    .next()
                    .ok_or(CatalogPolicyError::CorruptLedger("invalid OVERRIDE arity"))?;
                let app_id = canonical_app_id_stack(raw_id, app_id_buf)?;
                apply_override(app_id, &mut parts, gid_buf)?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn apply_override_line_to_entry(
    entry: &mut CatalogEntry,
    parts: &mut core::str::Split<'_, char>,
    gid_buf: &mut [u8; MAX_GROUP_ID_BYTES + 8],
) -> Result<(), CatalogPolicyError> {
    let _origin_kind = parts.next();
    let rt_s = parts
        .next()
        .ok_or(CatalogPolicyError::CorruptLedger("invalid OVERRIDE arity"))?;
    let runtime_override = if rt_s == "auto" {
        None
    } else {
        Some(
            RuntimeKind::parse(rt_s).ok_or(CatalogPolicyError::CorruptLedger(
                "unknown OVERRIDE runtime",
            ))?,
        )
    };
    let place_tag = parts
        .next()
        .ok_or(CatalogPolicyError::CorruptLedger("invalid OVERRIDE arity"))?;
    let place_arg = parts
        .next()
        .ok_or(CatalogPolicyError::CorruptLedger("invalid OVERRIDE arity"))?;
    let boot_s = parts
        .next()
        .ok_or(CatalogPolicyError::CorruptLedger("invalid OVERRIDE arity"))?;
    let seq_s = parts
        .next()
        .ok_or(CatalogPolicyError::CorruptLedger("invalid OVERRIDE arity"))?;
    let pin_s = parts
        .next()
        .ok_or(CatalogPolicyError::CorruptLedger("invalid OVERRIDE arity"))?;
    let vis_s = parts
        .next()
        .ok_or(CatalogPolicyError::CorruptLedger("invalid OVERRIDE arity"))?;
    let boot_autostart = parse_bool_bit(boot_s)?;
    let seq_raw = seq_s
        .parse::<u64>()
        .map_err(|_| CatalogPolicyError::CorruptLedger("invalid boot_autostart_seq"))?;
    let boot_autostart_seq = boot_autostart.then(|| seq_raw.max(1));
    let pinned_to_dock = parse_bool_bit(pin_s)?;
    let show_in_launcher_override = match vis_s {
        "auto" => None,
        "show" => Some(true),
        "hide" => Some(false),
        _ => {
            return Err(CatalogPolicyError::CorruptLedger(
                "invalid launcher visibility override",
            ));
        }
    };
    entry.policy.runtime_override = runtime_override;
    entry.policy.boot_autostart = boot_autostart;
    entry.policy.boot_autostart_seq = boot_autostart_seq;
    entry.policy.pinned_to_dock = pinned_to_dock;
    entry.policy.show_in_launcher_override = show_in_launcher_override;
    match place_tag {
        "dedicated" => {
            entry.policy.placement = ContainerPlacement::DedicatedIsolated;
        }
        "any_running" => {
            entry.policy.placement = ContainerPlacement::AnyRunningCompatible;
        }
        "ephemeral" => {
            entry.policy.placement = ContainerPlacement::EphemeralDisposable;
        }
        "named_group" => {
            let gid_str = percent_decode_group_id_stack(place_arg, gid_buf)?;
            if let ContainerPlacement::NamedGroup(ref mut existing_gid) = entry.policy.placement {
                existing_gid.0.clear();
                existing_gid.0.push_str(gid_str);
            } else {
                entry.policy.placement =
                    ContainerPlacement::NamedGroup(ContainerGroupId::new(gid_str)?);
            }
        }
        _ => {
            return Err(CatalogPolicyError::CorruptLedger(
                "invalid placement record",
            ));
        }
    }
    Ok(())
}

fn contains_ascii_ignore_case(haystack: &str, query_trimmed: &str) -> bool {
    find_ascii_ci_pos(haystack.as_bytes(), query_trimmed.as_bytes()).is_some()
}

fn trim_string_in_place(s: &mut String) {
    let end = s.trim_end().len();
    s.truncate(end);
    let trimmed_start = s.trim_start().len();
    if trimmed_start < s.len() {
        s.drain(..s.len() - trimmed_start);
    }
}

fn contains_forbidden_text_char(ch: char) -> bool {
    ch.is_control()
        || matches!(
            ch,
            '\u{061C}'
                | '\u{200E}'
                | '\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
                | '\u{FEFF}'
        )
}

fn reject_control_and_bidi(raw: &str, label: &'static str) -> Result<(), CatalogPolicyError> {
    if raw.is_ascii() {
        if raw.bytes().any(|b| b < 0x20 || b == 0x7f) {
            return Err(CatalogPolicyError::UnsafeMetadata(label));
        }
        return Ok(());
    }
    if raw.chars().any(contains_forbidden_text_char) {
        return Err(CatalogPolicyError::UnsafeMetadata(label));
    }
    Ok(())
}

fn sanitize_owned_title(mut s: String) -> Result<String, CatalogPolicyError> {
    reject_control_and_bidi(&s, "control or bidi character in title")?;
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_TITLE_BYTES {
        return Err(CatalogPolicyError::UnsafeMetadata(
            "title empty or exceeds MAX_TITLE_BYTES",
        ));
    }
    trim_string_in_place(&mut s);
    Ok(s)
}

fn sanitize_owned_version(mut s: String) -> Result<String, CatalogPolicyError> {
    reject_control_and_bidi(&s, "control or bidi character in version")?;
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed.len() > 48 {
        return Err(CatalogPolicyError::UnsafeMetadata(
            "version empty or oversized",
        ));
    }
    trim_string_in_place(&mut s);
    Ok(s)
}

fn has_dotdot_segment(raw: &str) -> bool {
    raw.split(['/', '\\']).any(|seg| seg == "..")
}

fn sanitize_owned_exec_or_path(
    mut s: String,
    max_len: usize,
) -> Result<String, CatalogPolicyError> {
    reject_control_and_bidi(&s, "control or bidi character in path/exec")?;
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed.len() > max_len {
        return Err(CatalogPolicyError::UnsafeMetadata(
            "exec/path empty or exceeds limit",
        ));
    }
    if has_dotdot_segment(trimmed) {
        return Err(CatalogPolicyError::UnsafeMetadata(
            "path traversal '..' rejected",
        ));
    }
    if trimmed.contains(';')
        || trimmed.contains('|')
        || trimmed.contains('&')
        || trimmed.contains('`')
        || trimmed.contains("$(")
    {
        return Err(CatalogPolicyError::UnsafeMetadata(
            "shell injection token rejected in exec_spec",
        ));
    }
    trim_string_in_place(&mut s);
    Ok(s)
}

fn validate_arg(raw: &str) -> Result<(), CatalogPolicyError> {
    reject_control_and_bidi(raw, "control or bidi character in arg")?;
    if raw.len() > 256 || has_dotdot_segment(raw) {
        return Err(CatalogPolicyError::UnsafeMetadata(
            "arg oversized or contains path traversal",
        ));
    }
    Ok(())
}

const fn bool_bit(val: bool) -> &'static str {
    if val { "1" } else { "0" }
}

fn parse_bool_bit(raw: &str) -> Result<bool, CatalogPolicyError> {
    match raw {
        "1" => Ok(true),
        "0" => Ok(false),
        _ => Err(CatalogPolicyError::CorruptLedger("expected bit 0 or 1")),
    }
}

fn write_percent_encoded(out: &mut String, raw: &str) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let bytes = raw.as_bytes();
    let mut clean_start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-') {
            continue;
        }
        out.push_str(&raw[clean_start..i]);
        let esc = [b'%', HEX[(b >> 4) as usize], HEX[(b & 0x0f) as usize]];
        if let Ok(seq) = core::str::from_utf8(&esc) {
            out.push_str(seq);
        }
        clean_start = i + 1;
    }
    out.push_str(&raw[clean_start..]);
}

fn percent_decode_group_id_stack<'buf, 'raw: 'buf>(
    raw: &'raw str,
    buf: &'buf mut [u8; MAX_GROUP_ID_BYTES + 8],
) -> Result<&'buf str, CatalogPolicyError> {
    let bytes = raw.as_bytes();
    if !bytes.contains(&b'%') {
        return Ok(raw);
    }
    let mut len = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let byte = if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err(CatalogPolicyError::CorruptLedger(
                    "truncated percent escape",
                ));
            }
            let hi = hex_nibble(bytes[i + 1])?;
            let lo = hex_nibble(bytes[i + 2])?;
            i += 3;
            (hi << 4) | lo
        } else {
            let b = bytes[i];
            i += 1;
            b
        };
        if len >= buf.len() {
            return Err(CatalogPolicyError::InvalidGroupId);
        }
        buf[len] = byte;
        len += 1;
    }
    core::str::from_utf8(&buf[..len])
        .map_err(|_| CatalogPolicyError::CorruptLedger("invalid UTF-8 escape"))
}

fn hex_nibble(b: u8) -> Result<u8, CatalogPolicyError> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(CatalogPolicyError::CorruptLedger("invalid hex escape")),
    }
}
