use alloc::format;
use alloc::string::String;

use crate::focus_contract::RunId;

pub(crate) fn valid_ident(raw: &str, max_bytes: usize) -> bool {
    !raw.is_empty()
        && raw.len() <= max_bytes
        && raw
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':' | b'/'))
}

pub(crate) fn valid_display_text(raw: &str, max_bytes: usize) -> bool {
    !raw.is_empty() && raw.len() <= max_bytes && !raw.chars().any(char::is_control)
}

pub(crate) fn valid_optional_text(raw: &str, max_bytes: usize) -> bool {
    raw.len() <= max_bytes && !raw.chars().any(char::is_control)
}

/// Generic, app-agnostic runtime owner for desktop tray items, dynamic global
/// hotkeys, and window decoration negotiation.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DesktopOwner {
    /// A native Cranpose application process or window run identified by [`RunId`].
    NativeRun {
        /// Monotonic shell activation run identifier.
        run_id: RunId,
        /// Registered application identifier (`[A-Za-z0-9._:/-]`).
        app_id: String,
    },
    /// A containerized guest program inside a sandbox session.
    GuestSession {
        /// Host surface channel binding identifier.
        binding_id: u64,
        /// Per-program launch identifier within the session.
        launch_id: u32,
        /// Isolation container key owning this process.
        container_key: String,
        /// Program or desktop entry identifier.
        app_id: String,
    },
    /// An OS-hosted background service owning a tray status item or shortcut.
    HostService {
        /// Unique service identifier.
        service_id: String,
    },
}

impl DesktopOwner {
    /// Validates owner identifiers and bounds before registering desktop resources.
    pub fn validate(&self) -> Result<(), &'static str> {
        match self {
            Self::NativeRun { run_id, app_id } => {
                if run_id.0 == 0 {
                    return Err("native run_id must be non-zero");
                }
                if !valid_ident(app_id, 64) {
                    return Err("invalid native app_id");
                }
            }
            Self::GuestSession {
                binding_id,
                launch_id,
                container_key,
                app_id,
            } => {
                if *binding_id == 0 || *launch_id == 0 {
                    return Err("guest binding_id and launch_id must be non-zero");
                }
                if !valid_ident(container_key, 64) || !valid_ident(app_id, 64) {
                    return Err("invalid guest container_key or app_id");
                }
            }
            Self::HostService { service_id } => {
                if !valid_ident(service_id, 64) {
                    return Err("invalid host service_id");
                }
            }
        }
        Ok(())
    }

    /// Returns a unique per-instance identity key for diagnostics and conflict reporting.
    pub fn owner_key(&self) -> String {
        match self {
            Self::NativeRun { run_id, app_id } => format!("native:{}:{app_id}", run_id.0),
            Self::GuestSession {
                binding_id,
                launch_id,
                container_key,
                app_id,
            } => format!("guest:{binding_id}:{launch_id}:{container_key}:{app_id}"),
            Self::HostService { service_id } => format!("service:{service_id}"),
        }
    }

    /// Returns the persistent cross-restart identity key for user hotkey override storage.
    pub fn stable_key(&self) -> String {
        match self {
            Self::NativeRun { app_id, .. } => format!("native:{app_id}"),
            Self::GuestSession {
                container_key,
                app_id,
                ..
            } => format!("guest:{container_key}:{app_id}"),
            Self::HostService { service_id } => format!("service:{service_id}"),
        }
    }

    /// Returns the non-empty identifier string representing the app or service.
    pub fn app_id(&self) -> &str {
        match self {
            Self::NativeRun { app_id, .. } | Self::GuestSession { app_id, .. } => app_id,
            Self::HostService { service_id } => service_id,
        }
    }

    /// Returns `true` when this owner runs inside a guest container or VM boundary.
    pub const fn is_guest(&self) -> bool {
        matches!(self, Self::GuestSession { .. })
    }

    /// Returns the associated native [`RunId`] when this owner is a [`Self::NativeRun`].
    pub const fn run_id(&self) -> Option<RunId> {
        match self {
            Self::NativeRun { run_id, .. } => Some(*run_id),
            Self::GuestSession { .. } | Self::HostService { .. } => None,
        }
    }

    /// Returns `true` if this owner belongs to native run `run_id`.
    pub const fn matches_run(&self, run_id: RunId) -> bool {
        matches!(self, Self::NativeRun { run_id: r, .. } if r.0 == run_id.0)
    }

    /// Returns `true` if this owner belongs to guest session `binding_id`.
    pub const fn matches_guest_binding(&self, binding_id: u64) -> bool {
        matches!(self, Self::GuestSession { binding_id: b, .. } if *b == binding_id)
    }
}
