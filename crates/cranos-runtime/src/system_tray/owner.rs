use alloc::string::String;

use crate::focus_contract::RunId;
use crate::openai_sse::push_u64_dec;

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

    /// Appends the unique per-instance identity key to `out` with zero heap allocations.
    pub fn write_owner_key(&self, out: &mut String) {
        match self {
            Self::NativeRun { run_id, app_id } => {
                out.push_str("native:");
                push_u64_dec(out, run_id.0);
                out.push(':');
                out.push_str(app_id);
            }
            Self::GuestSession {
                binding_id,
                launch_id,
                container_key,
                app_id,
            } => {
                out.push_str("guest:");
                push_u64_dec(out, *binding_id);
                out.push(':');
                push_u64_dec(out, u64::from(*launch_id));
                out.push(':');
                out.push_str(container_key);
                out.push(':');
                out.push_str(app_id);
            }
            Self::HostService { service_id } => {
                out.push_str("service:");
                out.push_str(service_id);
            }
        }
    }

    /// Appends the persistent cross-restart identity key to `out` with zero heap allocations.
    pub fn write_stable_key(&self, out: &mut String) {
        match self {
            Self::NativeRun { app_id, .. } => {
                out.push_str("native:");
                out.push_str(app_id);
            }
            Self::GuestSession {
                container_key,
                app_id,
                ..
            } => {
                out.push_str("guest:");
                out.push_str(container_key);
                out.push(':');
                out.push_str(app_id);
            }
            Self::HostService { service_id } => {
                out.push_str("service:");
                out.push_str(service_id);
            }
        }
    }

    /// Returns `true` when `owner_key` equals `self.owner_key()` with zero heap allocations.
    pub fn matches_owner_key(&self, owner_key: &str) -> bool {
        match self {
            Self::NativeRun { run_id, app_id } => {
                let Some(rest) = owner_key.strip_prefix("native:") else {
                    return false;
                };
                let mut buf = [0u8; 20];
                let num = format_u64_stack(run_id.0, &mut buf);
                rest.strip_prefix(num).and_then(|r| r.strip_prefix(':')) == Some(app_id.as_str())
            }
            Self::GuestSession {
                binding_id,
                launch_id,
                container_key,
                app_id,
            } => {
                let Some(rest) = owner_key.strip_prefix("guest:") else {
                    return false;
                };
                let mut buf1 = [0u8; 20];
                let mut buf2 = [0u8; 20];
                let b_str = format_u64_stack(*binding_id, &mut buf1);
                let l_str = format_u64_stack(u64::from(*launch_id), &mut buf2);
                rest.strip_prefix(b_str)
                    .and_then(|r| r.strip_prefix(':'))
                    .and_then(|r| r.strip_prefix(l_str))
                    .and_then(|r| r.strip_prefix(':'))
                    .and_then(|r| r.strip_prefix(container_key.as_str()))
                    .and_then(|r| r.strip_prefix(':'))
                    == Some(app_id.as_str())
            }
            Self::HostService { service_id } => {
                owner_key.strip_prefix("service:") == Some(service_id.as_str())
            }
        }
    }

    /// Returns `true` when `stable` equals `self.stable_key()` with zero heap allocations.
    pub fn matches_stable_key(&self, stable: &str) -> bool {
        match self {
            Self::NativeRun { app_id, .. } => {
                stable.strip_prefix("native:") == Some(app_id.as_str())
            }
            Self::GuestSession {
                container_key,
                app_id,
                ..
            } => {
                stable
                    .strip_prefix("guest:")
                    .and_then(|r| r.strip_prefix(container_key.as_str()))
                    .and_then(|r| r.strip_prefix(':'))
                    == Some(app_id.as_str())
            }
            Self::HostService { service_id } => {
                stable.strip_prefix("service:") == Some(service_id.as_str())
            }
        }
    }

    pub(crate) fn assign_from(&mut self, src: &Self) {
        match (self, src) {
            (
                Self::NativeRun {
                    run_id: dst_run,
                    app_id: dst_app,
                },
                Self::NativeRun { run_id, app_id },
            ) => {
                *dst_run = *run_id;
                dst_app.clear();
                dst_app.push_str(app_id);
            }
            (
                Self::GuestSession {
                    binding_id: dst_b,
                    launch_id: dst_l,
                    container_key: dst_ck,
                    app_id: dst_app,
                },
                Self::GuestSession {
                    binding_id,
                    launch_id,
                    container_key,
                    app_id,
                },
            ) => {
                *dst_b = *binding_id;
                *dst_l = *launch_id;
                dst_ck.clear();
                dst_ck.push_str(container_key);
                dst_app.clear();
                dst_app.push_str(app_id);
            }
            (Self::HostService { service_id: dst_s }, Self::HostService { service_id }) => {
                dst_s.clear();
                dst_s.push_str(service_id);
            }
            (dst, other) => *dst = other.clone(),
        }
    }

    /// Returns a unique per-instance identity key for diagnostics and conflict reporting.
    pub fn owner_key(&self) -> String {
        let cap = match self {
            Self::NativeRun { app_id, .. } => 28 + app_id.len(),
            Self::GuestSession {
                container_key,
                app_id,
                ..
            } => 40 + container_key.len() + app_id.len(),
            Self::HostService { service_id } => 8 + service_id.len(),
        };
        let mut out = String::with_capacity(cap);
        self.write_owner_key(&mut out);
        out
    }

    /// Returns the persistent cross-restart identity key for user hotkey override storage.
    pub fn stable_key(&self) -> String {
        let cap = match self {
            Self::NativeRun { app_id, .. } => 7 + app_id.len(),
            Self::GuestSession {
                container_key,
                app_id,
                ..
            } => 7 + container_key.len() + app_id.len(),
            Self::HostService { service_id } => 8 + service_id.len(),
        };
        let mut out = String::with_capacity(cap);
        self.write_stable_key(&mut out);
        out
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

#[inline]
fn format_u64_stack(mut val: u64, buf: &mut [u8; 20]) -> &str {
    if val == 0 {
        buf[19] = b'0';
        return core::str::from_utf8(&buf[19..]).unwrap_or("0");
    }
    let mut i = buf.len();
    while val > 0 {
        i -= 1;
        buf[i] = b'0' + (val % 10) as u8;
        val /= 10;
    }
    core::str::from_utf8(&buf[i..]).unwrap_or("")
}
