use alloc::string::String;
use alloc::vec::Vec;

use crate::focus_contract::{HostWindowId, RunId, WindowKind};
use crate::window_protocol_v2::META_FLAG_RESIZABLE;

use super::owner::DesktopOwner;

/// Window decoration mode negotiated between client surface capabilities and OS shell policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecorationMode {
    /// CranOS renders the window title bar, frame borders, and control buttons.
    ServerSide,
    /// Application or compositor surface draws its own client-side decorations (or frameless overlay).
    ClientSide,
}

impl DecorationMode {
    /// Returns the lowercase wire label (`"ssd"` or `"csd"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ServerSide => "ssd",
            Self::ClientSide => "csd",
        }
    }
}

/// Client-expressed decoration preference (for example `zxdg_decoration_manager_v1` or `_MOTIF_WM_HINTS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DecorationPreference {
    /// Client expresses no preference; compositor policy selects mode.
    #[default]
    NoPreference,
    /// Client requests client-side decorations (borderless/custom titlebar).
    PreferClientSide,
    /// Client explicitly requests OS server-side decorations.
    PreferServerSide,
}

impl DecorationPreference {
    /// Returns the lowercase wire label for this preference.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NoPreference => "no_preference",
            Self::PreferClientSide => "prefer_csd",
            Self::PreferServerSide => "prefer_ssd",
        }
    }
}

/// Reason why a client's request for [`DecorationMode::ClientSide`] fell back to server-side chrome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecorationFallbackReason {
    /// Surface protocol did not advertise CSD capability.
    UnsupportedClientDecorations,
    /// Client or shell policy explicitly prefers OS server-side titlebars.
    ServerSidePreferred,
    /// Top-level CSD window did not advertise move/resize or close controls.
    MissingClientControls,
    /// Active security policy requires OS-drawn frames around containerized guest windows.
    PolicyDisallowsGuestCsd,
}

impl DecorationFallbackReason {
    /// Returns the lowercase diagnostic token.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnsupportedClientDecorations => "unsupported_csd",
            Self::ServerSidePreferred => "prefer_ssd",
            Self::MissingClientControls => "missing_client_controls",
            Self::PolicyDisallowsGuestCsd => "policy_disallows_guest_csd",
        }
    }
}

/// Generic protocol capabilities declared by a window without hardcoding application names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecorationCapabilities {
    /// Structural window role (`Normal`, `Dialog`, `Popup`, `Tooltip`).
    pub kind: WindowKind,
    /// `true` when this window originates inside a guest container or VM boundary.
    pub is_guest: bool,
    /// `true` when the client protocol supports rendering client-side decorations.
    pub supports_csd: bool,
    /// Client's negotiated preference.
    pub preference: DecorationPreference,
    /// `true` when requesting an intentionally frameless overlay surface (such as region capture).
    pub wants_frameless_overlay: bool,
    /// `true` when the client exposes interactive titlebar drag-move/resize triggers (`xdg_toplevel.move`/resize).
    pub has_titlebar_move_resize: bool,
    /// `true` when the client exposes a close control or protocol close handler.
    pub has_close_affordance: bool,
    /// `true` while fullscreened.
    pub is_fullscreen: bool,
}

impl DecorationCapabilities {
    /// Builds capability descriptors from Wire ABI v2 surface flags (`has_frame` / `META_FLAG_RESIZABLE`).
    pub const fn from_v2_surface(
        has_frame: bool,
        v2_flags: u32,
        kind: WindowKind,
        is_guest: bool,
        is_fullscreen: bool,
    ) -> Self {
        let resizable = (v2_flags & META_FLAG_RESIZABLE) != 0;
        if has_frame {
            Self {
                kind,
                is_guest,
                supports_csd: true,
                preference: DecorationPreference::PreferClientSide,
                wants_frameless_overlay: false,
                has_titlebar_move_resize: true,
                has_close_affordance: true,
                is_fullscreen,
            }
        } else {
            Self {
                kind,
                is_guest,
                supports_csd: false,
                preference: DecorationPreference::PreferServerSide,
                wants_frameless_overlay: false,
                has_titlebar_move_resize: resizable,
                has_close_affordance: false,
                is_fullscreen,
            }
        }
    }
}

/// OS shell policy governing CSD vs SSD negotiation and immutable safety invariants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecorationPolicy {
    /// Whether containerized guest surfaces may skip OS titlebars when they advertise full CSD controls.
    pub allow_guest_csd: bool,
    /// Default mode when both client preference is `NoPreference` and `supports_csd` is `true`.
    pub default_csd_when_capable: bool,
}

impl Default for DecorationPolicy {
    fn default() -> Self {
        Self {
            allow_guest_csd: true,
            default_csd_when_capable: true,
        }
    }
}

/// Effective decoration layout and OS-enforced safety affordances for a mapped window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NegotiatedDecoration {
    /// Final decoration mode chosen by the OS compositor.
    pub mode: DecorationMode,
    /// Whether CranOS must draw its server-side titlebar and resize frame.
    pub draw_os_titlebar: bool,
    /// OS-enforced container isolation boundary indicator (always `true` for guests, even in CSD).
    pub os_boundary_indicator: bool,
    /// OS-enforced clipboard gate/approval control availability (never suppressed by CSD).
    pub clipboard_control_available: bool,
    /// OS-enforced emergency close / force-quit affordance (always `true`).
    pub emergency_close_affordance: bool,
    /// Whether the OS edge-resize handle remains active for the surface.
    pub host_resize_affordance: bool,
    /// Whether the client may initiate smooth host window moves (`xdg_toplevel.move` / host drag).
    pub host_drag_move_allowed: bool,
    /// Non-empty when a client's CSD request fell back to [`DecorationMode::ServerSide`].
    pub fallback_reason: Option<DecorationFallbackReason>,
}

/// Negotiates [`DecorationMode`] and immutable OS safety affordances from protocol capabilities.
///
/// Container boundary indicators, clipboard gate visibility, and emergency close affordances are
/// enforced unconditionally by CranOS and cannot be disabled by CSD or frameless hints.
pub const fn negotiate_decoration(
    caps: DecorationCapabilities,
    policy: DecorationPolicy,
) -> NegotiatedDecoration {
    let os_boundary_indicator = caps.is_guest;
    let clipboard_control_available = true;
    let emergency_close_affordance = true;

    if matches!(caps.kind, WindowKind::Popup | WindowKind::Tooltip) || caps.is_fullscreen {
        return NegotiatedDecoration {
            mode: DecorationMode::ClientSide,
            draw_os_titlebar: false,
            os_boundary_indicator,
            clipboard_control_available,
            emergency_close_affordance,
            host_resize_affordance: false,
            host_drag_move_allowed: false,
            fallback_reason: None,
        };
    }

    let wants_csd = if caps.wants_frameless_overlay && !caps.is_guest {
        true
    } else {
        match caps.preference {
            DecorationPreference::PreferClientSide => true,
            DecorationPreference::PreferServerSide => false,
            DecorationPreference::NoPreference => {
                caps.supports_csd && policy.default_csd_when_capable
            }
        }
    };

    let (mode, fallback_reason) = if !wants_csd {
        let reason = if !caps.supports_csd {
            Some(DecorationFallbackReason::UnsupportedClientDecorations)
        } else {
            Some(DecorationFallbackReason::ServerSidePreferred)
        };
        (DecorationMode::ServerSide, reason)
    } else if caps.is_guest && !policy.allow_guest_csd {
        (
            DecorationMode::ServerSide,
            Some(DecorationFallbackReason::PolicyDisallowsGuestCsd),
        )
    } else if caps.wants_frameless_overlay && !caps.is_guest {
        (DecorationMode::ClientSide, None)
    } else if !caps.supports_csd {
        (
            DecorationMode::ServerSide,
            Some(DecorationFallbackReason::UnsupportedClientDecorations),
        )
    } else if !caps.has_titlebar_move_resize || !caps.has_close_affordance {
        (
            DecorationMode::ServerSide,
            Some(DecorationFallbackReason::MissingClientControls),
        )
    } else {
        (DecorationMode::ClientSide, None)
    };

    let draw_os_titlebar = matches!(mode, DecorationMode::ServerSide);
    NegotiatedDecoration {
        mode,
        draw_os_titlebar,
        os_boundary_indicator,
        clipboard_control_available,
        emergency_close_affordance,
        host_resize_affordance: true,
        host_drag_move_allowed: caps.has_titlebar_move_resize || draw_os_titlebar,
        fallback_reason,
    }
}

/// Active negotiated decoration entry tracked per mapped desktop window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecorationEntry {
    /// Host compositor window identifier.
    pub window_id: HostWindowId,
    /// Authoritative window owner.
    pub owner: DesktopOwner,
    /// Window title captured for shell diagnostics.
    pub title: String,
    /// Client capability descriptor used for negotiation.
    pub capabilities: DecorationCapabilities,
    /// Resulting negotiated mode and safety invariants.
    pub negotiated: NegotiatedDecoration,
}

/// Tracks live window decoration negotiations with automatic reclamation on window unmap or exit.
#[derive(Clone, Debug, Default)]
pub struct DecorationRegistry {
    policy: DecorationPolicy,
    entries: Vec<DecorationEntry>,
}

impl DecorationRegistry {
    /// Creates an empty decoration registry governed by `policy`.
    pub const fn new(policy: DecorationPolicy) -> Self {
        Self {
            policy,
            entries: Vec::new(),
        }
    }

    /// Returns the active OS decoration policy.
    pub const fn policy(&self) -> DecorationPolicy {
        self.policy
    }

    /// Replaces the OS decoration policy and re-evaluates every live window.
    pub fn set_policy(&mut self, policy: DecorationPolicy) {
        if self.policy == policy {
            return;
        }
        self.policy = policy;
        for entry in &mut self.entries {
            entry.negotiated = negotiate_decoration(entry.capabilities, self.policy);
        }
    }

    /// All currently tracked window decoration entries.
    pub fn entries(&self) -> &[DecorationEntry] {
        &self.entries
    }

    /// Collects borrowed decoration entries owned by `owner` into `out` with zero heap
    /// allocations when `out` has sufficient capacity.
    pub fn entries_for_owner_into<'a>(
        &'a self,
        owner: &DesktopOwner,
        out: &mut Vec<&'a DecorationEntry>,
    ) {
        out.clear();
        for entry in &self.entries {
            if &entry.owner == owner {
                out.push(entry);
            }
        }
    }

    /// Looks up the negotiated decoration state for `window_id`.
    pub fn get(&self, window_id: HostWindowId) -> Option<&DecorationEntry> {
        self.entries.iter().find(|e| e.window_id == window_id)
    }

    /// Registers or updates decoration state for `window_id` from borrowed references, reusing
    /// existing `owner` and `title` heap buffers with zero allocations when updating an already
    /// registered window.
    pub fn negotiate_window_borrowed(
        &mut self,
        window_id: HostWindowId,
        owner: &DesktopOwner,
        title: &str,
        capabilities: DecorationCapabilities,
    ) -> Result<NegotiatedDecoration, &'static str> {
        if window_id.0 == 0 {
            return Err("window_id must be non-zero");
        }
        if let Some(existing) = self.entries.iter_mut().find(|e| e.window_id == window_id) {
            if &existing.owner != owner {
                owner.validate()?;
                existing.owner.assign_from(owner);
            }
            if existing.title != title {
                existing.title.clear();
                existing.title.push_str(title);
            }
            let negotiated = if existing.capabilities == capabilities {
                existing.negotiated
            } else {
                let n = negotiate_decoration(capabilities, self.policy);
                existing.capabilities = capabilities;
                existing.negotiated = n;
                n
            };
            Ok(negotiated)
        } else {
            owner.validate()?;
            let negotiated = negotiate_decoration(capabilities, self.policy);
            self.entries.push(DecorationEntry {
                window_id,
                owner: owner.clone(),
                title: String::from(title),
                capabilities,
                negotiated,
            });
            Ok(negotiated)
        }
    }

    /// Registers or updates decoration state for `window_id` and returns the negotiated contract.
    pub fn negotiate_window(
        &mut self,
        window_id: HostWindowId,
        owner: DesktopOwner,
        title: impl Into<String>,
        capabilities: DecorationCapabilities,
    ) -> Result<NegotiatedDecoration, &'static str> {
        if window_id.0 == 0 {
            return Err("window_id must be non-zero");
        }
        owner.validate()?;
        let negotiated = negotiate_decoration(capabilities, self.policy);
        let title = title.into();
        if let Some(existing) = self.entries.iter_mut().find(|e| e.window_id == window_id) {
            existing.owner = owner;
            existing.title = title;
            existing.capabilities = capabilities;
            existing.negotiated = negotiated;
        } else {
            self.entries.push(DecorationEntry {
                window_id,
                owner,
                title,
                capabilities,
                negotiated,
            });
        }
        Ok(negotiated)
    }

    /// Removes the decoration entry for an unmapped window.
    pub fn unmap_window(&mut self, window_id: HostWindowId) -> bool {
        let before = self.entries.len();
        self.entries.retain(|e| e.window_id != window_id);
        self.entries.len() != before
    }

    /// Reclaims all decoration entries belonging to `owner`. Returns removed count.
    pub fn reclaim_owner(&mut self, owner: &DesktopOwner) -> usize {
        let before = self.entries.len();
        self.entries.retain(|e| &e.owner != owner);
        before - self.entries.len()
    }

    /// Reclaims all decoration entries belonging to native run `run_id`.
    pub fn reclaim_run(&mut self, run_id: RunId) -> usize {
        let before = self.entries.len();
        self.entries.retain(|e| !e.owner.matches_run(run_id));
        before - self.entries.len()
    }

    /// Reclaims all decoration entries belonging to guest session `binding_id`.
    pub fn reclaim_guest_session(&mut self, binding_id: u64) -> usize {
        let before = self.entries.len();
        self.entries
            .retain(|e| !e.owner.matches_guest_binding(binding_id));
        before - self.entries.len()
    }
}
