//! Unified shell focus snapshot, menu revision validation, key-down recipient
//! tracking, explicit modal blocking scope, pointer button mapping, and tray/notification
//! run lifecycle shared across native Cranpose and guest window providers.

use alloc::string::String;
use alloc::vec::Vec;

use crate::notices::push_u64_dec;

/// Shell-allocated opaque identifier for any managed desktop window (native or guest).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct HostWindowId(pub u64);

/// Shell-allocated identifier for a running application activation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RunId(pub u64);

/// Identifier for a mounted native `MenuBar` owner (e.g., Cranpose `HostMenuBar::owner`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MenuOwnerId(pub u64);

/// Identifier for an actionable notification bound to a specific run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NotificationId(pub u64);

/// Window role used for Dock grouping, popups, and z-order placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowKind {
    Normal,
    Dialog,
    Popup,
    Tooltip,
}

/// Explicit modal blocking scope. Having a parent alone does not make a window modal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModalScope {
    None,
    /// Blocks only the specified parent window (sibling documents remain usable).
    Window(HostWindowId),
    /// Blocks all windows belonging to the specified run (other apps remain usable).
    Run(RunId),
}

/// Capabilities explicitly declared by an application provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct AppCapabilities {
    pub can_new_window: bool,
    pub can_reactivate: bool,
}

/// Metadata for a running application activation managed by the shell.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManagedRun {
    pub id: RunId,
    pub app_id: String,
    pub label: String,
    pub profile_rev: u64,
    pub has_tray: bool,
    pub capabilities: AppCapabilities,
}

/// Metadata for a mapped desktop window owned by a provider.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManagedWindow {
    pub id: HostWindowId,
    pub run_id: RunId,
    pub app_id: String,
    pub label: String,
    pub workspace: u8,
    pub kind: WindowKind,
    pub modal_scope: ModalScope,
    pub is_guest: bool,
    pub csd: bool,
    pub menu_owner: Option<MenuOwnerId>,
}

/// Immutable focus and menu snapshot computed once at the start of an input dispatch.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FocusSnapshot {
    pub focused_window: Option<HostWindowId>,
    /// Redirects to an active blocking modal if `focused_window` is covered by one.
    pub effective_target: Option<HostWindowId>,
    pub owning_run: Option<RunId>,
    pub owning_app: Option<String>,
    pub focused_label: Option<String>,
    pub is_guest: bool,
    pub menu_owner: Option<MenuOwnerId>,
    pub focus_gen: u64,
    pub menu_rev: u64,
    pub has_host_popover: bool,
    pub capabilities: AppCapabilities,
}

/// Token stamped when a Global Bar menu popover opens and checked before execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MenuClickToken {
    pub owner: MenuOwnerId,
    pub focus_gen: u64,
    pub menu_rev: u64,
}

/// Result of activating an app via Dock, Launcher, or hotkey.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivationTarget {
    /// Raise and focus an existing mapped window (possibly switching workspace).
    RaiseWindow {
        window_id: HostWindowId,
        workspace: u8,
        run_id: RunId,
    },
    /// Reactivate a live windowless run (e.g. a tray-resident app).
    ReactivateRun(RunId),
    /// Start a fresh launch for the app.
    LaunchFresh,
}

/// Actionable notification bound to a specific [`RunId`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NotificationBinding {
    pub id: NotificationId,
    pub run_id: RunId,
    pub app_id: String,
}

/// Outcome of clicking a run-bound notification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotificationClickResult {
    /// Target run is still live; focus or reactivate this exact run.
    ActivateRun {
        run_id: RunId,
        window_id: Option<HostWindowId>,
    },
    /// Target run already exited; notification action expired cleanly.
    Expired,
}

/// Shell focus, modal-redirection, menu-owner, and tray-run coordinator.
#[derive(Clone, Debug, Default)]
pub struct ShellFocusState {
    next_window_id: u64,
    next_run_id: u64,
    focus_gen: u64,
    active_workspace: u8,
    has_host_popover: bool,
    runs: Vec<ManagedRun>,
    windows: Vec<ManagedWindow>,
    // Back-to-front z-order of mapped windows across workspaces.
    z_order: Vec<HostWindowId>,
    // Explicit app-level menu bar owners for windowless `HostMenuBar` registrations.
    windowless_menu_owners: Vec<(String, MenuOwnerId)>,
    notifications: Vec<NotificationBinding>,
    modal_count: u32,
}

impl ShellFocusState {
    pub const fn new() -> Self {
        Self {
            next_window_id: 1,
            next_run_id: 1,
            focus_gen: 1,
            active_workspace: 0,
            has_host_popover: false,
            runs: Vec::new(),
            windows: Vec::new(),
            z_order: Vec::new(),
            windowless_menu_owners: Vec::new(),
            notifications: Vec::new(),
            modal_count: 0,
        }
    }

    pub fn focus_gen(&self) -> u64 {
        self.focus_gen
    }

    pub fn active_workspace(&self) -> u8 {
        self.active_workspace
    }

    pub fn bump_focus_gen(&mut self) -> u64 {
        self.focus_gen = self.focus_gen.wrapping_add(1).max(1);
        self.focus_gen
    }

    pub fn set_host_popover(&mut self, open: bool) {
        if self.has_host_popover != open {
            self.has_host_popover = open;
            self.bump_focus_gen();
        }
    }

    pub fn set_active_workspace(&mut self, ws: u8) {
        if self.active_workspace != ws {
            self.active_workspace = ws;
            self.bump_focus_gen();
        }
    }

    pub fn register_windowless_menu_owner(
        &mut self,
        app_id: impl Into<String>,
        owner: MenuOwnerId,
    ) {
        let app_id = app_id.into();
        if let Some(entry) = self
            .windowless_menu_owners
            .iter_mut()
            .find(|(a, _)| a == &app_id)
        {
            entry.1 = owner;
        } else {
            self.windowless_menu_owners.push((app_id, owner));
        }
    }

    pub fn start_run(
        &mut self,
        app_id: impl Into<String>,
        label: impl Into<String>,
        profile_rev: u64,
        has_tray: bool,
        capabilities: AppCapabilities,
    ) -> RunId {
        let id = RunId(self.next_run_id);
        self.next_run_id = self.next_run_id.wrapping_add(1).max(1);
        self.runs.push(ManagedRun {
            id,
            app_id: app_id.into(),
            label: label.into(),
            profile_rev,
            has_tray,
            capabilities,
        });
        id
    }

    pub fn run(&self, run_id: RunId) -> Option<&ManagedRun> {
        self.runs.iter().find(|r| r.id == run_id)
    }

    pub fn window(&self, win_id: HostWindowId) -> Option<&ManagedWindow> {
        self.windows.iter().find(|w| w.id == win_id)
    }

    /// Maps a new window on explicit provider `MAP`, allocating an opaque [`HostWindowId`].
    #[allow(clippy::too_many_arguments)]
    pub fn map_window(
        &mut self,
        run_id: RunId,
        workspace: u8,
        kind: WindowKind,
        modal_scope: ModalScope,
        is_guest: bool,
        csd: bool,
        menu_owner: Option<MenuOwnerId>,
    ) -> Option<HostWindowId> {
        let run = self.runs.iter().find(|r| r.id == run_id)?;
        let id = HostWindowId(self.next_window_id);
        self.next_window_id = self.next_window_id.wrapping_add(1).max(1);
        let win = ManagedWindow {
            id,
            run_id,
            app_id: run.app_id.clone(),
            label: run.label.clone(),
            workspace,
            kind,
            modal_scope,
            is_guest,
            csd,
            menu_owner,
        };
        if !matches!(modal_scope, ModalScope::None) {
            self.modal_count = self.modal_count.saturating_add(1);
        }
        self.windows.push(win);
        self.z_order.push(id);
        if kind != WindowKind::Tooltip {
            self.bump_focus_gen();
        }
        Some(id)
    }

    /// Unmaps a window (the sole authoritative removal path). Keeps tray runs alive.
    pub fn unmap_window(&mut self, win_id: HostWindowId) -> bool {
        let before = self.windows.len();
        let mut removed_modals = 0u32;
        self.windows.retain(|w| {
            if w.id == win_id {
                if !matches!(w.modal_scope, ModalScope::None) {
                    removed_modals = removed_modals.saturating_add(1);
                }
                false
            } else {
                true
            }
        });
        self.modal_count = self.modal_count.saturating_sub(removed_modals);
        self.z_order.retain(|&id| id != win_id);
        if self.windows.len() != before {
            self.bump_focus_gen();
            true
        } else {
            false
        }
    }

    /// Ends a run, unmapping any remaining windows and expiring run-bound notifications, writing
    /// removed window identifiers into caller-owned `removed_out` with zero extra allocations.
    pub fn exit_run_into(&mut self, run_id: RunId, removed_out: &mut Vec<HostWindowId>) {
        removed_out.clear();
        let mut removed_modals = 0u32;
        for w in &self.windows {
            if w.run_id == run_id {
                removed_out.push(w.id);
                if !matches!(w.modal_scope, ModalScope::None) {
                    removed_modals = removed_modals.saturating_add(1);
                }
            }
        }
        self.modal_count = self.modal_count.saturating_sub(removed_modals);
        self.windows.retain(|w| w.run_id != run_id);
        self.z_order.retain(|id| !removed_out.contains(id));
        self.runs.retain(|r| r.id != run_id);
        self.notifications.retain(|n| n.run_id != run_id);
        if !removed_out.is_empty() {
            self.bump_focus_gen();
        }
    }

    /// Ends a run, unmapping any remaining windows and expiring run-bound notifications.
    pub fn exit_run(&mut self, run_id: RunId) -> Vec<HostWindowId> {
        let mut removed = Vec::new();
        self.exit_run_into(run_id, &mut removed);
        removed
    }

    /// Raises and focuses `win_id` (or its blocking modal if covered). Returns the effective target.
    pub fn focus_window(&mut self, win_id: HostWindowId) -> Option<HostWindowId> {
        let ws = self.window(win_id)?.workspace;
        let target = self.blocking_modal_for(win_id).unwrap_or(win_id);
        self.active_workspace = ws;
        self.z_order.retain(|&id| id != target);
        self.z_order.push(target);
        self.bump_focus_gen();
        Some(target)
    }

    /// Returns the topmost modal dialog blocking `win_id`, if any.
    pub fn blocking_modal_for(&self, win_id: HostWindowId) -> Option<HostWindowId> {
        if self.modal_count == 0 {
            return None;
        }
        let target_run = self.window(win_id)?.run_id;
        for &cand_id in self.z_order.iter().rev() {
            if cand_id == win_id {
                continue;
            }
            let Some(cand) = self.window(cand_id) else {
                continue;
            };
            let blocks = match cand.modal_scope {
                ModalScope::None => false,
                ModalScope::Window(parent) => parent == win_id,
                ModalScope::Run(run) => run == target_run,
            };
            if blocks {
                return Some(cand_id);
            }
        }
        None
    }

    /// Returns `true` if `win_id` is currently blocked by an active modal dialog.
    pub fn is_modal_blocked(&self, win_id: HostWindowId) -> bool {
        self.blocking_modal_for(win_id).is_some()
    }

    /// Writes Dock-eligible window identifiers for `app_id` into caller-owned `out` with
    /// zero steady-state allocations.
    pub fn dock_windows_for_app_into(&self, app_id: &str, out: &mut Vec<HostWindowId>) {
        out.clear();
        for &id in &self.z_order {
            if self.window(id).is_some_and(|w| {
                w.app_id == app_id && !matches!(w.kind, WindowKind::Popup | WindowKind::Tooltip)
            }) {
                out.push(id);
            }
        }
    }

    /// Returns the Dock-eligible windows (never popups or tooltips).
    pub fn dock_windows_for_app(&self, app_id: &str) -> Vec<HostWindowId> {
        let mut out = Vec::new();
        self.dock_windows_for_app_into(app_id, &mut out);
        out
    }

    /// Resolves ordinary Dock / Launcher activation for `app_id` across all workspaces.
    pub fn resolve_activation(&self, app_id: &str) -> ActivationTarget {
        for &id in self.z_order.iter().rev() {
            if let Some(w) = self.window(id)
                && w.app_id == app_id
                && !matches!(w.kind, WindowKind::Popup | WindowKind::Tooltip)
            {
                let eff = self.blocking_modal_for(id).unwrap_or(id);
                let eff_w = self.window(eff).unwrap_or(w);
                return ActivationTarget::RaiseWindow {
                    window_id: eff,
                    workspace: eff_w.workspace,
                    run_id: eff_w.run_id,
                };
            }
        }
        if let Some(run) = self
            .runs
            .iter()
            .rev()
            .find(|r| r.app_id == app_id && r.has_tray && r.capabilities.can_reactivate)
        {
            return ActivationTarget::ReactivateRun(run.id);
        }
        ActivationTarget::LaunchFresh
    }

    pub fn bind_notification(&mut self, id: NotificationId, run_id: RunId) -> bool {
        let Some(run) = self.runs.iter().find(|r| r.id == run_id) else {
            return false;
        };
        if let Some(existing) = self.notifications.iter_mut().find(|n| n.id == id) {
            existing.run_id = run_id;
            existing.app_id.clone_from(&run.app_id);
        } else {
            self.notifications.push(NotificationBinding {
                id,
                run_id,
                app_id: run.app_id.clone(),
            });
        }
        true
    }

    pub fn click_notification(&mut self, id: NotificationId) -> NotificationClickResult {
        let Some(run_id) = self
            .notifications
            .iter()
            .find(|n| n.id == id)
            .map(|n| n.run_id)
        else {
            return NotificationClickResult::Expired;
        };
        if self.run(run_id).is_none() {
            self.notifications.retain(|n| n.id != id);
            return NotificationClickResult::Expired;
        }
        let mru_win = self.z_order.iter().rev().copied().find(|&wid| {
            self.window(wid).is_some_and(|w| {
                w.run_id == run_id && !matches!(w.kind, WindowKind::Popup | WindowKind::Tooltip)
            })
        });
        let focused = mru_win.and_then(|wid| self.focus_window(wid));
        NotificationClickResult::ActivateRun {
            run_id,
            window_id: focused,
        }
    }

    fn resolve_focus_meta(
        &self,
    ) -> (
        Option<HostWindowId>,
        Option<HostWindowId>,
        Option<&ManagedWindow>,
        Option<MenuOwnerId>,
    ) {
        let focused_pair = self.z_order.iter().rev().find_map(|&id| {
            self.window(id)
                .filter(|w| w.workspace == self.active_workspace && w.kind != WindowKind::Tooltip)
                .map(|w| (id, w))
        });
        let Some((focused_id, focused_win)) = focused_pair else {
            return (None, None, None, None);
        };
        let (effective_id, eff_win) = match self.blocking_modal_for(focused_id) {
            Some(modal_id) => (modal_id, self.window(modal_id)),
            None => (focused_id, Some(focused_win)),
        };
        let menu_owner = eff_win.and_then(|w| {
            if w.is_guest {
                None
            } else {
                w.menu_owner.or_else(|| {
                    self.windowless_menu_owners
                        .iter()
                        .find(|(a, _)| a == &w.app_id)
                        .map(|(_, owner)| *owner)
                })
            }
        });
        (Some(focused_id), Some(effective_id), eff_win, menu_owner)
    }

    /// Updates `out` in place with the current [`FocusSnapshot`], reusing `owning_app` and
    /// `focused_label` `String` capacities for zero steady-state allocations.
    pub fn snapshot_into(&self, menu_rev: u64, out: &mut FocusSnapshot) {
        let (focused, effective, eff_win, menu_owner) = self.resolve_focus_meta();
        let owning_run = eff_win.map(|w| w.run_id);
        let run_meta = owning_run.and_then(|rid| self.run(rid));
        out.focused_window = focused;
        out.effective_target = effective;
        out.owning_run = owning_run;
        reuse_opt_string(&mut out.owning_app, eff_win.map(|w| w.app_id.as_str()));
        reuse_opt_string(&mut out.focused_label, eff_win.map(|w| w.label.as_str()));
        out.is_guest = eff_win.is_some_and(|w| w.is_guest);
        out.menu_owner = menu_owner;
        out.focus_gen = self.focus_gen;
        out.menu_rev = menu_rev;
        out.has_host_popover = self.has_host_popover;
        out.capabilities = run_meta.map(|r| r.capabilities).unwrap_or_default();
    }

    /// Computes the immutable [`FocusSnapshot`] for the current input dispatch.
    pub fn snapshot(&self, menu_rev: u64) -> FocusSnapshot {
        let (focused, effective, eff_win, menu_owner) = self.resolve_focus_meta();
        let owning_run = eff_win.map(|w| w.run_id);
        let run_meta = owning_run.and_then(|rid| self.run(rid));
        FocusSnapshot {
            focused_window: focused,
            effective_target: effective,
            owning_run,
            owning_app: eff_win.map(|w| w.app_id.clone()),
            focused_label: eff_win.map(|w| w.label.clone()),
            is_guest: eff_win.is_some_and(|w| w.is_guest),
            menu_owner,
            focus_gen: self.focus_gen,
            menu_rev,
            has_host_popover: self.has_host_popover,
            capabilities: run_meta.map(|r| r.capabilities).unwrap_or_default(),
        }
    }

    /// Validates a delayed Global Bar menu click against the active owner, shell `focus_gen`,
    /// and Cranpose `menu_rev`. Rejects `A -> B -> A` stale clicks even if `menu_rev` stayed equal.
    pub fn validate_menu_click(&self, token: MenuClickToken, current_menu_rev: u64) -> bool {
        let (_, _, _, menu_owner) = self.resolve_focus_meta();
        menu_owner == Some(token.owner)
            && self.focus_gen == token.focus_gen
            && current_menu_rev == token.menu_rev
    }
}

fn reuse_opt_string(dst: &mut Option<String>, src: Option<&str>) {
    match (dst, src) {
        (Some(buf), Some(s)) => {
            buf.clear();
            buf.push_str(s);
        }
        (slot, Some(s)) => *slot = Some(String::from(s)),
        (slot, None) => *slot = None,
    }
}

/// Recipient recorded when a physical key transitions to pressed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyRecipient {
    HostIntercepted { one_shot: bool },
    NativeWindow(HostWindowId),
    GuestWindow(HostWindowId),
}

/// Action to take for an incoming physical `KeyDown`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyDownDecision {
    InvokeHostGlobal,
    InvokeFocusedMenuBar(HostWindowId),
    DeliverToNative(HostWindowId),
    DeliverToGuest(HostWindowId),
    Swallow,
}

/// Action to take for an incoming physical `KeyUp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyUpDecision {
    DeliverToNative(HostWindowId),
    DeliverToGuest(HostWindowId),
    Swallow,
}

/// Parameters describing a physical `KeyDown` evaluated against the current [`FocusSnapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyDownInput {
    pub key_code: u32,
    pub is_repeat: bool,
    pub matches_host_global: bool,
    pub one_shot_global: bool,
    pub intercept_in_guest: bool,
    pub matches_focused_menu_shortcut: bool,
}

/// Tracks the exact recipient of each held physical key so intercepted releases are
/// consumed, one-shot global repeats are suppressed, and blur releases keys only to
/// their original target.
#[derive(Clone, Debug, Default)]
pub struct KeyRecipientTracker {
    held: Vec<(u32, KeyRecipient)>,
}

impl KeyRecipientTracker {
    pub const fn new() -> Self {
        Self { held: Vec::new() }
    }

    /// Returns `true` when `key_code` is currently held by any tracked recipient.
    pub fn is_held(&self, key_code: u32) -> bool {
        self.held.iter().any(|(k, _)| *k == key_code)
    }

    /// Resolves a key-down against `snap`, host global-shortcut policy, and focused `MenuBar`.
    pub fn on_key_down(&mut self, input: KeyDownInput, snap: &FocusSnapshot) -> KeyDownDecision {
        if input.is_repeat
            && let Some((_, existing)) = self
                .held
                .iter()
                .find(|(k, _)| *k == input.key_code)
                .copied()
        {
            return match existing {
                KeyRecipient::HostIntercepted { one_shot: true } => KeyDownDecision::Swallow,
                KeyRecipient::HostIntercepted { one_shot: false } => {
                    KeyDownDecision::InvokeHostGlobal
                }
                KeyRecipient::NativeWindow(id) => KeyDownDecision::DeliverToNative(id),
                KeyRecipient::GuestWindow(id) => KeyDownDecision::DeliverToGuest(id),
            };
        }

        let guest_active = snap.is_guest && !snap.has_host_popover;
        if input.matches_host_global && (!guest_active || input.intercept_in_guest) {
            self.record(
                input.key_code,
                KeyRecipient::HostIntercepted {
                    one_shot: input.one_shot_global,
                },
            );
            return KeyDownDecision::InvokeHostGlobal;
        }

        let Some(target) = snap.effective_target else {
            return KeyDownDecision::Swallow;
        };

        if !snap.is_guest && input.matches_focused_menu_shortcut && snap.menu_owner.is_some() {
            self.record(input.key_code, KeyRecipient::NativeWindow(target));
            return KeyDownDecision::InvokeFocusedMenuBar(target);
        }

        if snap.is_guest {
            self.record(input.key_code, KeyRecipient::GuestWindow(target));
            KeyDownDecision::DeliverToGuest(target)
        } else {
            self.record(input.key_code, KeyRecipient::NativeWindow(target));
            KeyDownDecision::DeliverToNative(target)
        }
    }

    /// Routes a key-up strictly to the recorded key-down recipient (or consumes intercepted keys).
    pub fn on_key_up(&mut self, key_code: u32) -> KeyUpDecision {
        let Some(pos) = self.held.iter().position(|(k, _)| *k == key_code) else {
            return KeyUpDecision::Swallow;
        };
        let (_, recipient) = self.held.swap_remove(pos);
        match recipient {
            KeyRecipient::HostIntercepted { .. } => KeyUpDecision::Swallow,
            KeyRecipient::NativeWindow(id) => KeyUpDecision::DeliverToNative(id),
            KeyRecipient::GuestWindow(id) => KeyUpDecision::DeliverToGuest(id),
        }
    }

    /// Zero-allocation steady-state variant of [`Self::release_for_blur`] writing released keys
    /// into caller-owned `out`.
    pub fn release_for_blur_into(
        &mut self,
        blurred: HostWindowId,
        out: &mut Vec<(u32, KeyRecipient)>,
    ) {
        out.clear();
        let mut i = 0;
        while i < self.held.len() {
            let matches = match self.held[i].1 {
                KeyRecipient::NativeWindow(id) | KeyRecipient::GuestWindow(id) => id == blurred,
                KeyRecipient::HostIntercepted { .. } => false,
            };
            if matches {
                out.push(self.held.swap_remove(i));
            } else {
                i += 1;
            }
        }
    }

    /// Releases every held key owned by `blurred` so the next focused window never sees a stray key-up.
    pub fn release_for_blur(&mut self, blurred: HostWindowId) -> Vec<(u32, KeyRecipient)> {
        let mut released = Vec::new();
        self.release_for_blur_into(blurred, &mut released);
        released
    }

    /// Forgets the held keys of the desktop. Another user interface takes the keys now, so their
    /// releases do not come here. A guest still gets its releases from [`Self::release_for_blur`].
    pub fn forget_host_keys(&mut self) {
        self.held
            .retain(|(_, recipient)| matches!(recipient, KeyRecipient::GuestWindow(_)));
    }

    fn record(&mut self, key_code: u32, recipient: KeyRecipient) {
        if let Some(entry) = self.held.iter_mut().find(|(k, _)| *k == key_code) {
            entry.1 = recipient;
        } else {
            self.held.push((key_code, recipient));
        }
    }
}

/// Linux `input-event-codes.h` pointer button codes preserved through guest input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum PointerButtonCode {
    Primary = 272,
    Secondary = 273,
    Middle = 274,
    Back = 275,
    Forward = 276,
}

impl PointerButtonCode {
    pub const fn linux_code(self) -> u32 {
        self as u32
    }

    pub const fn from_host_index(idx: u8) -> Self {
        match idx {
            0 => Self::Primary,
            1 => Self::Secondary,
            2 => Self::Middle,
            3 => Self::Back,
            _ => Self::Forward,
        }
    }
}

/// Decision returned by [`GrabDismissGate`] for a pointer button transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrabDismissOutcome {
    /// Forward the event normally to the target window (v2 or native).
    Dispatch,
    /// Outside click over an active grabbing popup: dismiss all grabbing popups and CONSUME
    /// this press (do NOT focus or deliver to any underlying v2 or native window).
    DismissAndConsumePress,
    /// Matching release of a press previously consumed for grab dismissal: CONSUME it.
    ConsumeRelease,
}

/// Tracks pointer button presses consumed to dismiss grabbing popups so neither the press
/// nor its matching release leaks through to any underlying v2 or native window.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GrabDismissGate {
    suppressed_buttons: u16,
}

impl GrabDismissGate {
    pub const fn new() -> Self {
        Self {
            suppressed_buttons: 0,
        }
    }

    /// Evaluates a pointer press/release against active grabbing popups.
    ///
    /// - `button_bit`: `0..16` (e.g. `0`=Primary, `1`=Secondary, `2`=Middle, `3`=Back, `4`=Forward).
    /// - `pressed`: `true` on button down, `false` on button up.
    /// - `has_grabbing_popup`: `true` if any grabbing popup is currently mapped.
    /// - `inside_grabbing_popup`: `true` if the pointer target/coords fall inside a grabbing popup.
    pub fn on_button(
        &mut self,
        button_bit: u8,
        pressed: bool,
        has_grabbing_popup: bool,
        inside_grabbing_popup: bool,
    ) -> GrabDismissOutcome {
        let mask = 1u16.checked_shl(u32::from(button_bit)).unwrap_or(0);
        if pressed {
            if has_grabbing_popup && !inside_grabbing_popup {
                self.suppressed_buttons |= mask;
                return GrabDismissOutcome::DismissAndConsumePress;
            }
            GrabDismissOutcome::Dispatch
        } else if mask != 0 && (self.suppressed_buttons & mask) != 0 {
            self.suppressed_buttons &= !mask;
            GrabDismissOutcome::ConsumeRelease
        } else {
            GrabDismissOutcome::Dispatch
        }
    }

    pub const fn has_suppressed_buttons(&self) -> bool {
        self.suppressed_buttons != 0
    }

    /// Marks `button_bit` as consumed on press so its matching release is also consumed
    /// (used when a press is redirected to a blocking modal window).
    pub fn suppress_button(&mut self, button_bit: u8) {
        if let Some(mask) = 1u16.checked_shl(u32::from(button_bit)) {
            self.suppressed_buttons |= mask;
        }
    }
}

/// Unified button-edge dispatch decision for targeted pointer delivery (`HostWindowId`)
/// combining [`GrabDismissGate`] with explicit modal redirection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetedButtonAction {
    /// Dismiss active grabbing popups and consume the press (no focus, no button event).
    DismissGrabbingPopups,
    /// Consume the matching release of a press previously consumed for grab dismissal.
    ConsumeRelease,
    /// Redirect focus to the active blocking modal window instead of delivering to the target.
    FocusModal(HostWindowId),
    /// A press on a window that is in the dock changes nothing.
    Ignore,
    /// Focus the target (on press) and deliver the Linux evdev button edge.
    DeliverButton {
        host_id: HostWindowId,
        linux_code: u32,
        pressed: bool,
        focus_target: bool,
    },
}

/// Evaluates a single targeted window button edge against active grabbing popups and
/// modal-blocking state so CranVR targeted panel clicks follow the exact same grab-dismissal
/// rules as physical and desktop pointer input.
#[expect(clippy::too_many_arguments)]
pub fn decide_targeted_window_button(
    gate: &mut GrabDismissGate,
    host_id: HostWindowId,
    button_bit: u8,
    pressed: bool,
    has_grabbing_popup: bool,
    target_is_grabbing_popup: bool,
    target_hidden: bool,
    blocking_modal: Option<HostWindowId>,
) -> TargetedButtonAction {
    // The release of an earlier press still goes to the guest. Its button would stay down.
    if pressed && target_hidden {
        gate.suppress_button(button_bit);
        return TargetedButtonAction::Ignore;
    }
    match gate.on_button(
        button_bit,
        pressed,
        has_grabbing_popup,
        target_is_grabbing_popup,
    ) {
        GrabDismissOutcome::DismissAndConsumePress => TargetedButtonAction::DismissGrabbingPopups,
        GrabDismissOutcome::ConsumeRelease => TargetedButtonAction::ConsumeRelease,
        GrabDismissOutcome::Dispatch => {
            if pressed && let Some(modal) = blocking_modal {
                gate.suppress_button(button_bit);
                return TargetedButtonAction::FocusModal(modal);
            }
            TargetedButtonAction::DeliverButton {
                host_id,
                linux_code: PointerButtonCode::from_host_index(button_bit).linux_code(),
                pressed,
                focus_target: pressed,
            }
        }
    }
}

/// Zero-allocation variant of [`resolve_global_bar_app_label`] returning a borrowed label slice.
pub fn resolve_global_bar_app_label_str<'a>(
    launch_label: Option<&'a str>,
    session_label: Option<&'a str>,
    wayland_app_id: Option<&'a str>,
) -> &'a str {
    if let Some(lbl) = launch_label.map(str::trim).filter(|s| !s.is_empty()) {
        return lbl;
    }
    if let Some(lbl) = session_label
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with("Shared:"))
    {
        return lbl;
    }
    if let Some(aid) = wayland_app_id.map(str::trim).filter(|s| !s.is_empty()) {
        return aid;
    }
    "Application"
}

/// Resolves the Global System Menu Bar application label from installed launch/session identity,
/// never preferring a window's document title (which belongs in window chrome and switchers).
pub fn resolve_global_bar_app_label(
    launch_label: Option<&str>,
    session_label: Option<&str>,
    wayland_app_id: Option<&str>,
) -> String {
    String::from(resolve_global_bar_app_label_str(
        launch_label,
        session_label,
        wayland_app_id,
    ))
}

/// Lightweight snapshot of one mapped Wire ABI v2 window ordered back-to-front in z-order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct V2WindowEntry {
    pub host_id: HostWindowId,
    /// Guest session identity (e.g. `Binding.surface`) so run-scoped modals never leak across guests.
    pub session_id: u64,
    /// Per-session application launch/run identity (`launch_id`) for `ModalScope::Run`.
    pub run_id: RunId,
    pub parent_host_id: Option<HostWindowId>,
    pub kind: WindowKind,
    pub modal_scope: ModalScope,
    pub app_label: String,
    pub title: String,
    /// The window is in the dock or below the recovery desktop. It cannot take the focus.
    pub hidden: bool,
}

/// One ordinary top-level v2 guest window task rendered in the CranOS bottom Dock.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct V2DockTask {
    pub host_id: HostWindowId,
    /// Active blocking modal if `host_id` is modal-blocked, otherwise `host_id`.
    pub effective_target_id: HostWindowId,
    pub app_label: String,
    pub title: String,
    pub dock_badge: String,
    pub dock_label: String,
    pub collides: bool,
    pub focused: bool,
    pub blocked_by_modal: bool,
}

/// Numbers of the visible icons of the dock. The other programs are in its overflow list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DockLayoutPlan {
    /// Programs that a person keeps in the dock, open or not.
    pub vis_kept: usize,
    pub vis_dynamic_apps: usize,
    pub vis_running_native: usize,
    pub vis_v2_tasks: usize,
}

/// Returns `true` when `kind` can own keyboard focus (top-level windows and dialogs).
pub const fn is_v2_focus_eligible(kind: WindowKind) -> bool {
    matches!(kind, WindowKind::Normal | WindowKind::Dialog)
}

/// Returns `true` when `win` is an ordinary top-level window that should appear as a Dock task.
/// Owned dialogs (modal or transient), popups, and tooltips do not get separate Dock tasks.
pub const fn is_v2_dock_eligible(win: &V2WindowEntry) -> bool {
    matches!(win.kind, WindowKind::Normal)
        || (matches!(win.kind, WindowKind::Dialog)
            && win.parent_host_id.is_none()
            && matches!(win.modal_scope, ModalScope::None))
}

fn direct_owner_of(win: &V2WindowEntry) -> Option<HostWindowId> {
    match win.modal_scope {
        ModalScope::Window(owner) if owner != win.host_id => Some(owner),
        _ => win.parent_host_id.filter(|&p| p != win.host_id),
    }
}

const INLINE_WINDOW_SCRATCH: usize = 64;

struct SmallHostIdBuf {
    inline: [HostWindowId; INLINE_WINDOW_SCRATCH],
    inline_len: usize,
    spill: Vec<HostWindowId>,
}

impl SmallHostIdBuf {
    const fn new() -> Self {
        Self {
            inline: [HostWindowId(0); INLINE_WINDOW_SCRATCH],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.inline_len = 0;
        self.spill.clear();
    }

    fn push(&mut self, id: HostWindowId) {
        if self.inline_len < INLINE_WINDOW_SCRATCH {
            self.inline[self.inline_len] = id;
            self.inline_len += 1;
        } else {
            self.spill.push(id);
        }
    }

    fn contains(&self, id: HostWindowId) -> bool {
        self.inline[..self.inline_len].contains(&id) || self.spill.contains(&id)
    }

    fn last(&self) -> Option<HostWindowId> {
        if !self.spill.is_empty() {
            self.spill.last().copied()
        } else if self.inline_len > 0 {
            Some(self.inline[self.inline_len - 1])
        } else {
            None
        }
    }

    fn iter(&self) -> impl Iterator<Item = HostWindowId> + '_ {
        self.inline[..self.inline_len]
            .iter()
            .copied()
            .chain(self.spill.iter().copied())
    }

    fn copy_to_vec(&self, out: &mut Vec<HostWindowId>) {
        out.clear();
        out.extend_from_slice(&self.inline[..self.inline_len]);
        out.extend_from_slice(&self.spill);
    }
}

fn entry_visible(w: &V2WindowEntry, exclude_hidden_all: bool, skip_session: Option<u64>) -> bool {
    (!exclude_hidden_all || !w.hidden) && skip_session.is_none_or(|sid| w.session_id != sid)
}

fn find_v2_entry(
    windows: &[V2WindowEntry],
    id: HostWindowId,
    exclude_hidden_all: bool,
    skip_session: Option<u64>,
) -> Option<(usize, &V2WindowEntry)> {
    windows
        .iter()
        .enumerate()
        .find(|(_, w)| w.host_id == id && entry_visible(w, exclude_hidden_all, skip_session))
}

fn collect_owner_chain(
    windows: &[V2WindowEntry],
    focused: Option<HostWindowId>,
    exclude_hidden_all: bool,
    skip_session: Option<u64>,
    visited: &mut SmallHostIdBuf,
    chain: &mut SmallHostIdBuf,
) {
    visited.clear();
    chain.clear();
    let Some(mut cur) = focused else {
        return;
    };
    visited.push(cur);
    for _ in 0..windows.len() {
        let Some((_, win)) = find_v2_entry(windows, cur, exclude_hidden_all, skip_session) else {
            break;
        };
        let Some(owner) = direct_owner_of(win) else {
            break;
        };
        if visited.contains(owner) {
            break;
        }
        visited.push(owner);
        chain.push(owner);
        cur = owner;
    }
}

/// Zero-allocation steady-state variant of [`capture_focused_owner_chain`] writing the ordered
/// owner chain into caller-owned `out`.
pub fn capture_focused_owner_chain_into(
    windows: &[V2WindowEntry],
    focused: Option<HostWindowId>,
    out: &mut Vec<HostWindowId>,
) {
    let mut visited = SmallHostIdBuf::new();
    let mut chain = SmallHostIdBuf::new();
    collect_owner_chain(windows, focused, false, None, &mut visited, &mut chain);
    chain.copy_to_vec(out);
}

/// Captures the ordered owner chain of `focused` (nearest owner first) BEFORE removals are
/// applied, with cycle protection so a malformed parent link never loops.
pub fn capture_focused_owner_chain(
    windows: &[V2WindowEntry],
    focused: Option<HostWindowId>,
) -> Vec<HostWindowId> {
    let mut chain = Vec::new();
    capture_focused_owner_chain_into(windows, focused, &mut chain);
    chain
}

fn top_owner_of(
    windows: &[V2WindowEntry],
    id: HostWindowId,
    visited: &mut SmallHostIdBuf,
    chain: &mut SmallHostIdBuf,
) -> HostWindowId {
    collect_owner_chain(windows, Some(id), false, None, visited, chain);
    chain.last().unwrap_or(id)
}

/// Zero-allocation steady-state variant of [`window_group`] writing grouped window IDs into `out`.
pub fn window_group_into(
    windows: &[V2WindowEntry],
    target: HostWindowId,
    out: &mut Vec<HostWindowId>,
) {
    out.clear();
    let Some(target) = windows.iter().find(|w| w.host_id == target) else {
        return;
    };
    let same_program =
        |w: &V2WindowEntry| w.session_id == target.session_id && w.run_id == target.run_id;
    let blocked = windows
        .iter()
        .any(|w| same_program(w) && w.modal_scope == ModalScope::Run(target.run_id));
    let any_owned = windows.iter().any(|w| direct_owner_of(w).is_some());
    if !any_owned {
        for w in windows {
            if (blocked && same_program(w)) || w.host_id == target.host_id {
                out.push(w.host_id);
            }
        }
        return;
    }
    let mut visited = SmallHostIdBuf::new();
    let mut chain = SmallHostIdBuf::new();
    let owner = if direct_owner_of(target).is_none() {
        target.host_id
    } else {
        top_owner_of(windows, target.host_id, &mut visited, &mut chain)
    };
    for (idx, w) in windows.iter().enumerate() {
        let in_group = (blocked && same_program(w))
            || if direct_owner_of(w).is_none()
                && !windows[..idx].iter().any(|p| p.host_id == w.host_id)
            {
                w.host_id == owner
            } else {
                top_owner_of(windows, w.host_id, &mut visited, &mut chain) == owner
            };
        if in_group {
            out.push(w.host_id);
        }
    }
}

/// Returns the windows that leave the desktop and come back together with `target`: the owner
/// at the top of its chain, and every dialog and menu that belongs to this owner. A dialog that
/// blocks a whole program takes all windows of the program with it.
pub fn window_group(windows: &[V2WindowEntry], target: HostWindowId) -> Vec<HostWindowId> {
    let mut out = Vec::new();
    window_group_into(windows, target, &mut out);
    out
}

fn resolve_blocking_modal_filtered(
    windows: &[V2WindowEntry],
    target: HostWindowId,
    exclude_hidden_all: bool,
    skip_session: Option<u64>,
) -> HostWindowId {
    let mut has_any_modal = false;
    let mut has_run_modal = false;
    for cand in windows {
        if !cand.hidden && entry_visible(cand, exclude_hidden_all, skip_session) {
            match cand.modal_scope {
                ModalScope::None => {}
                ModalScope::Window(_) => has_any_modal = true,
                ModalScope::Run(_) => {
                    has_any_modal = true;
                    has_run_modal = true;
                }
            }
        }
    }
    if !has_any_modal {
        return target;
    }

    let mut cur = target;
    let mut visited = SmallHostIdBuf::new();
    let mut chain_visited = SmallHostIdBuf::new();
    let mut cur_chain = SmallHostIdBuf::new();
    visited.push(cur);

    for _ in 0..windows.len() {
        let Some((_, cur_win)) = find_v2_entry(windows, cur, exclude_hidden_all, skip_session)
        else {
            break;
        };
        let active_run_modal_idx = if has_run_modal {
            collect_owner_chain(
                windows,
                Some(cur),
                exclude_hidden_all,
                skip_session,
                &mut chain_visited,
                &mut cur_chain,
            );
            core::iter::once(cur)
                .chain(cur_chain.iter())
                .filter_map(|id| {
                    windows.iter().enumerate().find_map(|(idx, w)| {
                        (w.host_id == id
                            && entry_visible(w, exclude_hidden_all, skip_session)
                            && w.session_id == cur_win.session_id
                            && w.modal_scope == ModalScope::Run(cur_win.run_id))
                        .then_some(idx)
                    })
                })
                .max()
        } else {
            None
        };

        let next = windows
            .iter()
            .enumerate()
            .rev()
            .find(|&(cand_idx, cand)| {
                if cand.hidden
                    || !entry_visible(cand, exclude_hidden_all, skip_session)
                    || visited.contains(cand.host_id)
                {
                    return false;
                }
                match cand.modal_scope {
                    ModalScope::None => false,
                    ModalScope::Window(owner) => owner == cur,
                    ModalScope::Run(run) => {
                        if cand.session_id != cur_win.session_id || run != cur_win.run_id {
                            return false;
                        }
                        if cur_chain.contains(cand.host_id) {
                            return false;
                        }
                        match active_run_modal_idx {
                            Some(run_idx) => cand_idx > run_idx,
                            None => true,
                        }
                    }
                }
            })
            .map(|(_, cand)| cand.host_id);
        let Some(modal_id) = next else {
            break;
        };
        visited.push(modal_id);
        cur = modal_id;
    }
    cur
}

/// Resolves the topmost active modal dialog blocking `target`, handling both window-scoped
/// (`ModalScope::Window`) and session-isolated run-scoped (`ModalScope::Run`) modals while
/// walking nested modal chains back-to-front in `windows` z-order with cycle protection.
///
/// Guarantees idempotence (`resolve_blocking_modal(w, resolve_blocking_modal(w, x)) ==
/// resolve_blocking_modal(w, x)`): a run-scoped modal never redirects its own modal descendant
/// back to itself, while a strictly higher stacked run-scoped modal still supersedes lower ones.
/// A hidden dialog blocks no window.
pub fn resolve_blocking_modal(windows: &[V2WindowEntry], target: HostWindowId) -> HostWindowId {
    resolve_blocking_modal_filtered(windows, target, false, None)
}

fn resolve_v2_focus_after_sync_impl(
    windows: &[V2WindowEntry],
    skip_session: Option<u64>,
    prev_focused: Option<HostWindowId>,
    prev_owner_chain: &[HostWindowId],
    newly_mapped: &[HostWindowId],
) -> Option<HostWindowId> {
    let prev_survives = prev_focused.is_some_and(|prev| {
        find_v2_entry(windows, prev, true, skip_session)
            .is_some_and(|(_, w)| is_v2_focus_eligible(w.kind))
    });

    if let Some(&new_id) = newly_mapped.iter().rev().find(|&&id| {
        let Some((_, w)) = find_v2_entry(windows, id, true, skip_session) else {
            return false;
        };
        match w.kind {
            WindowKind::Normal => true,
            WindowKind::Dialog => match w.modal_scope {
                ModalScope::Window(owner) if owner != w.host_id => {
                    prev_focused == Some(owner) || prev_owner_chain.contains(&owner)
                }
                ModalScope::Run(run) => {
                    let owner_matches = w.parent_host_id.is_some_and(|owner| {
                        prev_focused == Some(owner) || prev_owner_chain.contains(&owner)
                    });
                    let run_matches = prev_focused
                        .into_iter()
                        .chain(prev_owner_chain.iter().copied())
                        .any(|anc| {
                            find_v2_entry(windows, anc, true, skip_session).is_some_and(
                                |(_, aw)| aw.session_id == w.session_id && aw.run_id == run,
                            )
                        });
                    owner_matches || run_matches
                }
                _ => match w.parent_host_id.filter(|&p| p != w.host_id) {
                    None => true,
                    Some(owner) => prev_focused == Some(owner) || prev_owner_chain.contains(&owner),
                },
            },
            WindowKind::Popup | WindowKind::Tooltip => false,
        }
    }) {
        return Some(resolve_blocking_modal_filtered(
            windows,
            new_id,
            true,
            skip_session,
        ));
    }

    let prev = prev_focused?;
    if prev_survives {
        return Some(resolve_blocking_modal_filtered(
            windows,
            prev,
            true,
            skip_session,
        ));
    }

    for &owner in prev_owner_chain {
        if find_v2_entry(windows, owner, true, skip_session)
            .is_some_and(|(_, w)| is_v2_focus_eligible(w.kind))
        {
            return Some(resolve_blocking_modal_filtered(
                windows,
                owner,
                true,
                skip_session,
            ));
        }
    }

    topmost_v2_window_impl(windows, skip_session)
}

/// Resolves the next focused v2 [`HostWindowId`] after a batch sync of removals, metadata updates,
/// and newly mapped windows:
/// 1. A newly mapped top-level `Normal` window takes focus; a newly mapped `Dialog` takes focus
///    only when unowned, when its direct owner held focus or lies on `prev_owner_chain`, or
///    when a run-scoped modal belongs to the same `(session_id, run_id)` as the active focus/chain
///    (so an unrelated background modal never steals focus — even in the same sync tick that a
///    foreground modal closes!).
/// 2. If `prev_focused` is `None` (e.g. a native window holds focus), return `None` so background
///    guest closes never steal focus from native windows.
/// 3. If `prev_focused` still survives, keep focus on it (redirected if newly blocked) so closing
///    a background modal or background sibling never steals focus.
/// 4. If `prev_focused` closed, restore focus to the nearest surviving eligible window in
///    `prev_owner_chain`, respecting any other active modal still blocking that owner.
/// 5. Otherwise fall back to [`topmost_v2_window`].
///
/// A hidden window counts as closed.
pub fn resolve_v2_focus_after_sync(
    windows: &[V2WindowEntry],
    prev_focused: Option<HostWindowId>,
    prev_owner_chain: &[HostWindowId],
    newly_mapped: &[HostWindowId],
) -> Option<HostWindowId> {
    resolve_v2_focus_after_sync_impl(windows, None, prev_focused, prev_owner_chain, newly_mapped)
}

fn topmost_v2_window_impl(
    windows: &[V2WindowEntry],
    skip_session: Option<u64>,
) -> Option<HostWindowId> {
    let top = windows
        .iter()
        .rev()
        .find(|w| entry_visible(w, true, skip_session) && is_v2_focus_eligible(w.kind))?;
    Some(resolve_blocking_modal_filtered(
        windows,
        top.host_id,
        true,
        skip_session,
    ))
}

/// Returns the highest window on the desktop that can take the focus, or the dialog that blocks it.
pub fn topmost_v2_window(windows: &[V2WindowEntry]) -> Option<HostWindowId> {
    topmost_v2_window_impl(windows, None)
}

/// Returns the window that a person means with a running program: the highest window of its guest
/// on the desktop, or the highest one in the dock when all of them are there.
pub fn window_of_session(windows: &[V2WindowEntry], session_id: u64) -> Option<HostWindowId> {
    let mut first_hidden = None;
    for w in windows.iter().rev() {
        if w.session_id == session_id && is_v2_focus_eligible(w.kind) {
            if !w.hidden {
                return Some(w.host_id);
            }
            if first_hidden.is_none() {
                first_hidden = Some(w.host_id);
            }
        }
    }
    first_hidden
}

/// Returns true when `host_id` is the only ordinary window of its guest. A dialog, a tool window and
/// a menu do not count. A window in the dock does.
pub fn is_last_window(windows: &[V2WindowEntry], host_id: HostWindowId) -> bool {
    let is_ordinary =
        |w: &&V2WindowEntry| matches!(w.kind, WindowKind::Normal) && w.parent_host_id.is_none();
    let Some(own) = windows
        .iter()
        .filter(is_ordinary)
        .find(|w| w.host_id == host_id)
    else {
        return false;
    };
    windows
        .iter()
        .filter(is_ordinary)
        .all(|w| w.host_id == host_id || w.session_id != own.session_id)
}

/// Puts the windows of closed guests into `away`, where they keep their places. They come back above
/// the others when their guest shows them again. Returns the number of these windows. A window that
/// is not shown by an open guest is gone.
pub fn put_windows_away<T>(
    windows: &mut Vec<T>,
    away: &mut Vec<T>,
    is_shown: impl Fn(&T) -> bool,
    is_closed: impl Fn(&T) -> bool,
) -> usize {
    let orig_len = windows.len();
    let mut count = 0usize;
    windows.extend(away.extract_if(.., |w| is_shown(w)).inspect(|_| count += 1));
    away.retain(&is_closed);
    away.extend(
        windows
            .extract_if(..orig_len, |w| !is_shown(w))
            .filter(&is_closed),
    );
    count
}

/// Zero-allocation steady-state variant of [`purge_v2_session_windows`] writing departed IDs into
/// `removed_out` and avoiding any surviving `V2WindowEntry` clones.
pub fn purge_v2_session_windows_into(
    windows: &[V2WindowEntry],
    prev_focused: Option<HostWindowId>,
    departing_session_id: u64,
    removed_out: &mut Vec<HostWindowId>,
) -> Option<HostWindowId> {
    removed_out.clear();
    let mut visited = SmallHostIdBuf::new();
    let mut chain = SmallHostIdBuf::new();
    collect_owner_chain(windows, prev_focused, false, None, &mut visited, &mut chain);
    let chain_slice: &[HostWindowId] = if chain.spill.is_empty() {
        &chain.inline[..chain.inline_len]
    } else {
        // Rare >64-deep chain falls back via temporary stack-spilled slice view.
        let mut tmp = Vec::with_capacity(chain.inline_len + chain.spill.len());
        chain.copy_to_vec(&mut tmp);
        for entry in windows {
            if entry.session_id == departing_session_id {
                removed_out.push(entry.host_id);
            }
        }
        return resolve_v2_focus_after_sync_impl(
            windows,
            Some(departing_session_id),
            prev_focused,
            &tmp,
            &[],
        );
    };
    for entry in windows {
        if entry.session_id == departing_session_id {
            removed_out.push(entry.host_id);
        }
    }
    resolve_v2_focus_after_sync_impl(
        windows,
        Some(departing_session_id),
        prev_focused,
        chain_slice,
        &[],
    )
}

/// Removes ONLY entries belonging to `departing_session_id` (including its top-level windows,
/// owned dialogs, and popups) while preserving every sibling guest session's windows intact.
///
/// Returns `(removed_host_ids, next_focused)` where `next_focused` preserves any surviving
/// sibling guest focus or falls back to the highest surviving focus-eligible window.
pub fn purge_v2_session_windows(
    windows: &[V2WindowEntry],
    prev_focused: Option<HostWindowId>,
    departing_session_id: u64,
) -> (Vec<HostWindowId>, Option<HostWindowId>) {
    let mut removed = Vec::new();
    let next_focused =
        purge_v2_session_windows_into(windows, prev_focused, departing_session_id, &mut removed);
    (removed, next_focused)
}

fn write_truncated_dock_label_into(name: &str, max_chars: usize, out: &mut String) {
    out.clear();
    if name.len() <= max_chars {
        out.push_str(name);
        return;
    }
    if name.is_ascii() {
        let keep = max_chars.saturating_sub(1);
        out.push_str(&name[..keep]);
        out.push('…');
        return;
    }
    if name.chars().nth(max_chars).is_none() {
        out.push_str(name);
        return;
    }
    let keep = max_chars.saturating_sub(1);
    let end = name
        .char_indices()
        .nth(keep)
        .map_or(name.len(), |(idx, _)| idx);
    out.push_str(&name[..end]);
    out.push('…');
}

fn truncated_label_eq(a: &str, b: &str, max_chars: usize) -> bool {
    if a == b {
        return true;
    }
    if a.len() <= max_chars && b.len() <= max_chars {
        return false;
    }
    if a.is_ascii() && b.is_ascii() {
        let a_over = a.len() > max_chars;
        let b_over = b.len() > max_chars;
        if a_over != b_over || !a_over {
            return false;
        }
        if max_chars == 0 {
            return true;
        }
        let keep = max_chars - 1;
        return a.as_bytes()[..keep] == b.as_bytes()[..keep];
    }
    let a_over = a.chars().nth(max_chars).is_some();
    let b_over = b.chars().nth(max_chars).is_some();
    if !a_over && !b_over {
        return a == b;
    }
    if max_chars == 0 {
        return a_over == b_over;
    }
    let keep = max_chars - 1;
    let mut ai = a.chars();
    let mut bi = b.chars();
    for i in 0..max_chars {
        let ac = if a_over && i == keep {
            Some('…')
        } else {
            ai.next()
        };
        let bc = if b_over && i == keep {
            Some('…')
        } else {
            bi.next()
        };
        if ac != bc {
            return false;
        }
        if ac.is_none() {
            break;
        }
    }
    true
}

fn write_dock_badge_into(label: &str, out: &mut String) {
    out.clear();
    for word in label.split_whitespace() {
        if let Some(ch) = word.chars().find(|c| c.is_ascii_alphanumeric()) {
            out.push(ch.to_ascii_uppercase());
            if out.len() >= 2 {
                break;
            }
        }
    }
    if out.len() < 2 {
        out.clear();
        for ch in label.chars().filter(|c| c.is_ascii_alphanumeric()) {
            out.push(ch.to_ascii_uppercase());
            if out.len() >= 2 {
                break;
            }
        }
    }
    if out.is_empty() {
        out.push_str("APP");
    }
}

fn resolve_raw_dock_label<'a>(
    w: &'a V2WindowEntry,
    eligible: &[usize],
    windows: &[V2WindowEntry],
    self_idx: usize,
) -> &'a str {
    let app_trimmed = w.app_label.trim();
    let title_trimmed = w.title.trim();
    let same_app = !app_trimmed.is_empty()
        && eligible.iter().enumerate().any(|(j, &w_idx)| {
            j != self_idx
                && windows[w_idx]
                    .app_label
                    .trim()
                    .eq_ignore_ascii_case(app_trimmed)
        });
    if same_app && !title_trimmed.is_empty() {
        title_trimmed
    } else if !app_trimmed.is_empty() {
        app_trimmed
    } else if !title_trimmed.is_empty() {
        title_trimmed
    } else {
        "App"
    }
}

/// Zero-allocation steady-state variant of [`build_v2_dock_tasks`] updating `out` in place while
/// reusing existing `V2DockTask` `String` capacities across frames.
pub fn build_v2_dock_tasks_into(
    windows: &[V2WindowEntry],
    focused: Option<HostWindowId>,
    max_chars: usize,
    out: &mut Vec<V2DockTask>,
) {
    let mut inline_indices = [0usize; INLINE_WINDOW_SCRATCH];
    let mut spill_indices: Vec<usize> = Vec::new();
    let mut inline_len = 0usize;
    let mut visible_modals = [ModalScope::None; INLINE_WINDOW_SCRATCH];
    let mut n_modals = 0usize;
    let mut overflow_modals = false;

    for (idx, w) in windows.iter().enumerate() {
        if !w.hidden && !matches!(w.modal_scope, ModalScope::None) {
            if n_modals < INLINE_WINDOW_SCRATCH {
                visible_modals[n_modals] = w.modal_scope;
                n_modals += 1;
            } else {
                overflow_modals = true;
            }
        }
        if !is_v2_dock_eligible(w) {
            continue;
        }
        if spill_indices.is_empty() && inline_len < INLINE_WINDOW_SCRATCH {
            inline_indices[inline_len] = idx;
            inline_len += 1;
        } else {
            if spill_indices.is_empty() {
                spill_indices.extend_from_slice(&inline_indices[..inline_len]);
            }
            spill_indices.push(idx);
        }
    }

    let eligible: &mut [usize] = if spill_indices.is_empty() {
        &mut inline_indices[..inline_len]
    } else {
        spill_indices.as_mut_slice()
    };
    eligible.sort_unstable_by_key(|&idx| windows[idx].host_id.0);

    let mut visited = SmallHostIdBuf::new();
    let mut focused_chain = SmallHostIdBuf::new();
    if let Some(fid) = focused {
        collect_owner_chain(
            windows,
            Some(fid),
            false,
            None,
            &mut visited,
            &mut focused_chain,
        );
    }

    let task_count = eligible.len();
    let mut raw_inline = [""; INLINE_WINDOW_SCRATCH];
    let mut raw_spill: Vec<&str> = Vec::new();
    let raw_labels: &[&str] = if task_count <= INLINE_WINDOW_SCRATCH {
        let mut trimmed_apps = [""; INLINE_WINDOW_SCRATCH];
        let mut dup_mask = 0u64;
        for (i, &win_idx) in eligible.iter().enumerate() {
            trimmed_apps[i] = windows[win_idx].app_label.trim();
        }
        for i in 0..task_count {
            let app_trimmed = trimmed_apps[i];
            if app_trimmed.is_empty() {
                let title_trimmed = windows[eligible[i]].title.trim();
                raw_inline[i] = if !title_trimmed.is_empty() {
                    title_trimmed
                } else {
                    "App"
                };
                continue;
            }
            if (dup_mask >> i) & 1 == 0 {
                for (j, app_other) in trimmed_apps.iter().enumerate().take(task_count).skip(i + 1) {
                    if app_other.eq_ignore_ascii_case(app_trimmed) {
                        dup_mask |= (1u64 << i) | (1u64 << j);
                    }
                }
            }
            let same_app = (dup_mask >> i) & 1 != 0;
            let title_trimmed = windows[eligible[i]].title.trim();
            raw_inline[i] = if same_app && !title_trimmed.is_empty() {
                title_trimmed
            } else {
                app_trimmed
            };
        }
        &raw_inline[..task_count]
    } else {
        raw_spill.reserve(task_count);
        for (i, &win_idx) in eligible.iter().enumerate() {
            raw_spill.push(resolve_raw_dock_label(
                &windows[win_idx],
                eligible,
                windows,
                i,
            ));
        }
        raw_spill.as_slice()
    };

    let mut collides_inline = [false; INLINE_WINDOW_SCRATCH];
    let mut ranks_inline = [1usize; INLINE_WINDOW_SCRATCH];
    if task_count <= INLINE_WINDOW_SCRATCH {
        let mut trunc_prefixes: [&[u8]; INLINE_WINDOW_SCRATCH] = [&[]; INLINE_WINDOW_SCRATCH];
        let mut over_flags = [false; INLINE_WINDOW_SCRATCH];
        let mut ascii_flags = [false; INLINE_WINDOW_SCRATCH];
        for i in 0..task_count {
            let s = raw_labels[i];
            let is_ascii = s.is_ascii();
            ascii_flags[i] = is_ascii;
            let over = if is_ascii {
                s.len() > max_chars
            } else {
                s.len() > max_chars && s.chars().nth(max_chars).is_some()
            };
            over_flags[i] = over;
            trunc_prefixes[i] = if !over {
                s.as_bytes()
            } else if max_chars == 0 {
                &[]
            } else if is_ascii {
                &s.as_bytes()[..max_chars - 1]
            } else {
                let keep = max_chars - 1;
                let end = s.char_indices().nth(keep).map_or(s.len(), |(idx, _)| idx);
                &s.as_bytes()[..end]
            };
        }
        for i in 0..task_count {
            for j in (i + 1)..task_count {
                let eq = if over_flags[i] == over_flags[j] {
                    trunc_prefixes[i] == trunc_prefixes[j]
                } else if ascii_flags[i] && ascii_flags[j] {
                    false
                } else {
                    truncated_label_eq(raw_labels[i], raw_labels[j], max_chars)
                };
                if eq {
                    collides_inline[i] = true;
                    collides_inline[j] = true;
                    ranks_inline[j] += 1;
                }
            }
        }
    }

    for (i, &win_idx) in eligible.iter().enumerate() {
        let w = &windows[win_idx];
        let raw_i = raw_labels[i];
        let may_have_modal = overflow_modals
            || visible_modals[..n_modals].iter().any(|&ms| match ms {
                ModalScope::Window(owner) => owner == w.host_id,
                ModalScope::Run(run) => run == w.run_id,
                ModalScope::None => false,
            });
        let effective_target_id = if may_have_modal {
            resolve_blocking_modal(windows, w.host_id)
        } else {
            w.host_id
        };
        let blocked_by_modal = effective_target_id != w.host_id;
        let is_focused = focused == Some(w.host_id)
            || focused_chain.contains(w.host_id)
            || (blocked_by_modal && focused == Some(effective_target_id));

        let (collides, rank) = if task_count <= INLINE_WINDOW_SCRATCH {
            (collides_inline[i], ranks_inline[i])
        } else {
            let mut collides = false;
            let mut rank = 1usize;
            for (j, &raw_j) in raw_labels.iter().enumerate() {
                if j == i {
                    continue;
                }
                if raw_j == raw_i || truncated_label_eq(raw_j, raw_i, max_chars) {
                    collides = true;
                    if j < i {
                        rank += 1;
                    }
                }
            }
            (collides, rank)
        };

        if i == out.len() {
            out.push(V2DockTask {
                host_id: w.host_id,
                effective_target_id,
                app_label: String::new(),
                title: String::new(),
                dock_badge: String::new(),
                dock_label: String::new(),
                collides: false,
                focused: false,
                blocked_by_modal: false,
            });
        }
        let task = &mut out[i];
        task.host_id = w.host_id;
        task.effective_target_id = effective_target_id;
        task.app_label.clone_from(&w.app_label);
        task.title.clone_from(&w.title);
        task.collides = collides;
        task.focused = is_focused;
        task.blocked_by_modal = blocked_by_modal;

        if collides {
            task.dock_badge.clear();
            task.dock_badge.push('#');
            push_u64_dec(&mut task.dock_badge, rank as u64);
            let suffix_chars = task.dock_badge.len();
            task.dock_label.clear();
            if suffix_chars >= max_chars {
                task.dock_label.push_str(&task.dock_badge[..max_chars]);
            } else {
                let keep = max_chars - suffix_chars;
                if raw_i.is_ascii() {
                    let prefix_len = keep.min(raw_i.len());
                    task.dock_label.push_str(&raw_i[..prefix_len]);
                } else {
                    let end = raw_i
                        .char_indices()
                        .nth(keep)
                        .map_or(raw_i.len(), |(idx, _)| idx);
                    task.dock_label.push_str(&raw_i[..end]);
                }
                task.dock_label.push_str(&task.dock_badge);
            }
        } else {
            let badge_src = if !w.app_label.trim().is_empty() {
                w.app_label.as_str()
            } else {
                raw_i
            };
            write_dock_badge_into(badge_src, &mut task.dock_badge);
            write_truncated_dock_label_into(raw_i, max_chars, &mut task.dock_label);
        }
    }
    out.truncate(task_count);
}

/// Builds stable-ordered Dock task entries for ordinary top-level v2 windows, resolving each
/// entry's active blocking modal (if any) and highlighting an owner's task while its modal dialog
/// holds focus.
pub fn build_v2_dock_tasks(
    windows: &[V2WindowEntry],
    focused: Option<HostWindowId>,
    max_chars: usize,
) -> Vec<V2DockTask> {
    let mut out = Vec::new();
    build_v2_dock_tasks_into(windows, focused, max_chars, &mut out);
    out
}

/// Splits the programs between the dock and its overflow list.
///
/// `capacity` is the number of icons that fit into the dock. The icon of the launcher always stays.
/// When the rest does not fit, one place goes to the icon that opens the overflow list.
pub fn compute_dock_layout(
    capacity: usize,
    kept: usize,
    dyn_apps: usize,
    run_native: usize,
    run_v2: usize,
) -> DockLayoutPlan {
    let fits = 1 + kept + dyn_apps + run_native + run_v2 <= capacity;
    let mut free = capacity.saturating_sub(if fits { 1 } else { 2 });
    let mut take = |wanted: usize| {
        let shown = wanted.min(free);
        free -= shown;
        shown
    };
    DockLayoutPlan {
        vis_kept: take(kept),
        vis_dynamic_apps: take(dyn_apps),
        vis_running_native: take(run_native),
        vis_v2_tasks: take(run_v2),
    }
}
