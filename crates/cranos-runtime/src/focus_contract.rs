//! Unified shell focus snapshot, menu revision validation, key-down recipient
//! tracking, explicit modal blocking scope, pointer button mapping, and tray/notification
//! run lifecycle shared across native Cranpose and guest window providers.

use alloc::string::String;
use alloc::vec::Vec;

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
#[derive(Clone, Debug, PartialEq, Eq)]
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
    /// Back-to-front z-order of mapped windows across workspaces.
    z_order: Vec<HostWindowId>,
    /// Explicit app-level menu bar owners for windowless `HostMenuBar` registrations.
    windowless_menu_owners: Vec<(String, MenuOwnerId)>,
    notifications: Vec<NotificationBinding>,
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

    pub fn register_windowless_menu_owner(&mut self, app_id: impl Into<String>, owner: MenuOwnerId) {
        let app_id = app_id.into();
        if let Some(entry) = self.windowless_menu_owners.iter_mut().find(|(a, _)| a == &app_id) {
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
        self.windows.retain(|w| w.id != win_id);
        self.z_order.retain(|&id| id != win_id);
        if self.windows.len() != before {
            self.bump_focus_gen();
            true
        } else {
            false
        }
    }

    /// Ends a run, unmapping any remaining windows and expiring run-bound notifications.
    pub fn exit_run(&mut self, run_id: RunId) -> Vec<HostWindowId> {
        let removed: Vec<HostWindowId> = self
            .windows
            .iter()
            .filter(|w| w.run_id == run_id)
            .map(|w| w.id)
            .collect();
        self.windows.retain(|w| w.run_id != run_id);
        self.z_order.retain(|id| !removed.contains(id));
        self.runs.retain(|r| r.id != run_id);
        self.notifications.retain(|n| n.run_id != run_id);
        if !removed.is_empty() {
            self.bump_focus_gen();
        }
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

    /// Returns the Dock-eligible windows (never popups or tooltips).
    pub fn dock_windows_for_app(&self, app_id: &str) -> Vec<HostWindowId> {
        self.z_order
            .iter()
            .copied()
            .filter(|&id| {
                self.window(id).is_some_and(|w| {
                    w.app_id == app_id && !matches!(w.kind, WindowKind::Popup | WindowKind::Tooltip)
                })
            })
            .collect()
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
        let Some(run) = self.run(run_id) else {
            return false;
        };
        let app_id = run.app_id.clone();
        self.notifications.retain(|n| n.id != id);
        self.notifications.push(NotificationBinding { id, run_id, app_id });
        true
    }

    pub fn click_notification(&mut self, id: NotificationId) -> NotificationClickResult {
        let Some(binding) = self.notifications.iter().find(|n| n.id == id).cloned() else {
            return NotificationClickResult::Expired;
        };
        if self.run(binding.run_id).is_none() {
            self.notifications.retain(|n| n.id != id);
            return NotificationClickResult::Expired;
        }
        let mru_win = self.z_order.iter().rev().copied().find(|&wid| {
            self.window(wid).is_some_and(|w| {
                w.run_id == binding.run_id && !matches!(w.kind, WindowKind::Popup | WindowKind::Tooltip)
            })
        });
        let focused = mru_win.and_then(|wid| self.focus_window(wid));
        NotificationClickResult::ActivateRun {
            run_id: binding.run_id,
            window_id: focused,
        }
    }

    /// Computes the immutable [`FocusSnapshot`] for the current input dispatch.
    pub fn snapshot(&self, menu_rev: u64) -> FocusSnapshot {
        let focused = self.z_order.iter().rev().copied().find(|&id| {
            self.window(id).is_some_and(|w| {
                w.workspace == self.active_workspace && w.kind != WindowKind::Tooltip
            })
        });
        let effective = focused.map(|id| self.blocking_modal_for(id).unwrap_or(id));
        let eff_win = effective.and_then(|id| self.window(id));
        let owning_run = eff_win.map(|w| w.run_id);
        let run_meta = owning_run.and_then(|rid| self.run(rid));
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
        let snap = self.snapshot(current_menu_rev);
        snap.menu_owner == Some(token.owner)
            && snap.focus_gen == token.focus_gen
            && snap.menu_rev == token.menu_rev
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
            && let Some((_, existing)) = self.held.iter().find(|(k, _)| *k == input.key_code).copied()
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

    /// Releases every held key owned by `blurred` so the next focused window never sees a stray key-up.
    pub fn release_for_blur(&mut self, blurred: HostWindowId) -> Vec<(u32, KeyRecipient)> {
        let mut released = Vec::new();
        let mut i = 0;
        while i < self.held.len() {
            let matches = match self.held[i].1 {
                KeyRecipient::NativeWindow(id) | KeyRecipient::GuestWindow(id) => id == blurred,
                KeyRecipient::HostIntercepted { .. } => false,
            };
            if matches {
                released.push(self.held.swap_remove(i));
            } else {
                i += 1;
            }
        }
        released
    }

    fn record(&mut self, key_code: u32, recipient: KeyRecipient) {
        if let Some(entry) = self.held.iter_mut().find(|(k, _)| *k == key_code) {
            entry.1 = recipient;
        } else {
            self.held.push((key_code, recipient));
        }
    }
}

/// Returns the Linux key codes for one guest key release. The key comes first. The
/// shift, ctrl and alt keys still held in the guest follow. A remote tap sends no
/// separate modifier release, so an omitted code leaves that key down in the guest.
pub fn release_chord(code: u32, held: &mut [bool; 3]) -> impl Iterator<Item = u32> + use<> {
    let held = core::mem::take(held);
    let modifiers = [42, 29, 56].into_iter().zip(held);
    core::iter::once(code).chain(modifiers.filter_map(|(key, down)| down.then_some(key)))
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
pub fn decide_targeted_window_button(
    gate: &mut GrabDismissGate,
    host_id: HostWindowId,
    button_bit: u8,
    pressed: bool,
    has_grabbing_popup: bool,
    target_is_grabbing_popup: bool,
    blocking_modal: Option<HostWindowId>,
) -> TargetedButtonAction {
    match gate.on_button(button_bit, pressed, has_grabbing_popup, target_is_grabbing_popup) {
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

/// Resolves the Global System Menu Bar application label from installed launch/session identity,
/// never preferring a window's document title (which belongs in window chrome and switchers).
pub fn resolve_global_bar_app_label(
    launch_label: Option<&str>,
    session_label: Option<&str>,
    wayland_app_id: Option<&str>,
) -> String {
    if let Some(lbl) = launch_label.map(str::trim).filter(|s| !s.is_empty()) {
        return String::from(lbl);
    }
    if let Some(lbl) = session_label
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with("Shared:"))
    {
        return String::from(lbl);
    }
    if let Some(aid) = wayland_app_id.map(str::trim).filter(|s| !s.is_empty()) {
        return String::from(aid);
    }
    String::from("Application")
}
