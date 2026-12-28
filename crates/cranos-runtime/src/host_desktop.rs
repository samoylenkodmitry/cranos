//! Bare-metal CranOS Host Desktop session policy, generation-checked window identity,
//! occlusion rules, and safe input-release tracking.
//!
//! Used directly in-kernel by CranOS's bare-metal CranVR host — no Linux VM or game guest
//! receives host desktop capture or input authority.
//!
//! Key invariants enforced here:
//! - Every session grant carries a monotonic non-zero ID; revoking a grant or starting a
//!   replacement immediately emits release actions for all held mouse buttons and modifier keys.
//! - Content updates (`content_seq`) are tracked independently from pointer cursor moves
//!   (`cursor_seq`), and both `Bgrx8` and `Rgbx8` pixel layouts are explicitly tagged.
//! - Windows are identified by generation-checked IDs covering both native CranOS windows
//!   (`(app_index, open_gen)`) and isolated Linux/remote guest surfaces (`Binding`), never
//!   conflating distinct guest apps under a shared `AppId::Guest`.
//! - Native window cropping is rejected while occluded by any higher-z window so overlapping
//!   windows cannot leak pixels into a lifted panel; live guest surfaces supply their own
//!   isolated pixels directly.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::focus_contract::HostWindowId;
use crate::surface::Binding;

/// Maximum snapshot pixel payload size (`32 MiB`, covering up to 4K 32-bit frames).
pub const MAX_SNAPSHOT_BYTES: usize = 32 * 1024 * 1024;
/// Maximum Unicode text bytes accepted in one `inject_key_text` call.
pub const MAX_KEY_TEXT_BYTES: usize = 256;
/// Maximum desktop toast notification length in bytes.
pub const MAX_NOTIFY_BYTES: usize = 256;

/// Explicit 32-bit pixel format for CranOS desktop and isolated window snapshots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DesktopPixelFormat {
    Bgrx8 = 0,
    Rgbx8 = 1,
}

/// Outcome returned by bare-metal desktop/window capture and input operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum BridgeStatus {
    Ok = 0,
    Unchanged = 1,
    Denied = 2,
    StaleWindow = 3,
    Occluded = 4,
    BufferTooSmall = 5,
    Invalid = 6,
}

/// Display-space integer rectangle (`x, y, width, height`) in physical pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayRectPx {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl DisplayRectPx {
    pub const fn right(self) -> u32 {
        self.x.saturating_add(self.width)
    }

    pub const fn bottom(self) -> u32 {
        self.y.saturating_add(self.height)
    }

    pub const fn intersects(self, other: Self) -> bool {
        self.width > 0
            && self.height > 0
            && other.width > 0
            && other.height > 0
            && self.x < other.right()
            && other.x < self.right()
            && self.y < other.bottom()
            && other.y < self.bottom()
    }
}

/// Stable backing identity of one visible CranOS window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowIdentity {
    /// Built-in CranOS desktop window keyed by `(app_index, open_gen)`.
    Native { app_index: u8, open_gen: u64 },
    /// Isolated Linux or remote guest window keyed by its monotonic `Binding`.
    LiveSurface(Binding),
    /// Unified shell-allocated opaque [`HostWindowId`] for multi-window native & guest surfaces.
    HostWindow(HostWindowId),
}

/// Descriptor of one currently visible CranOS window published to the desktop policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowDescriptor {
    pub identity: WindowIdentity,
    pub title: String,
    pub owner: String,
    pub bounds: DisplayRectPx,
    pub isolated_surface: bool,
}

/// Borrowed descriptor for zero-allocation [`HostDesktopPolicy::sync_windows_refs`] ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowDescriptorRef<'a> {
    pub identity: WindowIdentity,
    pub title: &'a str,
    pub owner: &'a str,
    pub bounds: DisplayRectPx,
    pub isolated_surface: bool,
}

impl<'a> From<&'a WindowDescriptor> for WindowDescriptorRef<'a> {
    #[inline]
    fn from(desc: &'a WindowDescriptor) -> Self {
        Self {
            identity: desc.identity,
            title: desc.title.as_str(),
            owner: desc.owner.as_str(),
            bounds: desc.bounds,
            isolated_surface: desc.isolated_surface,
        }
    }
}

/// Published window entry with its generation-checked `window_id` and occlusion status.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrackedWindow {
    pub window_id: u32,
    pub identity: WindowIdentity,
    pub title: String,
    pub owner: String,
    pub bounds: DisplayRectPx,
    pub isolated_surface: bool,
    pub occluded: bool,
}

/// Modifier bitmask tracked by [`HostDesktopPolicy`].
pub const MOD_SHIFT: u8 = 1 << 0;
pub const MOD_CTRL: u8 = 1 << 1;
pub const MOD_ALT: u8 = 1 << 2;
pub const MOD_META: u8 = 1 << 3;

/// Mouse button bitmask (bit 0 = left, 1 = right, 2 = middle).
pub const BTN_LEFT: u8 = 1 << 0;
pub const BTN_RIGHT: u8 = 1 << 1;
pub const BTN_MIDDLE: u8 = 1 << 2;
pub const BTN_MASK: u8 = BTN_LEFT | BTN_RIGHT | BTN_MIDDLE;

/// Concrete host input actions emitted by [`HostDesktopPolicy`] for the kernel input queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostInputAction {
    MouseAbs {
        x: u16,
        y: u16,
    },
    MouseButton {
        button: u8,
        pressed: bool,
    },
    MouseWheel {
        delta: i8,
    },
    Modifiers {
        shift: bool,
        ctrl: bool,
        alt: bool,
        meta: bool,
    },
    WindowPointerMotion {
        window_id: u32,
        identity: WindowIdentity,
        local_x: i32,
        local_y: i32,
    },
    WindowPointerButton {
        window_id: u32,
        identity: WindowIdentity,
        local_x: i32,
        local_y: i32,
        button: u8,
        pressed: bool,
    },
    WindowPointerWheel {
        window_id: u32,
        identity: WindowIdentity,
        scroll_delta: i8,
    },
}

/// Cursor snapshot read independently of `content_seq`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CursorSnapshot {
    pub x: u32,
    pub y: u32,
    pub on: bool,
    pub seq: u64,
}

/// Persistence availability for one containerized application entry in the VR lobby.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContainerPersistence {
    /// Entry has no configured persistent saved home volume; launches are always temporary.
    TemporaryOnly,
    /// Entry has a configured saved home volume that is currently free to claim.
    SavedAvailable,
    /// Entry has a configured saved home volume currently owned by another running session.
    SavedInUse,
}

/// Live state for a currently running containerized application surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunningContainer {
    pub binding: Binding,
    pub saved: bool,
}

/// Kind and typed lifecycle/persistence state of a VR hand-menu catalog entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CatalogKind {
    Native {
        running: bool,
    },
    Container {
        persistence: ContainerPersistence,
        running: Option<RunningContainer>,
    },
}

/// One launchable/toggleable entry exposed in CranOS's VR hand-menu catalog.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CatalogItem {
    pub id: String,
    pub title: String,
    pub detail: String,
    pub kind: CatalogKind,
}

/// Resolved container lifecycle command validated against live catalog & surface state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContainerCommand {
    LaunchSaved(usize),
    LaunchTemporary(usize),
    Focus(Binding),
    Stop(Binding),
}

impl CatalogItem {
    /// Human-readable status detail for a containerized application entry.
    pub const fn container_detail(
        persistence: ContainerPersistence,
        running: Option<RunningContainer>,
    ) -> &'static str {
        match (running, persistence) {
            (Some(RunningContainer { saved: true, .. }), _) => "Running (Saved home)",
            (Some(RunningContainer { saved: false, .. }), _) => {
                "Running (Temporary - changes discarded on stop)"
            }
            (None, ContainerPersistence::SavedAvailable) => "Saved home available",
            (None, ContainerPersistence::SavedInUse) => "Saved home in use - Temporary available",
            (None, ContainerPersistence::TemporaryOnly) => {
                "Temporary only (bind home in System -> Storage)"
            }
        }
    }

    /// Writes a generation-checked binding subject (`binding:<instance>:<surface>`) directly into
    /// `out` without allocating when `out` has capacity.
    pub fn write_binding_subject_into(binding: Binding, out: &mut String) {
        out.clear();
        out.push_str("binding:");
        crate::notices::push_u64_dec(out, binding.instance);
        out.push(':');
        crate::notices::push_u64_dec(out, binding.surface);
    }

    /// Formats a generation-checked binding subject (`binding:<instance>:<surface>`).
    pub fn format_binding_subject(binding: Binding) -> String {
        let mut out = String::with_capacity(32);
        Self::write_binding_subject_into(binding, &mut out);
        out
    }

    /// Parses a generation-checked binding subject (`binding:<instance>:<surface>`).
    pub fn parse_binding_subject(subject: &str) -> Option<Binding> {
        let rest = subject.strip_prefix("binding:")?;
        let (inst, surf) = rest.split_once(':')?;
        let instance = inst.parse::<u64>().ok()?;
        let surface = surf.parse::<u64>().ok()?;
        (surface != 0).then_some(Binding { instance, surface })
    }

    /// Returns the `LINUX.CFG` catalog index encoded in a container item ID (`"linux:<idx>"`).
    pub fn container_index(&self) -> Option<usize> {
        Self::parse_container_index(&self.id)
    }

    fn parse_container_index(subject: &str) -> Option<usize> {
        subject.strip_prefix("linux:")?.parse::<usize>().ok()
    }

    /// Validates a VR lobby container action against live catalog state:
    /// - `cranos.open` (`linux:<idx>`) only launches a saved session when its saved home is free;
    ///   it never silently downgrades to Temporary and never acts as Focus.
    /// - `cranos.open_temp` (`linux:<idx>`) explicitly requests a Temporary session.
    /// - `cranos.focus` / `cranos.close` (`binding:<instance>:<surface>`) require an exact live
    ///   binding match and fail with `BridgeStatus::StaleWindow` after exit or restart.
    pub fn resolve_container_action(
        action: &str,
        subject: &str,
        catalog: &[CatalogItem],
    ) -> Result<ContainerCommand, BridgeStatus> {
        match action {
            "cranos.open" => {
                let idx = Self::parse_container_index(subject).ok_or(BridgeStatus::Invalid)?;
                let mut found = false;
                let mut saved_available = false;
                for item in catalog {
                    if item.id == subject
                        && let CatalogKind::Container { persistence, .. } = item.kind
                    {
                        found = true;
                        if persistence == ContainerPersistence::SavedAvailable {
                            saved_available = true;
                        }
                    }
                }
                if !found {
                    return Err(BridgeStatus::Invalid);
                }
                if !saved_available {
                    return Err(BridgeStatus::Denied);
                }
                Ok(ContainerCommand::LaunchSaved(idx))
            }
            "cranos.open_temp" => {
                let idx = Self::parse_container_index(subject).ok_or(BridgeStatus::Invalid)?;
                let exists = catalog.iter().any(|item| {
                    item.id == subject && matches!(item.kind, CatalogKind::Container { .. })
                });
                if !exists {
                    return Err(BridgeStatus::Invalid);
                }
                Ok(ContainerCommand::LaunchTemporary(idx))
            }
            "cranos.focus" => {
                let binding = Self::parse_binding_subject(subject).ok_or(BridgeStatus::Invalid)?;
                let live = catalog.iter().any(|item| {
                    matches!(
                        item.kind,
                        CatalogKind::Container {
                            running: Some(r),
                            ..
                        } if r.binding == binding
                    )
                });
                if !live {
                    return Err(BridgeStatus::StaleWindow);
                }
                Ok(ContainerCommand::Focus(binding))
            }
            "cranos.close" => {
                let binding = Self::parse_binding_subject(subject).ok_or(BridgeStatus::Invalid)?;
                let live = catalog.iter().any(|item| {
                    matches!(
                        item.kind,
                        CatalogKind::Container {
                            running: Some(r),
                            ..
                        } if r.binding == binding
                    )
                });
                if !live {
                    return Err(BridgeStatus::StaleWindow);
                }
                Ok(ContainerCommand::Stop(binding))
            }
            _ => Err(BridgeStatus::Invalid),
        }
    }

    /// Resolves the verified container item owning the active VR session so the top-level
    /// `Active VR Session` card never exposes a Stop button for unrelated parallel containers.
    pub fn active_vr_stop_target(
        catalog: &[CatalogItem],
        game_owner: Option<Binding>,
    ) -> Option<(&CatalogItem, Binding)> {
        let owner = game_owner?;
        catalog.iter().find_map(|item| match item.kind {
            CatalogKind::Container {
                running: Some(r), ..
            } if r.binding == owner => Some((item, owner)),
            _ => None,
        })
    }

    /// Resolves a running VR-capable container strictly by its catalog entry properties
    /// (`entry.vrbus`), never by keywords in `item.title`.
    ///
    /// Prefers `preferred_vr_entry` when that VR entry is currently running, then falls back
    /// to any running container whose catalog entry declares `vrbus`.
    pub fn running_vr_container<'a>(
        catalog: &'a [CatalogItem],
        entries: &[crate::linux_app::Entry],
        preferred_vr_entry: Option<usize>,
    ) -> Option<(&'a CatalogItem, Binding)> {
        let mut fallback = None;
        for item in catalog {
            let CatalogKind::Container {
                running: Some(live),
                ..
            } = item.kind
            else {
                continue;
            };
            let Some(idx) = item.container_index() else {
                continue;
            };
            let Some(entry) = entries.get(idx) else {
                continue;
            };
            if !entry.vrbus {
                continue;
            }
            if preferred_vr_entry == Some(idx) {
                return Some((item, live.binding));
            }
            if fallback.is_none() {
                fallback = Some((item, live.binding));
            }
        }
        fallback
    }
}

// Horizontal/vertical stabilization radius in `0..=32767` normalized screen units while a VR
// pointer button is held before entering drag mode (~28 px on a 1920x1080 display). Absorbs
// 6DoF controller trigger-squeeze recoil so clicks are not cancelled by touch/drag slop.
const PRESS_STABILIZE_X: u16 = 480;
const PRESS_STABILIZE_Y: u16 = 850;

/// Capability state, generation-checked window table, and held-input safety guard for CranOS's
/// bare-metal CranVR desktop session.
pub struct HostDesktopPolicy {
    next_grant_id: u64,
    active_grant_id: Option<u64>,
    held_buttons: u8,
    held_window_pointer: Option<(u32, WindowIdentity, u8)>,
    held_modifiers: u8,
    press_anchor: Option<(u16, u16)>,
    drag_unlocked: bool,
    last_abs: Option<(u16, u16)>,
    next_window_id: u32,
    layout_gen: u64,
    windows: Vec<TrackedWindow>,
    scratch_windows: Vec<TrackedWindow>,
}

impl Default for HostDesktopPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl HostDesktopPolicy {
    pub const fn new() -> Self {
        Self {
            next_grant_id: 0,
            active_grant_id: None,
            held_buttons: 0,
            held_window_pointer: None,
            held_modifiers: 0,
            press_anchor: None,
            drag_unlocked: false,
            last_abs: None,
            next_window_id: 0,
            layout_gen: 1,
            windows: Vec::new(),
            scratch_windows: Vec::new(),
        }
    }

    pub const fn layout_gen(&self) -> u64 {
        self.layout_gen
    }

    pub const fn active_grant(&self) -> Option<u64> {
        self.active_grant_id
    }

    /// Grants host desktop session access under a fresh monotonic grant ID, writing any prior
    /// held-input release actions into `out` without heap allocation when `out` has capacity.
    pub fn grant_into(&mut self, out: &mut Vec<HostInputAction>) -> u64 {
        out.clear();
        self.release_all_inputs_into(out);
        self.next_grant_id = self.next_grant_id.wrapping_add(1).max(1);
        let id = self.next_grant_id;
        self.active_grant_id = Some(id);
        id
    }

    /// Grants host desktop session access under a fresh monotonic grant ID.
    /// Any previously held buttons or modifiers from an earlier session are released first.
    pub fn grant(&mut self) -> (u64, Vec<HostInputAction>) {
        let mut releases = Vec::new();
        let id = self.grant_into(&mut releases);
        (id, releases)
    }

    /// Revokes the active grant and writes release actions into `out` without allocating when `out`
    /// has capacity.
    pub fn revoke_into(&mut self, out: &mut Vec<HostInputAction>) {
        self.active_grant_id = None;
        out.clear();
        self.release_all_inputs_into(out);
    }

    /// Revokes the active grant and returns input release actions for all held buttons and
    /// modifier keys.
    pub fn revoke(&mut self) -> Vec<HostInputAction> {
        let mut releases = Vec::new();
        self.revoke_into(&mut releases);
        releases
    }

    /// Revokes only if `grant_id` matches the active grant, appending any release actions to `out`.
    pub fn revoke_matching_into(&mut self, grant_id: u64, out: &mut Vec<HostInputAction>) -> bool {
        if self.active_grant_id == Some(grant_id) {
            self.revoke_into(out);
            true
        } else {
            out.clear();
            false
        }
    }

    /// Revokes only if `grant_id` matches the active grant.
    pub fn revoke_matching(&mut self, grant_id: u64) -> (bool, Vec<HostInputAction>) {
        let mut releases = Vec::new();
        let matched = self.revoke_matching_into(grant_id, &mut releases);
        (matched, releases)
    }

    pub fn is_grant_valid(&self, grant_id: u64) -> bool {
        grant_id != 0 && self.active_grant_id == Some(grant_id)
    }

    pub fn is_active(&self) -> bool {
        self.active_grant_id.is_some()
    }

    /// Updates the visible window table from borrowed front-to-back descriptors in place,
    /// reusing existing `String` and `Vec` capacities for zero steady-state allocations.
    pub fn sync_windows_refs(&mut self, front_to_back: &[WindowDescriptorRef<'_>]) {
        self.sync_windows_iter(front_to_back.len(), |i| front_to_back[i]);
    }

    /// Updates the visible window table from front-to-back descriptors (`front_to_back[0]` is
    /// topmost). Preserves existing `window_id` for matching [`WindowIdentity`], allocates fresh
    /// monotonic IDs for newly opened windows, and retires closed windows so stale IDs fail.
    pub fn sync_windows(&mut self, front_to_back: &[WindowDescriptor]) {
        self.sync_windows_iter(front_to_back.len(), |i| {
            WindowDescriptorRef::from(&front_to_back[i])
        });
    }

    fn sync_windows_iter<'a>(
        &mut self,
        count: usize,
        get: impl Fn(usize) -> WindowDescriptorRef<'a>,
    ) {
        // Move old frame into `scratch_windows` so `self.windows` reuses prior String capacities.
        core::mem::swap(&mut self.windows, &mut self.scratch_windows);
        if self.windows.capacity() < count {
            self.windows.reserve(count - self.windows.len());
        }

        let old = &self.scratch_windows;
        let next = &mut self.windows;
        for idx in 0..count {
            let desc = get(idx);
            let existing_id = old
                .iter()
                .find(|w| w.identity == desc.identity)
                .map(|w| w.window_id);
            let window_id = existing_id
                .unwrap_or_else(|| alloc_window_id_against(&mut self.next_window_id, old));
            let occluded = (0..idx).any(|above| get(above).bounds.intersects(desc.bounds));
            if let Some(slot) = next.get_mut(idx) {
                slot.window_id = window_id;
                slot.identity = desc.identity;
                slot.title.clear();
                slot.title.push_str(desc.title);
                slot.owner.clear();
                slot.owner.push_str(desc.owner);
                slot.bounds = desc.bounds;
                slot.isolated_surface = desc.isolated_surface;
                slot.occluded = occluded;
            } else {
                next.push(TrackedWindow {
                    window_id,
                    identity: desc.identity,
                    title: String::from(desc.title),
                    owner: String::from(desc.owner),
                    bounds: desc.bounds,
                    isolated_surface: desc.isolated_surface,
                    occluded,
                });
            }
        }
        next.truncate(count);

        let changed = next.len() != old.len()
            || next.iter().zip(old.iter()).any(|(a, b)| {
                a.window_id != b.window_id
                    || a.identity != b.identity
                    || a.bounds != b.bounds
                    || a.occluded != b.occluded
            });
        if let Some((wid, _, _)) = self.held_window_pointer
            && !next.iter().any(|w| w.window_id == wid)
        {
            self.held_window_pointer = None;
        }
        if changed {
            self.layout_gen = self.layout_gen.wrapping_add(1).max(1);
        }
    }

    pub fn windows(&self) -> &[TrackedWindow] {
        &self.windows
    }

    pub fn resolve_window(&self, window_id: u32) -> Option<&TrackedWindow> {
        if window_id == 0 {
            return None;
        }
        self.windows.iter().find(|w| w.window_id == window_id)
    }

    /// Validates a targeted VR window-local pointer event and writes emitted input actions into
    /// `out` without allocating when `out` has capacity.
    #[allow(clippy::too_many_arguments)]
    pub fn inject_window_pointer_into(
        &mut self,
        grant_id: u64,
        window_id: u32,
        expected_layout_gen: u64,
        local_u: f32,
        local_v: f32,
        buttons: u8,
        scroll_y: f32,
        out: &mut Vec<HostInputAction>,
    ) -> Result<(), BridgeStatus> {
        if !self.is_grant_valid(grant_id) {
            return Err(BridgeStatus::Denied);
        }
        if expected_layout_gen != self.layout_gen {
            return Err(BridgeStatus::StaleWindow);
        }
        if !local_u.is_finite() || !local_v.is_finite() || !scroll_y.is_finite() {
            return Err(BridgeStatus::Invalid);
        }
        let (identity, bounds) = {
            let Some(win) = self.resolve_window(window_id) else {
                return Err(BridgeStatus::StaleWindow);
            };
            if win.bounds.width == 0 || win.bounds.height == 0 {
                return Err(BridgeStatus::Invalid);
            }
            (win.identity, win.bounds)
        };
        let local_x =
            (local_u.clamp(0.0, 1.0) * (bounds.width.saturating_sub(1) as f32) + 0.5) as i32;
        let local_y =
            (local_v.clamp(0.0, 1.0) * (bounds.height.saturating_sub(1) as f32) + 0.5) as i32;
        let scroll_delta = if scroll_y != 0.0 {
            let notched = (scroll_y * 3.0).clamp(-16.0, 16.0);
            if notched > 0.0 {
                (notched + 0.5).max(1.0) as i8
            } else {
                (notched - 0.5).min(-1.0) as i8
            }
        } else {
            0
        };

        out.clear();
        if let Some((prev_wid, prev_id, _)) = self.held_window_pointer
            && (prev_wid != window_id || prev_id != identity)
        {
            self.release_held_window_pointer_into(out);
        }
        out.push(HostInputAction::WindowPointerMotion {
            window_id,
            identity,
            local_x,
            local_y,
        });

        let masked = buttons & BTN_MASK;
        let prev_mask = self.held_window_pointer.map_or(0, |(_, _, m)| m);
        let changed = prev_mask ^ masked;
        for bit in 0..3u8 {
            let flag = 1u8 << bit;
            if changed & flag != 0 {
                out.push(HostInputAction::WindowPointerButton {
                    window_id,
                    identity,
                    local_x,
                    local_y,
                    button: bit,
                    pressed: (masked & flag) != 0,
                });
            }
        }
        self.held_window_pointer = if masked != 0 {
            Some((window_id, identity, masked))
        } else {
            None
        };

        if scroll_delta != 0 {
            out.push(HostInputAction::WindowPointerWheel {
                window_id,
                identity,
                scroll_delta,
            });
        }
        Ok(())
    }

    /// Validates a targeted VR window-local pointer event against the live window's identity,
    /// current bounds, and `expected_layout_gen` so stale clicks after a move, remap, or close
    /// fail with [`BridgeStatus::StaleWindow`], emitting only edge-driven button transitions.
    #[allow(clippy::too_many_arguments)]
    pub fn inject_window_pointer(
        &mut self,
        grant_id: u64,
        window_id: u32,
        expected_layout_gen: u64,
        local_u: f32,
        local_v: f32,
        buttons: u8,
        scroll_y: f32,
    ) -> Result<Vec<HostInputAction>, BridgeStatus> {
        let mut actions = Vec::new();
        self.inject_window_pointer_into(
            grant_id,
            window_id,
            expected_layout_gen,
            local_u,
            local_v,
            buttons,
            scroll_y,
            &mut actions,
        )?;
        Ok(actions)
    }

    /// Releases any held targeted-window pointer buttons for `window_id` into `out` without
    /// allocating when `out` has capacity.
    pub fn release_window_pointer_into(
        &mut self,
        grant_id: u64,
        window_id: u32,
        out: &mut Vec<HostInputAction>,
    ) -> Result<(), BridgeStatus> {
        if !self.is_grant_valid(grant_id) {
            return Err(BridgeStatus::Denied);
        }
        out.clear();
        if self
            .held_window_pointer
            .is_some_and(|(wid, _, _)| wid == window_id)
        {
            self.release_held_window_pointer_into(out);
        }
        Ok(())
    }

    /// Releases any held targeted-window pointer buttons for `window_id` (e.g. when a VR ray
    /// leaves a lifted window panel while a trigger was held).
    pub fn release_window_pointer(
        &mut self,
        grant_id: u64,
        window_id: u32,
    ) -> Result<Vec<HostInputAction>, BridgeStatus> {
        let mut actions = Vec::new();
        self.release_window_pointer_into(grant_id, window_id, &mut actions)?;
        Ok(actions)
    }

    /// Translates one normalized VR pointer update into `out` without allocating when `out` has
    /// capacity.
    #[allow(clippy::too_many_arguments)]
    pub fn inject_mouse_into(
        &mut self,
        grant_id: u64,
        hit: bool,
        u: f32,
        v: f32,
        buttons: u8,
        scroll_y: f32,
        out: &mut Vec<HostInputAction>,
    ) -> Result<(), BridgeStatus> {
        if !self.is_grant_valid(grant_id) {
            return Err(BridgeStatus::Denied);
        }
        if hit && (!u.is_finite() || !v.is_finite()) {
            return Err(BridgeStatus::Invalid);
        }
        out.clear();
        self.release_held_window_pointer_into(out);
        if !hit {
            self.release_mouse_buttons_into(out);
            return Ok(());
        }
        let x = (u.clamp(0.0, 1.0) * 32767.0 + 0.5) as u16;
        let y = (v.clamp(0.0, 1.0) * 32767.0 + 0.5) as u16;

        let masked = buttons & BTN_MASK;
        let was_held = self.held_buttons;
        let changed = was_held ^ masked;

        let emit_button_changes = |dst: &mut Vec<HostInputAction>| {
            for bit in 0..3u8 {
                let flag = 1u8 << bit;
                if changed & flag != 0 {
                    dst.push(HostInputAction::MouseButton {
                        button: bit,
                        pressed: masked & flag != 0,
                    });
                }
            }
        };

        if was_held == 0 && masked != 0 {
            // Fresh button press: move to press location, pin anchor, then press.
            out.push(HostInputAction::MouseAbs { x, y });
            self.last_abs = Some((x, y));
            self.press_anchor = Some((x, y));
            self.drag_unlocked = false;
            emit_button_changes(out);
        } else if was_held != 0 && masked != 0 {
            // Button held: absorb trigger-squeeze ray recoil inside stabilization radius;
            // unlock smooth 1:1 dragging as soon as the pointer moves past it.
            if !self.drag_unlocked
                && let Some((ax, ay)) = self.press_anchor
                && (x.abs_diff(ax) > PRESS_STABILIZE_X || y.abs_diff(ay) > PRESS_STABILIZE_Y)
            {
                self.drag_unlocked = true;
            }
            if self.drag_unlocked {
                out.push(HostInputAction::MouseAbs { x, y });
                self.last_abs = Some((x, y));
            }
            emit_button_changes(out);
        } else if was_held != 0 && masked == 0 {
            // Final release: if still within click stabilization, release at the pinned
            // press anchor first so clicks never cancel on recoil, then move to `(x, y)`.
            if self.drag_unlocked {
                out.push(HostInputAction::MouseAbs { x, y });
                self.last_abs = Some((x, y));
                emit_button_changes(out);
            } else {
                emit_button_changes(out);
                if self.last_abs != Some((x, y)) {
                    out.push(HostInputAction::MouseAbs { x, y });
                    self.last_abs = Some((x, y));
                }
            }
            self.press_anchor = None;
            self.drag_unlocked = false;
        } else {
            out.push(HostInputAction::MouseAbs { x, y });
            self.last_abs = Some((x, y));
        }
        self.held_buttons = masked;

        if scroll_y.is_finite() && scroll_y != 0.0 {
            let notched = (scroll_y * 3.0).clamp(-16.0, 16.0);
            let delta = if notched > 0.0 {
                (notched + 0.5).max(1.0) as i8
            } else {
                (notched - 0.5).min(-1.0) as i8
            };
            if delta != 0 {
                out.push(HostInputAction::MouseWheel { delta });
            }
        }
        Ok(())
    }

    /// Translates one normalized VR pointer update into safe host input actions.
    /// Rejects calls without an active grant. When `hit` is `false`, releases all held buttons.
    pub fn inject_mouse(
        &mut self,
        grant_id: u64,
        hit: bool,
        u: f32,
        v: f32,
        buttons: u8,
        scroll_y: f32,
    ) -> Result<Vec<HostInputAction>, BridgeStatus> {
        let mut actions = Vec::new();
        self.inject_mouse_into(grant_id, hit, u, v, buttons, scroll_y, &mut actions)?;
        Ok(actions)
    }

    pub fn set_modifiers(
        &mut self,
        grant_id: u64,
        modifiers: u8,
    ) -> Result<Option<HostInputAction>, BridgeStatus> {
        if !self.is_grant_valid(grant_id) {
            return Err(BridgeStatus::Denied);
        }
        let masked = modifiers & (MOD_SHIFT | MOD_CTRL | MOD_ALT | MOD_META);
        if masked == self.held_modifiers {
            return Ok(None);
        }
        self.held_modifiers = masked;
        Ok(Some(HostInputAction::Modifiers {
            shift: masked & MOD_SHIFT != 0,
            ctrl: masked & MOD_CTRL != 0,
            alt: masked & MOD_ALT != 0,
            meta: masked & MOD_META != 0,
        }))
    }

    /// Releases all held mouse buttons and modifier keys for `grant_id` into `out` without
    /// allocating when `out` has capacity.
    pub fn release_inputs_into(
        &mut self,
        grant_id: u64,
        out: &mut Vec<HostInputAction>,
    ) -> Result<(), BridgeStatus> {
        if !self.is_grant_valid(grant_id) {
            return Err(BridgeStatus::Denied);
        }
        out.clear();
        self.release_all_inputs_into(out);
        Ok(())
    }

    pub fn release_inputs(&mut self, grant_id: u64) -> Result<Vec<HostInputAction>, BridgeStatus> {
        let mut actions = Vec::new();
        self.release_inputs_into(grant_id, &mut actions)?;
        Ok(actions)
    }

    /// Writes compact JSON diagnostics describing the current policy state into `out` without
    /// heap allocation when `out` has capacity.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        out.push_str("{\"granted\":");
        out.push_str(if self.active_grant_id.is_some() {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"grant_id\":");
        crate::notices::push_u64_dec(out, self.active_grant_id.unwrap_or(0));
        out.push_str(",\"layout_gen\":");
        crate::notices::push_u64_dec(out, self.layout_gen);
        out.push_str(",\"windows\":");
        crate::notices::push_u64_dec(out, self.windows.len() as u64);
        out.push_str(",\"held_buttons\":");
        crate::notices::push_u64_dec(out, u64::from(self.held_buttons));
        out.push_str(",\"held_modifiers\":");
        crate::notices::push_u64_dec(out, u64::from(self.held_modifiers));
        out.push('}');
    }

    fn release_mouse_buttons_into(&mut self, out: &mut Vec<HostInputAction>) {
        let held = self.held_buttons;
        self.press_anchor = None;
        self.drag_unlocked = false;
        if held != 0 {
            for bit in 0..3u8 {
                if held & (1u8 << bit) != 0 {
                    out.push(HostInputAction::MouseButton {
                        button: bit,
                        pressed: false,
                    });
                }
            }
            self.held_buttons = 0;
        }
    }

    fn release_held_window_pointer_into(&mut self, out: &mut Vec<HostInputAction>) {
        if let Some((window_id, identity, held)) = self.held_window_pointer.take() {
            for bit in 0..3u8 {
                if held & (1u8 << bit) != 0 {
                    out.push(HostInputAction::WindowPointerButton {
                        window_id,
                        identity,
                        local_x: 0,
                        local_y: 0,
                        button: bit,
                        pressed: false,
                    });
                }
            }
        }
    }

    fn release_all_inputs_into(&mut self, out: &mut Vec<HostInputAction>) {
        self.last_abs = None;
        self.release_mouse_buttons_into(out);
        self.release_held_window_pointer_into(out);
        if self.held_modifiers != 0 {
            self.held_modifiers = 0;
            out.push(HostInputAction::Modifiers {
                shift: false,
                ctrl: false,
                alt: false,
                meta: false,
            });
        }
    }
}

fn alloc_window_id_against(next_id: &mut u32, existing: &[TrackedWindow]) -> u32 {
    loop {
        *next_id = next_id.wrapping_add(1);
        let cand = *next_id;
        if cand != 0 && !existing.iter().any(|w| w.window_id == cand) {
            return cand;
        }
    }
}

/// Validates and copies a cropped rectangle from a tightly packed 32-bit display snapshot into
/// `dst`, enforcing strict bounds and integer overflow checks.
pub fn copy_packed_rect(
    src: &[u32],
    src_w: u32,
    src_h: u32,
    rect: DisplayRectPx,
    dst: &mut [u8],
) -> Result<usize, BridgeStatus> {
    if rect.width == 0 || rect.height == 0 {
        return Err(BridgeStatus::Invalid);
    }
    let src_px = (src_w as usize)
        .checked_mul(src_h as usize)
        .ok_or(BridgeStatus::Invalid)?;
    if src.len() < src_px {
        return Err(BridgeStatus::Invalid);
    }
    let rx_end = rect
        .x
        .checked_add(rect.width)
        .ok_or(BridgeStatus::Invalid)?;
    let ry_end = rect
        .y
        .checked_add(rect.height)
        .ok_or(BridgeStatus::Invalid)?;
    if rx_end > src_w || ry_end > src_h {
        return Err(BridgeStatus::Invalid);
    }
    let row_bytes = (rect.width as usize)
        .checked_mul(4)
        .ok_or(BridgeStatus::Invalid)?;
    let total_bytes = row_bytes
        .checked_mul(rect.height as usize)
        .ok_or(BridgeStatus::Invalid)?;
    if total_bytes > MAX_SNAPSHOT_BYTES {
        return Err(BridgeStatus::Invalid);
    }
    if dst.len() < total_bytes {
        return Err(BridgeStatus::BufferTooSmall);
    }
    for row in 0..rect.height as usize {
        let src_start = (rect.y as usize + row) * (src_w as usize) + (rect.x as usize);
        let src_row = &src[src_start..src_start + rect.width as usize];
        let dst_start = row * row_bytes;
        let (dst_chunks, _) = dst[dst_start..dst_start + row_bytes].as_chunks_mut::<4>();
        for (dst_px, &px) in dst_chunks.iter_mut().zip(src_row.iter()) {
            *dst_px = px.to_le_bytes();
        }
    }
    Ok(total_bytes)
}
