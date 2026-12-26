//! In-kernel bare-metal Host Desktop provider for CranOS's native CranVR host.
//!
//! Exposes CranOS's own desktop (`fb.rs` double-buffered completed snapshots), generation-checked
//! native + live-guest windows (`desktop.rs`, `live_window.rs`), safe input injection (`input.rs`),
//! catalog launch/close actions, and desktop toast notifications directly in-process to
//! `cranos-kernel`. No Linux VM or game guest receives host desktop capture or input authority.

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::desktop_host_openai_hotpath::{
    CatalogReply, LiveContainerView, WindowDescRefBuf, clamp_window_rect_px,
    resolve_container_action_direct, truncate_utf8_chars_slice, write_catalog_action_reply_into,
};
use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::host_desktop::{
    BridgeStatus, CatalogItem, CatalogKind, ContainerCommand, ContainerPersistence,
    DesktopPixelFormat, DisplayRectPx, HostDesktopPolicy, HostInputAction, RunningContainer,
    TrackedWindow, WindowDescriptorRef, WindowIdentity, MAX_KEY_TEXT_BYTES, MAX_NOTIFY_BYTES,
    MAX_SNAPSHOT_BYTES, MOD_ALT, MOD_CTRL, MOD_SHIFT,
};
use cranos_runtime::linux_app;
use cranos_runtime::openai_sse::push_u64_dec;
use cranos_runtime::surface::Binding;

use crate::desktop::{ALL_APPS, AppId, TOP_BAR_H, WinRect};
use crate::fb::{self, SnapshotRead};
use crate::input::{self, InputEvent, KeyCode};
use crate::live_window::{self, LiveSurfaceCapture};
use crate::sync::SpinMutex;
use crate::ui::{UiAction, UiShared};

const MAX_PENDING_ACTIONS: usize = 32;

/// Metadata for a captured bare-metal desktop or isolated window snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapturedFrameMeta {
    pub content_seq: u64,
    pub width: u32,
    pub height: u32,
    pub stride_bytes: u32,
    pub pixel_format: DesktopPixelFormat,
    pub cursor_in_video: bool,
    pub byte_len: usize,
}

/// Snapshot of CranOS's bare-metal desktop geometry, windows, and app catalog.
#[derive(Clone, Debug)]
pub struct DesktopStateView {
    pub width: u32,
    pub height: u32,
    pub layout_gen: u64,
    pub windows: Vec<TrackedWindow>,
}

enum PendingBridgeAction {
    FocusNative { app: AppId, open_gen: u64 },
    FocusLiveSurface(Binding),
    CloseLiveSurface(Binding),
    Ui(UiAction),
    Toast(String),
}

fn container_persistence(
    entries: &[linux_app::Entry],
    live_surfaces: &[live_window::LiveSurfaceInfo],
    idx: usize,
    entry: &linux_app::Entry,
) -> ContainerPersistence {
    if !entry.has_persistent_home() {
        ContainerPersistence::TemporaryOnly
    } else if live_surfaces.iter().any(|s| {
        s.saved
            && s.app_index
                .is_some_and(|app| linux_app::saved_home_conflict(entries, app, idx))
    }) {
        ContainerPersistence::SavedInUse
    } else {
        ContainerPersistence::SavedAvailable
    }
}

fn push_linux_catalog_id(idx: usize) -> String {
    let mut id = String::with_capacity(12);
    id.push_str("linux:");
    push_u64_dec(&mut id, idx as u64);
    id
}

fn build_container_catalog(
    entries: &[linux_app::Entry],
    live_surfaces: &[live_window::LiveSurfaceInfo],
) -> Vec<CatalogItem> {
    let mut items = Vec::with_capacity(entries.len());
    for (idx, entry) in entries.iter().enumerate() {
        let persistence = container_persistence(entries, live_surfaces, idx, entry);
        let mut emitted = false;
        for surf in live_surfaces.iter().filter(|s| s.app_index == Some(idx)) {
            emitted = true;
            let running = Some(RunningContainer {
                binding: surf.binding,
                saved: surf.saved,
            });
            items.push(CatalogItem {
                id: push_linux_catalog_id(idx),
                title: entry.label.clone(),
                detail: String::from(CatalogItem::container_detail(persistence, running)),
                kind: CatalogKind::Container {
                    persistence,
                    running,
                },
            });
        }
        if !emitted {
            items.push(CatalogItem {
                id: push_linux_catalog_id(idx),
                title: entry.label.clone(),
                detail: String::from(CatalogItem::container_detail(persistence, None)),
                kind: CatalogKind::Container {
                    persistence,
                    running: None,
                },
            });
        }
    }
    items
}

/// Zero-allocation exact equality check between the live catalog inputs and `existing` so
/// 60–120 Hz BSP desktop ticks skip rebuilding `st.catalog` when no app or container changed.
fn catalog_matches_live(
    existing: &[CatalogItem],
    native_open_mask: u32,
    entries: &[linux_app::Entry],
    live_surfaces: &[live_window::LiveSurfaceInfo],
) -> bool {
    let mut pos = 0usize;
    for app in ALL_APPS {
        if app == AppId::Guest {
            continue;
        }
        let Some(cur) = existing.get(pos) else {
            return false;
        };
        let running = (native_open_mask & (1u32 << app.index())) != 0;
        if cur.kind != (CatalogKind::Native { running }) || cur.id != app.native_catalog_id() {
            return false;
        }
        pos += 1;
    }
    for (idx, entry) in entries.iter().enumerate() {
        let persistence = container_persistence(entries, live_surfaces, idx, entry);
        let mut emitted = false;
        for surf in live_surfaces.iter().filter(|s| s.app_index == Some(idx)) {
            emitted = true;
            let running = Some(RunningContainer {
                binding: surf.binding,
                saved: surf.saved,
            });
            let Some(cur) = existing.get(pos) else {
                return false;
            };
            if cur.title != entry.label
                || cur.kind
                    != (CatalogKind::Container {
                        persistence,
                        running,
                    })
            {
                return false;
            }
            pos += 1;
        }
        if !emitted {
            let Some(cur) = existing.get(pos) else {
                return false;
            };
            if cur.title != entry.label
                || cur.kind
                    != (CatalogKind::Container {
                        persistence,
                        running: None,
                    })
            {
                return false;
            }
            pos += 1;
        }
    }
    pos == existing.len()
}

struct BspSyncScratch {
    visible: Vec<(AppId, WinRect)>,
    emitted_live: Vec<Binding>,
}

impl BspSyncScratch {
    const fn new() -> Self {
        Self {
            visible: Vec::new(),
            emitted_live: Vec::new(),
        }
    }
}

static BSP_SCRATCH: SpinMutex<BspSyncScratch> = SpinMutex::new(BspSyncScratch::new());

struct BridgeState {
    policy: HostDesktopPolicy,
    catalog: Vec<CatalogItem>,
    pending: Vec<PendingBridgeAction>,
    snapshots_served: u64,
    snapshots_unchanged: u64,
    denied_calls: u64,
    mouse_packets: u64,
    mouse_button_downs: u64,
    mouse_button_ups: u64,
    last_buttons: u8,
}

impl BridgeState {
    const fn new() -> Self {
        Self {
            policy: HostDesktopPolicy::new(),
            catalog: Vec::new(),
            pending: Vec::new(),
            snapshots_served: 0,
            snapshots_unchanged: 0,
            denied_calls: 0,
            mouse_packets: 0,
            mouse_button_downs: 0,
            mouse_button_ups: 0,
            last_buttons: 0,
        }
    }

    /// The headset has access to the windows. Behind the lock screen nobody has it, because another
    /// person can take the headset too. The picture of the screen then shows the lock screen.
    fn grants(&self, grant_id: u64) -> bool {
        !crate::lock_screen::is_shown() && self.policy.is_grant_valid(grant_id)
    }

    fn push_pending(&mut self, action: PendingBridgeAction) {
        if self.pending.len() < MAX_PENDING_ACTIONS {
            self.pending.push(action);
            PENDING_HINT.store(true, Ordering::Release);
        }
    }
}

static BRIDGE: SpinMutex<BridgeState> = SpinMutex::new(BridgeState::new());
static GRANT_ACTIVE_HINT: AtomicBool = AtomicBool::new(false);
static PENDING_HINT: AtomicBool = AtomicBool::new(false);

fn emit_input_actions(actions: &[HostInputAction]) {
    if crate::lock_screen::is_shown() {
        return;
    }
    for &action in actions {
        match action {
            HostInputAction::MouseAbs { x, y } => {
                input::push(InputEvent::MouseAbs { x, y });
            }
            HostInputAction::MouseButton { button, pressed } => {
                input::push(InputEvent::MouseButton { button, pressed });
            }
            HostInputAction::MouseWheel { delta } => {
                input::push(InputEvent::MouseWheel { delta });
            }
            HostInputAction::Modifiers {
                shift,
                ctrl,
                alt,
                meta,
            } => {
                input::push(InputEvent::ModifiersChanged {
                    shift,
                    ctrl,
                    alt,
                    meta,
                });
            }
            HostInputAction::WindowPointerMotion {
                identity,
                local_x,
                local_y,
                ..
            } => {
                if let WindowIdentity::HostWindow(host_id) = identity {
                    live_window::pointer_v2_targeted_motion(host_id, local_x, local_y);
                }
            }
            HostInputAction::WindowPointerButton {
                identity,
                button,
                pressed,
                ..
            } => {
                if let WindowIdentity::HostWindow(host_id) = identity
                    && live_window::pointer_v2_targeted_button(host_id, button, pressed)
                    && pressed
                {
                    BRIDGE
                        .lock()
                        .push_pending(PendingBridgeAction::Ui(UiAction::WinOpen(AppId::Guest)));
                }
            }
            HostInputAction::WindowPointerWheel {
                identity,
                scroll_delta,
                ..
            } => {
                if let WindowIdentity::HostWindow(host_id) = identity {
                    live_window::pointer_v2_targeted_wheel(host_id, scroll_delta);
                }
            }
        }
    }
}

/// Grants bare-metal host desktop capture and input access under a fresh monotonic grant ID,
/// enabling double-buffered completed snapshot publication.
pub fn grant_host_desktop() -> u64 {
    let (grant_id, releases) = {
        let mut st = BRIDGE.lock();
        st.policy.grant()
    };
    emit_input_actions(&releases);
    GRANT_ACTIVE_HINT.store(true, Ordering::Release);
    fb::set_desktop_snapshot_enabled(true);
    fb::sync_initial_desktop_snapshot_on_bsp();
    crate::kprintln!("[desktop-bridge] granted bare-metal desktop session (grant_id={grant_id})");
    grant_id
}

/// Revokes host desktop capture and input access immediately, releasing any held mouse buttons
/// or modifier keys and disabling snapshot publication copies.
pub fn revoke_host_desktop() {
    let (was_active, releases) = {
        let mut st = BRIDGE.lock();
        let active = st.policy.is_active();
        let rel = st.policy.revoke();
        st.pending.clear();
        (active, rel)
    };
    GRANT_ACTIVE_HINT.store(false, Ordering::Release);
    fb::set_desktop_snapshot_enabled(false);
    emit_input_actions(&releases);
    if was_active {
        crate::kprintln!("[desktop-bridge] revoked bare-metal desktop session");
    }
}

/// Diagnostic JSON status for `/vr/desktop/status`.
pub fn status_json() -> String {
    let st = BRIDGE.lock();
    let grant = st.policy.active_grant().unwrap_or(0);
    let cursor = fb::cursor_snapshot();
    let mut out = String::with_capacity(280);
    out.push_str("{\"granted\":");
    out.push_str(if grant != 0 { "true" } else { "false" });
    out.push_str(",\"grant_id\":");
    push_u64_dec(&mut out, grant);
    out.push_str(",\"content_seq\":");
    push_u64_dec(&mut out, fb::content_seq());
    out.push_str(",\"cursor_seq\":");
    push_u64_dec(&mut out, cursor.seq);
    out.push_str(",\"windows\":");
    push_u64_dec(&mut out, st.policy.windows().len() as u64);
    out.push_str(",\"snapshots_served\":");
    push_u64_dec(&mut out, st.snapshots_served);
    out.push_str(",\"snapshots_unchanged\":");
    push_u64_dec(&mut out, st.snapshots_unchanged);
    out.push_str(",\"denied_calls\":");
    push_u64_dec(&mut out, st.denied_calls);
    out.push_str(",\"mouse_packets\":");
    push_u64_dec(&mut out, st.mouse_packets);
    out.push_str(",\"mouse_button_downs\":");
    push_u64_dec(&mut out, st.mouse_button_downs);
    out.push_str(",\"mouse_button_ups\":");
    push_u64_dec(&mut out, st.mouse_button_ups);
    out.push_str(",\"last_buttons\":");
    push_u64_dec(&mut out, st.last_buttons as u64);
    out.push('}');
    out
}

/// Runs on BSP once per desktop loop iteration:
/// 1. Drains pending focus/catalog/toast actions requested by bare-metal CranVR.
/// 2. Syncs generation-checked native + live-guest window descriptors and catalog entries when a
///    host desktop session grant is active (zero work when inactive).
pub fn sync_on_bsp(shared: &mut UiShared) -> bool {
    let grant_active = GRANT_ACTIVE_HINT.load(Ordering::Acquire);
    let has_pending = PENDING_HINT.swap(false, Ordering::AcqRel);
    if !grant_active && !has_pending {
        return false;
    }
    if grant_active {
        fb::sync_initial_desktop_snapshot_on_bsp();
    }

    let mut changed = false;
    if has_pending {
        let pending: Vec<PendingBridgeAction> = {
            let mut st = BRIDGE.lock();
            core::mem::take(&mut st.pending)
        };
        let now = crate::cpu::now_nanos();
        for action in pending {
            match action {
                PendingBridgeAction::FocusNative { app, open_gen } => {
                    let w = shared.desktop.windows[app.index()];
                    if w.open && w.open_gen == open_gen {
                        shared.desktop.open_or_focus(app);
                        changed = true;
                    }
                }
                PendingBridgeAction::FocusLiveSurface(binding) => {
                    if live_window::focus_live_surface(binding) {
                        shared.desktop.open_or_focus(AppId::Guest);
                        changed = true;
                    }
                }
                PendingBridgeAction::CloseLiveSurface(binding) => {
                    let remaining_other = live_window::list_live_surfaces()
                        .iter()
                        .any(|s| s.binding != binding);
                    if live_window::close_binding(binding) {
                        if !remaining_other {
                            shared.desktop.close(AppId::Guest);
                        }
                        changed = true;
                    }
                }
                PendingBridgeAction::Ui(ui_action) => {
                    shared.actions.push(ui_action);
                    changed = true;
                }
                PendingBridgeAction::Toast(msg) => {
                    shared.desktop.show_toast(msg, now);
                    changed = true;
                }
            }
        }
    }
    if !grant_active {
        if changed {
            shared.notify();
        }
        return changed;
    }

    let (disp_w, disp_h) = fb::screen_dims();
    if disp_w == 0 || disp_h == 0 {
        return changed;
    }
    let live_surfaces = live_window::list_live_surfaces();
    let v2_windows = live_window::v2_host_windows_for_bridge();
    let mut scratch_guard = BSP_SCRATCH.lock();
    let scratch = &mut *scratch_guard;
    shared.desktop.visible_rects_into(&mut scratch.visible);
    scratch.emitted_live.clear();
    let mut descs = WindowDescRefBuf::new();

    for (host_id, binding, title, rect) in &v2_windows {
        scratch.emitted_live.push(*binding);
        let Some(bounds) = clamp_window_rect_px(rect.x, rect.y, rect.w, rect.h, TOP_BAR_H, disp_w, disp_h) else {
            continue;
        };
        descs.push(WindowDescriptorRef {
            identity: WindowIdentity::HostWindow(*host_id),
            title: title.as_str(),
            owner: "Linux",
            bounds,
            isolated_surface: true,
        });
    }
    for &(app, rect) in scratch.visible.iter().rev() {
        let Some(bounds) = clamp_window_rect_px(rect.x, rect.y, rect.w, rect.h, TOP_BAR_H, disp_w, disp_h) else {
            continue;
        };
        if app == AppId::Guest {
            let common = live_window::common_binding();
            if let Some(fg) = live_surfaces.iter().find(|live| Some(live.binding) == common)
                && !scratch.emitted_live.contains(&fg.binding)
            {
                scratch.emitted_live.push(fg.binding);
                descs.push(WindowDescriptorRef {
                    identity: WindowIdentity::LiveSurface(fg.binding),
                    title: fg.title.as_str(),
                    owner: "Linux",
                    bounds,
                    isolated_surface: true,
                });
            }
            continue;
        }
        let open_gen = shared.desktop.windows[app.index()].open_gen;
        if open_gen == 0 {
            continue;
        }
        descs.push(WindowDescriptorRef {
            identity: WindowIdentity::Native {
                app_index: app.index() as u8,
                open_gen,
            },
            title: app.title(),
            owner: "CranOS",
            bounds,
            isolated_surface: false,
        });
    }

    for surf in &live_surfaces {
        if scratch.emitted_live.contains(&surf.binding) {
            continue;
        }
        let bw = surf.size.0.min(disp_w);
        let bh = surf.size.1.min(disp_h);
        descs.push(WindowDescriptorRef {
            identity: WindowIdentity::LiveSurface(surf.binding),
            title: surf.title.as_str(),
            owner: "Linux",
            bounds: DisplayRectPx {
                x: 0,
                y: TOP_BAR_H as u32,
                width: bw.max(1),
                height: bh.max(1),
            },
            isolated_surface: true,
        });
    }

    let mut native_open_mask = 0u32;
    for app in ALL_APPS {
        if app != AppId::Guest && shared.desktop.windows[app.index()].open {
            native_open_mask |= 1u32 << app.index();
        }
    }
    let entries = live_window::catalog();

    let mut st = BRIDGE.lock();
    st.policy.sync_windows_refs(descs.as_slice());
    if !catalog_matches_live(&st.catalog, native_open_mask, &entries, &live_surfaces) {
        let mut catalog = Vec::with_capacity(ALL_APPS.len() - 1 + entries.len());
        for app in ALL_APPS {
            if app == AppId::Guest {
                continue;
            }
            let running = (native_open_mask & (1u32 << app.index())) != 0;
            catalog.push(CatalogItem {
                id: String::from(app.native_catalog_id()),
                title: String::from(app.title()),
                detail: String::from(app.summary()),
                kind: CatalogKind::Native { running },
            });
        }
        catalog.extend(build_container_catalog(&entries, &live_surfaces));
        st.catalog = catalog;
    }
    drop(st);
    drop(descs);
    drop(scratch_guard);
    if changed {
        shared.notify();
    }
    changed
}

/// Returns the current desktop state, windows, cursor, and app catalog for an active grant.
pub fn state_snapshot(grant_id: u64) -> Result<DesktopStateView, BridgeStatus> {
    let mut st = BRIDGE.lock();
    if !st.grants(grant_id) {
        st.denied_calls = st.denied_calls.wrapping_add(1);
        return Err(BridgeStatus::Denied);
    }
    let (width, height) = fb::screen_dims();
    Ok(DesktopStateView {
        width,
        height,
        layout_gen: st.policy.layout_gen(),
        windows: st.policy.windows().to_vec(),
    })
}

/// Focuses a generation-checked native CranOS or live guest window; rejects stale IDs.
pub fn focus_window(grant_id: u64, window_id: u32) -> Result<(), BridgeStatus> {
    let identity = {
        let mut st = BRIDGE.lock();
        if !st.grants(grant_id) {
            st.denied_calls = st.denied_calls.wrapping_add(1);
            return Err(BridgeStatus::Denied);
        }
        st.policy
            .resolve_window(window_id)
            .map(|w| w.identity)
            .ok_or(BridgeStatus::StaleWindow)?
    };
    match identity {
        WindowIdentity::LiveSurface(binding) => {
            if live_window::focus_live_surface(binding) {
                BRIDGE
                    .lock()
                    .push_pending(PendingBridgeAction::Ui(UiAction::WinOpen(AppId::Guest)));
                Ok(())
            } else {
                Err(BridgeStatus::StaleWindow)
            }
        }
        WindowIdentity::HostWindow(host_id) => choose_guest_window(host_id),
        WindowIdentity::Native {
            app_index,
            open_gen,
        } => {
            let Some(&app) = ALL_APPS.get(app_index as usize) else {
                return Err(BridgeStatus::StaleWindow);
            };
            BRIDGE
                .lock()
                .push_pending(PendingBridgeAction::FocusNative { app, open_gen });
            Ok(())
        }
    }
}

/// Does what a click on the icon of the window in the dock does. The window comes back from the
/// dock with its dialogs, and the dialog that blocks it gets the focus.
fn choose_guest_window(host_id: HostWindowId) -> Result<(), BridgeStatus> {
    if live_window::resolve_v2_focus_target(host_id).is_none() {
        return Err(BridgeStatus::StaleWindow);
    }
    BRIDGE
        .lock()
        .push_pending(PendingBridgeAction::Ui(UiAction::FocusV2Window(host_id)));
    Ok(())
}

/// Injects targeted pointer input directly into a generation-checked lifted VR window panel
/// (`WindowIdentity::HostWindow`), bypassing global screen coordinates so overlapping siblings
/// cannot hijack input and stale layout generations are rejected cleanly.
pub fn inject_window_pointer(
    grant_id: u64,
    window_id: u32,
    layout_gen: u64,
    u: f32,
    v: f32,
    buttons: u8,
    scroll_y: f32,
) -> Result<(), BridgeStatus> {
    let actions = {
        let mut st = BRIDGE.lock();
        let res = st
            .policy
            .inject_window_pointer(grant_id, window_id, layout_gen, u, v, buttons, scroll_y);
        if res == Err(BridgeStatus::Denied) {
            st.denied_calls = st.denied_calls.wrapping_add(1);
        }
        let actions = res?;
        st.mouse_packets = st.mouse_packets.wrapping_add(1);
        for action in &actions {
            if let HostInputAction::WindowPointerButton { pressed, .. } = *action {
                if pressed {
                    st.mouse_button_downs = st.mouse_button_downs.wrapping_add(1);
                } else {
                    st.mouse_button_ups = st.mouse_button_ups.wrapping_add(1);
                }
            }
        }
        actions
    };
    emit_input_actions(&actions);
    Ok(())
}

/// Releases any held targeted-window pointer buttons for `window_id` when a VR ray leaves the panel.
pub fn release_window_pointer(grant_id: u64, window_id: u32) -> Result<(), BridgeStatus> {
    let actions = {
        let mut st = BRIDGE.lock();
        let res = st.policy.release_window_pointer(grant_id, window_id);
        if res == Err(BridgeStatus::Denied) {
            st.denied_calls = st.denied_calls.wrapping_add(1);
        }
        let actions = res?;
        for action in &actions {
            if let HostInputAction::WindowPointerButton { pressed: false, .. } = *action {
                st.mouse_button_ups = st.mouse_button_ups.wrapping_add(1);
            }
        }
        actions
    };
    emit_input_actions(&actions);
    Ok(())
}

/// Injects normalized VR pointer coordinates, button mask, and vertical scroll into CranOS.
pub fn inject_mouse(
    grant_id: u64,
    hit: bool,
    u: f32,
    v: f32,
    buttons: u8,
    scroll_y: f32,
) -> Result<(), BridgeStatus> {
    let actions = {
        let mut st = BRIDGE.lock();
        let res = st
            .policy
            .inject_mouse(grant_id, hit, u, v, buttons, scroll_y);
        if res == Err(BridgeStatus::Denied) {
            st.denied_calls = st.denied_calls.wrapping_add(1);
        }
        let actions = res?;
        st.mouse_packets = st.mouse_packets.wrapping_add(1);
        st.last_buttons = if hit { buttons } else { 0 };
        for action in &actions {
            if let HostInputAction::MouseButton { pressed, .. } = *action {
                if pressed {
                    st.mouse_button_downs = st.mouse_button_downs.wrapping_add(1);
                } else {
                    st.mouse_button_ups = st.mouse_button_ups.wrapping_add(1);
                }
            }
        }
        actions
    };
    emit_input_actions(&actions);
    Ok(())
}

/// Injects Unicode text into the focused CranOS desktop window.
pub fn inject_key_text(grant_id: u64, text: &str) -> Result<(), BridgeStatus> {
    if text.is_empty() || text.len() > MAX_KEY_TEXT_BYTES {
        return Err(BridgeStatus::Invalid);
    }
    {
        let mut st = BRIDGE.lock();
        if !st.grants(grant_id) {
            st.denied_calls = st.denied_calls.wrapping_add(1);
            return Err(BridgeStatus::Denied);
        }
    }
    input::push_text(text, |ch| char_to_keycode(ch).map(|key| (key, false)))
        .map_err(|_| BridgeStatus::BufferTooSmall)
}

/// Injects a physical CranVR `KeyCode` tap (`0..=72`) with modifier bitmask into CranOS.
pub fn inject_key(grant_id: u64, code: u16, modifiers: u8) -> Result<(), BridgeStatus> {
    let mod_action = {
        let mut st = BRIDGE.lock();
        let res = st.policy.set_modifiers(grant_id, modifiers);
        if res == Err(BridgeStatus::Denied) {
            st.denied_calls = st.denied_calls.wrapping_add(1);
        }
        res?
    };
    if let Some(a) = mod_action {
        emit_input_actions(&[a]);
    }
    if crate::lock_screen::is_shown() {
        return Err(BridgeStatus::Denied);
    }
    let shift = modifiers & MOD_SHIFT != 0;
    let ctrl = modifiers & MOD_CTRL != 0;
    let alt = modifiers & MOD_ALT != 0;
    if let Some(key) = map_cranvr_keycode(code, shift) {
        input::push(InputEvent::KeyDown {
            key,
            shift,
            ctrl,
            alt,
        });
        input::push(InputEvent::KeyUp { key });
    }
    if modifiers != 0 {
        if let Ok(Some(clear)) = BRIDGE.lock().policy.set_modifiers(grant_id, 0) {
            emit_input_actions(&[clear]);
        }
    }
    Ok(())
}

/// Releases all held mouse buttons and modifier keys for `grant_id`.
pub fn release_inputs(grant_id: u64) -> Result<(), BridgeStatus> {
    let actions = {
        let mut st = BRIDGE.lock();
        let res = st.policy.release_inputs(grant_id);
        if res == Err(BridgeStatus::Denied) {
            st.denied_calls = st.denied_calls.wrapping_add(1);
        }
        let actions = res?;
        st.last_buttons = 0;
        for action in &actions {
            if let HostInputAction::MouseButton { pressed: false, .. } = *action {
                st.mouse_button_ups = st.mouse_button_ups.wrapping_add(1);
            }
        }
        actions
    };
    emit_input_actions(&actions);
    Ok(())
}

/// Returns an owned copy of the current desktop app & container catalog for local desktop UIs.
pub fn local_catalog() -> Vec<CatalogItem> {
    BRIDGE.lock().catalog.clone()
}

/// Returns an owned copy of currently tracked host windows for local VR menu & lift-out UIs.
pub fn local_windows() -> Vec<TrackedWindow> {
    BRIDGE.lock().policy.windows().to_vec()
}

/// Focuses a tracked window by ID from the local CranVR desktop UI (no external grant required).
pub fn focus_local_window(window_id: u32) -> Result<(), BridgeStatus> {
    let identity = {
        let st = BRIDGE.lock();
        st.policy
            .resolve_window(window_id)
            .map(|w| w.identity)
            .ok_or(BridgeStatus::StaleWindow)?
    };
    match identity {
        WindowIdentity::Native {
            app_index,
            open_gen,
        } => {
            let Some(&app) = ALL_APPS.get(app_index as usize) else {
                return Err(BridgeStatus::StaleWindow);
            };
            BRIDGE
                .lock()
                .push_pending(PendingBridgeAction::FocusNative { app, open_gen });
            Ok(())
        }
        WindowIdentity::LiveSurface(binding) => {
            if live_window::focus_live_surface(binding) {
                BRIDGE
                    .lock()
                    .push_pending(PendingBridgeAction::Ui(UiAction::WinOpen(AppId::Guest)));
                Ok(())
            } else {
                Err(BridgeStatus::StaleWindow)
            }
        }
        WindowIdentity::HostWindow(host_id) => choose_guest_window(host_id),
    }
}

/// Queues a CranOS app, Linux guest, or layout/workspace action from the local CranVR app.
pub fn run_local_catalog_action(id: &str, subject: Option<&str>) -> Result<String, BridgeStatus> {
    let mut st = BRIDGE.lock();
    dispatch_catalog_action(&mut st, id, subject)
}

/// Queues a CranOS app, Linux guest, or layout/workspace action from the VR hand menu.
pub fn run_catalog_action(
    grant_id: u64,
    id: &str,
    subject: Option<&str>,
) -> Result<String, BridgeStatus> {
    let mut st = BRIDGE.lock();
    if !st.grants(grant_id) {
        st.denied_calls = st.denied_calls.wrapping_add(1);
        return Err(BridgeStatus::Denied);
    }
    dispatch_catalog_action(&mut st, id, subject)
}

fn resolve_live_container_command(
    id: &str,
    subj: &str,
    entries: &[linux_app::Entry],
    live_surfaces: &[live_window::LiveSurfaceInfo],
) -> Result<ContainerCommand, BridgeStatus> {
    let mut stack_views = [LiveContainerView {
        app_index: None,
        binding: Binding {
            instance: 0,
            surface: 0,
        },
    }; 16];
    let mut heap_views = Vec::new();
    let views: &[LiveContainerView] = if live_surfaces.len() <= stack_views.len() {
        for (slot, surf) in stack_views.iter_mut().zip(live_surfaces.iter()) {
            *slot = LiveContainerView {
                app_index: surf.app_index,
                binding: surf.binding,
            };
        }
        &stack_views[..live_surfaces.len()]
    } else {
        heap_views.reserve(live_surfaces.len());
        for surf in live_surfaces {
            heap_views.push(LiveContainerView {
                app_index: surf.app_index,
                binding: surf.binding,
            });
        }
        heap_views.as_slice()
    };
    resolve_container_action_direct(id, subj, entries.len(), views, |idx| {
        container_persistence(entries, live_surfaces, idx, &entries[idx])
            == ContainerPersistence::SavedAvailable
    })
}

fn format_catalog_reply(reply: CatalogReply<'_>) -> String {
    let mut out = String::with_capacity(48);
    write_catalog_action_reply_into(&mut out, reply);
    out
}

fn dispatch_catalog_action(
    st: &mut BridgeState,
    id: &str,
    subject: Option<&str>,
) -> Result<String, BridgeStatus> {
    match id {
        "cranos.open" => {
            let subj = subject.ok_or(BridgeStatus::Invalid)?;
            if let Some(name) = subj.strip_prefix("native:") {
                let app = AppId::parse(name).ok_or(BridgeStatus::Invalid)?;
                st.push_pending(PendingBridgeAction::Ui(UiAction::WinOpen(app)));
                return Ok(format_catalog_reply(CatalogReply::Opened(app.title())));
            }
            let entries = live_window::catalog();
            let live_surfaces = live_window::list_live_surfaces();
            match resolve_live_container_command(id, subj, &entries, &live_surfaces)? {
                ContainerCommand::LaunchSaved(idx) => {
                    let label = entries.get(idx).ok_or(BridgeStatus::Invalid)?.label.as_str();
                    st.push_pending(PendingBridgeAction::Ui(UiAction::StartGuest(
                        Some(idx),
                        false,
                    )));
                    Ok(format_catalog_reply(CatalogReply::StartingSaved(label)))
                }
                _ => Err(BridgeStatus::Invalid),
            }
        }
        "cranos.open_temp" => {
            let subj = subject.ok_or(BridgeStatus::Invalid)?;
            let entries = live_window::catalog();
            let live_surfaces = live_window::list_live_surfaces();
            match resolve_live_container_command(id, subj, &entries, &live_surfaces)? {
                ContainerCommand::LaunchTemporary(idx) => {
                    let label = entries.get(idx).ok_or(BridgeStatus::Invalid)?.label.as_str();
                    st.push_pending(PendingBridgeAction::Ui(UiAction::StartGuest(
                        Some(idx),
                        true,
                    )));
                    Ok(format_catalog_reply(CatalogReply::StartingTemporary(label)))
                }
                _ => Err(BridgeStatus::Invalid),
            }
        }
        "cranos.focus" => {
            let subj = subject.ok_or(BridgeStatus::Invalid)?;
            let entries = live_window::catalog();
            let live_surfaces = live_window::list_live_surfaces();
            match resolve_live_container_command(id, subj, &entries, &live_surfaces)? {
                ContainerCommand::Focus(binding) => {
                    st.push_pending(PendingBridgeAction::FocusLiveSurface(binding));
                    Ok(String::from("Focused running container"))
                }
                _ => Err(BridgeStatus::Invalid),
            }
        }
        "cranos.close" => {
            let subj = subject.ok_or(BridgeStatus::Invalid)?;
            if let Some(name) = subj.strip_prefix("native:") {
                let app = AppId::parse(name).ok_or(BridgeStatus::Invalid)?;
                st.push_pending(PendingBridgeAction::Ui(UiAction::WinClose(app)));
                return Ok(format_catalog_reply(CatalogReply::Closed(app.title())));
            }
            let entries = live_window::catalog();
            let live_surfaces = live_window::list_live_surfaces();
            match resolve_live_container_command(id, subj, &entries, &live_surfaces)? {
                ContainerCommand::Stop(binding) => {
                    st.push_pending(PendingBridgeAction::CloseLiveSurface(binding));
                    Ok(String::from("Stopping container and returning to CranOS lobby"))
                }
                _ => Err(BridgeStatus::Invalid),
            }
        }
        "cranos.layout" => {
            st.push_pending(PendingBridgeAction::Ui(UiAction::ToggleLayout));
            Ok(String::from("Toggled desktop layout"))
        }
        "cranos.workspace" => {
            let ws = subject
                .and_then(|s| s.parse::<u8>().ok())
                .ok_or(BridgeStatus::Invalid)?;
            st.push_pending(PendingBridgeAction::Ui(UiAction::SwitchWorkspace(ws.min(1))));
            Ok(format_catalog_reply(CatalogReply::SwitchedWorkspace(ws)))
        }
        _ => Err(BridgeStatus::Invalid),
    }
}

/// Shows a short toast banner on the CranOS desktop (usable before a session grant exists,
/// such as displaying a 6-digit CranVR pairing approval code).
pub fn show_host_toast(message: &str) {
    if message.is_empty() {
        return;
    }
    let truncated = String::from(truncate_utf8_chars_slice(message, MAX_NOTIFY_BYTES));
    BRIDGE
        .lock()
        .push_pending(PendingBridgeAction::Toast(truncated));
}

/// Shows a short toast banner on the CranOS desktop.
#[expect(dead_code)]
pub fn notify(grant_id: u64, message: &str) -> Result<(), BridgeStatus> {
    if message.is_empty() || message.len() > MAX_NOTIFY_BYTES {
        return Err(BridgeStatus::Invalid);
    }
    let mut st = BRIDGE.lock();
    if !st.policy.is_grant_valid(grant_id) {
        st.denied_calls = st.denied_calls.wrapping_add(1);
        return Err(BridgeStatus::Denied);
    }
    st.push_pending(PendingBridgeAction::Toast(String::from(message)));
    Ok(())
}

/// Streams a completed tear-free CranOS desktop snapshot directly via `write_chunk(offset, bytes)`
/// with zero heap allocation on the hot path, returning `Err(Unchanged)` when pixels did not move.
pub fn capture_display(
    grant_id: u64,
    after_content_seq: u64,
    dst_cap: usize,
    mut write_chunk: impl FnMut(usize, &[u8]) -> bool,
) -> Result<CapturedFrameMeta, BridgeStatus> {
    {
        let mut st = BRIDGE.lock();
        if !st.policy.is_grant_valid(grant_id) {
            st.denied_calls = st.denied_calls.wrapping_add(1);
            return Err(BridgeStatus::Denied);
        }
    }
    let dst_cap = dst_cap.min(MAX_SNAPSHOT_BYTES);
    let res = fb::read_published_snapshot(after_content_seq, |seq, w, h, fmt, pixels| {
        let byte_len = (w as usize)
            .checked_mul(h as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or(BridgeStatus::Invalid)?;
        if byte_len == 0 || byte_len > MAX_SNAPSHOT_BYTES {
            return Err(BridgeStatus::Invalid);
        }
        if byte_len > dst_cap {
            return Err(BridgeStatus::BufferTooSmall);
        }
        let raw =
            unsafe { core::slice::from_raw_parts(pixels.as_ptr().cast::<u8>(), byte_len) };
        if !write_chunk(0, raw) {
            return Err(BridgeStatus::Invalid);
        }
        Ok(CapturedFrameMeta {
            content_seq: seq,
            width: w,
            height: h,
            stride_bytes: w * 4,
            pixel_format: fmt,
            cursor_in_video: false,
            byte_len,
        })
    });
    match res {
        SnapshotRead::Unchanged | SnapshotRead::Unavailable => {
            let mut st = BRIDGE.lock();
            st.snapshots_unchanged = st.snapshots_unchanged.wrapping_add(1);
            Err(BridgeStatus::Unchanged)
        }
        SnapshotRead::Ready(Ok(meta)) => {
            let mut st = BRIDGE.lock();
            st.snapshots_served = st.snapshots_served.wrapping_add(1);
            Ok(meta)
        }
        SnapshotRead::Ready(Err(err)) => Err(err),
    }
}

/// Streams an isolated window surface (`LiveSurface` directly from `ImageBitmap`, or unoccluded
/// native CranOS window row-by-row) with zero occlusion leaks and zero heap allocation.
pub fn capture_window(
    grant_id: u64,
    window_id: u32,
    after_content_seq: u64,
    dst_cap: usize,
    mut write_chunk: impl FnMut(usize, &[u8]) -> bool,
) -> Result<CapturedFrameMeta, BridgeStatus> {
    let (identity, bounds, occluded) = {
        let mut st = BRIDGE.lock();
        if !st.grants(grant_id) {
            st.denied_calls = st.denied_calls.wrapping_add(1);
            return Err(BridgeStatus::Denied);
        }
        let w = st
            .policy
            .resolve_window(window_id)
            .ok_or(BridgeStatus::StaleWindow)?;
        (w.identity, w.bounds, w.occluded)
    };
    let dst_cap = dst_cap.min(MAX_SNAPSHOT_BYTES);

    match identity {
        WindowIdentity::LiveSurface(binding) => {
            match live_window::capture_live_surface(binding, after_content_seq) {
                LiveSurfaceCapture::Missing => Err(BridgeStatus::StaleWindow),
                LiveSurfaceCapture::Unchanged => {
                    let mut st = BRIDGE.lock();
                    st.snapshots_unchanged = st.snapshots_unchanged.wrapping_add(1);
                    Err(BridgeStatus::Unchanged)
                }
                LiveSurfaceCapture::Ready {
                    seq,
                    width,
                    height,
                    bitmap,
                } => {
                    let bytes = bitmap.pixels();
                    let expected = (width as usize)
                        .saturating_mul(height as usize)
                        .saturating_mul(4);
                    if expected == 0 || bytes.len() < expected || expected > MAX_SNAPSHOT_BYTES {
                        return Err(BridgeStatus::Invalid);
                    }
                    if expected > dst_cap {
                        return Err(BridgeStatus::BufferTooSmall);
                    }
                    if !write_chunk(0, &bytes[..expected]) {
                        return Err(BridgeStatus::Invalid);
                    }
                    let mut st = BRIDGE.lock();
                    st.snapshots_served = st.snapshots_served.wrapping_add(1);
                    Ok(CapturedFrameMeta {
                        content_seq: seq,
                        width,
                        height,
                        stride_bytes: width * 4,
                        pixel_format: DesktopPixelFormat::Rgbx8,
                        cursor_in_video: false,
                        byte_len: expected,
                    })
                }
            }
        }
        WindowIdentity::HostWindow(host_id) => {
            match live_window::capture_v2_window(host_id, after_content_seq) {
                Err(()) => Err(BridgeStatus::StaleWindow),
                Ok(None) => {
                    let mut st = BRIDGE.lock();
                    st.snapshots_unchanged = st.snapshots_unchanged.wrapping_add(1);
                    Err(BridgeStatus::Unchanged)
                }
                Ok(Some(frame)) => {
                    let Some(cropped) = frame.crop_visible_geometry() else {
                        return Err(BridgeStatus::Invalid);
                    };
                    let expected = cropped.pixels.len();
                    if expected == 0 || expected > MAX_SNAPSHOT_BYTES {
                        return Err(BridgeStatus::Invalid);
                    }
                    if expected > dst_cap {
                        return Err(BridgeStatus::BufferTooSmall);
                    }
                    if !write_chunk(0, &cropped.pixels) {
                        return Err(BridgeStatus::Invalid);
                    }
                    let mut st = BRIDGE.lock();
                    st.snapshots_served = st.snapshots_served.wrapping_add(1);
                    Ok(CapturedFrameMeta {
                        content_seq: frame.commit_seq,
                        width: cropped.width,
                        height: cropped.height,
                        stride_bytes: cropped.width * 4,
                        pixel_format: DesktopPixelFormat::Rgbx8,
                        cursor_in_video: false,
                        byte_len: expected,
                    })
                }
            }
        }
        WindowIdentity::Native { .. } => {
            if occluded {
                return Err(BridgeStatus::Occluded);
            }
            let res = fb::read_published_snapshot(after_content_seq, |seq, w, h, fmt, pixels| {
                let row_bytes = (bounds.width as usize)
                    .checked_mul(4)
                    .ok_or(BridgeStatus::Invalid)?;
                let byte_len = row_bytes
                    .checked_mul(bounds.height as usize)
                    .ok_or(BridgeStatus::Invalid)?;
                let rx_end = bounds
                    .x
                    .checked_add(bounds.width)
                    .ok_or(BridgeStatus::Invalid)?;
                let ry_end = bounds
                    .y
                    .checked_add(bounds.height)
                    .ok_or(BridgeStatus::Invalid)?;
                if byte_len == 0
                    || byte_len > MAX_SNAPSHOT_BYTES
                    || rx_end > w
                    || ry_end > h
                    || pixels.len() < (w as usize).saturating_mul(h as usize)
                {
                    return Err(BridgeStatus::Invalid);
                }
                if byte_len > dst_cap {
                    return Err(BridgeStatus::BufferTooSmall);
                }
                for row in 0..bounds.height as usize {
                    let src_start =
                        (bounds.y as usize + row) * (w as usize) + (bounds.x as usize);
                    let row_px = &pixels[src_start..src_start + bounds.width as usize];
                    let row_raw = unsafe {
                        core::slice::from_raw_parts(row_px.as_ptr().cast::<u8>(), row_bytes)
                    };
                    if !write_chunk(row * row_bytes, row_raw) {
                        return Err(BridgeStatus::Invalid);
                    }
                }
                Ok(CapturedFrameMeta {
                    content_seq: seq,
                    width: bounds.width,
                    height: bounds.height,
                    stride_bytes: row_bytes as u32,
                    pixel_format: fmt,
                    cursor_in_video: false,
                    byte_len,
                })
            });
            match res {
                SnapshotRead::Unchanged | SnapshotRead::Unavailable => {
                    let mut st = BRIDGE.lock();
                    st.snapshots_unchanged = st.snapshots_unchanged.wrapping_add(1);
                    Err(BridgeStatus::Unchanged)
                }
                SnapshotRead::Ready(Ok(meta)) => {
                    let mut st = BRIDGE.lock();
                    st.snapshots_served = st.snapshots_served.wrapping_add(1);
                    Ok(meta)
                }
                SnapshotRead::Ready(Err(err)) => Err(err),
            }
        }
    }
}

fn char_to_keycode(ch: char) -> Option<KeyCode> {
    match ch {
        '\n' | '\r' => Some(KeyCode::Enter),
        '\t' => Some(KeyCode::Tab),
        '\x08' => Some(KeyCode::Backspace),
        '\x7f' => Some(KeyCode::Delete),
        c if !c.is_control() => Some(KeyCode::Char(c)),
        _ => None,
    }
}

fn map_cranvr_keycode(code: u16, shift: bool) -> Option<KeyCode> {
    match code {
        0..=25 => {
            let base = if shift { b'A' } else { b'a' };
            Some(KeyCode::Char((base + code as u8) as char))
        }
        26..=35 => {
            const UNSHIFTED: [char; 10] = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'];
            const SHIFTED: [char; 10] = [')', '!', '@', '#', '$', '%', '^', '&', '*', '('];
            let idx = (code - 26) as usize;
            Some(KeyCode::Char(if shift {
                SHIFTED[idx]
            } else {
                UNSHIFTED[idx]
            }))
        }
        36 => Some(KeyCode::Enter),
        37 => Some(KeyCode::Tab),
        38 => Some(KeyCode::Char(' ')),
        39 => Some(KeyCode::Backspace),
        40 => Some(KeyCode::Delete),
        41 => Some(KeyCode::Escape),
        42 => Some(KeyCode::Left),
        43 => Some(KeyCode::Right),
        44 => Some(KeyCode::Up),
        45 => Some(KeyCode::Down),
        46 => Some(KeyCode::Home),
        47 => Some(KeyCode::End),
        48 => Some(KeyCode::PageUp),
        49 => Some(KeyCode::PageDown),
        50 => Some(KeyCode::Char(if shift { '_' } else { '-' })),
        51 => Some(KeyCode::Char(if shift { '+' } else { '=' })),
        52 => Some(KeyCode::Char(if shift { '{' } else { '[' })),
        53 => Some(KeyCode::Char(if shift { '}' } else { ']' })),
        54 => Some(KeyCode::Char(if shift { '|' } else { '\\' })),
        55 => Some(KeyCode::Char(if shift { ':' } else { ';' })),
        56 => Some(KeyCode::Char(if shift { '"' } else { '\'' })),
        57 => Some(KeyCode::Char(if shift { '~' } else { '`' })),
        58 => Some(KeyCode::Char(if shift { '<' } else { ',' })),
        59 => Some(KeyCode::Char(if shift { '>' } else { '.' })),
        60 => Some(KeyCode::Char(if shift { '?' } else { '/' })),
        61 => Some(KeyCode::F1),
        62 => Some(KeyCode::F2),
        63 => Some(KeyCode::F3),
        64 => Some(KeyCode::F4),
        65 => Some(KeyCode::F5),
        66 => Some(KeyCode::F6),
        67 => Some(KeyCode::F7),
        68 => Some(KeyCode::F8),
        69 => Some(KeyCode::F9),
        70 => Some(KeyCode::F10),
        71 => Some(KeyCode::F11),
        72 => Some(KeyCode::F12),
        73 => Some(KeyCode::F13),
        74 => Some(KeyCode::PrintScreen),
        _ => None,
    }
}
