//! Independent Linux sessions share a foreground viewport. Only the desktop thread
//! consumes pixels. Dropping the producer retires its input and pending frame.
use crate::desktop::{AppId, DesktopState, MIN_WIN_H, MIN_WIN_W, TITLE_BAR_H, TOP_BAR_H, WinRect};
use crate::desktop_apps::{DeBtn, DeCheckbox, DeTagBtn, TrafficDot, de_txt};
use crate::input::{InputEvent, KeyCode};
use crate::sync::{SpinMutex, SpinMutexGuard};
use crate::{cpu, ui::UiShared};
use cranos_runtime::focus_contract::{
    GrabDismissGate, GrabDismissOutcome, HostWindowId, ModalScope, PointerButtonCode,
    TargetedButtonAction, V2DockTask, V2WindowEntry, WindowKind, build_v2_dock_tasks,
    capture_focused_owner_chain, decide_targeted_window_button, is_v2_dock_eligible,
    is_v2_focus_eligible, purge_v2_session_windows, release_chord, resolve_blocking_modal,
    resolve_global_bar_app_label, resolve_v2_focus_after_sync,
};
use cranos_runtime::linux_app;
use cranos_runtime::render::{Backend, Stats};
use cranos_runtime::surface::{BUTTON, Binding, CTL, Channel, FOCUS, KEY, MOTION, RESIZE, WHEEL};
use cranos_runtime::window_protocol_v2::{
    CLOSE_REQUEST, DEFAULT_SESSION_BYTE_BUDGET, FrameV2, LogicalRect, MetaResultV2, POINTER_LEAVE,
    PollEventV2, PresentResultV2, PresentV2, SCALE_1X_MILLI, STATE_ACTIVATED, STATE_MAXIMIZED,
    WindowMetaV2, WindowSurfaceTableV2,
};
use alloc::rc::Rc;
use core::cell::RefCell;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static NEXT_V2_HOST_WINDOW_ID: AtomicU64 = AtomicU64::new(1000);
static DEDICATED_GUEST_WINDOW_STATE: SpinMutex<Option<cranpose::WindowState>> = SpinMutex::new(None);
static LAST_RECOVERY_UI_REV: AtomicU64 = AtomicU64::new(0);
static PENDING_GUEST_RAISE: AtomicBool = AtomicBool::new(false);

/// Binds the Cranpose [`cranpose::WindowState`] of the legacy dedicated Guest window so focus,
/// move drags, and fast blits key strictly on typed identity instead of window titles.
pub fn bind_dedicated_guest_window_state(state: cranpose::WindowState) {
    *DEDICATED_GUEST_WINDOW_STATE.lock() = Some(state);
}

pub fn dedicated_guest_window_state() -> Option<cranpose::WindowState> {
    *DEDICATED_GUEST_WINDOW_STATE.lock()
}

pub fn is_dedicated_guest_window(state: cranpose::WindowState) -> bool {
    *DEDICATED_GUEST_WINDOW_STATE.lock() == Some(state)
}

/// Binds a Cranpose [`cranpose::WindowState`] directly to its authoritative v2 [`HostWindowId`].
pub fn bind_v2_window_state(host_id: HostWindowId, state: cranpose::WindowState) {
    let mut st = V2_HOST_WINDOWS.lock();
    if let Some(hw) = st.windows.iter_mut().find(|w| w.host_id == host_id) {
        hw.window_state = Some(state);
    }
}

/// Consumes a pending raise of the dedicated `AppId::Guest` window (for example, when explicit
/// Windows Recovery Desktop surfaces the GOP window) once its `WindowState` is mounted.
pub fn take_pending_guest_raise() -> Option<cranpose::WindowState> {
    if !PENDING_GUEST_RAISE.load(Ordering::Relaxed) || foreground_uses_v2() {
        return None;
    }
    let ws = dedicated_guest_window_state()?;
    PENDING_GUEST_RAISE.store(false, Ordering::Relaxed);
    Some(ws)
}

/// Resolves the authoritative v2 [`HostWindowId`] for a mapped Cranpose [`cranpose::WindowState`].
pub fn v2_host_id_for_state(state: cranpose::WindowState) -> Option<HostWindowId> {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let st = V2_HOST_WINDOWS.lock();
    st.windows
        .iter()
        .find(|w| rec_binding != Some(w.binding) && w.window_state == Some(state))
        .map(|w| w.host_id)
}

/// Resolves the bound Cranpose [`cranpose::WindowState`] for a mapped v2 [`HostWindowId`].
pub fn v2_window_state(host_id: HostWindowId) -> Option<cranpose::WindowState> {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let st = V2_HOST_WINDOWS.lock();
    st.windows
        .iter()
        .find(|w| rec_binding != Some(w.binding) && w.host_id == host_id)
        .and_then(|w| w.window_state)
}

/// Height of the compact active-windows switcher shown ONLY when 2+ guest windows/sessions are active.
pub const ACTIVE_STRIP_H: f32 = 28.0;
use cranos_runtime::system_config::{BootApp, container_key};
use cranpose::prelude::*;
use cranpose_ui::ImageBitmap;
use alloc::collections::VecDeque;
use alloc::sync::Arc;

static CATALOG: SpinMutex<Option<Arc<[linux_app::Entry]>>> = SpinMutex::new(None);

pub fn restore_catalog() {
    let Ok(data) = crate::fat32::read_file("/esp/EFI/cranos/LINUX.CFG", linux_app::MAX_BYTES + 1)
    else {
        return;
    };
    match linux_app::parse(&data) {
        Ok(entries) => {
            *CATALOG.lock() = Some(Arc::from(entries));
        }
        Err(reason) => crate::kprintln!("[guest] {reason}"),
    }
}

pub fn catalog() -> Arc<[linux_app::Entry]> {
    CATALOG
        .lock()
        .as_ref()
        .map(Arc::clone)
        .unwrap_or_else(|| Arc::from(Vec::new()))
}

/// Atomically persists a validated Linux container catalog to `/esp/EFI/cranos/LINUX.CFG`
/// and updates the live in-memory catalog immediately without requiring a reboot.
pub fn save_catalog_edit(
    entries: Vec<linux_app::Entry>,
    removed_index: Option<usize>,
) -> Result<Arc<[linux_app::Entry]>, String> {
    if let Some(rm) = removed_index
        && is_in_use(rm)
    {
        return Err(String::from(
            "Stop the running container before removing it from LINUX.CFG",
        ));
    }
    let formatted = linux_app::format_catalog(&entries).map_err(String::from)?;
    crate::fat32::write_file_safe("/esp/EFI/cranos/LINUX.CFG", formatted.as_bytes())
        .map_err(|e| format!("ESP LINUX.CFG write failed: {e}"))?;
    let next: Arc<[linux_app::Entry]> = Arc::from(entries);
    *CATALOG.lock() = Some(Arc::clone(&next));
    if let Some(rm) = removed_index {
        let mut slots = windows();
        for w in &mut slots.items {
            if let Some(app_idx) = w.app
                && app_idx > rm
            {
                w.app = Some(app_idx - 1);
            }
        }
    }
    // Refresh the app registry snapshot after releasing CATALOG and window locks so newly
    // installed, edited, or removed catalog entries appear immediately in `/apps` and Apps UI.
    let _ = crate::app_registry::refresh();
    Ok(next)
}

pub fn is_app_running(index: usize) -> bool {
    windows().items.iter().any(|w| w.app == Some(index))
}

/// Returns `true` when a guest uses catalog entry `index`, alone or for all applications of its home.
pub fn is_in_use(index: usize) -> bool {
    is_app_running(index)
        || catalog().get(index).is_some_and(|entry| {
            crate::zygote_bridge::find_home_host(entry).is_some()
                || crate::zygote_bridge::is_member_running(entry)
        })
}

/// Returns the foreground-most active [`Binding`] for catalog entry `index`, if running.
pub fn running_binding_for_app(index: usize) -> Option<Binding> {
    windows()
        .items
        .iter()
        .rev()
        .find(|w| w.app == Some(index))
        .map(|w| w.channel.id)
}

pub fn running_binding_for_app_and_profile(index: usize, profile_id: &str) -> Option<Binding> {
    windows()
        .items
        .iter()
        .rev()
        .find(|w| {
            w.app == Some(index)
                && w.profile_id
                    .as_deref()
                    .is_none_or(|pid| pid == profile_id)
        })
        .map(|w| w.channel.id)
}

/// Returns the foreground-most active [`Binding`] for a synthesized `(profile_id, program)` run.
pub fn running_binding_for_profile(profile_id: &str, program: &str) -> Option<Binding> {
    windows()
        .items
        .iter()
        .rev()
        .find(|w| {
            w.profile_id.as_deref() == Some(profile_id)
                && w.profile_program.as_deref() == Some(program)
        })
        .map(|w| w.channel.id)
}

/// Sentinel `total_len` returned over `HC_OPEN_INBOX_POLL` for zero-copy live VFS grant paths.
pub const OPEN_INBOX_DIRECT_PATH_SENTINEL: u32 = u32::MAX;

enum OpenInboxItem {
    Copied { name: String, bytes: Vec<u8> },
    DirectPath(String),
}

/// Polls the live open-file inbox for `id`, marking this surface as inbox-capable and
/// recording whether the guest supports live `/grants` paths (`caps & 1 != 0`).
pub fn poll_open_inbox_meta(id: Binding, caps: u64) -> Option<(String, u32)> {
    let mut slot = windows();
    let w = slot.find(id)?;
    w.inbox_supported = true;
    if (caps & 1) != 0 {
        w.live_grants_supported = true;
    }
    w.open_inbox.front().map(|item| match item {
        OpenInboxItem::Copied { name, bytes } => (name.clone(), bytes.len() as u32),
        OpenInboxItem::DirectPath(path) => (path.clone(), OPEN_INBOX_DIRECT_PATH_SENTINEL),
    })
}

/// Reads the next chunk of the head live open-file inbox item for `id`, popping it on completion
/// or when `offset == usize::MAX` (guest abort, direct-path ack, or 0-byte acknowledgement).
pub fn read_open_inbox_chunk(id: Binding, offset: usize, max_len: usize) -> Option<(Vec<u8>, bool)> {
    let mut slot = windows();
    let w = slot.find(id)?;
    if offset == usize::MAX {
        w.open_inbox.pop_front();
        return Some((Vec::new(), true));
    }
    let OpenInboxItem::Copied { bytes, .. } = w.open_inbox.front()? else {
        w.open_inbox.pop_front();
        return Some((Vec::new(), true));
    };
    let total = bytes.len();
    if offset >= total {
        w.open_inbox.pop_front();
        return Some((Vec::new(), true));
    }
    let end = offset.saturating_add(max_len).min(total);
    let chunk = bytes[offset..end].to_vec();
    let done = end >= total;
    if done {
        w.open_inbox.pop_front();
    }
    Some((chunk, done))
}

fn push_inbox_item(app_index: usize, require_live_grants: bool, item: OpenInboxItem) -> Result<Binding, OpenInboxItem> {
    let binding = {
        let mut slot = windows();
        let Some(pos) = slot.items.iter().rposition(|w| {
            w.app == Some(app_index)
                && w.inbox_supported
                && (!require_live_grants || w.live_grants_supported)
                && w.open_inbox.len() < 4
        }) else {
            return Err(item);
        };
        let last = slot.items.len() - 1;
        if pos != last {
            slot.blur();
            let mut target = slot.items.remove(pos);
            target.opening = true;
            target.drawn = 0;
            target.open_inbox.push_back(item);
            let binding = target.channel.id;
            slot.items.push(target);
            slot.menu = false;
            binding
        } else {
            let was_menu = slot.menu;
            slot.menu = false;
            let target = &mut slot.items[pos];
            target.open_inbox.push_back(item);
            if was_menu {
                target.opening = true;
                target.drawn = 0;
            }
            target.channel.id
        }
    };
    crate::gpu_bridge::wake_smp_client_vcpu();
    Ok(binding)
}

/// Mints a zero-copy live VFS grant (`/grants/<id>/<name>`) and delivers it directly to
/// an already-running grant-capable container for `app_index` (works for any file size and directories).
pub fn deliver_open_grant_to_running(
    app_index: usize,
    host_path: &str,
    is_dir: bool,
) -> Result<(Binding, String), String> {
    let binding = {
        let slot = windows();
        slot.items
            .iter()
            .rev()
            .find(|w| {
                w.app == Some(app_index)
                    && w.inbox_supported
                    && w.live_grants_supported
                    && w.open_inbox.len() < 4
            })
            .map(|w| w.channel.id)
    }
    .ok_or_else(|| String::from("no running live-grant container"))?;
    let grant_path = crate::vfs_ro::add_live_grant(binding, host_path, is_dir)?;
    match push_inbox_item(app_index, true, OpenInboxItem::DirectPath(grant_path.clone())) {
        Ok(b) => Ok((b, grant_path)),
        Err(_) => Err(String::from("running container closed before delivery")),
    }
}

/// Delivers an open-file payload directly to an already-running inbox-capable container for
/// `app_index` (<50 ms new tab in Chrome) instead of cold-booting a duplicate Linux VM.
pub fn deliver_open_file_to_running(
    app_index: usize,
    rel_path: &str,
    bytes: Vec<u8>,
) -> Result<Binding, Vec<u8>> {
    let name = rel_path.strip_prefix("open/").unwrap_or(rel_path);
    if name.is_empty() || name.len() > 96 || name.contains('/') {
        return Err(bytes);
    }
    match push_inbox_item(
        app_index,
        false,
        OpenInboxItem::Copied {
            name: String::from(name),
            bytes,
        },
    ) {
        Ok(b) => Ok(b),
        Err(OpenInboxItem::Copied { bytes, .. }) => Err(bytes),
        Err(OpenInboxItem::DirectPath(_)) => Err(Vec::new()),
    }
}

struct Windows {
    // Last entry owns the desktop viewport. The other channels keep only
    // their last displayed image and the newest pending frame.
    items: Vec<Window>,
    menu: bool,
    closed: Option<String>,
}

static WINDOWS: SpinMutex<Windows> = SpinMutex::new(Windows {
    items: Vec::new(),
    menu: false,
    closed: None,
});

struct Window {
    saved: bool,
    app: Option<usize>,
    channel: Channel,
    front: Option<ImageBitmap>,
    raw_rgba: Option<Vec<u8>>,
    front_seq: u64,
    size: (u32, u32),
    viewport: (u32, u32),
    opening: bool,
    origin: Option<(u32, u32)>,
    focused: bool,
    modifiers: [bool; 3],
    idle_until: u64,
    active_until: u64,
    seq: u64,
    drawn: u64,
    presented: u64,
    input_ns: Option<u64>,
    latency_us: u64,
    input_frames: u64,
    last_tick: u64,
    max_tick_us: u64,
    gpu_imports: u64,
    cpu_imports: u64,
    venus_imports: u64,
    fast_blits: u64,
    import_us: u64,
    render: Option<(Backend, Stats)>,
    inbox_supported: bool,
    live_grants_supported: bool,
    client_decorations: bool,
    active_windows: u32,
    pending_move_drag: bool,
    meta_dirty: bool,
    shared_title: Option<String>,
    profile_id: Option<String>,
    profile_program: Option<String>,
    fixed_mode: bool,
    fixed_fit: cranos_runtime::win_platform::FixedGuestFit,
    pressed_buttons: u8,
    open_inbox: VecDeque<OpenInboxItem>,
    v2: WindowSurfaceTableV2,
    pending_v2_move: Option<HostWindowId>,
    v2_modifiers: [bool; 3],
}

#[derive(Clone)]
struct V2HostWindow {
    host_id: HostWindowId,
    binding: Binding,
    local_win_id: u32,
    parent_host_id: Option<HostWindowId>,
    launch_id: u32,
    kind: WindowKind,
    modal_scope: ModalScope,
    csd: bool,
    resizable: bool,
    grab_input: bool,
    app_label: String,
    title: String,
    app_id: String,
    rect: WinRect,
    saved_rect: Option<WinRect>,
    maximized: bool,
    bitmap: Option<ImageBitmap>,
    bitmap_seq: u64,
    frame_geom_w: u32,
    frame_geom_h: u32,
    last_sent_resize: (u32, u32),
    window_state: Option<cranpose::WindowState>,
}

struct V2HostWindowsState {
    windows: Vec<V2HostWindow>,
    focused: Option<HostWindowId>,
    saved_recovery_focus: Option<HostWindowId>,
    pending_raise: Option<HostWindowId>,
    layout_rev: u64,
    synced_layout_rev: u64,
}

static V2_HOST_WINDOWS: SpinMutex<V2HostWindowsState> = SpinMutex::new(V2HostWindowsState {
    windows: Vec::new(),
    focused: None,
    saved_recovery_focus: None,
    pending_raise: None,
    layout_rev: 1,
    synced_layout_rev: 1,
});

/// Returns the non-zero `launch_id`s of currently mapped v2 windows belonging strictly to `binding`.
pub fn v2_launch_ids_for_binding(binding: Binding) -> Vec<u32> {
    let st = V2_HOST_WINDOWS.lock();
    let mut ids = Vec::new();
    for w in &st.windows {
        if w.binding == binding && w.launch_id != 0 && !ids.contains(&w.launch_id) {
            ids.push(w.launch_id);
        }
    }
    ids
}

fn v2_window_entries_locked(st: &V2HostWindowsState) -> Vec<V2WindowEntry> {
    st.windows
        .iter()
        .map(|w| V2WindowEntry {
            host_id: w.host_id,
            session_id: w.binding.surface,
            run_id: cranos_runtime::focus_contract::RunId(u64::from(w.launch_id)),
            parent_host_id: w.parent_host_id,
            kind: w.kind,
            modal_scope: w.modal_scope,
            app_label: w.app_label.clone(),
            title: w.title.clone(),
        })
        .collect()
}

static GRAB_DISMISS_GATE: SpinMutex<GrabDismissGate> = SpinMutex::new(GrabDismissGate::new());
static GRAB_DISMISS_GATE_VR_TARGETED: SpinMutex<GrabDismissGate> =
    SpinMutex::new(GrabDismissGate::new());

/// Bit flags carried by `HC_SURFACE_META` (`0xC4A0_0021`).
pub const SURFACE_META_CSD: u64 = 1 << 0;
pub const SURFACE_META_START_MOVE: u64 = 1 << 1;

/// Live metadata for the currently focused container window, consumed by the Global System Menu Bar.
#[derive(Clone, Debug)]
pub struct FocusedContainerInfo {
    pub binding: Binding,
    pub app_index: Option<usize>,
    pub label: String,
    pub image: String,
    pub saved: bool,
    pub client_decorations: bool,
    pub active_windows: u32,
}

/// Snapshot of one live Wire ABI v2 guest window for multi-window compositing and CranVR.
#[derive(Clone, Debug)]
pub struct V2WindowSnapshot {
    pub binding: Binding,
    pub host_id: HostWindowId,
    pub local_win_id: u32,
    pub parent_host_id: Option<HostWindowId>,
    pub launch_id: u32,
    pub kind: WindowKind,
    pub modal_scope: ModalScope,
    pub csd: bool,
    pub resizable: bool,
    pub grab_input: bool,
    pub title: String,
    pub app_id: String,
    pub anchor: Option<LogicalRect>,
    pub front: Option<Arc<FrameV2>>,
}

/// Processes a parsed [`WindowMetaV2`] descriptor for session `id` and returns the detailed
/// [`MetaResultV2`] (including both `host_id` and `host_token` on `OP_MAP`).
pub fn handle_meta_v2_result(id: Binding, meta: &WindowMetaV2) -> MetaResultV2 {
    if !meta.validate() {
        return MetaResultV2::Rejected;
    }
    let mut slot = windows();
    let Some(w) = slot.find(id) else {
        return MetaResultV2::Rejected;
    };
    let res = w.v2.handle_meta(meta, || {
        HostWindowId(NEXT_V2_HOST_WINDOW_ID.fetch_add(1, Ordering::Relaxed))
    });
    match res {
        MetaResultV2::Mapped { .. }
        | MetaResultV2::Updated(_)
        | MetaResultV2::Unmapped(_)
        | MetaResultV2::StartResize { .. }
        | MetaResultV2::AckedConfigure { .. } => {
            w.active_windows = w.v2.windows().len().max(1) as u32;
            w.meta_dirty = true;
        }
        MetaResultV2::StartMove(host_id) => {
            w.pending_v2_move = Some(host_id);
        }
        MetaResultV2::Rejected => {}
    }
    res
}

/// Processes a `HC_WINDOW_META_V2 (0xC4A0_0022)` descriptor for session `id`.
/// Returns the allocated `host_token` (> 0) on `OP_MAP`, `0` on other accepted ops,
/// or `u64::MAX` on rejection.
pub fn handle_meta_v2(id: Binding, raw: &[u8]) -> u64 {
    let Some(meta) = WindowMetaV2::from_bytes(raw) else {
        return u64::MAX;
    };
    match handle_meta_v2_result(id, &meta) {
        MetaResultV2::Mapped { host_token, .. } => host_token,
        MetaResultV2::StartMove(_)
        | MetaResultV2::Updated(_)
        | MetaResultV2::Unmapped(_)
        | MetaResultV2::StartResize { .. }
        | MetaResultV2::AckedConfigure { .. } => 0,
        MetaResultV2::Rejected => u64::MAX,
    }
}

/// Returns the highest `commit_seq` accepted so far for `(id, host_id)` (`0` if none yet).
pub fn v2_newest_commit_seq(id: Binding, host_id: HostWindowId) -> u64 {
    let mut slot = windows();
    slot.find(id)
        .and_then(|w| w.v2.by_host_id(host_id))
        .map_or(0, |s| s.newest_accepted_seq)
}

/// Pops the next targeted `HC_WINDOW_POLL_V2 (0xC4A0_0023)` event for session `id`.
/// Returns `None` if the session has been retired so the guest exits cleanly.
pub fn poll_event_v2(id: Binding) -> Option<PollEventV2> {
    let mut slot = windows();
    let w = slot.find(id)?;
    Some(w.v2.poll_event())
}

/// Commits a `HC_WINDOW_PRESENT_V2 (0xC4A0_0024)` frame into session `id`'s v2 table.
/// Returns `0` on accept, `1` on out-of-order drop, or `u64::MAX` on rejection.
pub fn present_v2(id: Binding, desc: &PresentV2, pixels: Vec<u8>) -> u64 {
    let mut slot = windows();
    let Some(w) = slot.find(id) else {
        return u64::MAX;
    };
    match w.v2.present(desc, pixels) {
        PresentResultV2::Accepted { .. } => {
            w.meta_dirty = true;
            drop(slot);
            crate::smp::wake_bsp();
            0
        }
        PresentResultV2::DroppedOutOfOrder => 1,
        PresentResultV2::RejectedStaleToken
        | PresentResultV2::RejectedBudgetExceeded
        | PresentResultV2::RejectedInvalid => u64::MAX,
    }
}

/// Latches pending frames and returns snapshots of every mapped Wire ABI v2 window across all
/// active guest sessions (for multi-window compositing and CranVR lifted windows).
pub fn v2_windows_snapshot() -> Vec<V2WindowSnapshot> {
    let mut slot = windows();
    let mut out = Vec::new();
    for w in &mut slot.items {
        let binding = w.channel.id;
        let ids: Vec<HostWindowId> = w.v2.windows().iter().map(|v| v.host_id).collect();
        for hid in ids {
            let front = w.v2.latch_front(hid);
            if let Some(v) = w.v2.by_host_id(hid) {
                out.push(V2WindowSnapshot {
                    binding,
                    host_id: v.host_id,
                    local_win_id: v.local_win_id,
                    parent_host_id: v.parent_host_id,
                    launch_id: v.launch_id,
                    kind: v.kind,
                    modal_scope: v.modal_scope,
                    csd: v.csd,
                    resizable: v.resizable,
                    grab_input: v.grab_input,
                    title: v.title.clone(),
                    app_id: v.app_id.clone(),
                    anchor: v.anchor,
                    front,
                });
            }
        }
    }
    out
}

/// Captures the immutable front `Arc<FrameV2>` of a specific v2 [`HostWindowId`] if newer than
/// `after_seq`. Returns `Ok(Some(frame))`, `Ok(None)` when unchanged, or `Err(())` if missing.
pub fn capture_v2_window(host_id: HostWindowId, after_seq: u64) -> Result<Option<Arc<FrameV2>>, ()> {
    let mut slot = windows();
    for w in &mut slot.items {
        if w.v2.by_host_id(host_id).is_some() {
            let Some(frame) = w.v2.latch_front(host_id) else {
                return Ok(None);
            };
            if after_seq != 0 && frame.commit_seq == after_seq {
                return Ok(None);
            }
            return Ok(Some(frame));
        }
    }
    Err(())
}

/// Focuses the owning guest session and pushes `POLL_V2(FOCUS)` directly to `host_id`.
pub fn focus_v2_window(host_id: HostWindowId) -> bool {
    let mut slot = windows();
    let Some(pos) = slot.items.iter().position(|w| w.v2.by_host_id(host_id).is_some()) else {
        return false;
    };
    let last = slot.items.len().saturating_sub(1);
    if pos != last {
        slot.blur();
        let target = slot.items.remove(pos);
        slot.items.push(target);
    }
    slot.menu = false;
    let ok = slot.items.last_mut().is_some_and(|w| {
        w.v2.push_event(
            host_id,
            FOCUS,
            1,
            0,
            SCALE_1X_MILLI,
            cranos_runtime::window_protocol_v2::STATE_ACTIVATED,
        )
    });
    drop(slot);
    if ok {
        crate::gpu_bridge::wake_smp_client_vcpu();
    }
    ok
}

/// Routes a targeted Wire ABI v2 event directly by opaque [`HostWindowId`].
pub fn push_v2_event_by_host_id(
    host_id: HostWindowId,
    kind: u16,
    a: u32,
    b: u32,
    state_flags: u64,
) -> bool {
    let mut slot = windows();
    for w in &mut slot.items {
        if w.v2.by_host_id(host_id).is_some() {
            let ok = w.v2.push_event(host_id, kind, a, b, SCALE_1X_MILLI, state_flags);
            drop(slot);
            if ok {
                crate::gpu_bridge::wake_smp_client_vcpu();
            }
            return ok;
        }
    }
    false
}

/// Removes ONLY v2 host windows (top-level windows, dialogs, and popups) belonging to departing
/// `binding`, preserving every sibling guest session's windows, dialogs, and focus untouched.
pub fn purge_v2_binding(binding: Binding) -> bool {
    let (removed_any, prev_focused, next_focused) = {
        let mut st = V2_HOST_WINDOWS.lock();
        let entries = v2_window_entries_locked(&st);
        let (removed, next_foc) =
            purge_v2_session_windows(&entries, st.focused, binding.surface);
        if removed.is_empty() {
            return false;
        }
        let prev_foc = st.focused;
        st.windows.retain(|w| w.binding != binding);
        if st
            .saved_recovery_focus
            .is_some_and(|hid| removed.contains(&hid))
        {
            st.saved_recovery_focus = None;
        }
        st.focused = next_foc;
        if st
            .pending_raise
            .is_some_and(|hid| removed.contains(&hid))
            || next_foc != prev_foc
        {
            st.pending_raise = next_foc;
        }
        st.layout_rev = st.layout_rev.wrapping_add(1);
        (true, prev_foc, next_foc)
    };
    if removed_any {
        if let Some(new_foc) = next_focused
            && Some(new_foc) != prev_focused
        {
            let _ = focus_v2_window(new_foc);
        }
        crate::smp::wake_bsp();
    }
    removed_any
}

/// Returns `true` when the active foreground guest session (and not the catalog picker or
/// explicit Windows Recovery Desktop) uses v2.
pub fn foreground_uses_v2() -> bool {
    let slot = windows();
    if slot.menu {
        return false;
    }
    let Some(w) = slot.items.last() else {
        return false;
    };
    if crate::win_agent_host::recovery_desktop_binding() == Some(w.channel.id) {
        return false;
    }
    !w.v2.windows().is_empty()
}

/// Drains any pending `META_OP_START_MOVE` drag request targeting a specific v2 [`HostWindowId`].
pub fn take_v2_move_drag_request() -> Option<HostWindowId> {
    let mut slot = windows();
    for w in &mut slot.items {
        if let Some(hid) = w.pending_v2_move.take() {
            return Some(hid);
        }
    }
    None
}

fn resolve_v2_window_app_label(binding: Binding, launch_id: u32, wayland_app_id: &str) -> String {
    let launch_lbl = crate::zygote_bridge::app_label_for_launch(binding, launch_id)
        .or_else(|| crate::win_agent_host::app_label_for_launch(binding, launch_id));
    let session_lbl = {
        let slot = windows();
        slot.items.iter().find(|w| w.channel.id == binding).and_then(|w| {
            if let Some(idx) = w.app {
                catalog().get(idx).map(|e| e.label.clone())
            } else {
                w.shared_title.clone()
            }
        })
    };
    resolve_global_bar_app_label(
        launch_lbl.as_deref(),
        session_lbl.as_deref(),
        Some(wayland_app_id),
    )
}

/// Returns `(host_id, app_label, binding)` for the currently focused v2 guest window for the
/// Global System Menu Bar, resolving installed application identity via `(binding, launch_id)`
/// rather than the window's document title.
pub fn v2_focused_label() -> Option<(HostWindowId, String, Binding)> {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let (hid, binding, launch_id, app_id) = {
        let st = V2_HOST_WINDOWS.lock();
        let hid = st.focused?;
        let w = st.windows.iter().find(|w| w.host_id == hid)?;
        if rec_binding == Some(w.binding) {
            return None;
        }
        (hid, w.binding, w.launch_id, w.app_id.clone())
    };
    let lbl = resolve_v2_window_app_label(binding, launch_id, &app_id);
    Some((hid, lbl, binding))
}

/// Returns live screen-space descriptors of all mapped Normal/Dialog v2 windows for CranVR.
pub fn v2_host_windows_for_bridge() -> Vec<(HostWindowId, Binding, String, WinRect)> {
    let st = V2_HOST_WINDOWS.lock();
    st.windows
        .iter()
        .filter(|w| matches!(w.kind, WindowKind::Normal | WindowKind::Dialog))
        .map(|w| {
            let lbl = if !w.title.is_empty() {
                w.title.clone()
            } else if !w.app_id.is_empty() {
                w.app_id.clone()
            } else {
                format!("Window #{}", w.local_win_id)
            };
            (w.host_id, w.binding, lbl, w.rect)
        })
        .collect()
}

/// Returns the count of ordinary top-level v2 windows eligible for Dock task buttons.
pub fn v2_dock_task_count() -> usize {
    let st = V2_HOST_WINDOWS.lock();
    let entries = v2_window_entries_locked(&st);
    entries.iter().filter(|w| is_v2_dock_eligible(w)).count()
}

/// Builds stable-ordered Dock task entries for ordinary top-level v2 windows.
pub fn v2_dock_tasks(max_chars: usize) -> Vec<V2DockTask> {
    let st = V2_HOST_WINDOWS.lock();
    let entries = v2_window_entries_locked(&st);
    build_v2_dock_tasks(&entries, st.focused, max_chars)
}

/// Resolves `host_id` through any active blocking modal chain without mutating state.
/// Returns `None` if `host_id` is no longer mapped.
pub fn resolve_v2_focus_target(host_id: HostWindowId) -> Option<HostWindowId> {
    let st = V2_HOST_WINDOWS.lock();
    if !st.windows.iter().any(|w| w.host_id == host_id) {
        return None;
    }
    let entries = v2_window_entries_locked(&st);
    Some(resolve_blocking_modal(&entries, host_id))
}

/// Activates a v2 Dock task button (or raises its active blocking modal dialog when blocked).
/// If the target window belongs to a Windows guest currently showing Recovery Desktop, exits
/// Recovery Desktop first so the floating v2 windows remount and receive focus cleanly.
/// Returns the effective [`HostWindowId`] that received focus and should be raised in Cranpose.
pub fn activate_v2_dock_task(host_id: HostWindowId) -> Option<HostWindowId> {
    let eff = resolve_v2_focus_target(host_id)?;
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let exit_recovery = {
        let mut st = V2_HOST_WINDOWS.lock();
        let hidden = rec_binding.is_some()
            && st
                .windows
                .iter()
                .any(|w| w.host_id == eff && rec_binding == Some(w.binding));
        if hidden {
            st.saved_recovery_focus = Some(eff);
        }
        st.pending_raise = Some(eff);
        hidden
    };
    if exit_recovery {
        let _ = crate::win_agent_host::set_recovery_desktop(false);
    }
    set_v2_focus(Some(eff));
    Some(eff)
}

/// Consumes a pending programmatic Cranpose raise once the target window has a bound state.
pub fn take_v2_pending_raise() -> Option<(HostWindowId, cranpose::WindowState)> {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let mut st = V2_HOST_WINDOWS.lock();
    let hid = st.pending_raise?;
    let Some(hw) = st.windows.iter().find(|w| w.host_id == hid) else {
        st.pending_raise = None;
        return None;
    };
    if rec_binding == Some(hw.binding) {
        return None;
    }
    let ws = hw.window_state?;
    st.pending_raise = None;
    Some((hid, ws))
}

/// Read-only snapshot of mapped Wire ABI v2 windows and Dock tasks for `/desktop`
/// (`focused_window_id`, `managed_windows`, and `dock_tasks`), keeping legacy `/desktop`
/// `focused`/`windows` fields unchanged.
pub fn v2_desktop_state_json() -> (Option<u64>, Vec<String>, Vec<String>) {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let (focused_id, snap, dock_tasks) = {
        let st = V2_HOST_WINDOWS.lock();
        let entries = v2_window_entries_locked(&st);
        let visible_focused = st.focused.filter(|&hid| {
            st.windows
                .iter()
                .any(|w| w.host_id == hid && rec_binding != Some(w.binding))
        });
        let tasks = build_v2_dock_tasks(&entries, visible_focused, 9);
        (visible_focused.map(|id| id.0), st.windows.clone(), tasks)
    };
    let rows = snap
        .iter()
        .map(|w| {
            let kind = match w.kind {
                WindowKind::Normal => "normal",
                WindowKind::Dialog => "dialog",
                WindowKind::Popup => "popup",
                WindowKind::Tooltip => "tooltip",
            };
            let modal_scope = match w.modal_scope {
                ModalScope::None => String::from("none"),
                ModalScope::Window(owner) => alloc::format!("window:{}", owner.0),
                ModalScope::Run(run) => alloc::format!("run:{}", run.0),
            };
            let app_label = if !w.app_label.is_empty() {
                w.app_label.clone()
            } else {
                resolve_v2_window_app_label(w.binding, w.launch_id, &w.app_id)
            };
            serde_json::json!({
                "host_id": w.host_id.0,
                "local_win_id": w.local_win_id,
                "parent_host_id": w.parent_host_id.map(|id| id.0),
                "modal_scope": modal_scope,
                "launch_id": w.launch_id,
                "session_surface": w.binding.surface,
                "app_id": w.app_id,
                "app_label": app_label,
                "title": w.title,
                "kind": kind,
                "csd": w.csd,
                "focused": focused_id == Some(w.host_id.0),
                "hidden_by_recovery": rec_binding == Some(w.binding),
                "x": w.rect.x as i32,
                "y": w.rect.y as i32,
                "w": w.rect.w as i32,
                "h": w.rect.h as i32,
            })
            .to_string()
        })
        .collect();
    let dock_rows = dock_tasks
        .iter()
        .map(|t| {
            serde_json::json!({
                "host_id": t.host_id.0,
                "effective_target_id": t.effective_target_id.0,
                "app_label": t.app_label,
                "title": t.title,
                "dock_badge": t.dock_badge,
                "dock_label": t.dock_label,
                "focused": t.focused,
                "blocked_by_modal": t.blocked_by_modal,
            })
            .to_string()
        })
        .collect();
    (focused_id, rows, dock_rows)
}

/// Records updated floating coordinates of a v2 window without triggering full recomposition.
pub fn sync_v2_window_moved(host_id: HostWindowId, sx: f32, sy: f32) {
    let mut st = V2_HOST_WINDOWS.lock();
    if let Some(w) = st.windows.iter_mut().find(|w| w.host_id == host_id) {
        w.rect.x = sx;
        w.rect.y = (sy - TOP_BAR_H).max(0.0);
    }
}

/// Updates floating size of a v2 window and delivers targeted `POLL_V2(RESIZE)` to that window only.
pub fn sync_v2_window_resized(host_id: HostWindowId, w_px: f32, h_px: f32) -> bool {
    let target_body = {
        let mut st = V2_HOST_WINDOWS.lock();
        let is_focused = st.focused == Some(host_id);
        let Some(w) = st.windows.iter_mut().find(|w| w.host_id == host_id) else {
            return false;
        };
        w.rect.w = w_px.max(MIN_WIN_W);
        w.rect.h = h_px.max(MIN_WIN_H);
        let chrome = if w.csd { 0.0 } else { TITLE_BAR_H + 1.0 };
        let bw = (w.rect.w as u32).clamp(64, 3840);
        let bh = ((w.rect.h - chrome).max(64.0) as u32).clamp(64, 2160);
        if w.last_sent_resize == (bw, bh) {
            return false;
        }
        w.last_sent_resize = (bw, bh);
        let flags = if is_focused { STATE_ACTIVATED } else { 0 }
            | if w.maximized { STATE_MAXIMIZED } else { 0 };
        (bw, bh, flags)
    };
    push_v2_event_by_host_id(host_id, RESIZE, target_body.0, target_body.1, target_body.2);
    true
}

/// Sends a graceful `POLL_V2(CLOSE_REQUEST)` targeting only `host_id` (never sibling windows).
pub fn request_v2_window_close(host_id: HostWindowId) {
    let _ = push_v2_event_by_host_id(host_id, CLOSE_REQUEST, 0, 0, 0);
}

/// Toggles maximized state of a single v2 window and sends targeted `POLL_V2(RESIZE)`.
pub fn toggle_v2_window_maximize(host_id: HostWindowId, work_w: f32, work_h: f32) {
    let resize_req = {
        let mut st = V2_HOST_WINDOWS.lock();
        let res = {
            let Some(w) = st.windows.iter_mut().find(|w| w.host_id == host_id) else {
                return;
            };
            if w.maximized {
                w.maximized = false;
                if let Some(prev) = w.saved_rect.take() {
                    w.rect = prev;
                }
            } else {
                w.saved_rect = Some(w.rect);
                w.maximized = true;
                w.rect = WinRect {
                    x: 0.0,
                    y: 0.0,
                    w: work_w.max(MIN_WIN_W),
                    h: work_h.max(MIN_WIN_H),
                };
            }
            let chrome = if w.csd { 0.0 } else { TITLE_BAR_H + 1.0 };
            let bw = (w.rect.w as u32).clamp(64, 3840);
            let bh = ((w.rect.h - chrome).max(64.0) as u32).clamp(64, 2160);
            w.last_sent_resize = (bw, bh);
            let flags = STATE_ACTIVATED | if w.maximized { STATE_MAXIMIZED } else { 0 };
            (bw, bh, flags)
        };
        st.layout_rev = st.layout_rev.wrapping_add(1);
        res
    };
    let _ = push_v2_event_by_host_id(host_id, RESIZE, resize_req.0, resize_req.1, resize_req.2);
}

/// Dismisses any grabbing v2 popups (children first) and immediately clears their grab state
/// so the subsequent click reaches underlying windows cleanly.
pub fn dismiss_grabbing_v2_popups(except_host_id: Option<HostWindowId>) -> bool {
    let to_dismiss: Vec<HostWindowId> = {
        let mut st = V2_HOST_WINDOWS.lock();
        let mut ids = Vec::new();
        for w in st.windows.iter_mut().rev() {
            if matches!(w.kind, WindowKind::Popup)
                && w.grab_input
                && Some(w.host_id) != except_host_id
            {
                w.grab_input = false;
                ids.push(w.host_id);
            }
        }
        ids
    };
    let dismissed = !to_dismiss.is_empty();
    for hid in to_dismiss {
        let _ = push_v2_event_by_host_id(hid, CLOSE_REQUEST, 0, 0, 0);
    }
    dismissed
}

/// Host-level pre-dispatch filter for physical/synthetic pointer button events.
/// When a grabbing v2 popup is active and the user clicks outside it, this dismisses all
/// grabbing popups and consumes BOTH the press AND its matching release before ANY underlying
/// native Cranpose window or v2 guest window receives the click.
pub fn intercept_grabbing_popup_mouse_button(button: u8, pressed: bool, lx: f32, ly: f32) -> bool {
    let (has_grab, inside_grab) = {
        let st = V2_HOST_WINDOWS.lock();
        let mut any = false;
        let mut inside = false;
        for w in &st.windows {
            if matches!(w.kind, WindowKind::Popup) && w.grab_input {
                any = true;
                let sx = w.rect.x;
                let sy = TOP_BAR_H + w.rect.y;
                if lx >= sx && lx < sx + w.rect.w && ly >= sy && ly < sy + w.rect.h {
                    inside = true;
                }
            }
        }
        (any, inside)
    };
    let outcome = GRAB_DISMISS_GATE
        .lock()
        .on_button(button.min(15), pressed, has_grab, inside_grab);
    match outcome {
        GrabDismissOutcome::Dispatch => false,
        GrabDismissOutcome::DismissAndConsumePress => {
            let _ = dismiss_grabbing_v2_popups(None);
            true
        }
        GrabDismissOutcome::ConsumeRelease => true,
    }
}

/// Returns `true` when any v2 popup currently holds an active pointer grab.
pub fn has_grabbing_v2_popup() -> bool {
    V2_HOST_WINDOWS
        .lock()
        .windows
        .iter()
        .any(|w| matches!(w.kind, WindowKind::Popup) && w.grab_input)
}

fn map_v2_targeted_coords(host_id: HostWindowId, local_x: i32, local_y: i32) -> Option<(u32, u32)> {
    let st = V2_HOST_WINDOWS.lock();
    let w = st.windows.iter().find(|w| w.host_id == host_id)?;
    let chrome = if w.csd || !matches!(w.kind, WindowKind::Normal | WindowKind::Dialog) {
        0.0
    } else {
        TITLE_BAR_H + 1.0
    };
    let vw = w.rect.w.max(1.0);
    let vh = (w.rect.h - chrome).max(1.0);
    let fw = w.frame_geom_w.max(1);
    let fh = w.frame_geom_h.max(1);
    let body_y = (local_y as f32 - chrome).max(0.0);
    let x = ((local_x.max(0) as f32 * fw as f32 / vw) as u32).min(fw.saturating_sub(1));
    let y = ((body_y * fh as f32 / vh) as u32).min(fh.saturating_sub(1));
    Some((x, y))
}

/// Delivers targeted motion coordinates to v2 window `host_id` (used by CranVR lifted panels).
pub fn pointer_v2_targeted_motion(host_id: HostWindowId, local_x: i32, local_y: i32) {
    if let Some((x, y)) = map_v2_targeted_coords(host_id, local_x, local_y) {
        let _ = push_v2_event_by_host_id(host_id, MOTION, x, y, 0);
    }
}

/// Delivers a targeted pointer button edge to v2 window `host_id`, enforcing the exact same
/// grabbing-popup dismissal and modal-redirection contract as host-level `pointer_v2`.
/// Returns `true` when the button edge was delivered to `host_id`.
pub fn pointer_v2_targeted_button(
    host_id: HostWindowId,
    button: u8,
    pressed: bool,
) -> bool {
    let (has_grab, target_is_grab, blocking_modal) = {
        let st = V2_HOST_WINDOWS.lock();
        let any = st
            .windows
            .iter()
            .any(|w| matches!(w.kind, WindowKind::Popup) && w.grab_input);
        let inside = st.windows.iter().any(|w| {
            w.host_id == host_id && matches!(w.kind, WindowKind::Popup) && w.grab_input
        });
        let entries = v2_window_entries_locked(&st);
        let eff = resolve_blocking_modal(&entries, host_id);
        let modal = (eff != host_id).then_some(eff);
        (any, inside, modal)
    };
    match decide_targeted_window_button(
        &mut *GRAB_DISMISS_GATE_VR_TARGETED.lock(),
        host_id,
        button.min(15),
        pressed,
        has_grab,
        target_is_grab,
        blocking_modal,
    ) {
        TargetedButtonAction::DismissGrabbingPopups => {
            let _ = dismiss_grabbing_v2_popups(Some(host_id));
            false
        }
        TargetedButtonAction::ConsumeRelease => false,
        TargetedButtonAction::FocusModal(modal_child) => {
            V2_HOST_WINDOWS.lock().pending_raise = Some(modal_child);
            set_v2_focus(Some(modal_child));
            false
        }
        TargetedButtonAction::DeliverButton {
            host_id,
            linux_code,
            pressed,
            focus_target,
        } => {
            if focus_target {
                set_v2_focus(Some(host_id));
            }
            let _ = push_v2_event_by_host_id(
                host_id,
                BUTTON,
                linux_code,
                u32::from(pressed),
                0,
            );
            true
        }
    }
}

/// Delivers targeted vertical scroll wheel notches to v2 window `host_id`.
pub fn pointer_v2_targeted_wheel(host_id: HostWindowId, scroll_delta: i8) {
    if scroll_delta == 0 {
        return;
    }
    let code = if scroll_delta > 0 { 4 } else { 5 };
    let count = u32::from(scroll_delta.unsigned_abs()).clamp(1, 32);
    let _ = push_v2_event_by_host_id(host_id, WHEEL, code, count, 0);
}

/// Updates v2 shell focus to `next` (or blurs previous v2 focus when `next` is `None`),
/// always redirecting through any active blocking modal chain.
pub fn set_v2_focus(next: Option<HostWindowId>) {
    let (prev, effective_next) = {
        let mut st = V2_HOST_WINDOWS.lock();
        let resolved = next.and_then(|hid| {
            if !st.windows.iter().any(|w| w.host_id == hid) {
                return None;
            }
            let entries = v2_window_entries_locked(&st);
            Some(resolve_blocking_modal(&entries, hid))
        });
        if st.focused == resolved {
            if let (Some(req), Some(eff)) = (next, resolved)
                && eff != req
            {
                st.pending_raise = Some(eff);
            }
            return;
        }
        let old = st.focused;
        if let Some(hid) = resolved {
            if let Some(pos) = st.windows.iter().position(|w| w.host_id == hid) {
                if !matches!(st.windows[pos].kind, WindowKind::Tooltip) {
                    let w = st.windows.remove(pos);
                    st.windows.push(w);
                    st.focused = Some(hid);
                    if next != Some(hid) {
                        st.pending_raise = Some(hid);
                    }
                } else {
                    return;
                }
            } else {
                st.focused = None;
            }
        } else {
            st.focused = None;
        }
        (old, st.focused)
    };
    if let Some(old_id) = prev
        && Some(old_id) != effective_next
    {
        let _ = push_v2_event_by_host_id(old_id, FOCUS, 0, 0, 0);
    }
    if let Some(new_id) = effective_next {
        let _ = focus_v2_window(new_id);
    }
}

/// Delivers a targeted key-up to a specific v2 [`HostWindowId`] on blur.
pub fn release_v2_evdev_key(host_id: HostWindowId, code: u32) {
    let mut slot = windows();
    let Some(w) = slot
        .items
        .iter_mut()
        .find(|w| w.v2.by_host_id(host_id).is_some())
    else {
        return;
    };
    for code in release_chord(code, &mut w.v2_modifiers) {
        let _ = w.v2.push_event(host_id, KEY, code, 0, SCALE_1X_MILLI, 0);
    }
    drop(slot);
    crate::gpu_bridge::wake_smp_client_vcpu();
}

/// Routes a physical/host keyboard event directly to v2 window `host_id`.
pub fn keyboard_v2(host_id: HostWindowId, ev: InputEvent) -> bool {
    let (key, down, mut mods) = match ev {
        InputEvent::KeyDown {
            key,
            shift,
            ctrl,
            alt,
        } => (key, true, [shift, ctrl, alt]),
        InputEvent::KeyUp { key } => (key, false, [false; 3]),
        _ => return false,
    };
    let Some(code) = keycode_to_linux_evdev(key) else {
        return false;
    };
    if let KeyCode::Char(c) = key
        && "!@#$%^&*()_+QWERTYUIOP{}ASDFGHJKL:\"~|ZXCVBNM<>?".contains(c)
    {
        mods[0] = down;
    }
    let mut slot = windows();
    for w in &mut slot.items {
        if w.v2.by_host_id(host_id).is_some() {
            if !down {
                let _ = w.v2.push_event(host_id, KEY, code, 0, SCALE_1X_MILLI, 0);
            }
            for (i, modifier) in [42u32, 29, 56].into_iter().enumerate() {
                if mods[i] != w.v2_modifiers[i] {
                    let _ = w
                        .v2
                        .push_event(host_id, KEY, modifier, mods[i] as u32, SCALE_1X_MILLI, 0);
                }
            }
            w.v2_modifiers = mods;
            if down {
                let _ = w.v2.push_event(host_id, KEY, code, 1, SCALE_1X_MILLI, 0);
            }
            drop(slot);
            crate::gpu_bridge::wake_smp_client_vcpu();
            return true;
        }
    }
    false
}

/// Routes a pointer event from Cranpose directly to v2 window `host_id`.
pub fn pointer_v2(host_id: HostWindowId, kind: PointerEventKind, pos: Point, scroll: Point) {
    let mut modal_redirect: Option<HostWindowId> = None;
    let dims = {
        let mut st = V2_HOST_WINDOWS.lock();
        if matches!(kind, PointerEventKind::Down | PointerEventKind::ButtonDown(_)) {
            let entries = v2_window_entries_locked(&st);
            let eff = resolve_blocking_modal(&entries, host_id);
            if eff != host_id {
                modal_redirect = Some(eff);
                st.pending_raise = Some(eff);
            }
        }
        st.windows
            .iter()
            .find(|w| w.host_id == host_id)
            .map(|w| {
                let chrome = if w.csd || !matches!(w.kind, WindowKind::Normal | WindowKind::Dialog) {
                    0.0
                } else {
                    TITLE_BAR_H + 1.0
                };
                (
                    w.rect.w.max(1.0),
                    (w.rect.h - chrome).max(1.0),
                    w.frame_geom_w.max(1),
                    w.frame_geom_h.max(1),
                )
            })
    };
    if let Some(modal_child) = modal_redirect {
        set_v2_focus(Some(modal_child));
        return;
    }
    let Some((vw, vh, fw, fh)) = dims else {
        return;
    };
    let btn_bit_pressed = match kind {
        PointerEventKind::Down => Some((0u8, true)),
        PointerEventKind::Up => Some((0u8, false)),
        PointerEventKind::ButtonDown(btn) => Some((
            match btn {
                PointerButton::Primary => 0,
                PointerButton::Secondary => 1,
                PointerButton::Middle => 2,
                PointerButton::Back => 3,
                PointerButton::Forward => 4,
            },
            true,
        )),
        PointerEventKind::ButtonUp(btn) => Some((
            match btn {
                PointerButton::Primary => 0,
                PointerButton::Secondary => 1,
                PointerButton::Middle => 2,
                PointerButton::Back => 3,
                PointerButton::Forward => 4,
            },
            false,
        )),
        _ => None,
    };
    if let Some((btn_bit, pressed)) = btn_bit_pressed {
        let (has_grab, inside_grab) = {
            let st = V2_HOST_WINDOWS.lock();
            let any = st
                .windows
                .iter()
                .any(|w| matches!(w.kind, WindowKind::Popup) && w.grab_input);
            let inside = st.windows.iter().any(|w| {
                w.host_id == host_id && matches!(w.kind, WindowKind::Popup) && w.grab_input
            });
            (any, inside)
        };
        match GRAB_DISMISS_GATE
            .lock()
            .on_button(btn_bit, pressed, has_grab, inside_grab)
        {
            GrabDismissOutcome::DismissAndConsumePress => {
                let _ = dismiss_grabbing_v2_popups(Some(host_id));
                return;
            }
            GrabDismissOutcome::ConsumeRelease => return,
            GrabDismissOutcome::Dispatch => {}
        }
        if pressed {
            set_v2_focus(Some(host_id));
        }
    }
    if matches!(kind, PointerEventKind::Cancel) {
        let _ = push_v2_event_by_host_id(host_id, POINTER_LEAVE, 0, 0, 0);
        return;
    }
    let x = ((pos.x.max(0.0) * fw as f32 / vw) as u32).min(fw.saturating_sub(1));
    let y = ((pos.y.max(0.0) * fh as f32 / vh) as u32).min(fh.saturating_sub(1));
    let button = match kind {
        PointerEventKind::Down => Some((PointerButtonCode::Primary.linux_code(), 1)),
        PointerEventKind::Up => Some((PointerButtonCode::Primary.linux_code(), 0)),
        PointerEventKind::ButtonDown(btn) => Some((pointer_button_linux_code(btn), 1)),
        PointerEventKind::ButtonUp(btn) => Some((pointer_button_linux_code(btn), 0)),
        PointerEventKind::Move | PointerEventKind::Scroll => None,
        _ => return,
    };
    let _ = push_v2_event_by_host_id(host_id, MOTION, x, y, 0);
    if kind == PointerEventKind::Scroll {
        for (delta, positive, negative) in [(scroll.y, 4, 5), (scroll.x, 6, 7)] {
            if delta != 0.0 && delta.is_finite() {
                let count = (delta.abs() / crate::cranpose_host::WHEEL_PX_PER_NOTCH).round() as u32;
                let code = if delta > 0.0 { positive } else { negative };
                let _ = push_v2_event_by_host_id(host_id, WHEEL, code, count.clamp(1, 32), 0);
            }
        }
    }
    if let Some((btn_code, pressed)) = button {
        let _ = push_v2_event_by_host_id(host_id, BUTTON, btn_code, pressed, 0);
    }
}

fn reconcile_recovery_desktop_transition(s: &mut UiShared) -> bool {
    let cur_rev = crate::win_agent_host::recovery_ui_rev();
    let prev_rev = LAST_RECOVERY_UI_REV.load(Ordering::Relaxed);
    if cur_rev == prev_rev {
        return false;
    }
    LAST_RECOVERY_UI_REV.store(cur_rev, Ordering::Relaxed);
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    if let Some(rb) = rec_binding {
        let blurred_v2 = {
            let mut st = V2_HOST_WINDOWS.lock();
            let mut blurred = None;
            if let Some(foc) = st.focused
                && st.windows.iter().any(|w| w.host_id == foc && w.binding == rb)
            {
                if st.saved_recovery_focus.is_none() {
                    st.saved_recovery_focus = Some(foc);
                }
                st.focused = None;
                blurred = Some(foc);
            }
            if let Some(pr) = st.pending_raise
                && st.windows.iter().any(|w| w.host_id == pr && w.binding == rb)
            {
                st.pending_raise = None;
            }
            for hw in &mut st.windows {
                if hw.binding == rb {
                    hw.window_state = None;
                }
            }
            st.layout_rev = st.layout_rev.wrapping_add(1);
            blurred
        };
        if let Some(old_foc) = blurred_v2 {
            let _ = push_v2_event_by_host_id(old_foc, FOCUS, 0, 0, 0);
        }
        {
            let mut slot = windows();
            if let Some(pos) = slot.items.iter().position(|w| w.channel.id == rb) {
                slot.items[pos].v2_modifiers = [false; 3];
                let last = slot.items.len().saturating_sub(1);
                if pos != last {
                    slot.blur();
                    let mut target = slot.items.remove(pos);
                    target.drawn = 0;
                    slot.items.push(target);
                } else if let Some(w) = slot.items.last_mut() {
                    w.drawn = 0;
                }
                slot.menu = false;
            }
        }
        *DEDICATED_GUEST_WINDOW_STATE.lock() = None;
        PENDING_GUEST_RAISE.store(true, Ordering::Relaxed);
        s.desktop.close_popovers();
        s.desktop.open_or_focus(AppId::Guest);
        true
    } else {
        PENDING_GUEST_RAISE.store(false, Ordering::Relaxed);
        *DEDICATED_GUEST_WINDOW_STATE.lock() = None;
        let restored_foc = {
            let mut st = V2_HOST_WINDOWS.lock();
            let saved = st.saved_recovery_focus.take().or(st.focused);
            let entries = v2_window_entries_locked(&st);
            let next = resolve_v2_focus_after_sync(&entries, saved, &[], &[]).or_else(|| {
                entries
                    .iter()
                    .rev()
                    .find(|w| is_v2_focus_eligible(w.kind))
                    .map(|w| resolve_blocking_modal(&entries, w.host_id))
            });
            st.focused = next;
            if let Some(nf) = next {
                if let Some(pos) = st.windows.iter().position(|w| w.host_id == nf) {
                    let w = st.windows.remove(pos);
                    st.windows.push(w);
                }
                st.pending_raise = Some(nf);
            }
            st.layout_rev = st.layout_rev.wrapping_add(1);
            next
        };
        if let Some(nf) = restored_foc {
            let _ = focus_v2_window(nf);
        }
        true
    }
}

fn sync_v2_windows(
    s: &mut UiShared,
    hw_fb: &mut crate::fb::Framebuffer,
    ui: &mut crate::cranpose_host::CranposeHost,
    show_cursor: bool,
    allow_fast_blit: bool,
) -> bool {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let snaps = v2_windows_snapshot();
    // Resolve installed app labels before locking `V2_HOST_WINDOWS` to preserve lock ordering.
    let snap_labels: Vec<String> = snaps
        .iter()
        .map(|sn| resolve_v2_window_app_label(sn.binding, sn.launch_id, &sn.app_id))
        .collect();
    let work_w = s.desktop.screen_w.max(640.0);
    let work_h = (s.desktop.screen_h - TOP_BAR_H - 56.0).max(400.0);

    let work_rect = LogicalRect {
        x: 0,
        y: 0,
        w: work_w as u32,
        h: work_h as u32,
    };

    let mut changed = false;
    let mut newly_focused: Option<HostWindowId> = None;
    let mut focus_cleared = false;
    let mut frames_to_build: Vec<(HostWindowId, u64, u32, u32, Vec<u8>, bool, bool)> = Vec::new();
    let focused_before;

    {
        let mut st = V2_HOST_WINDOWS.lock();
        if st.synced_layout_rev != st.layout_rev {
            st.synced_layout_rev = st.layout_rev;
            changed = true;
        }
        focused_before = st.focused;
        // Capture the focused owner chain BEFORE removing any unmapped windows so closing a
        // modal dialog (or a nested modal and its immediate owner together) restores focus to
        // the nearest surviving eligible owner without background modals stealing focus.
        let prev_entries = v2_window_entries_locked(&st);
        let prev_owner_chain = capture_focused_owner_chain(&prev_entries, focused_before);

        let old_len = st.windows.len();
        st.windows
            .retain(|hw| snaps.iter().any(|sn| sn.host_id == hw.host_id));
        if st.windows.len() != old_len {
            changed = true;
        }

        let mut newly_mapped: Vec<HostWindowId> = Vec::new();
        for (sn, app_label) in snaps.iter().zip(snap_labels.iter()) {
            let is_overlay = matches!(sn.kind, WindowKind::Popup | WindowKind::Tooltip);
            let existing = st.windows.iter().position(|w| w.host_id == sn.host_id);
            let parent_rect = sn
                .parent_host_id
                .and_then(|pid| st.windows.iter().find(|w| w.host_id == pid).map(|w| w.rect));

            if let Some(idx) = existing {
                let hw = &mut st.windows[idx];
                if hw.title != sn.title
                    || hw.app_id != sn.app_id
                    || hw.app_label != *app_label
                    || hw.csd != sn.csd
                    || hw.kind != sn.kind
                    || hw.parent_host_id != sn.parent_host_id
                    || hw.modal_scope != sn.modal_scope
                {
                    hw.title = sn.title.clone();
                    hw.app_id = sn.app_id.clone();
                    hw.app_label = app_label.clone();
                    hw.csd = sn.csd;
                    hw.kind = sn.kind;
                    hw.parent_host_id = sn.parent_host_id;
                    hw.modal_scope = sn.modal_scope;
                    changed = true;
                }
                hw.resizable = sn.resizable;
                hw.grab_input = sn.grab_input;
                if is_overlay
                    && let (Some(pr), Some(anc)) = (parent_rect, sn.anchor)
                {
                    let clamped = LogicalRect {
                        x: pr.x as i32 + anc.x,
                        y: pr.y as i32 + anc.y,
                        w: sn.front.as_ref().map_or(anc.w, |f| f.geom_w).max(1),
                        h: sn.front.as_ref().map_or(anc.h, |f| f.geom_h).max(1),
                    }
                    .clamp_to_work_area(work_rect);
                    let nr = WinRect {
                        x: clamped.x as f32,
                        y: clamped.y as f32,
                        w: clamped.w as f32,
                        h: clamped.h as f32,
                    };
                    if (hw.rect.x - nr.x).abs() > 0.5
                        || (hw.rect.y - nr.y).abs() > 0.5
                        || (hw.rect.w - nr.w).abs() > 0.5
                        || (hw.rect.h - nr.h).abs() > 0.5
                    {
                        hw.rect = nr;
                        st.layout_rev = st.layout_rev.wrapping_add(1);
                        changed = true;
                    }
                }
            } else {
                let count = st.windows.len();
                let chrome = if sn.csd || is_overlay { 0.0 } else { TITLE_BAR_H + 1.0 };
                let (fw, fh) = sn
                    .front
                    .as_ref()
                    .map_or((960.0, 680.0), |f| (f.geom_w as f32, f.geom_h as f32));
                let rect = if is_overlay
                    && let (Some(pr), Some(anc)) = (parent_rect, sn.anchor)
                {
                    let clamped = LogicalRect {
                        x: pr.x as i32 + anc.x,
                        y: pr.y as i32 + anc.y,
                        w: (fw as u32).max(anc.w).max(1),
                        h: (fh as u32).max(anc.h).max(1),
                    }
                    .clamp_to_work_area(work_rect);
                    WinRect {
                        x: clamped.x as f32,
                        y: clamped.y as f32,
                        w: clamped.w as f32,
                        h: clamped.h as f32,
                    }
                } else {
                    let w = fw.clamp(MIN_WIN_W, work_w.max(MIN_WIN_W));
                    let h = (fh + chrome).clamp(MIN_WIN_H, work_h.max(MIN_WIN_H));
                    let x = (64.0 + ((count % 6) as f32) * 38.0).min((work_w - w).max(0.0));
                    let y = (20.0 + ((count % 6) as f32) * 30.0).min((work_h - h).max(0.0));
                    WinRect { x, y, w, h }
                };
                st.windows.push(V2HostWindow {
                    host_id: sn.host_id,
                    binding: sn.binding,
                    local_win_id: sn.local_win_id,
                    parent_host_id: sn.parent_host_id,
                    launch_id: sn.launch_id,
                    kind: sn.kind,
                    modal_scope: sn.modal_scope,
                    csd: sn.csd,
                    resizable: sn.resizable,
                    grab_input: sn.grab_input,
                    app_label: app_label.clone(),
                    title: sn.title.clone(),
                    app_id: sn.app_id.clone(),
                    rect,
                    saved_rect: None,
                    maximized: false,
                    bitmap: None,
                    bitmap_seq: 0,
                    frame_geom_w: fw as u32,
                    frame_geom_h: fh as u32,
                    last_sent_resize: (0, 0),
                    window_state: None,
                });
                st.layout_rev = st.layout_rev.wrapping_add(1);
                newly_mapped.push(sn.host_id);
                changed = true;
            }

            if let Some(frame) = sn.front.as_ref()
                && let Some(hw) = st.windows.iter().find(|w| w.host_id == sn.host_id)
                && frame.commit_seq > hw.bitmap_seq
                && let Some(cropped) = frame.crop_visible_geometry()
            {
                let same_size = hw.bitmap.is_some()
                    && hw.frame_geom_w == frame.geom_w
                    && hw.frame_geom_h == frame.geom_h;
                let can_fb = allow_fast_blit
                    && !changed
                    && rec_binding != Some(sn.binding)
                    && same_size
                    && st.focused == Some(sn.host_id)
                    && !is_overlay
                    && !s.desktop.has_popover()
                    && s.desktop.toast_text.is_empty();
                frames_to_build.push((
                    sn.host_id,
                    frame.commit_seq,
                    frame.geom_w,
                    frame.geom_h,
                    cropped,
                    hw.csd,
                    can_fb,
                ));
            }
        }

        let cur_entries: Vec<V2WindowEntry> = st
            .windows
            .iter()
            .filter(|w| rec_binding != Some(w.binding))
            .map(|w| V2WindowEntry {
                host_id: w.host_id,
                session_id: w.binding.surface,
                run_id: cranos_runtime::focus_contract::RunId(u64::from(w.launch_id)),
                parent_host_id: w.parent_host_id,
                kind: w.kind,
                modal_scope: w.modal_scope,
                app_label: w.app_label.clone(),
                title: w.title.clone(),
            })
            .collect();
        let visible_newly_mapped: Vec<HostWindowId> = newly_mapped
            .iter()
            .copied()
            .filter(|&hid| {
                st.windows
                    .iter()
                    .any(|w| w.host_id == hid && rec_binding != Some(w.binding))
            })
            .collect();
        let next_focused = resolve_v2_focus_after_sync(
            &cur_entries,
            focused_before,
            &prev_owner_chain,
            &visible_newly_mapped,
        );
        if next_focused != focused_before {
            st.focused = next_focused;
            if let Some(nf) = next_focused {
                if let Some(pos) = st.windows.iter().position(|w| w.host_id == nf) {
                    let w = st.windows.remove(pos);
                    st.windows.push(w);
                }
                st.pending_raise = Some(nf);
                newly_focused = Some(nf);
            } else {
                st.pending_raise = None;
                focus_cleared = true;
            }
            changed = true;
        }
        st.synced_layout_rev = st.layout_rev;
    }

    if let Some(new_foc) = newly_focused {
        if let Some(old_foc) = focused_before
            && old_foc != new_foc
        {
            let _ = push_v2_event_by_host_id(old_foc, FOCUS, 0, 0, 0);
        }
        let _ = focus_v2_window(new_foc);
    } else if focus_cleared
        && let Some(old_foc) = focused_before
    {
        let _ = push_v2_event_by_host_id(old_foc, FOCUS, 0, 0, 0);
    }

    if let Some((_, ws)) = take_v2_pending_raise() {
        let _ = ui.raise_window_by_state(ws);
        changed = true;
    }

    for (hid, seq, gw, gh, pixels, csd, can_fb) in frames_to_build {
        let top_chrome_px = if csd { 0 } else { (TITLE_BAR_H + 1.0) as u32 };
        let corner_r = if csd { 10 } else { 14 };
        if can_fb
            && let Some(ws) = v2_window_state(hid)
            && ui.fast_blit_window_body_by_state(
                ws,
                top_chrome_px,
                if csd { 1 } else { 2 },
                corner_r,
                gw,
                gh,
                &pixels,
                hw_fb,
                show_cursor,
            )
        {
            let mut st = V2_HOST_WINDOWS.lock();
            if let Some(hw) = st.windows.iter_mut().find(|w| w.host_id == hid) {
                hw.bitmap_seq = seq;
            }
            continue;
        }
        if let Ok(img) = ImageBitmap::from_rgba8(gw, gh, pixels) {
            let mut st = V2_HOST_WINDOWS.lock();
            if let Some(hw) = st.windows.iter_mut().find(|w| w.host_id == hid) {
                let is_overlay = matches!(hw.kind, WindowKind::Popup | WindowKind::Tooltip);
                let chrome = if hw.csd || is_overlay { 0.0 } else { TITLE_BAR_H + 1.0 };
                let first_frame = hw.bitmap.is_none();
                hw.bitmap = Some(img);
                hw.bitmap_seq = seq;
                hw.frame_geom_w = gw;
                hw.frame_geom_h = gh;
                if first_frame && !hw.maximized {
                    let nw = (gw as f32).clamp(if is_overlay { 16.0 } else { MIN_WIN_W }, work_w);
                    let nh = (gh as f32 + chrome)
                        .clamp(if is_overlay { 16.0 } else { MIN_WIN_H }, work_h);
                    hw.rect.w = nw;
                    hw.rect.h = nh;
                    st.layout_rev = st.layout_rev.wrapping_add(1);
                }
                changed = true;
            }
        }
    }

    changed
}

/// Renders every mapped Wire ABI v2 guest window as an independent CranOS floating/CSD/popup window.
#[allow(non_snake_case)]
#[composable(no_skip)]
pub fn V2Windows(revision: u64, shared: Rc<RefCell<UiShared>>) {
    let _ = revision;
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let (wins, focused_id, layout_rev) = {
        let st = V2_HOST_WINDOWS.lock();
        let visible: Vec<V2HostWindow> = st
            .windows
            .iter()
            .filter(|w| rec_binding != Some(w.binding))
            .cloned()
            .collect();
        (visible, st.focused, st.layout_rev)
    };
    for win in wins {
        let hid = win.host_id;
        let is_foc = focused_id == Some(hid);
        let sh = Rc::clone(&shared);
        key(hid.0, move || {
            V2GuestWindowFrame(win.clone(), is_foc, layout_rev, Rc::clone(&sh));
        });
    }
}

#[allow(non_snake_case)]
#[composable(no_skip)]
fn V2GuestWindowFrame(
    win: V2HostWindow,
    focused: bool,
    layout_rev: u64,
    shared: Rc<RefCell<UiShared>>,
) {
    let hid = win.host_id;
    let is_overlay = matches!(win.kind, WindowKind::Popup | WindowKind::Tooltip);
    let is_csd = win.csd || is_overlay;
    let corner_r = if is_overlay {
        8.0
    } else if is_csd {
        10.0
    } else {
        14.0
    };
    let display_title = if !win.title.is_empty() {
        win.title.clone()
    } else if !win.app_id.is_empty() {
        win.app_id.clone()
    } else {
        format!("Window #{}", win.local_win_id)
    };
    let win_state = rememberWindowStateAt(win.rect.x, TOP_BAR_H + win.rect.y, win.rect.w, win.rect.h);
    bind_v2_window_state(hid, win_state);
    let applied_rev = cranpose::rememberMutableStateOf(|| layout_rev);
    if applied_rev.get_non_reactive() != layout_rev {
        applied_rev.set(layout_rev);
        win_state.set_position(Some(Point::new(win.rect.x, TOP_BAR_H + win.rect.y)));
        win_state.set_size(Size::new(win.rect.w, win.rect.h));
    }
    let cur_size = win_state.size();
    let cur_w = cur_size.width;
    let cur_h = cur_size.height;

    let can_resize = !is_overlay && win.resizable && !win.maximized;
    let sh_res = Rc::clone(&shared);
    let mut win_cfg = WindowConfig::borderless_for_state(&display_title, win_state)
        .with_transparent(true)
        .with_shadow(!is_overlay && !win.maximized)
        .with_resizable(can_resize)
        .with_min_size(
            if is_overlay { 16.0 } else { MIN_WIN_W },
            if is_overlay { 16.0 } else { MIN_WIN_H },
        )
        .on_moved(move |sx, sy| {
            sync_v2_window_moved(hid, sx, sy);
        })
        .on_resized(move |w, h| {
            if sync_v2_window_resized(hid, w, h) {
                sh_res.borrow_mut().notify();
            }
        })
        .on_close_requested(move || {
            request_v2_window_close(hid);
        });
    if is_overlay {
        win_cfg = win_cfg.with_level(WindowLevel::AlwaysOnTop);
    }

    let border_col = if is_overlay {
        Color::from_rgb_u8(255, 255, 255).with_alpha(0.10)
    } else if is_csd {
        Color::from_rgb_u8(255, 255, 255).with_alpha(if focused { 0.18 } else { 0.08 })
    } else if focused {
        Color::from_rgb_u8(255, 255, 255).with_alpha(0.28)
    } else {
        Color::from_rgb_u8(255, 255, 255).with_alpha(0.12)
    };
    let title_bg = if focused {
        Color::from_rgb_u8(24, 34, 56).with_alpha(0.80)
    } else {
        Color::from_rgb_u8(16, 23, 38).with_alpha(0.70)
    };
    let body_bg = if is_overlay {
        Color::from_rgb_u8(0, 0, 0).with_alpha(0.0)
    } else {
        Color::from_rgb_u8(12, 18, 30).with_alpha(0.92)
    };
    let bitmap = win.bitmap.clone();
    let maximized = win.maximized;
    let sh_max = Rc::clone(&shared);
    let sh_foc = Rc::clone(&shared);

    Box(
        Modifier::empty().window(win_cfg).size_points(cur_w, cur_h),
        BoxSpec::default(),
        move || {
            let bmp = bitmap.clone();
            let ttl = display_title.clone();
            let sh_m = Rc::clone(&sh_max);
            let sh_f = Rc::clone(&sh_foc);
            Column(
                Modifier::empty()
                    .fill_max_size()
                    .background(body_bg)
                    .rounded_corners(corner_r)
                    .border(1.0, border_col, RoundedCornerShape::uniform(corner_r))
                    .clip_to_bounds(),
                ColumnSpec::default(),
                move || {
                    if !is_csd {
                        let ttl_inner = ttl.clone();
                        let sh_m2 = Rc::clone(&sh_m);
                        let sh_f2 = Rc::clone(&sh_f);
                        Row(
                            Modifier::empty()
                                .fill_max_width()
                                .height(TITLE_BAR_H)
                                .background(title_bg)
                                .padding_symmetric(12.0, 0.0),
                            RowSpec::default()
                                .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                .vertical_alignment(VerticalAlignment::CenterVertically),
                            move || {
                                let ttl_drag = ttl_inner.clone();
                                let mut drag_mod = Modifier::empty()
                                    .test_tag("window:title")
                                    .weight(1.0)
                                    .fill_max_height();
                                if !maximized {
                                    drag_mod = drag_mod.window_drag_area(|| {}, || {});
                                }
                                Row(
                                    drag_mod,
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::spaced_by(8.0))
                                        .vertical_alignment(VerticalAlignment::CenterVertically),
                                    move || {
                                        Text(
                                            ttl_drag.clone(),
                                            Modifier::empty(),
                                            de_txt(
                                                if focused {
                                                    Color::from_rgb_u8(241, 245, 249)
                                                } else {
                                                    Color::from_rgb_u8(164, 178, 200)
                                                },
                                                12.5,
                                            ),
                                        );
                                    },
                                );
                                let sh_m3 = Rc::clone(&sh_m2);
                                let sh_f3 = Rc::clone(&sh_f2);
                                Row(
                                    Modifier::empty(),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::spaced_by(7.0))
                                        .vertical_alignment(VerticalAlignment::CenterVertically),
                                    move || {
                                        let sh_mx = Rc::clone(&sh_m3);
                                        TrafficDot(
                                            "window:zoom",
                                            if maximized { "=" } else { "+" },
                                            Color::from_rgb_u8(40, 200, 64),
                                            move || {
                                                let (ww, wh) = {
                                                    let s = sh_mx.borrow();
                                                    (
                                                        s.desktop.screen_w,
                                                        (s.desktop.screen_h - TOP_BAR_H - 56.0)
                                                            .max(MIN_WIN_H),
                                                    )
                                                };
                                                toggle_v2_window_maximize(hid, ww, wh);
                                                sh_mx.borrow_mut().notify();
                                            },
                                        );
                                        let sh_cl = Rc::clone(&sh_f3);
                                        TrafficDot(
                                            "window:close",
                                            "x",
                                            Color::from_rgb_u8(255, 95, 87),
                                            move || {
                                                request_v2_window_close(hid);
                                                sh_cl.borrow_mut().notify();
                                            },
                                        );
                                    },
                                );
                            },
                        );
                        Box(
                            Modifier::empty()
                                .fill_max_width()
                                .height(1.0)
                                .background(Color::from_rgb_u8(255, 255, 255).with_alpha(0.10)),
                            BoxSpec::default(),
                            || {},
                        );
                    }
                    let img_opt = bmp.clone();
                    Box(
                        Modifier::empty()
                            .test_tag("guest:view")
                            .fill_max_width()
                            .weight(1.0)
                            .draw_behind(move |scope| {
                                if let Some(ref img) = img_opt {
                                    scope.draw_image(img.clone());
                                }
                            })
                            .pointer_input(hid.0, move |scope| async move {
                                scope
                                    .await_pointer_event_scope(|events| async move {
                                        loop {
                                            let ev = events.await_pointer_event().await;
                                            pointer_v2(hid, ev.kind, ev.position, ev.scroll_delta);
                                        }
                                    })
                                    .await;
                            }),
                        BoxSpec::default(),
                        || {},
                    );
                },
            );
        },
    );
}

/// Updates CSD decoration mode, active window count, and interactive move requests from `wl_headless` / `x11`.
pub fn update_surface_meta(id: Binding, flags: u64, active_windows: u32) {
    let mut slot = windows();
    if let Some(w) = slot.find(id) {
        let csd = (flags & SURFACE_META_CSD) != 0;
        let wins = active_windows.max(1);
        if w.client_decorations != csd || w.active_windows != wins {
            w.client_decorations = csd;
            w.active_windows = wins;
            w.meta_dirty = true;
        }
        if (flags & SURFACE_META_START_MOVE) != 0 {
            w.pending_move_drag = true;
        }
    }
}

/// Returns `true` when the currently visible foreground guest surface draws its own client-side decorations.
pub fn is_client_decorated() -> bool {
    let slot = windows();
    if slot.menu {
        return false;
    }
    slot.items
        .last()
        .is_some_and(|w| w.front.is_some() && w.client_decorations)
}

/// Returns `true` and clears any pending `xdg_toplevel.move` drag request from the foreground guest.
pub fn take_move_drag_request() -> bool {
    let mut slot = windows();
    if let Some(w) = slot.items.last_mut()
        && w.pending_move_drag
    {
        w.pending_move_drag = false;
        return true;
    }
    false
}

/// Returns active container metadata for the Global System Menu Bar's `Container` menu.
pub fn focused_container_info() -> Option<FocusedContainerInfo> {
    let slot = windows();
    if slot.menu {
        return None;
    }
    let w = slot.items.last()?;
    let cat = catalog();
    let (label, image) = w
        .app
        .and_then(|i| cat.get(i))
        .map(|e| (e.label.clone(), String::from(e.image())))
        .unwrap_or_else(|| {
            (
                w.shared_title
                    .clone()
                    .unwrap_or_else(|| String::from("Container")),
                String::new(),
            )
        });
    Some(FocusedContainerInfo {
        binding: w.channel.id,
        app_index: w.app,
        label,
        image,
        saved: w.saved,
        client_decorations: w.client_decorations,
        active_windows: w.active_windows.max(1),
    })
}

/// Lists all currently active running container sessions `(surface_id, label, is_foreground)`.
pub fn active_sessions_info() -> Vec<(u64, String, bool)> {
    let slot = windows();
    let cat = catalog();
    let last_idx = slot.items.len().saturating_sub(1);
    slot.items
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let lbl = w
                .shared_title
                .clone()
                .or_else(|| w.app.and_then(|idx| cat.get(idx)).map(|e| e.label.clone()))
                .unwrap_or_else(|| format!("Container #{}", w.channel.id.surface));
            (w.channel.id.surface, lbl, !slot.menu && i == last_idx)
        })
        .collect()
}

fn windows() -> SpinMutexGuard<'static, Windows> {
    WINDOWS.lock()
}

impl Window {
    fn is_app_window(&self) -> bool {
        self.app.is_some() || self.shared_title.is_some()
    }

    fn focus(&mut self, focused: bool, now: u64) {
        if self.focused == focused { return; }
        self.focused = focused;
        self.modifiers = [false; 3];
        if !focused {
            self.pressed_buttons = 0;
        }
        let id = self.channel.id;
        if id.instance != 0 {
            self.channel.push(id, FOCUS, focused as u32, 0, now);
        }
    }
}

impl Windows {
    fn find(&mut self, id: Binding) -> Option<&mut Window> {
        self.items.iter_mut().find(|w| w.channel.id == id)
    }

    fn blur(&mut self) {
        if let Some(w) = self.items.last_mut() {
            w.focus(false, cpu::now_nanos());
        }
    }
}

/// A zero target toggles the session picker. A stale action cannot switch
/// a replacement surface or revive a cancelled instance.
pub fn select(from: u64, to: u64) -> bool {
    let mut slots = windows();
    let Some(w) = slots.items.last() else { return false };
    if w.channel.id.surface != from || !w.is_app_window() { return false; }
    if to == 0 {
        slots.blur();
        slots.menu = !slots.menu;
        if !slots.menu
            && let Some(cur) = slots.items.last_mut()
        {
            cur.drawn = 0;
        }
    } else {
        let Some(i) = slots.items.iter().position(|w| w.channel.id.surface == to) else { return false };
        slots.blur();
        let mut next = slots.items.remove(i);
        next.opening = true;
        next.drawn = 0;
        slots.items.push(next);
        slots.menu = false;
    }
    true
}

pub fn has_apps() -> bool {
    windows().items.last().is_some_and(Window::is_app_window)
}

/// Brings an existing live guest surface (e.g. a shared Zygote group host) to the foreground.
pub fn focus_surface(target_surface: u64) -> bool {
    let mut slots = windows();
    let Some(i) = slots.items.iter().position(|w| w.channel.id.surface == target_surface) else {
        return false;
    };
    slots.blur();
    let mut next = slots.items.remove(i);
    next.opening = true;
    next.drawn = 0;
    slots.items.push(next);
    slots.menu = false;
    true
}

/// Metadata for one live Linux or remote window surface, keyed by its monotonic [`Binding`].
#[derive(Clone, Debug)]
pub struct LiveSurfaceInfo {
    pub binding: Binding,
    pub title: String,
    pub app_index: Option<usize>,
    pub saved: bool,
    pub size: (u32, u32),
}

/// Result of reading one isolated live window surface by its generation-checked [`Binding`].
pub enum LiveSurfaceCapture {
    Missing,
    Unchanged,
    Ready {
        seq: u64,
        width: u32,
        height: u32,
        bitmap: ImageBitmap,
    },
}

/// Lists all active live guest surfaces in front-to-back order (foreground first) with their
/// individual `Binding` identities so distinct apps are never conflated under `AppId::Guest`.
pub fn list_live_surfaces() -> Vec<LiveSurfaceInfo> {
    let slot = windows();
    slot.items
        .iter()
        .rev()
        .map(|w| {
            let title = if w.channel.id.instance == 0 {
                String::from("Remote display")
            } else {
                let cat = catalog();
                w.app
                    .and_then(|i| cat.get(i))
                    .map_or_else(|| String::from("Linux"), |a| a.label.clone())
            };
            LiveSurfaceInfo {
                binding: w.channel.id,
                title,
                app_index: w.app,
                saved: w.saved,
                size: w.size,
            }
        })
        .collect()
}

/// Brings the live surface identified by `binding` to the foreground of the guest viewport.
/// Returns `false` if the surface was closed or its binding is stale.
pub fn focus_live_surface(binding: Binding) -> bool {
    let mut slot = windows();
    let Some(i) = slot.items.iter().position(|w| w.channel.id == binding) else {
        return false;
    };
    let last = slot.items.len() - 1;
    if i != last {
        slot.blur();
        let mut next = slot.items.remove(i);
        next.opening = true;
        next.drawn = 0;
        slot.items.push(next);
    } else {
        let was_menu = slot.menu;
        if let Some(w) = slot.items.last_mut() {
            w.opening = true;
            if was_menu {
                w.drawn = 0;
            }
        }
    }
    slot.menu = false;
    true
}

/// Returns an `Arc`-cloned isolated RGBA8 `ImageBitmap` for `binding` if its frame sequence
/// exceeds `after_seq`, preventing overlapping windows from leaking pixels into lifted VR panels.
pub fn capture_live_surface(binding: Binding, after_seq: u64) -> LiveSurfaceCapture {
    let stale_raw = {
        let slot = windows();
        let Some(w) = slot.items.iter().find(|w| w.channel.id == binding) else {
            return LiveSurfaceCapture::Missing;
        };
        if w.seq == 0 || w.size.0 == 0 || w.size.1 == 0 {
            return LiveSurfaceCapture::Unchanged;
        }
        if w.seq <= after_seq {
            return LiveSurfaceCapture::Unchanged;
        }
        if w.front_seq == w.seq
            && let Some(bitmap) = w.front.clone()
        {
            return LiveSurfaceCapture::Ready {
                seq: w.seq,
                width: w.size.0,
                height: w.size.1,
                bitmap,
            };
        }
        match w.raw_rgba.as_ref() {
            Some(raw) => Some((w.seq, w.size, raw.clone())),
            None => match w.front.clone() {
                Some(bitmap) => {
                    return LiveSurfaceCapture::Ready {
                        seq: w.seq,
                        width: w.size.0,
                        height: w.size.1,
                        bitmap,
                    };
                }
                None => return LiveSurfaceCapture::Unchanged,
            },
        }
    };
    let Some((seq, (width, height), raw)) = stale_raw else {
        return LiveSurfaceCapture::Unchanged;
    };
    let Ok(bitmap) = ImageBitmap::from_rgba8(width, height, raw) else {
        return LiveSurfaceCapture::Unchanged;
    };
    {
        let mut slot = windows();
        if let Some(w) = slot
            .items
            .iter_mut()
            .find(|w| w.channel.id == binding && w.seq == seq)
        {
            w.front = Some(bitmap.clone());
            w.front_seq = seq;
        }
    }
    LiveSurfaceCapture::Ready {
        seq,
        width,
        height,
        bitmap,
    }
}

pub struct Lease(pub Binding, Option<String>);

struct OpenSpec {
    instance: u64,
    origin: Option<(u32, u32)>,
    app: Option<usize>,
    saved: bool,
    shared_title: Option<String>,
    profile_id: Option<String>,
    profile_program: Option<String>,
    fixed_mode: bool,
}

impl Lease {
    // Instance zero belongs to the CRNW connection. Build and application IDs are nonzero.
    pub fn attach(instance: u64, origin: Option<(u32, u32)>) -> Result<Self, &'static str> {
        Self::open(OpenSpec {
            instance,
            origin,
            app: None,
            saved: false,
            shared_title: None,
            profile_id: None,
            profile_program: None,
            fixed_mode: false,
        })
    }

    pub fn application_for_profile(
        instance: u64,
        index: usize,
        saved: bool,
        profile_id: Option<String>,
    ) -> Result<Self, &'static str> {
        Self::open(OpenSpec {
            instance,
            origin: None,
            app: Some(index),
            saved,
            shared_title: None,
            profile_id,
            profile_program: None,
            fixed_mode: false,
        })
    }

    pub fn shared_group(instance: u64, title: String, saved: bool) -> Result<Self, &'static str> {
        Self::open(OpenSpec {
            instance,
            origin: None,
            app: None,
            saved,
            shared_title: Some(title),
            profile_id: None,
            profile_program: None,
            fixed_mode: false,
        })
    }

    /// Opens a shared guest window for a fixed-mode scanout guest (such as UEFI Bochs VBE)
    /// that cannot resize to match the host viewport and auto-fits `AppId::Guest` 1:1 instead.
    pub fn fixed_mode_group(instance: u64, title: String) -> Result<Self, &'static str> {
        Self::open(OpenSpec {
            instance,
            origin: None,
            app: None,
            saved: false,
            shared_title: Some(title),
            profile_id: None,
            profile_program: None,
            fixed_mode: true,
        })
    }

    pub fn profile_app(
        instance: u64,
        title: String,
        profile_id: String,
        program: String,
        saved: bool,
    ) -> Result<Self, &'static str> {
        Self::open(OpenSpec {
            instance,
            origin: None,
            app: None,
            saved,
            shared_title: Some(title),
            profile_id: Some(profile_id),
            profile_program: Some(program),
            fixed_mode: false,
        })
    }

    fn open(spec: OpenSpec) -> Result<Self, &'static str> {
        let OpenSpec {
            instance,
            origin,
            app,
            saved,
            shared_title,
            profile_id,
            profile_program,
            fixed_mode,
        } = spec;
        let mut slots = windows();
        let is_multi = app.is_some() || shared_title.is_some();
        if slots.items.iter().any(|w| !w.is_app_window() || !is_multi)
            || slots.items.len() >= crate::tools::APP_SLOTS
        {
            return Err("guest window busy");
        }
        if saved
            && let Some(candidate) = app
            && {
                let cat = catalog();
                slots.items.iter().any(|w| {
                    w.saved
                        && w.app.is_some_and(|running| {
                            linux_app::saved_home_conflict(&cat, running, candidate)
                        })
                })
            }
        {
            return Err("Saved session already running. Use Resume or Temporary.");
        }
        slots.blur();
        slots.menu = false;
        let id = Binding {
            instance,
            surface: cranos_runtime::lifecycle::allocate_id(),
        };
        let (clip_label, clip_policy) = if let Some(idx) = app {
            let cat = catalog();
            cat.get(idx).map_or_else(
                || (String::from("Container"), cranos_runtime::clipboard::ClipboardPolicy::Manual),
                |e| (e.label.clone(), e.clipboard_policy),
            )
        } else {
            (
                shared_title
                    .clone()
                    .unwrap_or_else(|| String::from("Container")),
                cranos_runtime::clipboard::ClipboardPolicy::Manual,
            )
        };
        slots.items.push(Window {
            saved,
            app,
            channel: Channel::new(id),
            front: None,
            raw_rgba: None,
            front_seq: 0,
            size: (0, 0),
            viewport: (0, 0),
            opening: true,
            origin,
            focused: false,
            modifiers: [false; 3],
            idle_until: 0,
            active_until: 0,
            seq: 0,
            drawn: 0,
            presented: 0,
            input_ns: None,
            latency_us: 0,
            input_frames: 0,
            last_tick: cpu::now_nanos(),
            max_tick_us: 0,
            gpu_imports: 0,
            cpu_imports: 0,
            venus_imports: 0,
            fast_blits: 0,
            import_us: 0,
            render: None,
            inbox_supported: false,
            live_grants_supported: false,
            client_decorations: false,
            active_windows: 1,
            pending_move_drag: false,
            meta_dirty: false,
            shared_title,
            profile_id,
            profile_program,
            fixed_mode,
            fixed_fit: cranos_runtime::win_platform::FixedGuestFit::new(),
            pressed_buttons: 0,
            open_inbox: VecDeque::new(),
            v2: WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET),
            pending_v2_move: None,
            v2_modifiers: [false; 3],
        });
        drop(slots);
        crate::clipboard::register_container(id, clip_label, clip_policy);
        Ok(Self(id, None))
    }

    /// Gives the window of a group host to one application.
    pub fn set_application(
        &self,
        index: Option<usize>,
        entry: &linux_app::Entry,
        profile_id: Option<String>,
    ) {
        let mut slots = windows();
        if let Some(w) = slots.items.iter_mut().find(|w| w.channel.id == self.0) {
            w.app = index;
            w.shared_title = index.is_none().then(|| entry.label.clone());
            w.profile_program = index.is_none().then(|| String::from(entry.program()));
            w.profile_id = profile_id;
        }
    }

    pub fn failed(&mut self, result: &str) {
        self.1 = Some(
            result
                .lines()
                .next()
                .unwrap_or("Linux stopped")
                .chars()
                .take(115)
                .collect(),
        );
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut slots = windows();
        let Some(i) = slots.items.iter().position(|w| w.channel.id == self.0) else { return };
        slots.items.remove(i);
        if i == slots.items.len() {
            slots.menu = false;
            if let Some(next) = slots.items.last_mut() { next.opening = true; }
        }
        slots.closed = Some(self.1.take().unwrap_or_default());
        drop(slots);
        let _ = purge_v2_binding(self.0);
        crate::clipboard::unregister_container(self.0);
    }
}

pub fn surface() -> u64 {
    windows().items.last().map_or(0, |w| w.channel.id.surface)
}

/// Returns the active (frontmost) live guest container binding, if any.
pub fn active_binding() -> Option<Binding> {
    windows().items.last().map(|w| w.channel.id)
}

static PENDING_CLOSES: crate::sync::SpinMutex<Vec<(u64, u64, bool, u64)>> =
    crate::sync::SpinMutex::new(Vec::new());

/// The supervisor of a group gives its applications 5 seconds to end.
const GROUP_CLOSE_NS: u64 = 10_000_000_000;

fn close_after(id: Binding, app: bool, wait_ns: u64) {
    let deadline = crate::cpu::now_nanos().saturating_add(wait_ns);
    let mut q = PENDING_CLOSES.lock();
    if !q.iter().any(|e| e.0 == id.surface) {
        q.push((id.surface, id.instance, app, deadline));
    }
}

/// Force-closes any guest that did not end by its deadline: an app without its
/// hibernate-on-close snapshot (e.g. legacy images without `cranos_snap_wait`) or a group host.
pub fn poll_pending_closes(now_ns: u64) {
    let mut expired = Vec::new();
    {
        let mut q = PENDING_CLOSES.lock();
        let mut i = 0;
        while i < q.len() {
            let (surface, instance, app, deadline) = q[i];
            let still_alive = windows().items.iter().any(|w| w.channel.id.surface == surface);
            if !still_alive {
                q.swap_remove(i);
            } else if now_ns >= deadline {
                q.swap_remove(i);
                expired.push((instance, app));
            } else {
                i += 1;
            }
        }
    }
    for (instance, app) in expired {
        crate::tools::close_guest(instance, app);
    }
}

pub fn close(surface: u64) {
    let target = windows()
        .items
        .iter()
        .find(|w| w.channel.id.surface == surface)
        .map(|w| (w.channel.id, w.is_app_window(), w.channel.frames));
    if let Some((id, app, frames)) = target {
        if id.instance == 0 {
            crate::remote_window::close_active(true);
        } else if crate::zygote_bridge::request_shutdown(id) {
            close_after(id, app, GROUP_CLOSE_NS);
        } else if app
            && frames > 0
            && !crate::zygote_bridge::is_zygote_host(id)
            && (crate::svm_smp::request_app_snapshot_by_surface(surface, true)
                || crate::svm::request_single_vcpu_snapshot_by_surface(surface, true))
        {
            close_after(id, app, 2_000_000_000);
        } else {
            crate::tools::close_guest(id.instance, app);
        }
    }
}

/// Closes a live guest surface only if its generation-checked [`Binding`] is still active.
pub fn close_binding(binding: Binding) -> bool {
    let target = windows()
        .items
        .iter()
        .find(|w| w.channel.id == binding)
        .map(Window::is_app_window);
    let Some(app) = target else {
        return false;
    };
    if binding.instance == 0 {
        crate::remote_window::close_active(true);
    } else if crate::zygote_bridge::request_shutdown(binding) {
        close_after(binding, app, GROUP_CLOSE_NS);
    } else {
        crate::tools::close_guest(binding.instance, app);
    }
    true
}

pub fn record_render(owner: Binding, backend: Backend, stats: Stats) {
    if let Some(w) = windows().find(owner) {
        w.render = Some((backend, stats));
    }
}

/// This is surface format conversion only. The application owns rendering.
pub fn import_xrgb(id: Binding, width: u32, height: u32, pixels: &mut [u8]) {
    let Some(first_gpu) = windows().find(id).map(|w| w.gpu_imports == 0) else {
        return;
    };
    let start = cpu::now_nanos();
    let gpu = crate::nvgpu_ui::is_ready()
        && crate::vram_arbiter::can_submit_ui_gpu()
        && crate::nvgpu_exec::with_compute(|st| {
            st.import_xrgb(pixels, width, height, first_gpu)
        }).unwrap_or_else(|err| {
            crate::kprintln!("[surface] {err}, switching to CPU conversion");
            false
        });
    if !gpu {
        cranos_runtime::surface::convert_xrgb(pixels);
    }
    let elapsed_us = cpu::now_nanos().saturating_sub(start) / 1000;
    let mut slot = windows();
    if let Some(w) = slot.find(id) {
        if gpu {
            w.gpu_imports += 1;
        } else {
            w.cpu_imports += 1;
        }
        w.import_us = elapsed_us;
    }
}

fn publish_imported(
    id: Binding,
    width: u32,
    height: u32,
    pixels: &mut Vec<u8>,
    start: u64,
    venus: bool,
) -> bool {
    let mut slot = windows();
    let Some(w) = slot.find(id) else { return false };
    let now = cpu::now_nanos();
    if !w.channel.publish(id, width, height, pixels, now) {
        return false;
    }
    w.cpu_imports += 1;
    if venus {
        w.venus_imports += 1;
    }
    w.import_us = now.saturating_sub(start) / 1000;
    true
}

/// A direct Venus import still uses the CPU to snapshot the GPU output.
pub fn publish_venus(id: Binding, width: u32, height: u32, pixels: &mut Vec<u8>, start: u64) -> bool {
    publish_imported(id, width, height, pixels, start, true)
}

/// Publishes an XRGB frame already converted to RGBA on a dedicated SMP AP core.
pub fn publish_cpu_xrgb(id: Binding, width: u32, height: u32, pixels: &mut Vec<u8>, start: u64) -> bool {
    publish_imported(id, width, height, pixels, start, false)
}

pub fn publish(id: Binding, width: u32, height: u32, pixels: &mut Vec<u8>) -> bool {
    windows().find(id)
        .is_some_and(|w| w.channel.publish(id, width, height, pixels, cpu::now_nanos()))
}

pub fn mark(id: Binding, words: [u64; 3]) -> bool {
    windows().find(id)
        .is_some_and(|w| w.channel.mark(id, words, cpu::now_nanos()))
}

pub fn rejected(id: Binding) {
    if let Some(w) = windows().find(id) {
        w.channel.reject();
    }
}

pub fn poll(id: Binding) -> Option<u64> {
    let mut slot = windows();
    let w = slot.find(id)?;
    let now = cpu::now_nanos();
    let ev = w.channel.poll(id, now);
    // Polling an empty input queue only means the bridge is idle. Give
    // the X server and client time to handle a delivered event on this
    // single vCPU. A normal scheduler checkpoint still occurs every poll.
    w.idle_until = cranos_runtime::surface::poll_deadline(
        &mut w.active_until, now, w.channel.frames, ev,
    );
    Some(ev)
}

pub fn sleeping(instance: u64, app: bool) -> bool {
    let id = {
        let slots = windows();
        let Some(w) = slots
            .items
            .iter()
            .find(|w| w.channel.id.instance == instance && w.is_app_window() == app)
        else {
            return false;
        };
        if w.channel.queued() != 0
            || w.v2.has_pending_events()
            || !w.open_inbox.is_empty()
            || cpu::now_nanos() >= w.idle_until
        {
            return false;
        }
        w.channel.id
    };
    !crate::net::guest::readable(id)
        && !crate::net::usb::readable(id)
        && !crate::gpu_bridge::guest_needs_wakeup(id)
}

fn focused(d: &DesktopState) -> bool {
    d.is_focused(AppId::Guest) && !d.has_popover()
}

/// Sends an in-container control event (`CTL = 8`) to relaunch an app (`app_idx_1based = 0` for
/// primary or `1..=N` for sorted `/mnt/apps/*.sh`) or cycle windows (`cycle_window = true`).
pub fn send_container_ctl(binding: Binding, app_idx_1based: u32, cycle_window: bool) {
    let mut slot = windows();
    let Some(w) = slot.find(binding) else {
        return;
    };
    let now = cpu::now_nanos();
    w.channel
        .push(binding, CTL, app_idx_1based, u32::from(cycle_window), now);
    drop(slot);
    crate::gpu_bridge::wake_smp_client_vcpu();
}

pub fn keyboard(d: &DesktopState, ev: InputEvent) -> bool {
    if !focused(d) {
        return false;
    }
    let (key, down, mut mods) = match ev {
        InputEvent::KeyDown { key, shift, ctrl, alt } => (key, true, [shift, ctrl, alt]),
        InputEvent::KeyUp { key } => (key, false, [false; 3]),
        _ => return false,
    };
    let code = match key {
        KeyCode::Escape => 1,
        KeyCode::Enter => 28,
        KeyCode::Backspace => 14,
        KeyCode::Tab => 15,
        KeyCode::Left => 105,
        KeyCode::Right => 106,
        KeyCode::Up => 103,
        KeyCode::Down => 108,
        KeyCode::Delete => 111,
        KeyCode::Home => 102,
        KeyCode::End => 107,
        KeyCode::PageUp => 104,
        KeyCode::PageDown => 109,
        KeyCode::F1 => 59,
        KeyCode::F2 => 60,
        KeyCode::F3 => 61,
        KeyCode::F4 => 62,
        KeyCode::F5 => 63,
        KeyCode::F6 => 64,
        KeyCode::F7 => 65,
        KeyCode::F8 => 66,
        KeyCode::F9 => 67,
        KeyCode::F10 => 68,
        KeyCode::F11 => 87,
        KeyCode::F12 => 88,
        KeyCode::F13 => 183,
        KeyCode::PrintScreen => 99,
        KeyCode::Char(' ') => 57,
        KeyCode::Char(c) => {
            // Text injection supplies the character, including punctuation.
            // Physical keyboards also supply explicit modifier bits.
            let c = c.to_ascii_lowercase();
            let mut code = None;
            for (plain, shifted, base) in [
                ("1234567890-=", "!@#$%^&*()_+", 2),
                ("qwertyuiop[]", "QWERTYUIOP{}", 16),
                ("asdfghjkl;'`", "ASDFGHJKL:\"~", 30),
                ("\\", "|", 43),
                ("zxcvbnm,./", "ZXCVBNM<>?", 44),
            ] {
                if let Some(i) = plain.find(c) {
                    code = Some(base + i as u32);
                    break;
                }
                if let Some(i) = shifted.find(c) {
                    mods[0] = down;
                    code = Some(base + i as u32);
                    break;
                }
            }
            let Some(code) = code else { return false };
            code
        }
    };
    let mut slot = windows();
    if slot.menu { return false; }
    let Some(w) = slot.items.last_mut() else {
        return false;
    };
    if w.channel.id.instance == 0 {
        // CRNW input requires an explicit /remote/input command.
        return false;
    }
    let id = w.channel.id;
    let now = cpu::now_nanos();
    // Keep each modifier chord balanced even for remote taps with no
    // separate modifier transitions. Blur releases all keys in the guest.
    if !down {
        w.channel.push(id, KEY, code, 0, now);
    }
    for (i, modifier) in [42, 29, 56].into_iter().enumerate() {
        if mods[i] != w.modifiers[i] {
            w.channel.push(id, KEY, modifier, mods[i] as u32, now);
        }
    }
    w.modifiers = mods;
    if down {
        w.channel.push(id, KEY, code, 1, now);
    }
    drop(slot);
    crate::gpu_bridge::wake_smp_client_vcpu();
    true
}

/// Maps a [`KeyCode`] to its Linux evdev key code for recipient tracking and blur release.
pub fn keycode_to_linux_evdev(key: KeyCode) -> Option<u32> {
    match key {
        KeyCode::Escape => Some(1),
        KeyCode::Enter => Some(28),
        KeyCode::Backspace => Some(14),
        KeyCode::Tab => Some(15),
        KeyCode::Left => Some(105),
        KeyCode::Right => Some(106),
        KeyCode::Up => Some(103),
        KeyCode::Down => Some(108),
        KeyCode::Delete => Some(111),
        KeyCode::Home => Some(102),
        KeyCode::End => Some(107),
        KeyCode::PageUp => Some(104),
        KeyCode::PageDown => Some(109),
        KeyCode::F1 => Some(59),
        KeyCode::F2 => Some(60),
        KeyCode::F3 => Some(61),
        KeyCode::F4 => Some(62),
        KeyCode::F5 => Some(63),
        KeyCode::F6 => Some(64),
        KeyCode::F7 => Some(65),
        KeyCode::F8 => Some(66),
        KeyCode::F9 => Some(67),
        KeyCode::F10 => Some(68),
        KeyCode::F11 => Some(87),
        KeyCode::F12 => Some(88),
        KeyCode::F13 => Some(183),
        KeyCode::PrintScreen => Some(99),
        KeyCode::Char(' ') => Some(57),
        KeyCode::Char(c) => {
            let c = c.to_ascii_lowercase();
            for (plain, shifted, base) in [
                ("1234567890-=", "!@#$%^&*()_+", 2),
                ("qwertyuiop[]", "QWERTYUIOP{}", 16),
                ("asdfghjkl;'`", "ASDFGHJKL:\"~", 30),
                ("\\", "|", 43),
                ("zxcvbnm,./", "ZXCVBNM<>?", 44),
            ] {
                if let Some(i) = plain.find(c).or_else(|| shifted.find(c)) {
                    return Some(base + i as u32);
                }
            }
            None
        }
    }
}

/// Sends a targeted key-up for a specific Linux evdev key code to the active guest on blur.
pub fn release_guest_evdev_key(code: u32) {
    let mut slot = windows();
    let Some(w) = slot.items.last_mut() else {
        return;
    };
    if w.channel.id.instance == 0 {
        return;
    }
    let id = w.channel.id;
    let now = cpu::now_nanos();
    for code in release_chord(code, &mut w.modifiers) {
        w.channel.push(id, KEY, code, 0, now);
    }
    drop(slot);
    crate::gpu_bridge::wake_smp_client_vcpu();
}

fn pointer(id: Binding, kind: PointerEventKind, pos: Point, scroll: Point) {
    let mut slot = windows();
    if slot.menu { return; }
    let Some(w) = slot.items.last_mut().filter(|w| w.channel.id == id) else {
        return;
    };
    if id.instance == 0 {
        return;
    }
    let (vw, vh) = w.viewport;
    let (fw, fh) = w.size;
    if vw == 0 || vh == 0 || fw == 0 || fh == 0 {
        return;
    }
    let (x, y) = if w.fixed_mode {
        let Some(mapped) =
            cranos_runtime::win_platform::map_viewport_to_guest(pos.x, pos.y, vw, vh, fw, fh)
        else {
            return;
        };
        mapped
    } else {
        (
            ((pos.x * fw as f32 / vw as f32) as u32).min(fw - 1),
            ((pos.y * fh as f32 / vh as f32) as u32).min(fh - 1),
        )
    };
    let now = cpu::now_nanos();
    const TRACKED_BUTTONS: [u32; 5] = [
        PointerButtonCode::Primary.linux_code(),
        PointerButtonCode::Secondary.linux_code(),
        PointerButtonCode::Middle.linux_code(),
        PointerButtonCode::Back.linux_code(),
        PointerButtonCode::Forward.linux_code(),
    ];
    let mut release_all_mask = 0u8;
    let button = match kind {
        PointerEventKind::Down => {
            w.pressed_buttons |= 1 << 0;
            Some((PointerButtonCode::Primary.linux_code(), 1))
        }
        PointerEventKind::Up => {
            w.pressed_buttons &= !(1 << 0);
            Some((PointerButtonCode::Primary.linux_code(), 0))
        }
        PointerEventKind::Cancel => {
            release_all_mask = if w.pressed_buttons != 0 {
                core::mem::take(&mut w.pressed_buttons)
            } else {
                1 << 0
            };
            None
        }
        PointerEventKind::ButtonDown(btn) => {
            let code = pointer_button_linux_code(btn);
            if let Some(bit) = TRACKED_BUTTONS.iter().position(|&c| c == code) {
                w.pressed_buttons |= 1 << bit;
            }
            Some((code, 1))
        }
        PointerEventKind::ButtonUp(btn) => {
            let code = pointer_button_linux_code(btn);
            if let Some(bit) = TRACKED_BUTTONS.iter().position(|&c| c == code) {
                w.pressed_buttons &= !(1 << bit);
            }
            Some((code, 0))
        }
        PointerEventKind::Move | PointerEventKind::Scroll => None,
        _ => return,
    };
    w.channel.push(id, MOTION, x, y, now);
    if kind == PointerEventKind::Scroll {
        // X11 uses discrete up/down/left/right wheel button pairs.
        for (delta, positive, negative) in [(scroll.y, 4, 5), (scroll.x, 6, 7)] {
            if delta != 0.0 && delta.is_finite() {
                let count = (delta.abs() / crate::cranpose_host::WHEEL_PX_PER_NOTCH).round() as u32;
                let code = if delta > 0.0 { positive } else { negative };
                w.channel.push(id, WHEEL, code, count.clamp(1, 32), now);
            }
        }
    }
    if release_all_mask != 0 {
        for (bit, &code) in TRACKED_BUTTONS.iter().enumerate() {
            if (release_all_mask & (1 << bit)) != 0 {
                w.channel.push(id, BUTTON, code, 0, now);
            }
        }
    } else if let Some((btn_code, pressed)) = button {
        w.channel.push(id, BUTTON, btn_code, pressed, now);
    }
    drop(slot);
    crate::gpu_bridge::wake_smp_client_vcpu();
}

fn pointer_button_linux_code(btn: cranpose_foundation::PointerButton) -> u32 {
    match btn {
        cranpose_foundation::PointerButton::Primary => PointerButtonCode::Primary.linux_code(),
        cranpose_foundation::PointerButton::Secondary => PointerButtonCode::Secondary.linux_code(),
        cranpose_foundation::PointerButton::Middle => PointerButtonCode::Middle.linux_code(),
        cranpose_foundation::PointerButton::Back => PointerButtonCode::Back.linux_code(),
        cranpose_foundation::PointerButton::Forward => PointerButtonCode::Forward.linux_code(),
    }
}

/// Apply lifecycle transitions and consume only the latest complete frame.
/// When the active 1:1 Guest viewport is unobstructed and already mounted in Cranpose,
/// fast-blits the frame directly into the window cache and GOP framebuffer (~0.4 ms),
/// bypassing `ImageBitmap` hashing and Cranpose recomposition.
pub fn sync(
    s: &mut UiShared,
    hw_fb: &mut crate::fb::Framebuffer,
    ui: &mut crate::cranpose_host::CranposeHost,
    show_cursor: bool,
    allow_fast_blit: bool,
) -> bool {
    let recovery_changed = reconcile_recovery_desktop_transition(s);
    let mut slot = windows();
    let closed = slot.closed.take();
    if let Some(message) = closed.as_ref().filter(|s| !s.is_empty()) {
        s.desktop.show_toast(message.clone(), cpu::now_nanos());
    }
    let menu = slot.menu;
    let sessions_len = slot.items.len();
    let Some(w) = slot.items.last_mut() else {
        drop(slot);
        let v2_changed = sync_v2_windows(s, hw_fb, ui, show_cursor, allow_fast_blit);
        if closed.is_none() && !v2_changed && !recovery_changed {
            return false;
        }
        if closed.is_some() {
            s.desktop.close(AppId::Guest);
        }
        s.notify();
        return true;
    };
    let id = w.channel.id;
    let fg_uses_v2 = !menu
        && crate::win_agent_host::recovery_desktop_binding() != Some(id)
        && !w.v2.windows().is_empty();
    let now = cpu::now_nanos();
    w.max_tick_us = w.max_tick_us.max(now.saturating_sub(w.last_tick) / 1000);
    w.last_tick = now;
    let mut changed = w.opening || closed.is_some() || recovery_changed;
    let d = &mut s.desktop;
    if w.opening {
        if !fg_uses_v2 {
            d.open_or_focus(AppId::Guest);
        }
        w.opening = false;
    }
    w.focus(!menu && !fg_uses_v2 && focused(d), now);
    let mut pending_frame = None;
    let mut can_fast_blit = false;
    let prev_size = w.size;
    let top_chrome_meta = if !menu && !fg_uses_v2 && d.is_visible(AppId::Guest) {
        let host = d.windows[AppId::Guest.index()];
        let rect = if d.layout == crate::desktop::LayoutMode::Floating && !host.maximized {
            host.rect
        } else {
            d.visible_rects()
                .into_iter()
                .find(|(app, _)| *app == AppId::Guest)
                .map_or(host.rect, |(_, rect)| rect)
        };
        if w.meta_dirty {
            w.meta_dirty = false;
            changed = true;
        }
        let show_strip = !menu && (w.active_windows >= 2 || sessions_len >= 2);
        let strip_h = if show_strip { ACTIVE_STRIP_H } else { 0.0 };
        let csd_active = !menu
            && w.front.is_some()
            && w.client_decorations
            && d.layout == crate::desktop::LayoutMode::Floating
            && !host.maximized;
        let title_h = if csd_active { 0.0 } else { TITLE_BAR_H + 1.0 };
        let top_chrome = title_h + strip_h;
        let corner_r = if csd_active { 10 } else { 14 };
        let size = (
            rect.w as u32,
            (rect.h - top_chrome).max(64.0) as u32,
        );
        if size != w.viewport {
            w.viewport = size;
            if id.instance != 0 && !w.fixed_mode {
                w.channel.push(id, RESIZE, size.0, size.1, now);
            }
        }
        can_fast_blit = allow_fast_blit
            && !changed
            && w.front.is_some()
            && w.drawn > 0
            && w.origin.is_none()
            && w.focused
            && d.is_focused(AppId::Guest)
            && !d.has_popover()
            && d.toast_text.is_empty();
        pending_frame = w.channel.take();
        (top_chrome, corner_r)
    } else {
        (TITLE_BAR_H + 1.0, 14)
    };
    let (top_chrome_px, corner_r) = (top_chrome_meta.0 as u32, top_chrome_meta.1);
    drop(slot);
    if let Some(frame) = pending_frame {
        if can_fast_blit
            && prev_size == (frame.width, frame.height)
            && let Some(ws) = dedicated_guest_window_state()
            && ui.fast_blit_window_body_by_state(
                ws,
                top_chrome_px,
                if corner_r == 10 { 1 } else { 2 },
                corner_r,
                frame.width,
                frame.height,
                &frame.pixels,
                hw_fb,
                show_cursor,
            )
        {
            {
                let mut slot = windows();
                if let Some(w) = slot.items.last_mut().filter(|w| w.channel.id == id) {
                    w.raw_rgba = Some(frame.pixels);
                    w.seq = frame.seq;
                    w.drawn = frame.seq;
                    w.fast_blits = w.fast_blits.saturating_add(1);
                    w.input_ns = w.input_ns.or(frame.input_ns);
                }
            }
            presented();
            return false;
        }
        // Hash and scan the RGBA buffer outside the `WINDOWS` spinlock so AP vCPUs
        // calling `poll`/`publish_*` never contend with bitmap construction on BSP.
        let built = ImageBitmap::from_rgba8(frame.width, frame.height, frame.pixels.clone());
        let mut slot = windows();
        if let Some(w) = slot.items.last_mut().filter(|w| w.channel.id == id) {
            if let Ok(image) = built {
                if let Some((x, y)) = w.origin.take() {
                    s.desktop.set_rect(
                        AppId::Guest,
                        x as f32,
                        y as f32,
                        frame.width as f32,
                        frame.height as f32 + top_chrome_meta.0,
                    );
                } else if w.fixed_mode {
                    let host = s.desktop.windows[AppId::Guest.index()];
                    let floating_unmaximized = s.desktop.layout
                        == crate::desktop::LayoutMode::Floating
                        && !host.maximized
                        && !menu
                        && s.desktop.is_visible(AppId::Guest);
                    let fit_ws = cranos_runtime::win_platform::FixedGuestWorkspace {
                        cur: cranos_runtime::win_platform::FixedGuestRect {
                            x: host.rect.x,
                            y: host.rect.y,
                            w: host.rect.w,
                            h: host.rect.h,
                        },
                        top_chrome: top_chrome_meta.0,
                        ws_w: s.desktop.workspace_w(),
                        ws_h: s.desktop.workspace_h(),
                        min_w: MIN_WIN_W,
                        min_h: MIN_WIN_H,
                        floating_unmaximized,
                    };
                    if let Some(fit) = w.fixed_fit.on_frame(frame.width, frame.height, fit_ws) {
                        s.desktop.set_rect(AppId::Guest, fit.x, fit.y, fit.w, fit.h);
                    }
                }
                w.size = (frame.width, frame.height);
                w.raw_rgba = Some(frame.pixels);
                w.front = Some(image);
                w.front_seq = frame.seq;
                w.seq = frame.seq;
                w.input_ns = w.input_ns.or(frame.input_ns);
                changed = true;
            } else {
                w.channel.reject();
            }
        }
    }
    let v2_changed = sync_v2_windows(s, hw_fb, ui, show_cursor, allow_fast_blit);
    if let Some(ws) = take_pending_guest_raise()
        && ui.raise_window_by_state(ws)
    {
        changed = true;
    }
    if changed || v2_changed {
        s.notify();
    }
    changed || v2_changed
}

pub fn presented() {
    if let Some(w) = windows().items.last_mut()
        && w.seq != w.presented
        && w.drawn == w.seq
        && w.focused
    {
        w.presented = w.seq;
        w.channel.presented(w.seq, cpu::now_nanos());
        if let Some(t) = w.input_ns.take() {
            w.latency_us = cpu::now_nanos().saturating_sub(t) / 1000;
            w.input_frames += 1;
        }
    }
}

pub fn status_json() -> String {
    let (
        id,
        sessions,
        menu,
        saved,
        focused,
        size,
        viewport,
        frames,
        rejected,
        presented,
        pending,
        queued,
        consumed,
        dropped,
        gpu_imports,
        cpu_imports,
        venus_imports,
        fast_blits,
        inbox_supported,
        import_us,
        render,
        input_frames,
        latency_us,
        max_tick_us,
        timing,
    ) = {
        let slot = windows();
        let Some(w) = slot.items.last() else {
            return String::from(r#"{"active":false,"pending":false,"queued":0,"frame_bytes":0}"#);
        };
        let sessions: Vec<String> = slot
            .items
            .iter()
            .map(|item| {
                format!(
                    r#"{{"surface_id":{},"instance":{},"frames":{},"consumed":{},"focused":{}}}"#,
                    item.channel.id.surface,
                    item.channel.id.instance,
                    item.channel.frames,
                    item.channel.consumed,
                    item.focused,
                )
            })
            .collect();
        let c = &w.channel;
        let timing = c.frame_timing().map_or_else(
            || String::from("null"),
            |t| {
                let us = |time: u64| time.saturating_sub(t.queued) / 1000;
                format!(
                    r#"{{"event":{},"frame":{},"delivered_us":{},"guest_us":{:?},"marked_us":{},"published_us":{},"presented_us":{}}}"#,
                    t.event,
                    t.frame,
                    us(t.delivered),
                    t.stages_us,
                    us(t.marked),
                    us(t.published),
                    us(t.presented),
                )
            },
        );
        let render = match w.render {
            None => String::from("null"),
            Some((backend, stats)) => {
                let name = match backend {
                    Backend::Hardware => "gpu",
                    Backend::Reference => "cpu",
                    Backend::Venus => "venus",
                    Backend::DirectGpu => "direct",
                };
                format!(
                    r#"{{"backend":"{}","clears":{},"readbacks":{},"fences":{},"errors":{}}}"#,
                    name, stats.clears, stats.readbacks, stats.fences, stats.errors,
                )
            }
        };
        (
            c.id,
            sessions,
            slot.menu,
            w.saved,
            w.focused,
            w.size,
            w.viewport,
            c.frames,
            c.rejected,
            w.presented,
            c.pending(),
            c.queued(),
            c.consumed,
            c.dropped,
            w.gpu_imports,
            w.cpu_imports,
            w.venus_imports,
            w.fast_blits,
            w.inbox_supported,
            w.import_us,
            render,
            w.input_frames,
            w.latency_us,
            w.max_tick_us,
            timing,
        )
    };
    let v2_wins_json: Vec<String> = {
        let st = V2_HOST_WINDOWS.lock();
        st.windows
            .iter()
            .map(|w| {
                serde_json::json!({
                    "host_id": w.host_id.0,
                    "local_win_id": w.local_win_id,
                    "launch_id": w.launch_id,
                    "csd": w.csd,
                    "title": w.title,
                    "app_id": w.app_id,
                    "x": w.rect.x,
                    "y": w.rect.y,
                    "w": w.rect.w,
                    "h": w.rect.h,
                    "commit_seq": w.bitmap_seq,
                    "focused": st.focused == Some(w.host_id),
                })
                .to_string()
            })
            .collect()
    };
    let web = crate::net::guest::status(id);
    format!(
        concat!(
            r#"{{"active":true,"sessions":[{}],"v2_windows":[{}],"menu":{},"saved":{},"instance":{},"surface_id":{},"focused":{},"width":{},"height":{},"viewport":[{},{}],"#,
            r#""frames":{},"rejected":{},"presented":{},"pending":{},"frame_bytes":{},"queued":{},"consumed":{},"dropped":{},"#,
            r#""gpu_imports":{},"cpu_imports":{},"venus_imports":{},"fast_blits":{},"inbox_supported":{},"import_us":{},"render":{},"web":{},"input_frames":{},"input_to_present_us":{},"max_tick_us":{},"frame_timing":{}}}"#
        ),
        sessions.join(","),
        v2_wins_json.join(","),
        menu,
        saved,
        id.instance,
        id.surface,
        focused,
        size.0,
        size.1,
        viewport.0,
        viewport.1,
        frames,
        rejected,
        presented,
        pending,
        size.0 * size.1 * 4,
        queued,
        consumed,
        dropped,
        gpu_imports,
        cpu_imports,
        venus_imports,
        fast_blits,
        inbox_supported,
        import_us,
        render,
        web,
        input_frames,
        latency_us,
        max_tick_us,
        timing
    )
}

pub fn subtitle() -> String {
    match windows().items.last() {
        None => "Linux applications".into(),
        Some(w) if w.channel.id.instance == 0 => "Remote display".into(),
        Some(w) if w.front.is_none() => "Starting Linux".into(),
        Some(w) => {
            let cat = catalog();
            let label = w
                .shared_title
                .as_deref()
                .or_else(|| w.app.and_then(|i| cat.get(i)).map(|a| a.label.as_str()))
                .unwrap_or("Linux");
            format!("{label}    {}    {} x {}", if w.saved { "Saved" } else { "Temporary" }, w.size.0, w.size.1)
        }
    }
}

#[allow(non_snake_case)]
#[composable(no_skip)]
pub fn GuestView(
    revision: u64,
    scroll: ScrollState,
    start: impl Fn(Option<usize>, bool) + Clone + 'static,
    resume: impl Fn(u64, u64) + Clone + 'static,
    toggle_boot: impl Fn(String, bool) + Clone + 'static,
    configure: impl Fn(Option<usize>) + Clone + 'static,
) {
    let _ = revision;
    let (mut view, running, from, stale_raw) = {
        let slot = windows();
        let current = slot.items.last();
        let from = current.map_or(0, |w| w.channel.id.surface);
        let view = current.filter(|_| !slot.menu).map(|w| (w.channel.id, w.seq, w.front.clone()));
        let stale_raw = current
            .filter(|_| !slot.menu)
            .filter(|w| w.seq > w.front_seq && w.size.0 > 0 && w.size.1 > 0)
            .and_then(|w| w.raw_rgba.as_ref().map(|r| (w.channel.id, w.seq, w.size, r.clone())));
        let running: Vec<_> = slot.items.iter().filter_map(|w| Some((w.app?, w.channel.id.surface, w.saved))).collect();
        (view, running, from, stale_raw)
    };
    if let Some((id, seq, (fw, fh), raw)) = stale_raw
        && let Ok(image) = ImageBitmap::from_rgba8(fw, fh, raw)
    {
        let mut slot = windows();
        if let Some(w) = slot.items.last_mut().filter(|w| w.channel.id == id && w.seq == seq) {
            w.front = Some(image.clone());
            w.front_seq = seq;
        }
        view = Some((id, seq, Some(image)));
    }
    if let Some((id, seq, Some(image))) = view {
        let active_wins = {
            let slot = windows();
            slot.items.last().map_or(1, |w| w.active_windows)
        };
        let active_sessions = active_sessions_info();
        let show_active_strip = active_wins >= 2 || active_sessions.len() >= 2;
        Column(
            Modifier::empty().fill_max_size(),
            ColumnSpec::default(),
            move || {
                // Show an active-only window/session strip ONLY when 2+ windows or sessions are
                // actually running — never list unlaunched installed apps inside container chrome.
                if show_active_strip {
                    let sessions_bar = active_sessions.clone();
                    Row(
                        Modifier::empty()
                            .fill_max_width()
                            .height(ACTIVE_STRIP_H)
                            .background(Color::from_rgb_u8(16, 24, 40).with_alpha(0.78))
                            .padding_symmetric(8.0, 3.0),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::SpaceBetween)
                            .vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            let sbar = sessions_bar.clone();
                            Row(
                                Modifier::empty(),
                                RowSpec::default()
                                    .horizontal_arrangement(LinearArrangement::spaced_by(6.0))
                                    .vertical_alignment(VerticalAlignment::CenterVertically),
                                move || {
                                    for (surf_id, lbl, is_cur) in &sbar {
                                        let sid = *surf_id;
                                        let active = *is_cur;
                                        DeBtn(
                                            lbl.clone(),
                                            if active {
                                                Color::from_rgb_u8(22, 62, 86)
                                            } else {
                                                Color::from_rgb_u8(24, 34, 52)
                                            },
                                            if active {
                                                Color::from_rgb_u8(125, 211, 252)
                                            } else {
                                                Color::from_rgb_u8(216, 228, 246)
                                            },
                                            move || {
                                                select(from, sid);
                                            },
                                        );
                                    }
                                },
                            );
                            if active_wins >= 2 {
                                DeBtn(
                                    format!("Next Window ({active_wins})"),
                                    Color::from_rgb_u8(26, 36, 56),
                                    Color::from_rgb_u8(190, 210, 238),
                                    move || {
                                        send_container_ctl(id, 0, true);
                                    },
                                );
                            }
                        },
                    );
                }
                let img = image.clone();
                Box(
                    Modifier::empty()
                        .test_tag("guest:view")
                        .fill_max_width()
                        .weight(1.0)
                        .draw_behind(move |scope| {
                            scope.draw_image(img.clone());
                            if let Some(w) = windows().items.last_mut().filter(|w| w.channel.id == id) {
                                w.drawn = seq;
                            }
                        })
                        .pointer_input(id.surface, move |scope| async move {
                            scope
                                .await_pointer_event_scope(|events| async move {
                                    loop {
                                        let ev = events.await_pointer_event().await;
                                        pointer(id, ev.kind, ev.position, ev.scroll_delta);
                                    }
                                })
                                .await;
                        }),
                    BoxSpec::default(),
                    || {},
                );
            },
        );
        return;
    }
    let ink = Color::from_rgb_u8(219, 236, 253);
    let busy = view.is_some();
    Column(
        Modifier::empty()
            .fill_max_size()
            .vertical_scroll(scroll, false)
            .padding(24.0),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(12.)),
        move || {
            let entries = catalog();
            let title = if busy {
                "Starting Linux"
            } else if entries.is_empty() {
                "Linux sketch pad"
            } else {
                "Linux applications"
            };
            let cfg_hdr = configure.clone();
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::SpaceBetween)
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    Text(title.to_owned(), Modifier::empty(), de_txt(ink, 20.));
                    if !busy {
                        let ch = cfg_hdr.clone();
                        DeBtn(
                            String::from("Manage & Add Containers"),
                            Color::from_rgb_u8(28, 42, 66),
                            Color::from_rgb_u8(56, 189, 248),
                            move || ch(None),
                        );
                    }
                },
            );
            let help = if busy {
                "The application will appear here. Close the window to cancel."
            } else if entries.is_empty() {
                "No Linux containers configured yet. Click Manage & Add Containers to add apps from /cranos/*.img, or start the sketch pad."
            } else {
                "Saved homes persist files after close; click Configure to bind host folders, GPU, RAM, or vCPUs."
            };
            Text(help.to_owned(), Modifier::empty(), de_txt(ink, 14.));
            let uefi_err = crate::svm_uefi::last_error();
            if !uefi_err.is_empty() && !busy {
                Text(
                    format!("Windows 11 / UEFI notice: {uefi_err}"),
                    Modifier::empty(),
                    de_txt(Color::from_rgb_u8(251, 191, 36), 12.5),
                );
            }
            if !busy {
                for &(index, surface, saved) in &running {
                    let select = resume.clone();
                    let run_lbl = entries
                        .get(index)
                        .map_or("Linux", |e| e.label.as_str());
                    DeTagBtn(
                        format!("guest:resume:{surface}"),
                        format!("Resume {}  #{}  {}", run_lbl, surface, if saved { "Saved" } else { "Temporary" }),
                        Color::from_rgb_u8(24, 103, 86),
                        ink,
                        move || select(from, surface),
                    );
                }
                if running.len() >= crate::tools::APP_SLOTS { return; }
                for (index, entry) in entries.iter().enumerate() {
                    if cranos_runtime::app_model::is_demo_or_combo_entry(entry) {
                        continue;
                    }
                    let launch = start.clone();
                    let saved = entry.has_persistent_home();
                    let label = entry.label.clone();
                    let boot_key = container_key(entry);
                    let boot_checked =
                        crate::system_config::boot_on_start(&BootApp::Container(boot_key.clone()));
                    let boot_cb = toggle_boot.clone();
                    let cfg_cb = configure.clone();
                    let boot_accent = Color::from_rgb_u8(56, 189, 248);
                    // Resume already owns the saved home (including sibling GPU modes of the same
                    // installation). Only offer a fresh session until its writer has closed.
                    if saved
                        && running
                            .iter()
                            .any(|&(app, _, owns)| owns && linux_app::saved_home_conflict(&entries, app, index))
                    {
                        Row(
                            Modifier::empty(),
                            RowSpec::default()
                                .horizontal_arrangement(LinearArrangement::spaced_by(10.))
                                .vertical_alignment(VerticalAlignment::CenterVertically),
                            move || {
                                let open = launch.clone();
                                DeTagBtn(
                                    format!("guest:temporary:{index}"),
                                    format!("{label}    Temporary"),
                                    Color::from_rgb_u8(67, 78, 98),
                                    ink,
                                    move || open(Some(index), true),
                                );
                                let tb = boot_cb.clone();
                                let bk = boot_key.clone();
                                DeCheckbox(
                                    String::from("Boot on start"),
                                    boot_checked,
                                    boot_accent,
                                    move || tb(bk.clone(), !boot_checked),
                                );
                                let cc = cfg_cb.clone();
                                DeBtn(
                                    String::from("Configure"),
                                    Color::from_rgb_u8(28, 42, 66),
                                    boot_accent,
                                    move || cc(Some(index)),
                                );
                            },
                        );
                        continue;
                    }
                    let prefer_temp = saved && crate::system_config::default_temporary(entry);
                    Row(
                        Modifier::empty(),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(10.))
                            .vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            let open = launch.clone();
                            let primary_label = if saved {
                                if prefer_temp {
                                    format!("{label}    Temporary")
                                } else {
                                    format!("{label}    Saved")
                                }
                            } else {
                                label.clone()
                            };
                            DeTagBtn(
                                format!(
                                    "guest:{}:{index}",
                                    if saved && !prefer_temp { "saved" } else { "temporary" }
                                ),
                                primary_label,
                                Color::from_rgb_u8(33, 88, 149),
                                ink,
                                move || open(Some(index), if saved { prefer_temp } else { false }),
                            );
                            if saved {
                                let alt = launch.clone();
                                DeTagBtn(
                                    format!(
                                        "guest:{}:{index}",
                                        if prefer_temp { "saved" } else { "temporary" }
                                    ),
                                    if prefer_temp { "Saved".into() } else { "Temporary".into() },
                                    Color::from_rgb_u8(67, 78, 98),
                                    ink,
                                    move || alt(Some(index), !prefer_temp),
                                );
                            }
                            let tb = boot_cb.clone();
                            let bk = boot_key.clone();
                            DeCheckbox(
                                String::from("Boot on start"),
                                boot_checked,
                                boot_accent,
                                move || tb(bk.clone(), !boot_checked),
                            );
                            let cc = cfg_cb.clone();
                            DeBtn(
                                String::from("Configure"),
                                Color::from_rgb_u8(28, 42, 66),
                                boot_accent,
                                move || cc(Some(index)),
                            );
                        },
                    );
                }
                if entries.is_empty() {
                    let sketch = start.clone();
                    DeBtn(
                        "Start Linux".into(),
                        Color::from_rgb_u8(33, 88, 149),
                        ink,
                        move || sketch(None, true),
                    );
                }
            }
        },
    );
}
