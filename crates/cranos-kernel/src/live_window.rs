//! Independent Linux sessions share a foreground viewport. Only the desktop thread
//! consumes pixels. Dropping the producer retires its input and pending frame.
use crate::desktop::{AppId, DesktopState, MIN_WIN_H, MIN_WIN_W, TITLE_BAR_H, TOP_BAR_H, WinRect};
use crate::app_window::on_double_press;
use crate::app_views::{Container, ContainersState, ContainersView, Session};
use crate::ui_kit::Shared;
use cranos_shell::controls::{ButtonKind, PushButton, ToggleButton};
use cranos_shell::theme::space;
use crate::sync::{SpinMutex, SpinMutexGuard};
use crate::{cpu, ui::UiShared};
use cranos_runtime::focus_contract::{
    GrabDismissGate, GrabDismissOutcome, HostWindowId, ModalScope, PointerButtonCode, RunId,
    TargetedButtonAction, V2DockTask, V2WindowEntry, WindowKind, build_v2_dock_tasks,
    decide_targeted_window_button, is_v2_focus_eligible, put_windows_away,
    resolve_global_bar_app_label_str,
};
use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::{
    LiveWindowStatusTailView, resolve_v2_display_title_into, write_live_window_status_tail_into,
};
use cranos_runtime::kernel_compose_vr_livewin_wgpu_pass2_hotpath::refresh_cached_display_title_into;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{
    V2FocusNode, assign_str_reuse, capture_focused_owner_chain_nodes_into, format_display_err,
    is_dock_eligible_node, is_last_window_nodes, join_comma_strs_into,
    purge_v2_session_windows_nodes, resolve_blocking_modal_nodes, resolve_v2_focus_after_sync_nodes,
    small_batch_contains, topmost_v2_window_nodes, window_group_nodes_small,
    window_of_session_nodes, write_u64_dec_into,
};
use cranos_runtime::close_wait::{CloseWait, Step};
use cranos_runtime::guest_keyboard::{Event, GuestKey, GuestKeyboard, GuestLayouts};
use cranos_runtime::guest_request::{Link, link_page};
use cranos_runtime::intent::KeptOpen;
use cranos_runtime::linux_app;
use cranos_runtime::live_surface_batch::{
    LiveRenderJson, LiveSessionJsonRow, LiveTimingJson, SmallCopyBatch, V2WindowJsonRow,
    write_live_session_json, write_v2_window_json,
};
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    V2DockTaskJsonView, V2ModalScopeView, V2WindowJsonView, write_guest_session_tag_into,
    write_guest_subtitle_into, write_next_window_label_into, write_numbered_label_into,
    write_still_saving_notice_into, write_v2_dock_task_json_into, write_v2_window_json_into,
};
use cranos_runtime::render::{Backend, Stats};
use cranos_runtime::session_end::View;
use cranos_runtime::silence::{self, Next, Questions, Seen, Why};
use cranos_runtime::surface::{BUTTON, Binding, CLOSE, CTL, Channel, FOCUS, MOTION, RESIZE, SHOW, WHEEL};
use cranos_runtime::win_platform::FixedGuestFit;
use cranos_runtime::window_protocol_v2::{
    CLOSE_REQUEST, CroppedFrame, DEFAULT_SESSION_BYTE_BUDGET, FrameV2, LogicalRect, META_FLAG_HAS_FRAME, MetaResultV2, PING,
    PLACE, POINTER_LEAVE,
    Placeholder, PollEventV2, PresentResultV2, PresentV2, SCALE_1X_MILLI, STATE_ACTIVATED, STATE_FULLSCREEN,
    STATE_MAXIMIZED, WindowMetaV2, WindowSurfaceTableV2, is_placeholder, opening_size, place_event,
};
use cranos_shell::chrome::{Bar, FramedBody, LightActions, ResizeEdges, WindowSetup, WindowSurface};
use cranos_shell::controls::Action;
use cranos_shell::theme::palette;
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
    let st = &mut *st;
    let Some(hw) = st.windows.iter_mut().find(|w| w.host_id == host_id) else { return };
    let is_new = hw.window_state.replace(state) != Some(state);
    // Cranpose puts each new window in front. The window with the focus goes back above it.
    if is_new && is_v2_focus_eligible(hw.kind) && st.pending_raise.is_none() {
        st.pending_raise = st.focused.filter(|focused| *focused != host_id);
    }
}

/// Consumes a pending raise of the dedicated `AppId::Guest` window (for example, when explicit
/// Windows Recovery Desktop surfaces the GOP window) once its `WindowState` is mounted.
pub fn take_pending_guest_raise() -> Option<cranpose::WindowState> {
    if !PENDING_GUEST_RAISE.load(Ordering::Relaxed) || !shows_guest() {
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
use cranpose_ui::{ImageBitmap, ImageSampling};
use alloc::collections::VecDeque;
use alloc::sync::Arc;

static CATALOG: SpinMutex<Option<Arc<[linux_app::Entry]>>> = SpinMutex::new(None);
static EMPTY_CATALOG: std::sync::OnceLock<Arc<[linux_app::Entry]>> = std::sync::OnceLock::new();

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
        .unwrap_or_else(|| Arc::clone(EMPTY_CATALOG.get_or_init(|| Arc::from(Vec::new()))))
}

/// Like [`catalog`]. `None`: CranOS found no file or cannot read it.
pub fn saved_catalog() -> Option<Arc<[linux_app::Entry]>> {
    CATALOG.lock().clone()
}

/// Saves a validated Linux container catalog to `/esp/EFI/cranos/LINUX.CFG` in the background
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
    crate::fat32::save("/esp/EFI/cranos/LINUX.CFG", formatted.as_bytes())
        .map_err(|e| format_display_err("ESP LINUX.CFG write failed: ", &e))?;
    let next: Arc<[linux_app::Entry]> = Arc::from(entries);
    *CATALOG.lock() = Some(Arc::clone(&next));
    if let Some(rm) = removed_index {
        let mut slots = windows();
        let slots = &mut *slots;
        for w in slots.items.iter_mut().chain(&mut slots.hidden) {
            if let Some(app_idx) = w.app
                && app_idx > rm
            {
                w.app = Some(app_idx - 1);
            }
        }
    }
    // Refresh the app registry snapshot after releasing CATALOG and window locks so newly
    // installed, edited, or removed catalog entries appear immediately in `/apps` and Apps UI.
    crate::app_registry::refresh();
    crate::program_icons::look_again();
    crate::prepare::look_again();
    Ok(next)
}

pub fn is_app_running(index: usize) -> bool {
    windows().items.iter().any(|w| w.app == Some(index))
}

/// Returns `true` when the program of catalog entry `index` runs, alone or in a shared guest. The mark of
/// a closed program stays until the disk has its files.
pub fn is_program_running(index: usize) -> bool {
    is_app_running(index)
        || catalog().get(index).is_some_and(|entry| {
            crate::zygote_bridge::is_member_running(entry) || crate::last_save::is_saving(&entry.label)
        })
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

/// Returns the foreground-most active [`Binding`] for catalog entry `index` running in the
/// requested persistence mode (`saved == true` for Saved, `false` for Temporary).
pub fn running_binding_for_app_mode(index: usize, saved: bool) -> Option<Binding> {
    windows()
        .items
        .iter()
        .rev()
        .find(|w| w.app == Some(index) && w.saved == saved)
        .map(|w| w.channel.id)
}

pub fn running_binding_for_app_and_profile(
    index: usize,
    profile_id: &str,
    saved: bool,
) -> Option<Binding> {
    windows()
        .items
        .iter()
        .rev()
        .find(|w| {
            w.app == Some(index)
                && w.saved == saved
                && w.profile_id
                    .as_deref()
                    .is_none_or(|pid| pid == profile_id)
        })
        .map(|w| w.channel.id)
}

/// Returns the foreground-most active [`Binding`] for a synthesized `(profile_id, program)` run in
/// the requested persistence mode.
pub fn running_binding_for_profile(
    profile_id: &str,
    program: &str,
    saved: bool,
) -> Option<Binding> {
    windows()
        .items
        .iter()
        .rev()
        .find(|w| {
            w.saved == saved
                && w.profile_id.as_deref() == Some(profile_id)
                && w.profile_program.as_deref() == Some(program)
        })
        .map(|w| w.channel.id)
}

/// Sentinel `total_len` returned over `HC_OPEN_INBOX_POLL` for zero-copy live VFS grant paths.
pub const OPEN_INBOX_DIRECT_PATH_SENTINEL: u32 = u32::MAX;

/// The guest takes the clicks on its messages.
const INBOX_NOTICES: u64 = 4;

enum OpenInboxItem {
    Copied { name: String, bytes: Vec<u8> },
    DirectPath(String),
    Link(String),
    /// The number of the message that the person opened.
    Notice(String),
}

/// The last click or key of the person in a guest. The window can close before the guest answers,
/// so this keeps the number of its program.
#[derive(Clone, Copy)]
pub struct PersonInput {
    pub at_ns: u64,
    pub launch_id: u32,
}

/// Returns the last click or key of the person in this guest.
pub fn last_person_input(id: Binding) -> Option<PersonInput> {
    windows().find(id)?.person_input
}

/// Names a program of a running guest. The name comes from the desktop. The guest cannot change it.
pub fn trusted_label(id: Binding, launch_id: u32) -> String {
    if let Some(label) = crate::zygote_bridge::app_label_for_launch(id, launch_id)
        .or_else(|| crate::win_agent_host::app_label_for_launch(id, launch_id))
    {
        return label;
    }
    let slot = windows();
    slot.items
        .iter()
        .find(|w| w.channel.id == id)
        .and_then(|w| match w.app {
            Some(app) => catalog().get(app).map(|e| e.label.clone()),
            None => w.shared_title.clone(),
        })
        .unwrap_or_else(|| String::from("A program"))
}

/// The containers of the programs that can have this number. A guest can claim a wrong one.
pub fn containers_of(id: Binding, launch_id: u32) -> Vec<String> {
    let app = windows().items.iter().find(|w| w.channel.id == id).and_then(|w| w.app);
    let catalog = catalog();
    let key = |e: &linux_app::Entry| cranos_runtime::system_config::container_key(e);
    if let Some(entry) = app.and_then(|app| catalog.get(app)) {
        return vec![key(entry)];
    }
    let programs = crate::zygote_bridge::programs_of(&catalog, id);
    let named = programs.iter().any(|(launch, _, _)| *launch == launch_id);
    let entries = programs.iter().filter(|(launch, _, _)| !named || *launch == launch_id);
    entries.filter_map(|(_, _, entry)| catalog.get((*entry)?)).map(key).collect()
}

/// An event for a guest waits. A guest without work finds it now.
fn wake_guests() {
    crate::gpu_bridge::wake_smp_client_vcpu();
    crate::svm_uefi::wake();
}

pub fn is_running(id: Binding) -> bool {
    windows().items.iter().any(|w| w.channel.id == id)
}

/// Shows the program of a message and tells it that the person opened the message. Returns `true`
/// for a program inside of the shared Linux window.
pub fn open_notice(id: Binding, launch_id: u32, number: u32) -> bool {
    if let Some(w) = windows().find(id)
        && w.notices_supported
        && w.open_inbox.len() < 4
    {
        let mut s = String::with_capacity(12);
        write_u64_dec_into(&mut s, u64::from(number));
        w.open_inbox.push_back(OpenInboxItem::Notice(s));
    }
    wake_guests();
    let own = {
        let st = V2_HOST_WINDOWS.lock();
        let of_guest = |w: &&V2HostWindow| w.binding == id && matches!(w.kind, WindowKind::Normal);
        let of_program = st.windows.iter().rev().filter(of_guest).find(|w| w.launch_id == launch_id);
        of_program.or_else(|| st.windows.iter().rev().find(of_guest)).map(|w| w.host_id)
    };
    match own {
        Some(host_id) => {
            activate_v2_dock_task(host_id);
            false
        }
        None => show_program(id, &[launch_id]),
    }
}

/// Polls the live open-file inbox for `id`, marking this surface as inbox-capable and
/// recording whether the guest supports live `/grants` paths (`caps & 1 != 0`).
pub fn poll_open_inbox_meta(id: Binding, caps: u64) -> Option<(String, u32)> {
    let mut slot = windows();
    let w = slot.find(id)?;
    // A program without a handler for files can still take the clicks on its messages.
    w.inbox_supported |= caps != INBOX_NOTICES;
    if (caps & 1) != 0 {
        w.live_grants_supported = true;
    }
    w.links_supported = (caps & 2) != 0;
    w.notices_supported = (caps & INBOX_NOTICES) != 0;
    if w.kept_open.as_ref().is_some_and(|open| !open.is_awake()) {
        return None;
    }
    let item = w.open_inbox.front_mut()?;
    if !w.links_supported
        && let OpenInboxItem::Link(address) = item
    {
        // An older guest takes no links. Its browser can open a page with the link.
        let page = link_page(&Link::parse(address).ok()?);
        *item = OpenInboxItem::Copied { name: "link.html".into(), bytes: page.into_bytes() };
    }
    let found = match item {
        OpenInboxItem::Copied { name, bytes } => (name.clone(), bytes.len() as u32),
        OpenInboxItem::DirectPath(_) if caps & 1 == 0 => return None,
        OpenInboxItem::DirectPath(path) => (path.clone(), OPEN_INBOX_DIRECT_PATH_SENTINEL),
        OpenInboxItem::Link(address) => (String::from("@link"), address.len() as u32),
        OpenInboxItem::Notice(number) => (String::from("@notice"), number.len() as u32),
    };
    w.kept_open = None;
    Some(found)
}

/// Gives an item to a program that comes back from its kept memory. The item waits in the inbox until
/// the guest runs again. `path` is the place of a granted file in the guest.
pub fn expect_kept_open(id: Binding, handoff: &crate::svm::OpenHandoff, path: &str) {
    use crate::svm::OpenHandoff;
    let item = match handoff {
        OpenHandoff::LiveGrant(_) => OpenInboxItem::DirectPath(path.into()),
        OpenHandoff::Link(address) => OpenInboxItem::Link(address.clone()),
        OpenHandoff::CopiedFile(_, bytes) => {
            OpenInboxItem::Copied { name: file_name(path).into(), bytes: bytes.clone() }
        }
    };
    if let Some(w) = windows().find(id) {
        w.kept_open = kept_open_of(&item);
        w.open_inbox.push_front(item);
    }
}

fn file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// A click on a message is no file. Nobody needs a text when the program does not take it.
fn kept_open_of(item: &OpenInboxItem) -> Option<KeptOpen> {
    match item {
        OpenInboxItem::Copied { name, .. } => Some(KeptOpen::file(name)),
        OpenInboxItem::DirectPath(path) => Some(KeptOpen::file(file_name(path))),
        OpenInboxItem::Link(_) => Some(KeptOpen::address()),
        OpenInboxItem::Notice(_) => None,
    }
}

/// The program starts again without its kept memory. The new start gets the item itself. Later items
/// wait for the new guest.
pub fn forget_kept_open(id: Binding) {
    if let Some(w) = windows().find(id)
        && w.kept_open.take().is_some()
    {
        w.open_inbox.pop_front();
    }
}

/// The snapshot helper of a guest asks for work. After a restore it does this when the program and
/// its display run again.
pub fn note_snapshot_poll(id: Binding) {
    let mut slot = windows();
    let Some(w) = slot.find(id) else { return };
    w.alive_ns = cpu::now_nanos();
    if let Some(open) = w.kept_open.as_mut() {
        open.wake(w.alive_ns);
    }
}

/// The supervisor of a group asks for work, also when its display program stands still.
pub fn note_alive(id: Binding) {
    if let Some(w) = windows().find(id) {
        w.alive_ns = cpu::now_nanos();
    }
}

/// Takes the item back from a program that did not ask for it. Returns the text for the person. The
/// next item gets the same time, so the person reads about each file.
pub fn take_lost_open(now_ns: u64) -> Option<String> {
    let mut slot = windows();
    let w = slot.items.iter_mut().find(|w| w.kept_open.as_ref().is_some_and(|open| open.is_lost(now_ns)))?;
    let open = w.kept_open.take()?;
    w.open_inbox.pop_front();
    w.kept_open = w.open_inbox.front().and_then(kept_open_of);
    if let Some(next) = &mut w.kept_open {
        next.wake(now_ns);
    }
    let program = w.app.and_then(|app| catalog().get(app).map(|e| e.label.clone()));
    Some(open.lost_text(program.as_deref().unwrap_or("The program")))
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
    let bytes = match w.open_inbox.front()? {
        OpenInboxItem::Copied { bytes, .. } => bytes.as_slice(),
        OpenInboxItem::Link(address) => address.as_bytes(),
        OpenInboxItem::Notice(number) => number.as_bytes(),
        OpenInboxItem::DirectPath(_) => {
            w.open_inbox.pop_front();
            return Some((Vec::new(), true));
        }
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

fn push_inbox_item(
    app_index: usize,
    fits: impl Fn(&Window) -> bool,
    item: OpenInboxItem,
) -> Result<Binding, OpenInboxItem> {
    let binding = {
        let mut slot = windows();
        let Some(pos) = slot.items.iter().rposition(|w| {
            w.app == Some(app_index)
                && !w.leaves
                && w.inbox_supported
                && fits(w)
                && w.open_inbox.len() < 4
        }) else {
            return Err(item);
        };
        let target = &mut slot.items[pos];
        target.open_inbox.push_back(item);
        let binding = target.channel.id;
        slot.bring_to_front(pos);
        binding
    };
    wake_guests();
    Ok(binding)
}

/// Mints a zero-copy live VFS grant (`/grants/<id>/<name>`) and delivers it directly to
/// an already-running grant-capable container for `app_index` (works for any file size and directories).
pub fn deliver_open_grant_to_running(
    app_index: usize,
    grant: &crate::vfs_ro::PendingGrant,
) -> Result<(Binding, String), String> {
    let binding = grant_binding(app_index).ok_or_else(|| String::from("no running live-grant container"))?;
    let grant_path = crate::vfs_ro::add_live_grant(binding, grant)?;
    match push_inbox_item(app_index, |w| w.live_grants_supported, OpenInboxItem::DirectPath(grant_path.clone())) {
        Ok(b) => Ok((b, grant_path)),
        Err(_) => Err(String::from("running container closed before delivery")),
    }
}

/// The running guest of this program that takes the next opened file.
pub fn grant_binding(app_index: usize) -> Option<Binding> {
    let takes = |w: &&Window| {
        w.app == Some(app_index)
            && !w.leaves
            && w.inbox_supported
            && w.live_grants_supported
            && w.open_inbox.len() < 4
    };
    windows().items.iter().rev().find(takes).map(|w| w.channel.id)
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
        |_| true,
        OpenInboxItem::Copied {
            name: String::from(name),
            bytes,
        },
    ) {
        Ok(b) => Ok(b),
        Err(OpenInboxItem::Copied { bytes, .. }) => Err(bytes),
        Err(_) => Err(Vec::new()),
    }
}

/// Gives an address to a program that already runs. Returns `false` when its guest takes no links
/// or still has older items to open.
pub fn deliver_link_to_running(app_index: usize, address: &str) -> bool {
    push_inbox_item(app_index, |w| w.links_supported, OpenInboxItem::Link(String::from(address))).is_ok()
}

struct Windows {
    /// All guests, the last used one at the end. The common window shows the last one without
    /// windows of its own. The other channels keep only their last displayed image and the newest
    /// pending frame.
    items: Vec<Window>,
    /// Guests that CranOS started without a person. Only the guest itself and [`crate::prepare`] know
    /// them. A click brings such a guest into `items`.
    hidden: Vec<Window>,
    /// The common window shows the page with all containers in place of a guest.
    menu: bool,
    /// The guest in the common window at the last [`sync`].
    shown: Option<Binding>,
    closed: Option<String>,
    last_tick: u64,
}

/// The surfaces of the hidden guests. Zero is no surface. The sound and the network of a guest look here.
static HIDDEN: [AtomicU64; crate::tools::APP_SLOTS] = [const { AtomicU64::new(0) }; crate::tools::APP_SLOTS];

/// No person has seen this guest yet.
pub fn is_hidden(surface: u64) -> bool {
    surface != 0 && HIDDEN.iter().any(|hidden| hidden.load(Ordering::Acquire) == surface)
}

pub fn is_hidden_instance(instance: u64) -> bool {
    windows().hidden.iter().any(|w| w.channel.id.instance == instance)
}

static WINDOWS: SpinMutex<Windows> = SpinMutex::new(Windows {
    items: Vec::new(),
    hidden: Vec::new(),
    menu: false,
    shown: None,
    closed: None,
    last_tick: 0,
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
    viewport_ns: u64,
    opening: bool,
    /// A person closed the guest. It is behind all others until its end, or until it is brought back.
    leaves: bool,
    origin: Option<(u32, u32)>,
    focused: bool,
    keys: GuestKeyboard,
    idle_until: u64,
    active_until: u64,
    seq: u64,
    drawn: u64,
    presented: u64,
    input_ns: Option<u64>,
    latency_us: u64,
    input_frames: u64,
    /// The longest time between two steps of the desktop while this window was in front.
    max_tick_us: u64,
    gpu_imports: u64,
    cpu_imports: u64,
    venus_imports: u64,
    fast_blits: u64,
    import_us: u64,
    render: Option<(Backend, Stats)>,
    inbox_supported: bool,
    live_grants_supported: bool,
    active_windows: u32,
    /// The program in front of the picture that the programs of the guest share, see
    /// [`crate::zygote_bridge::launches_of`]. 0: the guest does not tell it.
    front_launch: u32,
    pending_move_drag: bool,
    meta_dirty: bool,
    shared_title: Option<String>,
    profile_id: Option<String>,
    profile_program: Option<String>,
    fixed_mode: bool,
    /// See [`Lease::fixed_mode_group`].
    hides_screen: bool,
    fixed_fit: FixedGuestFit,
    pressed_buttons: u8,
    open_inbox: VecDeque<OpenInboxItem>,
    kept_open: Option<KeptOpen>,
    links_supported: bool,
    notices_supported: bool,
    person_input: Option<PersonInput>,
    v2: WindowSurfaceTableV2,
    /// The launches that had a window. A window outside a shared guest has the launch 0.
    shown_launches: Vec<u32>,
    pending_v2_move: Option<HostWindowId>,
    /// Requests of the programs for the dock or for a new size, the newest last.
    pending_v2_state: Vec<MetaResultV2>,
    v2_keys: GuestKeyboard,
    /// The last poll of the display program in the guest, or the start.
    alive_ns: u64,
    /// The display program has shown a window since its last poll. More windows can follow.
    adds_windows: bool,
    asks: Asks,
    /// See [`SURFACE_META_RESTORES`].
    restores: bool,
    /// See [`SURFACE_META_PINGS`].
    pings: bool,
    /// See [`SURFACE_META_ANSWERED`].
    answered: bool,
    /// See [`SURFACE_META_BARE`].
    bare: bool,
    /// The time of the last [`SURFACE_META_WOKE`].
    woke_ns: Option<u64>,
    /// The display program ends at its next poll.
    ending: bool,
    /// The X11 bridge of the session knows the event `CLOSE`.
    bridge_closes: bool,
    /// The X11 bridge of an older image goes on after the order to end.
    ignores_end: bool,
    /// The number of new pictures of its own windows.
    pictures: u64,
}

/// The way of a close request to the windows of a guest.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Asks {
    /// The display program knows no close request.
    Nothing,
    /// The display program sends each window on its own.
    EachWindow,
    /// One picture has all windows. The display program counts them and passes the request on.
    AllAtOnce { windows: u32 },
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
    /// The picture has the title bar of Windows, so the desktop draws none.
    has_frame: bool,
    resizable: bool,
    min_size: (u32, u32),
    grab_input: bool,
    app_label: String,
    title: String,
    app_id: String,
    cached_display_title: String,
    cached_display_title_arc: Arc<str>,
    cached_title_src: String,
    cached_app_id_src: String,
    cached_local_win_id: u32,
    rect: WinRect,
    saved_rect: Option<WinRect>,
    maximized: bool,
    fullscreen: bool,
    pre_fullscreen_rect: Option<WinRect>,
    pre_fullscreen_maximized: bool,
    /// In the dock only. The window keeps its place and takes no new picture.
    minimized: bool,
    bitmap: Option<ImageBitmap>,
    /// The number of the picture on the screen.
    bitmap_seq: u64,
    /// The number of the picture in the scene of the desktop. A copy to the screen leaves an older one there.
    scene_seq: u64,
    frame_geom_w: u32,
    frame_geom_h: u32,
    last_sent_resize: (u32, u32),
    /// Place of the picture and size of the work area that the program knows.
    told_place: Option<((i32, i32), (u32, u32))>,
    window_state: Option<cranpose::WindowState>,
}

impl V2HostWindow {
    fn is_overlay(&self) -> bool {
        matches!(self.kind, WindowKind::Popup | WindowKind::Tooltip)
    }

    /// Height of the title bar that the desktop draws.
    fn bar(&self) -> f32 {
        if self.has_frame || self.is_overlay() || self.fullscreen { 0.0 } else { TITLE_BAR_H + 1.0 }
    }

    /// Screen-space top-left origin of this window. Full-screen windows start at `(0, 0)` over the menu bar.
    fn screen_pos(&self) -> (f32, f32) {
        if self.fullscreen {
            (0.0, 0.0)
        } else {
            (self.rect.x, TOP_BAR_H + self.rect.y)
        }
    }

    /// Place of the picture of the program in the work area. The program counts the place of a menu
    /// from here.
    fn picture_pos(&self) -> (f32, f32) {
        let (x, y) = self.screen_pos();
        (x, y - TOP_BAR_H + self.bar())
    }

    /// Smallest size of the window. The three lights and a short title fit into the title bar.
    fn least(&self) -> (f32, f32) {
        if self.is_overlay() {
            return (16.0, 16.0);
        }
        let (w, h) = (self.min_size.0 as f32, self.min_size.1 as f32);
        (w.max(if self.has_frame { 64.0 } else { 160.0 }), h.max(64.0) + self.bar())
    }

    /// Makes the window as large as its program needs. A program can name its smallest size late, and
    /// the window can come back with an older size. Returns true for a window that was too small.
    fn grow_to_least(&mut self) -> bool {
        let (w, h) = self.least();
        let grows = !self.is_overlay()
            && !self.maximized
            && !self.fullscreen
            && (self.rect.w < w || self.rect.h < h);
        if grows {
            (self.rect.w, self.rect.h) = (self.rect.w.max(w), self.rect.h.max(h));
        }
        grows
    }

    /// Takes the smallest size that the program named, up to the size of the work area.
    fn set_min_size(&mut self, (w, h): (u32, u32), work_w: f32, work_h: f32) {
        self.min_size = (w.min(work_w as u32), h.min((work_h - self.bar()) as u32));
    }

    /// Gives a new window its size and moves it into the work area. A dialog opens in the upper
    /// middle of its owner.
    fn place(&mut self, owner: Option<WinRect>, picture: (u32, u32), work_w: f32, work_h: f32) {
        let is_main = matches!(self.kind, WindowKind::Normal) && self.parent_host_id.is_none() && self.resizable;
        let size = if is_main { opening_size(picture, self.min_size, USUAL_SIZE) } else { picture };
        self.fit(size, work_w, work_h);
        let r = &mut self.rect;
        if let (WindowKind::Dialog, Some(owner)) = (self.kind, owner) {
            r.x = libm::roundf(owner.x + (owner.w - r.w) * 0.5);
            r.y = libm::roundf(owner.y + (owner.h - r.h) * 0.3);
        }
        r.x = r.x.min(work_w - r.w).max(0.0);
        r.y = r.y.min(work_h - r.h).max(0.0);
    }

    /// Gives the window the size of a picture. A large picture gets the size of the work area.
    fn fit(&mut self, picture: (u32, u32), work_w: f32, work_h: f32) {
        let least = self.least();
        self.rect.w = (picture.0 as f32).max(least.0).min(work_w);
        self.rect.h = (picture.1 as f32 + self.bar()).max(least.1).min(work_h);
    }

    /// Size of the picture that fills the window.
    fn body(&self) -> (u32, u32) {
        (
            (self.rect.w as u32).clamp(64, 3840),
            ((self.rect.h - self.bar()).max(64.0) as u32).clamp(64, 2160),
        )
    }
    fn refresh_display_title(&mut self) {
        refresh_cached_display_title_into(
            &mut self.cached_display_title,
            &mut self.cached_title_src,
            &mut self.cached_app_id_src,
            &mut self.cached_local_win_id,
            &self.title,
            &self.app_id,
            self.local_win_id,
        );
        if self.cached_display_title_arc.as_ref() != self.cached_display_title.as_str() {
            self.cached_display_title_arc = Arc::from(self.cached_display_title.as_str());
        }
    }
}

/// A window gets this size when its program names none.
const USUAL_SIZE: (u32, u32) = (960, 680);

struct V2HostWindowsState {
    windows: Vec<V2HostWindow>,
    /// Windows of closed guests. They come back when the program has to ask a question.
    away: Vec<V2HostWindow>,
    focused: Option<HostWindowId>,
    saved_recovery_focus: Option<HostWindowId>,
    pending_raise: Option<HostWindowId>,
    layout_rev: u64,
    synced_layout_rev: u64,
}

static V2_HOST_WINDOWS: SpinMutex<V2HostWindowsState> = SpinMutex::new(V2HostWindowsState {
    windows: Vec::new(),
    away: Vec::new(),
    focused: None,
    saved_recovery_focus: None,
    pending_raise: None,
    layout_rev: 1,
    synced_layout_rev: 1,
});

pub fn has_v2_windows(binding: Binding) -> bool {
    V2_HOST_WINDOWS.lock().windows.iter().any(|w| w.binding == binding)
}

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

impl V2HostWindow {
    fn is_hidden(&self, recovery: Option<Binding>) -> bool {
        self.minimized || recovery == Some(self.binding)
    }

    #[inline]
    fn focus_node(&self, recovery: Option<Binding>) -> V2FocusNode {
        V2FocusNode {
            host_id: self.host_id,
            session_id: self.binding.surface,
            run_id: RunId(u64::from(self.launch_id)),
            parent_host_id: self.parent_host_id,
            kind: self.kind,
            modal_scope: self.modal_scope,
            hidden: self.is_hidden(recovery),
        }
    }

    fn entry(&self, recovery: Option<Binding>) -> V2WindowEntry {
        V2WindowEntry {
            host_id: self.host_id,
            session_id: self.binding.surface,
            run_id: RunId(u64::from(self.launch_id)),
            parent_host_id: self.parent_host_id,
            kind: self.kind,
            modal_scope: self.modal_scope,
            app_label: self.app_label.clone(),
            title: self.title.clone(),
            hidden: self.is_hidden(recovery),
        }
    }
}

fn with_v2_focus_nodes<R>(
    windows: &[V2HostWindow],
    recovery: Option<Binding>,
    f: impl FnOnce(&[V2FocusNode]) -> R,
) -> R {
    const INLINE_MAX: usize = 32;
    if windows.len() <= INLINE_MAX {
        let mut stack = [V2FocusNode::EMPTY; INLINE_MAX];
        for (dst, src) in stack.iter_mut().zip(windows.iter()) {
            *dst = src.focus_node(recovery);
        }
        f(&stack[..windows.len()])
    } else {
        let mut heap = Vec::with_capacity(windows.len());
        heap.extend(windows.iter().map(|w| w.focus_node(recovery)));
        f(&heap)
    }
}

fn fill_v2_focus_nodes_into(
    windows: &[V2HostWindow],
    recovery: Option<Binding>,
    out: &mut Vec<V2FocusNode>,
) {
    out.clear();
    out.extend(windows.iter().map(|w| w.focus_node(recovery)));
}

fn fill_v2_window_entries_into(windows: &[V2HostWindow], out: &mut Vec<V2WindowEntry>) {
    for (i, w) in windows.iter().enumerate() {
        if let Some(slot) = out.get_mut(i) {
            slot.host_id = w.host_id;
            slot.session_id = w.binding.surface;
            slot.run_id = RunId(u64::from(w.launch_id));
            slot.parent_host_id = w.parent_host_id;
            slot.kind = w.kind;
            slot.modal_scope = w.modal_scope;
            assign_str_reuse(&mut slot.app_label, &w.app_label);
            assign_str_reuse(&mut slot.title, &w.title);
            slot.hidden = w.is_hidden(None);
        } else {
            out.push(w.entry(None));
        }
    }
    out.truncate(windows.len());
}

static GRAB_DISMISS_GATE: SpinMutex<GrabDismissGate> = SpinMutex::new(GrabDismissGate::new());
static GRAB_DISMISS_GATE_VR_TARGETED: SpinMutex<GrabDismissGate> =
    SpinMutex::new(GrabDismissGate::new());

/// Bit flags carried by `HC_SURFACE_META` (`0xC4A0_0021`).
/// Bit 0 comes from an older image, for a program with a title bar of its own. The desktop draws the
/// same title bar for each program, so it does not ask.
pub const SURFACE_META_START_MOVE: u64 = 1 << 1;
/// The guest knows the event `KEYBOARD`. It sends this at its start and after its saved memory returns.
pub const SURFACE_META_LAYOUTS: u64 = 1 << 2;
/// The guest knows the event `CLOSE`. The number of its windows is exact, also zero.
pub const SURFACE_META_ASKS: u64 = 1 << 3;
/// The display server shows each window once after the start from saved memory.
pub const SURFACE_META_RESTORES: u64 = 1 << 4;
/// The display program can ask its programs if they still answer. See [`cranos_runtime::silence`].
pub const SURFACE_META_PINGS: u64 = 1 << 5;
/// Each program has answered the last question.
pub const SURFACE_META_ANSWERED: u64 = 1 << 6;
/// The guest came back from its saved memory, or it goes on after a copy.
pub const SURFACE_META_WOKE: u64 = 1 << 7;
/// No program has a window with a frame, but one without a frame is there, for example a splash screen.
pub const SURFACE_META_BARE: u64 = 1 << 8;

/// Live metadata for the currently focused container window, consumed by the Global System Menu Bar.
#[derive(Clone, Debug)]
pub struct FocusedContainerInfo {
    pub binding: Binding,
    pub app_index: Option<usize>,
    pub label: String,
    pub image: String,
    pub saved: bool,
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
    pub is_behind: bool,
    pub kind: WindowKind,
    pub modal_scope: ModalScope,
    pub has_frame: bool,
    pub resizable: bool,
    pub min_size: (u32, u32),
    /// Size of the newest picture when the program chose it.
    pub chosen_size: Option<(u32, u32)>,
    pub grab_input: bool,
    pub title: String,
    pub app_id: String,
    pub anchor: Option<LogicalRect>,
    pub placeholder: Option<Placeholder>,
    pub front: Option<Arc<FrameV2>>,
}

/// A guest chooses the numbers of its launches, so the list has a limit.
const MAX_SHOWN_LAUNCHES: usize = 256;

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
    w.adds_windows |= matches!(res, MetaResultV2::Mapped { .. });
    if matches!(res, MetaResultV2::Mapped { .. })
        && w.shown_launches.len() < MAX_SHOWN_LAUNCHES
        && !w.shown_launches.contains(&meta.launch_id)
    {
        w.shown_launches.push(meta.launch_id);
    }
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
        MetaResultV2::Minimize(_)
        | MetaResultV2::SetMaximized { .. }
        | MetaResultV2::SetFullscreen { .. } => {
            // A program that repeats a request adds nothing to the list.
            w.pending_v2_state.retain(|r| *r != res);
            w.pending_v2_state.push(res);
            drop(slot);
            crate::smp::wake_bsp();
        }
        MetaResultV2::Rejected => {}
    }
    res
}

/// Processes a `HC_WINDOW_META_V2 (0xC4A0_0022)` descriptor for session `id`.
/// Returns the allocated `host_token` (> 0) on `OP_MAP`, `0` on other accepted ops,
/// or `u64::MAX` on rejection.
pub fn handle_meta_v2(id: Binding, raw: &[u8]) -> u64 {
    let Some(mut meta) = WindowMetaV2::from_bytes(raw) else {
        return u64::MAX;
    };
    // An older image sends this flag for a program with a title bar of its own. The desktop draws the
    // same title bar for each program.
    meta.flags &= !META_FLAG_HAS_FRAME;
    match handle_meta_v2_result(id, &meta) {
        MetaResultV2::Mapped { host_token, .. } => host_token,
        MetaResultV2::StartMove(_)
        | MetaResultV2::Updated(_)
        | MetaResultV2::Unmapped(_)
        | MetaResultV2::StartResize { .. }
        | MetaResultV2::AckedConfigure { .. }
        | MetaResultV2::Minimize(_)
        | MetaResultV2::SetMaximized { .. }
        | MetaResultV2::SetFullscreen { .. } => 0,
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

/// Configures whether `(id, host_id)` reports numbered resize replies and retires open or queued
/// resize requests from any earlier agent connection.
pub fn set_v2_window_numbered_resizes(id: Binding, host_id: HostWindowId, numbered: bool) -> bool {
    let mut slot = windows();
    slot.find(id)
        .is_some_and(|w| w.v2.set_window_numbered_resizes(host_id, numbered))
}

/// Retires an open resize request that was discarded before reaching the guest.
pub fn retire_v2_resize_request(id: Binding, host_id: HostWindowId, request: u32) -> bool {
    let mut slot = windows();
    slot.find(id)
        .is_some_and(|w| w.v2.retire_resize_request(host_id, request))
}

/// An event waits for this guest.
pub fn has_events(id: Binding) -> bool {
    windows().find(id).is_some_and(|w| w.channel.queued() > 0 || w.v2.has_pending_events())
}

/// Pops the next targeted `HC_WINDOW_POLL_V2 (0xC4A0_0023)` event for session `id`.
/// Returns `None` if the session has been retired so the guest exits cleanly.
pub fn poll_event_v2(id: Binding) -> Option<PollEventV2> {
    let mut slot = windows();
    let w = slot.find(id)?;
    w.alive_ns = cpu::now_nanos();
    w.adds_windows = false;
    w.asks = Asks::EachWindow;
    if w.ending && !w.v2.has_pending_events() {
        return Some(PollEventV2 { rax: u64::MAX, ..PollEventV2::EMPTY });
    }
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
            w.pictures += 1;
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

struct FrameToBuild {
    host_id: HostWindowId,
    commit_seq: u64,
    geom_w: u32,
    geom_h: u32,
    picture: CroppedFrame,
    bar: u32,
    can_fb: bool,
    chosen: bool,
}

struct V2SyncScratch {
    snaps: Vec<V2WindowSnapshot>,
    ids: Vec<HostWindowId>,
    closed: Vec<Binding>,
    snap_labels: Vec<String>,
    newly_mapped: Vec<HostWindowId>,
    frames_to_build: Vec<FrameToBuild>,
    focus_nodes: Vec<V2FocusNode>,
    owner_chain: Vec<HostWindowId>,
}

impl V2SyncScratch {
    const fn new() -> Self {
        Self {
            snaps: Vec::new(),
            ids: Vec::new(),
            closed: Vec::new(),
            snap_labels: Vec::new(),
            newly_mapped: Vec::new(),
            frames_to_build: Vec::new(),
            focus_nodes: Vec::new(),
            owner_chain: Vec::new(),
        }
    }

    fn take(&mut self) -> Self {
        core::mem::replace(self, Self::new())
    }

    fn put(&mut self, mut returned: Self) {
        const MAX_CAP: usize = 64;
        for sn in &mut returned.snaps {
            sn.front = None;
        }
        returned.snaps.truncate(MAX_CAP);
        returned.ids.clear();
        returned.closed.clear();
        returned.snap_labels.truncate(MAX_CAP);
        returned.newly_mapped.clear();
        returned.frames_to_build.clear();
        returned.focus_nodes.clear();
        returned.owner_chain.clear();
        if returned.snaps.capacity() > MAX_CAP {
            returned.snaps.shrink_to(MAX_CAP);
        }
        if returned.ids.capacity() > MAX_CAP {
            returned.ids.shrink_to(MAX_CAP);
        }
        if returned.closed.capacity() > MAX_CAP {
            returned.closed.shrink_to(MAX_CAP);
        }
        if returned.snap_labels.capacity() > MAX_CAP {
            returned.snap_labels.shrink_to(MAX_CAP);
        }
        if returned.newly_mapped.capacity() > MAX_CAP {
            returned.newly_mapped.shrink_to(MAX_CAP);
        }
        if returned.frames_to_build.capacity() > MAX_CAP {
            returned.frames_to_build.shrink_to(MAX_CAP);
        }
        if returned.focus_nodes.capacity() > MAX_CAP {
            returned.focus_nodes.shrink_to(MAX_CAP);
        }
        if returned.owner_chain.capacity() > MAX_CAP {
            returned.owner_chain.shrink_to(MAX_CAP);
        }
        if self.snaps.capacity() <= returned.snaps.capacity() {
            *self = returned;
        }
    }
}

static V2_SYNC_SCRATCH: SpinMutex<V2SyncScratch> = SpinMutex::new(V2SyncScratch::new());
static V2_SNAPSHOT_IDS_SCRATCH: SpinMutex<Vec<HostWindowId>> = SpinMutex::new(Vec::new());

fn v2_windows_snapshot_into(out: &mut Vec<V2WindowSnapshot>, ids: &mut Vec<HostWindowId>) {
    let mut write_idx = 0usize;
    let now = cpu::now_nanos();
    let mut slot = windows();
    for w in slot.items.iter_mut().filter(|w| !w.leaves) {
        let binding = w.channel.id;
        ids.clear();
        ids.extend(w.v2.windows().iter().map(|v| v.host_id));
        for &hid in ids.iter() {
            let front = w.v2.latch_front(hid);
            if !w.v2.opens(hid, now) {
                continue;
            }
            if let Some(v) = w.v2.by_host_id(hid) {
                if let Some(existing) = out.get_mut(write_idx) {
                    existing.binding = binding;
                    existing.host_id = v.host_id;
                    existing.local_win_id = v.local_win_id;
                    existing.parent_host_id = v.parent_host_id;
                    existing.launch_id = v.launch_id;
                    existing.is_behind = v.is_behind;
                    existing.kind = v.kind;
                    existing.modal_scope = v.modal_scope;
                    existing.has_frame = v.has_frame;
                    existing.resizable = v.resizable;
                    existing.min_size = v.min_size;
                    existing.chosen_size = v.chosen_size();
                    existing.grab_input = v.grab_input;
                    assign_str_reuse(&mut existing.title, &v.title);
                    assign_str_reuse(&mut existing.app_id, &v.app_id);
                    existing.anchor = v.anchor;
                    existing.placeholder = v.placeholder;
                    existing.front = front;
                } else {
                    out.push(V2WindowSnapshot {
                        binding,
                        host_id: v.host_id,
                        local_win_id: v.local_win_id,
                        parent_host_id: v.parent_host_id,
                        launch_id: v.launch_id,
                        is_behind: v.is_behind,
                        kind: v.kind,
                        modal_scope: v.modal_scope,
                        has_frame: v.has_frame,
                        resizable: v.resizable,
                        min_size: v.min_size,
                        chosen_size: v.chosen_size(),
                        grab_input: v.grab_input,
                        title: v.title.clone(),
                        app_id: v.app_id.clone(),
                        anchor: v.anchor,
                        placeholder: v.placeholder,
                        front,
                    });
                }
                write_idx += 1;
            }
        }
    }
    out.truncate(write_idx);
}

/// Latches pending frames and returns snapshots of every open Wire ABI v2 window across all
/// active guest sessions (for multi-window compositing and CranVR lifted windows). The windows of a
/// closed guest are not among them.
pub fn v2_windows_snapshot() -> Vec<V2WindowSnapshot> {
    let estimated: usize = windows()
        .items
        .iter()
        .filter(|w| !w.leaves)
        .map(|w| w.v2.windows().len())
        .sum();
    if estimated == 0 {
        return Vec::new();
    }
    let mut ids = core::mem::take(&mut *V2_SNAPSHOT_IDS_SCRATCH.lock());
    ids.clear();
    let mut out = Vec::with_capacity(estimated);
    v2_windows_snapshot_into(&mut out, &mut ids);
    ids.clear();
    if ids.capacity() <= 64 {
        let mut slot = V2_SNAPSHOT_IDS_SCRATCH.lock();
        if slot.capacity() < ids.capacity() {
            *slot = ids;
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
    let ok = slot.items.last_mut().is_some_and(|w| {
        let layouts = w.v2_keys.focus(&crate::input::layouts());
        w.push_v2_keys(host_id, layouts);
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
        wake_guests();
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
            if kind == BUTTON && b != 0 {
                w.note_person(Some(host_id));
            }
            if (kind, a) == (FOCUS, 0) {
                w.v2_keys.blur();
            }
            let ok = w.v2.push_event(host_id, kind, a, b, SCALE_1X_MILLI, state_flags);
            drop(slot);
            if ok {
                wake_guests();
            }
            return ok;
        }
    }
    false
}

/// Removes ONLY v2 host windows (top-level windows, dialogs, and popups) belonging to departing
/// `binding`, preserving every sibling guest session's windows, dialogs, and focus untouched.
pub fn purge_v2_binding(binding: Binding) -> bool {
    let recovery = crate::win_agent_host::recovery_desktop_binding();
    let (removed_any, prev_focused, next_focused) = {
        let mut st = V2_HOST_WINDOWS.lock();
        let (removed, next_foc) = with_v2_focus_nodes(&st.windows, recovery, |nodes| {
            purge_v2_session_windows_nodes::<32>(nodes, st.focused, binding.surface)
        });
        if removed.is_empty() {
            return false;
        }
        let prev_foc = st.focused;
        st.windows.retain(|w| w.binding != binding);
        if st
            .saved_recovery_focus
            .is_some_and(|hid| small_batch_contains(&removed, &hid))
        {
            st.saved_recovery_focus = None;
        }
        st.focused = next_foc;
        if st
            .pending_raise
            .is_some_and(|hid| small_batch_contains(&removed, &hid))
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

/// The last used guest has windows of its own. The common window has nothing to show for it.
pub fn last_guest_has_own_windows() -> bool {
    let recovery = crate::win_agent_host::recovery_desktop_binding();
    windows().items.last().is_some_and(|w| !w.uses_common_window(recovery))
}

/// The common window shows a guest, not the page with all containers.
pub fn shows_guest() -> bool {
    windows().shown_guest().is_some()
}

/// The guest in the common window got windows of its own. The next [`sync`] closes this window, so
/// nothing takes the place of the guest until then.
pub fn common_window_ends() -> bool {
    let slot = windows();
    slot.shown.is_some() && !slot.menu && slot.common().is_none()
}

/// Program in a guest without windows of its own. All these guests share one window.
#[derive(Clone, PartialEq)]
pub struct CommonGuest {
    pub binding: Binding,
    /// Number of the program in a shared guest.
    pub launch: Option<u32>,
    pub label: String,
    /// Entry of the Linux catalog.
    pub entry: Option<usize>,
    /// The common window shows this guest with this program in front, or nobody knows which one is in front.
    pub shown: bool,
    /// A second click in the dock hides the window. CranOS must know that this program is in front.
    pub hides: bool,
}

/// Programs that use the common window, the guest in front last. A guest leaves the list when a
/// person closes it. It can need seconds for its end.
pub fn common_guests() -> Vec<CommonGuest> {
    let guests: Vec<_> = {
        let slot = windows();
        if slot.commons().next().is_none() {
            return Vec::new();
        }
        let catalog = catalog();
        let shown = slot.shown_guest().map(|w| w.channel.id);
        slot.commons()
            .map(|w| {
                (
                    w.channel.id,
                    w.label(&catalog),
                    w.app,
                    shown == Some(w.channel.id),
                    w.front_launch,
                )
            })
            .collect()
    };
    let catalog = catalog();
    let mut programs = Vec::with_capacity(guests.len());
    for (binding, label, entry, shown, front) in guests {
        let members = crate::zygote_bridge::programs_of(&catalog, binding);
        if members.is_empty() {
            programs.push(CommonGuest {
                binding,
                launch: None,
                label,
                entry,
                shown,
                hides: true,
            });
            continue;
        }
        let front = members.iter().map(|member| member.0).find(|&launch| launch == front);
        let hides = front.is_some() || members.len() == 1;
        programs.extend(members.into_iter().map(|(launch, label, entry)| CommonGuest {
            binding,
            launch: Some(launch),
            label,
            entry,
            shown: shown && front.is_none_or(|front| front == launch),
            hides,
        }));
    }
    programs
}

/// Name of what the common window of the guests shows. `None` stands for the page with all
/// containers.
pub fn common_window_name() -> Option<String> {
    let (binding, label, front) = {
        let slot = windows();
        let shown = slot.shown_guest()?;
        let catalog = catalog();
        (shown.channel.id, shown.label(&catalog), shown.front_launch)
    };
    let catalog = catalog();
    let programs = crate::zygote_bridge::programs_of(&catalog, binding);
    if programs.is_empty() {
        return Some(label);
    }
    if let Some(pos) = programs.iter().position(|program| program.0 == front) {
        return Some(programs.into_iter().nth(pos).map(|p| p.1).unwrap_or(label));
    }
    let mut joined = String::with_capacity(programs.len() * 16);
    join_comma_strs_into(&mut joined, programs.iter().map(|p| p.1.as_str()));
    Some(joined)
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

/// Does what the programs asked with the buttons of their own title bars.
fn apply_v2_state_requests(s: &mut UiShared) -> bool {
    let has_any = windows()
        .items
        .iter()
        .any(|w| !w.pending_v2_state.is_empty());
    if !has_any {
        return false;
    }
    let work_w = s.desktop.workspace_w();
    let work_h = s.desktop.workspace_h();
    let screen_w = s.desktop.screen_w;
    let screen_h = s.desktop.screen_h;
    let mut shown: SmallCopyBatch<HostWindowId, 32> = SmallCopyBatch::new();
    {
        let st = V2_HOST_WINDOWS.lock();
        for w in &st.windows {
            shown.push(w.host_id);
        }
    }
    let mut requests: SmallCopyBatch<MetaResultV2, 16> = SmallCopyBatch::new();
    for w in &mut windows().items {
        let v2 = &w.v2;
        w.pending_v2_state.retain(|request| {
            // The window is not open yet. It gets the request later.
            let waits = request.window().is_some_and(|id| {
                !small_batch_contains(&shown, &id) && v2.by_host_id(id).is_some()
            });
            if !waits {
                requests.push(*request);
            }
            waits
        });
    }
    let mut changed = false;
    requests.for_each(|request| {
        match request {
            MetaResultV2::Minimize(host_id) => {
                minimize_v2_windows(Some(host_id));
                changed = true;
            }
            MetaResultV2::SetMaximized { host_id, on } => {
                if is_v2_window_fullscreen(host_id) {
                    changed |= set_v2_window_fullscreen(host_id, false, screen_w, screen_h);
                }
                let differs = V2_HOST_WINDOWS
                    .lock()
                    .windows
                    .iter()
                    .any(|w| w.host_id == host_id && w.maximized != on);
                if differs {
                    toggle_v2_window_maximize(host_id, work_w, work_h);
                    changed = true;
                }
            }
            MetaResultV2::SetFullscreen { host_id, on }
                if set_v2_window_fullscreen(host_id, on, screen_w, screen_h) =>
            {
                if on {
                    s.desktop.close_popovers();
                }
                changed = true;
            }
            _ => {}
        }
    });
    changed
}

fn resolve_v2_window_app_label_into(
    binding: Binding,
    launch_id: u32,
    wayland_app_id: &str,
    out: &mut String,
) {
    let launch_lbl = crate::zygote_bridge::app_label_for_launch(binding, launch_id)
        .or_else(|| crate::win_agent_host::app_label_for_launch(binding, launch_id));
    if let Some(lbl) = launch_lbl.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        assign_str_reuse(out, lbl);
        return;
    }
    let cat = catalog();
    let slot = windows();
    let session_lbl = slot.items.iter().find(|w| w.channel.id == binding).and_then(|w| {
        if let Some(idx) = w.app {
            cat.get(idx).map(|e| e.label.as_str())
        } else {
            w.shared_title.as_deref()
        }
    });
    let chosen = resolve_global_bar_app_label_str(None, session_lbl, Some(wayland_app_id));
    assign_str_reuse(out, chosen);
}

fn resolve_v2_window_app_label(binding: Binding, launch_id: u32, wayland_app_id: &str) -> String {
    let mut out = String::new();
    resolve_v2_window_app_label_into(binding, launch_id, wayland_app_id, &mut out);
    out
}

/// Application name and session of a guest window, focused or not.
pub fn v2_app_label(hid: HostWindowId) -> Option<(String, Binding)> {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let mut app_id_stack = [0u8; 96];
    let mut app_id_heap: Option<String> = None;
    let (binding, launch_id, app_id_len) = {
        let st = V2_HOST_WINDOWS.lock();
        let w = st.windows.iter().find(|w| w.host_id == hid)?;
        if rec_binding == Some(w.binding) {
            return None;
        }
        let bytes = w.app_id.as_bytes();
        let len = if bytes.len() <= app_id_stack.len() {
            app_id_stack[..bytes.len()].copy_from_slice(bytes);
            bytes.len()
        } else {
            app_id_heap = Some(w.app_id.clone());
            0
        };
        (w.binding, w.launch_id, len)
    };
    let app_id = match app_id_heap.as_deref() {
        Some(s) => s,
        None => core::str::from_utf8(&app_id_stack[..app_id_len]).unwrap_or(""),
    };
    Some((resolve_v2_window_app_label(binding, launch_id, app_id), binding))
}

fn v2_program_windows_with_mode_nodes() -> SmallCopyBatch<(HostWindowId, usize, bool, bool), 32> {
    let mut mapped: SmallCopyBatch<(HostWindowId, Binding, u32, bool), 32> = SmallCopyBatch::new();
    {
        let st = V2_HOST_WINDOWS.lock();
        with_v2_focus_nodes(&st.windows, None, |nodes| {
            for (w, node) in st.windows.iter().zip(nodes.iter()) {
                if is_dock_eligible_node(node) {
                    mapped.push((w.host_id, w.binding, w.launch_id, w.minimized));
                }
            }
        });
    }
    let mut sessions: SmallCopyBatch<(Binding, Option<usize>, bool), 16> = SmallCopyBatch::new();
    {
        let slot = windows();
        for w in &slot.items {
            sessions.push((w.channel.id, w.app, w.saved));
        }
    }
    let catalog = catalog();
    let mut out = SmallCopyBatch::new();
    mapped.for_each(|(host_id, binding, launch_id, minimized)| {
        let mut session = None;
        sessions.for_each(|(id, app, saved)| {
            if id == binding && session.is_none() {
                session = Some((app, saved));
            }
        });
        if let Some(index) = crate::zygote_bridge::entry_of_launch(&catalog, binding, launch_id)
            .or_else(|| session.and_then(|s| s.0))
        {
            let saved = session.is_some_and(|s| s.1);
            out.push((host_id, index, saved, minimized));
        }
    });
    out
}

/// Guest windows with the catalog entry of their program, the highest window last. In a shared
/// guest the launch names the program.
pub fn v2_program_windows() -> Vec<(HostWindowId, usize)> {
    let batch = v2_program_windows_with_mode_nodes();
    let mut out = Vec::with_capacity(batch.len());
    batch.for_each(|(host_id, index, _, _)| out.push((host_id, index)));
    out
}

/// Window that a person means with a running program in the requested persistence mode: its highest
/// one on the desktop, or the highest one in the dock when all of them are there.
pub fn window_of_program_mode(index: usize, saved: bool) -> Option<HostWindowId> {
    let batch = v2_program_windows_with_mode_nodes();
    let mut last_visible = None;
    let mut last_minimized = None;
    batch.for_each(|(host_id, idx, is_saved, minimized)| {
        if idx == index && is_saved == saved {
            if minimized {
                last_minimized = Some(host_id);
            } else {
                last_visible = Some(host_id);
            }
        }
    });
    last_visible.or(last_minimized)
}

/// Highest top-level guest window belonging to `binding` (on the desktop first, then minimized).
/// When `index` is `Some`, a shared-guest launch requires a positive catalog match (never raising
/// a sibling or unknown launch); a single-program binding falls back to its own `w.app` index.
pub fn window_of_binding(binding: Binding, index: Option<usize>) -> Option<HostWindowId> {
    let mut mapped: SmallCopyBatch<(HostWindowId, u32, bool), 32> = SmallCopyBatch::new();
    {
        let st = V2_HOST_WINDOWS.lock();
        with_v2_focus_nodes(&st.windows, None, |nodes| {
            for (w, node) in st.windows.iter().zip(nodes.iter()) {
                if is_dock_eligible_node(node) && w.binding == binding {
                    mapped.push((w.host_id, w.launch_id, w.minimized));
                }
            }
        });
    }
    let binding_app = windows()
        .items
        .iter()
        .find(|w| w.channel.id == binding)
        .and_then(|w| w.app);
    let cat = index.map(|_| catalog());
    let mut last_visible = None;
    let mut last_minimized = None;
    mapped.for_each(|(host_id, launch_id, minimized)| {
        let matches = index.is_none_or(|want| {
            let entries = cat.as_deref().unwrap_or(&[]);
            crate::zygote_bridge::entry_of_launch(entries, binding, launch_id).or(binding_app)
                == Some(want)
        });
        if matches {
            if minimized {
                last_minimized = Some(host_id);
            } else {
                last_visible = Some(host_id);
            }
        }
    });
    last_visible.or(last_minimized)
}

/// Returns live screen-space descriptors of all mapped Normal/Dialog v2 windows for CranVR.
pub fn v2_host_windows_for_bridge() -> Vec<(HostWindowId, Binding, String, WinRect)> {
    let st = V2_HOST_WINDOWS.lock();
    st.windows
        .iter()
        .filter(|w| matches!(w.kind, WindowKind::Normal | WindowKind::Dialog))
        .map(|w| {
            let lbl = if !w.cached_display_title.is_empty() {
                w.cached_display_title.clone()
            } else {
                let mut s = String::with_capacity(w.title.len().max(24));
                resolve_v2_display_title_into(&w.title, &w.app_id, w.local_win_id, &mut s);
                s
            };
            (w.host_id, w.binding, lbl, w.rect)
        })
        .collect()
}

static V2_DOCK_ENTRIES_SCRATCH: SpinMutex<Vec<V2WindowEntry>> = SpinMutex::new(Vec::new());

/// Builds stable-ordered Dock task entries for ordinary top-level v2 windows.
pub fn v2_dock_tasks(max_chars: usize) -> Vec<V2DockTask> {
    let st = V2_HOST_WINDOWS.lock();
    if st.windows.is_empty() {
        return Vec::new();
    }
    let mut entries = V2_DOCK_ENTRIES_SCRATCH.lock();
    fill_v2_window_entries_into(&st.windows, &mut entries);
    build_v2_dock_tasks(&entries, st.focused, max_chars)
}

/// Resolves `host_id` through any active blocking modal chain without mutating state.
/// Returns `None` if `host_id` is no longer mapped.
pub fn resolve_v2_focus_target(host_id: HostWindowId) -> Option<HostWindowId> {
    let st = V2_HOST_WINDOWS.lock();
    if !st.windows.iter().any(|w| w.host_id == host_id) {
        return None;
    }
    Some(with_v2_focus_nodes(&st.windows, None, |nodes| {
        resolve_blocking_modal_nodes(nodes, host_id)
    }))
}

/// Activates a v2 Dock task button (or raises its active blocking modal dialog when blocked).
/// If the target window belongs to a Windows guest currently showing Recovery Desktop, exits
/// Recovery Desktop first so the floating v2 windows remount and receive focus cleanly.
/// Returns the effective [`HostWindowId`] that received focus and should be raised in Cranpose.
pub fn activate_v2_dock_task(host_id: HostWindowId) -> Option<HostWindowId> {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let (eff, exit_recovery) = {
        let mut st = V2_HOST_WINDOWS.lock();
        let guest = st.windows.iter().find(|w| w.host_id == host_id)?.binding;
        restore_v2_windows_locked(&mut st, host_id);
        let eff = with_v2_focus_nodes(&st.windows, None, |nodes| {
            resolve_blocking_modal_nodes(nodes, host_id)
        });
        let hidden = rec_binding == Some(guest);
        if hidden {
            st.saved_recovery_focus = Some(eff);
        }
        st.pending_raise = Some(eff);
        (eff, hidden)
    };
    if exit_recovery {
        let _ = crate::win_agent_host::set_recovery_desktop(false);
    }
    set_v2_focus(Some(eff));
    Some(eff)
}

/// Brings the last used window of a program to the front. The program got a file or an address, and
/// the person wants to see it. Does nothing for a program without a window of its own.
pub fn raise_program(label: &str) {
    let last = V2_HOST_WINDOWS
        .lock()
        .windows
        .iter()
        .rev()
        .find(|w| matches!(w.kind, WindowKind::Normal) && w.app_label == label)
        .map(|w| w.host_id);
    if let Some(host_id) = last {
        let _ = activate_v2_dock_task(host_id);
    }
}

/// Puts `host_id` with its owners and their windows back on the desktop.
fn restore_v2_windows_locked(st: &mut V2HostWindowsState, host_id: HostWindowId) {
    let back = with_v2_focus_nodes(&st.windows, None, |nodes| {
        window_group_nodes_small::<32>(nodes, host_id)
    });
    let mut changed = false;
    for w in st
        .windows
        .iter_mut()
        .filter(|w| w.minimized && small_batch_contains(&back, &w.host_id))
    {
        w.minimized = false;
        changed = true;
    }
    if changed {
        st.layout_rev = st.layout_rev.wrapping_add(1);
    }
}

/// Moves a guest window with its dialogs and menus into the dock. The window below it takes
/// the focus. `None` moves all guest windows.
pub fn minimize_v2_windows(only: Option<HostWindowId>) {
    let _ = dismiss_grabbing_v2_popups(None);
    let (lost_focus, exited_fs) = {
        let mut st = V2_HOST_WINDOWS.lock();
        let gone = only.map(|host| {
            with_v2_focus_nodes(&st.windows, None, |nodes| {
                window_group_nodes_small::<32>(nodes, host)
            })
        });
        let mut exited: SmallCopyBatch<(HostWindowId, u32, u32, u64), 16> = SmallCopyBatch::new();
        for w in &mut st.windows {
            if gone
                .as_ref()
                .is_none_or(|gone| small_batch_contains(gone, &w.host_id))
            {
                if w.fullscreen {
                    restore_window_from_fullscreen(w);
                    let (bw, bh) = w.body();
                    w.last_sent_resize = (bw, bh);
                    exited.push((w.host_id, bw, bh, v2_state_flags(w, false)));
                }
                w.minimized = true;
                // The next frame draws a new surface when the window comes back.
                w.window_state = None;
            }
        }
        let focused = st.focused;
        st.pending_raise = None;
        st.layout_rev = st.layout_rev.wrapping_add(1);
        (
            st.windows.iter().any(|w| w.minimized && focused == Some(w.host_id)),
            exited,
        )
    };
    exited_fs.for_each(|(hid, bw, bh, flags)| {
        let _ = push_v2_event_by_host_id(hid, RESIZE, bw, bh, flags);
    });
    if lost_focus {
        set_v2_focus(None);
    }
}

/// Guest windows that are in the dock only.
pub fn v2_minimized() -> Vec<HostWindowId> {
    let st = V2_HOST_WINDOWS.lock();
    st.windows.iter().filter(|w| w.minimized).map(|w| w.host_id).collect()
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

struct V2JsonMeta {
    host_id: HostWindowId,
    local_win_id: u32,
    parent_host_id: Option<HostWindowId>,
    modal_scope: ModalScope,
    launch_id: u32,
    binding: Binding,
    app_id: String,
    kind: WindowKind,
    has_frame: bool,
    minimized: bool,
    rect: WinRect,
}

struct V2DesktopJsonScratch {
    entries: Vec<V2WindowEntry>,
    meta: Vec<V2JsonMeta>,
    resolved_label: String,
}

impl V2DesktopJsonScratch {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            meta: Vec::new(),
            resolved_label: String::new(),
        }
    }
}

static V2_DESKTOP_JSON_SCRATCH: SpinMutex<V2DesktopJsonScratch> =
    SpinMutex::new(V2DesktopJsonScratch::new());

/// Read-only snapshot of mapped Wire ABI v2 windows and Dock tasks for `/desktop`
/// (`focused_window_id`, `managed_windows`, and `dock_tasks`), keeping legacy `/desktop`
/// `focused`/`windows` fields unchanged.
pub fn v2_desktop_state_json() -> (Option<u64>, Vec<String>, Vec<String>) {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let mut scratch = core::mem::replace(
        &mut *V2_DESKTOP_JSON_SCRATCH.lock(),
        V2DesktopJsonScratch::new(),
    );
    let (focused_id, dock_tasks) = {
        let st = V2_HOST_WINDOWS.lock();
        let entry_len = st.windows.len();
        fill_v2_window_entries_into(&st.windows, &mut scratch.entries);
        for (i, w) in st.windows.iter().enumerate() {
            if let Some(slot) = scratch.meta.get_mut(i) {
                slot.host_id = w.host_id;
                slot.local_win_id = w.local_win_id;
                slot.parent_host_id = w.parent_host_id;
                slot.modal_scope = w.modal_scope;
                slot.launch_id = w.launch_id;
                slot.binding = w.binding;
                assign_str_reuse(&mut slot.app_id, &w.app_id);
                slot.kind = w.kind;
                slot.has_frame = w.has_frame;
                slot.minimized = w.minimized;
                slot.rect = w.rect;
            } else {
                scratch.meta.push(V2JsonMeta {
                    host_id: w.host_id,
                    local_win_id: w.local_win_id,
                    parent_host_id: w.parent_host_id,
                    modal_scope: w.modal_scope,
                    launch_id: w.launch_id,
                    binding: w.binding,
                    app_id: w.app_id.clone(),
                    kind: w.kind,
                    has_frame: w.has_frame,
                    minimized: w.minimized,
                    rect: w.rect,
                });
            }
        }
        scratch.meta.truncate(entry_len);
        let visible_focused = st.focused.filter(|&hid| {
            st.windows
                .iter()
                .any(|w| w.host_id == hid && rec_binding != Some(w.binding))
        });
        let tasks = build_v2_dock_tasks(&scratch.entries, visible_focused, 9);
        (visible_focused.map(|id| id.0), tasks)
    };
    let mut rows = Vec::with_capacity(scratch.meta.len());
    for (w, entry) in scratch.meta.iter().zip(scratch.entries.iter()) {
        let kind = match w.kind {
            WindowKind::Normal => "normal",
            WindowKind::Dialog => "dialog",
            WindowKind::Popup => "popup",
            WindowKind::Tooltip => "tooltip",
        };
        let modal_scope = match w.modal_scope {
            ModalScope::None => V2ModalScopeView::None,
            ModalScope::Window(owner) => V2ModalScopeView::Window(owner.0),
            ModalScope::Run(run) => V2ModalScopeView::Run(run.0),
        };
        let app_label = if !entry.app_label.is_empty() {
            entry.app_label.as_str()
        } else {
            resolve_v2_window_app_label_into(
                w.binding,
                w.launch_id,
                &w.app_id,
                &mut scratch.resolved_label,
            );
            scratch.resolved_label.as_str()
        };
        let mut row = String::with_capacity(288);
        write_v2_window_json_into(
            &mut row,
            &V2WindowJsonView {
                host_id: w.host_id.0,
                local_win_id: w.local_win_id,
                parent_host_id: w.parent_host_id.map(|id| id.0),
                modal_scope,
                launch_id: w.launch_id,
                session_surface: w.binding.surface,
                app_id: &w.app_id,
                app_label,
                title: &entry.title,
                kind,
                has_frame: w.has_frame,
                focused: focused_id == Some(w.host_id.0),
                hidden_by_recovery: rec_binding == Some(w.binding),
                minimized: w.minimized,
                x: w.rect.x as i32,
                y: w.rect.y as i32,
                w: w.rect.w as i32,
                h: w.rect.h as i32,
            },
        );
        rows.push(row);
    }
    let mut dock_rows = Vec::with_capacity(dock_tasks.len());
    for t in &dock_tasks {
        let mut row = String::with_capacity(192);
        write_v2_dock_task_json_into(
            &mut row,
            &V2DockTaskJsonView {
                host_id: t.host_id.0,
                effective_target_id: t.effective_target_id.0,
                app_label: &t.app_label,
                title: &t.title,
                dock_badge: &t.dock_badge,
                dock_label: &t.dock_label,
                focused: t.focused,
                blocked_by_modal: t.blocked_by_modal,
            },
        );
        dock_rows.push(row);
    }
    if scratch.meta.capacity() <= 64 {
        let mut slot = V2_DESKTOP_JSON_SCRATCH.lock();
        if slot.meta.capacity() <= scratch.meta.capacity() {
            *slot = scratch;
        }
    }
    (focused_id, rows, dock_rows)
}

/// Records updated floating coordinates of a v2 window without triggering full recomposition.
pub fn sync_v2_window_moved(host_id: HostWindowId, sx: f32, sy: f32) {
    let mut st = V2_HOST_WINDOWS.lock();
    if let Some(w) = st.windows.iter_mut().find(|w| w.host_id == host_id) {
        if w.fullscreen {
            return;
        }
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
        if w.fullscreen {
            return false;
        }
        let least = w.least();
        w.rect.w = w_px.max(least.0);
        w.rect.h = h_px.max(least.1);
        let (bw, bh) = w.body();
        // A window without a picture has only a guessed size.
        if w.bitmap.is_none() || w.last_sent_resize == (bw, bh) {
            return false;
        }
        w.last_sent_resize = (bw, bh);
        (bw, bh, v2_state_flags(w, is_focused))
    };
    push_v2_event_by_host_id(host_id, RESIZE, target_body.0, target_body.1, target_body.2);
    true
}

fn v2_state_flags(w: &V2HostWindow, focused: bool) -> u64 {
    (if focused { STATE_ACTIVATED } else { 0 })
        | (if w.maximized { STATE_MAXIMIZED } else { 0 })
        | (if w.fullscreen { STATE_FULLSCREEN } else { 0 })
}

fn restore_window_from_fullscreen(w: &mut V2HostWindow) {
    w.fullscreen = false;
    w.maximized = w.pre_fullscreen_maximized;
    w.pre_fullscreen_maximized = false;
    if let Some(prev) = w.pre_fullscreen_rect.take() {
        w.rect = prev;
        w.grow_to_least();
    }
}

/// Returns `true` while any visible, non-minimized v2 guest window is in full screen.
pub fn has_fullscreen_v2_window() -> bool {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    V2_HOST_WINDOWS
        .lock()
        .windows
        .iter()
        .any(|w| w.fullscreen && !w.is_hidden(rec_binding))
}

/// Returns `true` when the currently focused visible v2 guest window is in full screen.
pub fn has_focused_fullscreen_v2_window() -> bool {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let st = V2_HOST_WINDOWS.lock();
    let Some(foc) = st.focused else {
        return false;
    };
    st.windows
        .iter()
        .any(|w| w.host_id == foc && w.fullscreen && !w.is_hidden(rec_binding))
}

/// Returns `true` if `host_id` is currently a visible full-screen v2 window.
pub fn is_v2_window_fullscreen(host_id: HostWindowId) -> bool {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    V2_HOST_WINDOWS
        .lock()
        .windows
        .iter()
        .any(|w| w.host_id == host_id && w.fullscreen && !w.is_hidden(rec_binding))
}

/// Exits full screen on `host_id` (e.g. when the user presses Escape), restoring its previous bounds.
pub fn exit_v2_fullscreen(host_id: HostWindowId) -> bool {
    set_v2_window_fullscreen(host_id, false, 0.0, 0.0)
}

/// Enters or exits full screen on a single normal v2 window over the menu bar and dock.
pub fn set_v2_window_fullscreen(
    host_id: HostWindowId,
    on: bool,
    screen_w: f32,
    screen_h: f32,
) -> bool {
    let mut resizes: SmallCopyBatch<(HostWindowId, u32, u32, u64), 16> = SmallCopyBatch::new();
    let mut focus_change: Option<(Option<HostWindowId>, HostWindowId)> = None;
    {
        let mut st = V2_HOST_WINDOWS.lock();
        let Some(pos) = st.windows.iter().position(|w| w.host_id == host_id) else {
            return false;
        };
        if on {
            if st.windows[pos].kind != WindowKind::Normal || st.windows[pos].minimized {
                return false;
            }
            let blocked = with_v2_focus_nodes(&st.windows, None, |nodes| {
                resolve_blocking_modal_nodes(nodes, host_id) != host_id
            });
            if blocked {
                return false;
            }
            // Keep at most one v2 window in full screen at a time.
            for w in &mut st.windows {
                if w.host_id != host_id && w.fullscreen {
                    restore_window_from_fullscreen(w);
                    let (bw, bh) = w.body();
                    w.last_sent_resize = (bw, bh);
                    resizes.push((w.host_id, bw, bh, v2_state_flags(w, false)));
                }
            }
            let prev_focused = st.focused;
            let mut target = st.windows.remove(pos);
            if !target.fullscreen {
                target.pre_fullscreen_rect = Some(target.rect);
                target.pre_fullscreen_maximized = target.maximized;
                target.fullscreen = true;
                target.maximized = false;
            }
            target.rect = WinRect {
                x: 0.0,
                y: 0.0,
                w: screen_w.max(MIN_WIN_W),
                h: screen_h.max(MIN_WIN_H),
            };
            let (bw, bh) = target.body();
            target.last_sent_resize = (bw, bh);
            let flags = v2_state_flags(&target, true);
            st.windows.push(target);
            st.focused = Some(host_id);
            st.pending_raise = Some(host_id);
            st.layout_rev = st.layout_rev.wrapping_add(1);
            if prev_focused != Some(host_id) {
                focus_change = Some((prev_focused, host_id));
            }
            resizes.push((host_id, bw, bh, flags));
        } else {
            if !st.windows[pos].fullscreen {
                return false;
            }
            let is_focused = st.focused == Some(host_id);
            let w = &mut st.windows[pos];
            restore_window_from_fullscreen(w);
            let (bw, bh) = w.body();
            w.last_sent_resize = (bw, bh);
            resizes.push((host_id, bw, bh, v2_state_flags(w, is_focused)));
            st.layout_rev = st.layout_rev.wrapping_add(1);
        }
    }
    if let Some((prev_foc, new_foc)) = focus_change {
        if let Some(old_id) = prev_foc
            && old_id != new_foc
        {
            let _ = push_v2_event_by_host_id(old_id, FOCUS, 0, 0, 0);
        }
        let _ = focus_v2_window(new_foc);
    }
    resizes.for_each(|(hid, bw, bh, flags)| {
        let _ = push_v2_event_by_host_id(hid, RESIZE, bw, bh, flags);
    });
    true
}

/// A person closes this window. The last ordinary window of a program closes the program, and CranOS
/// keeps its memory. All other windows get a request to close.
pub fn close_v2_window(host_id: HostWindowId) {
    match closes_program(host_id) {
        Some(id) => close_and_show_next(id.surface, close),
        None => request_v2_window_close(host_id),
    }
}

/// The guest that closes together with this window. CranOS can keep its memory now.
pub fn closes_program(host_id: HostWindowId) -> Option<Binding> {
    let id = {
        let st = V2_HOST_WINDOWS.lock();
        let own = st.windows.iter().find(|w| w.host_id == host_id)?.binding;
        with_v2_focus_nodes(&st.windows, None, |nodes| is_last_window_nodes(nodes, host_id))
            .then_some(own)?
    };
    crate::home_mark::can_keep(id.surface).then_some(id)
}

/// CranOS can keep the memory of the program with this window now.
pub fn can_keep_program(host_id: HostWindowId) -> bool {
    let id = V2_HOST_WINDOWS.lock().windows.iter().find(|w| w.host_id == host_id).map(|w| w.binding);
    id.is_some_and(|id| crate::home_mark::can_keep(id.surface))
}

/// Sends a graceful `POLL_V2(CLOSE_REQUEST)` targeting only `host_id` (never sibling windows).
pub fn request_v2_window_close(host_id: HostWindowId) {
    let _ = push_v2_event_by_host_id(host_id, CLOSE_REQUEST, 0, 0, 0);
}

/// False for a window with a fixed size.
pub fn can_zoom(host_id: HostWindowId) -> bool {
    V2_HOST_WINDOWS.lock().windows.iter().any(|w| w.host_id == host_id && w.resizable)
}

/// Toggles maximized state of a single v2 window and sends targeted `POLL_V2(RESIZE)`.
pub fn toggle_v2_window_maximize(host_id: HostWindowId, work_w: f32, work_h: f32) {
    let resize_req = {
        let mut st = V2_HOST_WINDOWS.lock();
        // A program may ask for this while another window has the focus.
        let is_focused = st.focused == Some(host_id);
        let res = {
            let Some(w) = st.windows.iter_mut().find(|w| w.host_id == host_id) else {
                return;
            };
            if w.fullscreen {
                restore_window_from_fullscreen(w);
            }
            if w.maximized {
                w.maximized = false;
                if let Some(prev) = w.saved_rect.take() {
                    w.rect = prev;
                    w.grow_to_least();
                }
            } else if !w.resizable {
                return;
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
            let (bw, bh) = w.body();
            w.last_sent_resize = (bw, bh);
            (bw, bh, v2_state_flags(w, is_focused))
        };
        st.layout_rev = st.layout_rev.wrapping_add(1);
        res
    };
    let _ = push_v2_event_by_host_id(host_id, RESIZE, resize_req.0, resize_req.1, resize_req.2);
}

/// Dismisses any grabbing v2 popups (children first) and immediately clears their grab state
/// so the subsequent click reaches underlying windows cleanly.
pub fn dismiss_grabbing_v2_popups(except_host_id: Option<HostWindowId>) -> bool {
    let to_dismiss = {
        let mut st = V2_HOST_WINDOWS.lock();
        let mut ids: SmallCopyBatch<HostWindowId, 16> = SmallCopyBatch::new();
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
    to_dismiss.for_each(|hid| {
        let _ = push_v2_event_by_host_id(hid, CLOSE_REQUEST, 0, 0, 0);
    });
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

/// The point in the picture of a program for a point in its window. The panel in the headset shows only
/// the picture, without the title bar, and stretches it over the whole window.
fn map_v2_targeted_coords(host_id: HostWindowId, local_x: i32, local_y: i32) -> Option<(u32, u32)> {
    let st = V2_HOST_WINDOWS.lock();
    // A headset can still point at a window that went to the dock.
    let w = st.windows.iter().find(|w| w.host_id == host_id && !w.minimized)?;
    let (vw, vh) = (w.rect.w.max(1.0), w.rect.h.max(1.0));
    let fw = w.frame_geom_w.max(1);
    let fh = w.frame_geom_h.max(1);
    let x = ((local_x.max(0) as f32 * fw as f32 / vw) as u32).min(fw.saturating_sub(1));
    let y = ((local_y.max(0) as f32 * fh as f32 / vh) as u32).min(fh.saturating_sub(1));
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
    let (has_grab, target_is_grab, hidden, blocking_modal) = {
        let st = V2_HOST_WINDOWS.lock();
        let any = st
            .windows
            .iter()
            .any(|w| matches!(w.kind, WindowKind::Popup) && w.grab_input);
        let inside = st.windows.iter().any(|w| {
            w.host_id == host_id && matches!(w.kind, WindowKind::Popup) && w.grab_input
        });
        let eff = with_v2_focus_nodes(&st.windows, None, |nodes| {
            resolve_blocking_modal_nodes(nodes, host_id)
        });
        let modal = (eff != host_id).then_some(eff);
        let hidden = st
            .windows
            .iter()
            .any(|w| w.host_id == host_id && w.minimized);
        (any, inside, hidden, modal)
    };
    match decide_targeted_window_button(
        &mut GRAB_DISMISS_GATE_VR_TARGETED.lock(),
        host_id,
        button.min(15),
        pressed,
        has_grab,
        target_is_grab,
        hidden,
        blocking_modal,
    ) {
        TargetedButtonAction::DismissGrabbingPopups => {
            let _ = dismiss_grabbing_v2_popups(Some(host_id));
            false
        }
        TargetedButtonAction::ConsumeRelease | TargetedButtonAction::Ignore => false,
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
    if scroll_delta == 0 || map_v2_targeted_coords(host_id, 0, 0).is_none() {
        return;
    }
    let code = if scroll_delta > 0 { 4 } else { 5 };
    let count = u32::from(scroll_delta.unsigned_abs()).clamp(1, 32);
    let _ = push_v2_event_by_host_id(host_id, WHEEL, code, count, 0);
}

/// Updates v2 shell focus to `next` (or blurs previous v2 focus when `next` is `None`),
/// always redirecting through any active blocking modal chain. A window in the dock never takes
/// the focus. [`activate_v2_dock_task`] brings it back first.
pub fn set_v2_focus(next: Option<HostWindowId>) {
    let (prev, effective_next) = {
        let mut st = V2_HOST_WINDOWS.lock();
        let resolved = next.and_then(|hid| {
            if !st.windows.iter().any(|w| w.host_id == hid) {
                return None;
            }
            Some(with_v2_focus_nodes(&st.windows, None, |nodes| {
                resolve_blocking_modal_nodes(nodes, hid)
            }))
        });
        if st.windows.iter().any(|w| resolved == Some(w.host_id) && w.minimized) {
            return;
        }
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
        let touched_fs = st.windows.iter().any(|w| {
            w.fullscreen && (Some(w.host_id) == old || Some(w.host_id) == st.focused)
        });
        if touched_fs {
            st.layout_rev = st.layout_rev.wrapping_add(1);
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

/// Sends the release of a key to a specific v2 [`HostWindowId`]. The number is from [`GuestKey::id`].
pub fn release_v2_key(host_id: HostWindowId, key: u32) -> bool {
    v2_key(host_id, false, |keys| keys.release(key))
}

/// Routes the press of a key directly to v2 window `host_id`.
pub fn press_v2_key(host_id: HostWindowId, key: &GuestKey) -> bool {
    v2_key(host_id, true, |keys| keys.press(key))
}

fn v2_key(host_id: HostWindowId, pressed: bool, change: impl FnOnce(&mut GuestKeyboard) -> Vec<Event>) -> bool {
    let mut slot = windows();
    let Some(w) = slot.items.iter_mut().find(|w| w.v2.by_host_id(host_id).is_some()) else {
        return false;
    };
    if pressed {
        w.note_person(Some(host_id));
    }
    let events = change(&mut w.v2_keys);
    let wake = !events.is_empty();
    w.push_v2_keys(host_id, events);
    drop(slot);
    if wake {
        wake_guests();
    }
    true
}

/// Tells the guest about a change of Shift, Ctrl or Alt, see [`GuestKeyboard::hold`]. During a `drag` the
/// guest in front gets each change.
pub fn change_modifiers(drag: bool) {
    let held = crate::input::held_modifiers();
    let focused = V2_HOST_WINDOWS.lock().focused;
    if let Some(host_id) = focused {
        v2_key(host_id, false, |keys| keys.hold(held, drag));
    }
    let mut wake = false;
    for w in &mut windows().items {
        wake |= w.hold_modifiers(drag && w.focused && focused.is_none());
    }
    if wake {
        wake_guests();
    }
}

/// Routes a pointer event from Cranpose directly to v2 window `host_id`.
pub fn pointer_v2(host_id: HostWindowId, kind: PointerEventKind, pos: Point, scroll: Point) {
    let mut modal_redirect: Option<HostWindowId> = None;
    let dims = {
        let mut st = V2_HOST_WINDOWS.lock();
        if matches!(kind, PointerEventKind::Down | PointerEventKind::ButtonDown(_)) {
            let eff = with_v2_focus_nodes(&st.windows, None, |nodes| {
                resolve_blocking_modal_nodes(nodes, host_id)
            });
            if eff != host_id {
                modal_redirect = Some(eff);
                st.pending_raise = Some(eff);
            }
        }
        st.windows
            .iter()
            .find(|w| w.host_id == host_id)
            .map(|w| {
                let chrome = w.bar();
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
    let needs_modifiers = kind == PointerEventKind::Scroll || matches!(button, Some((_, 1)));
    if needs_modifiers && V2_HOST_WINDOWS.lock().focused == Some(host_id) {
        v2_key(host_id, false, |keys| keys.hold(crate::input::held_modifiers(), true));
    }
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
                slot.items[pos].v2_keys.blur();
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
            let next = with_v2_focus_nodes(&st.windows, None, |nodes| {
                resolve_v2_focus_after_sync_nodes(nodes, saved, &[], &[])
                    .or_else(|| topmost_v2_window_nodes(nodes))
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
    // Zero-allocation fast exit on desktop frames when no Wire ABI v2 windows or pending
    // v2 state/raise transitions exist anywhere.
    let any_session_v2 = windows()
        .items
        .iter()
        .any(|w| !w.v2.windows().is_empty() || !w.pending_v2_state.is_empty());
    if !any_session_v2 {
        let st = V2_HOST_WINDOWS.lock();
        if st.windows.is_empty()
            && st.away.is_empty()
            && st.pending_raise.is_none()
            && st.synced_layout_rev == st.layout_rev
        {
            return false;
        }
    }

    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let mut scratch = V2_SYNC_SCRATCH.lock().take();
    v2_windows_snapshot_into(&mut scratch.snaps, &mut scratch.ids);
    scratch.closed.clear();
    {
        let slot = windows();
        scratch
            .closed
            .extend(slot.items.iter().filter(|w| w.leaves).map(|w| w.channel.id));
    }
    // Resolve installed app labels before locking `V2_HOST_WINDOWS` to preserve lock ordering.
    for (i, sn) in scratch.snaps.iter().enumerate() {
        if let Some(lbl_slot) = scratch.snap_labels.get_mut(i) {
            resolve_v2_window_app_label_into(sn.binding, sn.launch_id, &sn.app_id, lbl_slot);
        } else {
            let mut lbl = String::with_capacity(24);
            resolve_v2_window_app_label_into(sn.binding, sn.launch_id, &sn.app_id, &mut lbl);
            scratch.snap_labels.push(lbl);
        }
    }
    scratch.snap_labels.truncate(scratch.snaps.len());
    let work_w = s.desktop.screen_w.max(640.0);
    let work_h = s.desktop.workspace_h().max(400.0);

    let work_rect = LogicalRect {
        x: 0,
        y: 0,
        w: work_w as u32,
        h: work_h as u32,
    };

    let mut changed = false;
    let mut newly_focused: Option<HostWindowId> = None;
    let mut focus_cleared = false;
    scratch.frames_to_build.clear();
    scratch.newly_mapped.clear();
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
        fill_v2_focus_nodes_into(&st.windows, None, &mut scratch.focus_nodes);
        capture_focused_owner_chain_nodes_into(
            &scratch.focus_nodes,
            focused_before,
            &mut scratch.owner_chain,
        );

        let old_len = st.windows.len();
        let V2HostWindowsState { windows, away, .. } = &mut *st;
        let is_shown = |hw: &V2HostWindow| scratch.snaps.iter().any(|sn| sn.host_id == hw.host_id);
        let back = put_windows_away(windows, away, is_shown, |hw| scratch.closed.contains(&hw.binding));
        if st.windows.len() != old_len || back != 0 {
            changed = true;
        }

        for hw in st.windows.iter_mut().rev().take(back).rev() {
            hw.window_state = None;
            scratch.newly_mapped.push(hw.host_id);
        }
        for (sn, app_label) in scratch.snaps.iter().zip(scratch.snap_labels.iter()) {
            let is_overlay = matches!(sn.kind, WindowKind::Popup | WindowKind::Tooltip);
            let existing = st.windows.iter().position(|w| w.host_id == sn.host_id);
            let parent = sn
                .parent_host_id
                .and_then(|pid| st.windows.iter().find(|w| w.host_id == pid));
            let parent_rect = parent.map(|w| w.rect);
            let parent_picture = parent.map(V2HostWindow::picture_pos);
            let minimized = parent.is_some_and(|w| w.minimized);

            if let Some(idx) = existing {
                let hw = &mut st.windows[idx];
                if hw.title != sn.title
                    || hw.app_id != sn.app_id
                    || hw.app_label != *app_label
                    || hw.has_frame != sn.has_frame
                    || hw.kind != sn.kind
                    || hw.parent_host_id != sn.parent_host_id
                    || hw.modal_scope != sn.modal_scope
                {
                    assign_str_reuse(&mut hw.title, &sn.title);
                    assign_str_reuse(&mut hw.app_id, &sn.app_id);
                    assign_str_reuse(&mut hw.app_label, app_label);
                    hw.refresh_display_title();
                    hw.has_frame = sn.has_frame;
                    hw.kind = sn.kind;
                    hw.parent_host_id = sn.parent_host_id;
                    hw.modal_scope = sn.modal_scope;
                    changed = true;
                }
                hw.resizable = sn.resizable;
                hw.set_min_size(sn.min_size, work_w, work_h);
                let grew = hw.grow_to_least();
                hw.grab_input = sn.grab_input;
                if is_overlay
                    && let (Some((px, py)), Some(anc)) = (parent_picture, sn.anchor)
                {
                    let clamped = LogicalRect {
                        x: px as i32 + anc.x,
                        y: py as i32 + anc.y,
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
                if grew {
                    st.layout_rev = st.layout_rev.wrapping_add(1);
                    changed = true;
                }
            } else {
                let step = (st.windows.len() % 6) as f32;
                let (fw, fh) = sn.front.as_ref().map_or(USUAL_SIZE, |f| (f.geom_w, f.geom_h));
                if let Some(Placeholder { size, since_ns }) = sn.placeholder {
                    let ms = cpu::now_nanos().saturating_sub(since_ns) / 1_000_000;
                    crate::kprintln!(
                        "[window] {app_label}: the first picture had {}x{}, after {ms} ms it has {fw}x{fh}",
                        size.0, size.1,
                    );
                }
                let mut hw = V2HostWindow {
                    host_id: sn.host_id,
                    binding: sn.binding,
                    local_win_id: sn.local_win_id,
                    parent_host_id: sn.parent_host_id,
                    launch_id: sn.launch_id,
                    kind: sn.kind,
                    modal_scope: sn.modal_scope,
                    has_frame: sn.has_frame,
                    resizable: sn.resizable,
                    min_size: (0, 0),
                    grab_input: sn.grab_input,
                    app_label: app_label.clone(),
                    title: sn.title.clone(),
                    app_id: sn.app_id.clone(),
                    cached_display_title: String::new(),
                    cached_display_title_arc: Arc::from(""),
                    cached_title_src: String::new(),
                    cached_app_id_src: String::new(),
                    cached_local_win_id: 0,
                    rect: WinRect { x: 64.0 + step * 38.0, y: 20.0 + step * 30.0, w: 0.0, h: 0.0 },
                    saved_rect: None,
                    maximized: false,
                    fullscreen: false,
                    pre_fullscreen_rect: None,
                    pre_fullscreen_maximized: false,
                    minimized,
                    bitmap: None,
                    bitmap_seq: 0,
                    scene_seq: 0,
                    frame_geom_w: fw,
                    frame_geom_h: fh,
                    last_sent_resize: (0, 0),
                    told_place: None,
                    window_state: None,
                };
                hw.set_min_size(sn.min_size, work_w, work_h);
                if is_overlay
                    && let (Some((px, py)), Some(anc)) = (parent_picture, sn.anchor)
                {
                    let clamped = LogicalRect {
                        x: px as i32 + anc.x,
                        y: py as i32 + anc.y,
                        w: fw.max(anc.w).max(1),
                        h: fh.max(anc.h).max(1),
                    }
                    .clamp_to_work_area(work_rect);
                    hw.rect = WinRect {
                        x: clamped.x as f32,
                        y: clamped.y as f32,
                        w: clamped.w as f32,
                        h: clamped.h as f32,
                    };
                } else {
                    hw.place(parent_rect, (fw, fh), work_w, work_h);
                }
                hw.refresh_display_title();
                st.windows.push(hw);
                st.layout_rev = st.layout_rev.wrapping_add(1);
                if !sn.is_behind {
                    scratch.newly_mapped.push(sn.host_id);
                }
                changed = true;
            }

            if let Some(frame) = sn.front.as_ref()
                && let Some(hw) = st.windows.iter().find(|w| w.host_id == sn.host_id)
                && !hw.minimized
                && let again = hw.window_state.is_some_and(|state| ui.wants_picture(state))
                && (again || frame.commit_seq > hw.bitmap_seq)
                && let Some(cropped) = frame.crop_visible_geometry()
            {
                let same_size = hw.bitmap.is_some()
                    && hw.frame_geom_w == frame.geom_w
                    && hw.frame_geom_h == frame.geom_h;
                let can_fb = allow_fast_blit
                    && !again
                    && !changed
                    && rec_binding != Some(sn.binding)
                    && same_size
                    && st.focused == Some(sn.host_id)
                    && !is_overlay
                    && !s.desktop.has_popover()
                    && !s.desktop.has_banner();
                scratch.frames_to_build.push(FrameToBuild {
                    host_id: sn.host_id,
                    commit_seq: frame.commit_seq,
                    geom_w: frame.geom_w,
                    geom_h: frame.geom_h,
                    picture: cropped,
                    bar: hw.bar() as u32,
                    can_fb,
                    // A person can have changed the size of the window since an older picture.
                    chosen: frame.commit_seq > hw.bitmap_seq
                        && sn.chosen_size == Some((frame.geom_w, frame.geom_h)),
                });
            }
        }

        fill_v2_focus_nodes_into(&st.windows, rec_binding, &mut scratch.focus_nodes);
        let next_focused = resolve_v2_focus_after_sync_nodes(
            &scratch.focus_nodes,
            focused_before,
            &scratch.owner_chain,
            &scratch.newly_mapped,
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

    changed |= apply_v2_state_requests(s);
    if let Some((_, ws)) = take_v2_pending_raise() {
        let _ = ui.raise_window_by_state(ws);
        changed = true;
    }

    for FrameToBuild {
        host_id: hid,
        commit_seq: seq,
        geom_w: gw,
        geom_h: gh,
        picture,
        bar,
        can_fb,
        chosen,
    } in scratch.frames_to_build.drain(..)
    {
        if can_fb
            && let Some(ws) = v2_window_state(hid)
            && ui.fast_blit_window_body_by_state(
                ws,
                bar,
                picture.width,
                picture.height,
                &picture.pixels,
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
        if let Ok(img) = ImageBitmap::from_rgba8(picture.width, picture.height, picture.pixels) {
            if let Some(state) = v2_window_state(hid) {
                ui.use_scene(state);
            }
            let mut answer = None;
            let mut st = V2_HOST_WINDOWS.lock();
            let activated = if st.focused == Some(hid) { STATE_ACTIVATED } else { 0 };
            let rect_of = |id| st.windows.iter().find(|w| w.host_id == id).map(|w| w.rect);
            let owner = st
                .windows
                .iter()
                .find(|w| w.host_id == hid)
                .and_then(|w| w.parent_host_id)
                .and_then(rect_of);
            if let Some(hw) = st.windows.iter_mut().find(|w| w.host_id == hid) {
                let first = hw.bitmap.is_none();
                hw.bitmap = Some(img);
                (hw.bitmap_seq, hw.scene_seq) = (seq, seq);
                hw.frame_geom_w = gw;
                hw.frame_geom_h = gh;
                if (first || chosen) && !hw.maximized && !hw.fullscreen {
                    let before = (hw.rect.w, hw.rect.h);
                    if first && !hw.is_overlay() {
                        hw.place(owner, (gw, gh), work_w, work_h);
                    } else {
                        hw.fit((gw, gh), work_w, work_h);
                    }
                    if !hw.is_overlay() {
                        // The window can be smaller or larger than the program wants.
                        hw.last_sent_resize = hw.body();
                        answer = Some(hw.last_sent_resize).filter(|&body| body != (gw, gh) && !is_placeholder((gw, gh)));
                    }
                    if first || before != (hw.rect.w, hw.rect.h) {
                        st.layout_rev = st.layout_rev.wrapping_add(1);
                    }
                }
                changed = true;
            }
            drop(st);
            if let Some((w, h)) = answer {
                let _ = push_v2_event_by_host_id(hid, RESIZE, w, h, activated);
            }
        }
    }
    V2_SYNC_SCRATCH.lock().put(scratch);
    tell_v2_places((work_w as u32, work_h as u32));

    changed
}

/// Tells each program the new places of its windows. A program without them opens a menu of a large
/// window at a wrong place. Windows places its menus itself and ignores this event.
fn tell_v2_places(work: (u32, u32)) {
    let mut moved: SmallCopyBatch<(HostWindowId, (u32, u32, u64)), 16> = SmallCopyBatch::new();
    for w in &mut V2_HOST_WINDOWS.lock().windows {
        let (x, y) = w.picture_pos();
        let place = Some(((x as i32, y as i32), work));
        if w.told_place != place && !w.is_overlay() {
            w.told_place = place;
            moved.push((w.host_id, place_event((x as i32, y as i32), work)));
        }
    }
    moved.for_each(|(host_id, (a, b, work))| {
        let _ = push_v2_event_by_host_id(host_id, PLACE, a, b, work);
    });
}

struct V2FrameSnapshot {
    host_id: HostWindowId,
    is_overlay: bool,
    is_dock_eligible: bool,
    resizable: bool,
    maximized: bool,
    fullscreen: bool,
    has_bar: bool,
    pos_x: f32,
    pos_y: f32,
    rect_w: f32,
    rect_h: f32,
    least_w: f32,
    least_h: f32,
    display_title: Arc<str>,
    bitmap: Option<ImageBitmap>,
}

static V2_VISIBLE_SCRATCH: SpinMutex<Vec<V2FrameSnapshot>> = SpinMutex::new(Vec::new());

/// Renders every mapped Wire ABI v2 guest window as an independent CranOS floating/CSD/popup window.
#[allow(non_snake_case)]
#[composable(no_skip)]
pub fn V2Windows(revision: u64, shared: Rc<RefCell<UiShared>>) {
    let _ = revision;
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let (mut wins, focused_id, layout_rev) = {
        let st = V2_HOST_WINDOWS.lock();
        if st.windows.iter().all(|w| w.is_hidden(rec_binding)) {
            return;
        }
        let mut wins = core::mem::take(&mut *V2_VISIBLE_SCRATCH.lock());
        wins.clear();
        wins.reserve(st.windows.len());
        for w in &st.windows {
            if !w.is_hidden(rec_binding) {
                let (pos_x, pos_y) = w.screen_pos();
                let (least_w, least_h) = w.least();
                let display_title = if !w.cached_display_title_arc.is_empty() {
                    Arc::clone(&w.cached_display_title_arc)
                } else if !w.cached_display_title.is_empty() {
                    Arc::from(w.cached_display_title.as_str())
                } else {
                    let mut dt = String::new();
                    resolve_v2_display_title_into(&w.title, &w.app_id, w.local_win_id, &mut dt);
                    Arc::from(dt.as_str())
                };
                wins.push(V2FrameSnapshot {
                    host_id: w.host_id,
                    is_overlay: w.is_overlay(),
                    is_dock_eligible: is_dock_eligible_node(&w.focus_node(None)),
                    resizable: w.resizable,
                    maximized: w.maximized,
                    fullscreen: w.fullscreen,
                    has_bar: w.bar() > 0.0,
                    pos_x,
                    pos_y,
                    rect_w: w.rect.w,
                    rect_h: w.rect.h,
                    least_w,
                    least_h,
                    display_title,
                    bitmap: w.bitmap.clone(),
                });
            }
        }
        (wins, st.focused, st.layout_rev)
    };
    for win in wins.drain(..) {
        let hid = win.host_id;
        let is_foc = focused_id == Some(hid);
        let sh = Rc::clone(&shared);
        key(hid.0, move || {
            V2GuestWindowFrame(win, is_foc, layout_rev, sh);
        });
    }
    if wins.capacity() <= 64 {
        let mut scratch = V2_VISIBLE_SCRATCH.lock();
        if scratch.capacity() < wins.capacity() {
            *scratch = wins;
        }
    }
}

#[allow(non_snake_case)]
#[composable(no_skip)]
fn V2GuestWindowFrame(
    win: V2FrameSnapshot,
    focused: bool,
    layout_rev: u64,
    shared: Rc<RefCell<UiShared>>,
) {
    let hid = win.host_id;
    let is_overlay = win.is_overlay;
    let win_state = rememberWindowStateAt(win.pos_x, win.pos_y, win.rect_w, win.rect_h);
    bind_v2_window_state(hid, win_state);
    let applied_rev = cranpose::rememberMutableStateOf(|| layout_rev);
    if applied_rev.get_non_reactive() != layout_rev {
        applied_rev.set(layout_rev);
        win_state.set_position(Some(Point::new(win.pos_x, win.pos_y)));
        win_state.set_size(Size::new(win.rect_w, win.rect_h));
    }

    let maximized = win.maximized;
    let fullscreen = win.fullscreen;
    let can_resize = !is_overlay && win.resizable && !maximized && !fullscreen;
    let least = (win.least_w, win.least_h);
    let sh_res = Rc::clone(&shared);
    let setup = WindowSetup::new(move |config| {
        let sh_res = Rc::clone(&sh_res);
        let config = config
            // The shadow that a program draws around its menu is outside of the picture.
            .with_shadow(!maximized && !fullscreen)
            .with_resizable(can_resize)
            .with_min_size(least.0, least.1)
            .on_moved(move |sx, sy| {
                sync_v2_window_moved(hid, sx, sy);
            })
            .on_resized(move |w, h| {
                if sync_v2_window_resized(hid, w, h) {
                    sh_res.borrow_mut().notify();
                }
            })
            .on_close_requested(move || {
                close_v2_window(hid);
            });
        if is_overlay {
            // A menu can have clear corners.
            config.with_transparent(true).with_level(WindowLevel::AlwaysOnTop)
        } else {
            config
        }
    });

    let need_bar = !is_overlay && !fullscreen && win.has_bar;
    let bar = need_bar.then(|| {
        let sh_max = Rc::clone(&shared);
        let zoom = Action::new(move || {
            let (w, h) = {
                let s = sh_max.borrow();
                (s.desktop.workspace_w(), s.desktop.workspace_h())
            };
            toggle_v2_window_maximize(hid, w, h);
            sh_max.borrow_mut().notify();
        });
        let active = shared.borrow().desktop.shows_active(win_state, focused);
        let sh_min = Rc::clone(&shared);
        let minimize = win.is_dock_eligible.then(|| {
            Action::new(move || {
                minimize_v2_windows(Some(hid));
                sh_min.borrow_mut().notify();
            })
        });
        let mut drag = Modifier::empty();
        if !maximized {
            drag = drag.window_drag_area(|| {}, || {});
        }
        let zoom_opt = win.resizable.then(|| zoom.clone());
        let sh_close = Rc::clone(&shared);
        Bar {
            title: String::from(win.display_title.as_ref()),
            detail: String::new(),
            active,
            maximized,
            actions: LightActions {
                close: Some(Action::new(move || {
                    close_v2_window(hid);
                    sh_close.borrow_mut().notify();
                })),
                minimize,
                zoom: zoom_opt,
            },
            drag: on_double_press(drag, hid.0, Rc::new(move || zoom.run())),
            inset: 80.0,
        }
    });
    let bitmap = win.bitmap;
    let body = Action::new(move || {
        if is_overlay || fullscreen {
            GuestPicture(hid, bitmap.clone());
            return;
        }
        let bitmap = bitmap.clone();
        FramedBody(
            TITLE_BAR_H,
            bar.clone(),
            palette().content,
            Modifier::empty(),
            || {},
            move || GuestPicture(hid, bitmap.clone()),
        );
        if can_resize {
            ResizeEdges(win_state);
        }
    });
    WindowSurface(String::from(win.display_title.as_ref()), win_state, setup, body);
}

/// The place of a guest picture in a window of `size` points. A picture with the pixels of the screen
/// lies on them. A program that knows no scale gives a smaller picture, which the desktop enlarges.
fn picture_place(size: Size, pixels: (u32, u32)) -> (Rect, ImageSampling) {
    let scale = crate::fb::scale_120() as f32 / 120.0;
    let fits = |points: f32, pixels: u32| libm::fabsf(points * scale - pixels as f32) < 1.0;
    if fits(size.width, pixels.0) && fits(size.height, pixels.1) {
        let size = Size::new(pixels.0 as f32 / scale, pixels.1 as f32 / scale);
        return (Rect::from_size(size), ImageSampling::Nearest);
    }
    (Rect::from_size(size), ImageSampling::Linear)
}

/// The pictures of a program get more memory on a screen with more pixels.
fn picture_budget(scale_120: u64) -> usize {
    DEFAULT_SESSION_BYTE_BUDGET * (scale_120 * scale_120) as usize / (120 * 120)
}

/// Last frame of a guest window. The pointer input over it goes to the guest.
#[allow(non_snake_case)]
#[composable(no_skip)]
fn GuestPicture(hid: HostWindowId, bitmap: Option<ImageBitmap>) {
    Box(
        Modifier::empty()
            .test_tag("guest:view")
            .fill_max_size()
            .draw_behind(move |scope| {
                if let Some(ref img) = bitmap {
                    let (rect, sampling) = picture_place(scope.size(), (img.width(), img.height()));
                    scope.draw_image_at_sampled(rect, img.clone(), 1.0, None, sampling);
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
}

/// Updates the number of windows, the program in front and the interactive move requests from `wl_headless` /
/// `x11`.
pub fn update_surface_meta(id: Binding, flags: u64, active_windows: u32, front_launch: u32) {
    let mut slot = windows();
    if let Some(w) = slot.find(id) {
        let wins = active_windows.max(1);
        if w.active_windows != wins {
            w.active_windows = wins;
            w.meta_dirty = true;
        }
        if w.front_launch != front_launch {
            w.front_launch = front_launch;
            w.meta_dirty = true;
        }
        if (flags & SURFACE_META_START_MOVE) != 0 {
            w.pending_move_drag = true;
        }
        if (flags & SURFACE_META_LAYOUTS) != 0 {
            w.keys.share();
            w.v2_keys.share();
            if w.focused {
                w.show_layouts(cpu::now_nanos());
            }
        }
        if (flags & SURFACE_META_ASKS) != 0 {
            w.asks = Asks::AllAtOnce { windows: active_windows };
            w.bridge_closes = true;
        }
        w.restores |= (flags & SURFACE_META_RESTORES) != 0;
        w.answered |= (flags & SURFACE_META_ANSWERED) != 0;
        w.bare = (flags & SURFACE_META_BARE) != 0;
        if (flags & SURFACE_META_WOKE) != 0 {
            w.woke_ns = Some(cpu::now_nanos());
        }
        // A guest after a copy has told this before.
        let is_new = !w.pings && (flags & SURFACE_META_PINGS) != 0;
        w.pings |= is_new;
        drop(slot);
        if is_new && (flags & SURFACE_META_WOKE) != 0 {
            QUESTIONS.lock().ask(id, Why::Start);
        }
    }
}

/// The switch "Keep programs after a close" of the container of this guest. A person can change it while
/// the program runs.
pub fn keeps_memory(surface: u64) -> bool {
    let app = windows().items.iter().find(|w| w.channel.id.surface == surface).and_then(|w| w.app);
    let catalog = catalog();
    let entry = app.and_then(|app| catalog.get(app)).or_else(|| crate::zygote_bridge::member(&catalog, surface));
    entry.is_none_or(|entry| entry.keep_memory)
}

/// False for a guest whose own windows come back twice from saved memory.
pub fn comes_back_whole(surface: u64) -> bool {
    let slots = windows();
    let window = slots.items.iter().chain(&slots.hidden).find(|w| w.channel.id.surface == surface);
    window.is_some_and(|w| w.restores || w.asks != Asks::EachWindow)
}

/// Returns `true` and clears any pending `xdg_toplevel.move` drag request of the guest in the
/// common window.
pub fn take_move_drag_request() -> bool {
    let mut slot = windows();
    if let Some(w) = slot.common_mut()
        && w.pending_move_drag
    {
        w.pending_move_drag = false;
        return true;
    }
    false
}

/// The guest of `window`, or the guest in the common window, for the `Container` menu of the
/// menu bar.
pub fn container_info(window: Option<HostWindowId>) -> Option<FocusedContainerInfo> {
    let slot = windows();
    let w = match window {
        Some(host_id) => slot.items.iter().find(|w| w.v2.by_host_id(host_id).is_some()),
        None => slot.shown_guest(),
    }?;
    let cat = catalog();
    let entry = w.app.and_then(|i| cat.get(i));
    Some(FocusedContainerInfo {
        binding: w.channel.id,
        app_index: w.app,
        label: w.label(&cat),
        image: entry.map_or_else(String::new, |e| String::from(e.image())),
        saved: w.saved,
        active_windows: w.active_windows.max(1),
    })
}

impl Window {
    fn label(&self, catalog: &[linux_app::Entry]) -> String {
        if self.channel.id.instance == 0 {
            return String::from("Remote display");
        }
        self.shared_title
            .clone()
            .or_else(|| self.app.and_then(|idx| catalog.get(idx)).map(|e| e.label.clone()))
            .unwrap_or_else(|| {
                let mut s = String::with_capacity(24);
                write_numbered_label_into(&mut s, "Container #", self.channel.id.surface);
                s
            })
    }

    fn pictures_drawn(&self) -> u64 {
        self.channel.frames + self.pictures
    }

    fn has_shown(&self) -> bool {
        self.channel.frames > 0 || self.asked_windows().next().is_some()
    }

    /// The program has a window for the person.
    fn is_open(&self) -> bool {
        match self.asks {
            Asks::Nothing => self.channel.frames > 0,
            Asks::EachWindow => self.asked_windows().next().is_some(),
            Asks::AllAtOnce { windows } => windows > 0,
        }
    }

    fn sight(&self) -> silence::Sight {
        silence::Sight {
            counted: self.asks != Asks::Nothing,
            open: self.is_open() || self.bare || self.v2.windows().iter().any(|window| window.is_open()),
            drew: self.pictures_drawn() > 0,
            back_ns: self.woke_ns.map(|woke| cpu::now_nanos().saturating_sub(woke)),
        }
    }

    /// The windows that take a request. A popup closes with its window.
    fn asked_windows(&self) -> impl Iterator<Item = HostWindowId> + '_ {
        self.v2
            .windows()
            .iter()
            .filter(|w| matches!(w.kind, WindowKind::Normal | WindowKind::Dialog))
            .map(|w| w.host_id)
    }
}

/// A guest with a window or with a place for one.
pub struct Running {
    pub id: Binding,
    pub name: String,
    /// An installed program. Otherwise the output of a build.
    pub app: bool,
    /// See [`ask_to_close`].
    pub asks_windows: bool,
    pub open: bool,
    /// More windows can follow at once. A program from its kept memory shows all its windows again.
    pub adds_windows: bool,
    /// See [`cranos_runtime::session_end::Program::ignores_end`].
    pub ignores_end: bool,
    pub alive_ns: u64,
    /// A number that changes with each new picture.
    pub picture: u64,
}

/// Binding, label, and frame counter of the active fixed-mode (UEFI / Windows) guest, if any.
pub fn fixed_mode_guest() -> Option<(Binding, String, u64)> {
    let slot = windows();
    let cat = catalog();
    slot.items
        .iter()
        .find(|w| w.channel.id.instance != 0 && w.fixed_mode)
        .map(|w| (w.channel.id, w.label(&cat), w.channel.frames))
}

/// Lists the guests that run programs. The Windows guest and a remote desktop are no part of it.
pub fn running() -> Vec<Running> {
    let slot = windows();
    let cat = catalog();
    slot.items
        .iter()
        .filter(|w| w.channel.id.instance != 0 && !w.fixed_mode)
        .map(|w| Running {
            id: w.channel.id,
            name: w.label(&cat),
            app: w.is_app_window(),
            asks_windows: w.asks != Asks::Nothing,
            open: w.is_open(),
            adds_windows: w.adds_windows,
            ignores_end: w.ignores_end,
            alive_ns: w.alive_ns,
            picture: w.pictures_drawn(),
        })
        .collect()
}

/// The windows of a guest or of one of its programs that take a request, the last used one last.
fn windows_of(st: &V2HostWindowsState, id: Binding, launch: Option<u32>) -> impl Iterator<Item = &V2HostWindow> {
    st.windows
        .iter()
        .filter(move |w| w.binding == id && launch.is_none_or(|launch| w.launch_id == launch))
        .filter(|w| matches!(w.kind, WindowKind::Normal | WindowKind::Dialog))
}

/// A number that changes with each new window and each new picture of one program.
pub fn program_picture(id: Binding, launch: u32) -> u64 {
    windows_of(&V2_HOST_WINDOWS.lock(), id, Some(launch)).map(|w| w.host_id.0 + w.bitmap_seq).sum()
}

/// The window with the question of a program: its last dialog, otherwise its last used window.
/// `None`: the program uses the common window.
pub fn front_window(id: Binding, launch: Option<u32>) -> Option<HostWindowId> {
    let st = V2_HOST_WINDOWS.lock();
    windows_of(&st, id, launch).max_by_key(|w| w.kind == WindowKind::Dialog).map(|w| w.host_id)
}

/// The place of a window with its title bar on the screen: left, top, width and height.
pub fn window_place(id: HostWindowId) -> Option<[f32; 4]> {
    let st = V2_HOST_WINDOWS.lock();
    let window = st.windows.iter().find(|w| w.host_id == id)?;
    let (x, y) = window.screen_pos();
    Some([x, y, window.rect.w, window.rect.h])
}

/// Asks each window of a guest to close. The program can show a question and stay.
pub fn ask_to_close(id: Binding) {
    let mut slot = windows();
    let Some(w) = slot.find(id) else { return };
    if let Asks::AllAtOnce { .. } = w.asks {
        w.channel.push(id, CLOSE, 0, 0, cpu::now_nanos());
    }
    let mut ids: SmallCopyBatch<HostWindowId, 32> = SmallCopyBatch::new();
    for host_id in w.asked_windows() {
        ids.push(host_id);
    }
    ids.for_each(|host_id| {
        w.v2.push_event(host_id, CLOSE_REQUEST, 0, 0, SCALE_1X_MILLI, 0);
    });
    drop(slot);
    wake_guests();
}

/// The display program of the guest ends at its next poll. The guest then ends its programs and saves.
/// Returns false for a guest without such a display program.
pub fn end_display(id: Binding) -> bool {
    let mut slot = windows();
    let Some(w) = slot.find(id) else { return false };
    match w.asks {
        Asks::Nothing => return false,
        Asks::EachWindow => w.ending = true,
        Asks::AllAtOnce { .. } => {
            w.channel.push(id, CLOSE, 1, 0, cpu::now_nanos());
        }
    }
    drop(slot);
    wake_guests();
    true
}

/// Lists all currently active running container sessions `(surface_id, label, is_foreground)`.
pub fn active_sessions_info() -> Vec<(u64, String)> {
    let cat = catalog();
    windows().items.iter().map(|w| (w.channel.id.surface, w.label(&cat))).collect()
}

fn windows() -> SpinMutexGuard<'static, Windows> {
    WINDOWS.lock()
}

impl Windows {
    /// `shares`: the new guest accepts other guests beside it. Nobody sees a `hidden` one.
    fn place(&self, shares: bool, hidden: bool) -> Result<(), &'static str> {
        let alone = !hidden && self.items.iter().any(|w| !w.is_app_window() || !shares);
        cranos_runtime::guest_room::window_place(self.items.len() + self.hidden.len(), crate::tools::APP_SLOTS, alone)
    }
}

/// Tells before the start of a guest if its window can open now.
pub fn place_for_guest() -> Result<(), &'static str> {
    windows().place(true, false)
}

impl Window {
    fn is_app_window(&self) -> bool {
        self.app.is_some() || self.shared_title.is_some()
    }

    /// The guest has no open windows of its own, or a person asked for its whole desktop.
    fn uses_common_window(&self, recovery: Option<Binding>) -> bool {
        let without_window = !self.hides_screen && !self.v2.windows().iter().any(|window| window.is_open());
        without_window || recovery == Some(self.channel.id)
    }

    /// Remembers a click or a key of the person. `window` is the host window that got it.
    fn note_person(&mut self, window: Option<HostWindowId>) {
        let launch_id = window.and_then(|w| self.v2.by_host_id(w)).map_or(0, |w| w.launch_id);
        self.person_input = Some(PersonInput { at_ns: cpu::now_nanos(), launch_id });
    }

    fn focus(&mut self, focused: bool, now: u64) {
        if self.focused == focused { return; }
        self.focused = focused;
        if focused {
            self.show_layouts(now);
        } else {
            self.keys.blur();
            self.pressed_buttons = 0;
        }
        let id = self.channel.id;
        if id.instance != 0 {
            self.channel.push(id, FOCUS, focused as u32, 0, now);
        }
    }

    /// Sends the keyboard layouts before the focus and the keys.
    fn show_layouts(&mut self, now: u64) {
        let id = self.channel.id;
        if id.instance != 0
            && let Some((kind, a, b)) = self.keys.focus(&crate::input::layouts())
        {
            self.channel.push(id, kind, a, b, now);
        }
    }

    /// Gives Shift, Ctrl and Alt to the common window, see [`GuestKeyboard::hold`]. Returns true when the
    /// guest gets an event.
    fn hold_modifiers(&mut self, pointer: bool) -> bool {
        let (id, now) = (self.channel.id, cpu::now_nanos());
        let events = self.keys.hold(crate::input::held_modifiers(), pointer);
        for &(kind, a, b) in &events {
            self.channel.push(id, kind, a, b, now);
        }
        !events.is_empty()
    }

    fn push_v2_keys(&mut self, host_id: HostWindowId, events: impl IntoIterator<Item = Event>) {
        for (kind, a, b) in events {
            let _ = self.v2.push_event(host_id, kind, a, b, SCALE_1X_MILLI, 0);
        }
    }
}

impl Windows {
    fn publish_hidden(&self) {
        for (i, hidden) in HIDDEN.iter().enumerate() {
            hidden.store(self.hidden.get(i).map_or(0, |w| w.channel.id.surface), Ordering::Release);
        }
    }

    fn find(&mut self, id: Binding) -> Option<&mut Window> {
        self.items.iter_mut().chain(&mut self.hidden).find(|w| w.channel.id == id)
    }

    /// Gives the keys of the common window to this guest only.
    fn focus_only(&mut self, id: Option<Binding>) {
        let now = cpu::now_nanos();
        for w in &mut self.items {
            w.focus(Some(w.channel.id) == id, now);
        }
    }

    fn blur(&mut self) {
        self.focus_only(None);
    }

    /// Makes this guest the last used one.
    fn use_guest(&mut self, id: Binding) {
        if let Some(at) = self.items.iter().position(|w| w.channel.id == id) {
            let used = self.items.remove(at);
            self.items.push(used);
        }
    }

    /// Shows this guest, also after a close. The common window opens for a guest without windows of
    /// its own.
    fn bring_to_front(&mut self, at: usize) {
        let mut next = self.items.remove(at);
        self.blur();
        next.leaves = false;
        next.opening = true;
        if next.uses_common_window(crate::win_agent_host::recovery_desktop_binding()) {
            self.menu = false;
        }
        self.items.push(next);
    }

    /// Guests for the common window, the last used one at the end. A closed guest is not one of them.
    fn commons(&self) -> impl DoubleEndedIterator<Item = &Window> {
        let recovery = crate::win_agent_host::recovery_desktop_binding();
        self.items.iter().filter(move |w| w.uses_common_window(recovery) && !w.leaves)
    }

    /// The guest that the common window shows. The page with all containers can cover it.
    fn common(&self) -> Option<&Window> {
        self.commons().next_back()
    }

    fn common_mut(&mut self) -> Option<&mut Window> {
        let id = self.common()?.channel.id;
        self.find(id)
    }

    /// The guest that a person sees in the common window.
    fn shown_guest(&self) -> Option<&Window> {
        self.common().filter(|_| !self.menu)
    }
}

/// Shows the guest `to`. A zero target toggles the page with all containers. `from` is the last
/// used guest or the one in the common window. A stale action cannot switch a replacement surface
/// or revive a cancelled instance.
pub fn select(from: u64, to: u64) -> bool {
    let target = {
        let mut slots = windows();
        let surface = |w: Option<&Window>| w.map_or(0, |w| w.channel.id.surface);
        if from != surface(slots.common()) && from != surface(slots.items.last()) {
            return false;
        }
        if slots.items.last().is_none_or(|w| !w.is_app_window()) {
            return false;
        }
        if to == 0 {
            slots.menu = !slots.menu;
            return true;
        }
        slots.items.iter().find(|w| w.channel.id.surface == to).map(|w| w.channel.id)
    };
    target.is_some_and(focus_live_surface)
}

/// Shows the page with all containers in the common window.
pub fn show_containers() {
    let mut slot = windows();
    slot.menu = !slot.items.is_empty();
}

/// The common window has a guest that can give its place to the page with all containers.
pub fn has_common_app() -> bool {
    windows().common().is_some_and(Window::is_app_window)
}

/// Brings an existing live guest surface (e.g. a shared Zygote group host) to the foreground, also
/// one that a person closed.
pub fn focus_surface(target_surface: u64) -> bool {
    let mut slots = windows();
    let Some(i) = slots.items.iter().position(|w| w.channel.id.surface == target_surface) else {
        return false;
    };
    slots.bring_to_front(i);
    true
}

/// Brings a program that runs to the front: its own window, or its window in the picture that the programs of
/// a guest share. `launches` has the numbers of the program in a shared guest, see
/// [`crate::zygote_bridge::launches_of`]. The last one with a window wins. Each control for a running program
/// calls this function.
pub fn show_program(binding: Binding, launches: &[u32]) -> bool {
    if !focus_live_surface(binding) {
        return false;
    }
    for &launch in launches {
        if let Some(window) = front_window(binding, Some(launch)) {
            let _ = activate_v2_dock_task(window);
            continue;
        }
        show_in_guest(binding, launch);
    }
    true
}

/// The guest continues from its memory, and the person opened this launch in it.
pub fn continue_with(binding: Binding, launch: u32) {
    if let Some(w) = windows().find(binding) {
        w.v2.comes_first(launch);
    }
    show_in_guest(binding, launch);
}

/// Asks a guest to bring one of its programs to the front of the picture that they share.
pub fn show_in_guest(binding: Binding, launch: u32) {
    // The process is not known before the program starts. Its first window comes to the front itself.
    let Some(process) = crate::zygote_bridge::process_of(binding, launch) else { return };
    if let Some(w) = windows().find(binding) {
        w.channel.push(binding, SHOW, process, launch, cpu::now_nanos());
    }
    wake_guests();
}

/// Shows the guest of this surface. See [`focus_live_surface`].
pub fn focus_session(surface: u64) -> bool {
    let binding = windows().items.iter().find(|w| w.channel.id.surface == surface).map(|w| w.channel.id);
    binding.is_some_and(focus_live_surface)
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
    if slot.items.is_empty() {
        return Vec::new();
    }
    let cat = slot.items.iter().any(|w| w.channel.id.instance != 0).then(catalog);
    slot.items
        .iter()
        .rev()
        .map(|w| {
            let title = if w.channel.id.instance == 0 {
                String::from("Remote display")
            } else {
                w.app
                    .and_then(|i| cat.as_deref()?.get(i))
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

/// Brings the live surface identified by `binding` to the foreground of the guest viewport. A
/// guest with windows of its own shows one of them, also when all of them are in the dock.
/// Returns `false` if the surface was closed or its binding is stale.
pub fn focus_live_surface(binding: Binding) -> bool {
    let mut slot = windows();
    let Some(i) = slot.items.iter().position(|w| w.channel.id == binding) else {
        return false;
    };
    slot.bring_to_front(i);
    drop(slot);
    if crate::win_agent_host::recovery_desktop_binding() != Some(binding) {
        let window = {
            let st = V2_HOST_WINDOWS.lock();
            with_v2_focus_nodes(&st.windows, None, |nodes| {
                window_of_session_nodes(nodes, binding.surface)
            })
        };
        if let Some(host_id) = window {
            let _ = activate_v2_dock_task(host_id);
        }
    }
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
    hides_screen: bool,
    /// No person asked for it.
    hidden: bool,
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
            hides_screen: false,
            hidden: false,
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
            hides_screen: false,
            hidden: false,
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
            hides_screen: false,
            hidden: false,
        })
    }

    /// Opens a shared guest window for a fixed-mode scanout guest (such as UEFI Bochs VBE)
    /// that cannot resize to match the host viewport and auto-fits `AppId::Guest` 1:1 instead.
    /// With `hides_screen` a person sees only the windows of its programs, and the screen for a repair.
    pub fn fixed_mode_group(instance: u64, title: String, hides_screen: bool) -> Result<Self, &'static str> {
        Self::open(OpenSpec {
            instance,
            origin: None,
            app: None,
            saved: false,
            shared_title: Some(title),
            profile_id: None,
            profile_program: None,
            fixed_mode: true,
            hides_screen,
            hidden: false,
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
            hides_screen: false,
            hidden: false,
        })
    }

    /// Opens a guest that no person asked for. See [`reveal`].
    /// `title`: the name of a shared container. It is no catalog entry.
    pub fn hidden(instance: u64, index: usize, saved: bool, title: Option<String>) -> Result<Self, &'static str> {
        Self::open(OpenSpec {
            instance,
            origin: None,
            app: title.is_none().then_some(index),
            saved,
            shared_title: title,
            profile_id: None,
            profile_program: None,
            fixed_mode: false,
            hides_screen: false,
            hidden: true,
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
            hides_screen,
            hidden,
        } = spec;
        let mut slots = windows();
        slots.place(app.is_some() || shared_title.is_some(), hidden)?;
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
        if !hidden {
            slots.blur();
            slots.menu = false;
        }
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
        // Windows and other systems with an own start have their own layout setting.
        let layouts = if fixed_mode { GuestLayouts::Own } else { GuestLayouts::Us };
        let fixed_fit = if slots.common().is_some() { FixedGuestFit::in_place() } else { FixedGuestFit::new() };
        let window = Window {
            saved,
            app,
            channel: Channel::new(id),
            front: None,
            raw_rgba: None,
            front_seq: 0,
            size: (0, 0),
            viewport: (0, 0),
            viewport_ns: 0,
            opening: true,
            leaves: false,
            origin,
            focused: false,
            keys: GuestKeyboard::new(layouts),
            idle_until: 0,
            active_until: 0,
            seq: 0,
            drawn: 0,
            presented: 0,
            input_ns: None,
            latency_us: 0,
            input_frames: 0,
            max_tick_us: 0,
            gpu_imports: 0,
            cpu_imports: 0,
            venus_imports: 0,
            fast_blits: 0,
            import_us: 0,
            render: None,
            inbox_supported: false,
            live_grants_supported: false,
            active_windows: 1,
            front_launch: 0,
            pending_move_drag: false,
            meta_dirty: false,
            shared_title,
            profile_id,
            profile_program,
            fixed_mode,
            hides_screen,
            fixed_fit,
            pressed_buttons: 0,
            open_inbox: VecDeque::new(),
            kept_open: None,
            links_supported: false,
            notices_supported: false,
            person_input: None,
            v2: WindowSurfaceTableV2::new(picture_budget(crate::fb::scale_120())),
            shown_launches: Vec::new(),
            pending_v2_move: None,
            pending_v2_state: Vec::new(),
            v2_keys: GuestKeyboard::new(layouts),
            alive_ns: cpu::now_nanos(),
            adds_windows: false,
            asks: Asks::Nothing,
            restores: false,
            pings: false,
            answered: false,
            bare: false,
            woke_ns: None,
            ending: false,
            bridge_closes: false,
            ignores_end: false,
            pictures: 0,
        };
        if hidden {
            slots.hidden.push(window);
            slots.publish_hidden();
            return Ok(Self(id, None));
        }
        slots.items.push(window);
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

    /// The guest ended with an error. `programs` ran in it.
    pub fn ended(&mut self, programs: Vec<(String, Option<linux_app::Entry>)>, reason: &str) {
        if let Some(text) = crate::ended_programs::guest_ended(self.0, programs, reason) {
            self.failed(&text);
        }
    }

    pub fn failed(&mut self, result: &str) {
        let first_line = result.lines().next().unwrap_or("Linux stopped");
        let end = first_line
            .char_indices()
            .nth(115)
            .map_or(first_line.len(), |(idx, _)| idx);
        self.1 = Some(String::from(&first_line[..end]));
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut slots = windows();
        slots.hidden.retain(|w| w.channel.id != self.0);
        slots.publish_hidden();
        crate::prepare::look_again();
        let Some(i) = slots.items.iter().position(|w| w.channel.id == self.0) else { return };
        slots.items.remove(i);
        slots.closed = Some(self.1.take().unwrap_or_default());
        drop(slots);
        let _ = purge_v2_binding(self.0);
        crate::clipboard::unregister_container(self.0);
    }
}

/// A person wants a guest that started without one, for the program `entry`. Returns false when it ended before.
pub fn reveal(surface: u64, entry: &linux_app::Entry) -> bool {
    let mut slots = windows();
    let Some(at) = slots.hidden.iter().position(|w| w.channel.id.surface == surface) else { return false };
    let mut window = slots.hidden.remove(at);
    slots.publish_hidden();
    window.alive_ns = cpu::now_nanos();
    let (id, title) = (window.channel.id, window.shared_title.clone());
    slots.items.push(window);
    let last = slots.items.len() - 1;
    slots.bring_to_front(last);
    drop(slots);
    let label = title.unwrap_or_else(|| entry.label.clone());
    crate::clipboard::register_container(id, label, entry.clipboard_policy);
    true
}

/// The number of pictures of a guest without a person, 0 without an open window. `None`: it has ended, or
/// a person has it now.
pub fn hidden_pictures(surface: u64) -> Option<u64> {
    let slots = windows();
    let window = slots.hidden.iter().find(|w| w.channel.id.surface == surface)?;
    Some(if window.is_open() { window.pictures_drawn() } else { 0 })
}

/// Tells the program of a hidden guest to end. Returns false when it takes no such request.
pub fn end_hidden(surface: u64) -> bool {
    let id = windows().hidden.iter().find(|w| w.channel.id.surface == surface).map(|w| w.channel.id);
    id.is_some_and(|id| crate::zygote_bridge::request_shutdown(id) || end_display(id))
}

/// A program that a person started has no picture yet.
pub fn is_starting() -> bool {
    windows().items.iter().any(|w| w.is_app_window() && !w.fixed_mode && !w.leaves && !w.has_shown())
}

/// The last used guest.
pub fn surface() -> u64 {
    windows().items.last().map_or(0, |w| w.channel.id.surface)
}

/// The guest in the common window, also below the page with all containers.
pub fn common_binding() -> Option<Binding> {
    windows().common().map(|w| w.channel.id)
}

pub fn common_surface() -> u64 {
    common_binding().map_or(0, |id| id.surface)
}

/// Binding of the last used guest, if any.
pub fn active_binding() -> Option<Binding> {
    windows().items.last().map(|w| w.channel.id)
}

struct PendingClose {
    id: Binding,
    wait: CloseWait,
    /// The person has started the program again. This is its catalog entry.
    again: Option<usize>,
}

static PENDING_CLOSES: crate::sync::SpinMutex<Vec<PendingClose>> = crate::sync::SpinMutex::new(Vec::new());

/// The programs that have to show that they still answer.
static QUESTIONS: SpinMutex<Questions<Binding>> = SpinMutex::new(Questions::new());

/// The panels about programs that do not answer, with the surfaces of their guests.
pub fn silent_programs() -> Vec<(u64, View)> {
    let silent: Vec<(Binding, Why)> = QUESTIONS.lock().silent().collect();
    silent.into_iter().map(|(id, why)| (id.surface, silence::view(guest_label(id), why))).collect()
}

/// The person has decided about a program that does not answer. Returns the reason of the question and
/// the entry of the program in the catalog.
pub fn decide_silent(surface: u64) -> Option<(Why, Option<usize>)> {
    let (id, app) = windows().items.iter().find(|w| w.channel.id.surface == surface).map(|w| (w.channel.id, w.app))?;
    QUESTIONS.lock().decide(id).map(|why| (why, app))
}

/// Sends the open questions. Closes the programs that have answered.
fn poll_questions(now_ns: u64) {
    let look = |id| match windows().find(id) {
        None => Seen::Gone,
        Some(w) if w.answered => Seen::Answered,
        Some(w) if w.is_open() => Seen::Silent,
        Some(_) => Seen::NoWindow,
    };
    let steps = QUESTIONS.lock().update(now_ns, look);
    for (id, step) in steps {
        match step {
            Next::Ask => ping(id),
            Next::Close => close_and_show_next(id.surface, close_now),
        }
    }
}

/// The display program of this guest asks its programs if they still answer.
fn ping(id: Binding) {
    let mut slot = windows();
    let Some(w) = slot.find(id) else { return };
    w.answered = false;
    let window = w.asked_windows().next();
    if let Asks::AllAtOnce { .. } = w.asks {
        w.channel.push(id, CLOSE, 2, 0, cpu::now_nanos());
    } else if let Some(window) = window {
        w.v2.push_event(window, PING, 0, 0, SCALE_1X_MILLI, 0);
    }
    drop(slot);
    wake_guests();
}

/// Returns true after a person closed the window of this guest.
pub fn is_closing(id: Binding) -> bool {
    QUESTIONS.lock().closes(id)
        || PENDING_CLOSES.lock().iter().any(|close| close.id == id) || windows().find(id).is_some_and(|w| w.leaves)
}

/// A person starts a program that still saves its memory after a close. It starts again after its end
/// and continues. After a Quit it starts new, because its kept memory goes first. Returns false when the
/// program is not in this state, and for a temporary session beside the saved home of the program.
pub fn open_after_close(app: usize, temporary: bool, profile_id: Option<&str>) -> bool {
    let has_home = catalog().get(app).is_some_and(linux_app::Entry::has_persistent_home);
    if temporary && has_home {
        return false;
    }
    let want_saved = !temporary && has_home;
    let last = windows()
        .items
        .iter()
        .rev()
        .find(|w| {
            w.app == Some(app)
                && w.saved == want_saved
                && profile_id.is_none_or(|pid| w.profile_id.as_deref().is_none_or(|p| p == pid))
        })
        .map(|w| (w.channel.id, w.leaves, w.is_open()));
    let Some((id, leaves, open)) = last else { return false };
    if !leaves {
        return !open && crate::session_end::start_after_quit(id.surface, app);
    }
    let mut closes = PENDING_CLOSES.lock();
    let Some(close) = closes.iter_mut().find(|close| close.id == id) else { return false };
    close.again = Some(app);
    true
}

/// Returns true when a program of this guest, or this launch in it, had a window. The common picture
/// of an X11 display does not name its launch, so it counts for each of them.
pub fn has_shown(id: Binding, launch: Option<u32>) -> bool {
    windows().find(id).is_some_and(|w| match launch {
        Some(launch) if !w.shown_launches.is_empty() => w.shown_launches.contains(&launch),
        _ => w.channel.frames > 0 || !w.shown_launches.is_empty(),
    })
}

struct PendingCloseScratch {
    steps: Vec<(Binding, Step, String)>,
    starts: Vec<usize>,
}

impl PendingCloseScratch {
    const fn new() -> Self {
        Self {
            steps: Vec::new(),
            starts: Vec::new(),
        }
    }
}

static PENDING_CLOSE_SCRATCH: SpinMutex<PendingCloseScratch> =
    SpinMutex::new(PendingCloseScratch::new());

/// Works on the windows that a person closed. See [`cranos_runtime::close_wait`]. Returns the surfaces
/// of programs without a copy. Such a program needs its window again, because it can show a question.
pub fn poll_pending_closes(now_ns: u64) -> Vec<u64> {
    poll_questions(now_ns);
    let cannot_save = crate::home_mark::poll(now_ns);
    if PENDING_CLOSES.lock().is_empty() {
        return Vec::new();
    }
    let cat = catalog();
    let mut scratch = core::mem::replace(
        &mut *PENDING_CLOSE_SCRATCH.lock(),
        PendingCloseScratch::new(),
    );
    scratch.steps.clear();
    scratch.starts.clear();
    PENDING_CLOSES.lock().retain_mut(|PendingClose { id, wait, again }| {
        let Some(label) = windows().find(*id).map(|w| w.label(&cat)) else {
            scratch.starts.extend(*again);
            return false;
        };
        if cannot_save.contains(&id.surface) {
            wait.cannot_save(now_ns);
        }
        let step = wait.update(now_ns, crate::home_mark::save_order(id.surface));
        if step != Step::Wait {
            scratch.steps.push((*id, step, label));
        }
        step != Step::Quit
    });
    let mut stay = Vec::new();
    for (id, step, label) in scratch.steps.drain(..) {
        crate::kprintln!("[close] {label}: {step:?}");
        match step {
            Step::TellSlow => {
                let mut msg = String::with_capacity(label.len() + 24);
                write_still_saving_notice_into(&mut msg, &label);
                crate::zygote_bridge::set_notice(msg);
            }
            Step::Quit => {
                crate::session_end::quit(id.surface);
                stay.push(id.surface);
            }
            Step::Wait => {}
        }
    }
    for app in scratch.starts.drain(..) {
        let temporary = cat.get(app).is_some_and(crate::system_config::default_temporary);
        let answer = crate::tools::start_guest(Some(app), temporary);
        if let Some(why) = answer.strip_prefix("error:") {
            crate::zygote_bridge::set_notice(why.trim().into());
        }
    }
    if scratch.steps.capacity() <= 32 && scratch.starts.capacity() <= 32 {
        let mut slot = PENDING_CLOSE_SCRATCH.lock();
        if slot.steps.capacity() <= scratch.steps.capacity() {
            *slot = scratch;
        }
    }
    stay
}

/// Closes a guest. CranOS keeps a copy of its memory, so the program comes back where it was. A program
/// without a copy quits. Returns true when the window can go away now. A program has to show first that it
/// still answers, see [`cranos_runtime::silence`].
pub fn close(surface: u64) -> bool {
    let asks = windows()
        .items
        .iter()
        .find(|w| w.channel.id.surface == surface && w.pings && w.is_app_window() && w.has_shown())
        .map(|w| w.channel.id);
    match asks {
        Some(id) if crate::home_mark::can_keep(surface) => {
            if !is_closing(id) {
                QUESTIONS.lock().ask(id, Why::Close);
            }
            false
        }
        _ => close_now(surface),
    }
}

fn close_now(surface: u64) -> bool {
    end_guest(surface, |id| {
        // The next program of a shared container starts in its memory, also without a window.
        let is_empty = !crate::zygote_bridge::is_zygote_host(id)
            && windows().find(id).is_some_and(|w| w.sight().is_empty());
        let mut why = is_empty.then_some("it has no window").or_else(|| crate::home_mark::why_not(surface));
        let save = why.is_none() && crate::home_mark::save(surface, true);
        if !save {
            let why = why.get_or_insert("the order did not reach it");
            crate::kprintln!("[close] {}: CranOS keeps no memory, because {why}", guest_label(id));
        }
        if save {
            let wait = CloseWait::new(crate::cpu::now_nanos(), crate::home_mark::wait_ns());
            let mut closes = PENDING_CLOSES.lock();
            if closes.iter().all(|old| old.id != id) {
                closes.push(PendingClose { id, wait, again: None });
            }
        }
        save
    })
}

/// See [`crate::session_end::quit`]. Returns true when the window can go away now.
pub fn quit(surface: u64) -> bool {
    end_guest(surface, |id| {
        crate::kprintln!("[close] {}: CranOS keeps no memory after Quit", guest_label(id));
        false
    })
}

/// The name of the program or of the container in the log.
pub fn guest_label(id: Binding) -> String {
    windows().find(id).map_or_else(String::new, |w| w.label(&catalog()))
}

/// Quits the programs of these windows in order. The other programs of a shared guest go on.
pub fn quit_programs(hosts: &[HostWindowId]) {
    let mut programs: SmallCopyBatch<(Binding, u32), 16> = SmallCopyBatch::new();
    for window in V2_HOST_WINDOWS.lock().windows.iter().filter(|w| hosts.contains(&w.host_id)) {
        let program = (window.binding, window.launch_id);
        if !small_batch_contains(&programs, &program) {
            programs.push(program);
        }
    }
    let catalog = catalog();
    programs.for_each(|(id, launch)| {
        if windows().find(id).is_none_or(|w| w.fixed_mode) {
            // A program of Windows.
            ask_program_to_close(id, launch);
        } else if crate::zygote_bridge::programs_of(&catalog, id).iter().any(|other| other.0 != launch) {
            crate::session_end::quit_one_of(id, launch);
        } else {
            quit(id.surface);
        }
    });
}

/// Asks the windows of one program to close. The program can show a question and stay.
pub fn ask_program_to_close(id: Binding, launch: u32) {
    let mut own: SmallCopyBatch<HostWindowId, 32> = SmallCopyBatch::new();
    for w in windows_of(&V2_HOST_WINDOWS.lock(), id, Some(launch)) {
        own.push(w.host_id);
    }
    own.for_each(request_v2_window_close);
}

/// `closes`: tries another way than the ordinary end and returns true when it works.
fn end_guest(surface: u64, closes: impl FnOnce(Binding) -> bool) -> bool {
    let target = windows()
        .items
        .iter()
        .find(|w| w.channel.id.surface == surface)
        .map(|w| (w.channel.id, w.is_app_window(), w.has_shown(), w.fixed_mode));
    let Some((id, app, shown, fixed_mode)) = target else { return true };
    if id.instance == 0 {
        crate::remote_window::close_active(true);
    } else if fixed_mode {
        crate::session_end::quit_windows();
        return false;
    } else if !app || !shown && crate::zygote_bridge::cancel_before_ready(id) {
        // A build, or a program without any work yet.
        crate::tools::close_guest(id.instance, app);
    } else if !closes(id) {
        crate::session_end::quit(surface);
        return false;
    }
    true
}

/// Closes a guest with [`close`] or [`quit`]. The common window shows the next one, or it closes at
/// the next [`sync`]. A guest can need seconds for its end, so it leaves the window first. It stays
/// while its program can still show a question.
pub fn close_and_show_next(surface: u64, close: fn(u64) -> bool) {
    if !close(surface) {
        return;
    }
    let mut slot = windows();
    if let Some(at) = slot.items.iter().position(|w| w.channel.id.surface == surface) {
        let mut closed = slot.items.remove(at);
        closed.leaves = true;
        closed.focus(false, cpu::now_nanos());
        slot.items.insert(0, closed);
    }
}

/// Makes the guest of `binding` the last used one. A person asked for the common window that shows
/// it.
pub fn use_guest(binding: Binding) {
    windows().use_guest(binding);
}

/// Closes a live guest surface only if its generation-checked [`Binding`] is still active.
pub fn close_binding(binding: Binding) -> bool {
    windows().find(binding).is_some() && close(binding.surface)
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
    w.alive_ns = now;
    // A program can bring its own display program. The one of the session ends too.
    if w.ending && w.channel.queued() == 0 {
        if w.bridge_closes {
            w.channel.push(id, CLOSE, 1, 0, now);
        } else {
            // It cannot tell how many windows it has. Without a picture it has none.
            w.ignores_end = w.channel.frames == 0;
        }
    }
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
            .chain(&slots.hidden)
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

/// No other window is above the common window, and none is on its way there. The order of the
/// built-in windows does not know the windows of the guests.
fn in_front(ui: &crate::cranpose_host::CranposeHost) -> bool {
    let top = ui.top_normal_window().and_then(|(_, state)| state);
    top.is_some_and(is_dedicated_guest_window) && V2_HOST_WINDOWS.lock().pending_raise.is_none()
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
    wake_guests();
}

/// Sends the press of a key to the guest in front.
pub fn press_guest_key(d: &DesktopState, key: &GuestKey) -> bool {
    focused(d) && guest_key(true, |keys| keys.press(key))
}

/// Sends the release of a key to the guest in front. The number is from [`GuestKey::id`].
pub fn release_guest_key(key: u32) -> bool {
    guest_key(false, |keys| keys.release(key))
}

fn guest_key(pressed: bool, change: impl FnOnce(&mut GuestKeyboard) -> Vec<Event>) -> bool {
    let mut slot = windows();
    if slot.menu {
        return false;
    }
    // CRNW input requires an explicit /remote/input command.
    let Some(w) = slot.common_mut().filter(|w| w.channel.id.instance != 0) else {
        return false;
    };
    if pressed {
        w.note_person(None);
    }
    let (id, now) = (w.channel.id, cpu::now_nanos());
    for (kind, a, b) in change(&mut w.keys) {
        w.channel.push(id, kind, a, b, now);
    }
    drop(slot);
    wake_guests();
    true
}

/// An open guest takes its keys in this way.
pub fn has_guest(layouts: GuestLayouts) -> bool {
    windows().items.iter().any(|w| {
        let shown = w.front.is_some() || !w.v2.windows().is_empty();
        shown && w.channel.id.instance != 0 && w.keys.kind() == layouts
    })
}

fn pointer(id: Binding, kind: PointerEventKind, pos: Point, scroll: Point) {
    let mut slot = windows();
    if slot.menu { return; }
    let Some(w) = slot.common_mut().filter(|w| w.channel.id == id) else {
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
    if kind == PointerEventKind::Scroll || matches!(button, Some((_, 1))) {
        w.hold_modifiers(true);
    }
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
        if pressed != 0 {
            w.note_person(None);
        }
        w.channel.push(id, BUTTON, btn_code, pressed, now);
    }
    drop(slot);
    wake_guests();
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

/// The time for a guest to draw a frame with the size of its window. A guest that does not
/// follow its window, for example an X11 display, gets a window with the size of its frame.
const FOLLOW_NS: u64 = 700_000_000;

fn guest_workspace(
    d: &crate::desktop::DesktopState,
    top_chrome: f32,
) -> cranos_runtime::win_platform::FixedGuestWorkspace {
    let host = d.windows[AppId::Guest.index()];
    cranos_runtime::win_platform::FixedGuestWorkspace {
        cur: cranos_runtime::win_platform::FixedGuestRect {
            x: host.rect.x,
            y: host.rect.y,
            w: host.rect.w,
            h: host.rect.h,
        },
        top_chrome,
        ws_w: d.workspace_w(),
        ws_h: d.workspace_h(),
        min_w: MIN_WIN_W,
        min_h: MIN_WIN_H,
        floating_unmaximized: d.layout == crate::desktop::LayoutMode::Floating
            && !host.maximized
            && d.is_visible(AppId::Guest),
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
    let now = cpu::now_nanos();
    let since_tick = now.saturating_sub(core::mem::replace(&mut slot.last_tick, now));
    let closed = slot.closed.take();
    let has_closed = closed.is_some();
    if let Some(message) = closed.filter(|s| !s.is_empty()) {
        s.desktop.show_toast(message, now);
    }
    let menu = slot.menu;
    let shown = slot.shown_guest().map(|w| w.channel.id);
    let switched = slot.shown != shown;
    slot.shown = shown;
    let mut changed = has_closed || recovery_changed || switched;
    let mut open = false;
    for w in &mut slot.items {
        let is_shown = Some(w.channel.id) == shown;
        if core::mem::take(&mut w.opening) {
            changed = true;
            open |= is_shown;
        }
        if switched && is_shown {
            w.drawn = 0;
        }
    }
    let left = has_closed && slot.items.is_empty();
    let Some(id) = shown else {
        slot.blur();
        drop(slot);
        PENDING_GUEST_RAISE.store(false, Ordering::Relaxed);
        if !menu && (switched || left) {
            s.desktop.close(AppId::Guest);
        }
        let v2_changed = sync_v2_windows(s, hw_fb, ui, show_cursor, allow_fast_blit);
        if changed || v2_changed {
            s.notify();
        }
        return changed || v2_changed;
    };
    if open {
        slot.use_guest(id);
    }
    drop(slot);
    let d = &mut s.desktop;
    if open {
        d.open_or_focus(AppId::Guest);
        PENDING_GUEST_RAISE.store(true, Ordering::Relaxed);
    }
    let keys = focused(d) && (open || in_front(ui));
    let mut slot = windows();
    slot.focus_only(keys.then_some(id));
    if keys {
        slot.use_guest(id);
    }
    let guests = slot.commons().count();
    let now = cpu::now_nanos();
    let mut pending_frame = None;
    let mut can_fast_blit = false;
    let mut prev_size = (0, 0);
    let mut top_chrome_px = TITLE_BAR_H + 1.0;
    if let Some(w) = slot.find(id) {
        w.max_tick_us = w.max_tick_us.max(since_tick / 1000);
        prev_size = w.size;
    }
    if let Some(w) = slot.find(id)
        && d.is_visible(AppId::Guest)
    {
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
        let show_strip = w.active_windows >= 2 || guests >= 2;
        let strip_h = if show_strip { ACTIVE_STRIP_H } else { 0.0 };
        top_chrome_px = TITLE_BAR_H + 1.0 + strip_h;
        let size = (
            rect.w as u32,
            (rect.h - top_chrome_px).max(64.0) as u32,
        );
        if size != w.viewport {
            w.viewport = size;
            w.viewport_ns = now;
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
            && !d.has_banner();
        pending_frame = w.channel.take();
    }
    drop(slot);
    let window = dedicated_guest_window_state();
    let again = window.is_some_and(|state| ui.wants_picture(state));
    if again
        && pending_frame.is_none()
        && let Some(state) = window
    {
        // It also puts the newest picture into the window.
        let _ = capture_live_surface(id, 0);
        ui.use_scene(state);
        changed = true;
    }
    if let Some(frame) = pending_frame {
        if can_fast_blit
            && !again
            && prev_size == (frame.width, frame.height)
            && let Some(ws) = dedicated_guest_window_state()
            && ui.fast_blit_window_body_by_state(
                ws,
                top_chrome_px as u32,
                frame.width,
                frame.height,
                &frame.pixels,
                hw_fb,
                show_cursor,
            )
        {
            {
                let mut slot = windows();
                if let Some(w) = slot.find(id) {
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
        // Move `frame.pixels` directly into `ImageBitmap` (avoiding a redundant ~8 MiB clone):
        // once `w.front = Some(image)` and `w.front_seq == w.seq`, `w.raw_rgba` is unused until
        // a later `fast_blit` leaves `front_seq < seq`.
        let built = ImageBitmap::from_rgba8(frame.width, frame.height, frame.pixels);
        if let Some(state) = window {
            ui.use_scene(state);
        }
        let mut slot = windows();
        if let Some(w) = slot.find(id) {
            if let Ok(image) = built {
                if let Some((x, y)) = w.origin.take() {
                    s.desktop.set_rect(
                        AppId::Guest,
                        x as f32,
                        y as f32,
                        frame.width as f32,
                        frame.height as f32 + top_chrome_px,
                    );
                } else if w.fixed_mode {
                    let fit_ws = guest_workspace(&s.desktop, top_chrome_px);
                    if let Some(fit) = w.fixed_fit.on_frame(frame.width, frame.height, fit_ws) {
                        s.desktop.set_rect(AppId::Guest, fit.x, fit.y, fit.w, fit.h);
                    }
                }
                w.size = (frame.width, frame.height);
                w.raw_rgba = None;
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
    if s.desktop.is_visible(AppId::Guest) {
        let mut slot = windows();
        if let Some(w) = slot.find(id).filter(|w| !w.fixed_mode && w.front.is_some()) {
            let fit_ws = guest_workspace(&s.desktop, top_chrome_px);
            if w.size == w.viewport {
                w.fixed_fit.settled(w.size.0, w.size.1, fit_ws);
            } else if now.saturating_sub(w.viewport_ns) > FOLLOW_NS
                && let Some(fit) = w.fixed_fit.on_frame(w.size.0, w.size.1, fit_ws)
            {
                s.desktop.set_rect(AppId::Guest, fit.x, fit.y, fit.w, fit.h);
                changed = true;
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
    if let Some(w) = windows().common_mut()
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
    let mut out = String::with_capacity(1024);
    let (
        id,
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
        out.push_str(r#"{"active":true,"sessions":["#);
        for (i, item) in slot.items.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_live_session_json(
                &mut out,
                &LiveSessionJsonRow {
                    surface_id: item.channel.id.surface,
                    instance: item.channel.id.instance,
                    saved: item.saved,
                    frames: item.channel.frames,
                    consumed: item.channel.consumed,
                    focused: item.focused,
                },
            );
        }
        let c = &w.channel;
        let timing = c.frame_timing().map(|t| {
            let us = |time: u64| time.saturating_sub(t.queued) / 1000;
            (
                t.event,
                t.frame,
                us(t.delivered),
                t.stages_us,
                us(t.marked),
                us(t.published),
                us(t.presented),
            )
        });
        let render = w.render.map(|(backend, stats)| LiveRenderJson {
            backend: match backend {
                Backend::Hardware => "gpu",
                Backend::Reference => "cpu",
                Backend::Venus => "venus",
                Backend::DirectGpu => "direct",
            },
            clears: stats.clears,
            readbacks: stats.readbacks,
            fences: stats.fences,
            errors: stats.errors,
        });
        (
            c.id,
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
    out.push_str(r#"],"v2_windows":["#);
    {
        let st = V2_HOST_WINDOWS.lock();
        for (i, w) in st.windows.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write_v2_window_json(
                &mut out,
                &V2WindowJsonRow {
                    host_id: w.host_id.0,
                    local_win_id: w.local_win_id,
                    launch_id: w.launch_id,
                    has_frame: w.has_frame,
                    title: &w.title,
                    app_id: &w.app_id,
                    x: w.rect.x,
                    y: w.rect.y,
                    w: w.rect.w,
                    h: w.rect.h,
                    picture_w: w.bitmap.as_ref().map_or(0, |picture| picture.width()),
                    picture_h: w.bitmap.as_ref().map_or(0, |picture| picture.height()),
                    commit_seq: w.bitmap_seq,
                    scene_seq: w.scene_seq,
                    focused: st.focused == Some(w.host_id),
                    minimized: w.minimized,
                    maximized: w.maximized,
                    fullscreen: w.fullscreen,
                },
            );
        }
    }
    let web = crate::net::guest::status(id);
    let timing_view = timing.as_ref().map(|t| LiveTimingJson {
        event: t.0,
        frame: t.1,
        delivered_us: t.2,
        guest_us: &t.3,
        marked_us: t.4,
        published_us: t.5,
        presented_us: t.6,
    });
    write_live_window_status_tail_into(
        &mut out,
        &LiveWindowStatusTailView {
            menu,
            saved,
            instance: id.instance,
            surface_id: id.surface,
            focused,
            width: size.0,
            height: size.1,
            viewport_w: viewport.0,
            viewport_h: viewport.1,
            frames,
            rejected,
            presented,
            pending,
            frame_bytes: size.0.wrapping_mul(size.1).wrapping_mul(4),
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
            web_json: &web,
            input_frames,
            input_to_present_us: latency_us,
            max_tick_us,
            timing: timing_view,
        },
    );
    out
}

/// Detail next to the name of the program in the title bar of the common window.
pub fn subtitle() -> String {
    let slot = windows();
    match slot.shown_guest() {
        None => "Linux applications".into(),
        Some(w) if w.channel.id.instance == 0 => String::new(),
        Some(w) if w.front.is_none() => "Starting Linux".into(),
        Some(w) => {
            let mut out = String::with_capacity(32);
            write_guest_subtitle_into(&mut out, w.saved, w.size.0, w.size.1);
            out
        }
    }
}

#[allow(non_snake_case)]
#[composable(no_skip)]
pub fn GuestView(
    revision: u64,
    scroll: ScrollState,
    shared: Shared,
) {
    let _ = revision;
    let (mut view, from, stale_raw) = {
        let slot = windows();
        let from = slot.common().map_or(0, |w| w.channel.id.surface);
        let shown = slot.shown_guest();
        let view = shown.map(|w| (w.channel.id, w.seq, w.front.clone()));
        let stale_raw = shown
            .filter(|w| w.seq > w.front_seq && w.size.0 > 0 && w.size.1 > 0)
            .and_then(|w| w.raw_rgba.as_ref().map(|r| (w.channel.id, w.seq, w.size, r.clone())));
        (view, from, stale_raw)
    };
    if let Some((id, seq, (fw, fh), raw)) = stale_raw
        && let Ok(image) = ImageBitmap::from_rgba8(fw, fh, raw)
    {
        let mut slot = windows();
        if let Some(w) = slot.find(id).filter(|w| w.seq == seq) {
            w.front = Some(image.clone());
            w.front_seq = seq;
        }
        view = Some((id, seq, Some(image)));
    }
    if let Some((id, seq, Some(image))) = view {
        let (active_wins, show_active_strip, active_sessions) = {
            let mut slot = windows();
            let active_wins = slot.find(id).map_or(1, |w| w.active_windows);
            let common_count = slot.commons().count();
            let show = active_wins >= 2 || common_count >= 2;
            let guests = if show {
                let catalog = catalog();
                let mut g = Vec::with_capacity(common_count);
                for w in slot.commons() {
                    g.push((w.channel.id.surface, w.label(&catalog)));
                }
                Some(Rc::new(g))
            } else {
                None
            };
            (active_wins, show, guests)
        };
        Column(
            Modifier::empty().fill_max_size(),
            ColumnSpec::default(),
            move || {
                // Show an active-only window/session strip ONLY when 2+ windows or sessions are
                // actually running — never list unlaunched installed apps inside container chrome.
                if show_active_strip
                    && let Some(ref sessions_rc) = active_sessions
                {
                    let sessions = Rc::clone(sessions_rc);
                    Row(
                        Modifier::empty()
                            .fill_max_width()
                            .height(ACTIVE_STRIP_H)
                            .background(palette().window)
                            .padding_symmetric(space::S, 0.0),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
                            .vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            for (surface, name) in sessions.iter() {
                                let surface = *surface;
                                let active = surface == from;
                                let mut tag = String::with_capacity(24);
                                write_guest_session_tag_into(&mut tag, surface);
                                ToggleButton(tag, name.clone(), active, move || {
                                    select(from, surface);
                                });
                            }
                            Spacer(Modifier::empty().weight(1.0));
                            if active_wins >= 2 {
                                let mut next = String::with_capacity(24);
                                write_next_window_label_into(&mut next, active_wins);
                                PushButton("guest:next".into(), next, ButtonKind::Normal, true, move || {
                                    send_container_ctl(id, 0, true);
                                });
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
                            if let Some(w) = windows().find(id) {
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
    let busy = view.is_some();
    let running: Vec<_> = windows()
        .items
        .iter()
        .filter_map(|w| Some((w.app?, w.channel.id, w.saved)))
        .collect();
    let entries = catalog();
    let sessions = running
        .iter()
        .map(|&(index, id, saved)| {
            let surface = id.surface;
            let programs = crate::zygote_bridge::programs_of(&entries, id);
            let name = if programs.is_empty() {
                entries.get(index).map_or_else(|| "Linux".into(), |entry| entry.label.clone())
            } else {
                let mut joined = String::new();
                join_comma_strs_into(&mut joined, programs.iter().map(|(_, pname, _)| pname.as_str()));
                joined
            };
            Session { index, name, surface, saved, from }
        })
        .collect();
    let free = running.len() < crate::tools::APP_SLOTS;
    let containers = entries
        .iter()
        .enumerate()
        .filter(|(_, entry)| free && !cranos_runtime::app_model::is_demo_or_combo_entry(entry))
        .map(|(index, entry)| {
            let saved = entry.has_persistent_home();
            let key = container_key(entry);
            Container {
                index,
                name: entry.label.clone(),
                at_start: crate::system_config::boot_on_start(&BootApp::Container(key.clone())),
                key,
                saved,
                prefer_temporary: saved && crate::system_config::default_temporary(entry),
                // A running session owns the saved home, also for the other GPU modes of the same
                // installation. The list offers a fresh session until its writer closes.
                home_taken: saved
                    && running
                        .iter()
                        .any(|&(app, _, owns)| owns && linux_app::saved_home_conflict(&entries, app, index)),
            }
        })
        .collect();
    let names = entries.iter().map(|entry| entry.label.clone()).collect();
    let loaded_percent = crate::vm_snapshot_store::load_percent();
    let closed = crate::vm_snapshot_host::closed_in_ram();
    ContainersView(ContainersState { busy, loaded_percent, free, names, sessions, closed, containers }, scroll, shared);
}
