use super::*;
use crate::cpu;
use crate::sync::SpinMutex;
use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use cranos_runtime::focus_contract::{HostWindowId, WindowKind, is_v2_focus_eligible};
use cranos_runtime::guest_request::{Link, link_page};
use cranos_runtime::intent::KeptOpen;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{format_display_err, write_u64_dec_into};
use cranos_runtime::linux_app;
use cranos_runtime::surface::Binding;
use cranpose::prelude::*;

pub(super) static NEXT_V2_HOST_WINDOW_ID: AtomicU64 = AtomicU64::new(1000);
pub(super) static DEDICATED_GUEST_WINDOW_STATE: SpinMutex<Option<cranpose::WindowState>> =
    SpinMutex::new(None);
pub(super) static LAST_RECOVERY_UI_REV: AtomicU64 = AtomicU64::new(0);
pub(super) static PENDING_GUEST_RAISE: AtomicBool = AtomicBool::new(false);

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
    let Some(hw) = st.windows.iter_mut().find(|w| w.host_id == host_id) else {
        return;
    };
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

pub(super) static CATALOG: SpinMutex<Option<Arc<[linux_app::Entry]>>> = SpinMutex::new(None);
pub(super) static EMPTY_CATALOG: std::sync::OnceLock<Arc<[linux_app::Entry]>> =
    std::sync::OnceLock::new();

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
            crate::zygote_bridge::is_member_running(entry)
                || crate::last_save::is_saving(&entry.label)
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
                && w.profile_id.as_deref().is_none_or(|pid| pid == profile_id)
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

pub(super) const INBOX_NOTICES: u64 = 4;

pub(super) enum OpenInboxItem {
    Copied { name: String, bytes: Vec<u8> },
    DirectPath(String),
    Link(String),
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
    let app = windows()
        .items
        .iter()
        .find(|w| w.channel.id == id)
        .and_then(|w| w.app);
    let catalog = catalog();
    let key = |e: &linux_app::Entry| cranos_runtime::system_config::container_key(e);
    if let Some(entry) = app.and_then(|app| catalog.get(app)) {
        return vec![key(entry)];
    }
    let programs = crate::zygote_bridge::programs_of(&catalog, id);
    let named = programs.iter().any(|(launch, _, _)| *launch == launch_id);
    let entries = programs
        .iter()
        .filter(|(launch, _, _)| !named || *launch == launch_id);
    entries
        .filter_map(|(_, _, entry)| catalog.get((*entry)?))
        .map(key)
        .collect()
}

pub(super) fn wake_guests() {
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
        let of_program = st
            .windows
            .iter()
            .rev()
            .filter(of_guest)
            .find(|w| w.launch_id == launch_id);
        of_program
            .or_else(|| st.windows.iter().rev().find(of_guest))
            .map(|w| w.host_id)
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
        *item = OpenInboxItem::Copied {
            name: "link.html".into(),
            bytes: page.into_bytes(),
        };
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
        OpenHandoff::CopiedFile(_, bytes) => OpenInboxItem::Copied {
            name: file_name(path).into(),
            bytes: bytes.clone(),
        },
    };
    if let Some(w) = windows().find(id) {
        w.kept_open = kept_open_of(&item);
        w.open_inbox.push_front(item);
    }
}

pub(super) fn file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

pub(super) fn kept_open_of(item: &OpenInboxItem) -> Option<KeptOpen> {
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
    let w = slot.items.iter_mut().find(|w| {
        w.kept_open
            .as_ref()
            .is_some_and(|open| open.is_lost(now_ns))
    })?;
    let open = w.kept_open.take()?;
    w.open_inbox.pop_front();
    w.kept_open = w.open_inbox.front().and_then(kept_open_of);
    if let Some(next) = &mut w.kept_open {
        next.wake(now_ns);
    }
    let program = w
        .app
        .and_then(|app| catalog().get(app).map(|e| e.label.clone()));
    Some(open.lost_text(program.as_deref().unwrap_or("The program")))
}

/// Reads the next chunk of the head live open-file inbox item for `id`, popping it on completion
/// or when `offset == usize::MAX` (guest abort, direct-path ack, or 0-byte acknowledgement).
pub fn read_open_inbox_chunk(
    id: Binding,
    offset: usize,
    max_len: usize,
) -> Option<(Vec<u8>, bool)> {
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

pub(super) fn push_inbox_item(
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
    let binding =
        grant_binding(app_index).ok_or_else(|| String::from("no running live-grant container"))?;
    let grant_path = crate::vfs_ro::add_live_grant(binding, grant)?;
    match push_inbox_item(
        app_index,
        |w| w.live_grants_supported,
        OpenInboxItem::DirectPath(grant_path.clone()),
    ) {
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
    windows()
        .items
        .iter()
        .rev()
        .find(takes)
        .map(|w| w.channel.id)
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
    push_inbox_item(
        app_index,
        |w| w.links_supported,
        OpenInboxItem::Link(String::from(address)),
    )
    .is_ok()
}
