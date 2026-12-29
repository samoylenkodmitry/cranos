use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::focus_contract::WindowKind;
use cranos_runtime::guest_request::{Link, link_page};
use cranos_runtime::intent::KeptOpen;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::write_u64_dec_into;
use cranos_runtime::surface::Binding;

use crate::cpu;

use super::super::{V2_HOST_WINDOWS, V2HostWindow, activate_v2_dock_task, show_program, windows};
use super::entries::catalog;

// Sentinel `total_len` returned over `HC_OPEN_INBOX_POLL` for zero-copy live VFS grant paths.
const OPEN_INBOX_DIRECT_PATH_SENTINEL: u32 = u32::MAX;
const INBOX_NOTICES: u64 = 4;

pub(in crate::live_window) enum OpenInboxItem {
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

pub(in crate::live_window) fn wake_guests() {
    crate::gpu_bridge::wake_smp_client_vcpu();
    crate::svm_uefi::wake();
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

fn file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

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
