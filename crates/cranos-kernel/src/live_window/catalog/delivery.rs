use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::surface::Binding;

use super::super::{Window, windows};
use super::inbox::{OpenInboxItem, wake_guests};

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
