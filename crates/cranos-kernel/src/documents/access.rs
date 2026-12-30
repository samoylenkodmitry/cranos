use alloc::string::String;

use cranos_runtime::kernel_session_docs_hotpath::{
    format_document_status_into, format_document_taken_into, host_vfs_service_parts,
};
use cranos_runtime::linux_app::Entry;
use cranos_runtime::surface::Binding;
use cranos_runtime::vfs_bridge::HostVfsTarget;

use crate::{live_window, storage_bridge, vfs_ro};

const WRITE_MARKER: &str = "cran-document-write-v1";
pub(super) const OLD_BRIDGE: &str =
    "The program still runs with older CranOS tools. Quit it and open the file again.";

/// How a program gets a file.
pub enum Access {
    Change,
    /// The text tells the person why the program cannot change the file. It can be empty.
    Read(String),
    /// The storage service starts first.
    Wait,
}

fn bridge_can_save(entry: &Entry) -> bool {
    let disk = entry.disk();
    crate::ext4::container_image_has_root_file(&disk, WRITE_MARKER)
        || !crate::svm::GUEST_TOOLS.is_empty() && crate::ext4::container_image_has_vfs_ro(&disk)
}

/// Decides if a program can change this file. `vfs_ro` looks again for another guest with the same
/// file, because the answer can change until the program starts.
pub fn access(
    entry: &Entry,
    target: &HostVfsTarget,
    guest: Option<Binding>,
    waited: bool,
) -> Access {
    let read = |why: &str| Access::Read(why.into());
    let Some((vol, _)) = host_vfs_service_parts(target) else {
        return read("This place is read-only for programs.");
    };
    if guest.is_some_and(vfs_ro::has_old_bridge) {
        return read(OLD_BRIDGE);
    }
    if !bridge_can_save(entry) {
        return read(
            "The image of this program is older. Install the program again to change files.",
        );
    }
    if !storage_bridge::is_service_ready() && !waited {
        // An old home needs its volume for itself. The service would take the volume from it.
        if live_window::catalog().iter().any(|e| e.home.is_some()) {
            return read(
                "A program here has a home of an older version. It needs the volume for itself.",
            );
        }
        return Access::Wait;
    }
    match storage_bridge::active_service_vol(vol) {
        Some((_, true)) if !storage_bridge::can_replace() => {
            read("The file STORAGE.CPO is older than the desktop.")
        }
        Some((_, true)) => taken(target, guest).map_or(Access::Change, Access::Read),
        _ => read("The volume is read-only."),
    }
}

/// Tells the person what the program can do with the file.
pub fn status(path: &str, program: &str, access: &Access) -> String {
    let why = match access {
        Access::Read(why) => Some(why.as_str()),
        _ => None,
    };
    let mut out = String::with_capacity(path.len() + program.len() + why.map_or(0, str::len) + 48);
    format_document_status_into(path, program, why, &mut out);
    out
}

fn taken(target: &HostVfsTarget, guest: Option<Binding>) -> Option<String> {
    let writer = vfs_ro::writer_of(target).filter(|writer| Some(*writer) != guest)?;
    let label = live_window::trusted_label(writer, 0);
    let mut out = String::with_capacity(label.len() + 48);
    format_document_taken_into(&label, &mut out);
    Some(out)
}
