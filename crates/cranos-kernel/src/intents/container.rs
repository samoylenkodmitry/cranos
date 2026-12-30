use alloc::rc::Rc;
use alloc::string::String;
use core::cell::RefCell;

use cranos_runtime::intent::{
    IntentTarget, IntentVerb, MAX_INTENT_FILE_BYTES, MediaType, sanitize_open_filename,
};
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    format_intent_launched_grant, format_intent_launched_tmp, format_intent_legacy_cap_err,
    format_intent_opened_grant, format_intent_opened_tmp,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join3;
use cranos_runtime::system_config::{container_key, container_key_eq};
use cranos_runtime::user_message::file_open_status;
use cranos_runtime::vfs_bridge::parse_host_path;

use crate::desktop::{self, AppId};
use crate::documents::{self, Access};
use crate::open_wait::{self, Image, Open};
use crate::ui::{UiAction, UiShared};
use crate::vfs_ro::{self, PendingGrant};
use crate::{live_window, opened_files, system_config, tools};

use super::resolve::check_not_running;

pub(super) fn dispatch_container(
    key: &str,
    p: &str,
    media: MediaType,
    explicit_verb: Option<IntentVerb>,
    target: &IntentTarget,
    shared: &Rc<RefCell<UiShared>>,
    waited: bool,
) -> Result<String, String> {
    let catalog = live_window::catalog();
    let (idx, entry) = catalog
        .iter()
        .enumerate()
        .find(|(_, e)| container_key_eq(e, key))
        .ok_or_else(|| join3("container '", key, "' is not installed in LINUX.CFG"))?;
    if !entry.allow_grants {
        return Err(join3(
            "container '",
            &entry.label,
            "' has Files open grants disabled in policy",
        ));
    }
    let is_dir = media == MediaType::Directory;
    let host_target = parse_host_path(p).ok();
    let host_grantable = host_target.is_some();
    let base = p.rsplit(['/', ':']).next().unwrap_or(p);
    let image = open_wait::image(idx, entry, waited);
    let access = match host_target {
        Some(host) if media.is_editable() && image == Image::Readable => {
            // Programs with one home run in one guest, so they change the file together.
            let guest = live_window::grant_binding(idx).or_else(|| {
                if system_config::default_temporary(entry) {
                    return None;
                }
                crate::zygote_bridge::find_home_host(entry).map(|(guest, _)| guest)
            });
            documents::access(entry, &host, guest, waited)
        }
        _ => Access::Read(String::new()),
    };
    if image == Image::Later || matches!(access, Access::Wait) {
        let open = Open::File {
            path: String::from(p),
            verb: explicit_verb,
            target: target.clone(),
        };
        let detail = open_wait::hold(entry, open, base)?;
        let mut s = shared.borrow_mut();
        s.files.status.clone_from(&detail);
        s.notify();
        return Ok(detail);
    }
    let grant = PendingGrant {
        host_path: String::from(p),
        is_dir,
        number: documents::number_of(p),
        change: matches!(access, Access::Change),
        program: container_key(entry),
    };
    let number = grant.number;
    let remember = |keeps_home: bool| {
        if keeps_home && !is_dir {
            opened_files::opened(&container_key(entry), p, number);
        }
    };
    let status = documents::status(p, &entry.label, &access);
    // 1. Prefer live zero-copy VFS grant delivery to an already-running container
    //    (unlimited file size + full directory trees, zero bytes copied).
    if host_grantable
        && let Ok((binding, grant_path)) = live_window::deliver_open_grant_to_running(idx, &grant)
    {
        remember(vfs_ro::keeps_home(binding));
        live_window::raise_program(&entry.label);
        let mut s = shared.borrow_mut();
        s.files.status.clone_from(&status);
        s.desktop.open_or_focus(AppId::Guest);
        s.actions.push(UiAction::WinOpen(AppId::Guest));
        s.notify();
        Ok(format_intent_opened_grant(
            &grant_path,
            &entry.label,
            &status,
        ))
    } else if host_grantable
        && !live_window::is_app_running(idx)
        && (image == Image::Unreadable || crate::ext4::container_image_has_vfs_ro(&entry.disk()))
    {
        // 2. Cold-launch a VFS-capable container with an initial zero-copy live grant.
        let temporary = system_config::default_temporary(entry);
        let launch = tools::start_guest_with_grant(Some(idx), temporary, grant);
        if let Some(err) = launch.strip_prefix("error: ") {
            return Err(String::from(err));
        }
        remember(!temporary && entry.home_dir.is_some());
        let mut s = shared.borrow_mut();
        s.files.status.clone_from(&status);
        s.desktop.open_or_focus(AppId::Guest);
        s.actions.push(UiAction::WinOpen(AppId::Guest));
        s.notify();
        Ok(format_intent_launched_grant(
            &entry.label,
            &launch,
            p,
            &status,
        ))
    } else if is_dir {
        check_not_running(idx, entry)?;
        Err(join3(
            "opening directories in '",
            &entry.label,
            "' requires /mnt/vfs_ro in the container image",
        ))
    } else {
        // 3. Legacy fallback for older container images lacking /mnt/vfs_ro.
        let rel = sanitize_open_filename(p).map_err(String::from)?;
        let (bytes, total) = desktop::read_any_bytes(p, MAX_INTENT_FILE_BYTES + 1)?;
        if total as usize > MAX_INTENT_FILE_BYTES || bytes.len() > MAX_INTENT_FILE_BYTES {
            check_not_running(idx, entry)?;
            return Err(format_intent_legacy_cap_err(MAX_INTENT_FILE_BYTES >> 20));
        }
        match live_window::deliver_open_file_to_running(idx, &rel, bytes) {
            Ok(_binding) => {
                live_window::raise_program(&entry.label);
                let mut s = shared.borrow_mut();
                s.files.status = file_open_status(&entry.label, base, false, true);
                s.desktop.open_or_focus(AppId::Guest);
                s.actions.push(UiAction::WinOpen(AppId::Guest));
                s.notify();
                Ok(format_intent_opened_tmp(&rel, &entry.label))
            }
            Err(bytes) => {
                check_not_running(idx, entry)?;
                let temporary = system_config::default_temporary(entry);
                let launch =
                    tools::start_guest_with_file(Some(idx), temporary, Some((rel.clone(), bytes)));
                if let Some(err) = launch.strip_prefix("error: ") {
                    return Err(String::from(err));
                }
                let mut s = shared.borrow_mut();
                s.files.status = file_open_status(&entry.label, base, false, false);
                s.desktop.open_or_focus(AppId::Guest);
                s.actions.push(UiAction::WinOpen(AppId::Guest));
                s.notify();
                Ok(format_intent_launched_tmp(&entry.label, &launch, &rel))
            }
        }
    }
}
