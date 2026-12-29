use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    write_session_queued_into, write_surface_id_only_into, write_zygote_queued_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::write_error_prefixed_into;

use crate::svm::OpenHandoff;

use super::super::build::submit_build;
use super::super::guest_slots::{empty_slot, free_slot, guests};
use super::shared_home::{add_to_running, copied, start_with_shared_home};

pub fn start_guest(entry: Option<usize>, temporary: bool) -> String {
    start_guest_with_file(entry, temporary, None)
}

pub fn start_guest_with_grant(
    entry: Option<usize>,
    temporary: bool,
    grant: crate::vfs_ro::PendingGrant,
) -> String {
    start_guest_inner(
        entry,
        temporary,
        Some(OpenHandoff::LiveGrant(grant)),
        Vec::new(),
        None,
    )
}

/// Starts a closed program that must end now, also before a restart. See [`crate::kept_cards`].
pub fn wake_guest(entry: usize) -> String {
    start_guest_as(Some(entry), false, None, Vec::new(), None, true)
}

/// Starts a program that opens this address first.
pub fn start_guest_with_link(entry: usize, temporary: bool, address: String) -> String {
    start_guest_inner(
        Some(entry),
        temporary,
        Some(OpenHandoff::Link(address)),
        Vec::new(),
        None,
    )
}

pub fn start_guest_with_file(
    entry: Option<usize>,
    temporary: bool,
    open_file: Option<(String, Vec<u8>)>,
) -> String {
    start_guest_inner(entry, temporary, copied(open_file), Vec::new(), None)
}

pub fn start_guest_with_file_for_profile(
    entry: Option<usize>,
    temporary: bool,
    open_file: Option<(String, Vec<u8>)>,
    profile_id: Option<String>,
) -> String {
    start_guest_inner(entry, temporary, copied(open_file), Vec::new(), profile_id)
}

pub fn start_guest_with_file_and_mounts(
    entry: Option<usize>,
    temporary: bool,
    open_file: Option<(String, Vec<u8>)>,
    extra_mounts: Vec<cranos_runtime::vfs_bridge::ContainerMount>,
) -> String {
    start_guest_inner(entry, temporary, copied(open_file), extra_mounts, None)
}

fn start_guest_inner(
    entry: Option<usize>,
    temporary: bool,
    handoff: Option<OpenHandoff>,
    extra_mounts: Vec<cranos_runtime::vfs_bridge::ContainerMount>,
    profile_id: Option<String>,
) -> String {
    start_guest_as(entry, temporary, handoff, extra_mounts, profile_id, false)
}

fn start_guest_as(
    entry: Option<usize>,
    temporary: bool,
    handoff: Option<OpenHandoff>,
    extra_mounts: Vec<cranos_runtime::vfs_bridge::ContainerMount>,
    profile_id: Option<String>,
    wakes: bool,
) -> String {
    let Some(index) = entry else {
        return submit_build(r#"{"action":"window","inputs":""}"#).result_text;
    };
    let Some(mut target) = crate::live_window::catalog().get(index).cloned() else {
        return "error: unknown Linux application".into();
    };
    let session = crate::svm::Session::of(&target, temporary);
    if temporary {
        target.home = None;
        target.home_dir = None;
    }
    let catalog_target = extra_mounts.is_empty();
    for mount in extra_mounts {
        let already_mounted = target
            .mounts
            .iter()
            .any(|m| m.host_path.trim_end_matches('/') == mount.host_path.trim_end_matches('/'));
        if !already_mounted
            && target.mounts.len() < cranos_runtime::vfs_bridge::MAX_CONTAINER_MOUNTS
            && !target.mounts.iter().any(|m| m.alias == mount.alias)
        {
            target.mounts.push(mount);
        }
    }
    if session == crate::svm::Session::Saved
        && handoff.is_none()
        && profile_id.is_none()
        && catalog_target
        && let Some(surface) = crate::prepare::click(index, &target)
    {
        let mut msg = String::with_capacity(24);
        write_surface_id_only_into(&mut msg, surface);
        return msg;
    }
    if !wakes {
        crate::prepare::note_opened(&target);
    }
    if crate::app_registry::shares_home(&target) {
        return start_with_shared_home(target, Some(index), handoff, profile_id, wakes)
            .unwrap_or_else(|reason| {
                let mut msg = String::with_capacity(8 + reason.len());
                write_error_prefixed_into(&mut msg, &reason);
                msg
            });
    }
    if let Some(ref group) = target.share_group
        && let Some(host_binding) = crate::zygote_bridge::find_ready_group_matching(
            group,
            target.image(),
            &target,
            matches!(handoff, Some(OpenHandoff::CopiedFile(..))),
        )
    {
        match add_to_running(host_binding, handoff.as_ref()) {
            Ok(grant_path) => {
                if let Ok((binding, app_id)) = crate::zygote_bridge::enqueue_spawn_entry_on_binding(
                    host_binding,
                    Some(index),
                    &target,
                    grant_path.as_deref(),
                ) {
                    let launches = crate::zygote_bridge::launches_of(binding, target.program());
                    let _ = crate::live_window::show_program(binding, &launches);
                    let mut msg = String::with_capacity(56 + group.len());
                    write_zygote_queued_into(&mut msg, group, u64::from(app_id), binding.surface);
                    return msg;
                }
            }
            Err(reason) => {
                // Fail closed on policy/path denial (never enqueue an empty spawn without the
                // requested document); only fall back to cold launch when the warm host exited
                // mid-flight and no longer holds a VFS lease.
                if !reason.contains("no active VFS lease") {
                    let mut msg = String::with_capacity(8 + reason.len());
                    write_error_prefixed_into(&mut msg, &reason);
                    return msg;
                }
            }
        }
    }
    let mut jobs = guests();
    let slot = if wakes {
        empty_slot(&mut jobs)
    } else {
        free_slot(&mut jobs)
    };
    let slot = match slot {
        Ok(slot) => slot,
        Err(reason) => {
            let mut msg = String::with_capacity(8 + reason.len());
            write_error_prefixed_into(&mut msg, reason);
            return msg;
        }
    };
    let id = cranos_runtime::lifecycle::allocate_id();
    let mut lease = match crate::live_window::Lease::application_for_profile(
        id,
        index,
        target.has_persistent_home(),
        profile_id,
    ) {
        Ok(lease) => lease,
        Err(reason) => {
            let mut msg = String::with_capacity(8 + reason.len());
            write_error_prefixed_into(&mut msg, reason);
            return msg;
        }
    };
    let surface = lease.0.surface;
    let result = slot.start(|| {
        (id, async move {
            let run = crate::svm::run_installed_with_handoff_mode(
                &target,
                lease.0,
                handoff.as_ref(),
                session,
            );
            if let Err(reason) = run.await {
                crate::ended_programs::log_error(lease.0, &target.label, &reason);
                let label = target.label.clone();
                lease.ended(alloc::vec![(label, Some(target))], &reason);
            }
        })
    });
    match result {
        Ok(_) => {
            let mut msg = String::with_capacity(48);
            write_session_queued_into(&mut msg, id, None, surface);
            msg
        }
        Err(reason) => {
            let mut msg = String::with_capacity(8 + reason.len());
            write_error_prefixed_into(&mut msg, reason);
            msg
        }
    }
}
