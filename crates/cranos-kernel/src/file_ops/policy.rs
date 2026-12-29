use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::app_model::DEFAULT_WIN11_IMAGE_PATH;
use cranos_runtime::file_ops::rules::{self, Access, Partition};
use cranos_runtime::file_ops::{Claim, Place, Volume};
use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::write_file_ops_vol_path_into;
use cranos_runtime::storage_service::FsKind;

use crate::storage_bridge as bridge;

use super::state::{WORK, known};

fn facts<'a>(part: &'a bridge::LivePartitionStatus, ready: bool) -> Partition<'a> {
    // One lock for both facts. A second `lock()` in the same expression would wait for the first one.
    let (closed, windows) = {
        let leases = bridge::LEASES.lock();
        (leases.closed.why(), leases.closed_by_windows(&part.vol))
    };
    Partition {
        fs: rules::kind_of(&part.fs),
        boot: part.esp,
        owner: part.owner,
        rw: part.rw,
        writable_disk: crate::block::is_writable(part.disk),
        service_runs: ready,
        service_can_run: ready || crate::svm::is_supported(),
        service_keeps_inside: bridge::requests_stay_inside(&part.vol),
        closed,
        windows,
    }
}

pub(super) fn access(vol: &str) -> Access {
    let parts = bridge::partitions();
    let Some(part) = parts.iter().find(|part| part.vol == vol) else {
        return Access::Closed(rules::closed_place(vol));
    };
    let ready = bridge::is_ready_for(&part.vol);
    rules::access(facts(part, ready))
}

pub(super) fn closed_text(vol: &str, why: &str) -> String {
    crate::sticks::read_only(vol).unwrap_or_else(|| why.into())
}

/// Reason why nobody can copy the files of a volume.
pub fn closed_source(vol: &str) -> Option<String> {
    let ready = bridge::is_ready_for(vol);
    let parts = bridge::partitions();
    let Some(part) = parts.iter().find(|part| part.vol == vol) else {
        return Some("Files cannot copy from this place.".into());
    };
    let mounted = ready && bridge::active_service_vol(vol).is_some();
    rules::closed_source(facts(part, ready), mounted).map(String::from)
}

pub(super) fn volumes() -> Vec<Volume> {
    let parts = bridge::partitions();
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        let ready = bridge::is_ready_for(&part.vol);
        out.push(Volume {
            access: rules::access(facts(&part, ready)),
            mounted: ready && bridge::active_service_vol(&part.vol).is_some(),
            fs: rules::kind_of(&part.fs),
            name: part.vol,
        });
    }
    out
}

pub(super) fn claims() -> Vec<Claim> {
    let parts = bridge::snapshot_status().partitions;
    let mut vols_stack = [""; 16];
    let mut vols_heap = Vec::new();
    let vols: &[&str] = if parts.len() <= vols_stack.len() {
        for (slot, part) in vols_stack.iter_mut().zip(parts.iter()) {
            *slot = part.vol.as_str();
        }
        &vols_stack[..parts.len()]
    } else {
        vols_heap.extend(parts.iter().map(|part| part.vol.as_str()));
        &vols_heap
    };
    let catalog = crate::live_window::catalog();
    let mut out = Vec::with_capacity(catalog.len().saturating_mul(2).saturating_add(8));
    for (index, entry) in catalog.iter().enumerate() {
        let folders = entry
            .home_dir
            .iter()
            .map(String::as_str)
            .chain(entry.mounts.iter().map(|mount| mount.host_path.as_str()));
        out.extend(rules::needs(
            &entry.label,
            crate::live_window::is_in_use(index),
            entry.image(),
            folders,
            vols,
        ));
    }
    for profile in crate::system_config::profiles() {
        let folders = profile
            .home_dir
            .iter()
            .map(String::as_str)
            .chain(profile.mounts.iter().map(|mount| mount.host_path.as_str()));
        out.extend(rules::needs(
            &profile.label,
            false,
            &profile.image,
            folders,
            vols,
        ));
    }
    // A program can also have a single file open that the person handed to it.
    let mut path_buf = String::new();
    for used in crate::vfs_ro::guest_paths()
        .into_iter()
        .filter(|used| used.writable)
    {
        let label = catalog
            .iter()
            .enumerate()
            .find(|(index, _)| crate::live_window::running_binding_for_app(*index) == Some(used.id))
            .map_or("A program", |(_, entry)| entry.label.as_str());
        let need = 1 + used.vol.len() + used.path.len();
        path_buf.clear();
        if path_buf.capacity() < need {
            path_buf.reserve(64.max(need));
        }
        write_file_ops_vol_path_into(&mut path_buf, &used.vol, &used.path);
        out.extend(rules::needs(label, true, "", [path_buf.as_str()], &[]));
    }
    let windows = "Windows";
    out.extend(rules::needs(
        windows,
        false,
        DEFAULT_WIN11_IMAGE_PATH,
        [],
        vols,
    ));
    match crate::svm_uefi::active_backing_mode() {
        Some(cranos_runtime::win_lifecycle::ActiveWindowsBacking::ManagedImage {
            image_path,
            ..
        }) => {
            out.extend(rules::needs(windows, true, &image_path, [], vols));
        }
        // This Windows reads the partitions of the computer itself.
        Some(_) => out.extend(
            parts
                .iter()
                .filter(|part| rules::kind_of(&part.fs) == FsKind::Ntfs)
                .map(|part| Claim {
                    place: Place::root(&part.vol),
                    label: windows.into(),
                    running: true,
                }),
        ),
        None => {}
    }
    out
}

/// Reason why nobody can change files on a volume. `None` means that a change can start. The service
/// starts for it when it does not run.
pub fn closed(vol: &str) -> Option<String> {
    match access(vol) {
        Access::Closed(why) => Some(closed_text(vol, why)),
        Access::Later => None,
        Access::Write => {
            let (now, _) = bridge::active_service_vol(vol)?;
            let work = WORK.lock();
            let known = work
                .known
                .iter()
                .find(|known| known.vol == vol && known.generation == now)?;
            known.survey.as_ref().err().cloned()
        }
    }
}

/// Reason why nobody can rename or move one of these items, as far as CranOS knows it now. Before the
/// first look at a volume only an installed system on it is unknown.
pub fn refusal(places: &[Place]) -> Option<String> {
    let first = places.first()?;
    let survey = known(first.vol()).unwrap_or_default();
    let claims = claims();
    places
        .iter()
        .find_map(|place| rules::refusal(&survey, &claims, place))
}

/// Reason why nobody can make an entry in this folder.
pub fn refuses_new(folder: &Place) -> Option<String> {
    rules::refuses_new(&known(folder.vol()).unwrap_or_default(), folder)
}
