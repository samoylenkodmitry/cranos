use alloc::string::String;
use alloc::sync::Arc;

use cranos_runtime::home_mark::Folder;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::with_app_snap_key;

use super::super::installed_leases::Session;
use super::prepare::{CardSpec, copy_key};
use super::resources::GuestSizing;

pub(super) struct SnapshotResolveArgs<'a> {
    pub(super) target: &'a cranos_runtime::linux_app::Entry,
    pub(super) id: cranos_runtime::surface::Binding,
    pub(super) session: Session,
    pub(super) app_key: &'a str,
    pub(super) goes_on: bool,
    pub(super) room_bytes: usize,
    pub(super) one_start: Option<crate::prepare::OneStart>,
    pub(super) home_folder: Option<&'a Folder>,
    pub(super) home_number: Option<u64>,
    pub(super) snapshot_image: Option<cranos_runtime::vm_snapshot::SnapshotImage>,
    pub(super) open_path_arg: Option<&'a str>,
    pub(super) sizing: &'a GuestSizing,
    pub(super) wants_card: bool,
    pub(super) card_spec: &'a CardSpec,
    pub(super) venus_lease: &'a mut Option<crate::gpu_bridge::VenusClientLease>,
}

pub(super) async fn resolve_snapshot_and_card(
    args: SnapshotResolveArgs<'_>,
) -> Result<Option<Arc<crate::vm_snapshot_host::LiveVmSnapshot>>, String> {
    let SnapshotResolveArgs {
        target,
        id,
        session,
        app_key,
        goes_on,
        room_bytes,
        one_start,
        home_folder,
        home_number,
        snapshot_image,
        open_path_arg,
        sizing,
        wants_card,
        card_spec,
        venus_lease,
    } = args;

    // The proof that nobody changed the home since the copy of the memory. 0 never proves it.
    let home_proof = if let Some(home_id) = target.home {
        Some(
            crate::guest_volume::ready(home_id)
                .await?
                .read_fingerprint()
                .await
                .unwrap_or(0),
        )
    } else {
        home_number
    };
    let copy = copy_key(goes_on, app_key);
    crate::vm_snapshot_host::make_room(&[copy], room_bytes).await;
    // A kept program continues with the size that it has, unless its guest gets another chosen size.
    let kept = |(mem_mib, vcpus), is_common| {
        (
            cranos_runtime::vm_snapshot::kept_size(target.memory_mib, mem_mib, is_common),
            vcpus,
        )
    };
    let (size, before) = (
        kept(
            (sizing.guest_mem_mib, sizing.requested_vcpus),
            sizing.common,
        ),
        kept(sizing.prior, false),
    );
    let continues = match session {
        Session::Saved => sizing.allow_app_snap,
        _ => goes_on,
    };
    let app_snap_candidate = if continues && let Some(image) = snapshot_image {
        crate::vm_snapshot_host::load_or_get_app_snapshot_checked(
            app_key,
            image,
            home_proof,
            size.0,
            size.1,
            (before != size).then_some(before),
        )
        .await
        .filter(|snap| {
            snap.manifest.platform.as_ref().is_some_and(|p| {
                // The supervisor of a group gets the file with its program.
                p.group.is_some() == sizing.is_group
                    && (sizing.is_group
                        || p.cookie_gpa == 0
                        || cranos_runtime::vm_snapshot::can_restore_app_cookie(
                            snap.cookie_version(),
                            open_path_arg.unwrap_or(""),
                        ))
            })
        })
    } else {
        None
    };
    // From here on this start uses up the copy of the program, so a refusal comes before.
    crate::vm_snapshot_host::has_room_for_linux(sizing.guest_mem_mib)?;
    // The card exists one time, so no other start can use this copy.
    let token = app_snap_candidate
        .as_ref()
        .and_then(|s| s.manifest.card(crate::svm_mmio::RENDER_BASE));
    let nobody_used_it = app_snap_candidate
        .as_ref()
        .is_some_and(|s| s.is_prepared_with_card());
    let kept_card = token.map(|token| {
        with_app_snap_key(app_key, |k| {
            let _ = crate::vm_snapshot_host::delete_snapshot(k);
        });
        if wants_card {
            crate::gpu_bridge::parking::take(id, &token)
        } else {
            Err(String::from(
                "this program does not use the graphics card any more",
            ))
        }
    });
    // The program changes its home without a trace in the proof. After a loss of power the same
    // copy must not continue again. The mark does this work for a home folder. Two Temporary starts
    // never share a copy, because it can hold random numbers and the names of a session.
    // A copy that does not fit this start leaves too, and CranOS makes a new one.
    let one_start = one_start.filter(|_| goes_on);
    let forgot_store = one_start.is_some() || app_snap_candidate.is_some() && target.home.is_some();
    let stays = forgot_store && !crate::vm_snapshot_store::forget(app_key).await;
    if let Some(one_start) = &one_start {
        with_app_snap_key(app_key, |k| {
            let _ = crate::vm_snapshot_host::delete_snapshot(k);
        });
        one_start.uses_copy(app_snap_candidate.is_some());
    }
    let mut app_snap_candidate = app_snap_candidate.filter(|_| !stays);
    let kept_card = if stays {
        kept_card.map(|_| Err(String::from("the disk did not remove the old copy")))
    } else {
        kept_card
    };
    if let Some(card) = kept_card {
        if !forgot_store {
            let _ = crate::vm_snapshot_store::forget(app_key).await;
        }
        let lease = match card {
            Ok(card) => card.attach().await,
            Err(why) => Err(why),
        };
        match lease {
            Ok(lease) => *venus_lease = Some(lease),
            Err(why) => {
                crate::kprintln!("[kept-card] '{app_key}' starts new: {why}");
                if !nobody_used_it {
                    crate::vm_snapshot_host::tell_lost_card(app_key);
                }
                if crate::session_end::is_active() {
                    return Err(why);
                }
                app_snap_candidate = None;
            }
        }
    }
    if wants_card && venus_lease.is_none() {
        // Another Temporary start can own the prepared copy and its card.
        if session == Session::Saved || one_start.is_some() {
            crate::gpu_bridge::parking::end(app_key);
        }
        *venus_lease = Some(card_spec.acquire(app_key).await?);
    }
    drop(one_start);
    // This start deletes the saved copy.
    if let (Some(folder), Some(number)) = (home_folder, home_number) {
        crate::home_mark::forget(number, folder);
    }
    Ok(app_snap_candidate)
}
