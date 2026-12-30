use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::guest_room;

use super::super::installed_leases::{InstalledLeases, OpenHandoff, Session, clean_files};

pub(super) struct SessionPrep {
    pub(super) leases: InstalledLeases,
    pub(super) room: crate::guest_room::Lease,
    pub(super) one_start: Option<crate::prepare::OneStart>,
    pub(super) asked_ns: u64,
    pub(super) ephemeral: bool,
    pub(super) app_key: String,
    pub(super) goes_on: bool,
}

pub(super) struct CardSpec {
    id: cranos_runtime::surface::Binding,
    clean_files: Vec<String>,
    session: Session,
    keep_memory: bool,
    nvenc: bool,
    vrbus: bool,
}

impl CardSpec {
    pub(super) fn new(
        target: &cranos_runtime::linux_app::Entry,
        id: cranos_runtime::surface::Binding,
        session: Session,
        snapshot_image: Option<cranos_runtime::vm_snapshot::SnapshotImage>,
    ) -> Self {
        let clean_files = snapshot_image
            .map(|image| clean_files(target, id, image))
            .unwrap_or_default();
        Self {
            id,
            clean_files,
            session,
            keep_memory: target.keep_memory,
            nvenc: target.nvenc,
            vrbus: target.vrbus,
        }
    }

    pub(super) async fn acquire(
        &self,
        app_key: &str,
    ) -> Result<crate::gpu_bridge::VenusClientLease, String> {
        let (container, clean) = match self.session {
            Session::Clean => (self.clean_files.first().map(String::as_str), &[][..]),
            Session::Saved if self.keep_memory => (Some(app_key), &self.clean_files[..]),
            _ => (None, &self.clean_files[..]),
        };
        crate::gpu_bridge::acquire_venus_client(
            self.id, container, clean, 1280, 720, self.nvenc, self.vrbus,
        )
        .await
    }
}

pub(super) fn copy_key(goes_on: bool, app_key: &str) -> &str {
    if goes_on {
        app_key
    } else {
        cranos_runtime::linux_base::KEY
    }
}

pub(super) async fn prepare_session_and_room(
    target: &cranos_runtime::linux_app::Entry,
    id: cranos_runtime::surface::Binding,
    handoff: Option<&OpenHandoff>,
    session: Session,
) -> Result<SessionPrep, String> {
    let ephemeral = session != Session::Saved;
    let asked_ns = crate::cpu::now_nanos();
    if !crate::smp::lapic_timer_ready() {
        return Err("Linux applications need the host preemption timer".into());
    }
    crate::vm_snapshot_store::opened().await;
    if !crate::boot_trace::snapshot_store_recorded() && crate::vm_snapshot_store::is_open() {
        crate::boot_trace::record_snapshot_store_ready();
    }
    let app_key = match session {
        Session::Temporary | Session::NextTemporary => crate::session_end::temporary_name(target),
        Session::Saved | Session::Clean => crate::session_end::memory_name(target),
    };
    let hidden = crate::live_window::is_hidden(id.surface);
    let in_ram = || {
        crate::vm_snapshot_host::get_snapshot(&cranos_runtime::vm_snapshot::cache_name(&app_key))
            .is_some()
    };
    if !ephemeral && target.keep_memory && !in_ram() {
        let key = crate::vm_snapshot_store::key_comes(&app_key).await;
        key.inspect_err(|why| crate::old_memory::start_waits(target, &app_key, why))?;
    }
    // The guest continues with its own copy or with a clone of the common system. A copy on the disk
    // needs its place in the memory first.
    let one_start =
        (session == Session::Temporary && target.keep_memory && target.mounts.is_empty())
            .then(|| crate::prepare::OneStart::claim(&app_key))
            .flatten();
    let goes_on = match session {
        Session::Saved => target.keep_memory && crate::vm_snapshot_host::has_copy(&app_key),
        // Without the key of its copy this start is a new one.
        Session::Temporary => {
            one_start.is_some()
                && crate::vm_snapshot_host::is_prepared(&app_key)
                && (in_ram() || crate::vm_snapshot_store::key_comes(&app_key).await.is_ok())
        }
        Session::NextTemporary | Session::Clean => false,
    };
    let copy = copy_key(goes_on, &app_key);
    let start = guest_room::LINUX_START + crate::vm_snapshot_host::bytes_on_disk(copy);
    let need = guest_room::Need {
        start,
        ..guest_room::Need::LINUX
    };
    // A refusal comes here, before this start changes anything.
    let room = crate::guest_room::claim(id.instance, need, &[copy], !hidden).await?;
    let leases = InstalledLeases::open(target, id, handoff, &app_key, hidden).await?;
    Ok(SessionPrep {
        leases,
        room,
        one_start,
        asked_ns,
        ephemeral,
        app_key,
        goes_on,
    })
}
