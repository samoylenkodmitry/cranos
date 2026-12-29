use super::super::{
    OP_SYNC_VOLUME, Ordering, Refusal, RpcTicket, Service, Vec, main_service, service_for_volume,
    submit_vfs2_rpc,
};
use super::query::{Direct, direct_read};

/// Returns true when the running service follows no link that a guest made.
pub fn guests_stay_in_folder() -> bool {
    main_service().stays_in_folder()
}

/// Like [`guests_stay_in_folder`] for the service of this volume.
pub fn requests_stay_inside(vol: &str) -> bool {
    service_for_volume(vol).is_some_and(Service::stays_in_folder)
}

/// Returns true when the service knows [`cranos_runtime::home_mark`].
pub fn marks_homes() -> bool {
    main_service().marks_homes.load(Ordering::Acquire)
}

/// Returns true when the service can compare the files of a home with their state at the close.
pub fn sums_homes() -> bool {
    main_service().sums_homes.load(Ordering::Acquire)
}

/// Returns true when the running service can replace a document in one step (`OP_REPLACE`).
pub fn can_replace() -> bool {
    main_service().can_replace.load(Ordering::Acquire)
}

/// Asks the service to bring all changes of the volume to the disk. The same number asks for the answer.
pub fn sync_volume(vol: &str, number: u64) -> Result<RpcTicket, Refusal> {
    let service = service_for_volume(vol).filter(|service| service.generation() != 0);
    let Some(service) = service else {
        return Err(match direct_read(vol) {
            Direct::Now => Refusal::Unmounted,
            Direct::Later => Refusal::Later,
            Direct::Never => Refusal::Unknown,
        });
    };
    if !service.is_ready() {
        return Err(Refusal::Later);
    }
    if !service.syncs_volumes.load(Ordering::Acquire) {
        return Err(Refusal::Unknown);
    }
    let mut payload = Vec::with_capacity(1 + vol.len());
    payload.push(b'/');
    payload.extend_from_slice(vol.as_bytes());
    submit_vfs2_rpc(vol, false, OP_SYNC_VOLUME, number, 0, 0, 0, payload)
        .map_err(|_| Refusal::Later)
}
