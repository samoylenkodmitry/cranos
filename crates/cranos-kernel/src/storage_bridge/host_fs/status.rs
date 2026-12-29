use super::super::{
    LEASES, MAX_STORAGE_PARTITIONS, Service, StorageClosedView, StoragePartitionView, String, Vec,
    disk_name, guests_stay_in_folder, main_service, partition_owner_status, sticks,
    write_storage_status_json_with_closed,
};

/// Live snapshot of one physical partition tracked by `StorageLeaseTable`.
#[derive(Clone, Debug)]
pub struct LivePartitionStatus {
    pub vol: String,
    pub fs: String,
    pub disk: usize,
    pub part: usize,
    pub mib: u64,
    pub esp: bool,
    pub owner: &'static str,
    pub rw: bool,
}

/// Live snapshot of the isolated multi-FS `storage-service` and the partitions of the disks in the
/// computer. A USB stick is not in it, because no home and no image of a program lies there.
#[derive(Clone, Debug)]
pub struct StorageServiceSnapshot {
    pub state: &'static str,
    #[expect(dead_code)]
    pub generation: u64,
    pub partitions: Vec<LivePartitionStatus>,
}

fn service_state_label(service: &Service) -> (&'static str, u64) {
    let generation = service.generation();
    let state = if generation != 0
        && (service.is_stopping() || service.eject_received() || service.is_ejecting())
    {
        "unmounting"
    } else if service.is_ready() {
        "ready"
    } else if generation != 0 {
        "starting"
    } else {
        "stopped"
    };
    (state, generation)
}

fn collect_partitions(include_sticks: bool) -> Vec<LivePartitionStatus> {
    let snap = LEASES.lock().snapshot();
    let mut out = Vec::with_capacity(snap.len());
    for (desc, owner) in snap {
        if !include_sticks && sticks::is_stick(&desc.vol_name) {
            continue;
        }
        let (owner_str, rw) = partition_owner_status(owner);
        out.push(LivePartitionStatus {
            vol: desc.vol_name,
            fs: String::from(desc.fs_kind.label()),
            disk: desc.disk_idx,
            part: desc.part_num,
            mib: desc.byte_len >> 20,
            esp: desc.is_esp,
            owner: owner_str,
            rw,
        });
    }
    out
}

/// Captures a structured snapshot of `storage-service` state and every partition of the disks in the
/// computer.
pub fn snapshot_status() -> StorageServiceSnapshot {
    let (state, generation) = service_state_label(main_service());
    StorageServiceSnapshot {
        state,
        generation,
        partitions: collect_partitions(false),
    }
}

/// Every partition, also those of USB sticks.
pub fn partitions() -> Vec<LivePartitionStatus> {
    collect_partitions(true)
}

pub(crate) fn status_json() -> String {
    let (state, generation) = service_state_label(main_service());
    let (snap, closed_val, ack_disks) = {
        let leases = LEASES.lock();
        (
            leases.snapshot(),
            leases.closed,
            leases.acknowledged_faulted_disks().to_vec(),
        )
    };
    let closed_text = closed_val.tell(disk_name);
    let request = if main_service().disks.has_pending() {
        "disk"
    } else if main_service().disks.has_reply() {
        "guest"
    } else {
        "none"
    };
    let file_requests = crate::svm_smp::direct_vfs::counts_json();
    let saving = crate::last_save::programs();
    let est = 256 + file_requests.len() + snap.len().saturating_mul(112);
    let mut out = String::with_capacity(est);
    let mut views = [StoragePartitionView {
        vol: "",
        fs: "",
        disk: 0,
        part: 0,
        mib: 0,
        esp: false,
        owner: "",
        rw: false,
    }; MAX_STORAGE_PARTITIONS];
    let mut view_len = 0usize;
    let mut overflow: Option<Vec<StoragePartitionView<'_>>> = None;
    for (desc, owner) in &snap {
        if sticks::is_stick(&desc.vol_name) {
            continue;
        }
        let (owner_str, rw) = partition_owner_status(*owner);
        let view = StoragePartitionView {
            vol: &desc.vol_name,
            fs: desc.fs_kind.label(),
            disk: desc.disk_idx,
            part: desc.part_num,
            mib: desc.byte_len >> 20,
            esp: desc.is_esp,
            owner: owner_str,
            rw,
        };
        if let Some(vec) = overflow.as_mut() {
            vec.push(view);
        } else if view_len < views.len() {
            views[view_len] = view;
            view_len += 1;
        } else {
            let mut vec = Vec::with_capacity(views.len() + 4);
            vec.extend_from_slice(&views);
            vec.push(view);
            overflow = Some(vec);
        }
    }
    let slice = overflow.as_deref().unwrap_or(&views[..view_len]);
    write_storage_status_json_with_closed(
        &mut out,
        state,
        generation,
        request,
        guests_stay_in_folder(),
        &file_requests,
        &saving,
        slice,
        StorageClosedView {
            reason: closed_text.as_deref(),
            can_allow_writes: closed_val.can_allow_writes_on_other_disks(),
            acknowledged_faulted_disks: &ack_disks,
        },
    );
    out
}
