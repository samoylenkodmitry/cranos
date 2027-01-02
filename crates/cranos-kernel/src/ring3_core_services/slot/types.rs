use alloc::vec::Vec;

use cranos_runtime::ring3_services::{CoreRing3ServiceKind, CoreServiceRestartSupervisor};
use cranos_runtime::worker::Workspace;

use crate::worker::HeadlessProcess;

pub(super) struct RunningCoreService {
    pub(super) instance_id: u64,
    pub(super) cr3: u64,
    pub(super) proc: HeadlessProcess,
    pub(super) workspace: Workspace,
}

pub(in crate::ring3_core_services) struct ServiceSlot {
    pub(super) kind: CoreRing3ServiceKind,
    pub(super) elf: Option<Vec<u8>>,
    pub(in crate::ring3_core_services) persistent: bool,
    pub(super) running: Option<RunningCoreService>,
    pub(in crate::ring3_core_services) sup: CoreServiceRestartSupervisor,
    pub(in crate::ring3_core_services) req_scratch: Vec<u8>,
}

impl ServiceSlot {
    pub(super) const fn new(kind: CoreRing3ServiceKind, persistent_by_default: bool) -> Self {
        Self {
            kind,
            elf: None,
            persistent: persistent_by_default,
            running: None,
            sup: CoreServiceRestartSupervisor::new(kind),
            req_scratch: Vec::new(),
        }
    }
}

pub(in crate::ring3_core_services) struct ServiceCallSuccess {
    pub(in crate::ring3_core_services) instance_id: u64,
    pub(in crate::ring3_core_services) cr3: u64,
    pub(in crate::ring3_core_services) status: i32,
    pub(in crate::ring3_core_services) payload: Vec<u8>,
    pub(in crate::ring3_core_services) cpl: u16,
    pub(in crate::ring3_core_services) leaked_bytes: usize,
    pub(in crate::ring3_core_services) active_grants_after: usize,
}

pub(in crate::ring3_core_services) enum ServiceCallError {
    NotReady,
    Oversized,
    SpawnFailed,
    Faulted {
        vector: u64,
        rip: u64,
        old_instance_id: u64,
        new_instance_id: u64,
        new_cr3: u64,
        restarted: bool,
        leaked_bytes: usize,
        active_grants_after: usize,
        gpu_chunks_revoked: u32,
    },
}
