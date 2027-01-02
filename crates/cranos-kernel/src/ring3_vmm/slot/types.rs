use alloc::vec::Vec;

use cranos_runtime::ring3_vmm::Ring3VmmSupervisor;
use cranos_runtime::worker::Workspace;

use crate::worker::HeadlessProcess;

pub(super) struct RunningVmmService {
    pub(super) instance_id: u64,
    pub(super) cr3: u64,
    pub(super) proc: HeadlessProcess,
    pub(super) workspace: Workspace,
}

pub(in super::super) struct VmmServiceSlot {
    pub(super) elf: Option<Vec<u8>>,
    pub(in super::super) persistent: bool,
    pub(super) running: Option<RunningVmmService>,
    pub(super) sup: Ring3VmmSupervisor,
    pub(in super::super) req_scratch: Vec<u8>,
}

pub(in super::super) struct VmmCallSuccess {
    pub(in super::super) instance_id: u64,
    pub(in super::super) cr3: u64,
    pub(in super::super) status: i32,
    pub(in super::super) payload: Vec<u8>,
    pub(in super::super) cpl: u16,
    pub(in super::super) leaked_bytes: usize,
    pub(in super::super) active_grants_after: usize,
}

pub(in super::super) enum VmmCallError {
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
    },
}
