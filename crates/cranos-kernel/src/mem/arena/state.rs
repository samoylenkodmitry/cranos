use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};

use cranos_runtime::model_arena_reclaim::ModelArenaReclaimCoordinator;

use crate::sync::SpinMutex;

pub(in crate::mem) static MODEL_ARENA_BASE: AtomicU64 = AtomicU64::new(0);
pub(in crate::mem) static MODEL_ARENA_CAP: AtomicUsize = AtomicUsize::new(0);
pub(in crate::mem) static MODEL_ARENA_USED: AtomicUsize = AtomicUsize::new(0);
pub(super) static MODEL_WEIGHTS_BASE: AtomicU64 = AtomicU64::new(0);
pub(super) static MODEL_WEIGHTS_BYTES: AtomicUsize = AtomicUsize::new(0);
pub(super) static MODEL_ARENA_HELD_UNQUARANTINED: AtomicBool = AtomicBool::new(false);
pub(super) static MODEL_ARENA_RELEASE_PENDING: AtomicBool = AtomicBool::new(false);

pub(super) struct PendingArenaReclaim {
    pub(super) coord: ModelArenaReclaimCoordinator,
    pub(super) leave_job: crate::nvgpu_card::SharedCardLeaveJob,
    pub(super) started_ns: u64,
}

pub(super) static PENDING_ARENA_RECLAIM: SpinMutex<Option<PendingArenaReclaim>> =
    SpinMutex::new(None);
