use core::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, AtomicUsize};

pub(in super::super) const MAX_WORKERS: usize = 64;

pub(in super::super) struct DedicatedSlot {
    pub(in super::super) gate: cranos_runtime::ap_service::DedicatedApGate,
    pub(in super::super) fn_ptr: AtomicUsize,
    pub(in super::super) ctx_ptr: AtomicPtr<()>,
}

impl DedicatedSlot {
    const fn new() -> Self {
        Self {
            gate: cranos_runtime::ap_service::DedicatedApGate::new(),
            fn_ptr: AtomicUsize::new(0),
            ctx_ptr: AtomicPtr::new(core::ptr::null_mut()),
        }
    }
}

/// Handle to one reserved physical AP core running outside `parallel_run`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApHandle {
    pub slot: usize,
    pub apic_id: u32,
}

pub(in super::super) static DEDICATED_SLOTS: [DedicatedSlot; MAX_WORKERS] =
    [const { DedicatedSlot::new() }; MAX_WORKERS];

pub(in super::super) type WorkFn = fn(worker_id: usize, total_workers: usize, ctx: *const ());

#[repr(align(64))]
pub(in super::super) struct WorkDispatch {
    pub(in super::super) epoch: AtomicU64,
    pub(in super::super) active_workers: AtomicUsize,
    pub(in super::super) fn_ptr: AtomicUsize,
    pub(in super::super) ctx_ptr: AtomicPtr<()>,
    pub(in super::super) background: AtomicUsize,
    // Per-slot packed `(epoch << 8) | worker_rank` assignments written with `Release` before
    // `epoch` advances so sparse non-contiguous free cores participate with zero epoch-skew races.
    pub(in super::super) slot_assignments: [AtomicU64; MAX_WORKERS],
}

#[repr(align(64))]
pub(in super::super) struct DoneCounter {
    pub(in super::super) count: AtomicU32,
}

pub(in super::super) static DISPATCH: WorkDispatch = WorkDispatch {
    epoch: AtomicU64::new(0),
    active_workers: AtomicUsize::new(1),
    fn_ptr: AtomicUsize::new(0),
    ctx_ptr: AtomicPtr::new(core::ptr::null_mut()),
    background: AtomicUsize::new(0),
    slot_assignments: [const { AtomicU64::new(0) }; MAX_WORKERS],
};

pub(in super::super) static DONE: DoneCounter = DoneCounter {
    count: AtomicU32::new(0),
};
