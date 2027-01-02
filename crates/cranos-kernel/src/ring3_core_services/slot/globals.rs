use core::sync::atomic::AtomicU64;

use cranos_runtime::ring3_services::{ChunkedGpuSubmitter, CoreRing3ServiceKind, GpuChunkPolicy};

use crate::sync::SpinMutex;
use crate::{sandbox, smp};

pub(in crate::ring3_core_services) const FAULT_TIMEOUT_PROBE_NS: u64 = 50_000_000;

pub(super) static NEXT_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);
pub(super) static NEXT_SVC_REQ_ID: AtomicU64 = AtomicU64::new(1);
pub(in crate::ring3_core_services) static NEXT_GPU_JOB_ID: AtomicU64 = AtomicU64::new(1);

// HTTP parser stays persistent by default so steady-state HTTP traffic incurs 0 page allocations.
pub(in crate::ring3_core_services) static HTTP_SVC: SpinMutex<super::types::ServiceSlot> =
    SpinMutex::new(super::types::ServiceSlot::new(
        CoreRing3ServiceKind::Http,
        true,
    ));
pub(in crate::ring3_core_services) static XAPIAN_SVC: SpinMutex<super::types::ServiceSlot> =
    SpinMutex::new(super::types::ServiceSlot::new(
        CoreRing3ServiceKind::Xapian,
        false,
    ));
pub(in crate::ring3_core_services) static QWEN_SVC: SpinMutex<super::types::ServiceSlot> =
    SpinMutex::new(super::types::ServiceSlot::new(
        CoreRing3ServiceKind::Qwen,
        false,
    ));
pub(in crate::ring3_core_services) static GPU_SUBMITTER: SpinMutex<ChunkedGpuSubmitter> =
    SpinMutex::new(ChunkedGpuSubmitter::new(GpuChunkPolicy {
        max_work_units_per_chunk: 8,
        max_chunk_deadline_us: 8_000,
        max_total_work_units: 4096,
        max_inflight_chunks: 1,
        interactive_yield_every_chunk: true,
    }));

#[inline]
pub(crate) fn ring3_ready() -> bool {
    smp::lapic_timer_ready() && sandbox::process_ready()
}
