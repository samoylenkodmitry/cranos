//! A failed upload can still own the weights mapping. Only the shared driver
//! has a service to drain. Native jobs must rewind their own VRAM on drop.
use super::{BgGpuReupload, GpuUploadJob, LlmSession};
use crate::nvgpu_exec;

pub(crate) fn retire_failed_upload(mut job: GpuUploadJob, live: Option<&mut LlmSession>) {
    if !nvgpu_exec::is_shared_compute_ready() && !nvgpu_exec::is_shared_compute_lost() {
        return;
    }
    job.detach_for_async_reclaim();
    drop(job);
    let Some(leave) = nvgpu_exec::begin_teardown_shared() else {
        return;
    };
    if let Some(session) = live {
        // CPU inference still reads these weights. The session owns the close
        // until it completes or LlmSession::drop transfers it to the arena.
        session.shared_gpu_faulted = true;
        session.bg_gpu_reupload = Some(BgGpuReupload::LeavingLostCard(leave));
    } else {
        crate::mem::adopt_pending_leave_job(leave);
    }
}
