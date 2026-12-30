use alloc::boxed::Box;

use cranos_runtime::boot_profile::PreferredBackend;

use crate::nvgpu_llm::UploadStep;

use super::super::super::state::{EarlyGpuUpload, EarlyGpuUploadError};

pub(super) fn step_early_upload(
    early: &mut EarlyGpuUpload,
    arena_phys: u64,
    total_bytes: u64,
    ready_bytes: u64,
    max_seq_len: usize,
    backend: PreferredBackend,
    budget_ns: u64,
) {
    if let EarlyGpuUpload::NotProbed { last_probe_ready } = early {
        if backend == PreferredBackend::Cpu {
            *early = EarlyGpuUpload::Skipped;
            return;
        }
        if !crate::nvgpu_exec::is_llm_compute_ready() {
            return;
        }
        let min_probe = (64 * 1024u64).min(total_bytes);
        if ready_bytes < min_probe
            || (ready_bytes < total_bytes
                && ready_bytes < last_probe_ready.saturating_add(512 * 1024))
        {
            return;
        }
        *last_probe_ready = ready_bytes;
        let prefix =
            unsafe { core::slice::from_raw_parts(arena_phys as *const u8, ready_bytes as usize) };
        match cranos_llm::stream_plan::probe_dense_q8_stream_plan(
            prefix,
            total_bytes as usize,
            max_seq_len,
        ) {
            Ok(None) => return,
            Ok(Some(None)) | Err(_) => {
                *early = EarlyGpuUpload::Skipped;
                return;
            }
            Ok(Some(Some(plan))) => match crate::nvgpu_llm::begin_streaming_upload(plan) {
                Ok(Some(job)) => *early = EarlyGpuUpload::Active(job),
                Ok(None) => {
                    *early = EarlyGpuUpload::Skipped;
                    return;
                }
                Err(err) => {
                    *early =
                        EarlyGpuUpload::Failed(Box::new(EarlyGpuUploadError { job: None, err }));
                    return;
                }
            },
        }
    }
    if let EarlyGpuUpload::Active(job) = early {
        match job.step_streaming(ready_bytes, budget_ns) {
            Ok(UploadStep::Pending { .. }) => {}
            Ok(UploadStep::Done(ok)) => {
                *early = EarlyGpuUpload::Ready(ok);
            }
            Err(err) => {
                let prev = core::mem::replace(early, EarlyGpuUpload::Skipped);
                let failed_job = match prev {
                    EarlyGpuUpload::Active(j) => Some(j),
                    _ => None,
                };
                *early = EarlyGpuUpload::Failed(Box::new(EarlyGpuUploadError {
                    job: failed_job,
                    err,
                }));
            }
        }
    }
}
