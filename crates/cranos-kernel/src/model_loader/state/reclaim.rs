use alloc::boxed::Box;
use core::cell::RefCell;

use cranos_runtime::tools_script_mload_hotpath::resolve_model_selector_index;

use crate::cpu;
use crate::ext4::DiscoveredModel;
use crate::gpu_bridge;
use crate::mem;
use crate::nvgpu_card::SharedCardOpenJob;
use crate::ui::UiShared;

use super::stages::{EarlyGpuUpload, LoadStage};

pub(in crate::model_loader) fn can_open_shared_card() -> bool {
    !crate::nvgpu_exec::is_compute_ready()
        && crate::gpu_bridge::is_card_service_ready()
        && !crate::nvgpu_card::is_shared_card_unsupported()
        && crate::gpu_bridge::is_card_link_closed()
}

pub(in crate::model_loader) fn detach_card_open(card_open: Option<Box<SharedCardOpenJob>>) {
    if let Some(job) = card_open
        && let Some(leave_job) = job.into_leave_job()
    {
        mem::adopt_pending_leave_job(leave_job);
    }
}

pub(in crate::model_loader) fn detach_early_upload(early: EarlyGpuUpload) {
    let shared_active =
        crate::nvgpu_exec::is_shared_compute_ready() || crate::nvgpu_exec::is_shared_compute_lost();
    match early {
        EarlyGpuUpload::Active(mut job) => {
            if shared_active {
                job.detach_for_async_reclaim();
            }
            drop(job);
        }
        EarlyGpuUpload::Failed(failed) => {
            if let Some(mut job) = failed.job {
                if shared_active {
                    job.detach_for_async_reclaim();
                }
                drop(job);
            }
        }
        EarlyGpuUpload::Ready(true) => {
            crate::nvgpu_llm::detach_active_for_async_unload();
        }
        EarlyGpuUpload::NotProbed { .. }
        | EarlyGpuUpload::Skipped
        | EarlyGpuUpload::Ready(false) => {}
    }
}

pub(in crate::model_loader) fn detach_stage_for_async_reclaim(stage: LoadStage) {
    let shared_active =
        crate::nvgpu_exec::is_shared_compute_ready() || crate::nvgpu_exec::is_shared_compute_lost();
    match stage {
        LoadStage::Discovering { card_open, .. } => {
            detach_card_open(card_open);
        }
        LoadStage::StreamingDisk {
            card_open,
            early_upload,
            streamer,
            ..
        } => {
            detach_card_open(card_open);
            detach_early_upload(early_upload);
            drop(streamer);
        }
        LoadStage::ParsingModel {
            card_open,
            early_upload,
            job,
            ..
        } => {
            detach_card_open(card_open);
            detach_early_upload(early_upload);
            drop(job);
        }
        LoadStage::UploadingGpu { mut job, .. } => {
            if shared_active {
                job.detach_for_async_reclaim();
            }
            drop(job);
        }
        LoadStage::ClosingLostCard { leave_job, .. } => {
            mem::adopt_pending_leave_job(leave_job);
        }
        LoadStage::ReopeningSharedCard { job, .. } => {
            if let Some(leave_job) = job.into_leave_job() {
                mem::adopt_pending_leave_job(leave_job);
            }
        }
        other => drop(other),
    }
}

// Disk streaming borrows the same UI for both progress and error reporting.
// Finish the card update here before either attach path starts the stream.
pub(in crate::model_loader) fn update_shared_card_status(shared: &RefCell<UiShared>, ready: bool) {
    let mut s = shared.borrow_mut();
    s.gpu_ready = ready;
    s.gpu_status = crate::effective_gpu_status(ready, gpu_bridge::desktop_status());
    if !ready {
        s.desktop.show_toast(
            cranos_runtime::user_message::gpu_busy_notice(),
            cpu::now_nanos(),
        );
    }
    s.notify();
}

pub(in crate::model_loader) fn resolve_model_selector(
    models: &[DiscoveredModel],
    selector: &str,
) -> Option<(usize, DiscoveredModel)> {
    let idx =
        resolve_model_selector_index(models, selector, |m| &m.title, |m| &m.filename, |m| &m.path)?;
    Some((idx, models[idx].clone()))
}
