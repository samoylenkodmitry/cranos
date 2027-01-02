use alloc::boxed::Box;
use alloc::string::String;

use cranos_llm::{InferenceState, Model};

use crate::kprintln;
use crate::nvgpu_card::{SharedCardLeaveJob, SharedCardOpenJob};
use crate::nvgpu_llm::GpuUploadJob;

use super::super::compute::Compute;

/// Parsed GGUF model plus optional non-dense state built off Core 0 before GPU weight upload.
pub struct ParsedModel {
    pub model: Box<Model<'static>>,
    pub state: Option<Box<InferenceState>>,
    pub dense_kv_elements: usize,
    pub parse_ms: u64,
}

/// Initial GPU upload decision returned by [`begin_gpu_upload_for_model`].
pub enum InitialGpuUpload {
    Immediate(Compute),
    Job(GpuUploadJob),
}

pub(crate) fn begin_gpu_upload_for_model(
    model: &Model<'_>,
    profile: cranos_runtime::boot_profile::BootProfile,
) -> InitialGpuUpload {
    if profile.backend == cranos_runtime::boot_profile::PreferredBackend::Cpu {
        return InitialGpuUpload::Immediate(Compute::CpuOnly);
    }
    if !crate::nvgpu_exec::is_llm_compute_ready() {
        return InitialGpuUpload::Immediate(Compute::Unavailable);
    }
    match crate::nvgpu_llm::begin_upload(model) {
        Ok(Some(job)) => InitialGpuUpload::Job(job),
        Ok(None) => InitialGpuUpload::Immediate(Compute::Unsupported),
        Err(err) => {
            kprintln!("[nvgpu-llm] upload start failed: {}", err);
            InitialGpuUpload::Immediate(Compute::UploadFailed)
        }
    }
}

pub(crate) fn compute_from_upload_result(res: Result<bool, String>) -> Compute {
    match res {
        Ok(true) => Compute::Gpu,
        Ok(false) => Compute::Unsupported,
        Err(err) => {
            kprintln!("[nvgpu-llm] upload failed: {}", err);
            Compute::UploadFailed
        }
    }
}

pub(in crate::llm_session) fn upload_model(model: &Model<'_>) -> Compute {
    compute_from_upload_result(crate::nvgpu_llm::try_load_model(model))
}

pub(in crate::llm_session) enum BgGpuReupload {
    LeavingLostCard(SharedCardLeaveJob),
    OpeningCard(Box<SharedCardOpenJob>),
    MappingWindow,
    Uploading(GpuUploadJob),
}
