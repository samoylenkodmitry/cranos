use alloc::boxed::Box;
use alloc::string::String;

use cranos_llm::Model;
use cranos_llm::stream_plan::DenseQ8StreamPlan;

use crate::nvgpu_exec;

use super::super::clear_active_for_reupload;
use super::types::{DenseUploadJob, UploadStep};

/// Unified incremental GPU weight uploader for both dense `Q8_0` and hybrid `Qwen4Exp` models.
pub enum GpuUploadJob {
    Dense(Box<DenseUploadJob>),
    Qwen4(Box<crate::nvgpu_qwen4::Qwen4UploadJob>),
}

impl GpuUploadJob {
    /// True while awaiting an asynchronous GPU-service `CardTake`/`CardGive` RPC reply.
    pub fn is_waiting_card_rpc(&self) -> bool {
        match self {
            Self::Dense(job) => job.is_waiting_card_rpc(),
            Self::Qwen4(job) => job.is_waiting_card_rpc(),
        }
    }

    /// Suppresses synchronous shared-card teardown in `Drop` when the caller hands cleanup
    /// to asynchronous `mem::begin_release_model_arena`.
    pub fn detach_for_async_reclaim(&mut self) {
        match self {
            Self::Dense(job) => job.detach_for_async_reclaim(),
            Self::Qwen4(job) => job.detach_for_async_reclaim(),
        }
    }

    pub fn step(&mut self, model: &Model<'_>, budget_ns: u64) -> Result<UploadStep, String> {
        match self {
            Self::Dense(job) => job.step(model, budget_ns),
            Self::Qwen4(job) => {
                let q4 = model
                    .qwen4exp()
                    .ok_or_else(|| String::from("qwen4exp model missing during upload"))?;
                job.step(q4, budget_ns)
            }
        }
    }
}

/// Begins an incremental GPU weight upload for `model`, returning `Ok(None)` when GPU compute
/// is unavailable or the model architecture/quantization stays on CPU.
pub fn begin_upload(model: &Model<'_>) -> Result<Option<GpuUploadJob>, String> {
    clear_active_for_reupload();
    if !nvgpu_exec::is_llm_compute_ready() {
        return Ok(None);
    }
    if let Some(q4) = model.qwen4exp() {
        return Ok(crate::nvgpu_qwen4::begin_upload(q4)?.map(GpuUploadJob::Qwen4));
    }
    Ok(DenseUploadJob::start(model)?.map(GpuUploadJob::Dense))
}

/// Begins an overlapped streaming GPU upload from a probed GGUF header plan while the model file
/// is still streaming from NVMe into the model arena.
pub fn begin_streaming_upload(
    plan: DenseQ8StreamPlan,
) -> Result<Option<Box<DenseUploadJob>>, String> {
    clear_active_for_reupload();
    if !nvgpu_exec::is_llm_compute_ready() {
        return Ok(None);
    }
    Ok(Some(DenseUploadJob::start_streaming(plan)?))
}

/// Uploads and compiles the hardware-chained QMD graph for a supported GPU model synchronously.
pub fn try_load_model(model: &Model<'_>) -> Result<bool, String> {
    let Some(mut job) = begin_upload(model)? else {
        return Ok(false);
    };
    loop {
        match job.step(model, 50_000_000)? {
            UploadStep::Pending { .. } => {
                if job.is_waiting_card_rpc() {
                    crate::tools::tick_gpu_service_once();
                }
                crate::fb::pump_live_mid_inference();
            }
            UploadStep::Done(ok) => return Ok(ok),
        }
    }
}
