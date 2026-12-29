use alloc::boxed::Box;
use alloc::string::String;

use cranos_runtime::model_load::UploadPriority;

use crate::cpu;
use crate::kprintln;
use crate::nvgpu_card::{SharedCardLeaveJob, SharedCardOpenJob};
use crate::nvgpu_llm::UploadStep;

use super::super::compute::Compute;
use super::super::failed_upload::retire_failed_upload;
use super::super::types::{
    BgGpuReupload, InitialGpuUpload, LlmSession, begin_gpu_upload_for_model,
    compute_from_upload_result,
};

impl LlmSession {
    /// Returns `true` when background GPU weight re-upload can make immediate progress on Core 0
    /// without violating "windows go first" or compute pause.
    pub fn wants_bg_upload_poll(&self) -> bool {
        let Some(ref bg) = self.bg_gpu_reupload else {
            return false;
        };
        if let BgGpuReupload::OpeningCard(job) = bg {
            return job.is_leaving() || job.wants_immediate_poll();
        }
        if matches!(bg, BgGpuReupload::MappingWindow) {
            return false;
        }
        let priority = if self.is_busy() {
            UploadPriority::Foreground
        } else {
            UploadPriority::Background
        };
        let paused = crate::nvgpu_exec::is_compute_paused();
        !paused
            && !priority.should_yield(
                cpu::now_nanos(),
                crate::gpu_bridge::last_venus_present_ns(),
                paused,
            )
    }

    pub(in crate::llm_session) fn can_proactively_attach_gpu(&self) -> bool {
        if self.profile.backend == cranos_runtime::boot_profile::PreferredBackend::Cpu
            || crate::nvgpu_llm::is_active()
            || !matches!(
                self.inference.compute,
                Compute::Gpu | Compute::Released | Compute::Unavailable
            )
        {
            return false;
        }
        let native_ok = crate::nvgpu_exec::is_compute_ready()
            && !crate::iommu::is_gpu_assigned()
            && crate::gpu_bridge::desktop_status() == crate::gpu_status::GpuStatus::Native
            && crate::nvgpu_exec::with_compute(|st| Ok(st.model_arena_empty())).unwrap_or(false);
        if native_ok {
            return true;
        }
        if !self.shared_gpu_faulted && crate::nvgpu_exec::is_shared_compute_ready() {
            return crate::nvgpu_exec::with_compute(|st| Ok(st.model_arena_empty()))
                .unwrap_or(false);
        }
        !self.shared_gpu_faulted
            && !crate::nvgpu_exec::is_compute_ready()
            && crate::gpu_bridge::is_card_service_ready()
            && !crate::nvgpu_card::is_shared_card_unsupported()
    }

    pub(in crate::llm_session) fn advance_bg_gpu_reupload(&mut self, priority: UploadPriority) {
        if crate::nvgpu_exec::is_shared_compute_lost() {
            crate::nvgpu_llm::detach_active_for_async_unload();
            let leave_job = crate::nvgpu_exec::begin_teardown_shared();
            self.bg_gpu_reupload = leave_job.map(BgGpuReupload::LeavingLostCard);
            self.shared_gpu_faulted = true;
            if self.inference.compute == Compute::Gpu {
                self.inference.compute = Compute::Released;
                if !self.kv_tokens.is_empty() {
                    self.pending_gpu_kv_rebuild = true;
                }
                crate::net::set_active_model(Some(self));
            }
        }
        if self.inflight_kind.is_some() || self.cancelling.is_some() {
            return;
        }

        let now = cpu::now_nanos();
        let paused = crate::nvgpu_exec::is_compute_paused();
        let yielded = paused
            || priority.should_yield(now, crate::gpu_bridge::last_venus_present_ns(), paused);

        if self.bg_gpu_reupload.is_none() {
            if yielded || !self.can_proactively_attach_gpu() {
                return;
            }
            if self.inference.compute == Compute::Gpu && !crate::nvgpu_llm::is_active() {
                self.inference.compute = Compute::Released;
                if !self.kv_tokens.is_empty() {
                    self.pending_gpu_kv_rebuild = true;
                }
                crate::net::set_active_model(Some(self));
            }
            if crate::nvgpu_exec::is_llm_compute_ready() {
                self.begin_bg_window_or_upload();
            } else if !self.shared_gpu_faulted
                && !crate::nvgpu_exec::is_compute_ready()
                && crate::gpu_bridge::is_card_service_ready()
                && !crate::nvgpu_card::is_shared_card_unsupported()
            {
                if !crate::gpu_bridge::is_card_link_closed() {
                    self.bg_gpu_reupload = Some(BgGpuReupload::LeavingLostCard(
                        SharedCardLeaveJob::start_link_only(),
                    ));
                } else {
                    self.bg_gpu_reupload = Some(BgGpuReupload::OpeningCard(Box::new(
                        SharedCardOpenJob::start(),
                    )));
                }
            }
        }

        let Some(bg) = self.bg_gpu_reupload.take() else {
            return;
        };
        match bg {
            BgGpuReupload::LeavingLostCard(mut leave_job) => {
                if !leave_job.poll() {
                    self.bg_gpu_reupload = Some(BgGpuReupload::LeavingLostCard(leave_job));
                }
            }
            BgGpuReupload::OpeningCard(mut job) => {
                if yielded && !job.is_leaving() {
                    self.bg_gpu_reupload = Some(BgGpuReupload::OpeningCard(job));
                    return;
                }
                match job.poll(priority.step_budget_ns()) {
                    None => {
                        self.bg_gpu_reupload = Some(BgGpuReupload::OpeningCard(job));
                    }
                    Some(Ok(shared)) => {
                        if crate::nvgpu_exec::install_shared_compute(shared) {
                            self.begin_bg_window_or_upload();
                        }
                    }
                    Some(Err(err)) => {
                        kprintln!(
                            "[nvgpu-card] background shared compute attach skipped: {}",
                            err
                        );
                    }
                }
            }
            BgGpuReupload::MappingWindow => {
                if !crate::nvgpu_exec::is_shared_compute_ready() {
                    return;
                }
                match crate::nvgpu_exec::with_compute(|st| Ok(st.poll_model_arena_ro())) {
                    Ok(None) => {
                        self.bg_gpu_reupload = Some(BgGpuReupload::MappingWindow);
                    }
                    Ok(Some(Ok(_))) => {
                        self.begin_bg_weight_upload();
                    }
                    Ok(Some(Err(err))) => {
                        kprintln!(
                            "[nvgpu-card] async weights ReadWindow skipped ({}); continuing staged upload",
                            err
                        );
                        self.begin_bg_weight_upload();
                    }
                    Err(_) => {}
                }
            }
            BgGpuReupload::Uploading(mut job) => {
                if yielded {
                    self.bg_gpu_reupload = Some(BgGpuReupload::Uploading(job));
                    return;
                }
                if !crate::nvgpu_exec::is_llm_compute_ready() {
                    // Card ownership changed mid-upload; drop job cleanly (closes ReadWindow).
                    return;
                }
                match job.step(&self.model, priority.step_budget_ns()) {
                    Ok(UploadStep::Pending { .. }) => {
                        self.bg_gpu_reupload = Some(BgGpuReupload::Uploading(job));
                    }
                    Ok(UploadStep::Done(ok)) => {
                        drop(job);
                        self.finish_bg_weight_upload(Ok(ok));
                    }
                    Err(err) => {
                        retire_failed_upload(job, Some(self));
                        self.finish_bg_weight_upload(Err(err));
                    }
                }
            }
        }
    }

    /// Non-blockingly reaps any cancelled off-BSP CPU job and, while idle, advances proactive
    /// background shared-card GPU re-upload (yielding whenever Venus windows are actively drawing).
    pub fn poll_background(&mut self) {
        self.reap_cancelling();
        if !self.is_busy() {
            self.advance_bg_gpu_reupload(UploadPriority::Background);
        }
    }

    pub(in crate::llm_session) fn begin_bg_window_or_upload(&mut self) {
        if crate::nvgpu_exec::is_shared_compute_ready()
            && let Some(win) = crate::mem::model_weights_window()
        {
            match crate::nvgpu_exec::with_compute(|st| {
                st.start_model_arena_ro(win.hpa(), win.bytes())
            }) {
                Ok(None) => {
                    self.bg_gpu_reupload = Some(BgGpuReupload::MappingWindow);
                    return;
                }
                Ok(Some(_)) => {}
                Err(err) => {
                    kprintln!(
                        "[nvgpu-card] async weights ReadWindow start skipped ({}); continuing staged upload",
                        err
                    );
                }
            }
        }
        self.begin_bg_weight_upload();
    }

    pub(in crate::llm_session) fn begin_bg_weight_upload(&mut self) {
        match begin_gpu_upload_for_model(&self.model, self.profile) {
            InitialGpuUpload::Job(job) => {
                self.bg_gpu_reupload = Some(BgGpuReupload::Uploading(job));
            }
            InitialGpuUpload::Immediate(compute) => {
                if self.inference.compute != compute {
                    self.inference.compute = compute;
                    crate::net::set_active_model(Some(self));
                }
            }
        }
    }

    pub(in crate::llm_session) fn finish_bg_weight_upload(&mut self, res: Result<bool, String>) {
        let next = compute_from_upload_result(res);
        let prev = self.inference.compute;
        self.inference.compute = next;
        if next == Compute::Gpu {
            self.gpu_greedy_tok = None;
            crate::nvgpu_llm::request_reset_state();
            if !self.kv_tokens.is_empty() {
                self.pending_gpu_kv_rebuild = true;
            }
            kprintln!(
                "[llm] background GPU re-upload ready ({})",
                self.inference.current().0
            );
        }
        if next != prev {
            crate::net::set_active_model(Some(self));
        }
    }
}
