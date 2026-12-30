use alloc::boxed::Box;
use alloc::rc::Rc;
use core::cell::RefCell;

use cranos_runtime::boot_profile::PreferredBackend;
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::assign_str;
use cranos_runtime::model_load::FOREGROUND_STEP_BUDGET_NS;

use crate::cpu;
use crate::ext4::DiscoveredModel;
use crate::kprintln;
use crate::llm_session::{self, LlmSession};
use crate::mem;
use crate::nvgpu_card::SharedCardOpenJob;
use crate::nvgpu_llm::GpuUploadJob;
use crate::power;
use crate::ui::UiShared;

use super::super::super::parse_ap::ParseApJob;
use super::super::super::state::{
    ActiveModelLoad, EARLY_UPLOAD_PARSE_BUDGET_NS, EarlyGpuUpload, LoadStage, LoadTask,
    detach_card_open, detach_early_upload,
};
use super::super::gpu_setup::poll_overlapped_card_open;
use super::early_upload::step_early_upload;

pub(in crate::model_loader::poll) struct ParseModelArgs {
    pub(in crate::model_loader::poll) idx: usize,
    pub(in crate::model_loader::poll) model_meta: DiscoveredModel,
    pub(in crate::model_loader::poll) arena_phys: u64,
    pub(in crate::model_loader::poll) job: ParseApJob,
    pub(in crate::model_loader::poll) card_open: Option<Box<SharedCardOpenJob>>,
    pub(in crate::model_loader::poll) early_upload: EarlyGpuUpload,
    pub(in crate::model_loader::poll) load_ms: u64,
}

impl ActiveModelLoad {
    pub(in crate::model_loader::poll) fn poll_parsing_model(
        &mut self,
        args: ParseModelArgs,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) -> bool {
        let ParseModelArgs {
            idx,
            model_meta,
            arena_phys,
            mut job,
            mut card_open,
            mut early_upload,
            load_ms,
        } = args;
        match job.poll() {
            None => {
                let mut redraw = false;
                if card_open.is_some() {
                    redraw |= poll_overlapped_card_open(
                        &mut card_open,
                        FOREGROUND_STEP_BUDGET_NS,
                        &mut task,
                        shared,
                    );
                }
                if card_open.is_none() && matches!(early_upload, EarlyGpuUpload::Active(_)) {
                    step_early_upload(
                        &mut early_upload,
                        arena_phys,
                        model_meta.size_bytes,
                        model_meta.size_bytes,
                        task.max_seq_len,
                        task.profile.backend,
                        EARLY_UPLOAD_PARSE_BUDGET_NS,
                    );
                }
                task.stage = LoadStage::ParsingModel {
                    idx,
                    model: model_meta,
                    arena_phys,
                    job,
                    card_open,
                    early_upload,
                    load_ms,
                };
                self.task = Some(task);
                redraw
            }
            Some(Ok(parsed)) => {
                drop(job);
                if let Some(cjob) = card_open {
                    detach_early_upload(early_upload);
                    let state = parsed
                        .state
                        .unwrap_or_else(|| Box::new(parsed.model.new_state_without_dense_kv()));
                    {
                        let mut s = shared.borrow_mut();
                        if let Some(lp) = s.loading_progress.as_mut() {
                            assign_str(&mut lp.stage, "Attaching shared graphics card...");
                        }
                        s.notify();
                    }
                    task.stage = LoadStage::ReopeningSharedCard {
                        idx,
                        model_meta,
                        model: parsed.model,
                        state,
                        job: *cjob,
                        parse_ms: parsed.parse_ms,
                        load_ms,
                    };
                    self.task = Some(task);
                    return true;
                }
                match early_upload {
                    EarlyGpuUpload::Ready(ok) => {
                        let state = parsed
                            .state
                            .unwrap_or_else(|| Box::new(parsed.model.new_state_without_dense_kv()));
                        let compute = llm_session::compute_from_upload_result(Ok(ok));
                        self.finish_session(
                            idx,
                            model_meta,
                            parsed.model,
                            state,
                            parsed.parse_ms,
                            load_ms,
                            compute,
                            None,
                            task,
                            shared,
                            session,
                        );
                        return true;
                    }
                    EarlyGpuUpload::Failed(failed) => {
                        let state = parsed
                            .state
                            .unwrap_or_else(|| Box::new(parsed.model.new_state_without_dense_kv()));
                        let compute = llm_session::compute_from_upload_result(Err(failed.err));
                        self.finish_session(
                            idx,
                            model_meta,
                            parsed.model,
                            state,
                            parsed.parse_ms,
                            load_ms,
                            compute,
                            failed.job.map(GpuUploadJob::Dense),
                            task,
                            shared,
                            session,
                        );
                        return true;
                    }
                    EarlyGpuUpload::Active(upload_job) => {
                        let state = parsed
                            .state
                            .unwrap_or_else(|| Box::new(parsed.model.new_state_without_dense_kv()));
                        {
                            let mut s = shared.borrow_mut();
                            if let Some(lp) = s.loading_progress.as_mut() {
                                assign_str(&mut lp.stage, "Uploading weights to graphics card...");
                            }
                            s.notify();
                        }
                        task.stage = LoadStage::UploadingGpu {
                            idx,
                            model_meta,
                            model: parsed.model,
                            state,
                            job: GpuUploadJob::Dense(upload_job),
                            parse_ms: parsed.parse_ms,
                            load_ms,
                            last_ui_ns: cpu::now_nanos(),
                        };
                        self.task = Some(task);
                        return true;
                    }
                    EarlyGpuUpload::NotProbed { .. } | EarlyGpuUpload::Skipped => {}
                }
                if let Some(state) = parsed.state {
                    self.enter_gpu_upload(
                        idx,
                        model_meta,
                        parsed.model,
                        state,
                        parsed.parse_ms,
                        load_ms,
                        task,
                        shared,
                        session,
                    );
                } else if task.profile.backend != PreferredBackend::Cpu
                    && (crate::model_has_gpu()
                        || task.await_shared_service
                        || crate::nvgpu_exec::is_shared_compute_ready()
                        || crate::nvgpu_exec::is_shared_compute_lost()
                        || (!crate::iommu::is_gpu_assigned()
                            && !power::snapshot().is_hypervisor
                            && crate::nvgpu::has_supported_gpu()))
                {
                    let state = Box::new(parsed.model.new_state_without_dense_kv());
                    self.enter_gpu_upload(
                        idx,
                        model_meta,
                        parsed.model,
                        state,
                        parsed.parse_ms,
                        load_ms,
                        task,
                        shared,
                        session,
                    );
                } else {
                    match unsafe { mem::reserve_dense_kv_unzeroed(parsed.dense_kv_elements) } {
                        Ok(slice) => {
                            kprintln!(
                                "[llm] Dense KV cache in model arena: {} bytes",
                                core::mem::size_of_val(slice)
                            );
                            task.stage = LoadStage::ZeroingKv {
                                idx,
                                model_meta,
                                model: parsed.model,
                                slice,
                                offset: 0,
                                parse_ms: parsed.parse_ms,
                                load_ms,
                            };
                            self.task = Some(task);
                        }
                        Err(err) => {
                            drop(parsed.model);
                            self.fail_task(task, shared, &model_meta.path, err, true);
                        }
                    }
                }
                true
            }
            Some(Err(err)) => {
                detach_card_open(card_open);
                detach_early_upload(early_upload);
                drop(job);
                self.fail_task(task, shared, &model_meta.path, err, true);
                true
            }
        }
    }
}
