use alloc::rc::Rc;
use core::cell::RefCell;

use cranos_runtime::model_load::FOREGROUND_STEP_BUDGET_NS;
use cranos_runtime::tool_json_hotpath::write_gpu_upload_progress_into;

use crate::cpu;
use crate::kprintln;
use crate::llm_session::{self, LlmSession};
use crate::nvgpu_llm::{GpuUploadJob, UploadStep};
use crate::power;
use crate::ui::UiShared;

use super::super::state::{
    ActiveModelLoad, LoadStage, LoadTask, PostCloseAction, UI_PROGRESS_INTERVAL_NS,
};
use super::gpu_reopen::PostParseModel;

impl ActiveModelLoad {
    fn retry_or_start_gpu_upload(
        &mut self,
        post: PostParseModel,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) {
        if !task.shared_card_retried
            && crate::nvgpu_exec::is_shared_compute_lost()
            && let Some(leave_job) = crate::nvgpu_exec::begin_teardown_shared()
        {
            task.shared_card_retried = true;
            task.stage = LoadStage::ClosingLostCard {
                leave_job,
                after: PostCloseAction::ReopenAndUpload {
                    idx: post.idx,
                    model_meta: post.model_meta,
                    model: post.model,
                    state: post.state,
                    parse_ms: post.parse_ms,
                    load_ms: post.load_ms,
                },
            };
            self.task = Some(task);
        } else {
            self.start_gpu_upload_job(
                post.idx,
                post.model_meta,
                post.model,
                post.state,
                post.parse_ms,
                post.load_ms,
                task,
                shared,
                session,
            );
        }
    }

    pub(super) fn poll_mapping_weights_window(
        &mut self,
        post: PostParseModel,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) -> bool {
        if !crate::nvgpu_exec::is_shared_compute_ready() {
            self.retry_or_start_gpu_upload(post, task, shared, session);
            return true;
        }
        match crate::nvgpu_exec::with_compute(|st| Ok(st.poll_model_arena_ro())) {
            Ok(None) => {
                task.stage = LoadStage::MappingWeightsWindow {
                    idx: post.idx,
                    model_meta: post.model_meta,
                    model: post.model,
                    state: post.state,
                    parse_ms: post.parse_ms,
                    load_ms: post.load_ms,
                };
                self.task = Some(task);
                false
            }
            Ok(Some(res)) => {
                if let Err(err) = res {
                    kprintln!(
                        "[nvgpu-card] async weights ReadWindow skipped ({}); continuing staged upload",
                        err
                    );
                    self.retry_or_start_gpu_upload(post, task, shared, session);
                    return true;
                }
                self.start_gpu_upload_job(
                    post.idx,
                    post.model_meta,
                    post.model,
                    post.state,
                    post.parse_ms,
                    post.load_ms,
                    task,
                    shared,
                    session,
                );
                true
            }
            Err(_) => {
                self.start_gpu_upload_job(
                    post.idx,
                    post.model_meta,
                    post.model,
                    post.state,
                    post.parse_ms,
                    post.load_ms,
                    task,
                    shared,
                    session,
                );
                true
            }
        }
    }

    pub(super) fn poll_uploading_gpu(
        &mut self,
        post: PostParseModel,
        mut job: GpuUploadJob,
        mut last_ui_ns: u64,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) -> bool {
        match job.step(&post.model, FOREGROUND_STEP_BUDGET_NS) {
            Ok(UploadStep::Pending { done, total }) => {
                let mut redraw = false;
                let now = cpu::now_nanos();
                if now.saturating_sub(last_ui_ns) >= UI_PROGRESS_INTERVAL_NS {
                    last_ui_ns = now;
                    let mut s = shared.borrow_mut();
                    if let Some(lp) = s.loading_progress.as_mut() {
                        write_gpu_upload_progress_into(&mut lp.stage, done, total);
                    }
                    s.thermal_pill = power::format_header_pill();
                    s.notify();
                    redraw = true;
                }
                task.stage = LoadStage::UploadingGpu {
                    idx: post.idx,
                    model_meta: post.model_meta,
                    model: post.model,
                    state: post.state,
                    job,
                    parse_ms: post.parse_ms,
                    load_ms: post.load_ms,
                    last_ui_ns,
                };
                self.task = Some(task);
                redraw
            }
            Ok(UploadStep::Done(ok)) => {
                drop(job);
                let compute = llm_session::compute_from_upload_result(Ok(ok));
                self.finish_session(
                    post.idx,
                    post.model_meta,
                    post.model,
                    post.state,
                    post.parse_ms,
                    post.load_ms,
                    compute,
                    None,
                    task,
                    shared,
                    session,
                );
                true
            }
            Err(err) => {
                let compute = llm_session::compute_from_upload_result(Err(err));
                self.finish_session(
                    post.idx,
                    post.model_meta,
                    post.model,
                    post.state,
                    post.parse_ms,
                    post.load_ms,
                    compute,
                    Some(job),
                    task,
                    shared,
                    session,
                );
                true
            }
        }
    }
}
