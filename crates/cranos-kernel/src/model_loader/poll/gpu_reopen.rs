use alloc::boxed::Box;
use alloc::rc::Rc;
use core::cell::RefCell;

use cranos_llm::{InferenceState, Model};
use cranos_runtime::model_load::FOREGROUND_STEP_BUDGET_NS;

use crate::cpu;
use crate::ext4::DiscoveredModel;
use crate::gpu_bridge;
use crate::gpu_status::GpuStatus;
use crate::iommu;
use crate::kprintln;
use crate::llm_session::LlmSession;
use crate::nvgpu::{self, GspInitJob};
use crate::nvgpu_card::SharedCardOpenJob;
use crate::power;
use crate::ui::UiShared;

use super::super::state::{ActiveModelLoad, LoadStage, LoadTask};
use super::gpu_setup::apply_gsp_init_result;

pub(super) struct PostParseModel {
    pub(super) idx: usize,
    pub(super) model_meta: DiscoveredModel,
    pub(super) model: Box<Model<'static>>,
    pub(super) state: Box<InferenceState>,
    pub(super) parse_ms: u64,
    pub(super) load_ms: u64,
}

impl ActiveModelLoad {
    pub(super) fn poll_waiting_shared_gpu(
        &mut self,
        post: PostParseModel,
        deadline_ns: u64,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) -> bool {
        if gpu_bridge::is_card_service_ready() && !crate::nvgpu_card::is_shared_card_unsupported() {
            self.begin_reopen_shared_card(
                post.idx,
                post.model_meta,
                post.model,
                post.state,
                post.parse_ms,
                post.load_ms,
                task,
                shared,
            );
            return true;
        }
        if !matches!(gpu_bridge::desktop_status(), GpuStatus::Starting)
            || cpu::now_nanos() >= deadline_ns
        {
            kprintln!(
                "[llm] shared graphics service did not become ready during load; checking native GSP fallback"
            );
            if !iommu::is_gpu_assigned()
                && !nvgpu::is_ready()
                && !power::snapshot().is_hypervisor
                && nvgpu::has_supported_gpu()
            {
                self.begin_fallback_gsp_after_parse(
                    post.idx,
                    post.model_meta,
                    post.model,
                    post.state,
                    post.parse_ms,
                    post.load_ms,
                    task,
                    shared,
                );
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
            return true;
        }
        task.stage = LoadStage::WaitingSharedGpuService {
            idx: post.idx,
            model_meta: post.model_meta,
            model: post.model,
            state: post.state,
            parse_ms: post.parse_ms,
            load_ms: post.load_ms,
            deadline_ns,
        };
        self.task = Some(task);
        false
    }

    pub(super) fn poll_init_gsp_after_parse(
        &mut self,
        post: PostParseModel,
        mut job: GspInitJob,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) -> bool {
        let Some(res) = job.poll() else {
            task.stage = LoadStage::InitializingGspAfterParse {
                idx: post.idx,
                model_meta: post.model_meta,
                model: post.model,
                state: post.state,
                job,
                parse_ms: post.parse_ms,
                load_ms: post.load_ms,
            };
            self.task = Some(task);
            return false;
        };
        apply_gsp_init_result(shared, res);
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

    pub(super) fn poll_reopening_shared_card(
        &mut self,
        post: PostParseModel,
        mut job: SharedCardOpenJob,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) -> bool {
        let Some(res) = job.poll(FOREGROUND_STEP_BUDGET_NS) else {
            task.stage = LoadStage::ReopeningSharedCard {
                idx: post.idx,
                model_meta: post.model_meta,
                model: post.model,
                state: post.state,
                job,
                parse_ms: post.parse_ms,
                load_ms: post.load_ms,
            };
            self.task = Some(task);
            return false;
        };
        let ready = match res {
            Ok(shared_card) => crate::nvgpu_exec::install_shared_compute(shared_card),
            Err(err) => {
                kprintln!("[nvgpu-card] shared compute reopen skipped: {}", err);
                false
            }
        };
        kprintln!("[llm] shared graphics card reopen complete: ready={ready}");
        {
            let mut s = shared.borrow_mut();
            s.gpu_ready = ready;
            s.gpu_status = crate::effective_gpu_status(ready, gpu_bridge::desktop_status());
            s.notify();
        }
        self.enter_gpu_upload(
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
