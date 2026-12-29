use alloc::rc::Rc;
use alloc::string::String;
use core::cell::RefCell;

use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::assign_str;
use cranos_runtime::model_load::FOREGROUND_STEP_BUDGET_NS;
use cranos_runtime::tools_script_mload_hotpath::write_gpu_start_failed_toast_into;

use crate::cpu;
use crate::ext4::DiscoveredModel;
use crate::gpu_bridge;
use crate::iommu;
use crate::kprintln;
use crate::llm_session::LlmSession;
use crate::nvgpu::GspInitJob;
use crate::nvgpu_card::{SharedCardLeaveJob, SharedCardOpenJob};
use crate::ui::UiShared;

use super::super::state::{
    ActiveModelLoad, LoadStage, LoadTask, PostCloseAction, update_shared_card_status,
};

pub(super) fn apply_gsp_init_result(shared: &Rc<RefCell<UiShared>>, res: Result<String, String>) {
    match res {
        Ok(msg) => {
            #[cfg(feature = "wgpu-custom")]
            crate::wgpu_custom::reset_gr_fault();
            kprintln!("[nvgpu] {}", msg);
            let mut s = shared.borrow_mut();
            s.gpu_ready = true;
            s.gpu_status = crate::effective_gpu_status(true, gpu_bridge::desktop_status());
            s.load_error = None;
            s.notify();
        }
        Err(e) => {
            kprintln!("[nvgpu] init skipped/failed: {}", e);
            let mut s = shared.borrow_mut();
            s.gpu_ready = false;
            assign_str(&mut s.gpu_status, "The graphics card did not start");
            let mut toast = String::with_capacity(64 + e.len());
            write_gpu_start_failed_toast_into(&mut toast, &e);
            s.desktop.show_toast(toast, cpu::now_nanos());
            s.load_error = Some(e);
            s.notify();
        }
    }
}

fn can_open_shared_card() -> bool {
    !crate::nvgpu_exec::is_compute_ready()
        && crate::gpu_bridge::is_card_service_ready()
        && !crate::nvgpu_card::is_shared_card_unsupported()
        && crate::gpu_bridge::is_card_link_closed()
}

impl ActiveModelLoad {
    pub(super) fn poll_stopping_idle_gpu(
        &mut self,
        idx: usize,
        model: DiscoveredModel,
        deadline_ns: u64,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) -> bool {
        if !iommu::is_gpu_assigned() {
            self.enter_gsp_init(idx, model, task, shared, session);
            true
        } else if cpu::now_nanos() >= deadline_ns {
            let msg = cranos_runtime::user_message::gpu_busy_notice();
            {
                let mut s = shared.borrow_mut();
                s.gpu_ready = false;
                s.gpu_status = crate::effective_gpu_status(false, gpu_bridge::desktop_status());
                s.desktop.show_toast(msg.clone(), cpu::now_nanos());
                s.load_error = Some(msg);
                s.notify();
            }
            self.enter_disk_stream(idx, model, task, shared, session);
            true
        } else {
            task.stage = LoadStage::StoppingIdleGpuService {
                idx,
                model,
                deadline_ns,
            };
            self.task = Some(task);
            false
        }
    }

    pub(super) fn poll_init_gsp(
        &mut self,
        idx: usize,
        model: DiscoveredModel,
        mut job: GspInitJob,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) -> bool {
        let Some(res) = job.poll() else {
            task.stage = LoadStage::InitializingGsp { idx, model, job };
            self.task = Some(task);
            return false;
        };
        apply_gsp_init_result(shared, res);
        self.enter_disk_stream(idx, model, task, shared, session);
        true
    }

    pub(super) fn poll_closing_lost_card(
        &mut self,
        mut leave_job: SharedCardLeaveJob,
        after: PostCloseAction,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) -> bool {
        if !leave_job.poll() {
            task.stage = LoadStage::ClosingLostCard { leave_job, after };
            self.task = Some(task);
            return false;
        }
        match after {
            PostCloseAction::OpenAndStream { idx, model } => {
                if can_open_shared_card() {
                    task.stage = LoadStage::OpeningSharedCard {
                        idx,
                        model,
                        job: SharedCardOpenJob::start(),
                    };
                    self.task = Some(task);
                } else {
                    self.enter_disk_stream(idx, model, task, shared, session);
                }
            }
            PostCloseAction::ReopenAndUpload {
                idx,
                model_meta,
                model,
                state,
                parse_ms,
                load_ms,
            } => {
                if can_open_shared_card() {
                    {
                        let mut s = shared.borrow_mut();
                        if let Some(lp) = s.loading_progress.as_mut() {
                            assign_str(&mut lp.stage, "Reconnecting shared graphics card...");
                        }
                        s.notify();
                    }
                    task.stage = LoadStage::ReopeningSharedCard {
                        idx,
                        model_meta,
                        model,
                        state,
                        job: SharedCardOpenJob::start(),
                        parse_ms,
                        load_ms,
                    };
                    self.task = Some(task);
                } else {
                    self.start_gpu_upload_job(
                        idx, model_meta, model, state, parse_ms, load_ms, task, shared, session,
                    );
                }
            }
        }
        true
    }

    pub(super) fn poll_opening_shared_card(
        &mut self,
        idx: usize,
        model: DiscoveredModel,
        mut job: SharedCardOpenJob,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) -> bool {
        let Some(res) = job.poll(FOREGROUND_STEP_BUDGET_NS) else {
            task.stage = LoadStage::OpeningSharedCard { idx, model, job };
            self.task = Some(task);
            return false;
        };
        let ready = match res {
            Ok(shared_card) => crate::nvgpu_exec::install_shared_compute(shared_card),
            Err(err) => {
                kprintln!("[nvgpu-card] shared compute attach skipped: {}", err);
                false
            }
        };
        kprintln!("[llm] shared graphics card attach complete: ready={ready}");
        update_shared_card_status(shared, ready);
        self.enter_disk_stream(idx, model, task, shared, session);
        true
    }
}
