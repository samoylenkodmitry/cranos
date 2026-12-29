use alloc::rc::Rc;
use core::cell::RefCell;

use cranos_llm::{InferenceState, Model};
use cranos_runtime::boot_profile::PreferredBackend;
use cranos_runtime::gpu_startup_policy::SHARED_GPU_SERVICE_READY_TIMEOUT_NS;
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::assign_str;

use crate::cpu;
use crate::ext4::DiscoveredModel;
use crate::gpu_bridge;
use crate::gpu_status::GpuStatus;
use crate::iommu;
use crate::kprintln;
use crate::llm_session::{self, InitialGpuUpload, LlmSession};
use crate::mem;
use crate::nvgpu::{self, GspInitJob};
use crate::nvgpu_card::SharedCardOpenJob;
use crate::power;
use crate::ui::UiShared;

use super::super::state::{ActiveModelLoad, LoadStage, LoadTask, PostCloseAction};

impl ActiveModelLoad {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::model_loader) fn begin_reopen_shared_card(
        &mut self,
        idx: usize,
        model_meta: DiscoveredModel,
        model: Box<Model<'static>>,
        state: Box<InferenceState>,
        parse_ms: u64,
        load_ms: u64,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
    ) {
        if !gpu_bridge::is_card_link_closed()
            && let Some(leave_job) = crate::nvgpu_exec::begin_teardown_shared()
        {
            task.stage = LoadStage::ClosingLostCard {
                leave_job,
                after: PostCloseAction::ReopenAndUpload {
                    idx,
                    model_meta,
                    model,
                    state,
                    parse_ms,
                    load_ms,
                },
            };
            self.task = Some(task);
            return;
        }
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
            model,
            state,
            job: SharedCardOpenJob::start(),
            parse_ms,
            load_ms,
        };
        self.task = Some(task);
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::model_loader) fn begin_fallback_gsp_after_parse(
        &mut self,
        idx: usize,
        model_meta: DiscoveredModel,
        model: Box<Model<'static>>,
        state: Box<InferenceState>,
        parse_ms: u64,
        load_ms: u64,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
    ) {
        {
            let mut s = shared.borrow_mut();
            assign_str(&mut s.gpu_status, "The graphics card starts");
            if let Some(lp) = s.loading_progress.as_mut() {
                assign_str(&mut lp.stage, "Starting graphics card...");
            }
            s.notify();
        }
        task.stage = LoadStage::InitializingGspAfterParse {
            idx,
            model_meta,
            model,
            state,
            job: GspInitJob::start(),
            parse_ms,
            load_ms,
        };
        self.task = Some(task);
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::model_loader) fn enter_gpu_upload(
        &mut self,
        idx: usize,
        model_meta: DiscoveredModel,
        model: Box<Model<'static>>,
        state: Box<InferenceState>,
        parse_ms: u64,
        load_ms: u64,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) {
        if core::mem::take(&mut task.await_shared_service)
            && task.profile.backend != PreferredBackend::Cpu
            && !crate::model_has_gpu()
        {
            if gpu_bridge::is_card_service_ready()
                && !crate::nvgpu_card::is_shared_card_unsupported()
            {
                self.begin_reopen_shared_card(
                    idx, model_meta, model, state, parse_ms, load_ms, task, shared,
                );
                return;
            }
            if matches!(gpu_bridge::desktop_status(), GpuStatus::Starting) {
                {
                    let mut s = shared.borrow_mut();
                    if let Some(lp) = s.loading_progress.as_mut() {
                        assign_str(&mut lp.stage, "Waiting for shared graphics card...");
                    }
                    s.notify();
                }
                task.stage = LoadStage::WaitingSharedGpuService {
                    idx,
                    model_meta,
                    model,
                    state,
                    parse_ms,
                    load_ms,
                    deadline_ns: cpu::now_nanos()
                        .saturating_add(SHARED_GPU_SERVICE_READY_TIMEOUT_NS),
                };
                self.task = Some(task);
                return;
            }
            if !iommu::is_gpu_assigned()
                && !nvgpu::is_ready()
                && !power::snapshot().is_hypervisor
                && nvgpu::has_supported_gpu()
            {
                self.begin_fallback_gsp_after_parse(
                    idx, model_meta, model, state, parse_ms, load_ms, task, shared,
                );
                return;
            }
        }
        if task.profile.backend != PreferredBackend::Cpu
            && !task.shared_card_retried
            && crate::nvgpu_exec::is_shared_compute_lost()
            && let Some(leave_job) = crate::nvgpu_exec::begin_teardown_shared()
        {
            task.shared_card_retried = true;
            task.stage = LoadStage::ClosingLostCard {
                leave_job,
                after: PostCloseAction::ReopenAndUpload {
                    idx,
                    model_meta,
                    model,
                    state,
                    parse_ms,
                    load_ms,
                },
            };
            self.task = Some(task);
            return;
        }
        if task.profile.backend != PreferredBackend::Cpu
            && crate::nvgpu_exec::is_shared_compute_ready()
            && let Some(win) = mem::model_weights_window()
        {
            match crate::nvgpu_exec::with_compute(|st| {
                st.start_model_arena_ro(win.hpa(), win.bytes())
            }) {
                Ok(None) => {
                    {
                        let mut s = shared.borrow_mut();
                        if let Some(lp) = s.loading_progress.as_mut() {
                            assign_str(&mut lp.stage, "Mapping weights window to graphics card...");
                        }
                        s.notify();
                    }
                    task.stage = LoadStage::MappingWeightsWindow {
                        idx,
                        model_meta,
                        model,
                        state,
                        parse_ms,
                        load_ms,
                    };
                    self.task = Some(task);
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
        self.start_gpu_upload_job(
            idx, model_meta, model, state, parse_ms, load_ms, task, shared, session,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::model_loader) fn start_gpu_upload_job(
        &mut self,
        idx: usize,
        model_meta: DiscoveredModel,
        model: Box<Model<'static>>,
        state: Box<InferenceState>,
        parse_ms: u64,
        load_ms: u64,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) {
        match llm_session::begin_gpu_upload_for_model(&model, task.profile) {
            InitialGpuUpload::Immediate(compute) => {
                self.finish_session(
                    idx, model_meta, model, state, parse_ms, load_ms, compute, None, task, shared,
                    session,
                );
            }
            InitialGpuUpload::Job(job) => {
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
                    model,
                    state,
                    job,
                    parse_ms,
                    load_ms,
                    last_ui_ns: cpu::now_nanos(),
                };
                self.task = Some(task);
            }
        }
    }
}
