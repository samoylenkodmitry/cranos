use alloc::rc::Rc;
use core::cell::RefCell;

use cranos_runtime::boot_profile::PreferredBackend;
use cranos_runtime::gpu_startup_policy::{
    ModelLoadGpuAction, ModelLoadGpuInputs, SharedServiceState, evaluate_model_load_gpu,
    select_gpu_startup_mode,
};
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::assign_str;

use crate::cpu;
use crate::ext4::DiscoveredModel;
use crate::gpu_bridge;
use crate::gpu_status::GpuStatus;
use crate::gsp_autostart;
use crate::iommu;
use crate::kprintln;
use crate::llm_session::LlmSession;
use crate::nvgpu::{self, GspInitJob};
use crate::nvgpu_card::SharedCardOpenJob;
use crate::power;
use crate::read_later::Look;
use crate::ui::UiShared;
use crate::vram_arbiter;

use super::super::state::{
    ActiveModelLoad, LoadStage, LoadTask, PostCloseAction, STOP_IDLE_GPU_TIMEOUT_NS,
    update_shared_card_status,
};

impl ActiveModelLoad {
    pub(in crate::model_loader) fn continue_after_arena_drain(
        &mut self,
        idx: usize,
        model: DiscoveredModel,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) {
        if task.profile.backend != PreferredBackend::Cpu
            && !crate::model_has_gpu()
            && !power::snapshot().is_hypervisor
            && nvgpu::has_supported_gpu()
        {
            if gsp_autostart::current_shared_service_state() == SharedServiceState::Idle
                && gsp_autostart::gpu_service_image_available().is_none()
            {
                let mut look = Look::new();
                look.start(gsp_autostart::probe_gpu_service_assets_later());
                task.stage = LoadStage::ProbingGpuPolicy { idx, model, look };
                self.task = Some(task);
                return;
            }
            self.apply_gpu_load_policy(idx, model, task, shared, session);
            return;
        }

        self.enter_disk_stream(idx, model, task, shared, session);
    }

    pub(in crate::model_loader) fn apply_gpu_load_policy(
        &mut self,
        idx: usize,
        model: DiscoveredModel,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) {
        let image_avail = gsp_autostart::gpu_service_image_available().unwrap_or(false);
        let capabilities = gsp_autostart::host_capabilities(image_avail);
        vram_arbiter::set_startup_gpu_mode(select_gpu_startup_mode(&capabilities));
        let inputs = ModelLoadGpuInputs {
            capabilities,
            requested_backend: task.profile.backend,
            compute_already_ready: crate::model_has_gpu(),
            native_gsp_ready: nvgpu::is_ready(),
            iommu_gpu_assigned: iommu::is_gpu_assigned(),
            direct_gpu_active: gpu_bridge::is_direct_gpu_active(),
            shared_service: gsp_autostart::current_shared_service_state(),
            shared_card_unsupported: crate::nvgpu_card::is_shared_card_unsupported(),
        };

        match evaluate_model_load_gpu(&inputs) {
            ModelLoadGpuAction::CpuOnly | ModelLoadGpuAction::UseExistingCompute => {
                self.enter_disk_stream(idx, model, task, shared, session);
            }
            ModelLoadGpuAction::AttachSharedCard => {
                kprintln!("[llm] keeping shared gpu-service; attaching shared compute worker");
                self.begin_shared_card_open(idx, model, task, shared, session);
            }
            ModelLoadGpuAction::StartSharedServiceAndAttach => {
                if gpu_bridge::prewarm_service_if_idle()
                    || matches!(
                        gpu_bridge::desktop_status(),
                        GpuStatus::Starting | GpuStatus::Venus(_)
                    )
                {
                    kprintln!(
                        "[llm] starting shared gpu-service asynchronously in parallel with model stream"
                    );
                    {
                        let mut s = shared.borrow_mut();
                        s.gpu_status = crate::effective_gpu_status(
                            crate::model_has_gpu(),
                            gpu_bridge::desktop_status(),
                        );
                        s.notify();
                    }
                    task.await_shared_service = true;
                    self.enter_disk_stream(idx, model, task, shared, session);
                } else if gpu_bridge::is_card_service_ready()
                    && !crate::nvgpu_card::is_shared_card_unsupported()
                {
                    self.begin_shared_card_open(idx, model, task, shared, session);
                } else {
                    self.enter_gsp_init(idx, model, task, shared, session);
                }
            }
            ModelLoadGpuAction::WaitSharedServiceAndAttach => {
                kprintln!("[llm] overlapping model stream with booting shared gpu-service");
                task.await_shared_service = true;
                self.enter_disk_stream(idx, model, task, shared, session);
            }
            ModelLoadGpuAction::InitNativeGsp => {
                self.enter_gsp_init(idx, model, task, shared, session);
            }
            ModelLoadGpuAction::StopIdleServiceThenInitNativeGsp => {
                match gpu_bridge::stop_idle_service(false) {
                    Ok(true) => {
                        {
                            let mut s = shared.borrow_mut();
                            if let Some(lp) = s.loading_progress.as_mut() {
                                assign_str(&mut lp.stage, "Releasing idle graphics service...");
                            }
                            s.notify();
                        }
                        task.stage = LoadStage::StoppingIdleGpuService {
                            idx,
                            model,
                            deadline_ns: cpu::now_nanos().saturating_add(STOP_IDLE_GPU_TIMEOUT_NS),
                        };
                        self.task = Some(task);
                    }
                    Err(reason) => {
                        kprintln!(
                            "[llm] keeping the graphics service: {reason}. Checking shared card..."
                        );
                        if !crate::nvgpu_exec::is_compute_ready()
                            && gpu_bridge::is_card_service_ready()
                            && !crate::nvgpu_card::is_shared_card_unsupported()
                        {
                            self.begin_shared_card_open(idx, model, task, shared, session);
                        } else {
                            let ready = crate::nvgpu_exec::is_shared_compute_ready();
                            update_shared_card_status(shared, ready);
                            self.enter_disk_stream(idx, model, task, shared, session);
                        }
                    }
                    Ok(false) => {
                        if !iommu::is_gpu_assigned() {
                            self.enter_gsp_init(idx, model, task, shared, session);
                        } else {
                            self.enter_disk_stream(idx, model, task, shared, session);
                        }
                    }
                }
            }
        }
    }

    pub(in crate::model_loader) fn begin_shared_card_open(
        &mut self,
        idx: usize,
        model: DiscoveredModel,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) {
        if !crate::nvgpu_exec::is_compute_ready()
            && gpu_bridge::is_card_service_ready()
            && !crate::nvgpu_card::is_shared_card_unsupported()
        {
            {
                let mut s = shared.borrow_mut();
                if let Some(lp) = s.loading_progress.as_mut() {
                    assign_str(&mut lp.stage, "Attaching shared graphics card...");
                }
                s.notify();
            }
            if (crate::nvgpu_exec::is_shared_compute_lost() || !gpu_bridge::is_card_link_closed())
                && let Some(leave_job) = crate::nvgpu_exec::begin_teardown_shared()
            {
                task.stage = LoadStage::ClosingLostCard {
                    leave_job,
                    after: PostCloseAction::OpenAndStream { idx, model },
                };
                self.task = Some(task);
                return;
            }
            task.stage = LoadStage::OpeningSharedCard {
                idx,
                model,
                job: SharedCardOpenJob::start(),
            };
            self.task = Some(task);
            return;
        }
        let ready = crate::nvgpu_exec::is_shared_compute_ready();
        update_shared_card_status(shared, ready);
        self.enter_disk_stream(idx, model, task, shared, session);
    }

    pub(in crate::model_loader) fn enter_gsp_init(
        &mut self,
        idx: usize,
        model: DiscoveredModel,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) {
        if nvgpu::is_ready() {
            self.enter_disk_stream(idx, model, task, shared, session);
            return;
        }
        {
            let mut s = shared.borrow_mut();
            assign_str(&mut s.gpu_status, "The graphics card starts");
            if let Some(lp) = s.loading_progress.as_mut() {
                assign_str(&mut lp.stage, "Starting graphics card...");
            }
            s.notify();
        }
        let job = GspInitJob::start();
        task.stage = LoadStage::InitializingGsp { idx, model, job };
        self.task = Some(task);
    }
}
