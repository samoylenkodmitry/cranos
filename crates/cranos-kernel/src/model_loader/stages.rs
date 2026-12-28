use alloc::rc::Rc;
use alloc::string::String;
use core::cell::RefCell;

use cranos_llm::{InferenceState, Model};
use cranos_runtime::boot_profile::{BootProfile, PreferredBackend};
use cranos_runtime::gpu_startup_policy::{
    ModelLoadGpuAction, ModelLoadGpuInputs, SHARED_GPU_SERVICE_READY_TIMEOUT_NS,
    SharedServiceState, evaluate_model_load_gpu, select_gpu_startup_mode,
};
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::assign_str;
use cranos_runtime::tools_script_mload_hotpath::{
    write_dev_error_json_into, write_gguf_activation_failed_into, write_model_loaded_json_into,
};

use crate::cpu;
use crate::ext4::DiscoveredModel;
use crate::gpu_bridge;
use crate::gpu_status::GpuStatus;
use crate::gsp_autostart;
use crate::iommu;
use crate::kprintln;
use crate::llm_session::{self, Compute, InitialGpuUpload, LlmSession, PerfMetrics, SessionPhase};
use crate::mem;
use crate::model_stream::DiskModelStreamer;
use crate::net::{self, HttpClient};
use crate::nvgpu::{self, GspInitJob};
use crate::nvgpu_card::SharedCardOpenJob;
use crate::nvgpu_llm::GpuUploadJob;
use crate::power;
use crate::read_later::Look;
use crate::ui::{ModelLoadProgress, UiShared};
use crate::vram_arbiter;

use super::state::{
    ActiveModelLoad, LoadProfile, LoadStage, LoadTask, PostCloseAction, STOP_IDLE_GPU_TIMEOUT_NS,
    detach_stage_for_async_reclaim, update_shared_card_status,
};

impl ActiveModelLoad {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn begin_with_resolved_model(
        &mut self,
        idx: usize,
        model: DiscoveredModel,
        max_seq_len: usize,
        profile: BootProfile,
        http_client: Option<HttpClient>,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) {
        let title = if model.title.is_empty() {
            model.filename.clone()
        } else {
            model.title.clone()
        };
        {
            let mut s = shared.borrow_mut();
            s.queued_prompt.cancel();
            net::set_queued_prompt_pending(false);
            s.load_error = None;
            s.loading_progress = Some(ModelLoadProgress {
                title,
                path: model.display_path(),
                done_bytes: 0,
                total_bytes: model.size_bytes,
                mb_per_sec: 0,
                stage: String::from("Preparing model load (Esc to cancel)"),
            });
            s.notify();
        }

        let task = LoadTask {
            max_seq_len,
            profile,
            http_client,
            arena_acquired: false,
            shared_card_retried: false,
            await_shared_service: false,
            load_prof: LoadProfile::new(cpu::now_nanos()),
            stage: LoadStage::Empty,
        };

        // Detach any previously active session and kick off non-blocking GPU/arena reclaim BEFORE
        // choosing the GPU load policy so model switches get a clean shared compute context and
        // never reuse Model Arena pages while GPU DMA mappings are still draining.
        if let Some(mut prev) = session.take() {
            prev.stop();
            drop(prev);
            let _ = mem::begin_release_model_arena();
            net::set_active_model(None);
            net::record_model_unloaded();
            vram_arbiter::set_llm_loaded(false);
            let mut s = shared.borrow_mut();
            crate::apply_session_summary(&mut s.sys, None);
            s.active_model_idx = None;
            s.gpu_ready = crate::model_has_gpu();
            s.gpu_status = crate::effective_gpu_status(s.gpu_ready, gpu_bridge::desktop_status());
            s.messages.clear();
            s.perf = PerfMetrics::default();
            s.phase = SessionPhase::Idle;
            s.notify();
        }

        if mem::is_model_arena_release_pending() {
            {
                let mut s = shared.borrow_mut();
                if let Some(lp) = s.loading_progress.as_mut() {
                    assign_str(&mut lp.stage, "Finishing previous GPU unload...");
                }
                s.notify();
            }
            let mut task = task;
            task.stage = LoadStage::DrainingPreviousArena { idx, model };
            self.task = Some(task);
            return;
        }

        self.continue_after_arena_drain(idx, model, task, shared, session);
    }

    pub(super) fn continue_after_arena_drain(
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

    pub(super) fn apply_gpu_load_policy(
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

    pub(super) fn begin_shared_card_open(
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

    pub(super) fn enter_gsp_init(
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

    pub(super) fn enter_disk_stream(
        &mut self,
        idx: usize,
        model: DiscoveredModel,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) {
        // Drop previous session and reclaim the 2 MiB-aligned physical Model Arena first.
        if let Some(mut prev) = session.take() {
            prev.stop();
            drop(prev);
            let _ = mem::begin_release_model_arena();
            net::set_active_model(None);
            net::record_model_unloaded();
            vram_arbiter::set_llm_loaded(false);
            let mut s = shared.borrow_mut();
            crate::apply_session_summary(&mut s.sys, None);
            s.active_model_idx = None;
            s.messages.clear();
            s.perf = PerfMetrics::default();
            s.phase = SessionPhase::Idle;
        }
        if mem::is_model_arena_release_pending() {
            {
                let mut s = shared.borrow_mut();
                if let Some(lp) = s.loading_progress.as_mut() {
                    assign_str(&mut lp.stage, "Finishing previous GPU unload...");
                }
                s.notify();
            }
            task.stage = LoadStage::DrainingPreviousArena { idx, model };
            self.task = Some(task);
            return;
        }

        let arena_phys = match mem::acquire_model_arena(model.size_bytes as usize) {
            Ok(p) => p,
            Err(err) => {
                kprintln!("[llm] Model arena error for {}: {}", model.path, err);
                self.fail_task(task, shared, &model.path, err, false);
                return;
            }
        };
        task.arena_acquired = true;

        let t_start = cpu::now_nanos();
        {
            let mut s = shared.borrow_mut();
            if let Some(lp) = s.loading_progress.as_mut() {
                lp.done_bytes = 0;
                lp.total_bytes = model.size_bytes;
                lp.mb_per_sec = 0;
                assign_str(
                    &mut lp.stage,
                    "Streaming model via async NVMe DMA (Esc to cancel)",
                );
            }
            s.notify();
        }
        kprintln!(
            "[llm] Streaming {} ({} MiB) -> arena {:#x}...",
            model.display_path(),
            model.size_bytes / (1024 * 1024),
            arena_phys
        );
        power::tick(true);
        let streamer = unsafe { DiskModelStreamer::start(model.clone(), arena_phys) };
        task.stage = LoadStage::StreamingDisk {
            idx,
            model,
            arena_phys,
            streamer,
            t_start,
            last_ui_ns: t_start,
        };
        self.task = Some(task);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn begin_reopen_shared_card(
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
    pub(super) fn begin_fallback_gsp_after_parse(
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
    pub(super) fn enter_gpu_upload(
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
    pub(super) fn start_gpu_upload_job(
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_session(
        &mut self,
        idx: usize,
        model_meta: DiscoveredModel,
        model: Box<Model<'static>>,
        state: Box<InferenceState>,
        parse_ms: u64,
        load_ms: u64,
        compute: Compute,
        failed_upload: Option<GpuUploadJob>,
        task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) {
        let mut result = LlmSession::from_parts(model, state, parse_ms, task.profile, compute);
        if let Some(job) = failed_upload {
            llm_session::retire_failed_upload(job, result.as_mut().ok());
        }
        match result {
            Ok(sess) => {
                task.load_prof.log(sess.model_name(), "ok");
                net::set_model_loading(false);
                kprintln!(
                    "[MODEL_LOADED] name='{}' size_mib={} load_ms={} parse_ms={}",
                    sess.model_name(),
                    sess.model_size_mib(),
                    load_ms,
                    sess.parse_ms
                );
                let http_body = task.http_client.map(|_| {
                    let inf_json = net::inference_json(Some(sess.inference()));
                    let mut body =
                        String::with_capacity(96 + sess.model_name().len() + inf_json.len());
                    write_model_loaded_json_into(
                        &mut body,
                        idx,
                        sess.model_name(),
                        sess.model_size_mib(),
                        sess.parse_ms,
                        &inf_json,
                    );
                    body
                });
                let queued = {
                    let mut s = shared.borrow_mut();
                    crate::activate_session(&mut s, &sess, Some(idx), task.profile);
                    s.gpu_ready = crate::model_has_gpu();
                    s.gpu_status =
                        crate::effective_gpu_status(s.gpu_ready, gpu_bridge::desktop_status());
                    if task.profile.open_chat {
                        crate::show_chat(&mut s);
                    }
                    let prompt = s.queued_prompt.take_ready();
                    net::set_queued_prompt_pending(false);
                    prompt
                };
                *session = Some(sess);
                if let (Some(client), Some(body)) = (task.http_client, http_body) {
                    client.answer(&body);
                }
                if let Some(prompt) = queued {
                    let (max_tok, preserved_draft) = {
                        let mut s = shared.borrow_mut();
                        (s.max_gen_tokens, core::mem::take(&mut s.draft))
                    };
                    crate::start_prompt(shared, session, prompt, false, false, max_tok);
                    if !preserved_draft.is_empty() {
                        let mut s = shared.borrow_mut();
                        s.draft = preserved_draft;
                        s.notify();
                    }
                }
            }
            Err(err) => {
                self.fail_task(task, shared, &model_meta.path, err, true);
            }
        }
    }

    pub(super) fn fail_task(
        &mut self,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        model_path: &str,
        err: &str,
        prefix_activation: bool,
    ) {
        task.load_prof.log(model_path, "err");
        let old_stage = core::mem::replace(&mut task.stage, LoadStage::Empty);
        detach_stage_for_async_reclaim(old_stage);
        if task.arena_acquired || mem::is_model_arena_release_pending() {
            let _ = mem::begin_release_model_arena();
        }
        net::set_model_loading(false);
        let cancelled = err == "Model load cancelled";
        net::cancel_pending_api_prompt(err);
        net::set_queued_prompt_pending(false);
        net::record_boot_recovery(err, cancelled);
        let ui_msg = if prefix_activation {
            kprintln!("[llm] GGUF activation failed for {}: {}", model_path, err);
            let mut msg = String::with_capacity(24 + err.len());
            write_gguf_activation_failed_into(&mut msg, err);
            msg
        } else {
            kprintln!("[llm] Model stream stopped for {}: {}", model_path, err);
            String::from(err)
        };
        let http_body = task.http_client.map(|_| {
            let mut body = String::with_capacity(32 + ui_msg.len());
            write_dev_error_json_into(&mut body, &ui_msg);
            body
        });
        {
            let mut s = shared.borrow_mut();
            s.queued_prompt.cancel();
            s.load_error = Some(ui_msg);
            s.loading_progress = None;
            s.notify();
        }
        if let (Some(client), Some(body)) = (task.http_client, http_body) {
            client.answer_status("500 Internal Server Error", &body);
        }
    }
}
