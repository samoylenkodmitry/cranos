use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_llm::{InferenceState, Model};
use cranos_runtime::boot_profile::BootProfile;
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::assign_option_str;
use cranos_runtime::tools_script_mload_hotpath::{
    resolve_model_selector_index, write_dev_error_json_into, write_model_not_found_json_into,
};

use crate::cpu;
use crate::ext4::{self, DiscoveredModel};
use crate::fb;
use crate::gpu_bridge;
use crate::input;
use crate::kprintln;
use crate::llm_session::LlmSession;
use crate::mem;
use crate::model_stream::DiskModelStreamer;
use crate::net::{self, HttpClient};
use crate::nvgpu::GspInitJob;
use crate::nvgpu_card::{SharedCardLeaveJob, SharedCardOpenJob};
use crate::nvgpu_llm::GpuUploadJob;
use crate::nvme;
use crate::read_later::Look;
use crate::tools;
use crate::ui::{ModelLoadProgress, UiShared};

use super::parse_ap::ParseApJob;

pub(super) const STOP_IDLE_GPU_TIMEOUT_NS: u64 = 2_500_000_000;
pub(super) const UI_PROGRESS_INTERVAL_NS: u64 = 50_000_000;
pub(super) const KV_ZERO_CHUNK_ELEMS: usize = 2_097_152; // 4 MiB of f16 (u16) per sub-step
pub(super) const KV_ZERO_STEP_BUDGET_NS: u64 = 3_000_000;

pub(super) enum PostCloseAction {
    OpenAndStream {
        idx: usize,
        model: DiscoveredModel,
    },
    ReopenAndUpload {
        idx: usize,
        model_meta: DiscoveredModel,
        model: Box<Model<'static>>,
        state: Box<InferenceState>,
        parse_ms: u64,
        load_ms: u64,
    },
}

#[derive(Default)]
pub(super) struct LoadProfile {
    pub(super) started_ns: u64,
    pub(super) max_pass_us: u64,
    pub(super) max_stage: &'static str,
    pub(super) gpu_init_us: u64,
    pub(super) card_open_us: u64,
    pub(super) stream_us: u64,
    pub(super) parse_us: u64,
    pub(super) zkv_us: u64,
    pub(super) map_win_us: u64,
    pub(super) upload_us: u64,
}

impl LoadProfile {
    pub(super) fn new(now_ns: u64) -> Self {
        Self {
            started_ns: now_ns,
            max_stage: "none",
            ..Self::default()
        }
    }

    pub(super) fn record(&mut self, stage: &'static str, dt_ns: u64) {
        let us = dt_ns / 1_000;
        if us > self.max_pass_us {
            self.max_pass_us = us;
            self.max_stage = stage;
        }
        match stage {
            "init_gsp"
            | "init_gsp_after_parse"
            | "stop_idle_gpu"
            | "probe_gpu_policy"
            | "wait_shared_gpu" => self.gpu_init_us += us,
            "open_card" | "close_lost_card" | "reopen_card" | "drain_prev_arena" => {
                self.card_open_us += us
            }
            "stream_disk" => self.stream_us += us,
            "parse" => self.parse_us += us,
            "zero_kv" => self.zkv_us += us,
            "map_window" => self.map_win_us += us,
            "upload_gpu" => self.upload_us += us,
            _ => {}
        }
    }

    pub(super) fn log(&self, label: &str, outcome: &str) {
        let wall_ms = cpu::now_nanos().saturating_sub(self.started_ns) / 1_000_000;
        kprintln!(
            "[llm-load-profile] model='{}' outcome={} wall_ms={} max_pass_us={} max_stage={} gpu_init_ms={} card_ms={} stream_ms={} parse_ms={} zkv_ms={} map_ms={} upload_ms={}",
            label,
            outcome,
            wall_ms,
            self.max_pass_us,
            self.max_stage,
            self.gpu_init_us / 1_000,
            self.card_open_us / 1_000,
            self.stream_us / 1_000,
            self.parse_us / 1_000,
            self.zkv_us / 1_000,
            self.map_win_us / 1_000,
            self.upload_us / 1_000,
        );
    }
}

pub(super) enum LoadStage {
    Discovering {
        look: Look<Vec<DiscoveredModel>>,
        selector: String,
    },
    DrainingPreviousArena {
        idx: usize,
        model: DiscoveredModel,
    },
    ProbingGpuPolicy {
        idx: usize,
        model: DiscoveredModel,
        look: Look<bool>,
    },
    StoppingIdleGpuService {
        idx: usize,
        model: DiscoveredModel,
        deadline_ns: u64,
    },
    InitializingGsp {
        idx: usize,
        model: DiscoveredModel,
        job: GspInitJob,
    },
    ClosingLostCard {
        leave_job: SharedCardLeaveJob,
        after: PostCloseAction,
    },
    OpeningSharedCard {
        idx: usize,
        model: DiscoveredModel,
        job: SharedCardOpenJob,
    },
    StreamingDisk {
        idx: usize,
        model: DiscoveredModel,
        arena_phys: u64,
        streamer: DiskModelStreamer,
        t_start: u64,
        last_ui_ns: u64,
    },
    ParsingModel {
        idx: usize,
        model: DiscoveredModel,
        job: ParseApJob,
        load_ms: u64,
    },
    ZeroingKv {
        idx: usize,
        model_meta: DiscoveredModel,
        model: Box<Model<'static>>,
        slice: &'static mut [u16],
        offset: usize,
        parse_ms: u64,
        load_ms: u64,
    },
    WaitingSharedGpuService {
        idx: usize,
        model_meta: DiscoveredModel,
        model: Box<Model<'static>>,
        state: Box<InferenceState>,
        parse_ms: u64,
        load_ms: u64,
        deadline_ns: u64,
    },
    InitializingGspAfterParse {
        idx: usize,
        model_meta: DiscoveredModel,
        model: Box<Model<'static>>,
        state: Box<InferenceState>,
        job: GspInitJob,
        parse_ms: u64,
        load_ms: u64,
    },
    ReopeningSharedCard {
        idx: usize,
        model_meta: DiscoveredModel,
        model: Box<Model<'static>>,
        state: Box<InferenceState>,
        job: SharedCardOpenJob,
        parse_ms: u64,
        load_ms: u64,
    },
    UploadingGpu {
        idx: usize,
        model_meta: DiscoveredModel,
        model: Box<Model<'static>>,
        state: Box<InferenceState>,
        job: GpuUploadJob,
        parse_ms: u64,
        load_ms: u64,
        last_ui_ns: u64,
    },
    MappingWeightsWindow {
        idx: usize,
        model_meta: DiscoveredModel,
        model: Box<Model<'static>>,
        state: Box<InferenceState>,
        parse_ms: u64,
        load_ms: u64,
    },
    Empty,
}

impl LoadStage {
    pub(super) fn label(&self) -> &'static str {
        match self {
            Self::Discovering { .. } => "discover",
            Self::DrainingPreviousArena { .. } => "drain_prev_arena",
            Self::ProbingGpuPolicy { .. } => "probe_gpu_policy",
            Self::StoppingIdleGpuService { .. } => "stop_idle_gpu",
            Self::InitializingGsp { .. } => "init_gsp",
            Self::ClosingLostCard { .. } => "close_lost_card",
            Self::OpeningSharedCard { .. } => "open_card",
            Self::StreamingDisk { .. } => "stream_disk",
            Self::ParsingModel { .. } => "parse",
            Self::ZeroingKv { .. } => "zero_kv",
            Self::WaitingSharedGpuService { .. } => "wait_shared_gpu",
            Self::InitializingGspAfterParse { .. } => "init_gsp_after_parse",
            Self::ReopeningSharedCard { .. } => "reopen_card",
            Self::MappingWeightsWindow { .. } => "map_window",
            Self::UploadingGpu { .. } => "upload_gpu",
            Self::Empty => "empty",
        }
    }
}

pub(super) struct LoadTask {
    pub(super) max_seq_len: usize,
    pub(super) profile: BootProfile,
    pub(super) http_client: Option<HttpClient>,
    pub(super) arena_acquired: bool,
    pub(super) shared_card_retried: bool,
    pub(super) await_shared_service: bool,
    pub(super) load_prof: LoadProfile,
    pub(super) stage: LoadStage,
}

pub(super) static MODELS_SCANNING: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);
pub(super) static MODELS_SCANNED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);
pub(super) static MODELS_OFF_UI_SCANS: core::sync::atomic::AtomicU64 =
    core::sync::atomic::AtomicU64::new(0);

/// Records that GGUF model discovery completed during boot startup.
pub fn note_models_scanned_at_boot() {
    MODELS_SCANNED.store(true, core::sync::atomic::Ordering::Release);
}

/// Returns `true` once GGUF model discovery has populated the catalog.
pub fn is_models_scanned() -> bool {
    MODELS_SCANNED.load(core::sync::atomic::Ordering::Acquire)
}

/// Returns `true` while an off-UI-thread GGUF discovery scan is running.
pub fn is_models_scanning() -> bool {
    MODELS_SCANNING.load(core::sync::atomic::Ordering::Acquire)
}

/// Returns the total number of completed off-UI-thread GGUF discovery scans.
pub fn models_off_ui_scan_count() -> u64 {
    MODELS_OFF_UI_SCANS.load(core::sync::atomic::Ordering::Acquire)
}

/// Main-loop orchestrator for non-blocking model loads and model-list rescans.
pub struct ActiveModelLoad {
    pub(super) task: Option<LoadTask>,
    pub(super) rescan: Option<Look<Vec<DiscoveredModel>>>,
    pub(super) http_list_waiters: Vec<HttpClient>,
}

impl ActiveModelLoad {
    pub fn new() -> Self {
        Self {
            task: None,
            rescan: None,
            http_list_waiters: Vec::new(),
        }
    }

    pub fn is_active(&self) -> bool {
        self.task.is_some()
    }

    /// Returns `true` while an off-UI-thread GGUF discovery scan is currently in flight.
    pub fn is_scanning_models(&self) -> bool {
        self.rescan.is_some()
            || matches!(
                self.task.as_ref().map(|t| &t.stage),
                Some(LoadStage::Discovering { .. })
            )
    }

    /// True when the active stage can make immediate progress on Core 0 without sleeping for an AP.
    pub fn wants_immediate_poll(&self) -> bool {
        match self.task.as_ref().map(|t| &t.stage) {
            Some(LoadStage::StreamingDisk { .. } | LoadStage::ZeroingKv { .. }) => true,
            Some(LoadStage::UploadingGpu { job, .. }) => !job.is_waiting_card_rpc(),
            Some(
                LoadStage::OpeningSharedCard { job, .. }
                | LoadStage::ReopeningSharedCard { job, .. },
            ) => job.wants_immediate_poll(),
            _ => false,
        }
    }

    /// Starts a non-blocking model-list rescan (`UiAction::RescanModels`).
    pub fn start_rescan(&mut self) {
        if self.rescan.is_some() {
            return;
        }
        MODELS_SCANNING.store(true, core::sync::atomic::Ordering::Release);
        let mut look = Look::new();
        look.start(ext4::discover_models_later());
        self.rescan = Some(look);
    }

    /// Answers `GET /models` off the UI thread, reusing cached results when `!rescan` and already
    /// scanned or coalescing onto one asynchronous `ext4::discover_models_later()` background task.
    pub fn start_http_list(
        &mut self,
        conn_idx: usize,
        rescan: bool,
        shared: &Rc<RefCell<UiShared>>,
    ) {
        let Some(client) = HttpClient::new(conn_idx) else {
            return;
        };
        if !rescan && shared.borrow().models_scanned {
            let body = net::format_models_list_json(&shared.borrow().discovered_models);
            client.answer(&body);
            return;
        }
        self.http_list_waiters.push(client);
        self.start_rescan();
    }

    /// Starts a non-blocking model load triggered from the desktop UI.
    pub fn start_ui(
        &mut self,
        idx: usize,
        max_seq_len: usize,
        profile: BootProfile,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) {
        self.cancel(shared, "Model load cancelled");
        let Some(model) = shared.borrow().discovered_models.get(idx).cloned() else {
            return;
        };
        input::clear_live_cancel();
        net::set_model_loading(true);
        self.begin_with_resolved_model(idx, model, max_seq_len, profile, None, shared, session);
    }

    /// Starts a non-blocking model load triggered by `POST /models/load`.
    pub fn start_http(
        &mut self,
        conn_idx: usize,
        selector: String,
        max_seq_len: usize,
        profile: BootProfile,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) {
        self.cancel(shared, "Superseded by new model load");
        let http_client = HttpClient::new(conn_idx);
        input::clear_live_cancel();
        net::set_model_loading(true);

        if !shared.borrow().models_scanned {
            {
                let mut s = shared.borrow_mut();
                s.queued_prompt.cancel();
                net::set_queued_prompt_pending(false);
                s.load_error = None;
                s.loading_progress = Some(ModelLoadProgress {
                    title: selector.clone(),
                    path: String::from("Scanning storage volumes..."),
                    done_bytes: 0,
                    total_bytes: 0,
                    mb_per_sec: 0,
                    stage: String::from("Scanning disks for models..."),
                });
                s.notify();
            }
            MODELS_SCANNING.store(true, core::sync::atomic::Ordering::Release);
            let mut look = Look::new();
            look.start(ext4::discover_models_later());
            self.task = Some(LoadTask {
                max_seq_len,
                profile,
                http_client,
                arena_acquired: false,
                shared_card_retried: false,
                await_shared_service: false,
                load_prof: LoadProfile::new(cpu::now_nanos()),
                stage: LoadStage::Discovering { look, selector },
            });
            return;
        }

        let resolved = {
            let s = shared.borrow();
            resolve_model_selector(&s.discovered_models, &selector)
        };
        match resolved {
            Some((idx, model)) => {
                self.begin_with_resolved_model(
                    idx,
                    model,
                    max_seq_len,
                    profile,
                    http_client,
                    shared,
                    session,
                );
            }
            None => {
                net::set_model_loading(false);
                if let Some(client) = http_client {
                    let mut body = String::with_capacity(48 + selector.len());
                    write_model_not_found_json_into(&mut body, &selector);
                    client.answer_status("404 Not Found", &body);
                }
            }
        }
    }

    /// Runs a boot-time `BootModelPlan::Discovered` load to completion through the same state
    /// machine before `[CRANOS_READY]` is emitted.
    #[allow(clippy::too_many_arguments)]
    pub fn run_boot_to_completion(
        idx: usize,
        max_seq_len: usize,
        profile: BootProfile,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
        ui: &mut crate::CranposeHost,
        hw_fb: &mut fb::Framebuffer,
        show_cursor: bool,
    ) {
        let mut loader = Self::new();
        loader.start_ui(idx, max_seq_len, profile, shared, session);
        crate::render_cranpose_frame(ui, hw_fb, show_cursor);
        while loader.is_active() {
            cpu::poll_rate();
            crate::ps2::poll();
            crate::xhci::poll();
            crate::i2c_hid::poll();
            input::poll_serial();
            nvme::background::poll();
            let _ = tools::poll_guest();
            fb::pump_live_mid_inference();
            if loader.poll(shared, session) {
                crate::render_cranpose_frame(ui, hw_fb, show_cursor);
            }
            if !loader.wants_immediate_poll() && loader.is_active() {
                cpu::busy_wait_us(200);
            }
        }
        crate::render_cranpose_frame(ui, hw_fb, show_cursor);
    }

    /// Cancels any active model load, joining APs and draining disk copies before initiating
    /// non-blocking GPU teardown and Model Arena reclaim.
    pub fn cancel(&mut self, shared: &Rc<RefCell<UiShared>>, reason: &str) -> bool {
        let Some(mut task) = self.task.take() else {
            return false;
        };
        // Detach and drop the active stage BEFORE releasing the model arena so DiskModelStreamer,
        // ParseApJob, GpuUploadJob, Model, and InferenceState never access freed RAM, without
        // blocking Core 0 on shared-card teardown RPCs.
        let closing_window = matches!(task.stage, LoadStage::MappingWeightsWindow { .. });
        task.load_prof.log(reason, "cancel");
        let old_stage = core::mem::replace(&mut task.stage, LoadStage::Empty);
        detach_stage_for_async_reclaim(old_stage);
        if closing_window || task.arena_acquired || mem::is_model_arena_release_pending() {
            let _ = mem::begin_release_model_arena();
        }
        net::set_model_loading(false);
        let cancelled = reason == "Model load cancelled";
        net::cancel_pending_api_prompt(reason);
        net::set_queued_prompt_pending(false);
        net::record_boot_recovery(reason, cancelled);
        kprintln!("[llm] Model load stopped: {}", reason);
        {
            let mut s = shared.borrow_mut();
            s.queued_prompt.cancel();
            assign_option_str(&mut s.load_error, reason);
            s.loading_progress = None;
            s.notify();
        }
        if let Some(client) = task.http_client {
            let mut body = String::with_capacity(32 + reason.len());
            write_dev_error_json_into(&mut body, reason);
            client.answer_status("500 Internal Server Error", &body);
        }
        true
    }
}

pub(super) fn detach_stage_for_async_reclaim(stage: LoadStage) {
    let shared_active =
        crate::nvgpu_exec::is_shared_compute_ready() || crate::nvgpu_exec::is_shared_compute_lost();
    match stage {
        LoadStage::UploadingGpu { mut job, .. } => {
            if shared_active {
                job.detach_for_async_reclaim();
            }
            drop(job);
        }
        LoadStage::ClosingLostCard { leave_job, .. } => {
            mem::adopt_pending_leave_job(leave_job);
        }
        LoadStage::OpeningSharedCard { job, .. } | LoadStage::ReopeningSharedCard { job, .. } => {
            if let Some(leave_job) = job.into_leave_job() {
                mem::adopt_pending_leave_job(leave_job);
            }
        }
        other => drop(other),
    }
}

// Disk streaming borrows the same UI for both progress and error reporting.
// Finish the card update here before either attach path starts the stream.
pub(super) fn update_shared_card_status(shared: &RefCell<UiShared>, ready: bool) {
    let mut s = shared.borrow_mut();
    s.gpu_ready = ready;
    s.gpu_status = crate::effective_gpu_status(ready, gpu_bridge::desktop_status());
    if !ready {
        s.desktop.show_toast(
            cranos_runtime::user_message::gpu_busy_notice(),
            cpu::now_nanos(),
        );
    }
    s.notify();
}

pub(super) fn resolve_model_selector(
    models: &[DiscoveredModel],
    selector: &str,
) -> Option<(usize, DiscoveredModel)> {
    let idx =
        resolve_model_selector_index(models, selector, |m| &m.title, |m| &m.filename, |m| &m.path)?;
    Some((idx, models[idx].clone()))
}
