//! Non-blocking bare-metal model loader and model-list rescan orchestrator (`#415`).
//!
//! Replaces the old synchronous `load_discovered_model` stall with a main-loop state machine:
//! 1. Optional async model discovery (`read_later`) for HTTP requests before the first scan.
//! 2. Capability-based GPU ownership selection (`cranos_runtime::gpu_startup_policy`): keeps an
//!    active/idle `gpu-service` running for shared-card LLM compute (never tearing it down unless
//!    explicitly forced to native-only mode or unsupported) and overlaps `gpu-service` startup with
//!    NVMe streaming on >= 16 GiB hosts, while keeping bare-metal native GSP first-class otherwise.
//! 3. Non-blocking native GSP bring-up (`nvgpu::GspInitJob`: `read_later` firmware + AP HW init)
//!    or non-blocking shared-card attach (`SharedCardOpenJob`).
//! 4. Pipelined NVMe Queue #2 + AP-memcpy streaming (`model_stream::DiskModelStreamer`).
//! 5. Off-BSP GGUF parsing on a dedicated AP core (`ParseApJob`).
//! 6. Incremental dense KV cache zeroing (`mem::reserve_dense_kv_unzeroed`).
//! 7. Stepped GPU weight upload (`nvgpu_llm::GpuUploadJob`, `<= 6 ms` per desktop pass).

use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_llm::{InferenceState, Model};
use cranos_runtime::boot_profile::{BootProfile, PreferredBackend};
use cranos_runtime::gpu_startup_policy::{
    ModelLoadGpuAction, ModelLoadGpuInputs, SHARED_GPU_SERVICE_READY_TIMEOUT_NS,
    SharedServiceState, evaluate_model_load_gpu, select_gpu_startup_mode,
};
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::{assign_option_str, assign_str};
use cranos_runtime::model_load::FOREGROUND_STEP_BUDGET_NS;
use cranos_runtime::tool_json_hotpath::write_gpu_upload_progress_into;
use cranos_runtime::tools_script_mload_hotpath::{
    resolve_model_selector_index, write_dev_error_json_into, write_gguf_activation_failed_into,
    write_gpu_start_failed_toast_into, write_model_loaded_json_into,
    write_model_not_found_json_into,
};

use crate::cpu;
use crate::ext4::{self, DiscoveredModel};
use crate::fb;
use crate::gpu_bridge;
use crate::gpu_status::GpuStatus;
use crate::gsp_autostart;
use crate::input;
use crate::iommu;
use crate::kprintln;
use crate::llm_session::{
    self, Compute, InitialGpuUpload, LlmSession, ParsedModel, PerfMetrics, SessionPhase,
};
use crate::mem;
use crate::model_stream::DiskModelStreamer;
use crate::net::{self, HttpClient};
use crate::nvgpu::{self, GspInitJob};
use crate::nvgpu_card::{SharedCardLeaveJob, SharedCardOpenJob};
use crate::nvgpu_llm::{GpuUploadJob, UploadStep};
use crate::nvme;
use crate::power;
use crate::read_later::Look;
use crate::smp::{self, ApHandle};
use crate::tools;
use crate::ui::{ModelLoadProgress, UiShared};
use crate::vram_arbiter;

const STOP_IDLE_GPU_TIMEOUT_NS: u64 = 2_500_000_000;
const UI_PROGRESS_INTERVAL_NS: u64 = 50_000_000;
const KV_ZERO_CHUNK_ELEMS: usize = 2_097_152; // 4 MiB of f16 (u16) per sub-step
const KV_ZERO_STEP_BUDGET_NS: u64 = 3_000_000;

struct ParsePayload {
    phys_addr: u64,
    size: u64,
    max_seq_len: usize,
    result: Option<Result<ParsedModel, &'static str>>,
    finished: AtomicBool,
}

// SAFETY: `phys_addr..phys_addr+size` points to the exclusively owned model arena which stays
// alive and immutable until `ParseApJob` finishes or is dropped (`Drop` joins the AP first).
unsafe impl Send for ParsePayload {}
unsafe impl Sync for ParsePayload {}

extern "C" fn parse_ap_entry(ctx: *mut ()) {
    let payload = unsafe { &mut *(ctx as *mut ParsePayload) };
    let res = unsafe {
        LlmSession::parse_from_phys(payload.phys_addr, payload.size, payload.max_seq_len)
    };
    payload.result = Some(res);
    payload.finished.store(true, Ordering::Release);
    smp::wake_bsp();
}

enum ParseApPhase {
    Reclaiming {
        phys_addr: u64,
        size: u64,
        max_seq_len: usize,
        ap_look: Look<Option<ApHandle>>,
    },
    Running {
        handle: ApHandle,
        payload: Box<ParsePayload>,
    },
    Done(Option<Result<ParsedModel, &'static str>>),
}

struct ParseApJob {
    phase: ParseApPhase,
}

unsafe fn launch_parse_with_ap(
    phys_addr: u64,
    size: u64,
    max_seq_len: usize,
    handle: Option<ApHandle>,
) -> ParseApPhase {
    if let Some(handle) = handle {
        let mut payload = Box::new(ParsePayload {
            phys_addr,
            size,
            max_seq_len,
            result: None,
            finished: AtomicBool::new(false),
        });
        let ptr = (&mut *payload) as *mut ParsePayload as *mut ();
        unsafe { smp::start_dedicated_aps(&[(handle, parse_ap_entry, ptr)]) };
        ParseApPhase::Running { handle, payload }
    } else {
        kprintln!(
            "[llm] warn: ParseApJob running synchronously on BSP (physical_cores={}, avail_dedicated_aps={})",
            smp::physical_cores(),
            smp::available_dedicated_aps(),
        );
        let res = unsafe { LlmSession::parse_from_phys(phys_addr, size, max_seq_len) };
        ParseApPhase::Done(Some(res))
    }
}

impl ParseApJob {
    unsafe fn start(phys_addr: u64, size: u64, max_seq_len: usize) -> Self {
        if smp::physical_cores() >= 2 && smp::lapic_timer_ready() {
            let mut ap_look = Look::new();
            ap_look.start(async {
                let _claim = crate::svm_smp::reclaim_pool_aps_for_dedicated(1).await;
                smp::alloc_dedicated_ap()
            });
            if let Some(handle) = ap_look.poll() {
                Self {
                    phase: unsafe { launch_parse_with_ap(phys_addr, size, max_seq_len, handle) },
                }
            } else {
                Self {
                    phase: ParseApPhase::Reclaiming {
                        phys_addr,
                        size,
                        max_seq_len,
                        ap_look,
                    },
                }
            }
        } else {
            Self {
                phase: unsafe { launch_parse_with_ap(phys_addr, size, max_seq_len, None) },
            }
        }
    }

    fn poll(&mut self) -> Option<Result<ParsedModel, &'static str>> {
        match &mut self.phase {
            ParseApPhase::Done(res) => res.take(),
            ParseApPhase::Reclaiming {
                phys_addr,
                size,
                max_seq_len,
                ap_look,
            } => {
                let handle = ap_look.poll()?;
                let (pa, sz, msl) = (*phys_addr, *size, *max_seq_len);
                self.phase = unsafe { launch_parse_with_ap(pa, sz, msl, handle) };
                if let ParseApPhase::Done(res) = &mut self.phase {
                    res.take()
                } else {
                    None
                }
            }
            ParseApPhase::Running { handle, payload } => {
                if !payload.finished.load(Ordering::Acquire) || !smp::is_ap_done(*handle) {
                    return None;
                }
                let h = *handle;
                let res = payload
                    .result
                    .take()
                    .unwrap_or(Err("model parse AP aborted"));
                smp::release_dedicated_ap_handle(h);
                self.phase = ParseApPhase::Done(None);
                Some(res)
            }
        }
    }
}

impl Drop for ParseApJob {
    fn drop(&mut self) {
        if let ParseApPhase::Running { handle, payload } = &mut self.phase {
            while !payload.finished.load(Ordering::Acquire) || !smp::is_ap_done(*handle) {
                core::hint::spin_loop();
            }
            smp::release_dedicated_ap_handle(*handle);
        }
    }
}

enum PostCloseAction {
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
struct LoadProfile {
    started_ns: u64,
    max_pass_us: u64,
    max_stage: &'static str,
    gpu_init_us: u64,
    card_open_us: u64,
    stream_us: u64,
    parse_us: u64,
    zkv_us: u64,
    map_win_us: u64,
    upload_us: u64,
}

impl LoadProfile {
    fn new(now_ns: u64) -> Self {
        Self {
            started_ns: now_ns,
            max_stage: "none",
            ..Self::default()
        }
    }

    fn record(&mut self, stage: &'static str, dt_ns: u64) {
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

    fn log(&self, label: &str, outcome: &str) {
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

enum LoadStage {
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
    fn label(&self) -> &'static str {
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

struct LoadTask {
    max_seq_len: usize,
    profile: BootProfile,
    http_client: Option<HttpClient>,
    arena_acquired: bool,
    shared_card_retried: bool,
    await_shared_service: bool,
    load_prof: LoadProfile,
    stage: LoadStage,
}

static MODELS_SCANNING: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
static MODELS_SCANNED: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
static MODELS_OFF_UI_SCANS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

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
    task: Option<LoadTask>,
    rescan: Option<Look<Vec<DiscoveredModel>>>,
    http_list_waiters: Vec<HttpClient>,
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

    /// Advances active model discovery, loading, parsing, KV zeroing, and GPU upload by one
    /// bounded desktop pass. Returns `true` when UI state changed and should be redrawn.
    pub fn poll(
        &mut self,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) -> bool {
        let mut redraw = false;

        if let Some(look) = self.rescan.as_mut()
            && let Some(models) = look.poll()
        {
            self.rescan = None;
            MODELS_SCANNING.store(
                matches!(
                    self.task.as_ref().map(|t| &t.stage),
                    Some(LoadStage::Discovering { .. })
                ),
                core::sync::atomic::Ordering::Release,
            );
            MODELS_SCANNED.store(true, core::sync::atomic::Ordering::Release);
            MODELS_OFF_UI_SCANS.fetch_add(1, core::sync::atomic::Ordering::AcqRel);
            {
                let mut s = shared.borrow_mut();
                s.discovered_models = models;
                s.models_scanned = true;
                s.load_error = None;
                s.notify();
            }
            if !self.http_list_waiters.is_empty() {
                let body = net::format_models_list_json(&shared.borrow().discovered_models);
                for client in self.http_list_waiters.drain(..) {
                    client.answer(&body);
                }
            }
            redraw = true;
        }

        if input::take_live_cancel() && self.task.is_some() {
            self.cancel(shared, "Model load cancelled");
            return true;
        }

        let Some(mut task) = self.task.take() else {
            return redraw;
        };
        let stage_label = task.stage.label();
        let pass_t0 = cpu::now_nanos();
        let stage = core::mem::replace(&mut task.stage, LoadStage::Empty);
        match stage {
            LoadStage::Empty => {}
            LoadStage::Discovering { mut look, selector } => {
                if let Some(models) = look.poll() {
                    MODELS_SCANNING
                        .store(self.rescan.is_some(), core::sync::atomic::Ordering::Release);
                    MODELS_SCANNED.store(true, core::sync::atomic::Ordering::Release);
                    MODELS_OFF_UI_SCANS.fetch_add(1, core::sync::atomic::Ordering::AcqRel);
                    let resolved = resolve_model_selector(&models, &selector);
                    {
                        let mut s = shared.borrow_mut();
                        s.discovered_models = models;
                        s.models_scanned = true;
                        s.notify();
                    }
                    if !self.http_list_waiters.is_empty() {
                        let body = net::format_models_list_json(&shared.borrow().discovered_models);
                        for client in self.http_list_waiters.drain(..) {
                            client.answer(&body);
                        }
                    }
                    redraw = true;
                    match resolved {
                        Some((idx, model)) => {
                            self.begin_with_resolved_model(
                                idx,
                                model,
                                task.max_seq_len,
                                task.profile,
                                task.http_client,
                                shared,
                                session,
                            );
                        }
                        None => {
                            net::set_model_loading(false);
                            net::set_queued_prompt_pending(false);
                            if session.is_none() {
                                net::cancel_pending_api_prompt("Model not found");
                            }
                            {
                                let mut s = shared.borrow_mut();
                                s.queued_prompt.cancel();
                                s.loading_progress = None;
                                s.notify();
                            }
                            if let Some(client) = task.http_client {
                                let mut body = String::with_capacity(48 + selector.len());
                                write_model_not_found_json_into(&mut body, &selector);
                                client.answer_status("404 Not Found", &body);
                            }
                        }
                    }
                } else {
                    task.stage = LoadStage::Discovering { look, selector };
                    self.task = Some(task);
                }
            }
            LoadStage::DrainingPreviousArena { idx, model } => {
                let _ = mem::poll_pending_model_arena_release();
                if mem::is_model_arena_release_pending() {
                    task.stage = LoadStage::DrainingPreviousArena { idx, model };
                    self.task = Some(task);
                } else {
                    self.continue_after_arena_drain(idx, model, task, shared, session);
                    redraw = true;
                }
            }
            LoadStage::ProbingGpuPolicy {
                idx,
                model,
                mut look,
            } => {
                if let Some(avail) = look.poll() {
                    gsp_autostart::set_gpu_service_image_available(avail);
                    self.apply_gpu_load_policy(idx, model, task, shared, session);
                    redraw = true;
                } else {
                    task.stage = LoadStage::ProbingGpuPolicy { idx, model, look };
                    self.task = Some(task);
                }
            }
            LoadStage::StoppingIdleGpuService {
                idx,
                model,
                deadline_ns,
            } => {
                if !iommu::is_gpu_assigned() {
                    self.enter_gsp_init(idx, model, task, shared, session);
                    redraw = true;
                } else if cpu::now_nanos() >= deadline_ns {
                    let msg = cranos_runtime::user_message::gpu_busy_notice();
                    {
                        let mut s = shared.borrow_mut();
                        s.gpu_ready = false;
                        s.gpu_status =
                            crate::effective_gpu_status(false, gpu_bridge::desktop_status());
                        s.desktop.show_toast(msg.clone(), cpu::now_nanos());
                        s.load_error = Some(msg);
                        s.notify();
                    }
                    self.enter_disk_stream(idx, model, task, shared, session);
                    redraw = true;
                } else {
                    task.stage = LoadStage::StoppingIdleGpuService {
                        idx,
                        model,
                        deadline_ns,
                    };
                    self.task = Some(task);
                }
            }
            LoadStage::InitializingGsp {
                idx,
                model,
                mut job,
            } => {
                if let Some(res) = job.poll() {
                    match res {
                        Ok(msg) => {
                            #[cfg(feature = "wgpu-custom")]
                            crate::wgpu_custom::reset_gr_fault();
                            kprintln!("[nvgpu] {}", msg);
                            let mut s = shared.borrow_mut();
                            s.gpu_ready = true;
                            s.gpu_status =
                                crate::effective_gpu_status(true, gpu_bridge::desktop_status());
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
                    self.enter_disk_stream(idx, model, task, shared, session);
                    redraw = true;
                } else {
                    task.stage = LoadStage::InitializingGsp { idx, model, job };
                    self.task = Some(task);
                }
            }
            LoadStage::ClosingLostCard {
                mut leave_job,
                after,
            } => {
                if !leave_job.poll() {
                    task.stage = LoadStage::ClosingLostCard { leave_job, after };
                    self.task = Some(task);
                } else {
                    redraw = true;
                    match after {
                        PostCloseAction::OpenAndStream { idx, model } => {
                            if !crate::nvgpu_exec::is_compute_ready()
                                && crate::gpu_bridge::is_card_service_ready()
                                && !crate::nvgpu_card::is_shared_card_unsupported()
                                && crate::gpu_bridge::is_card_link_closed()
                            {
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
                            if !crate::nvgpu_exec::is_compute_ready()
                                && crate::gpu_bridge::is_card_service_ready()
                                && !crate::nvgpu_card::is_shared_card_unsupported()
                                && crate::gpu_bridge::is_card_link_closed()
                            {
                                {
                                    let mut s = shared.borrow_mut();
                                    if let Some(lp) = s.loading_progress.as_mut() {
                                        assign_str(
                                            &mut lp.stage,
                                            "Reconnecting shared graphics card...",
                                        );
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
                                    idx, model_meta, model, state, parse_ms, load_ms, task, shared,
                                    session,
                                );
                            }
                        }
                    }
                }
            }
            LoadStage::OpeningSharedCard {
                idx,
                model,
                mut job,
            } => {
                if let Some(res) = job.poll(FOREGROUND_STEP_BUDGET_NS) {
                    let ready = match res {
                        Ok(shared) => crate::nvgpu_exec::install_shared_compute(shared),
                        Err(err) => {
                            kprintln!("[nvgpu-card] shared compute attach skipped: {}", err);
                            false
                        }
                    };
                    kprintln!("[llm] shared graphics card attach complete: ready={ready}");
                    update_shared_card_status(shared, ready);
                    self.enter_disk_stream(idx, model, task, shared, session);
                    redraw = true;
                } else {
                    task.stage = LoadStage::OpeningSharedCard { idx, model, job };
                    self.task = Some(task);
                }
            }
            LoadStage::StreamingDisk {
                idx,
                model,
                arena_phys,
                mut streamer,
                t_start,
                mut last_ui_ns,
            } => match streamer.poll(FOREGROUND_STEP_BUDGET_NS) {
                None => {
                    let now = cpu::now_nanos();
                    if now.saturating_sub(last_ui_ns) >= UI_PROGRESS_INTERVAL_NS {
                        last_ui_ns = now;
                        let done = streamer.done_bytes();
                        let total = streamer.total_bytes();
                        let elapsed_ms = (now.saturating_sub(t_start) / 1_000_000).max(1);
                        let mb_per_sec =
                            (done.saturating_mul(1000)) / (elapsed_ms.saturating_mul(1024 * 1024));
                        let mut s = shared.borrow_mut();
                        if let Some(lp) = s.loading_progress.as_mut() {
                            lp.done_bytes = done;
                            lp.total_bytes = total;
                            lp.mb_per_sec = mb_per_sec;
                        }
                        s.thermal_pill = power::format_header_pill();
                        s.notify();
                        redraw = true;
                    }
                    task.stage = LoadStage::StreamingDisk {
                        idx,
                        model,
                        arena_phys,
                        streamer,
                        t_start,
                        last_ui_ns,
                    };
                    self.task = Some(task);
                }
                Some(Ok(())) => {
                    drop(streamer);
                    let load_ms = cpu::now_nanos().saturating_sub(t_start) / 1_000_000;
                    {
                        let mut s = shared.borrow_mut();
                        if let Some(lp) = s.loading_progress.as_mut() {
                            lp.done_bytes = model.size_bytes;
                            assign_str(&mut lp.stage, "Parsing GGUF weights and KV buffers...");
                        }
                        s.notify();
                    }
                    let job = unsafe {
                        ParseApJob::start(arena_phys, model.size_bytes, task.max_seq_len)
                    };
                    task.stage = LoadStage::ParsingModel {
                        idx,
                        model,
                        job,
                        load_ms,
                    };
                    self.task = Some(task);
                    redraw = true;
                }
                Some(Err(err)) => {
                    drop(streamer);
                    self.fail_task(task, shared, &model.path, err, false);
                    redraw = true;
                }
            },
            LoadStage::ParsingModel {
                idx,
                model: model_meta,
                mut job,
                load_ms,
            } => match job.poll() {
                None => {
                    task.stage = LoadStage::ParsingModel {
                        idx,
                        model: model_meta,
                        job,
                        load_ms,
                    };
                    self.task = Some(task);
                }
                Some(Ok(parsed)) => {
                    drop(job);
                    redraw = true;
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
                }
                Some(Err(err)) => {
                    drop(job);
                    self.fail_task(task, shared, &model_meta.path, err, true);
                    redraw = true;
                }
            },
            LoadStage::ZeroingKv {
                idx,
                model_meta,
                model,
                slice,
                mut offset,
                parse_ms,
                load_ms,
            } => {
                let deadline = cpu::now_nanos().saturating_add(KV_ZERO_STEP_BUDGET_NS);
                while offset < slice.len() && cpu::now_nanos() < deadline {
                    let end = offset.saturating_add(KV_ZERO_CHUNK_ELEMS).min(slice.len());
                    slice[offset..end].fill(0);
                    offset = end;
                }
                if offset < slice.len() {
                    task.stage = LoadStage::ZeroingKv {
                        idx,
                        model_meta,
                        model,
                        slice,
                        offset,
                        parse_ms,
                        load_ms,
                    };
                    self.task = Some(task);
                } else {
                    match model.new_state_with_dense_kv(|_| Ok(slice)) {
                        Ok(state) => {
                            self.enter_gpu_upload(
                                idx,
                                model_meta,
                                model,
                                Box::new(state),
                                parse_ms,
                                load_ms,
                                task,
                                shared,
                                session,
                            );
                        }
                        Err(err) => {
                            drop(model);
                            self.fail_task(task, shared, &model_meta.path, err, true);
                        }
                    }
                    redraw = true;
                }
            }
            LoadStage::WaitingSharedGpuService {
                idx,
                model_meta,
                model,
                state,
                parse_ms,
                load_ms,
                deadline_ns,
            } => {
                if gpu_bridge::is_card_service_ready()
                    && !crate::nvgpu_card::is_shared_card_unsupported()
                {
                    redraw = true;
                    self.begin_reopen_shared_card(
                        idx, model_meta, model, state, parse_ms, load_ms, task, shared,
                    );
                } else if !matches!(gpu_bridge::desktop_status(), GpuStatus::Starting)
                    || cpu::now_nanos() >= deadline_ns
                {
                    kprintln!(
                        "[llm] shared graphics service did not become ready during load; checking native GSP fallback"
                    );
                    redraw = true;
                    if !iommu::is_gpu_assigned()
                        && !nvgpu::is_ready()
                        && !power::snapshot().is_hypervisor
                        && nvgpu::has_supported_gpu()
                    {
                        self.begin_fallback_gsp_after_parse(
                            idx, model_meta, model, state, parse_ms, load_ms, task, shared,
                        );
                    } else {
                        self.start_gpu_upload_job(
                            idx, model_meta, model, state, parse_ms, load_ms, task, shared, session,
                        );
                    }
                } else {
                    task.stage = LoadStage::WaitingSharedGpuService {
                        idx,
                        model_meta,
                        model,
                        state,
                        parse_ms,
                        load_ms,
                        deadline_ns,
                    };
                    self.task = Some(task);
                }
            }
            LoadStage::InitializingGspAfterParse {
                idx,
                model_meta,
                model,
                state,
                mut job,
                parse_ms,
                load_ms,
            } => {
                if let Some(res) = job.poll() {
                    match res {
                        Ok(msg) => {
                            #[cfg(feature = "wgpu-custom")]
                            crate::wgpu_custom::reset_gr_fault();
                            kprintln!("[nvgpu] {}", msg);
                            let mut s = shared.borrow_mut();
                            s.gpu_ready = true;
                            s.gpu_status =
                                crate::effective_gpu_status(true, gpu_bridge::desktop_status());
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
                    self.start_gpu_upload_job(
                        idx, model_meta, model, state, parse_ms, load_ms, task, shared, session,
                    );
                    redraw = true;
                } else {
                    task.stage = LoadStage::InitializingGspAfterParse {
                        idx,
                        model_meta,
                        model,
                        state,
                        job,
                        parse_ms,
                        load_ms,
                    };
                    self.task = Some(task);
                }
            }
            LoadStage::ReopeningSharedCard {
                idx,
                model_meta,
                model,
                state,
                mut job,
                parse_ms,
                load_ms,
            } => {
                if let Some(res) = job.poll(FOREGROUND_STEP_BUDGET_NS) {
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
                        s.gpu_status =
                            crate::effective_gpu_status(ready, gpu_bridge::desktop_status());
                        s.notify();
                    }
                    self.enter_gpu_upload(
                        idx, model_meta, model, state, parse_ms, load_ms, task, shared, session,
                    );
                    redraw = true;
                } else {
                    task.stage = LoadStage::ReopeningSharedCard {
                        idx,
                        model_meta,
                        model,
                        state,
                        job,
                        parse_ms,
                        load_ms,
                    };
                    self.task = Some(task);
                }
            }
            LoadStage::MappingWeightsWindow {
                idx,
                model_meta,
                model,
                state,
                parse_ms,
                load_ms,
            } => {
                if !crate::nvgpu_exec::is_shared_compute_ready() {
                    if !task.shared_card_retried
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
                    } else {
                        self.start_gpu_upload_job(
                            idx, model_meta, model, state, parse_ms, load_ms, task, shared, session,
                        );
                    }
                    redraw = true;
                } else {
                    match crate::nvgpu_exec::with_compute(|st| Ok(st.poll_model_arena_ro())) {
                        Ok(None) => {
                            task.stage = LoadStage::MappingWeightsWindow {
                                idx,
                                model_meta,
                                model,
                                state,
                                parse_ms,
                                load_ms,
                            };
                            self.task = Some(task);
                        }
                        Ok(Some(res)) => {
                            if let Err(err) = res {
                                kprintln!(
                                    "[nvgpu-card] async weights ReadWindow skipped ({}); continuing staged upload",
                                    err
                                );
                                if !task.shared_card_retried
                                    && crate::nvgpu_exec::is_shared_compute_lost()
                                    && let Some(leave_job) =
                                        crate::nvgpu_exec::begin_teardown_shared()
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
                                    redraw = true;
                                    if let Some(t) = self.task.as_mut() {
                                        t.load_prof.record(
                                            stage_label,
                                            cpu::now_nanos().saturating_sub(pass_t0),
                                        );
                                    }
                                    return redraw;
                                }
                            }
                            self.start_gpu_upload_job(
                                idx, model_meta, model, state, parse_ms, load_ms, task, shared,
                                session,
                            );
                            redraw = true;
                        }
                        Err(_) => {
                            self.start_gpu_upload_job(
                                idx, model_meta, model, state, parse_ms, load_ms, task, shared,
                                session,
                            );
                            redraw = true;
                        }
                    }
                }
            }
            LoadStage::UploadingGpu {
                idx,
                model_meta,
                model,
                state,
                mut job,
                parse_ms,
                load_ms,
                mut last_ui_ns,
            } => match job.step(&model, FOREGROUND_STEP_BUDGET_NS) {
                Ok(UploadStep::Pending { done, total }) => {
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
                        idx,
                        model_meta,
                        model,
                        state,
                        job,
                        parse_ms,
                        load_ms,
                        last_ui_ns,
                    };
                    self.task = Some(task);
                }
                Ok(UploadStep::Done(ok)) => {
                    drop(job);
                    let compute = llm_session::compute_from_upload_result(Ok(ok));
                    self.finish_session(
                        idx, model_meta, model, state, parse_ms, load_ms, compute, None, task,
                        shared, session,
                    );
                    redraw = true;
                }
                Err(err) => {
                    let compute = llm_session::compute_from_upload_result(Err(err));
                    self.finish_session(
                        idx,
                        model_meta,
                        model,
                        state,
                        parse_ms,
                        load_ms,
                        compute,
                        Some(job),
                        task,
                        shared,
                        session,
                    );
                    redraw = true;
                }
            },
        }

        if let Some(t) = self.task.as_mut() {
            t.load_prof
                .record(stage_label, cpu::now_nanos().saturating_sub(pass_t0));
        }

        redraw
    }

    #[allow(clippy::too_many_arguments)]
    fn begin_with_resolved_model(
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

    fn continue_after_arena_drain(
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

    fn apply_gpu_load_policy(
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

    fn begin_shared_card_open(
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

    fn enter_gsp_init(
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

    fn enter_disk_stream(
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
    fn begin_reopen_shared_card(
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
    fn begin_fallback_gsp_after_parse(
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
    fn enter_gpu_upload(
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
    fn start_gpu_upload_job(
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
    fn finish_session(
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

    fn fail_task(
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

fn detach_stage_for_async_reclaim(stage: LoadStage) {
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
fn update_shared_card_status(shared: &RefCell<UiShared>, ready: bool) {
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

fn resolve_model_selector(
    models: &[DiscoveredModel],
    selector: &str,
) -> Option<(usize, DiscoveredModel)> {
    let idx =
        resolve_model_selector_index(models, selector, |m| &m.title, |m| &m.filename, |m| &m.path)?;
    Some((idx, models[idx].clone()))
}
