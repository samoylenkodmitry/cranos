use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::boot_profile::{BootProfile, PreferredBackend};
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::assign_option_str;
use cranos_runtime::tools_script_mload_hotpath::{
    write_dev_error_json_into, write_model_not_found_json_into,
};

use crate::cpu;
use crate::ext4::{self, DiscoveredModel};
use crate::fb;
use crate::input;
use crate::kprintln;
use crate::llm_session::LlmSession;
use crate::mem;
use crate::net::{self, HttpClient};
use crate::nvgpu;
use crate::nvgpu_card::SharedCardOpenJob;
use crate::nvme;
use crate::power;
use crate::read_later::Look;
use crate::tools;
use crate::ui::{ModelLoadProgress, UiShared};

use super::profile::LoadProfile;
use super::reclaim::{
    can_open_shared_card, detach_stage_for_async_reclaim, resolve_model_selector,
};
use super::stages::{EarlyGpuUpload, LoadStage, LoadTask};

pub(in crate::model_loader) static MODELS_SCANNING: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);
pub(in crate::model_loader) static MODELS_SCANNED: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);
pub(in crate::model_loader) static MODELS_OFF_UI_SCANS: core::sync::atomic::AtomicU64 =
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
    pub(in crate::model_loader) task: Option<LoadTask>,
    pub(in crate::model_loader) rescan: Option<Look<Vec<DiscoveredModel>>>,
    pub(in crate::model_loader) http_list_waiters: Vec<HttpClient>,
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
            Some(LoadStage::Discovering { card_open, .. }) => card_open
                .as_ref()
                .is_some_and(|job| job.wants_immediate_poll()),
            Some(LoadStage::StreamingDisk { .. } | LoadStage::ZeroingKv { .. }) => true,
            Some(LoadStage::ParsingModel {
                card_open,
                early_upload,
                ..
            }) => {
                card_open
                    .as_ref()
                    .is_some_and(|job| job.wants_immediate_poll())
                    || matches!(early_upload, EarlyGpuUpload::Active(job) if !job.is_waiting_card_rpc())
            }
            Some(LoadStage::UploadingGpu { job, .. }) => !job.is_waiting_card_rpc(),
            Some(LoadStage::ReopeningSharedCard { job, .. }) => job.wants_immediate_poll(),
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
            // Pre-attach the shared compute worker (and evict speculative parked GPU workers)
            // concurrently with the ~150 ms model discovery scan so GPU DMA upload starts at
            // byte 0 of the NVMe model stream without teardown contention.
            let card_open = (profile.backend != PreferredBackend::Cpu
                && session.is_none()
                && !mem::is_model_arena_release_pending()
                && !crate::model_has_gpu()
                && !power::snapshot().is_hypervisor
                && nvgpu::has_supported_gpu()
                && can_open_shared_card())
            .then(|| Box::new(SharedCardOpenJob::start()));
            self.task = Some(LoadTask {
                max_seq_len,
                profile,
                http_client,
                arena_acquired: false,
                shared_card_retried: false,
                await_shared_service: false,
                load_prof: LoadProfile::new(cpu::now_nanos()),
                stage: LoadStage::Discovering {
                    look,
                    selector,
                    card_open,
                },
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
