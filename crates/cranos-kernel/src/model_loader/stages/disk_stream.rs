use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use core::cell::RefCell;

use cranos_runtime::boot_profile::BootProfile;
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::assign_str;

use crate::cpu;
use crate::ext4::DiscoveredModel;
use crate::gpu_bridge;
use crate::kprintln;
use crate::llm_session::{LlmSession, PerfMetrics, SessionPhase};
use crate::mem;
use crate::model_stream::DiskModelStreamer;
use crate::net::{self, HttpClient};
use crate::nvgpu_card::SharedCardOpenJob;
use crate::power;
use crate::ui::{ModelLoadProgress, UiShared};
use crate::vram_arbiter;

use super::super::state::{
    ActiveModelLoad, EarlyGpuUpload, LoadProfile, LoadStage, LoadTask, detach_card_open,
};

impl ActiveModelLoad {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::model_loader) fn begin_with_resolved_model(
        &mut self,
        idx: usize,
        model: DiscoveredModel,
        max_seq_len: usize,
        profile: BootProfile,
        http_client: Option<HttpClient>,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) {
        self.begin_with_resolved_model_with_card(
            idx,
            model,
            max_seq_len,
            profile,
            http_client,
            None,
            shared,
            session,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::model_loader) fn begin_with_resolved_model_with_card(
        &mut self,
        idx: usize,
        model: DiscoveredModel,
        max_seq_len: usize,
        profile: BootProfile,
        http_client: Option<HttpClient>,
        card_open: Option<Box<SharedCardOpenJob>>,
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
            let place = crate::app_views::model_place(
                &model,
                [
                    s.ext4_count,
                    crate::exfat::volume_count(),
                    crate::iso9660::volume_count(),
                ],
            );
            s.loading_progress = Some(ModelLoadProgress {
                title,
                path: place,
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
            detach_card_open(card_open);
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

        if let Some(job) = card_open {
            self.enter_disk_stream_with_card_job(idx, model, task, shared, session, Some(job));
            return;
        }

        self.continue_after_arena_drain(idx, model, task, shared, session);
    }

    pub(in crate::model_loader) fn enter_disk_stream(
        &mut self,
        idx: usize,
        model: DiscoveredModel,
        task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) {
        self.enter_disk_stream_with_card_job(idx, model, task, shared, session, None);
    }

    pub(in crate::model_loader) fn enter_disk_stream_with_card_open(
        &mut self,
        idx: usize,
        model: DiscoveredModel,
        task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
        open_shared_card: bool,
    ) {
        let card_open = open_shared_card.then(|| Box::new(SharedCardOpenJob::start()));
        self.enter_disk_stream_with_card_job(idx, model, task, shared, session, card_open);
    }

    fn enter_disk_stream_with_card_job(
        &mut self,
        idx: usize,
        model: DiscoveredModel,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
        card_open: Option<Box<SharedCardOpenJob>>,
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
            detach_card_open(card_open);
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
                detach_card_open(card_open);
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
        let streamer = Box::new(unsafe { DiskModelStreamer::start(model.clone(), arena_phys) });
        task.stage = LoadStage::StreamingDisk {
            idx,
            model,
            arena_phys,
            streamer,
            card_open,
            early_upload: EarlyGpuUpload::NotProbed {
                last_probe_ready: 0,
            },
            t_start,
            last_ui_ns: t_start,
        };
        self.task = Some(task);
    }
}
