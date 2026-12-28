use alloc::rc::Rc;
use alloc::string::String;
use core::cell::RefCell;

use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::assign_str;
use cranos_runtime::model_load::FOREGROUND_STEP_BUDGET_NS;
use cranos_runtime::tool_json_hotpath::write_gpu_upload_progress_into;
use cranos_runtime::tools_script_mload_hotpath::{
    write_gpu_start_failed_toast_into, write_model_not_found_json_into,
};

use crate::cpu;
use crate::gpu_bridge;
use crate::gpu_status::GpuStatus;
use crate::gsp_autostart;
use crate::input;
use crate::iommu;
use crate::kprintln;
use crate::llm_session::{self, LlmSession};
use crate::mem;
use crate::net;
use crate::nvgpu;
use crate::nvgpu_card::SharedCardOpenJob;
use crate::nvgpu_llm::UploadStep;
use crate::power;
use crate::ui::UiShared;

use super::parse_ap::ParseApJob;
use super::state::{
    ActiveModelLoad, KV_ZERO_CHUNK_ELEMS, KV_ZERO_STEP_BUDGET_NS, LoadStage, MODELS_OFF_UI_SCANS,
    MODELS_SCANNED, MODELS_SCANNING, PostCloseAction, UI_PROGRESS_INTERVAL_NS,
    resolve_model_selector, update_shared_card_status,
};

impl ActiveModelLoad {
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
}
