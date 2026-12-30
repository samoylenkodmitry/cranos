use alloc::boxed::Box;
use alloc::rc::Rc;
use core::cell::RefCell;

use cranos_llm::Model;
use cranos_runtime::boot_profile::PreferredBackend;
use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::assign_str;
use cranos_runtime::model_load::FOREGROUND_STEP_BUDGET_NS;

use crate::cpu;
use crate::ext4::DiscoveredModel;
use crate::kprintln;
use crate::llm_session::{self, LlmSession};
use crate::mem;
use crate::model_stream::DiskModelStreamer;
use crate::nvgpu_card::SharedCardOpenJob;
use crate::nvgpu_llm::{GpuUploadJob, UploadStep};
use crate::power;
use crate::ui::UiShared;

use super::super::parse_ap::ParseApJob;
use super::super::state::{
    ActiveModelLoad, CARD_OPEN_STREAM_BUDGET_NS, EARLY_UPLOAD_PARSE_BUDGET_NS,
    EARLY_UPLOAD_STREAM_BUDGET_NS, EarlyGpuUpload, EarlyGpuUploadError, KV_ZERO_CHUNK_ELEMS,
    KV_ZERO_STEP_BUDGET_NS, LoadStage, LoadTask, UI_PROGRESS_INTERVAL_NS, detach_card_open,
    detach_early_upload,
};
use super::gpu_setup::poll_overlapped_card_open;

const STREAM_REFILL_THRESHOLD_NS: u64 = 200_000;
const STREAM_REFILL_BUDGET_NS: u64 = 500_000;

pub(super) struct StreamDiskArgs {
    pub(super) idx: usize,
    pub(super) model: DiscoveredModel,
    pub(super) arena_phys: u64,
    pub(super) streamer: Box<DiskModelStreamer>,
    pub(super) card_open: Option<Box<SharedCardOpenJob>>,
    pub(super) early_upload: EarlyGpuUpload,
    pub(super) t_start: u64,
    pub(super) last_ui_ns: u64,
}

pub(super) struct ParseModelArgs {
    pub(super) idx: usize,
    pub(super) model_meta: DiscoveredModel,
    pub(super) arena_phys: u64,
    pub(super) job: ParseApJob,
    pub(super) card_open: Option<Box<SharedCardOpenJob>>,
    pub(super) early_upload: EarlyGpuUpload,
    pub(super) load_ms: u64,
}

fn step_early_upload(
    early: &mut EarlyGpuUpload,
    arena_phys: u64,
    total_bytes: u64,
    ready_bytes: u64,
    max_seq_len: usize,
    backend: PreferredBackend,
    budget_ns: u64,
) {
    if let EarlyGpuUpload::NotProbed { last_probe_ready } = early {
        if backend == PreferredBackend::Cpu {
            *early = EarlyGpuUpload::Skipped;
            return;
        }
        if !crate::nvgpu_exec::is_llm_compute_ready() {
            return;
        }
        let min_probe = (64 * 1024u64).min(total_bytes);
        if ready_bytes < min_probe
            || (ready_bytes < total_bytes
                && ready_bytes < last_probe_ready.saturating_add(512 * 1024))
        {
            return;
        }
        *last_probe_ready = ready_bytes;
        let prefix =
            unsafe { core::slice::from_raw_parts(arena_phys as *const u8, ready_bytes as usize) };
        match cranos_llm::stream_plan::probe_dense_q8_stream_plan(
            prefix,
            total_bytes as usize,
            max_seq_len,
        ) {
            Ok(None) => return,
            Ok(Some(None)) | Err(_) => {
                *early = EarlyGpuUpload::Skipped;
                return;
            }
            Ok(Some(Some(plan))) => match crate::nvgpu_llm::begin_streaming_upload(plan) {
                Ok(Some(job)) => *early = EarlyGpuUpload::Active(job),
                Ok(None) => {
                    *early = EarlyGpuUpload::Skipped;
                    return;
                }
                Err(err) => {
                    *early =
                        EarlyGpuUpload::Failed(Box::new(EarlyGpuUploadError { job: None, err }));
                    return;
                }
            },
        }
    }
    if let EarlyGpuUpload::Active(job) = early {
        match job.step_streaming(ready_bytes, budget_ns) {
            Ok(UploadStep::Pending { .. }) => {}
            Ok(UploadStep::Done(ok)) => {
                *early = EarlyGpuUpload::Ready(ok);
            }
            Err(err) => {
                let prev = core::mem::replace(early, EarlyGpuUpload::Skipped);
                let failed_job = match prev {
                    EarlyGpuUpload::Active(j) => Some(j),
                    _ => None,
                };
                *early = EarlyGpuUpload::Failed(Box::new(EarlyGpuUploadError {
                    job: failed_job,
                    err,
                }));
            }
        }
    }
}

pub(super) struct ZeroKvArgs {
    pub(super) idx: usize,
    pub(super) model_meta: DiscoveredModel,
    pub(super) model: Box<Model<'static>>,
    pub(super) slice: &'static mut [u16],
    pub(super) offset: usize,
    pub(super) parse_ms: u64,
    pub(super) load_ms: u64,
}

impl ActiveModelLoad {
    #[allow(clippy::too_many_arguments)]
    fn finish_stream_to_parse(
        &mut self,
        idx: usize,
        model: DiscoveredModel,
        arena_phys: u64,
        card_open: Option<Box<SharedCardOpenJob>>,
        early_upload: EarlyGpuUpload,
        t_start: u64,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
    ) {
        let load_ms = cpu::now_nanos().saturating_sub(t_start) / 1_000_000;
        {
            let mut s = shared.borrow_mut();
            if let Some(lp) = s.loading_progress.as_mut() {
                lp.done_bytes = model.size_bytes;
                assign_str(&mut lp.stage, "Parsing GGUF weights and KV buffers...");
            }
            s.notify();
        }
        let job = unsafe { ParseApJob::start(arena_phys, model.size_bytes, task.max_seq_len) };
        task.stage = LoadStage::ParsingModel {
            idx,
            model,
            arena_phys,
            job,
            card_open,
            early_upload,
            load_ms,
        };
        self.task = Some(task);
    }

    pub(super) fn poll_streaming_disk(
        &mut self,
        args: StreamDiskArgs,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
    ) -> bool {
        let StreamDiskArgs {
            idx,
            model,
            arena_phys,
            mut streamer,
            mut card_open,
            mut early_upload,
            t_start,
            mut last_ui_ns,
        } = args;
        let first_res = streamer.poll(FOREGROUND_STEP_BUDGET_NS);
        let stream_res = if first_res.is_some() {
            first_res
        } else {
            let mut redraw = false;
            let work_t0 = cpu::now_nanos();
            if card_open.is_some() {
                redraw |= poll_overlapped_card_open(
                    &mut card_open,
                    CARD_OPEN_STREAM_BUDGET_NS,
                    &mut task,
                    shared,
                );
            }
            if card_open.is_none() {
                let ready = streamer.contiguous_ready_bytes();
                step_early_upload(
                    &mut early_upload,
                    arena_phys,
                    model.size_bytes,
                    ready,
                    task.max_seq_len,
                    task.profile.backend,
                    EARLY_UPLOAD_STREAM_BUDGET_NS,
                );
            }
            // Refill NVMe immediately after GPU card-open/DMA work so Queue #2 never drains dry.
            let refill_res =
                if cpu::now_nanos().saturating_sub(work_t0) >= STREAM_REFILL_THRESHOLD_NS {
                    streamer.poll(STREAM_REFILL_BUDGET_NS)
                } else {
                    None
                };
            if refill_res.is_none() {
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
                    card_open,
                    early_upload,
                    t_start,
                    last_ui_ns,
                };
                self.task = Some(task);
                return redraw;
            }
            refill_res
        };
        match stream_res {
            Some(Ok(())) => {
                drop(streamer);
                self.finish_stream_to_parse(
                    idx,
                    model,
                    arena_phys,
                    card_open,
                    early_upload,
                    t_start,
                    task,
                    shared,
                );
                true
            }
            Some(Err(err)) => {
                detach_card_open(card_open);
                detach_early_upload(early_upload);
                drop(streamer);
                self.fail_task(task, shared, &model.path, err, false);
                true
            }
            None => false,
        }
    }

    pub(super) fn poll_parsing_model(
        &mut self,
        args: ParseModelArgs,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) -> bool {
        let ParseModelArgs {
            idx,
            model_meta,
            arena_phys,
            mut job,
            mut card_open,
            mut early_upload,
            load_ms,
        } = args;
        match job.poll() {
            None => {
                let mut redraw = false;
                if card_open.is_some() {
                    redraw |= poll_overlapped_card_open(
                        &mut card_open,
                        FOREGROUND_STEP_BUDGET_NS,
                        &mut task,
                        shared,
                    );
                }
                if card_open.is_none() && matches!(early_upload, EarlyGpuUpload::Active(_)) {
                    step_early_upload(
                        &mut early_upload,
                        arena_phys,
                        model_meta.size_bytes,
                        model_meta.size_bytes,
                        task.max_seq_len,
                        task.profile.backend,
                        EARLY_UPLOAD_PARSE_BUDGET_NS,
                    );
                }
                task.stage = LoadStage::ParsingModel {
                    idx,
                    model: model_meta,
                    arena_phys,
                    job,
                    card_open,
                    early_upload,
                    load_ms,
                };
                self.task = Some(task);
                redraw
            }
            Some(Ok(parsed)) => {
                drop(job);
                if let Some(cjob) = card_open {
                    detach_early_upload(early_upload);
                    let state = parsed
                        .state
                        .unwrap_or_else(|| Box::new(parsed.model.new_state_without_dense_kv()));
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
                        model: parsed.model,
                        state,
                        job: *cjob,
                        parse_ms: parsed.parse_ms,
                        load_ms,
                    };
                    self.task = Some(task);
                    return true;
                }
                match early_upload {
                    EarlyGpuUpload::Ready(ok) => {
                        let state = parsed
                            .state
                            .unwrap_or_else(|| Box::new(parsed.model.new_state_without_dense_kv()));
                        let compute = llm_session::compute_from_upload_result(Ok(ok));
                        self.finish_session(
                            idx,
                            model_meta,
                            parsed.model,
                            state,
                            parsed.parse_ms,
                            load_ms,
                            compute,
                            None,
                            task,
                            shared,
                            session,
                        );
                        return true;
                    }
                    EarlyGpuUpload::Failed(failed) => {
                        let state = parsed
                            .state
                            .unwrap_or_else(|| Box::new(parsed.model.new_state_without_dense_kv()));
                        let compute = llm_session::compute_from_upload_result(Err(failed.err));
                        self.finish_session(
                            idx,
                            model_meta,
                            parsed.model,
                            state,
                            parsed.parse_ms,
                            load_ms,
                            compute,
                            failed.job.map(GpuUploadJob::Dense),
                            task,
                            shared,
                            session,
                        );
                        return true;
                    }
                    EarlyGpuUpload::Active(upload_job) => {
                        let state = parsed
                            .state
                            .unwrap_or_else(|| Box::new(parsed.model.new_state_without_dense_kv()));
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
                            model: parsed.model,
                            state,
                            job: GpuUploadJob::Dense(upload_job),
                            parse_ms: parsed.parse_ms,
                            load_ms,
                            last_ui_ns: cpu::now_nanos(),
                        };
                        self.task = Some(task);
                        return true;
                    }
                    EarlyGpuUpload::NotProbed { .. } | EarlyGpuUpload::Skipped => {}
                }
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
                } else if task.profile.backend != PreferredBackend::Cpu
                    && (crate::model_has_gpu()
                        || task.await_shared_service
                        || crate::nvgpu_exec::is_shared_compute_ready()
                        || crate::nvgpu_exec::is_shared_compute_lost()
                        || (!crate::iommu::is_gpu_assigned()
                            && !power::snapshot().is_hypervisor
                            && crate::nvgpu::has_supported_gpu()))
                {
                    let state = Box::new(parsed.model.new_state_without_dense_kv());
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
                true
            }
            Some(Err(err)) => {
                detach_card_open(card_open);
                detach_early_upload(early_upload);
                drop(job);
                self.fail_task(task, shared, &model_meta.path, err, true);
                true
            }
        }
    }

    pub(super) fn poll_zeroing_kv(
        &mut self,
        args: ZeroKvArgs,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) -> bool {
        let ZeroKvArgs {
            idx,
            model_meta,
            model,
            slice,
            mut offset,
            parse_ms,
            load_ms,
        } = args;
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
            return false;
        }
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
        true
    }
}
