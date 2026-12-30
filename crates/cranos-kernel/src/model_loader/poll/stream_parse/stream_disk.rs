use alloc::boxed::Box;
use alloc::rc::Rc;
use core::cell::RefCell;

use cranos_runtime::kernel_subsys_iommu_zygote_vr_hotpath::assign_str;
use cranos_runtime::model_load::FOREGROUND_STEP_BUDGET_NS;

use crate::cpu;
use crate::ext4::DiscoveredModel;
use crate::model_stream::DiskModelStreamer;
use crate::nvgpu_card::SharedCardOpenJob;
use crate::power;
use crate::ui::UiShared;

use super::super::super::parse_ap::ParseApJob;
use super::super::super::state::{
    ActiveModelLoad, CARD_OPEN_STREAM_BUDGET_NS, EARLY_UPLOAD_STREAM_BUDGET_NS, EarlyGpuUpload,
    LoadStage, LoadTask, UI_PROGRESS_INTERVAL_NS, detach_card_open, detach_early_upload,
};
use super::super::gpu_setup::poll_overlapped_card_open;
use super::early_upload::step_early_upload;

const STREAM_REFILL_THRESHOLD_NS: u64 = 200_000;
const STREAM_REFILL_BUDGET_NS: u64 = 500_000;

pub(in crate::model_loader::poll) struct StreamDiskArgs {
    pub(in crate::model_loader::poll) idx: usize,
    pub(in crate::model_loader::poll) model: DiscoveredModel,
    pub(in crate::model_loader::poll) arena_phys: u64,
    pub(in crate::model_loader::poll) streamer: Box<DiskModelStreamer>,
    pub(in crate::model_loader::poll) card_open: Option<Box<SharedCardOpenJob>>,
    pub(in crate::model_loader::poll) early_upload: EarlyGpuUpload,
    pub(in crate::model_loader::poll) t_start: u64,
    pub(in crate::model_loader::poll) last_ui_ns: u64,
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

    pub(in crate::model_loader::poll) fn poll_streaming_disk(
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
}
