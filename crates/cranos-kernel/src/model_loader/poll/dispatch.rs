use alloc::rc::Rc;
use core::cell::RefCell;

use crate::cpu;
use crate::gsp_autostart;
use crate::input;
use crate::llm_session::LlmSession;
use crate::mem;
use crate::ui::UiShared;

use super::super::state::{ActiveModelLoad, LoadStage};
use super::gpu_reopen::PostParseModel;
use super::stream_parse::{ParseModelArgs, StreamDiskArgs, ZeroKvArgs};

impl ActiveModelLoad {
    /// Advances active model discovery, loading, parsing, KV zeroing, and GPU upload by one
    /// bounded desktop pass. Returns `true` when UI state changed and should be redrawn.
    pub fn poll(
        &mut self,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) -> bool {
        let mut redraw = self.poll_rescan(shared);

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
        let stage_redraw = match stage {
            LoadStage::Empty => false,
            LoadStage::Discovering {
                look,
                selector,
                card_open,
            } => self.poll_discovering(look, selector, card_open, task, shared, session),
            LoadStage::DrainingPreviousArena { idx, model } => {
                let _ = mem::poll_pending_model_arena_release();
                if mem::is_model_arena_release_pending() {
                    task.stage = LoadStage::DrainingPreviousArena { idx, model };
                    self.task = Some(task);
                    false
                } else {
                    self.continue_after_arena_drain(idx, model, task, shared, session);
                    true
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
                    true
                } else {
                    task.stage = LoadStage::ProbingGpuPolicy { idx, model, look };
                    self.task = Some(task);
                    false
                }
            }
            LoadStage::StoppingIdleGpuService {
                idx,
                model,
                deadline_ns,
            } => self.poll_stopping_idle_gpu(idx, model, deadline_ns, task, shared, session),
            LoadStage::InitializingGsp { idx, model, job } => {
                self.poll_init_gsp(idx, model, job, task, shared, session)
            }
            LoadStage::ClosingLostCard { leave_job, after } => {
                self.poll_closing_lost_card(leave_job, after, task, shared, session)
            }
            LoadStage::StreamingDisk {
                idx,
                model,
                arena_phys,
                streamer,
                card_open,
                early_upload,
                t_start,
                last_ui_ns,
            } => self.poll_streaming_disk(
                StreamDiskArgs {
                    idx,
                    model,
                    arena_phys,
                    streamer,
                    card_open,
                    early_upload,
                    t_start,
                    last_ui_ns,
                },
                task,
                shared,
            ),
            LoadStage::ParsingModel {
                idx,
                model,
                arena_phys,
                job,
                card_open,
                early_upload,
                load_ms,
            } => self.poll_parsing_model(
                ParseModelArgs {
                    idx,
                    model_meta: model,
                    arena_phys,
                    job,
                    card_open,
                    early_upload,
                    load_ms,
                },
                task,
                shared,
                session,
            ),
            LoadStage::ZeroingKv {
                idx,
                model_meta,
                model,
                slice,
                offset,
                parse_ms,
                load_ms,
            } => self.poll_zeroing_kv(
                ZeroKvArgs {
                    idx,
                    model_meta,
                    model,
                    slice,
                    offset,
                    parse_ms,
                    load_ms,
                },
                task,
                shared,
                session,
            ),
            LoadStage::WaitingSharedGpuService {
                idx,
                model_meta,
                model,
                state,
                parse_ms,
                load_ms,
                deadline_ns,
            } => self.poll_waiting_shared_gpu(
                PostParseModel {
                    idx,
                    model_meta,
                    model,
                    state,
                    parse_ms,
                    load_ms,
                },
                deadline_ns,
                task,
                shared,
                session,
            ),
            LoadStage::InitializingGspAfterParse {
                idx,
                model_meta,
                model,
                state,
                job,
                parse_ms,
                load_ms,
            } => self.poll_init_gsp_after_parse(
                PostParseModel {
                    idx,
                    model_meta,
                    model,
                    state,
                    parse_ms,
                    load_ms,
                },
                job,
                task,
                shared,
                session,
            ),
            LoadStage::ReopeningSharedCard {
                idx,
                model_meta,
                model,
                state,
                job,
                parse_ms,
                load_ms,
            } => self.poll_reopening_shared_card(
                PostParseModel {
                    idx,
                    model_meta,
                    model,
                    state,
                    parse_ms,
                    load_ms,
                },
                job,
                task,
                shared,
                session,
            ),
            LoadStage::MappingWeightsWindow {
                idx,
                model_meta,
                model,
                state,
                parse_ms,
                load_ms,
            } => self.poll_mapping_weights_window(
                PostParseModel {
                    idx,
                    model_meta,
                    model,
                    state,
                    parse_ms,
                    load_ms,
                },
                task,
                shared,
                session,
            ),
            LoadStage::UploadingGpu {
                idx,
                model_meta,
                model,
                state,
                job,
                parse_ms,
                load_ms,
                last_ui_ns,
            } => self.poll_uploading_gpu(
                PostParseModel {
                    idx,
                    model_meta,
                    model,
                    state,
                    parse_ms,
                    load_ms,
                },
                job,
                last_ui_ns,
                task,
                shared,
                session,
            ),
        };
        redraw |= stage_redraw;

        if let Some(t) = self.task.as_mut() {
            t.load_prof
                .record(stage_label, cpu::now_nanos().saturating_sub(pass_t0));
        }

        redraw
    }
}
