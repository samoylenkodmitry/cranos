use alloc::rc::Rc;
use alloc::string::String;
use core::cell::RefCell;

use cranos_llm::{InferenceState, Model};
use cranos_runtime::tools_script_mload_hotpath::{
    write_dev_error_json_into, write_gguf_activation_failed_into, write_model_loaded_json_into,
};

use crate::ext4::DiscoveredModel;
use crate::gpu_bridge;
use crate::kprintln;
use crate::llm_session::{self, Compute, LlmSession};
use crate::mem;
use crate::net;
use crate::nvgpu_llm::GpuUploadJob;
use crate::ui::UiShared;

use super::super::state::{ActiveModelLoad, LoadStage, LoadTask, detach_stage_for_async_reclaim};

impl ActiveModelLoad {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::model_loader) fn finish_session(
        &mut self,
        idx: usize,
        model_meta: DiscoveredModel,
        model: Box<Model<'static>>,
        mut state: Box<InferenceState>,
        parse_ms: u64,
        load_ms: u64,
        compute: Compute,
        failed_upload: Option<GpuUploadJob>,
        task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) {
        if compute != Compute::Gpu
            && !state.has_dense_kv()
            && let Err(err) = state.attach_dense_kv(&model, |elements| {
                let cache = unsafe { mem::reserve_dense_kv(elements)? };
                kprintln!(
                    "[llm] Dense KV cache attached on CPU fallback: {} bytes",
                    core::mem::size_of_val(cache)
                );
                Ok(cache)
            })
        {
            if let Some(job) = failed_upload {
                llm_session::retire_failed_upload(job, None);
            }
            self.fail_task(task, shared, &model_meta.path, err, true);
            return;
        }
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

    pub(in crate::model_loader) fn fail_task(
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
