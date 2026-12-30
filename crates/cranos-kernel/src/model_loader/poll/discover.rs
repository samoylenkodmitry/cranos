use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::tools_script_mload_hotpath::write_model_not_found_json_into;

use crate::ext4::DiscoveredModel;
use crate::llm_session::LlmSession;
use crate::net;
use crate::nvgpu_card::SharedCardOpenJob;
use crate::read_later::Look;
use crate::ui::UiShared;

use super::super::state::{
    ActiveModelLoad, CARD_OPEN_DISCOVER_BUDGET_NS, LoadStage, LoadTask, MODELS_OFF_UI_SCANS,
    MODELS_SCANNED, MODELS_SCANNING, detach_card_open, resolve_model_selector,
};
use super::gpu_setup::poll_overlapped_card_open;

impl ActiveModelLoad {
    fn flush_http_list_waiters(&mut self, shared: &Rc<RefCell<UiShared>>) {
        if !self.http_list_waiters.is_empty() {
            let body = net::format_models_list_json(&shared.borrow().discovered_models);
            for client in self.http_list_waiters.drain(..) {
                client.answer(&body);
            }
        }
    }

    pub(super) fn poll_rescan(&mut self, shared: &Rc<RefCell<UiShared>>) -> bool {
        let Some(look) = self.rescan.as_mut() else {
            return false;
        };
        let Some(models) = look.poll() else {
            return false;
        };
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
        self.flush_http_list_waiters(shared);
        true
    }

    pub(super) fn poll_discovering(
        &mut self,
        mut look: Look<Vec<DiscoveredModel>>,
        selector: String,
        mut card_open: Option<Box<SharedCardOpenJob>>,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) -> bool {
        let Some(models) = look.poll() else {
            let redraw = poll_overlapped_card_open(
                &mut card_open,
                CARD_OPEN_DISCOVER_BUDGET_NS,
                &mut task,
                shared,
            );
            task.stage = LoadStage::Discovering {
                look,
                selector,
                card_open,
            };
            self.task = Some(task);
            return redraw;
        };
        MODELS_SCANNING.store(self.rescan.is_some(), core::sync::atomic::Ordering::Release);
        MODELS_SCANNED.store(true, core::sync::atomic::Ordering::Release);
        MODELS_OFF_UI_SCANS.fetch_add(1, core::sync::atomic::Ordering::AcqRel);
        let resolved = resolve_model_selector(&models, &selector);
        {
            let mut s = shared.borrow_mut();
            s.discovered_models = models;
            s.models_scanned = true;
            s.notify();
        }
        self.flush_http_list_waiters(shared);
        match resolved {
            Some((idx, model)) => {
                self.begin_with_resolved_model_with_card(
                    idx,
                    model,
                    task.max_seq_len,
                    task.profile,
                    task.http_client,
                    card_open,
                    shared,
                    session,
                );
            }
            None => {
                detach_card_open(card_open);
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
        true
    }
}
