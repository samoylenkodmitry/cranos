//! Non-blocking hardware diagnostics look for System Settings and HTTP `/triage` / `/bundle.json`.
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::read_later::Look;
use crate::sync::SpinMutex;
use crate::ui::UiShared;
use crate::{desktop, forensics, net};

static LOOK: SpinMutex<Look<String>> = SpinMutex::new(Look::new());
static BUNDLE_LOOK: SpinMutex<Look<String>> = SpinMutex::new(Look::new());
static LOOK_ACTIVE: AtomicBool = AtomicBool::new(false);
static BUNDLE_ACTIVE: AtomicBool = AtomicBool::new(false);
static UPDATE_UI: AtomicBool = AtomicBool::new(false);
static ASK_LLM: AtomicBool = AtomicBool::new(false);
static HTTP_TRIAGE: SpinMutex<Vec<usize>> = SpinMutex::new(Vec::new());
static HTTP_BUNDLE: SpinMutex<Vec<usize>> = SpinMutex::new(Vec::new());

/// Starts a fresh hardware triage sweep for the Diagnostics view.
pub fn start() {
    UPDATE_UI.store(true, Ordering::Relaxed);
    let mut look = LOOK.lock();
    look.start(forensics::triage_report_later());
    LOOK_ACTIVE.store(true, Ordering::Release);
}

/// Starts a hardware triage sweep for the Diagnostics view if none is already running.
pub fn start_if_idle() {
    UPDATE_UI.store(true, Ordering::Relaxed);
    let mut look = LOOK.lock();
    if !look.is_running() {
        look.start(forensics::triage_report_later());
        LOOK_ACTIVE.store(true, Ordering::Release);
    }
}

/// Starts or joins a hardware triage sweep and delivers the finished report to the AI chat prompt.
pub fn start_for_llm() {
    ASK_LLM.store(true, Ordering::Relaxed);
    start_if_idle();
}

/// Starts or joins a hardware triage sweep and replies to a pending HTTP `/triage` request.
pub fn start_http_triage(conn_idx: usize) {
    HTTP_TRIAGE.lock().push(conn_idx);
    let mut look = LOOK.lock();
    if !look.is_running() {
        look.start(forensics::triage_report_later());
        LOOK_ACTIVE.store(true, Ordering::Release);
    }
}

/// Starts or joins a bundle sweep and replies to a pending HTTP `/bundle.json` request.
pub fn start_http_bundle(conn_idx: usize) {
    HTTP_BUNDLE.lock().push(conn_idx);
    let mut look = BUNDLE_LOOK.lock();
    if !look.is_running() {
        look.start(forensics::bundle_json_later());
        BUNDLE_ACTIVE.store(true, Ordering::Release);
    }
}

pub fn is_running() -> bool {
    LOOK_ACTIVE.load(Ordering::Acquire)
}

/// Advances in-flight triage and bundle looks. Returns `(busy, llm_report)`.
pub fn poll(shared: &Rc<RefCell<UiShared>>) -> (bool, Option<String>) {
    let mut look_busy = false;
    let mut bundle_busy = false;
    let mut llm_report = None;
    if LOOK_ACTIVE.load(Ordering::Acquire) {
        let finished = {
            let mut look = LOOK.lock();
            let done = look.poll();
            look_busy = look.is_running();
            if !look_busy {
                LOOK_ACTIVE.store(false, Ordering::Release);
            }
            done
        };
        if let Some(report) = finished {
            let waiters = core::mem::take(&mut *HTTP_TRIAGE.lock());
            for conn_idx in waiters {
                net::finish_http_response(
                    conn_idx,
                    "200 OK",
                    "text/plain; charset=utf-8",
                    report.as_bytes(),
                );
            }
            let update_ui = UPDATE_UI.swap(false, Ordering::Relaxed);
            let ask_llm = ASK_LLM.swap(false, Ordering::Relaxed);
            if update_ui && ask_llm {
                {
                    let mut s = shared.borrow_mut();
                    s.triage_report = report.clone();
                    s.scroll_app_to_top(desktop::AppId::Triage);
                    s.notify();
                }
                llm_report = Some(report);
            } else if update_ui {
                let mut s = shared.borrow_mut();
                s.triage_report = report;
                s.scroll_app_to_top(desktop::AppId::Triage);
                s.notify();
            } else if ask_llm {
                llm_report = Some(report);
            }
        }
    }
    if BUNDLE_ACTIVE.load(Ordering::Acquire) {
        let finished_bundle = {
            let mut look = BUNDLE_LOOK.lock();
            let done = look.poll();
            bundle_busy = look.is_running();
            if !bundle_busy {
                BUNDLE_ACTIVE.store(false, Ordering::Release);
            }
            done
        };
        if let Some(bundle) = finished_bundle {
            let waiters = core::mem::take(&mut *HTTP_BUNDLE.lock());
            for conn_idx in waiters {
                net::finish_http_response_extra(
                    conn_idx,
                    "200 OK",
                    "application/json",
                    "Content-Disposition: attachment; filename=\"cranos-bundle.json\"\r\n",
                    bundle.as_bytes(),
                );
            }
        }
    }
    (look_busy || bundle_busy, llm_report)
}
