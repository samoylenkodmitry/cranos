use alloc::string::String;
use core::cell::RefCell;

use cranos_runtime::kernel_boot_s3_search_hotpath::{
    write_installer_error_toast_into, write_installer_found_toast_into,
    write_web_loaded_status_into, write_web_loading_status_into, write_web_search_done_status_into,
    write_web_searching_status_into,
};
use cranos_runtime::user_message::NetFailure;

use crate::{app_installer, cpu, desktop, ui::UiShared, web};

use super::tasks::{InstallerSearchOutcome, NetTasks, WebReaderOutcome};

impl NetTasks {
    pub fn start_web_fetch(&mut self, shared: &RefCell<UiShared>, url: String) {
        let started_ns = cpu::now_nanos();
        {
            let mut s = shared.borrow_mut();
            write_web_loading_status_into(&mut s.web.status, &url);
            s.web.failure = None;
            s.notify();
        }
        self.web_reader.start(async move {
            let result = web::web_fetch_markdown_async(url, 16_000).await;
            WebReaderOutcome::Fetch { started_ns, result }
        });
    }

    pub fn start_web_search(&mut self, shared: &RefCell<UiShared>, query: String, engine: String) {
        let started_ns = cpu::now_nanos();
        {
            let mut s = shared.borrow_mut();
            write_web_searching_status_into(&mut s.web.status, &query);
            s.web.failure = None;
            s.notify();
        }
        self.web_reader.start(async move {
            let result = web::web_search_async(query, 10, Some(engine)).await;
            WebReaderOutcome::Search { started_ns, result }
        });
    }

    pub fn start_installer_search(&mut self, shared: &RefCell<UiShared>, raw_query: &str) {
        match app_installer::begin_search(raw_query) {
            Ok(Some((search_gen, query))) => {
                shared.borrow_mut().notify();
                self.installer_search.start(async move {
                    let (hits, errors) = app_installer::fetch_packages_async(&query).await;
                    InstallerSearchOutcome {
                        search_gen,
                        query,
                        hits,
                        errors,
                    }
                });
            }
            Ok(None) => {
                self.installer_search.cancel();
                let mut s = shared.borrow_mut();
                s.desktop.show_toast(
                    String::from("App Installer shows its suggestions again"),
                    cpu::now_nanos(),
                );
                s.notify();
            }
            Err(e) => {
                let mut msg = String::with_capacity(40 + e.len());
                write_installer_error_toast_into(&mut msg, &e);
                let mut s = shared.borrow_mut();
                s.desktop.show_toast(msg, cpu::now_nanos());
                s.notify();
            }
        }
    }

    pub(super) fn poll_desktop(&mut self, shared: &RefCell<UiShared>) {
        if let Some((_, outcome)) = self.web_reader.poll() {
            match outcome {
                WebReaderOutcome::Fetch { started_ns, result } => match result {
                    Ok((code, final_url, md)) => {
                        let ms = cpu::now_nanos().saturating_sub(started_ns) / 1_000_000;
                        let mut s = shared.borrow_mut();
                        write_web_loaded_status_into(&mut s.web.status, code, ms);
                        s.web.page_url = final_url;
                        s.web.page_text = md;
                        s.scroll_app_to_top(desktop::AppId::Web);
                        s.notify();
                    }
                    Err(e) => {
                        let mut s = shared.borrow_mut();
                        s.web.failed(&e);
                        s.notify();
                    }
                },
                WebReaderOutcome::Search { started_ns, result } => match result {
                    Ok((res, _)) => {
                        let ms = cpu::now_nanos().saturating_sub(started_ns) / 1_000_000;
                        let mut s = shared.borrow_mut();
                        write_web_search_done_status_into(&mut s.web.status, res.len(), ms);
                        s.web.results = res;
                        s.web.page_text.clear();
                        s.scroll_app_to_top(desktop::AppId::Web);
                        s.notify();
                    }
                    Err(e) => {
                        let mut s = shared.borrow_mut();
                        s.web.failed(&e);
                        s.notify();
                    }
                },
            }
        }

        if let Some((_, out)) = self.installer_search.poll()
            && let Some(res) =
                app_installer::finish_search(out.search_gen, &out.query, out.hits, out.errors)
        {
            let note = match res {
                Ok(hits) => {
                    let mut buf = String::with_capacity(32);
                    write_installer_found_toast_into(&mut buf, hits.len());
                    buf
                }
                Err(e) => String::from(NetFailure::new(&e).text),
            };
            let mut s = shared.borrow_mut();
            s.desktop.show_toast(note, cpu::now_nanos());
            s.notify();
        }
    }
}
