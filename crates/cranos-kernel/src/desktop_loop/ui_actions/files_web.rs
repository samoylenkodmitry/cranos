use alloc::string::String;

use cranos_runtime::kernel_lib_spine_hotpath::{
    join2, write_join2_into, write_saved_default_status_into, write_u64_wrapped_into,
};

use crate::ui::UiAction;
use crate::{cpu, desktop, files_ui, intents, search_index, system_config, tools_look};

use super::super::DesktopLoop;

impl DesktopLoop {
    pub(super) fn kiwix_history_back(&mut self) {
        let prev = self.shared.borrow_mut().kiwix.history.pop();
        if let Some((arch, path, _)) = prev {
            tools_look::kiwix_open(&self.shared, arch, path, 0, true);
        }
    }

    pub(super) fn kiwix_search(&mut self) {
        let (q, arch, mode) = {
            let s = self.shared.borrow();
            (
                s.kiwix.query.clone(),
                s.kiwix.selected_archive.clone(),
                s.kiwix.mode.clone(),
            )
        };
        if !q.trim().is_empty() {
            tools_look::kiwix_search(&self.shared, q, arch, mode);
        }
    }

    pub(super) fn files_toggle_hidden(&mut self) {
        let mut s = self.shared.borrow_mut();
        s.files.show_hidden = !s.files.show_hidden;
        s.scroll_app_to_top(desktop::AppId::Files);
        s.notify();
    }

    pub(super) fn files_open(&mut self, path: &str) {
        if let Err(e) = intents::dispatch_open(path, None, None, &self.shared) {
            let mut s = self.shared.borrow_mut();
            write_join2_into(&mut s.files.status, "Open error: ", &e);
            s.desktop
                .show_toast(join2("The file did not open: ", &e), cpu::now_nanos());
            s.notify();
        }
    }

    pub(super) fn files_open_with(
        &mut self,
        path: &str,
        target: cranos_runtime::intent::IntentTarget,
    ) {
        if let Err(e) = intents::dispatch_open(path, None, Some(target), &self.shared) {
            let mut s = self.shared.borrow_mut();
            write_join2_into(&mut s.files.status, "Open With error: ", &e);
            s.desktop
                .show_toast(join2("The file did not open: ", &e), cpu::now_nanos());
            s.notify();
        }
    }

    pub(super) fn files_set_default(
        &mut self,
        media: cranos_runtime::intent::MediaType,
        verb: cranos_runtime::intent::IntentVerb,
        target: cranos_runtime::intent::IntentTarget,
    ) {
        match system_config::apply_change(system_config::ConfigChange::SetIntent {
            media,
            verb,
            target,
        }) {
            Ok(_) => {
                let mut s = self.shared.borrow_mut();
                if !s.files.selected_path.is_empty() {
                    let res = intents::resolve_for_path(&s.files.selected_path, Some(verb));
                    s.files.intent_resolution = Some(res);
                }
                write_saved_default_status_into(&mut s.files.status, media.mime(), verb.as_str());
                s.notify();
            }
            Err(e) => {
                let mut s = self.shared.borrow_mut();
                write_join2_into(&mut s.files.status, "Save default failed: ", &e);
                s.notify();
            }
        }
    }

    pub(super) fn files_clear_default(
        &mut self,
        media: cranos_runtime::intent::MediaType,
        verb: cranos_runtime::intent::IntentVerb,
    ) {
        match system_config::apply_change(system_config::ConfigChange::ClearIntent { media, verb })
        {
            Ok(_) => {
                let mut s = self.shared.borrow_mut();
                if !s.files.selected_path.is_empty() {
                    let res = intents::resolve_for_path(&s.files.selected_path, Some(verb));
                    s.files.intent_resolution = Some(res);
                }
                write_join2_into(&mut s.files.status, "Reset default for ", media.mime());
                s.notify();
            }
            Err(e) => {
                let mut s = self.shared.borrow_mut();
                write_join2_into(&mut s.files.status, "Reset default failed: ", &e);
                s.notify();
            }
        }
    }

    pub(super) fn files_query(&mut self) {
        let (q, m) = {
            let s = self.shared.borrow();
            (s.files.search_query.clone(), s.files.search_mode.clone())
        };
        if q.trim().is_empty() {
            let mut s = self.shared.borrow_mut();
            s.files.search = None;
            s.notify();
        } else if tools_look::is_search_indexing() {
            tools_look::queue_search_query();
            let mut s = self.shared.borrow_mut();
            s.files.reading = true;
            s.notify();
        } else if search_index::stats().is_none() {
            let mut s = self.shared.borrow_mut();
            s.files.search = Some(files_ui::FilesSearch::NoIndex);
            s.files.reading = false;
            s.notify();
        } else {
            match search_index::query(&q, &m, 20) {
                Ok((hits, us)) => {
                    let mut s = self.shared.borrow_mut();
                    write_u64_wrapped_into(&mut s.files.status, "Searched in ", us, " us");
                    s.files.search = Some(files_ui::FilesSearch::Hits(hits.into()));
                    s.files.reading = false;
                    s.notify();
                }
                Err(e) => {
                    let mut s = self.shared.borrow_mut();
                    write_join2_into(&mut s.files.status, "Search error: ", &e);
                    s.notify();
                }
            }
        }
    }

    pub(super) fn web_go(&mut self) {
        let (q, eng) = {
            let s = self.shared.borrow();
            (s.web.query.clone(), s.web.engine.clone())
        };
        let qt = q.trim();
        if qt.starts_with("http://") || qt.starts_with("https://") {
            self.shared
                .borrow_mut()
                .actions
                .push(UiAction::WebFetch(String::from(qt)));
        } else if !qt.is_empty() {
            self.net_tasks
                .start_web_search(&self.shared, String::from(qt), eng);
        }
    }
}
