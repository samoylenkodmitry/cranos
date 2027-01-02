use alloc::string::String;

use cranos_runtime::kernel_core_loop_hotpath::write_json_err_strict_into;

use crate::desktop_loop::DesktopLoop;
use crate::ui::UiAction;
use crate::{desktop, file_ops, net, tools};

pub(super) enum AppActionOutcome {
    Handled,
    Responded,
    Unmatched,
}

impl DesktopLoop {
    pub(super) fn dispatch_app_action(
        &mut self,
        act: &str,
        conn_idx: usize,
        payload: &str,
    ) -> AppActionOutcome {
        if act.eq_ignore_ascii_case("kiwix_search") {
            let q = tools::extract_json_str(payload, "query").unwrap_or_default();
            let arch = tools::extract_json_str(payload, "archive");
            let mut s = self.shared.borrow_mut();
            s.desktop.open_or_focus(desktop::AppId::Kiwix);
            if let Some(a) = arch {
                s.kiwix.selected_archive = a;
            }
            s.kiwix.query = q;
            s.actions.push(UiAction::KiwixSearch);
            s.notify();
        } else if act.eq_ignore_ascii_case("kiwix_open") {
            let arch = tools::extract_json_str(payload, "archive").unwrap_or_default();
            let path = tools::extract_json_str(payload, "path").unwrap_or_default();
            let mut s = self.shared.borrow_mut();
            s.desktop.open_or_focus(desktop::AppId::Kiwix);
            s.actions.push(UiAction::KiwixOpen {
                archive: arch,
                path,
                offset: 0,
            });
            s.notify();
        } else if act.eq_ignore_ascii_case("terminal") {
            let cmd = tools::extract_json_str(payload, "cmd").unwrap_or_default();
            let mut s = self.shared.borrow_mut();
            s.desktop.open_or_focus(desktop::AppId::Terminal);
            s.actions.push(UiAction::TerminalExec(cmd));
            s.notify();
        } else if act.eq_ignore_ascii_case("files_cd") {
            let path =
                tools::extract_json_str(payload, "path").unwrap_or_else(|| String::from("vol0:/"));
            let mut s = self.shared.borrow_mut();
            s.desktop.open_or_focus(desktop::AppId::Files);
            s.actions.push(UiAction::FilesNavigate(path));
            s.notify();
        } else if act.eq_ignore_ascii_case("files_change") {
            match file_ops::api(payload) {
                Ok(body) => {
                    self.http_resp_scratch.clear();
                    self.http_resp_scratch.reserve(body.len() + 1);
                    self.http_resp_scratch.push_str(&body);
                    self.http_resp_scratch.push('\n');
                    net::finish_http_response(
                        conn_idx,
                        "200 OK",
                        "application/json",
                        self.http_resp_scratch.as_bytes(),
                    );
                }
                Err(why) => {
                    write_json_err_strict_into(&mut self.http_resp_scratch, &why);
                    net::finish_http_response(
                        conn_idx,
                        "400 Bad Request",
                        "application/json",
                        self.http_resp_scratch.as_bytes(),
                    );
                }
            }
            return AppActionOutcome::Responded;
        } else if act.eq_ignore_ascii_case("editor_open") {
            let name = tools::extract_json_str(payload, "name")
                .unwrap_or_else(|| String::from("scratch.cs"));
            let code = tools::extract_json_str(payload, "code").unwrap_or_default();
            let is_asm = payload.contains("\"asm\":true")
                || payload.contains("\"asm\": true")
                || name.ends_with(".asm")
                || name.ends_with(".s");
            let mut s = self.shared.borrow_mut();
            s.actions
                .push(UiAction::OpenSnippetInEditor { name, code, is_asm });
            s.notify();
        } else if act.eq_ignore_ascii_case("editor_save") {
            let mut s = self.shared.borrow_mut();
            s.desktop.open_or_focus(desktop::AppId::Editor);
            s.actions.push(UiAction::EditorSave);
            s.notify();
        } else if act.eq_ignore_ascii_case("editor_run") {
            let mut s = self.shared.borrow_mut();
            s.desktop.open_or_focus(desktop::AppId::Editor);
            s.actions.push(UiAction::EditorRun);
            s.notify();
        } else {
            return AppActionOutcome::Unmatched;
        }
        AppActionOutcome::Handled
    }
}
