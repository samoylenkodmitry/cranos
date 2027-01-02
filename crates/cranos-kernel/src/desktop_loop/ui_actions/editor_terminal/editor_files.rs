use cranos_runtime::kernel_lib_spine_hotpath::{
    format_editor_ai_prompt, format_ram_target, format_saved_ram_toast, join3, write_join2_into,
};

use crate::desktop_llm::{set_str_in_place, start_prompt};
use crate::desktop_nav::raise_builtin_window;
use crate::ui::UiAction;
use crate::{cpu, cranscript, desktop, work_state};

use super::super::super::DesktopLoop;

impl DesktopLoop {
    pub(in super::super) fn editor_new(&mut self) {
        let mut s = self.shared.borrow_mut();
        let is_asm = s.editor.is_asm;
        s.open_in_editor(
            if is_asm {
                "untitled.asm"
            } else {
                "untitled.cs"
            },
            if is_asm {
                "mov rax, 42\nret"
            } else {
                "return 42;"
            },
            is_asm,
        );
        work_state::editor_open_unsaved();
        s.editor.ram_files = cranscript::ram_list();
        s.desktop.open_or_focus(desktop::AppId::Editor);
        s.notify();
        drop(s);
        let _ = raise_builtin_window(&mut self.ui, desktop::AppId::Editor);
    }

    pub(in super::super) fn editor_open(&mut self, path: &str) {
        if let Some(src) = cranscript::ram_read(path) {
            let is_asm = path.ends_with(".asm") || path.ends_with(".s");
            {
                let mut s = self.shared.borrow_mut();
                s.open_in_editor(path, &src, is_asm);
                s.editor.dirty = false;
                // `/ram` files are volatile RAM-only copies lost on restart.
                work_state::editor_open_ram();
                s.editor.ram_files = cranscript::ram_list();
                s.desktop.open_or_focus(desktop::AppId::Editor);
                s.notify();
            }
            let _ = raise_builtin_window(&mut self.ui, desktop::AppId::Editor);
        }
    }

    pub(in super::super) fn editor_save(&mut self) {
        let (raw_name, src) = {
            let s = self.shared.borrow();
            (s.editor.filename.clone(), s.editor.source.clone())
        };
        let save_token = work_state::editor_begin_save();
        let target = format_ram_target(raw_name.trim().trim_start_matches("/ram/"));
        match cranscript::ram_hot_reload(&target, &src) {
            Ok(n) => {
                work_state::editor_finish_save(
                    save_token,
                    cranos_runtime::work_state::SaveOutcome::Volatile,
                );
                let mut s = self.shared.borrow_mut();
                s.editor.dirty = false;
                s.editor.ram_files = cranscript::ram_list();
                s.editor.output_ok = true;
                s.editor.last_error.clear();
                if s.editor.status.capacity() < 24 {
                    s.editor.status.reserve(24);
                }
                s.editor.status.clear();
                s.editor.status.push_str("Saved, ");
                cranos_shell::files::bytes_text_into(n as u64, &mut s.editor.status);
                s.desktop
                    .show_toast(format_saved_ram_toast(&target), cpu::now_nanos());
                s.notify();
            }
            Err(e) => {
                work_state::editor_finish_save(
                    save_token,
                    cranos_runtime::work_state::SaveOutcome::Failed,
                );
                let mut s = self.shared.borrow_mut();
                write_join2_into(
                    &mut s.editor.output,
                    "The text has an error, so the saved file did not change:\n",
                    &e,
                );
                s.editor.last_error = e;
                set_str_in_place(&mut s.editor.status, "Not saved");
                s.editor.output_ok = false;
                s.notify();
            }
        }
    }

    pub(in super::super) fn editor_ask_ai(&mut self, fix_mode: bool) {
        if self.session.as_ref().is_some_and(|s| !s.is_busy()) {
            let (fname, src, is_asm, err, max_tok) = {
                let s = self.shared.borrow();
                (
                    s.editor.filename.clone(),
                    s.editor.source.clone(),
                    s.editor.is_asm,
                    s.editor.last_error.clone(),
                    s.max_gen_tokens,
                )
            };
            let lang = if is_asm { "asm" } else { "cranscript" };
            let prompt = format_editor_ai_prompt(fix_mode, &fname, lang, &src, &err);
            self.shared
                .borrow_mut()
                .desktop
                .open_or_focus(desktop::AppId::Chat);
            let _ = raise_builtin_window(&mut self.ui, desktop::AppId::Chat);
            start_prompt(
                &self.shared,
                &mut self.session,
                prompt,
                false,
                false,
                max_tok,
            );
        }
    }

    pub(in super::super) fn open_snippet_in_editor(
        &mut self,
        name: &str,
        code: &str,
        is_asm: bool,
    ) {
        {
            let mut s = self.shared.borrow_mut();
            let is_template = desktop::EDITOR_TEMPLATES
                .iter()
                .any(|&(tname, tasm, tsrc)| tname == name && tasm == is_asm && tsrc == code);
            s.open_in_editor(name, code, is_asm);
            if is_template {
                work_state::editor_open_clean();
            } else {
                work_state::editor_open_unsaved();
            }
            s.editor.ram_files = cranscript::ram_list();
            s.desktop.open_or_focus(desktop::AppId::Editor);
            s.desktop
                .show_toast(join3("Opened ", name, " in Code Studio"), cpu::now_nanos());
            s.notify();
        }
        let _ = raise_builtin_window(&mut self.ui, desktop::AppId::Editor);
    }

    pub(in super::super) fn run_code_snippet(&mut self, code: &str, is_asm: bool) {
        {
            let mut s = self.shared.borrow_mut();
            s.open_in_editor(
                if is_asm { "snippet.asm" } else { "snippet.cs" },
                code,
                is_asm,
            );
            work_state::editor_open_unsaved();
            s.editor.ram_files = cranscript::ram_list();
            s.desktop.open_or_focus(desktop::AppId::Editor);
            s.actions.push(UiAction::EditorRun);
            s.notify();
        }
        let _ = raise_builtin_window(&mut self.ui, desktop::AppId::Editor);
    }
}
