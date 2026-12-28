use alloc::string::String;

use cranos_runtime::kernel_lib_npt_pass2_hotpath::{
    FaultInfoView, SandboxErrorView, SandboxFaultView, write_sandbox_error_debug_into,
};
use cranos_runtime::kernel_lib_spine_hotpath::{
    format_editor_ai_prompt, format_ram_target, format_saved_ram_toast, join2, join3,
    write_asm_output_into, write_join2_into, write_script_output_into, write_u64_wrapped_into,
};

use crate::desktop_llm::{set_str_in_place, start_prompt};
use crate::desktop_nav::raise_builtin_window;
use crate::ui::UiAction;
use crate::{cpu, cranscript, desktop, kprintln, sandbox, tools, tools_look, work_state};

use super::super::{DesktopLoop, PassState};

impl DesktopLoop {
    pub(super) fn run_ram_script(&mut self, path: &str, pass: &mut PassState) {
        if let Some(src) = cranscript::ram_read(path) {
            match cranscript::run_script(&src, None) {
                Ok(r) => {
                    kprintln!(
                        "[ram-app] {} -> {} ({}us)",
                        path,
                        r.return_val,
                        r.elapsed_us
                    );
                    if r.drew_canvas {
                        pass.need_full_repaint = true;
                        pass.hold_static_canvas = !r.interactive_canvas;
                    }
                }
                Err(e) => {
                    kprintln!("[ram-app] {} error: {}", path, e.message);
                    if e.drew_canvas {
                        pass.need_full_repaint = true;
                        pass.hold_static_canvas = false;
                    }
                }
            }
        }
    }

    pub(super) fn editor_new(&mut self) {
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

    pub(super) fn editor_open(&mut self, path: &str) {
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

    pub(super) fn editor_save(&mut self) {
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

    pub(super) fn editor_run(&mut self, pass: &mut PassState) {
        let (src, is_asm) = {
            let s = self.shared.borrow();
            (s.editor.source.clone(), s.editor.is_asm)
        };
        if is_asm {
            let joined = sandbox::clean_asm_source(&src);
            match sandbox::exec_x86_ring3(&joined, 0, 0, 0, 0, 250) {
                Ok(ok) => {
                    let mut s = self.shared.borrow_mut();
                    write_asm_output_into(
                        &mut s.editor.output,
                        ok.rax,
                        ok.scratch_nonzero_qwords.first().copied(),
                        ok.code_bytes,
                        ok.elapsed_ns,
                    );
                    s.editor.output_ok = true;
                    s.editor.last_error.clear();
                    write_u64_wrapped_into(
                        &mut s.editor.status,
                        "Finished in ",
                        ok.elapsed_ns,
                        " ns",
                    );
                    s.notify();
                }
                Err(e) => {
                    let mut s = self.shared.borrow_mut();
                    let ed = &mut s.editor;
                    let view = match &e {
                        sandbox::SandboxError::NotReady(msg) => SandboxErrorView::NotReady(msg),
                        sandbox::SandboxError::Assemble(msg) => SandboxErrorView::Assemble(msg),
                        sandbox::SandboxError::Fault(f) => {
                            SandboxErrorView::Fault(SandboxFaultView {
                                fault: FaultInfoView {
                                    vector: f.fault.vector,
                                    error_code: f.fault.error_code,
                                    rip: f.fault.rip,
                                    cr2: f.fault.cr2,
                                    rsp: f.fault.rsp,
                                    rax: f.fault.rax,
                                    rbx: f.fault.rbx,
                                    rcx: f.fault.rcx,
                                    rdx: f.fault.rdx,
                                    rsi: f.fault.rsi,
                                    rdi: f.fault.rdi,
                                },
                                elapsed_ns: f.elapsed_ns,
                                code_bytes: f.code_bytes,
                                code_offset: f.code_offset,
                                faulting_bytes_hex: &f.faulting_bytes_hex,
                                pf_reason: &f.pf_reason,
                                patch_hint: &f.patch_hint,
                            })
                        }
                    };
                    write_sandbox_error_debug_into(&mut ed.output, view);
                    ed.last_error.clear();
                    ed.last_error.push_str(&ed.output);
                    ed.output_ok = false;
                    set_str_in_place(&mut ed.status, "Stopped with an error");
                    s.notify();
                }
            }
        } else {
            match cranscript::run_script(&src, None) {
                Ok(r) => {
                    let mut s = self.shared.borrow_mut();
                    write_script_output_into(
                        &mut s.editor.output,
                        &r.output,
                        &r.return_val,
                        r.elapsed_us,
                    );
                    s.editor.output_ok = true;
                    s.editor.last_error.clear();
                    write_u64_wrapped_into(
                        &mut s.editor.status,
                        "Finished in ",
                        r.elapsed_us,
                        " us",
                    );
                    s.notify();
                    if r.drew_canvas {
                        pass.need_full_repaint = true;
                        pass.hold_static_canvas = !r.interactive_canvas;
                    }
                }
                Err(e) => {
                    let mut s = self.shared.borrow_mut();
                    set_str_in_place(&mut s.editor.output, &e.message);
                    s.editor.last_error = e.message;
                    s.editor.output_ok = false;
                    set_str_in_place(&mut s.editor.status, "Stopped with an error");
                    s.notify();
                }
            }
        }
    }

    pub(super) fn editor_ask_ai(&mut self, fix_mode: bool) {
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

    pub(super) fn open_snippet_in_editor(&mut self, name: &str, code: &str, is_asm: bool) {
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

    pub(super) fn run_code_snippet(&mut self, code: &str, is_asm: bool) {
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

    pub(super) fn terminal_overflow(&mut self) {
        {
            let mut s = self.shared.borrow_mut();
            s.terminal.push(
                3,
                String::from("error: terminal command exceeds 2048-byte limit"),
            );
            s.scroll_app_to_end(desktop::AppId::Terminal);
            s.notify();
        }
        kprintln!("[terminal] error: command exceeds 2048-byte limit");
    }

    pub(super) fn terminal_exec(&mut self, cmd: &str, pass: &mut PassState) {
        let trimmed = cmd.trim();
        if trimmed.eq_ignore_ascii_case("clear") {
            let mut s = self.shared.borrow_mut();
            s.terminal.lines.clear();
            s.notify();
        } else if !trimmed.is_empty() {
            {
                let mut s = self.shared.borrow_mut();
                s.terminal.push(1, join2("> ", trimmed));
            }
            if let Some((kind, out)) = tools::terminal_command(trimmed, &mut self.terminal_build) {
                let mut s = self.shared.borrow_mut();
                if !out.is_empty() {
                    s.terminal.push(kind, out);
                }
                s.scroll_app_to_end(desktop::AppId::Terminal);
                s.notify();
            } else if desktop::is_async_terminal_command(trimmed) {
                tools_look::terminal_exec(String::from(trimmed));
                let mut s = self.shared.borrow_mut();
                s.scroll_app_to_end(desktop::AppId::Terminal);
                s.notify();
            } else {
                let (kind, out, drew, inter) = desktop::exec_terminal(trimmed);
                if drew {
                    pass.need_full_repaint = true;
                    pass.hold_static_canvas = !inter;
                }
                let mut s = self.shared.borrow_mut();
                if !out.is_empty() {
                    s.terminal.push(kind, out);
                }
                s.scroll_app_to_end(desktop::AppId::Terminal);
                s.notify();
            }
        }
    }
}
