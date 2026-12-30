use alloc::string::String;

use cranos_runtime::kernel_lib_spine_hotpath::{format_audio_toast, format_clipboard_sent, join2};

use crate::desktop_loop::DesktopLoop;
use crate::{audio, clipboard, cpu};

impl DesktopLoop {
    pub(in crate::desktop_loop::ui_actions) fn approve_clipboard(
        &mut self,
        binding: cranos_runtime::surface::Binding,
        shown: u64,
    ) {
        let now = cpu::now_nanos();
        let msg = match clipboard::approve_container(binding, Some(shown)) {
            Ok((g, label)) => format_clipboard_sent(g, &label),
            Err(e) => join2("Clipboard: ", e),
        };
        let mut sh = self.shared.borrow_mut();
        sh.desktop.show_toast(msg, now);
        sh.notify();
    }

    pub(in crate::desktop_loop::ui_actions) fn toggle_container_clipboard_policy(
        &mut self,
        binding: cranos_runtime::surface::Binding,
    ) {
        let now = cpu::now_nanos();
        if let Some((pol, label)) = clipboard::toggle_container_policy(binding) {
            let mut sh = self.shared.borrow_mut();
            sh.desktop.show_toast(
                match pol {
                    cranos_runtime::clipboard::ClipboardPolicy::Auto => {
                        join2(&label, " reads the clipboard without a question")
                    }
                    cranos_runtime::clipboard::ClipboardPolicy::Manual => {
                        join2(&label, " gets the clipboard only from you")
                    }
                },
                now,
            );
            sh.notify();
        }
    }

    pub(in crate::desktop_loop::ui_actions) fn select_clipboard_entry(&mut self, generation: u64) {
        let now = cpu::now_nanos();
        if clipboard::select_history(generation).is_some() {
            let mut sh = self.shared.borrow_mut();
            sh.desktop
                .show_toast(String::from("The clipboard holds this text again"), now);
            sh.notify();
        }
    }

    pub(in crate::desktop_loop::ui_actions) fn delete_clipboard_entry(&mut self, generation: u64) {
        if clipboard::remove_history(generation) {
            self.shared.borrow_mut().notify();
        }
    }

    pub(in crate::desktop_loop::ui_actions) fn clear_clipboard(&mut self) {
        let now = cpu::now_nanos();
        clipboard::clear_history();
        let mut sh = self.shared.borrow_mut();
        sh.desktop
            .show_toast(String::from("Clipboard cleared"), now);
        sh.notify();
    }

    pub(in crate::desktop_loop::ui_actions) fn set_audio_config(
        &mut self,
        audio_cfg: cranos_runtime::audio::AudioConfig,
    ) {
        let now = cpu::now_nanos();
        match audio::apply_config(audio_cfg) {
            Ok(applied) => {
                let label = if applied.muted {
                    String::from("Audio muted")
                } else {
                    format_audio_toast(applied.volume_pct, applied.output_sink.label())
                };
                let mut sh = self.shared.borrow_mut();
                sh.desktop.show_toast(label, now);
                sh.notify();
            }
            Err(err) => {
                let mut sh = self.shared.borrow_mut();
                sh.desktop
                    .show_toast(join2("The sound setting did not change: ", &err), now);
                sh.notify();
            }
        }
    }

    pub(in crate::desktop_loop::ui_actions) fn play_audio_test_chime(&mut self) {
        let now = cpu::now_nanos();
        let ok = audio::play_test_chime();
        let mut sh = self.shared.borrow_mut();
        sh.desktop.show_toast(
            String::from(if ok {
                "Played the test sound"
            } else {
                "The sound is off or has no output"
            }),
            now,
        );
        sh.notify();
    }
}
