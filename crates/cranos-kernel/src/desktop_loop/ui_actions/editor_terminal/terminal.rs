use alloc::string::String;

use cranos_runtime::kernel_lib_spine_hotpath::join2;

use crate::{desktop, kprintln, tools, tools_look};

use super::super::super::{DesktopLoop, PassState};

impl DesktopLoop {
    pub(in super::super) fn terminal_overflow(&mut self) {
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

    pub(in super::super) fn terminal_exec(&mut self, cmd: &str, pass: &mut PassState) {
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
