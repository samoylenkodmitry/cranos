use alloc::string::String;

use cranos_runtime::desktop_host_openai_hotpath::{
    truncate_utf8_chars_in_place, write_ring3_ok_into, write_terminal_ls_entry_into,
};
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::{
    append_cranscript_result_into, prepend_str_in_place, trim_string_in_place,
};
use cranos_runtime::kernel_desktop_reg_wififw_hotpath::{
    TerminalSysInfoView, write_terminal_sys_info_into,
};

use super::fs_browse::{list_any_dir, read_any_text};

fn terminal_ls_target(trimmed: &str) -> Option<&str> {
    let rest = trimmed.strip_prefix("ls")?;
    if !rest.is_empty() && !rest.starts_with(' ') {
        return None;
    }
    Some(if rest.trim().is_empty() {
        "vol0:/"
    } else {
        rest.trim()
    })
}

fn format_terminal_ls(target: &str) -> (u8, String) {
    match list_any_dir(target) {
        Ok(ents) => {
            let count = ents.len().min(60);
            let mut out = String::with_capacity(count * 32 + 8);
            for e in ents.iter().take(60) {
                write_terminal_ls_entry_into(&mut out, &e.name, e.is_dir, e.size);
            }
            if out.is_empty() {
                out.push_str("(empty)");
            }
            (0, out)
        }
        Err(mut e) => {
            prepend_str_in_place(&mut e, "ls error: ");
            (3, e)
        }
    }
}

fn format_terminal_cat(path: &str) -> (u8, String) {
    match read_any_text(path) {
        Ok(mut txt) => {
            truncate_utf8_chars_in_place(&mut txt, 2400);
            (0, txt)
        }
        Err(mut e) => {
            prepend_str_in_place(&mut e, "cat error: ");
            (3, e)
        }
    }
}

/// Returns true when the terminal command reads disks and should run cooperatively via
/// [`exec_terminal_later`].
pub fn is_async_terminal_command(cmd: &str) -> bool {
    let trimmed = cmd.trim();
    trimmed.eq_ignore_ascii_case("smart")
        || trimmed.eq_ignore_ascii_case("zims")
        || terminal_ls_target(trimmed).is_some()
        || trimmed.starts_with("cat ")
}

/// Cooperative executor for disk-reading built-in terminal commands (`smart`, `zims`, `ls`, `cat`).
pub async fn exec_terminal_later(cmd: String) -> (u8, String) {
    let trimmed = cmd.trim();
    if trimmed.eq_ignore_ascii_case("smart") {
        let health = crate::nvme::health_later().await;
        let gpt = if health.is_empty() {
            String::new()
        } else {
            crate::read_later::read_later(crate::nvme::gpt_report).await
        };
        let mut s = crate::nvme::format_smart_and_gpt(&health, &gpt);
        s.push('\n');
        s.push_str(&crate::ahci::smart_report());
        return (0, s);
    }
    if trimmed.eq_ignore_ascii_case("zims") {
        let list = crate::zim::discover_later(false).await;
        return (0, crate::zim::format_catalog_text(&list));
    }
    if let Some(target) = terminal_ls_target(trimmed) {
        let target = String::from(target);
        return crate::read_later::read_later(|| format_terminal_ls(&target)).await;
    }
    if let Some(rest) = trimmed.strip_prefix("cat ") {
        let path = String::from(rest.trim());
        return crate::read_later::read_later(|| format_terminal_cat(&path)).await;
    }
    let (kind, out, _, _) = exec_terminal(trimmed);
    (kind, out)
}

/// Runs a built-in shell shortcut, `asm <x86>` Ring-3 sandbox call, or CranScript snippet.
/// Returns `(kind: 0|2|3, output_text, drew_canvas, interactive_canvas)`.
pub fn exec_terminal(cmd: &str) -> (u8, String, bool, bool) {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return (0, String::new(), false, false);
    }
    if trimmed.eq_ignore_ascii_case("help") {
        return (
            2,
            String::from(
                "Commands: help | clear | sys | smart | zims | adb <cmd> | ls <path> | cat <path> | ping <host> | asm <x86_64> | toolchain verify <sha256> [commit] | toolchain status/cancel <id> | write_file <json> | rust_app <json> | vm_exec <json> | driver <json> | <CranScript code>",
            ),
            false,
            false,
        );
    }
    if trimmed.eq_ignore_ascii_case("adb")
        || trimmed
            .get(..4)
            .is_some_and(|p| p.eq_ignore_ascii_case("adb "))
    {
        let args = trimmed.get(3..).unwrap_or("").trim();
        return match crate::adb::exec_cli(args) {
            Ok(out) => (2, out, false, false),
            Err(mut err) => {
                prepend_str_in_place(&mut err, "adb error: ");
                (3, err, false, false)
            }
        };
    }
    if trimmed.eq_ignore_ascii_case("sys") {
        let p = crate::power::snapshot();
        let m = crate::mem::stats();
        let ahci_summary = crate::ahci::summary_line();
        let net_summary = crate::net::summary_line();
        let view = TerminalSysInfoView {
            release: crate::RELEASE,
            physical_cores: crate::smp::physical_cores(),
            total_bytes: m.total_bytes as u64,
            allocated_bytes: m.allocated_bytes as u64,
            model_arena_used: m.model_arena_used as u64,
            model_arena_cap: m.model_arena_cap as u64,
            nvme_disks: crate::nvme::disk_count(),
            ahci_summary: &ahci_summary,
            zim_archives: crate::zim::archive_count(),
            cpu_temp_c: p.temp_c.map(i32::from),
            gpu_temp_c: p.gpu_temp_c.map(i32::from),
            net_summary: &net_summary,
        };
        let mut out = String::with_capacity(
            160 + view.release.len() + view.ahci_summary.len() + view.net_summary.len(),
        );
        write_terminal_sys_info_into(&mut out, &view);
        return (2, out, false, false);
    }
    if trimmed.eq_ignore_ascii_case("smart") {
        let mut s = crate::nvme::smart_and_gpt_report();
        s.push('\n');
        s.push_str(&crate::ahci::smart_report());
        return (0, s, false, false);
    }
    if trimmed.eq_ignore_ascii_case("uibench") {
        return match crate::nvgpu_ui::run_ui_bench() {
            Ok(mut j) => {
                trim_string_in_place(&mut j);
                (2, j, false, false)
            }
            Err(mut e) => {
                prepend_str_in_place(&mut e, "uibench error: ");
                (3, e, false, false)
            }
        };
    }
    if trimmed.eq_ignore_ascii_case("zims") {
        let list = crate::zim::discover(false);
        return (0, crate::zim::format_catalog_text(&list), false, false);
    }
    if let Some(target) = terminal_ls_target(trimmed) {
        let (kind, out) = format_terminal_ls(target);
        return (kind, out, false, false);
    }
    if let Some(rest) = trimmed.strip_prefix("cat ") {
        let (kind, out) = format_terminal_cat(rest.trim());
        return (kind, out, false, false);
    }
    if let Some(rest) = trimmed.strip_prefix("ping ") {
        return match crate::net::ping(rest.trim(), 2) {
            Ok(r) => (2, r, false, false),
            Err(e) => {
                let mut msg = String::with_capacity("ping error: ".len() + e.len());
                msg.push_str("ping error: ");
                msg.push_str(e);
                (3, msg, false, false)
            }
        };
    }
    if let Some(code) = trimmed.strip_prefix("asm ") {
        let res = crate::sandbox::exec_x86_ring3(code.trim(), 0, 0, 0, 0, 250);
        return match res {
            Ok(ok) => {
                let mut out = String::with_capacity(72);
                write_ring3_ok_into(&mut out, ok.rax, ok.elapsed_ns);
                (2, out, false, false)
            }
            Err(e) => {
                let mut out = String::with_capacity(64);
                out.push_str("sandbox: ");
                match e {
                    crate::sandbox::SandboxError::NotReady(msg) => {
                        out.push_str("not ready: ");
                        out.push_str(msg);
                    }
                    crate::sandbox::SandboxError::Assemble(msg) => {
                        out.push_str("assemble: ");
                        out.push_str(&msg);
                    }
                    crate::sandbox::SandboxError::Fault(f) => {
                        out.push_str("fault vec=");
                        let mut dec = [0u8; 20];
                        let mut v = f.fault.vector;
                        let mut pos = dec.len();
                        loop {
                            pos -= 1;
                            dec[pos] = b'0' + (v % 10) as u8;
                            v /= 10;
                            if v == 0 {
                                break;
                            }
                        }
                        if let Ok(s) = core::str::from_utf8(&dec[pos..]) {
                            out.push_str(s);
                        }
                        out.push_str(" rip=0x");
                        const HEX: &[u8; 16] = b"0123456789abcdef";
                        let mut hbuf = [0u8; 16];
                        for (i, b) in hbuf.iter_mut().enumerate() {
                            *b = HEX[((f.fault.rip >> ((15 - i) * 4)) & 0xF) as usize];
                        }
                        if let Ok(s) = core::str::from_utf8(&hbuf) {
                            out.push_str(s);
                        }
                        if !f.pf_reason.is_empty() {
                            out.push_str(" (");
                            out.push_str(&f.pf_reason);
                            out.push(')');
                        }
                    }
                }
                (3, out, false, false)
            }
        };
    }
    match crate::cranscript::run_script(trimmed, None) {
        Ok(mut r) => {
            append_cranscript_result_into(&mut r.output, &r.return_val, r.elapsed_us);
            (2, r.output, r.drew_canvas, r.interactive_canvas)
        }
        Err(mut e) => {
            prepend_str_in_place(&mut e.message, "error: ");
            (3, e.message, e.drew_canvas, false)
        }
    }
}
