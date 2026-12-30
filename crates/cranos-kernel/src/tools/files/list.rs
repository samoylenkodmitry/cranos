use alloc::borrow::Cow;
use alloc::string::String;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    write_list_files_display_into, write_list_files_raw_err_into, write_tool_arg_bracket_err_into,
    write_tool_arg_u64_suffix_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    write_slash_prefixed_into, write_tool_arg_err_display_into,
};
use cranos_runtime::openai_sse::push_u64_dec;
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;
use cranos_runtime::tools_script_mload_hotpath::{
    write_dir_entry_line_into, write_omitted_footer_into, write_ram_entry_line_into,
};

use crate::cranscript;
use crate::ext4;
use crate::ntfs;
use crate::tools::schema::{
    ToolOutcome, outcome_arg_bracket_err, outcome_pair, outcome_with_display,
};

pub(super) fn list_files(resolved: String, json_payload: &str) -> ToolOutcome {
    let raw_path = extract_json_str_cow(json_payload, "path")
        .or_else(|| extract_json_str_cow(json_payload, "dir"))
        .or_else(|| extract_json_str_cow(json_payload, "directory"))
        .unwrap_or(Cow::Borrowed("/"));
    let trimmed = raw_path.trim();
    if trimmed == "/ram" || trimmed == "/ram/" || trimmed == "ram" {
        let files = cranscript::ram_list();
        let count = files.len() as u64;
        let mut out = String::with_capacity(28 + files.len() * 36);
        out.push_str("dir /ram (");
        push_u64_dec(&mut out, count);
        out.push_str(" files):\n");
        for (p, sz) in &files {
            write_ram_entry_line_into(&mut out, p, *sz);
        }
        return outcome_with_display(resolved, out, 44, |display| {
            write_tool_arg_u64_suffix_into(display, "list_files", "/ram", count, " files");
        });
    }
    if trimmed.starts_with("/exfat")
        || trimmed.starts_with("exfat")
        || trimmed.starts_with("/iso")
        || trimmed.starts_with("iso")
    {
        let is_iso = trimmed.starts_with("/iso") || trimmed.starts_with("iso");
        let label = if is_iso { "ISO" } else { "exFAT" };
        let fmt_ok = |total: usize, items: &mut dyn Iterator<Item = (&str, bool, u64)>| {
            let mut out =
                String::with_capacity(40 + label.len() + trimmed.len() + total.min(60) * 36);
            out.push_str(label);
            out.push_str(" dir ");
            out.push_str(trimmed);
            out.push_str(" (");
            push_u64_dec(&mut out, total as u64);
            out.push_str(" entries):\n");
            for (name, is_dir, size) in items.take(60) {
                write_dir_entry_line_into(&mut out, name, is_dir, size, true);
            }
            if total > 60 {
                write_omitted_footer_into(&mut out, total - 60);
            }
            let mut display = String::with_capacity(44 + trimmed.len());
            write_list_files_display_into(&mut display, trimmed, total, Some(label));
            (display, out)
        };
        let fmt_err = |e: &'static str| {
            let mut display = String::with_capacity(32 + trimmed.len() + e.len());
            let mut body = String::with_capacity(8 + e.len());
            write_tool_arg_bracket_err_into(&mut display, &mut body, "list_files", trimmed, e);
            (display, body)
        };
        let (display, body) = if is_iso {
            match crate::iso9660::list_dir(trimmed) {
                Ok(entries) => fmt_ok(
                    entries.len(),
                    &mut entries.iter().map(|e| (e.name.as_str(), e.is_dir, e.size)),
                ),
                Err(e) => fmt_err(e),
            }
        } else {
            match crate::exfat::list_dir(trimmed) {
                Ok(entries) => fmt_ok(
                    entries.len(),
                    &mut entries.iter().map(|e| (e.name.as_str(), e.is_dir, e.size)),
                ),
                Err(e) => fmt_err(e),
            }
        };
        return ToolOutcome::plain(resolved, display, body);
    }
    if trimmed.starts_with("/ntfs") || trimmed.starts_with("ntfs") {
        return match ntfs::list_dir(trimmed) {
            Ok(entries) => {
                let total = entries.len();
                let mut out = String::with_capacity(40 + trimmed.len() + total.min(50) * 36);
                out.push_str("NTFS dir ");
                out.push_str(trimmed);
                out.push_str(" (");
                push_u64_dec(&mut out, total as u64);
                out.push_str(" entries):\n");
                for e in entries.iter().take(50) {
                    write_dir_entry_line_into(&mut out, &e.name, e.is_dir, e.size, true);
                }
                if total > 50 {
                    write_omitted_footer_into(&mut out, total - 50);
                }
                outcome_with_display(resolved, out, 48 + trimmed.len(), |display| {
                    write_list_files_display_into(display, trimmed, total, Some("NTFS"));
                })
            }
            Err(e) => outcome_arg_bracket_err(resolved, "list_files", trimmed, e),
        };
    }
    let mut norm_buf = String::new();
    let norm: &str = if trimmed.is_empty() {
        "/"
    } else if trimmed.starts_with('/') || trimmed.starts_with("vol") {
        trimmed
    } else {
        write_slash_prefixed_into(&mut norm_buf, trimmed);
        &norm_buf
    };
    match ext4::list_dir(norm) {
        Ok(entries) => {
            let total = entries.len();
            let mut out = String::with_capacity(32 + norm.len() + total.min(40) * 36);
            out.push_str("dir ");
            out.push_str(norm);
            out.push_str(" (");
            push_u64_dec(&mut out, total as u64);
            out.push_str(" entries):\n");
            for e in entries.iter().take(40) {
                write_dir_entry_line_into(&mut out, &e.name, e.is_dir, e.size, true);
            }
            if total > 40 {
                write_omitted_footer_into(&mut out, total - 40);
            }
            outcome_with_display(resolved, out, 44 + norm.len(), |display| {
                write_list_files_display_into(display, norm, total, None);
            })
        }
        Err(e) => outcome_pair(
            resolved,
            36 + norm.len() + e.len(),
            48 + norm.len() + e.len() + json_payload.len().min(128),
            |display, body| {
                write_tool_arg_err_display_into(display, "list_files", norm, e);
                write_list_files_raw_err_into(body, e, norm, json_payload);
            },
        ),
    }
}
