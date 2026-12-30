use alloc::borrow::Cow;
use alloc::string::String;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    parse_write_file_payload_into, write_ram_not_found_outcome_into,
    write_read_file_lines_display_into, write_tool_arg_u64_suffix_into,
    write_write_file_ok_outcome_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    write_error_prefixed_into, write_slash_prefixed_into, write_tool_display_into,
};
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use crate::cranscript;
use crate::ext4;
use crate::ntfs;
use crate::tools::schema::{
    ToolOutcome, extract_json_usize, outcome_arg_bracket_err, outcome_pair, outcome_with_display,
};

pub(super) fn read_file(resolved: String, json_payload: &str) -> ToolOutcome {
    let raw_path = extract_json_str_cow(json_payload, "path")
        .or_else(|| extract_json_str_cow(json_payload, "file"))
        .unwrap_or(Cow::Borrowed(""));
    let trimmed = raw_path.trim();
    if trimmed.starts_with("/ram/") || trimmed.starts_with("ram/") {
        return match cranscript::ram_read(trimmed) {
            Some(body) => {
                let len = body.len() as u64;
                outcome_with_display(resolved, body, 36 + trimmed.len(), |display| {
                    write_tool_arg_u64_suffix_into(display, "read_file", trimmed, len, " B");
                })
            }
            None => outcome_pair(
                resolved,
                40 + trimmed.len(),
                36 + trimmed.len(),
                |display, body| {
                    write_ram_not_found_outcome_into(display, body, "read_file", trimmed, "");
                },
            ),
        };
    }
    if trimmed.starts_with("/exfat")
        || trimmed.starts_with("exfat")
        || trimmed.starts_with("/iso")
        || trimmed.starts_with("iso")
    {
        let start_line = extract_json_usize(json_payload, "start_line").unwrap_or(1);
        let max_lines = extract_json_usize(json_payload, "max_lines").unwrap_or(60);
        let is_iso = trimmed.starts_with("/iso") || trimmed.starts_with("iso");
        let label = if is_iso { "ISO" } else { "exFAT" };
        let res = if is_iso {
            crate::iso9660::read_text_file(trimmed, start_line, max_lines, 4096)
        } else {
            crate::exfat::read_text_file(trimmed, start_line, max_lines, 4096)
        };
        return match res {
            Ok(text) => {
                let lines = text.lines().count();
                outcome_with_display(resolved, text, 52 + trimmed.len(), |display| {
                    write_read_file_lines_display_into(
                        display,
                        trimmed,
                        start_line,
                        lines,
                        Some(label),
                    );
                })
            }
            Err(e) => outcome_arg_bracket_err(resolved, "read_file", trimmed, e),
        };
    }
    if trimmed.starts_with("/ntfs") || trimmed.starts_with("ntfs") {
        let start_line = extract_json_usize(json_payload, "start_line").unwrap_or(1);
        let max_lines = extract_json_usize(json_payload, "max_lines").unwrap_or(60);
        return match ntfs::read_text_file(trimmed, start_line, max_lines, 2400) {
            Ok(text) => {
                let lines = text.lines().count();
                outcome_with_display(resolved, text, 52 + trimmed.len(), |display| {
                    write_read_file_lines_display_into(
                        display,
                        trimmed,
                        start_line,
                        lines,
                        Some("NTFS"),
                    );
                })
            }
            Err(e) => outcome_arg_bracket_err(resolved, "read_file", trimmed, e),
        };
    }
    let mut norm_buf = String::new();
    let norm: &str = if trimmed.starts_with('/') || trimmed.starts_with("vol") {
        trimmed
    } else {
        write_slash_prefixed_into(&mut norm_buf, trimmed);
        &norm_buf
    };
    let start_line = extract_json_usize(json_payload, "start_line").unwrap_or(1);
    let max_lines = extract_json_usize(json_payload, "max_lines").unwrap_or(60);
    match ext4::read_text_file(norm, start_line, max_lines, 2400) {
        Ok(text) => {
            let lines = text.lines().count();
            outcome_with_display(resolved, text, 48 + norm.len(), |display| {
                write_read_file_lines_display_into(display, norm, start_line, lines, None);
            })
        }
        Err(e) => outcome_arg_bracket_err(resolved, "read_file", norm, e),
    }
}

pub(in crate::tools) fn exec_write_file_tool(json_payload: &str) -> ToolOutcome {
    let resolved = String::from("write_file");
    let mut path = String::with_capacity(64);
    let mut content = String::new();
    let append = match parse_write_file_payload_into(json_payload, &mut path, &mut content) {
        Ok(v) => v,
        Err(e) => {
            return outcome_pair(resolved, 28 + e.len(), 8 + e.len(), |display, body| {
                write_error_prefixed_into(body, e);
                write_tool_display_into(display, "write_file", body);
            });
        }
    };
    let op = if append {
        cranscript::ram_append(&path, &content)
    } else {
        cranscript::ram_write(&path, &content)
    };
    match op {
        Ok(n) => outcome_pair(
            resolved,
            44 + path.len(),
            44 + path.len(),
            |display, body| {
                write_write_file_ok_outcome_into(display, body, &path, n, append);
            },
        ),
        Err(e) => outcome_arg_bracket_err(resolved, "write_file", &path, e),
    }
}
