// Filesystem browsing, `/ram` workspace, grep, search index, and offline Kiwix ZIM tools.

use alloc::borrow::Cow;
use alloc::string::String;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    IndexFilesSummaryView, parse_write_file_payload_into, write_grep_hits_display_into,
    write_grep_no_matches_into, write_index_files_outcome_into, write_list_files_display_into,
    write_list_files_raw_err_into, write_ram_not_found_outcome_into,
    write_read_file_lines_display_into, write_search_hits_display_into,
    write_tool_arg_bracket_err_into, write_tool_arg_u64_suffix_into, write_tool_u64_suffix_into,
    write_write_file_ok_outcome_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    ZimArticleJsonView, write_error_prefixed_into, write_slash_prefixed_into,
    write_tool_arg_err_display_into, write_tool_display_into, write_zim_read_outcome_into,
};
use cranos_runtime::openai_sse::push_u64_dec;
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;
use cranos_runtime::tools_script_mload_hotpath::{
    write_dir_entry_line_into, write_omitted_footer_into, write_ram_entry_line_into,
};

use crate::cranscript;
use crate::ext4;
use crate::ntfs;

use super::schema::{
    ToolOutcome, extract_json_bool, extract_json_u64, extract_json_usize, outcome_arg_bracket_err,
    outcome_bracket_err, outcome_pair, outcome_with_display,
};

pub(super) fn dispatch(resolved: String, json_payload: &str) -> ToolOutcome {
    match resolved.as_str() {
        "grep_files" => {
            let raw_path = extract_json_str_cow(json_payload, "path").unwrap_or(Cow::Borrowed("/"));
            let pattern = extract_json_str_cow(json_payload, "pattern")
                .or_else(|| extract_json_str_cow(json_payload, "query"))
                .unwrap_or(Cow::Borrowed(""));
            let mode = extract_json_str_cow(json_payload, "mode").unwrap_or(Cow::Borrowed("grep"));
            let trimmed_raw = raw_path.trim();
            let mut norm_buf = String::new();
            let norm: &str = if trimmed_raw.is_empty() {
                "/"
            } else if trimmed_raw.starts_with('/') || trimmed_raw.starts_with("vol") {
                trimmed_raw
            } else {
                write_slash_prefixed_into(&mut norm_buf, trimmed_raw);
                &norm_buf
            };
            if mode.eq_ignore_ascii_case("files") || mode.eq_ignore_ascii_case("name") {
                match ext4::search_files(norm, &pattern, 40) {
                    Ok(hits) => {
                        let hit_count = hits.len();
                        let out = if hits.is_empty() {
                            let mut s = String::with_capacity(32 + pattern.len() + norm.len());
                            write_grep_no_matches_into(&mut s, &pattern, norm);
                            s
                        } else {
                            hits.join("\n")
                        };
                        outcome_with_display(
                            resolved,
                            out,
                            48 + pattern.len() + norm.len(),
                            |display| {
                                write_grep_hits_display_into(
                                    display, true, &pattern, norm, hit_count,
                                );
                            },
                        )
                    }
                    Err(e) => outcome_bracket_err(resolved, "grep_files", e),
                }
            } else {
                match ext4::grep_dir(norm, &pattern, 32) {
                    Ok(out) => {
                        let lines = out.lines().count().saturating_sub(1);
                        outcome_with_display(
                            resolved,
                            out,
                            48 + pattern.len() + norm.len(),
                            |display| {
                                write_grep_hits_display_into(display, false, &pattern, norm, lines);
                            },
                        )
                    }
                    Err(e) => outcome_bracket_err(resolved, "grep_files", e),
                }
            }
        }
        "index_files" => {
            let path = extract_json_str_cow(json_payload, "path").unwrap_or(Cow::Borrowed("/"));
            let max_files = extract_json_u64(json_payload, "max_files").unwrap_or(8000) as usize;
            let max_mb = extract_json_u64(json_payload, "max_mb").unwrap_or(128) as usize;
            match crate::search_index::build_index(&path, max_files, max_mb) {
                Ok(st) => outcome_pair(
                    resolved,
                    64 + st.root.len(),
                    128 + st.root.len(),
                    |display, summary| {
                        write_index_files_outcome_into(
                            display,
                            summary,
                            &IndexFilesSummaryView {
                                docs: st.docs,
                                bytes: st.bytes as u64,
                                trigrams: st.trigrams,
                                terms: st.terms,
                                skipped: st.skipped,
                                root: &st.root,
                                elapsed_ms: st.elapsed_ms,
                            },
                        );
                    },
                ),
                Err(e) => outcome_bracket_err(resolved, "index_files", &e),
            }
        }
        "search_index" => {
            let query = extract_json_str_cow(json_payload, "query")
                .or_else(|| extract_json_str_cow(json_payload, "q"))
                .unwrap_or(Cow::Borrowed(""));
            let mode = extract_json_str_cow(json_payload, "mode").unwrap_or(Cow::Borrowed("bm25"));
            let limit = extract_json_u64(json_payload, "limit").unwrap_or(10) as usize;
            match crate::search_index::query(&query, &mode, limit) {
                Ok((hits, us)) => {
                    let txt = crate::search_index::format_hits_text(&query, &mode, us, &hits);
                    outcome_with_display(resolved, txt, 56 + query.len() + mode.len(), |display| {
                        write_search_hits_display_into(
                            display,
                            "search_index",
                            &query,
                            &mode,
                            hits.len(),
                            us,
                        );
                    })
                }
                Err(e) => outcome_bracket_err(resolved, "search_index", &e),
            }
        }
        "zim_list" => {
            let rescan = extract_json_bool(json_payload, "rescan").unwrap_or(false);
            let list = crate::zim::discover(rescan);
            let count = list.len() as u64;
            let txt = crate::zim::format_catalog_text(&list);
            outcome_with_display(resolved, txt, 40, |display| {
                write_tool_u64_suffix_into(display, "zim_list", "", count, " archive(s)");
            })
        }
        "zim_search" => {
            let query = extract_json_str_cow(json_payload, "query")
                .or_else(|| extract_json_str_cow(json_payload, "q"))
                .unwrap_or(Cow::Borrowed(""));
            let archive = extract_json_str_cow(json_payload, "archive");
            let mode = extract_json_str_cow(json_payload, "mode");
            let limit = extract_json_u64(json_payload, "limit").unwrap_or(8) as usize;
            match crate::zim::search(&query, archive.as_deref(), mode.as_deref(), limit) {
                Ok((hits, arch_used, us)) => {
                    let txt = crate::zim::format_hits_text(&query, &arch_used, us, &hits);
                    outcome_with_display(
                        resolved,
                        txt,
                        56 + query.len() + arch_used.len(),
                        |display| {
                            write_search_hits_display_into(
                                display,
                                "zim_search",
                                &query,
                                &arch_used,
                                hits.len(),
                                us,
                            );
                        },
                    )
                }
                Err(e) => outcome_bracket_err(resolved, "zim_search", &e),
            }
        }
        "zim_read" => {
            let archive =
                extract_json_str_cow(json_payload, "archive").unwrap_or(Cow::Borrowed(""));
            let path = extract_json_str_cow(json_payload, "path").unwrap_or(Cow::Borrowed(""));
            let max_chars = extract_json_u64(json_payload, "max_chars").unwrap_or(4500) as usize;
            let offset = extract_json_u64(json_payload, "offset").unwrap_or(0) as usize;
            match crate::zim::read_article(&archive, &path, max_chars, offset, false) {
                Ok((art, us)) => outcome_pair(
                    resolved,
                    64 + art.archive.len() + art.path.len(),
                    128 + art.title.len() + art.content.len(),
                    |display, txt| {
                        write_zim_read_outcome_into(
                            display,
                            txt,
                            &ZimArticleJsonView {
                                archive: &art.archive,
                                path: &art.path,
                                title: &art.title,
                                mime: &art.mime,
                                total_chars: art.total_chars,
                                offset: art.offset,
                                content: &art.content,
                            },
                            us,
                        );
                    },
                ),
                Err(e) => outcome_bracket_err(resolved, "zim_read", &e),
            }
        }
        "list_files" => {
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
                    let mut out = String::with_capacity(
                        40 + label.len() + trimmed.len() + total.min(60) * 36,
                    );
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
                    write_tool_arg_bracket_err_into(
                        &mut display,
                        &mut body,
                        "list_files",
                        trimmed,
                        e,
                    );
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
                        let mut out =
                            String::with_capacity(40 + trimmed.len() + total.min(50) * 36);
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
        "read_file" => {
            let raw_path = extract_json_str_cow(json_payload, "path")
                .or_else(|| extract_json_str_cow(json_payload, "file"))
                .unwrap_or(Cow::Borrowed(""));
            let trimmed = raw_path.trim();
            if trimmed.starts_with("/ram/") || trimmed.starts_with("ram/") {
                return match cranscript::ram_read(trimmed) {
                    Some(body) => {
                        let len = body.len() as u64;
                        outcome_with_display(resolved, body, 36 + trimmed.len(), |display| {
                            write_tool_arg_u64_suffix_into(
                                display,
                                "read_file",
                                trimmed,
                                len,
                                " B",
                            );
                        })
                    }
                    None => outcome_pair(
                        resolved,
                        40 + trimmed.len(),
                        36 + trimmed.len(),
                        |display, body| {
                            write_ram_not_found_outcome_into(
                                display,
                                body,
                                "read_file",
                                trimmed,
                                "",
                            );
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
        "write_file" => exec_write_file_tool(json_payload),
        _ => unreachable!("files::dispatch called with non-files tool"),
    }
}

pub(super) fn exec_write_file_tool(json_payload: &str) -> ToolOutcome {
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
