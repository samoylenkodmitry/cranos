use alloc::string::String;

use crate::tools::schema::{ToolOutcome, outcome_bracket_err};

use super::{io, list, search, zim};

pub(in crate::tools) fn dispatch(resolved: String, json_payload: &str) -> ToolOutcome {
    match resolved.as_str() {
        "grep_files" => search::grep_files(resolved, json_payload),
        "index_files" => search::index_files(resolved, json_payload),
        "search_index" => search::search_index(resolved, json_payload),
        "zim_list" => zim::zim_list(resolved, json_payload),
        "zim_search" => zim::zim_search(resolved, json_payload),
        "zim_read" => zim::zim_read(resolved, json_payload),
        "list_files" => list::list_files(resolved, json_payload),
        "read_file" => io::read_file(resolved, json_payload),
        "write_file" => io::exec_write_file_tool(json_payload),
        _ => outcome_bracket_err(resolved, "files", "unknown files tool"),
    }
}
