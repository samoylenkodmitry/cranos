use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::desktop_host_openai_hotpath::{
    load_limited_lines_into, write_editor_status_into,
};
use cranos_runtime::kernel_aux_hotpath::contains_ascii_ignore_case;
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::strip_prefix_repeated_in_place;
use cranos_runtime::user_message::NetFailure;
use cranos_ui_host::desktop::EDITOR_TEMPLATES;

use crate::web::SearchResult;
use crate::zim::{ZimArchiveInfo, ZimSearchHit};

/// Interactive state for the native offline Kiwix OpenZIM reader window.
#[derive(Clone, Default)]
pub struct KiwixUiState {
    pub catalog: Vec<ZimArchiveInfo>,
    pub selected_archive: String, // filename, alias, or "all"
    pub mode: String,             // "auto", "fulltext", or "prefix"
    pub query: String,
    pub status: String,
    pub hits: Vec<ZimSearchHit>,
    pub article_title: String,
    pub article_archive: String,
    pub article_path: String,
    pub article_text: String,
    pub article_offset: usize,
    pub article_total: usize,
    pub history: Vec<(String, String, String)>, // (archive, path, title)
}

impl KiwixUiState {
    pub fn new(catalog: Vec<ZimArchiveInfo>) -> Self {
        let selected = catalog
            .iter()
            .find(|z| contains_ascii_ignore_case(&z.filename, "wikipedia_en_all"))
            .or_else(|| catalog.first())
            .map(|z| z.filename.clone())
            .unwrap_or_else(|| String::from("all"));
        Self {
            catalog,
            selected_archive: selected,
            mode: String::from("auto"),
            query: String::new(),
            status: String::from("Select an archive and search offline."),
            hits: Vec::new(),
            article_title: String::new(),
            article_archive: String::new(),
            article_path: String::new(),
            article_text: String::new(),
            article_offset: 0,
            article_total: 0,
            history: Vec::new(),
        }
    }
}

/// Interactive state for the bare-metal `Code Studio` scratchpad & runner (`AppId::Editor`).
#[derive(Clone)]
pub struct EditorUiState {
    pub filename: String,
    pub source: String,
    pub is_asm: bool,
    pub dirty: bool,
    pub ram_files: Vec<(String, usize)>,
    pub output: String,
    pub output_ok: bool,
    pub last_error: String,
    pub status: String,
}

impl Default for EditorUiState {
    fn default() -> Self {
        let (name, is_asm, src) = EDITOR_TEMPLATES[0];
        let mut s = Self {
            filename: String::from(name),
            source: String::new(),
            is_asm,
            dirty: false,
            ram_files: Vec::new(),
            output: String::from("Press Run to start the script or the x86 program."),
            output_ok: true,
            last_error: String::new(),
            status: String::from("Ready"),
        };
        s.load_source(name, src, is_asm);
        s.dirty = false;
        s
    }
}

impl EditorUiState {
    pub fn load_source(&mut self, name: &str, src: &str, is_asm: bool) {
        let clean_name = name.trim().trim_start_matches("/ram/");
        self.filename.clear();
        self.filename.push_str(if clean_name.is_empty() {
            if is_asm { "scratch.asm" } else { "scratch.cs" }
        } else {
            clean_name
        });
        let line_count = load_limited_lines_into(&mut self.source, src, crate::fields::PAGE.lines);
        self.is_asm = is_asm;
        self.dirty = true;
        self.last_error.clear();
        write_editor_status_into(&mut self.status, line_count, is_asm);
    }

    /// Names of the files that a restart deletes: the ones in memory and the changed text in the window.
    pub fn files_in_memory(&self) -> Vec<String> {
        let ram = crate::cranscript::ram_list();
        let mut names = Vec::with_capacity(ram.len() + usize::from(self.dirty));
        for (mut path, _) in ram {
            strip_prefix_repeated_in_place(&mut path, "/ram/");
            names.push(path);
        }
        let template = EDITOR_TEMPLATES
            .iter()
            .any(|(.., source)| *source == self.source);
        let name = self.filename.trim_start_matches("/ram/");
        if self.dirty && !template && !names.iter().any(|known| known == name) {
            names.push(String::from(name));
        }
        names
    }
}

/// Interactive state for the verified pure-Rust TLS 1.3 Web Search & Reader window.
#[derive(Clone)]
pub struct WebUiState {
    pub engine: String, // "auto", "wikipedia", "github", "ddg"
    pub query: String,
    pub status: String,
    pub results: Vec<SearchResult>,
    pub page_url: String,
    pub page_text: String,
    /// Why the last page or search did not come. A new one clears it.
    pub failure: Option<NetFailure>,
}

impl WebUiState {
    pub fn failed(&mut self, raw_reason: &str) {
        self.status.clear();
        self.failure = Some(NetFailure::new(raw_reason));
    }
}

impl Default for WebUiState {
    fn default() -> Self {
        Self {
            engine: String::from("auto"),
            query: String::new(),
            status: String::new(),
            results: Vec::new(),
            page_url: String::new(),
            page_text: String::new(),
            failure: None,
        }
    }
}
