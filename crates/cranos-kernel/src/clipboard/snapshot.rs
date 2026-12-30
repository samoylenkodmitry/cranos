use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::clipboard::ClipboardPolicy;
use cranos_runtime::kernel_client_tasks_tray_hotpath::write_clipboard_status_json_iter_into;
use cranos_runtime::surface::Binding;

use super::state::CLIPBOARD;

/// Snapshot of one clipboard history item for CranOS desktop UI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClipboardEntrySummary {
    pub generation: u64,
    pub source: String,
    pub mime_summary: String,
    pub mime_types: Vec<String>,
    pub preview: String,
    pub total_bytes: usize,
    pub has_text: bool,
}

/// Snapshot of clipboard state for the active container header bar & top-bar Clipboard Manager.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ClipboardUiSnapshot {
    pub current_gen: u64,
    pub current_preview: String,
    pub current_mimes: String,
    pub entry_count: usize,
    pub entries: Vec<ClipboardEntrySummary>,
    pub focused_binding: Option<Binding>,
    pub focused_label: String,
    pub focused_policy: ClipboardPolicy,
    pub focused_needs_approval: bool,
}

/// Builds a lightweight snapshot for the top bar, Clipboard Manager popover, and container header.
pub fn ui_snapshot(focused_guest: Option<Binding>) -> ClipboardUiSnapshot {
    let st = CLIPBOARD.lock();
    let current_gen = st.history.current_generation();
    let mut entries = Vec::with_capacity(st.history.entries().len());
    for e in st.history.entries() {
        let mut mime_summary = String::with_capacity(32);
        e.write_mime_summary(&mut mime_summary);
        let mut preview = String::with_capacity(68);
        e.write_preview(64, &mut preview);
        let mut mime_types = Vec::with_capacity(e.offerings.len());
        for o in &e.offerings {
            mime_types.push(o.mime.clone());
        }
        entries.push(ClipboardEntrySummary {
            generation: e.generation,
            source: e.source.clone(),
            mime_summary,
            mime_types,
            preview,
            total_bytes: e.total_bytes(),
            has_text: e.primary_text().is_some(),
        });
    }
    let (current_preview, current_mimes) = match st.history.current() {
        Some(e) => {
            let mut preview = String::with_capacity(40);
            e.write_preview(36, &mut preview);
            let mimes =
                if let Some(first) = entries.first().filter(|x| x.generation == e.generation) {
                    first.mime_summary.clone()
                } else {
                    let mut mimes = String::with_capacity(32);
                    e.write_mime_summary(&mut mimes);
                    mimes
                };
            (preview, mimes)
        }
        None => (String::new(), String::new()),
    };
    let (focused_binding, focused_label, focused_policy, focused_needs_approval) =
        focused_guest.and_then(|b| st.slot(b)).map_or_else(
            || (None, String::new(), ClipboardPolicy::Manual, false),
            |s| {
                (
                    Some(s.binding),
                    s.label.clone(),
                    s.gate.policy,
                    s.gate.needs_manual_approval(current_gen),
                )
            },
        );
    ClipboardUiSnapshot {
        current_gen,
        current_preview,
        current_mimes,
        entry_count: entries.len(),
        entries,
        focused_binding,
        focused_label,
        focused_policy,
        focused_needs_approval,
    }
}

/// Diagnostic & management JSON for `GET /clipboard`.
pub fn status_json() -> String {
    let st = CLIPBOARD.lock();
    let est = 128 + st.history.entries().len() * 256 + st.containers.len() * 160;
    let mut out = String::with_capacity(est);
    let mut preview_scratch = String::with_capacity(96);
    write_clipboard_status_json_iter_into(
        &mut out,
        &mut preview_scratch,
        &st.history,
        st.containers
            .iter()
            .map(|c| (c.binding.surface, c.label.as_str(), &c.gate)),
    );
    out
}
