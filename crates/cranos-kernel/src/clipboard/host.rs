use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::clipboard::MAX_ENTRY_BYTES;

use super::state::{CLIPBOARD, bump_revision};

/// Sets plain UTF-8 text on CranOS's clipboard (e.g. from native Cranpose `Ctrl+C` or HTTP API).
pub fn set_host_text(source: &str, text: &str) -> Result<u64, &'static str> {
    let now = crate::cpu::now_nanos();
    let generation = CLIPBOARD
        .lock()
        .history
        .set_text(String::from(source), now, text)?;
    bump_revision();
    Ok(generation)
}

/// Sets a lossless `image/png` entry on CranOS's unified clipboard (e.g. from native `cranshot`).
pub fn set_host_png(source: &str, png_bytes: Vec<u8>) -> Result<u64, &'static str> {
    if png_bytes.is_empty() || png_bytes.len() > MAX_ENTRY_BYTES {
        return Err("clipboard PNG out of bounds");
    }
    let now = crate::cpu::now_nanos();
    let offerings = alloc::vec![cranos_runtime::clipboard::MimeOffering {
        mime: String::from("image/png"),
        data: png_bytes,
    }];
    let generation =
        CLIPBOARD
            .lock()
            .history
            .push_offerings(String::from(source), None, now, offerings)?;
    bump_revision();
    Ok(generation)
}

/// Returns the current primary UTF-8 text on CranOS's clipboard, if any.
pub fn current_text() -> Option<String> {
    CLIPBOARD
        .lock()
        .history
        .current()
        .and_then(|e| e.primary_text().map(String::from))
}

/// Promotes an older history entry to be the active clipboard entry.
pub fn select_history(generation: u64) -> Option<u64> {
    let now = crate::cpu::now_nanos();
    let new_gen = CLIPBOARD
        .lock()
        .history
        .select_generation(generation, now)?;
    bump_revision();
    Some(new_gen)
}

/// Removes one entry from clipboard history.
pub fn remove_history(generation: u64) -> bool {
    let removed = CLIPBOARD.lock().history.remove(generation);
    if removed {
        bump_revision();
    }
    removed
}

/// Clears all clipboard history entries.
pub fn clear_history() {
    let mut st = CLIPBOARD.lock();
    st.history.clear();
    for slot in &mut st.containers {
        slot.cached_gen = 0;
        slot.cached_wire.clear();
    }
    drop(st);
    bump_revision();
}

struct CranosPlatformClipboard;

impl cranpose_ui::clipboard_session::PlatformClipboard for CranosPlatformClipboard {
    fn write_text(&self, text: &str) {
        let _ = set_host_text("CranOS", text);
    }

    fn read_text(&self) -> Option<String> {
        current_text()
    }
}

/// Installs [`CranosPlatformClipboard`] on the active Cranpose `AppContext`.
pub fn install_cranpose_clipboard() {
    cranpose_ui::clipboard_session::set_platform_clipboard(Rc::new(CranosPlatformClipboard));
}
