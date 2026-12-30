use alloc::string::String;

use cranos_runtime::intent::{IntentResolution, MediaType, describe_binary_preview};
use cranos_runtime::kernel_driver_build_intents_hotpath::assign_str_reusing_capacity;

use crate::desktop::{self, AppId};
use crate::ui::UiShared;

use super::resolve::{check_path, resolve_for_path};

/// What the Files window shows of a file.
pub struct Preview {
    pub resolution: IntentResolution,
    pub text: Result<String, String>,
}

/// Reads the preview of a file. It only reads, so it can run beside the desktop.
pub fn read_preview(path: &str) -> Result<Preview, String> {
    check_path(path)?;
    let resolution = resolve_for_path(path, None);
    let text = preview_text(path, resolution.media);
    Ok(Preview { resolution, text })
}

pub(super) fn preview_text(path: &str, media: MediaType) -> Result<String, String> {
    if media.is_text_like()
        && let Ok(text) = desktop::read_any_text(path)
    {
        return Ok(text);
    }
    let (head, total) = desktop::read_any_bytes(path, 4096)?;
    Ok(describe_binary_preview(path, media, total, &head))
}

pub(super) fn show_preview(path: &str, media: MediaType, text: String, s: &mut UiShared) {
    assign_str_reusing_capacity(&mut s.files.preview_path, path);
    s.files.preview_text = text;
    s.files.reading = true;
    assign_str_reusing_capacity(&mut s.files.status, media.mime());
    if let Some(st) = s.files_preview_scroll {
        st.scroll_to(0.0);
    }
    s.desktop.open_or_focus(AppId::Files);
    s.notify();
}
