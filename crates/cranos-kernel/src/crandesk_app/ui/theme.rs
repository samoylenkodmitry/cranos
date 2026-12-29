use alloc::sync::Arc;

use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::CachedString;
use cranpose::prelude::{SpanStyle, TextStyle};
use cranpose::text::{FontWeight, TextUnit};
use cranpose_ui::{Color, ImageBitmap};

pub(super) const CARD_BG: Color = Color::rgba(0.11, 0.125, 0.16, 1.0);
pub(super) const GREEN: Color = Color::rgba(0.16, 0.72, 0.42, 1.0);
pub(super) const BLUE: Color = Color::rgba(0.20, 0.48, 0.92, 1.0);
pub(super) const RED: Color = Color::rgba(0.76, 0.22, 0.24, 1.0);
pub(super) const MUTED: Color = Color::rgba(0.62, 0.66, 0.74, 1.0);
pub(super) const BTN_BG: Color = Color::rgba(0.20, 0.23, 0.29, 1.0);

pub(super) fn style(size: f32, color: Color, bold: bool) -> TextStyle {
    TextStyle {
        span_style: SpanStyle {
            color: Some(color),
            font_size: TextUnit::Sp(size),
            font_weight: bold.then_some(FontWeight::BOLD),
            ..Default::default()
        },
        ..Default::default()
    }
}

pub(super) struct ViewerSnapshot {
    pub(super) host_name: Option<Arc<str>>,
    pub(super) ip: [u8; 4],
    pub(super) port: u16,
    pub(super) bitmap: Option<ImageBitmap>,
    pub(super) frame_w: u32,
    pub(super) frame_h: u32,
    pub(super) display_w: u32,
    pub(super) display_h: u32,
    pub(super) cursor_x: i32,
    pub(super) cursor_y: i32,
    pub(super) cursor_visible: bool,
    pub(super) fps: u32,
    pub(super) rtt_us: Option<u32>,
}

#[derive(Default)]
pub(super) struct MountCache {
    pub(super) detail: CachedString,
    pub(super) hud_line: CachedString,
    pub(super) lan_sub: CachedString,
    pub(super) usb_label: CachedString,
}
