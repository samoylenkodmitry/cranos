use cranos_shell::theme::{palette, radius};
use cranpose::{WindowConfig, WindowFocus, WindowLevel, WindowModifierExt, prelude::*};

use crate::desktop::{DesktopState, SnapZone, TOP_BAR_H};

#[composable(no_skip)]
pub(in crate::shell_ui) fn SnapPreview(zone: SnapZone, d: &DesktopState) {
    let p = palette();
    let r = zone.rect_for(d.workspace_w(), d.workspace_h());
    let config = WindowConfig::borderless("__snap_preview", r.w, r.h)
        .with_position(r.x, TOP_BAR_H + r.y)
        .with_transparent(true)
        .with_shadow(false)
        .with_level(WindowLevel::AlwaysOnTop)
        .with_focus(WindowFocus::Never);
    Box(
        Modifier::empty()
            .window(config)
            .size_points(r.w, r.h)
            .background(p.accent.with_alpha(0.18))
            .rounded_corners(radius::WINDOW)
            .border(
                2.0,
                p.accent.with_alpha(0.8),
                RoundedCornerShape::uniform(radius::WINDOW),
            ),
        BoxSpec::default(),
        || {},
    );
}
