//! Pure shell chrome layout constants, popover/banner placement math, menu-slot mapping, and
//! keyboard text-suppression helpers shared by `shell_ui` and host tests.

use cranos_runtime::kernel_ui_compose_shell_files_hotpath::{ShellBarSlotKind, shell_calendar_x};
use cranos_runtime::session_end::{Area, panel_corner};

use crate::desktop::{BarMenu, DOCK_AREA_H, TOP_BAR_H};

/// Space between the menu bar and a popover, and between a popover and the screen edge.
pub const GAP: f32 = 6.0;
/// Left and right padding inside the top menu bar.
pub const BAR_PAD: f32 = 6.0;
/// Control Center popover width.
pub const CONTROL_CENTER_W: f32 = 356.0;
/// Base Control Center popover height without optional battery/brightness groups.
pub const CONTROL_CENTER_H: f32 = 382.0;
/// Additional Control Center height when a battery group is displayed.
pub const BATTERY_GROUP_H: f32 = 66.0;
/// Additional Control Center height when a display brightness slider is displayed.
pub const BRIGHTNESS_GROUP_H: f32 = 66.0;
/// Clipboard history popover width.
pub const CLIPBOARD_W: f32 = 400.0;
/// Maximum number of clipboard rows displayed simultaneously.
pub const CLIPBOARD_ROWS: usize = 8;
/// Row height in the clipboard history popover.
pub const CLIPBOARD_ROW_H: f32 = 46.0;
/// Notification / session-end banner width.
pub const BANNER_W: f32 = 344.0;
/// Action button width inside notification banners.
pub const SHOW_W: f32 = 80.0;

/// Axis-aligned rectangle in logical desktop units for shell popovers and banners.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PopoverRect {
    /// Left X coordinate.
    pub x: f32,
    /// Top Y coordinate.
    pub y: f32,
    /// Popover width.
    pub width: f32,
    /// Popover height.
    pub height: f32,
}

/// Clamps a menu popover anchored at `(x, y)` inside the display work area.
pub fn place_menu_popover(
    x: f32,
    y: f32,
    screen_w: f32,
    screen_h: f32,
    width: f32,
    raw_height: f32,
) -> PopoverRect {
    let height = raw_height.min((screen_h - TOP_BAR_H - DOCK_AREA_H).max(0.0));
    PopoverRect {
        x: x.min(screen_w - width - GAP).max(GAP),
        y: y.min(screen_h - height - GAP).max(TOP_BAR_H),
        width,
        height,
    }
}

/// Computes the top-right anchored calendar popover bounds below the menu bar.
pub fn place_calendar_popover(screen_w: f32, cal_w: f32, cal_h: f32) -> PopoverRect {
    PopoverRect {
        x: shell_calendar_x(screen_w, cal_w, GAP),
        y: TOP_BAR_H + GAP,
        width: cal_w,
        height: cal_h,
    }
}

/// Computes the top-right anchored Control Center popover bounds.
pub fn place_control_center(screen_w: f32, height: f32) -> PopoverRect {
    PopoverRect {
        x: (screen_w - CONTROL_CENTER_W - GAP).max(GAP),
        y: TOP_BAR_H + GAP,
        width: CONTROL_CENTER_W,
        height,
    }
}

/// Computes the top-right anchored clipboard history popover bounds.
pub fn place_clipboard_panel(screen_w: f32, height: f32) -> PopoverRect {
    PopoverRect {
        x: (screen_w - CLIPBOARD_W - GAP).max(GAP),
        y: TOP_BAR_H + GAP,
        width: CLIPBOARD_W,
        height,
    }
}

/// Computes the notification/end-session panel corner avoiding any visible guest question area.
pub fn place_ends_corner(
    screen_w: f32,
    screen_h: f32,
    height: f32,
    avoid: Option<Area>,
) -> (f32, f32) {
    let gap = 2.0 * GAP;
    let desk = Area {
        x: gap,
        y: TOP_BAR_H + gap,
        w: screen_w - 2.0 * gap,
        h: screen_h - TOP_BAR_H - DOCK_AREA_H - gap,
    };
    panel_corner(desk, (BANNER_W, height), avoid)
}

/// Maps a menu bar slot kind to its built-in [`BarMenu`], returning `None` for host-app menus.
#[inline]
pub const fn bar_menu_for_slot_kind(kind: ShellBarSlotKind) -> Option<BarMenu> {
    match kind {
        ShellBarSlotKind::System => Some(BarMenu::System),
        ShellBarSlotKind::App => Some(BarMenu::App),
        ShellBarSlotKind::File => Some(BarMenu::File),
        ShellBarSlotKind::Edit => Some(BarMenu::Edit),
        ShellBarSlotKind::Container => Some(BarMenu::Container),
        ShellBarSlotKind::Window => Some(BarMenu::Window),
        ShellBarSlotKind::Host { .. } => None,
    }
}

/// Subtitle hint beside a command that closes a program. Empty when no memory is kept.
#[inline]
pub const fn close_hint(keeps: bool) -> &'static str {
    if keeps { "Continues later" } else { "" }
}

/// Subtitle hint beside a command that quits a program. Empty when no memory is kept.
#[inline]
pub const fn quit_hint(keeps: bool) -> &'static str {
    if keeps { "Starts new" } else { "" }
}

/// Returns `true` when character text payload should be suppressed for a key event (key release
/// or command/control/alt shortcuts).
#[inline]
pub const fn should_suppress_key_text(is_key_up: bool, ctrl: bool, alt: bool, meta: bool) -> bool {
    is_key_up || ctrl || alt || meta
}
