//! Every color, radius, distance, type size and duration of the desktop.

use core::cell::Cell;
use core::sync::atomic::{AtomicU8, Ordering};
use std::boxed::Box;
use std::sync::RwLock;

use cranpose::prelude::*;
use cranpose::text::{FontFamily, FontWeight, SpanStyle, TextUnit};

pub use cranos_runtime::desktop_look::{Accent, Appearance, DesktopLook};

static APPEARANCE: AtomicU8 = AtomicU8::new(Appearance::Dark as u8);
static ACCENT: AtomicU8 = AtomicU8::new(Accent::Blue as u8);

std::thread_local! {
    /// Counts the changes of the look for the views that read it.
    static CHANGES: Cell<Option<MutableState<u32>>> = const { Cell::new(None) };
}

/// Each view that reads the look after this call draws itself again when the look changes. The
/// desktop calls it once, before its first view.
#[composable]
pub fn FollowLook() {
    CHANGES.set(Some(rememberMutableStateOf(|| 0u32)));
}

fn announce() {
    if let Some(changes) = CHANGES.get() {
        changes.set(changes.get_non_reactive().wrapping_add(1));
    }
}

/// Shows another user interface in the place of the desktop. The state of [`FollowLook`] ends with its
/// own user interface, so the views of the other one keep the look of their start.
pub struct OtherInterface(Option<MutableState<u32>>);

impl OtherInterface {
    /// Call it before the first view of the other user interface.
    pub fn begin() -> Self {
        Self(CHANGES.take())
    }
}

impl Drop for OtherInterface {
    fn drop(&mut self) {
        if self.0.is_some() {
            CHANGES.set(self.0);
            announce();
        }
    }
}

/// The look for the programs of a guest, with the numbers of the desktop portal: 1 is dark and 2 is light.
/// This runs on each core. It reads no state of the user interface.
pub fn guest_answer() -> u64 {
    match current_appearance() {
        Appearance::Dark => 1,
        Appearance::Light => 2,
    }
}

fn current_appearance() -> Appearance {
    if APPEARANCE.load(Ordering::Relaxed) == Appearance::Light as u8 {
        Appearance::Light
    } else {
        Appearance::Dark
    }
}

pub fn appearance() -> Appearance {
    if let Some(changes) = CHANGES.get() {
        let _ = changes.get();
    }
    current_appearance()
}

/// Selects the palette. The views follow after [`FollowLook`].
pub fn set_look(look: DesktopLook) {
    let custom = CUSTOM.write().ok().and_then(|mut custom| custom.take()).is_some();
    let before = (APPEARANCE.swap(look.appearance as u8, Ordering::Relaxed), ACCENT.swap(look.accent as u8, Ordering::Relaxed));
    if custom || before != (look.appearance as u8, look.accent as u8) {
        announce();
    }
}

/// One appearance. Text and separators carry their own opacity, so they fit each surface.
#[derive(Clone, Copy, Debug)]
pub struct Palette {
    /// Body text and titles.
    pub label: Color,
    /// Text that explains a control or a row.
    pub label_secondary: Color,
    /// Placeholders and disabled text.
    pub label_tertiary: Color,
    /// Text on an accent fill.
    pub on_accent: Color,

    /// Window body.
    pub window: Color,
    /// Title bar of the active window.
    pub title_bar: Color,
    /// Title bar of a window in the background.
    pub title_bar_inactive: Color,
    /// Column with places or sections.
    pub sidebar: Color,
    /// Lists, documents and other content inside a window.
    pub content: Color,
    /// Grouped rows on the window body.
    pub group: Color,
    /// Menus, popovers and notifications.
    pub panel: Color,
    /// Menu bar over the wallpaper.
    pub menu_bar: Color,
    /// Dock over the wallpaper.
    pub dock: Color,

    /// Push button, field and unselected segment.
    pub control: Color,
    pub control_hover: Color,
    pub control_pressed: Color,
    /// Text field.
    pub field: Color,
    /// Selected row in a window without focus.
    pub selection_inactive: Color,

    pub separator: Color,
    /// One point wide edge of windows and panels.
    pub outline: Color,

    pub accent: Color,
    pub blue: Color,
    pub green: Color,
    pub yellow: Color,
    pub orange: Color,
    pub red: Color,
    pub purple: Color,
    pub pink: Color,
    pub teal: Color,
    pub gray: Color,

    pub light_close: Color,
    pub light_minimize: Color,
    pub light_zoom: Color,
    pub light_idle: Color,
}

const fn rgb(r: u8, g: u8, b: u8) -> Color {
    Color::from_rgb_u8(r, g, b)
}

const fn alpha(c: Color, a: f32) -> Color {
    Color(c.0, c.1, c.2, a)
}

const WHITE: Color = rgb(255, 255, 255);
const BLACK: Color = rgb(0, 0, 0);

const DARK: Palette = Palette {
    label: alpha(WHITE, 0.92),
    label_secondary: alpha(WHITE, 0.66),
    label_tertiary: alpha(WHITE, 0.52),
    on_accent: WHITE,
    window: rgb(30, 30, 33),
    title_bar: rgb(48, 48, 52),
    title_bar_inactive: rgb(38, 38, 41),
    sidebar: rgb(42, 42, 46),
    content: rgb(24, 24, 27),
    group: alpha(WHITE, 0.055),
    panel: rgb(44, 44, 49),
    menu_bar: alpha(rgb(22, 20, 30), 0.46),
    dock: alpha(rgb(46, 44, 58), 0.78),
    control: alpha(WHITE, 0.11),
    control_hover: alpha(WHITE, 0.16),
    control_pressed: alpha(WHITE, 0.22),
    field: alpha(BLACK, 0.26),
    selection_inactive: alpha(WHITE, 0.12),
    separator: alpha(WHITE, 0.10),
    outline: alpha(WHITE, 0.16),
    accent: rgb(10, 124, 246),
    blue: rgb(10, 132, 255),
    green: rgb(48, 209, 88),
    yellow: rgb(255, 214, 10),
    orange: rgb(255, 159, 10),
    red: rgb(255, 82, 70),
    purple: rgb(191, 104, 242),
    pink: rgb(255, 86, 120),
    teal: rgb(90, 200, 245),
    gray: rgb(142, 142, 147),
    light_close: rgb(255, 95, 87),
    light_minimize: rgb(254, 188, 46),
    light_zoom: rgb(40, 200, 64),
    light_idle: rgb(82, 82, 87),
};

const LIGHT: Palette = Palette {
    label: alpha(BLACK, 0.86),
    label_secondary: alpha(BLACK, 0.62),
    label_tertiary: alpha(BLACK, 0.52),
    on_accent: WHITE,
    window: rgb(243, 243, 246),
    title_bar: rgb(233, 233, 238),
    title_bar_inactive: rgb(243, 243, 246),
    sidebar: rgb(226, 227, 233),
    content: WHITE,
    group: alpha(BLACK, 0.035),
    panel: rgb(246, 246, 249),
    menu_bar: alpha(rgb(250, 248, 255), 0.52),
    dock: alpha(rgb(236, 236, 246), 0.72),
    control: alpha(BLACK, 0.075),
    control_hover: alpha(BLACK, 0.11),
    control_pressed: alpha(BLACK, 0.17),
    field: alpha(WHITE, 0.80),
    selection_inactive: alpha(BLACK, 0.10),
    separator: alpha(BLACK, 0.10),
    outline: alpha(BLACK, 0.18),
    accent: rgb(0, 106, 232),
    blue: rgb(0, 112, 245),
    green: rgb(32, 156, 66),
    yellow: rgb(196, 146, 0),
    orange: rgb(198, 102, 0),
    red: rgb(214, 48, 40),
    purple: rgb(160, 66, 212),
    pink: rgb(222, 40, 88),
    teal: rgb(0, 128, 172),
    gray: rgb(124, 124, 130),
    light_close: rgb(255, 95, 87),
    light_minimize: rgb(254, 188, 46),
    light_zoom: rgb(40, 200, 64),
    light_idle: rgb(200, 200, 205),
};

/// Fill of an accent in the dark and in the light appearance.
pub const fn accent_color(accent: Accent, look: Appearance) -> Color {
    match (accent, look) {
        (Accent::Blue, Appearance::Dark) => DARK.accent,
        (Accent::Blue, Appearance::Light) => LIGHT.accent,
        (Accent::Purple, _) => rgb(150, 76, 210),
        (Accent::Pink, _) => rgb(222, 56, 116),
        (Accent::Red, _) => rgb(212, 54, 48),
        (Accent::Orange, _) => rgb(200, 92, 0),
        (Accent::Yellow, _) => rgb(236, 178, 20),
        (Accent::Green, _) => rgb(34, 136, 64),
        (Accent::Graphite, _) => rgb(112, 112, 118),
    }
}

/// White text needs a fill that is darker than the middle of the perceived brightness.
const fn with_accent(look: Palette, accent: Color) -> Palette {
    let bright = 0.299 * accent.0 + 0.587 * accent.1 + 0.114 * accent.2 > 0.62;
    let on_accent = if bright { rgb(24, 24, 27) } else { WHITE };
    Palette { accent, on_accent, ..look }
}

/// The palettes of one accent, in the order of [`Appearance`].
const fn pair(accent: Accent) -> [Palette; 2] {
    [
        with_accent(DARK, accent_color(accent, Appearance::Dark)),
        with_accent(LIGHT, accent_color(accent, Appearance::Light)),
    ]
}

/// The palettes of each accent, in the order of [`Accent`].
static PALETTES: [[Palette; 2]; 8] = [
    pair(Accent::Blue),
    pair(Accent::Purple),
    pair(Accent::Pink),
    pair(Accent::Red),
    pair(Accent::Orange),
    pair(Accent::Yellow),
    pair(Accent::Green),
    pair(Accent::Graphite),
];

/// Both palettes with an accent color that a tool set.
static CUSTOM: RwLock<Option<&'static [Palette; 2]>> = RwLock::new(None);

/// The palette of the current look.
pub fn palette() -> &'static Palette {
    let look = appearance() as usize;
    let custom = CUSTOM.read().ok().and_then(|custom| *custom);
    let accent = usize::from(ACCENT.load(Ordering::Relaxed)).min(PALETTES.len() - 1);
    &custom.unwrap_or(&PALETTES[accent])[look]
}

/// The palette of a look that the desktop may not use now, for a picture of it.
pub fn palette_of(look: DesktopLook) -> &'static Palette {
    &PALETTES[look.accent as usize][look.appearance as usize]
}

/// Background of the programs that name their own colors for a dark surface.
pub fn canvas() -> Color {
    DARK.content
}

/// Sets an accent color until the next change of the look.
///
/// A change keeps the old palettes in memory, because views hold references to them. They take
/// about 1 KiB.
pub fn set_accent((r, g, b): (u8, u8, u8)) {
    let accent = rgb(r, g, b);
    if palette().accent == accent {
        return;
    }
    let pair = [with_accent(DARK, accent), with_accent(LIGHT, accent)];
    if let Ok(mut custom) = CUSTOM.write() {
        *custom = Some(Box::leak(Box::new(pair)));
    }
    announce();
}

/// Type sizes in points.
pub mod size {
    /// Badges and column headers.
    pub const SMALL: f32 = 11.0;
    /// Second line of a row.
    pub const CAPTION: f32 = 12.0;
    /// Controls, rows and menus.
    pub const BODY: f32 = 13.0;
    /// Name of a group or a panel.
    pub const HEADING: f32 = 15.0;
    /// Name of a page.
    pub const TITLE: f32 = 22.0;
    /// Search field of the launcher and large values.
    pub const DISPLAY: f32 = 26.0;
}

/// Corner radii in points.
pub mod radius {
    pub const SMALL: f32 = 4.0;
    pub const CONTROL: f32 = 6.0;
    pub const ROW: f32 = 8.0;
    pub const GROUP: f32 = 10.0;
    pub const WINDOW: f32 = 11.0;
    pub const PANEL: f32 = 13.0;
    pub const DOCK: f32 = 20.0;
    /// Half of any control height. The renderer limits it to a pill.
    pub const PILL: f32 = 99.0;
}

/// Distances in points.
pub mod space {
    pub const XS: f32 = 4.0;
    pub const S: f32 = 8.0;
    pub const M: f32 = 12.0;
    pub const L: f32 = 16.0;
    pub const XL: f32 = 24.0;
}

/// Heights and widths that more than one screen uses, in points.
pub mod metric {
    pub const CONTROL_H: f32 = 24.0;
    pub const ROW_H: f32 = 28.0;
    pub const TOOLBAR_H: f32 = 44.0;
    pub const SIDEBAR_W: f32 = 184.0;
    /// Sidebar with long names, as in System Settings.
    pub const SIDEBAR_WIDE_W: f32 = 204.0;
    /// Longest text of a pop-up button. A longer one ends with an ellipsis.
    pub const POP_UP_MAX_W: f32 = 180.0;
    pub const DOCK_ICON: f32 = 46.0;
    pub const DOCK_GAP: f32 = 8.0;
    pub const TRAFFIC_LIGHT: f32 = 12.0;
    pub const TRAFFIC_PITCH: f32 = 20.0;
}

/// Durations in milliseconds.
pub mod motion {
    pub const TOAST: u64 = 4_000;
}

pub fn text(color: Color, size: f32) -> TextStyle {
    styled(color, size, FontWeight::NORMAL)
}

/// Semibold weight for titles and the name of the active app.
pub fn strong(color: Color, size: f32) -> TextStyle {
    styled(color, size, FontWeight::SEMI_BOLD)
}

/// Fixed pitch for code and for the terminal.
pub fn code(color: Color, size: f32) -> TextStyle {
    let mut style = styled(color, size, FontWeight::NORMAL);
    style.span_style.font_family = Some(FontFamily::Named("JetBrains Mono NL".into()));
    style
}

fn styled(color: Color, size: f32, weight: FontWeight) -> TextStyle {
    TextStyle {
        span_style: SpanStyle {
            color: Some(color),
            font_size: TextUnit::Sp(size),
            font_weight: Some(weight),
            ..SpanStyle::default()
        },
        ..TextStyle::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn over(top: Color, base: Color) -> Color {
        let mix = |t: f32, b: f32| t * top.3 + b * (1.0 - top.3);
        Color(mix(top.0, base.0), mix(top.1, base.1), mix(top.2, base.2), 1.0)
    }

    fn luminance(c: Color) -> f32 {
        let linear = |v: f32| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
        0.2126 * linear(c.0) + 0.7152 * linear(c.1) + 0.0722 * linear(c.2)
    }

    fn contrast(a: Color, b: Color) -> f32 {
        let (a, b) = (luminance(a), luminance(b));
        (a.max(b) + 0.05) / (a.min(b) + 0.05)
    }

    #[test]
    fn a_guest_gets_the_look_with_the_numbers_of_the_portal() {
        let before = current_appearance();
        for (appearance, number) in [(Appearance::Light, 2), (Appearance::Dark, 1)] {
            set_look(DesktopLook { appearance, ..Default::default() });
            assert_eq!(guest_answer(), number);
        }
        set_look(DesktopLook { appearance: before, ..Default::default() });
    }

    #[test]
    fn text_is_readable_on_every_surface() {
        for p in PALETTES.iter().flatten() {
            for surface in [p.window, p.title_bar, p.title_bar_inactive, p.sidebar, p.content, p.panel] {
                assert!(contrast(over(p.label, surface), surface) > 9.0);
                assert!(contrast(over(p.label_secondary, surface), surface) > 4.5);
                assert!(contrast(over(p.label_tertiary, surface), surface) > 3.0);
            }
            for state in [p.green, p.orange, p.red, p.teal, p.purple, p.pink] {
                assert!(contrast(state, p.window) > 3.0, "{state:?}");
            }
            assert!(contrast(p.on_accent, p.accent) > 3.9, "{:?}", p.accent);
        }
    }
}
