//! Parts of the desktop outside the windows: menu bar items, dock and Control Center tiles.

use std::rc::Rc;

use cranpose::prelude::*;

use crate::controls::{Action, Label, hover};
use crate::icons::{AppIcon, AppIconView, Symbol, SymbolView};
use crate::theme::{metric, palette, radius, size, space, strong, text};

/// Feedback for controls under the pointer. It lightens dark surfaces and darkens light ones.
pub fn indication() -> Indication {
    let ink = palette().label;
    Indication::overlay(ink.with_alpha(0.07), ink.with_alpha(0.16))
}

/// Title in the menu bar: a menu or the clock. `open` marks the item of the visible menu.
/// `follow` opens the item when the pointer enters it, as long as another menu is open.
#[composable]
pub fn BarText(tag: String, label: String, bold: bool, open: bool, follow: bool, on_click: impl Fn() + 'static) {
    let p = palette();
    let style = if bold { strong(p.label, size::BODY) } else { text(p.label, size::BODY) };
    BarItem(tag, String::new(), open, follow, on_click, move || {
        Text(label.clone(), Modifier::empty(), style.clone());
    });
}

/// Symbol in the menu bar with an optional short text beside it.
#[composable]
pub fn BarSymbol(
    tag: String,
    name: String,
    symbol: Symbol,
    tint: Option<Color>,
    value: String,
    open: bool,
    follow: bool,
    on_click: impl Fn() + 'static,
) {
    let p = palette();
    let ink = tint.unwrap_or(p.label);
    BarItem(tag, name, open, follow, on_click, move || {
        SymbolView(symbol, 16.0, ink);
        if !value.is_empty() {
            Text(value.clone(), Modifier::empty(), text(ink, size::CAPTION));
        }
    });
}

/// Width of a `BarText`. A menu opens below its title, so its position needs this value.
pub fn bar_text_width(label: &str, bold: bool) -> f32 {
    let style = if bold { strong(Color::WHITE, size::BODY) } else { text(Color::WHITE, size::BODY) };
    styled_width(label, &style) + 2.0 * space::S
}

/// Width of a `BarSymbol` without a text beside it.
pub const BAR_SYMBOL_W: f32 = 16.0 + 2.0 * space::S;

/// Width of one line of regular text.
pub fn text_width(label: &str, size: f32) -> f32 {
    styled_width(label, &text(Color::WHITE, size))
}

fn styled_width(label: &str, style: &TextStyle) -> f32 {
    cranpose_ui::text::measure_text(&cranpose_ui::text::AnnotatedString::from(label), style).width
}

#[composable]
fn BarItem(
    tag: String,
    name: String,
    open: bool,
    follow: bool,
    on_click: impl Fn() + 'static,
    content: impl Fn() + 'static,
) {
    let p = palette();
    let content = Rc::new(content);
    let on_click = Rc::new(on_click);
    let mut place = Modifier::empty();
    if !tag.is_empty() {
        place = place.test_tag(tag);
    }
    if !name.is_empty() {
        place = place.content_description(name);
    }
    if follow && !open {
        let enter = Rc::clone(&on_click);
        place = place.pointer_input((), move |scope| {
            let enter = Rc::clone(&enter);
            hover(scope, move |on| {
                if on {
                    enter();
                }
            })
        });
    }
    Button(
        place
            .height(metric::CONTROL_H)
            .background(if open { p.control_pressed } else { Color::TRANSPARENT })
            .rounded_corners(radius::CONTROL)
            .padding_symmetric(space::S, 0.0),
        ButtonSpec::default(),
        move || on_click(),
        move || {
            let content = Rc::clone(&content);
            Row(
                Modifier::empty().fill_max_height(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(5.0))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || content(),
            );
        },
    );
}

/// Gets the name and the center of a dock icon, and whether the pointer is over it.
#[derive(Clone)]
pub struct HoverSink(Rc<dyn Fn(&str, f32, bool)>);

impl HoverSink {
    pub fn new(sink: impl Fn(&str, f32, bool) + 'static) -> Self {
        Self(Rc::new(sink))
    }
}

impl PartialEq for HoverSink {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

/// One icon of the dock.
#[derive(Clone, PartialEq)]
pub struct DockItem {
    pub tag: String,
    /// Name in the label over the icon.
    pub name: String,
    pub icon: AppIcon,
    /// Number that separates windows with one name.
    pub badge: String,
    /// A dot under the icon marks a running app.
    pub running: bool,
    /// The open launcher or overflow list keeps its icon pressed.
    pub open: bool,
    pub on_click: Action,
}

/// Width of the dock for a number of icons and separators.
pub fn dock_width(icons: usize, separators: usize) -> f32 {
    let cells = icons as f32 * (metric::DOCK_ICON + metric::DOCK_GAP);
    cells + separators as f32 * SEPARATOR_W + metric::DOCK_GAP + 2.0
}

/// Largest number of icons that fit into `width` with two separators.
pub fn dock_capacity(width: f32) -> usize {
    let free = width - 2.0 * SEPARATOR_W - metric::DOCK_GAP - 2.0;
    (free / (metric::DOCK_ICON + metric::DOCK_GAP)).max(0.0) as usize
}

const SEPARATOR_W: f32 = 9.0;
/// Height of the dock panel: icon, dot and padding.
pub const DOCK_H: f32 = metric::DOCK_ICON + 16.0;

/// Row of icons on a translucent panel. The wallpaper behind it is smooth, so it needs no blur.
/// A line separates the groups.
///
/// `on_hover` serves the label over the icons. A pointer sweep composes the label only.
#[composable]
pub fn Dock(groups: Vec<Vec<DockItem>>, on_hover: HoverSink) {
    let p = palette();
    Row(
        Modifier::empty()
            .height(DOCK_H)
            .background(p.dock)
            .rounded_corners(radius::DOCK)
            .border(1.0, p.outline, RoundedCornerShape::uniform(radius::DOCK))
            .padding_symmetric(metric::DOCK_GAP * 0.5 + 1.0, 0.0),
        RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let mut x = metric::DOCK_GAP * 0.5 + 1.0;
            for (index, group) in groups.iter().filter(|g| !g.is_empty()).enumerate() {
                if index > 0 {
                    Box(
                        Modifier::empty().size_points(SEPARATOR_W, 36.0).draw_behind(|scope| {
                            let h = scope.size().height;
                            let line = Rect { x: SEPARATOR_W * 0.5 - 0.5, y: 0.0, width: 1.0, height: h };
                            scope.draw_rect_at(line, Brush::solid(palette().outline));
                        }),
                        BoxSpec::default(),
                        || {},
                    );
                    x += SEPARATOR_W;
                }
                for item in group {
                    let center = x + (metric::DOCK_ICON + metric::DOCK_GAP) * 0.5;
                    let on_hover = on_hover.clone();
                    let item = item.clone();
                    cranpose::key(item.tag.clone(), move || {
                        DockIcon(item.clone(), center, on_hover.clone());
                    });
                    x += metric::DOCK_ICON + metric::DOCK_GAP;
                }
            }
        },
    );
}

#[composable]
fn DockIcon(item: DockItem, center: f32, on_hover: HoverSink) {
    let p = palette();
    let name = item.name.clone();
    let (running, open) = (item.running, item.open);
    let click = item.on_click.clone();
    let icon = item.icon.clone();
    let badge = item.badge.clone();
    Column(
        Modifier::empty()
            .test_tag(item.tag.clone())
            .content_description(item.name.clone())
            .width(metric::DOCK_ICON + metric::DOCK_GAP)
            .fill_max_height()
            .draw_behind(move |scope| {
                let s = scope.size();
                if open {
                    let fill = Rect { x: 1.0, y: 3.0, width: s.width - 2.0, height: s.height - 9.0 };
                    scope.draw_round_rect_at(fill, Brush::solid(p.control_hover), CornerRadii::uniform(radius::PANEL));
                }
                if running {
                    let dot = Point::new(s.width * 0.5, s.height - 5.0);
                    scope.draw_circle(Brush::solid(p.label), dot, 2.0);
                }
            })
            .pointer_input((item.name.clone(), center.to_bits()), move |scope| {
                let (on_hover, name) = (on_hover.clone(), name.clone());
                hover(scope, move |on| (on_hover.0)(&name, center, on))
            })
            .clickable_with_indication(Indication::NONE, move |_| click.run())
            .padding_each(0.0, 5.0, 0.0, 0.0),
        ColumnSpec::default().horizontal_alignment(HorizontalAlignment::CenterHorizontally),
        move || AppIconView(icon.clone(), metric::DOCK_ICON, badge.clone()),
    );
}

/// Size of a `HoverLabel`.
pub fn hover_label_size(name: &str) -> (f32, f32) {
    let width = text_width(name, size::CAPTION);
    (libm::ceilf(width) + 2.0 * space::M, HOVER_LABEL_H)
}

const HOVER_LABEL_H: f32 = 26.0;

/// Name of a dock icon on a small panel.
#[composable]
pub fn HoverLabel(name: String) {
    let p = palette();
    Box(
        crate::controls::panel(Modifier::empty().fill_max_size(), radius::CONTROL),
        BoxSpec::default().content_alignment(Alignment::CENTER),
        move || {
            Text(name.clone(), Modifier::empty(), text(p.label, size::CAPTION));
        },
    );
}

/// Tile of the Control Center with a round symbol, a name and a state.
#[composable]
pub fn ControlTile(tag: String, symbol: Symbol, on: bool, title: String, state: String, on_click: impl Fn() + 'static) {
    let p = palette();
    Button(
        Modifier::empty()
            .test_tag(tag)
            .fill_max_width()
            .height(54.0)
            .background(p.group)
            .rounded_corners(radius::GROUP)
            .border(1.0, p.separator, RoundedCornerShape::uniform(radius::GROUP))
            .padding_symmetric(10.0, 0.0),
        ButtonSpec::default(),
        move || on_click(),
        move || {
            let (title, state) = (title.clone(), state.clone());
            Row(
                Modifier::empty().fill_max_height(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(10.0))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    RoundSymbol(symbol, on, 30.0);
                    let (title, state) = (title.clone(), state.clone());
                    Column(
                        Modifier::empty().weight(1.0),
                        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(1.0)),
                        move || {
                            Label(title.clone(), strong(p.label, size::BODY), Modifier::empty());
                            if !state.is_empty() {
                                Label(state.clone(), text(p.label_secondary, size::SMALL), Modifier::empty());
                            }
                        },
                    );
                },
            );
        },
    );
}

/// Symbol in a circle. The circle has the accent color while the function is on.
#[composable]
pub fn RoundSymbol(symbol: Symbol, on: bool, side: f32) {
    let p = palette();
    Box(
        Modifier::empty()
            .size_points(side, side)
            .background(if on { p.accent } else { p.control_pressed })
            .rounded_corners(side * 0.5)
            .draw_behind(move |scope| {
                let inset = side * 0.24;
                let ink = if on { p.on_accent } else { p.label };
                symbol.draw(scope, inset, inset, side - 2.0 * inset, ink);
            }),
        BoxSpec::default(),
        || {},
    );
}

/// Icon with a name under it, for the grid of applications.
#[composable]
pub fn GridIcon(tag: String, icon: AppIcon, name: String, running: bool, selected: bool, on_click: impl Fn() + 'static) {
    let p = palette();
    Button(
        Modifier::empty()
            .test_tag(tag)
            .size_points(104.0, 104.0)
            .background(if selected { p.control_hover } else { Color::TRANSPARENT })
            .rounded_corners(radius::PANEL)
            .padding_symmetric(space::XS, space::S),
        ButtonSpec::default(),
        move || on_click(),
        move || {
            let (icon, name) = (icon.clone(), name.clone());
            Column(
                Modifier::empty().fill_max_size(),
                ColumnSpec::default()
                    .horizontal_alignment(HorizontalAlignment::CenterHorizontally)
                    .vertical_arrangement(LinearArrangement::spaced_by(space::XS)),
                move || {
                    AppIconView(icon.clone(), 58.0, String::new());
                    let name = name.clone();
                    Row(
                        Modifier::empty(),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(space::XS))
                            .vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            if running {
                                Box(
                                    Modifier::empty().size_points(5.0, 5.0).background(p.green).rounded_corners(3.0),
                                    BoxSpec::default(),
                                    || {},
                                );
                            }
                            Label(name.clone(), text(p.label, size::CAPTION), Modifier::empty());
                        },
                    );
                },
            );
        },
    );
}

/// Date of the menu bar, as in `Wed 23 Dec`. A clock without a valid date gives `None`.
pub fn date_text(year: u16, month: u8, day: u8) -> Option<String> {
    const DAYS: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    // Day of the week by the method of Sakamoto. January and February count to the year before.
    const SHIFT: [u32; 12] = [0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4];
    let index = usize::from(month).checked_sub(1)?;
    let name = MONTHS.get(index)?;
    if year == 0 || !(1..=31).contains(&day) {
        return None;
    }
    let y = u32::from(year) - u32::from(month < 3);
    let weekday = (y + y / 4 - y / 100 + y / 400 + SHIFT[index] + u32::from(day)) % 7;
    Some(format!("{} {day} {name}", DAYS[weekday as usize]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn date_has_the_right_weekday() {
        for (date, text) in [
            ((2026, 12, 23), "Wed 23 Dec"), ((2024, 2, 29), "Thu 29 Feb"), ((2024, 3, 1), "Fri 1 Mar"),
            ((2000, 1, 1), "Sat 1 Jan"), ((2100, 3, 1), "Mon 1 Mar"),
        ] {
            assert_eq!(date_text(date.0, date.1, date.2).as_deref(), Some(text));
        }
        for bad in [(0, 1, 1), (2026, 0, 1), (2026, 13, 1), (2026, 1, 0), (2026, 1, 32)] {
            assert_eq!(date_text(bad.0, bad.1, bad.2), None);
        }
    }

    #[test]
    fn the_capacity_matches_the_width() {
        for width in [640.0, 800.0, 1000.0, 1896.0] {
            let icons = dock_capacity(width);
            assert!(dock_width(icons, 2) <= width, "{width} {icons}");
            assert!(dock_width(icons + 1, 2) > width, "{width} {icons}");
        }
    }
}
