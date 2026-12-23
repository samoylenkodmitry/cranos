//! Parts of the desktop outside the windows: menu bar items, dock and Control Center tiles.

use std::cell::RefCell;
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

/// What the pointer does with an icon of the dock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DockEvent {
    /// It comes over the icon or leaves it.
    Hover(bool),
    /// It presses the secondary button.
    Menu,
    /// It pulls the icon along the dock. The number of places counts from the start of the pull.
    Pull(i32),
    /// It ends the pull. A pull that something else interrupts has no result.
    Drop { done: bool },
}

/// Gets the tag of a dock icon and what the pointer does with it.
#[derive(Clone)]
pub struct DockSink(Rc<dyn Fn(&str, DockEvent)>);

impl DockSink {
    pub fn new(sink: impl Fn(&str, DockEvent) + 'static) -> Self {
        Self(Rc::new(sink))
    }
}

impl PartialEq for DockSink {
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
    /// The pointer can pull the icon to another place.
    pub movable: bool,
    pub on_click: Action,
}

/// Width of the dock for a number of icons and separators.
pub fn dock_width(icons: usize, separators: usize) -> f32 {
    let cells = icons as f32 * DOCK_STEP;
    cells + separators as f32 * SEPARATOR_W + metric::DOCK_GAP + 2.0
}

/// Largest number of icons that fit into `width` with two separators.
pub fn dock_capacity(width: f32) -> usize {
    let free = width - 2.0 * SEPARATOR_W - metric::DOCK_GAP - 2.0;
    (free / DOCK_STEP).max(0.0) as usize
}

const SEPARATOR_W: f32 = 9.0;
/// Width of the place of one icon.
const DOCK_STEP: f32 = metric::DOCK_ICON + metric::DOCK_GAP;
/// Height of the dock panel: icon, dot and padding.
pub const DOCK_H: f32 = metric::DOCK_ICON + 16.0;

/// The icon that the pointer pulls. It leaves a gap in the dock and follows the pointer.
#[derive(Clone)]
struct PulledIcon {
    tag: MutableState<Option<String>>,
    /// Left edge. Only the layer of the icon reads it, so a pointer move composes nothing.
    left: MutableState<f32>,
    /// Tags and left edges of the movable icons.
    places: Rc<RefCell<Vec<(String, f32)>>>,
}

impl PartialEq for PulledIcon {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.places, &other.places)
    }
}

/// Icons with their left edges in the dock.
fn places(groups: &[Vec<DockItem>]) -> impl Iterator<Item = (&DockItem, f32)> {
    let mut next = DOCK_PAD;
    groups.iter().filter(|group| !group.is_empty()).flat_map(move |group| {
        let left = next;
        next += DOCK_STEP * group.len() as f32 + SEPARATOR_W;
        group.iter().enumerate().map(move |(at, item)| (item, left + DOCK_STEP * at as f32))
    })
}

const DOCK_PAD: f32 = metric::DOCK_GAP * 0.5 + 1.0;

/// Row of icons on a translucent panel. The wallpaper behind it is smooth, so it needs no blur.
/// A line separates the groups.
///
/// A pointer move calls `sink` only at the edge of an icon, and a pull only at each new place.
#[composable]
pub fn Dock(groups: Vec<Vec<DockItem>>, sink: DockSink) {
    let p = palette();
    let pulled = PulledIcon {
        tag: rememberMutableStateOf(|| None),
        left: rememberMutableStateOf(|| 0.0),
        places: remember(|| Rc::new(RefCell::new(Vec::new()))).with(Rc::clone),
    };
    *pulled.places.borrow_mut() = places(&groups)
        .filter(|(item, _)| item.movable)
        .map(|(item, left)| (item.tag.clone(), left))
        .collect();
    Box(
        Modifier::empty()
            .height(DOCK_H)
            .background(p.dock)
            .rounded_corners(radius::DOCK)
            .border(1.0, p.outline, RoundedCornerShape::uniform(radius::DOCK)),
        BoxSpec::default(),
        move || {
            DockRow(groups.clone(), sink.clone(), pulled.clone());
            let shown = pulled.tag.get().and_then(|tag| groups.iter().flatten().find(|i| i.tag == tag));
            if let Some(item) = shown {
                let left = pulled.left;
                Box(
                    Modifier::empty()
                        .size_points(DOCK_STEP, DOCK_H)
                        .graphics_layer_block(move |layer| layer.translation_x = left.get()),
                    BoxSpec::default(),
                    {
                        let item = item.clone();
                        move || IconInDock(item.clone())
                    },
                );
            }
        },
    );
}

#[composable]
fn DockRow(groups: Vec<Vec<DockItem>>, sink: DockSink, pulled: PulledIcon) {
    Row(
        Modifier::empty().fill_max_height().padding_symmetric(DOCK_PAD, 0.0),
        RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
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
                }
                for item in group {
                    let (item, sink, pulled) = (item.clone(), sink.clone(), pulled.clone());
                    cranpose::key(item.tag.clone(), move || {
                        DockIcon(item.clone(), sink.clone(), pulled.clone());
                    });
                }
            }
        },
    );
}

/// Name and center of the dock icon with this tag. An icon that left the dock has none.
pub fn dock_label(groups: &[Vec<DockItem>], tag: &str) -> Option<(String, f32)> {
    let (item, left) = places(groups).find(|(item, _)| item.tag == tag)?;
    Some((item.name.clone(), left + DOCK_STEP * 0.5))
}

/// A longer way of the pointer is a pull. `clickable` has the same limit for a click.
const PULL_START: f32 = 8.0;

struct Press {
    /// Place of the pointer at the start.
    x: f32,
    /// Left edges of this icon and of the first and the last movable icon.
    left: f32,
    range: (f32, f32),
    pulls: bool,
    /// Last reported number of places.
    reported: i32,
}

/// Reports the secondary button and the pull of an icon. The place of the icon changes during a
/// pull, so the distance counts in the coordinates of the dock.
async fn dock_press(scope: PointerInputScope, tag: String, sink: DockSink, pulled: PulledIcon) {
    scope
        .await_pointer_event_scope(|events| async move {
            let mut press: Option<Press> = None;
            loop {
                let event = events.await_pointer_event().await;
                let x = event.global_position.x;
                match event.kind {
                    PointerEventKind::Down if event.buttons.contains(PointerButton::Secondary) => {
                        (sink.0)(&tag, DockEvent::Menu);
                    }
                    PointerEventKind::Down => {
                        let places = pulled.places.borrow();
                        let left = places.iter().find(|place| place.0 == tag).map(|place| place.1);
                        press = left.zip(places.first().zip(places.last())).map(|(left, (first, last))| {
                            Press { x, left, range: (first.1, last.1), pulls: false, reported: 0 }
                        });
                    }
                    PointerEventKind::Move => {
                        let Some(press) = &mut press else { continue };
                        let way = x - press.x;
                        if !press.pulls {
                            if way.abs() <= PULL_START {
                                continue;
                            }
                            press.pulls = true;
                            pulled.tag.set(Some(tag.clone()));
                            (sink.0)(&tag, DockEvent::Hover(false));
                        }
                        pulled.left.set((press.left + way).clamp(press.range.0, press.range.1));
                        let places = libm::roundf(way / DOCK_STEP) as i32;
                        if places != press.reported {
                            press.reported = places;
                            (sink.0)(&tag, DockEvent::Pull(places));
                        }
                    }
                    PointerEventKind::Up | PointerEventKind::Cancel => {
                        if press.take().is_some_and(|press| press.pulls) {
                            pulled.tag.set(None);
                            let done = event.kind == PointerEventKind::Up;
                            (sink.0)(&tag, DockEvent::Drop { done });
                        }
                    }
                    _ => {}
                }
            }
        })
        .await;
}

#[composable]
fn DockIcon(item: DockItem, sink: DockSink, pulled: PulledIcon) {
    let p = palette();
    let tag = item.tag.clone();
    let (press, press_tag) = (sink.clone(), tag.clone());
    let gap = pulled.tag.get().as_ref() == Some(&tag);
    let open = item.open && !gap;
    let click = item.on_click.clone();
    Box(
        Modifier::empty()
            .test_tag(item.tag.clone())
            .content_description(item.name.clone())
            .width(DOCK_STEP)
            .fill_max_height()
            .draw_behind(move |scope| {
                let s = scope.size();
                if open {
                    let fill = Rect { x: 1.0, y: 3.0, width: s.width - 2.0, height: s.height - 9.0 };
                    scope.draw_round_rect_at(fill, Brush::solid(p.control_hover), CornerRadii::uniform(radius::PANEL));
                }
            })
            .pointer_input(item.tag.clone(), move |scope| {
                let (sink, tag) = (sink.clone(), tag.clone());
                hover(scope, move |on| (sink.0)(&tag, DockEvent::Hover(on)))
            })
            .pointer_input(item.tag.clone(), move |scope| {
                dock_press(scope, press_tag.clone(), press.clone(), pulled.clone())
            })
            .clickable_with_indication(Indication::NONE, move |_| click.run()),
        BoxSpec::default(),
        move || {
            if !gap {
                IconInDock(item.clone());
            }
        },
    );
}

/// Picture of an icon with the dot of a running program.
#[composable]
fn IconInDock(item: DockItem) {
    let ink = palette().label;
    let running = item.running;
    Column(
        Modifier::empty()
            .width(DOCK_STEP)
            .fill_max_height()
            .draw_behind(move |scope| {
                if running {
                    let s = scope.size();
                    let dot = Point::new(s.width * 0.5, s.height - 5.0);
                    scope.draw_circle(Brush::solid(ink), dot, 2.0);
                }
            })
            .padding_each(0.0, 5.0, 0.0, 0.0),
        ColumnSpec::default().horizontal_alignment(HorizontalAlignment::CenterHorizontally),
        move || AppIconView(item.icon.clone(), metric::DOCK_ICON, item.badge.clone()),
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

/// Date of the menu bar, as in `Wed Dec 23`. A clock without a valid date gives `None`.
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
    Some(format!("{} {name} {day}", DAYS[weekday as usize]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn date_has_the_right_weekday() {
        for (date, text) in [
            ((2026, 12, 23), "Wed Dec 23"), ((2024, 2, 29), "Thu Feb 29"), ((2024, 3, 1), "Fri Mar 1"),
            ((2000, 1, 1), "Sat Jan 1"), ((2100, 3, 1), "Mon Mar 1"),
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
