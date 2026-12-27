//! Parts of the desktop outside the windows: menu bar items, dock and Control Center tiles.

use std::cell::RefCell;
use std::rc::Rc;

use cranpose::prelude::*;

use crate::controls::{Action, CachedText, LabelAnnotated, SharedAppIconBox, hover};
use crate::icons::{AppIcon, Symbol, SymbolView};
use crate::theme::{metric, palette, radius, size, space, strong, text};

/// Feedback for controls under the pointer. It lightens dark surfaces and darkens light ones.
pub fn indication() -> Indication {
    let ink = palette().label;
    Indication::overlay(ink.with_alpha(0.07), ink.with_alpha(0.16))
}

/// Title in the menu bar: a menu or the clock. `open` marks the item of the visible menu.
/// `follow` opens the item when the pointer enters it, as long as another menu is open.
#[composable]
pub fn BarText(
    tag: String,
    label: String,
    bold: bool,
    open: bool,
    follow: bool,
    on_click: impl Fn() + 'static,
) {
    let p = palette();
    let style = if bold {
        strong(p.label, size::BODY)
    } else {
        text(p.label, size::BODY)
    };
    let label_slot = remember(|| RefCell::new(CachedText::new()));
    let label_text = label_slot.with(|cell| cell.borrow_mut().update_owned(label));
    BarItem(tag, String::new(), open, follow, on_click, move || {
        Text(label_text.clone(), Modifier::empty(), style.clone());
    });
}

/// Symbol in the menu bar with an optional short text beside it.
#[expect(
    clippy::too_many_arguments,
    reason = "public BarSymbol composable signature"
)]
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
    let value_slot = remember(|| RefCell::new(CachedText::new()));
    let value_text = value_slot.with(|cell| cell.borrow_mut().update_owned(value));
    BarItem(tag, name, open, follow, on_click, move || {
        SymbolView(symbol, 16.0, ink);
        if !value_text.text().is_empty() {
            Text(
                value_text.clone(),
                Modifier::empty(),
                text(ink, size::CAPTION),
            );
        }
    });
}

/// Width of a `BarText`. A menu opens below its title, so its position needs this value.
#[inline]
pub fn bar_text_width(label: &str, bold: bool) -> f32 {
    let style = if bold {
        strong(Color::WHITE, size::BODY)
    } else {
        text(Color::WHITE, size::BODY)
    };
    styled_width(label, &style) + 2.0 * space::S
}

/// Width of a `BarSymbol` without a text beside it.
pub const BAR_SYMBOL_W: f32 = 16.0 + 2.0 * space::S;

/// Width of one line of regular text.
#[inline]
pub fn text_width(label: &str, size: f32) -> f32 {
    styled_width(label, &text(Color::WHITE, size))
}

const MEASURE_CACHE_SETS: usize = 64;
const MEASURE_CACHE_MAX_LEN: usize = 256;

std::thread_local! {
    static MEASURE_TEXT_CACHE: RefCell<[[Option<cranpose_ui::text::AnnotatedString>; 2]; MEASURE_CACHE_SETS]> =
        const { RefCell::new([const { [None, None] }; MEASURE_CACHE_SETS]) };
}

#[inline]
fn measure_slot(bytes: &[u8]) -> usize {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    ((h ^ (h >> 32)) as usize) & (MEASURE_CACHE_SETS - 1)
}

#[inline]
fn styled_width(label: &str, style: &TextStyle) -> f32 {
    if label.is_empty() {
        return 0.0;
    }
    if label.len() > MEASURE_CACHE_MAX_LEN {
        return cranpose_ui::text::measure_text(
            &cranpose_ui::text::AnnotatedString::from(label),
            style,
        )
        .width;
    }
    let idx = measure_slot(label.as_bytes());
    MEASURE_TEXT_CACHE.with(|cell| {
        if let Ok(mut sets) = cell.try_borrow_mut() {
            let pair = &mut sets[idx];
            if !pair[0].as_ref().is_some_and(|s| s.text() == label) {
                if pair[1].as_ref().is_some_and(|s| s.text() == label) {
                    pair.swap(0, 1);
                } else {
                    pair[1] = pair[0].take();
                    pair[0] = Some(cranpose_ui::text::AnnotatedString::from(label));
                }
            }
            let text = pair[0].as_ref().expect("populated cache slot");
            cranpose_ui::text::measure_text(text, style).width
        } else {
            cranpose_ui::text::measure_text(&cranpose_ui::text::AnnotatedString::from(label), style)
                .width
        }
    })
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
            .background(if open {
                p.control_pressed
            } else {
                Color::TRANSPARENT
            })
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

type DockCallback = Rc<dyn Fn(&str, DockEvent)>;

/// Gets the tag of a dock icon and what the pointer does with it.
#[derive(Clone)]
pub struct DockSink(DockCallback);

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
#[inline]
pub fn dock_width(icons: usize, separators: usize) -> f32 {
    let cells = icons as f32 * DOCK_STEP;
    cells + separators as f32 * SEPARATOR_W + metric::DOCK_GAP + 2.0
}

/// Largest number of icons that fit into `width` with two separators.
#[inline]
pub fn dock_capacity(width: f32) -> usize {
    let free = width - 2.0 * SEPARATOR_W - metric::DOCK_GAP - 2.0;
    (free / DOCK_STEP).max(0.0) as usize
}

const SEPARATOR_W: f32 = 9.0;
// Width of the place of one icon.
const DOCK_STEP: f32 = metric::DOCK_ICON + metric::DOCK_GAP;
/// Height of the dock panel: icon, dot and padding.
pub const DOCK_H: f32 = metric::DOCK_ICON + 16.0;

// The icon that the pointer pulls. It leaves a gap in the dock and follows the pointer.
#[derive(Clone)]
struct PulledIcon {
    tag: MutableState<Option<Rc<str>>>,
    // Left edge. Only the layer of the icon reads it, so a pointer move composes nothing.
    left: MutableState<f32>,
    // Tags and left edges of the movable icons.
    places: Rc<RefCell<Vec<(String, f32)>>>,
}

impl PartialEq for PulledIcon {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.places, &other.places)
    }
}

// Icons with their left edges in the dock.
fn places(groups: &[Vec<DockItem>]) -> impl Iterator<Item = (&DockItem, f32)> {
    let mut next = DOCK_PAD;
    groups
        .iter()
        .filter(|group| !group.is_empty())
        .flat_map(move |group| {
            let left = next;
            next += DOCK_STEP * group.len() as f32 + SEPARATOR_W;
            group
                .iter()
                .enumerate()
                .map(move |(at, item)| (item, left + DOCK_STEP * at as f32))
        })
}

const DOCK_PAD: f32 = metric::DOCK_GAP * 0.5 + 1.0;

/// Updates `dst` in place with `(tag, left_x)` for every movable icon in `groups`.
/// Reuses existing `Vec` and `String` capacities so steady-state frames perform zero heap
/// allocations. Returns `true` if any entry changed.
pub fn sync_dock_places(dst: &mut Vec<(String, f32)>, groups: &[Vec<DockItem>]) -> bool {
    let mut changed = false;
    let mut count = 0usize;
    for (item, left) in places(groups) {
        if !item.movable {
            continue;
        }
        if let Some(slot) = dst.get_mut(count) {
            if slot.0 != item.tag {
                slot.0.clear();
                slot.0.push_str(&item.tag);
                changed = true;
            }
            if slot.1.to_bits() != left.to_bits() {
                slot.1 = left;
                changed = true;
            }
        } else {
            dst.push((item.tag.clone(), left));
            changed = true;
        }
        count += 1;
    }
    if dst.len() != count {
        dst.truncate(count);
        changed = true;
    }
    changed
}

/// Evaluates one pointer move during a dock icon pull without heap allocation.
/// Returns `(pulls_active, clamped_left, newly_reported_place_delta)`.
#[inline]
pub fn dock_pull_step(
    start_x: f32,
    cur_x: f32,
    orig_left: f32,
    range: (f32, f32),
    pulling: bool,
    last_reported: i32,
) -> (bool, f32, Option<i32>) {
    let way = cur_x - start_x;
    if !pulling && way.abs() <= PULL_START {
        return (false, orig_left, None);
    }
    let left = (orig_left + way).clamp(range.0, range.1);
    let place_delta = libm::roundf(way / DOCK_STEP) as i32;
    let emit = (place_delta != last_reported).then_some(place_delta);
    (true, left, emit)
}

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
    sync_dock_places(&mut pulled.places.borrow_mut(), &groups);
    let groups = Rc::new(groups);
    Box(
        Modifier::empty()
            .height(DOCK_H)
            .background(p.dock)
            .rounded_corners(radius::DOCK)
            .border(1.0, p.outline, RoundedCornerShape::uniform(radius::DOCK)),
        BoxSpec::default(),
        move || {
            DockRow(Rc::clone(&groups), sink.clone(), pulled.clone());
            let shown = pulled.tag.get().and_then(|tag| {
                groups
                    .iter()
                    .enumerate()
                    .find_map(|(gi, g)| g.iter().position(|i| i.tag == *tag).map(|ii| (gi, ii)))
            });
            if let Some((gi, ii)) = shown {
                let left = pulled.left;
                let groups = Rc::clone(&groups);
                Box(
                    Modifier::empty()
                        .size_points(DOCK_STEP, DOCK_H)
                        .graphics_layer_block(move |layer| layer.translation_x = left.get()),
                    BoxSpec::default(),
                    move || IconInDock(Rc::clone(&groups), gi, ii),
                );
            }
        },
    );
}

#[composable]
fn DockRow(groups: Rc<Vec<Vec<DockItem>>>, sink: DockSink, pulled: PulledIcon) {
    Row(
        Modifier::empty()
            .fill_max_height()
            .padding_symmetric(DOCK_PAD, 0.0),
        RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let mut sep = false;
            for (gi, group) in groups.iter().enumerate() {
                if group.is_empty() {
                    continue;
                }
                if sep {
                    Box(
                        Modifier::empty()
                            .size_points(SEPARATOR_W, 36.0)
                            .draw_behind(|scope| {
                                let h = scope.size().height;
                                let line = Rect {
                                    x: SEPARATOR_W * 0.5 - 0.5,
                                    y: 0.0,
                                    width: 1.0,
                                    height: h,
                                };
                                scope.draw_rect_at(line, Brush::solid(palette().outline));
                            }),
                        BoxSpec::default(),
                        || {},
                    );
                }
                sep = true;
                for ii in 0..group.len() {
                    let (child_groups, sink, pulled) =
                        (Rc::clone(&groups), sink.clone(), pulled.clone());
                    cranpose::key(groups[gi][ii].tag.as_str(), move || {
                        DockIcon(
                            Rc::clone(&child_groups),
                            gi,
                            ii,
                            sink.clone(),
                            pulled.clone(),
                        );
                    });
                }
            }
        },
    );
}

/// Borrowed name and center of the dock icon with `tag` (zero heap allocation).
#[inline]
pub fn dock_label_str<'a>(groups: &'a [Vec<DockItem>], tag: &str) -> Option<(&'a str, f32)> {
    let (item, left) = places(groups).find(|(item, _)| item.tag == tag)?;
    Some((item.name.as_str(), left + DOCK_STEP * 0.5))
}

/// Name and center of the dock icon with this tag. An icon that left the dock has none.
#[inline]
pub fn dock_label(groups: &[Vec<DockItem>], tag: &str) -> Option<(String, f32)> {
    dock_label_str(groups, tag).map(|(name, cx)| (String::from(name), cx))
}

// A longer way of the pointer is a pull. `clickable` has the same limit for a click.
const PULL_START: f32 = 8.0;

struct Press {
    // Place of the pointer at the start.
    x: f32,
    // Left edges of this icon and of the first and the last movable icon.
    left: f32,
    range: (f32, f32),
    pulls: bool,
    // Last reported number of places.
    reported: i32,
}

// Reports the secondary button and the pull of an icon. The place of the icon changes during a
// pull, so the distance counts in the coordinates of the dock.
async fn dock_press(scope: PointerInputScope, tag: Rc<str>, sink: DockSink, pulled: PulledIcon) {
    scope
        .await_pointer_event_scope(|events| async move {
            let mut press: Option<Press> = None;
            loop {
                let event = events.await_pointer_event().await;
                let x = event.global_position.x;
                match event.kind {
                    PointerEventKind::ButtonDown(PointerButton::Secondary) => {
                        (sink.0)(&tag, DockEvent::Menu)
                    }
                    PointerEventKind::Down => {
                        let places = pulled.places.borrow();
                        let left = places
                            .iter()
                            .find(|place| place.0 == *tag)
                            .map(|place| place.1);
                        press = left.zip(places.first().zip(places.last())).map(
                            |(left, (first, last))| Press {
                                x,
                                left,
                                range: (first.1, last.1),
                                pulls: false,
                                reported: 0,
                            },
                        );
                    }
                    PointerEventKind::Move => {
                        let Some(press) = &mut press else { continue };
                        let (now_pulling, left, emit) = dock_pull_step(
                            press.x,
                            x,
                            press.left,
                            press.range,
                            press.pulls,
                            press.reported,
                        );
                        if !now_pulling {
                            continue;
                        }
                        if !press.pulls {
                            press.pulls = true;
                            pulled.tag.set(Some(Rc::clone(&tag)));
                            (sink.0)(&tag, DockEvent::Hover(false));
                        }
                        pulled.left.set(left);
                        if let Some(places) = emit {
                            press.reported = places;
                            (sink.0)(&tag, DockEvent::Pull(places));
                        }
                    }
                    PointerEventKind::Up | PointerEventKind::Cancel
                        if press.take().is_some_and(|press| press.pulls) =>
                    {
                        pulled.tag.set(None);
                        let done = event.kind == PointerEventKind::Up;
                        (sink.0)(&tag, DockEvent::Drop { done });
                    }
                    _ => {}
                }
            }
        })
        .await;
}

#[composable]
fn DockIcon(
    groups: Rc<Vec<Vec<DockItem>>>,
    group_idx: usize,
    item_idx: usize,
    sink: DockSink,
    pulled: PulledIcon,
) {
    let item = &groups[group_idx][item_idx];
    let p = palette();
    let tag_cache = remember(|| RefCell::new(Rc::<str>::from("")));
    let tag: Rc<str> = tag_cache.with(|cell| {
        let mut slot = cell.borrow_mut();
        if &**slot != item.tag.as_str() {
            *slot = Rc::from(item.tag.as_str());
        }
        Rc::clone(&slot)
    });
    let (press, press_tag) = (sink.clone(), Rc::clone(&tag));
    let gap = pulled.tag.get().as_deref() == Some(&*tag);
    let open = item.open && !gap;
    let click = item.on_click.clone();
    let groups_child = Rc::clone(&groups);
    Box(
        Modifier::empty()
            .test_tag(item.tag.as_str())
            .content_description(item.name.as_str())
            .width(DOCK_STEP)
            .fill_max_height()
            .draw_behind(move |scope| {
                let s = scope.size();
                if open {
                    let fill = Rect {
                        x: 1.0,
                        y: 3.0,
                        width: s.width - 2.0,
                        height: s.height - 9.0,
                    };
                    scope.draw_round_rect_at(
                        fill,
                        Brush::solid(p.control_hover),
                        CornerRadii::uniform(radius::PANEL),
                    );
                }
            })
            .pointer_input(Rc::clone(&tag), move |scope| {
                let (sink, tag) = (sink.clone(), Rc::clone(&tag));
                hover(scope, move |on| (sink.0)(&tag, DockEvent::Hover(on)))
            })
            .pointer_input(Rc::clone(&press_tag), move |scope| {
                dock_press(scope, Rc::clone(&press_tag), press.clone(), pulled.clone())
            })
            .clickable_with_indication(Indication::NONE, move |_| click.run()),
        BoxSpec::default(),
        move || {
            if !gap {
                IconInDock(Rc::clone(&groups_child), group_idx, item_idx);
            }
        },
    );
}

// Picture of an icon with the dot of a running program.
#[composable]
fn IconInDock(groups: Rc<Vec<Vec<DockItem>>>, group_idx: usize, item_idx: usize) {
    let ink = palette().label;
    let item = &groups[group_idx][item_idx];
    let running = item.running;
    let badge_slot = remember(|| RefCell::new(CachedText::new()));
    let badge_text = if item.badge.is_empty() {
        None
    } else {
        Some(badge_slot.with(|cell| cell.borrow_mut().update_str(&item.badge)))
    };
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
        move || {
            let draw_groups = Rc::clone(&groups);
            SharedAppIconBox(
                move |scope| {
                    draw_groups[group_idx][item_idx]
                        .icon
                        .draw(scope, 0.0, 0.0, metric::DOCK_ICON);
                },
                metric::DOCK_ICON,
                badge_text.clone(),
            );
        },
    );
}

/// Size of a `HoverLabel`.
#[inline]
pub fn hover_label_size(name: &str) -> (f32, f32) {
    let width = text_width(name, size::CAPTION);
    (libm::ceilf(width) + 2.0 * space::M, HOVER_LABEL_H)
}

const HOVER_LABEL_H: f32 = 26.0;

/// Name of a dock icon on a small panel.
#[composable]
pub fn HoverLabel(name: String) {
    let p = palette();
    let name_slot = remember(|| RefCell::new(CachedText::new()));
    let name_text = name_slot.with(|cell| cell.borrow_mut().update_owned(name));
    Box(
        crate::controls::panel(Modifier::empty().fill_max_size(), radius::CONTROL),
        BoxSpec::default().content_alignment(Alignment::CENTER),
        move || {
            Text(
                name_text.clone(),
                Modifier::empty(),
                text(p.label, size::CAPTION),
            );
        },
    );
}

/// Tile of the Control Center with a round symbol, a name and a state.
#[composable]
pub fn ControlTile(
    tag: String,
    symbol: Symbol,
    on: bool,
    title: String,
    state: String,
    on_click: impl Fn() + 'static,
) {
    let p = palette();
    let texts = remember(|| RefCell::new((CachedText::new(), CachedText::new())));
    let (title_text, state_text) = texts.with(|cell| {
        let mut slot = cell.borrow_mut();
        (slot.0.update_owned(title), slot.1.update_owned(state))
    });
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
            let (title_text, state_text) = (title_text.clone(), state_text.clone());
            Row(
                Modifier::empty().fill_max_height(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(10.0))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    RoundSymbol(symbol, on, 30.0);
                    let (title_text, state_text) = (title_text.clone(), state_text.clone());
                    Column(
                        Modifier::empty().weight(1.0),
                        ColumnSpec::default()
                            .vertical_arrangement(LinearArrangement::spaced_by(1.0)),
                        move || {
                            LabelAnnotated(
                                title_text.clone(),
                                strong(p.label, size::BODY),
                                Modifier::empty(),
                            );
                            if !state_text.text().is_empty() {
                                LabelAnnotated(
                                    state_text.clone(),
                                    text(p.label_secondary, size::SMALL),
                                    Modifier::empty(),
                                );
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

#[cfg(test)]
#[path = "tests/shell_tests.rs"]
mod tests;
