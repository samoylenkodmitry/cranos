//! Controls that every window shares: buttons, switches, segments, sliders, rows and groups.

use std::cell::{Cell, RefCell};
use std::ops::Range;
use std::rc::Rc;

use cranos_runtime::openai_sse::push_u64_dec;
use cranos_runtime::text_edit::TextEdit;
use cranpose::prelude::*;
use cranpose_ui::text::{AnnotatedString, SpanStyle, TextLayoutOptions, prepare_text_layout};

use crate::icons::{AppIcon, AppIconView, Symbol, SymbolView};
use crate::shell::text_width;
use crate::text_mouse::{OnEdit, Spot, TextMouse, first_visible};
use crate::theme::{metric, palette, radius, size, space, strong, text};

type SpotFn = Rc<dyn Fn(Point) -> Spot>;

#[derive(Default)]
pub(crate) struct CachedText(AnnotatedString);

impl CachedText {
    pub(crate) fn new() -> Self {
        Self(AnnotatedString::default())
    }

    pub(crate) fn update_str(&mut self, s: &str) -> AnnotatedString {
        if self.0.text() != s {
            self.0 = if s.is_empty() {
                AnnotatedString::default()
            } else {
                AnnotatedString::from(s)
            };
        }
        self.0.clone()
    }

    pub(crate) fn clone_shared(&self) -> AnnotatedString {
        self.0.clone()
    }

    pub(crate) fn update_owned(&mut self, s: String) -> AnnotatedString {
        if self.0.text() != s.as_str() {
            self.0 = if s.is_empty() {
                AnnotatedString::default()
            } else {
                AnnotatedString::from(s)
            };
        }
        self.0.clone()
    }
}

// One line of pre-shared `AnnotatedString` text ending with an ellipsis when too narrow.
#[composable]
pub(crate) fn LabelAnnotated(value: AnnotatedString, style: TextStyle, modifier: Modifier) {
    BasicText(value, modifier, style, TextOverflow::Ellipsis, false, 1, 1);
}

struct FieldMouseCache {
    text: Rc<str>,
    visible: AnnotatedString,
    from: usize,
    font_size: f32,
    spot: SpotFn,
}

struct AreaMouseCache {
    text: Rc<str>,
    spot: SpotFn,
}

/// Callback that a value such as a dock item keeps. A clone shares it.
#[derive(Clone)]
pub struct Action(Rc<dyn Fn()>);

impl Action {
    pub fn new(run: impl Fn() + 'static) -> Self {
        Self(Rc::new(run))
    }

    pub fn run(&self) {
        (self.0)();
    }
}

// Two actions are equal when they share one callback. A component that gets a new action
// composes again. A component that recomposes because of its own state keeps the old one.
impl PartialEq for Action {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

#[inline]
fn tagged(modifier: Modifier, tag: &str) -> Modifier {
    if tag.is_empty() {
        modifier
    } else {
        modifier.test_tag(tag)
    }
}

/// One line of text that ends with an ellipsis when the place is too narrow.
#[composable]
pub fn Label(value: String, style: TextStyle, modifier: Modifier) {
    BasicText(value, modifier, style, TextOverflow::Ellipsis, false, 1, 1);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ButtonKind {
    /// Gray push button.
    Normal,
    /// The main action of a window.
    Primary,
    /// An action that removes data or stops a program.
    Destructive,
    /// Text without a fill, for toolbars.
    Plain,
}

/// Push button with a fixed height.
#[composable]
pub fn PushButton(
    tag: String,
    label: String,
    kind: ButtonKind,
    enabled: bool,
    on_click: impl Fn() + 'static,
) {
    let p = palette();
    let (fill, ink) = match kind {
        ButtonKind::Normal => (p.control, p.label),
        ButtonKind::Primary => (p.accent, p.on_accent),
        ButtonKind::Destructive => (p.control, p.red),
        ButtonKind::Plain => (Color::TRANSPARENT, p.label),
    };
    let ink = if enabled { ink } else { p.label_tertiary };
    let fill = if enabled || kind != ButtonKind::Primary {
        fill
    } else {
        p.control
    };
    let label_slot = remember(|| RefCell::new(CachedText::new()));
    let label_text = label_slot.with(|cell| cell.borrow_mut().update_owned(label));
    Button(
        tagged(Modifier::empty(), &tag)
            .semantics(move |c| c.enabled = enabled)
            .height(metric::CONTROL_H)
            .background(fill)
            .rounded_corners(radius::CONTROL)
            .padding_symmetric(space::M, 0.0),
        ButtonSpec::default(),
        move || {
            if enabled {
                on_click();
            }
        },
        move || {
            let label_text = label_text.clone();
            Row(
                Modifier::empty().fill_max_height(),
                RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    Text(label_text.clone(), Modifier::empty(), text(ink, size::BODY));
                },
            );
        },
    );
}

/// Square button with one symbol. `active` shows a pressed state that stays.
#[composable]
pub fn IconButton(
    tag: String,
    name: String,
    symbol: Symbol,
    active: bool,
    enabled: bool,
    on_click: impl Fn() + 'static,
) {
    let p = palette();
    let ink = match (enabled, active) {
        (false, _) => p.label_tertiary,
        (true, true) => p.label,
        (true, false) => p.label_secondary,
    };
    Button(
        tagged(Modifier::empty(), &tag)
            .content_description(name)
            .size_points(28.0, metric::CONTROL_H)
            .background(if active {
                p.control_pressed
            } else {
                Color::TRANSPARENT
            })
            .rounded_corners(radius::CONTROL),
        ButtonSpec::default(),
        move || {
            if enabled {
                on_click();
            }
        },
        move || {
            Box(
                Modifier::empty().fill_max_size(),
                BoxSpec::default().content_alignment(Alignment::CENTER),
                move || SymbolView(symbol, 16.0, ink),
            );
        },
    );
}

/// On and off switch.
#[composable]
pub fn Switch(tag: String, name: String, on: bool, on_toggle: impl Fn() + 'static) {
    let p = palette();
    let fill = if on { p.accent } else { p.control_pressed };
    Button(
        tagged(Modifier::empty(), &tag)
            .content_description(name)
            .semantics(move |c| c.toggled = Some(ToggleableState::from(on)))
            .size_points(38.0, 22.0)
            .background(fill)
            .rounded_corners(radius::PILL)
            .draw_behind(move |scope| {
                let x = if on { 27.0 } else { 11.0 };
                scope.draw_circle(
                    Brush::solid(Color::from_rgb_u8(0, 0, 0).with_alpha(0.22)),
                    Point::new(x, 11.8),
                    9.2,
                );
                scope.draw_circle(Brush::solid(Color::WHITE), Point::new(x, 11.0), 9.0);
            }),
        ButtonSpec::default(),
        move || on_toggle(),
        || {},
    );
}

/// Appends a segment button test tag (`"{base}:{index}"`) directly into `out` without clearing
/// existing content or invoking `core::fmt` (0 heap allocations when `out` has capacity).
#[inline]
pub fn append_segment_tag_into(out: &mut String, base: &str, index: usize) {
    if base.is_empty() {
        return;
    }
    out.push_str(base);
    out.push(':');
    push_u64_dec(out, index as u64);
}

/// Formats a segment button test tag (`"{base}:{index}"`) directly into `out` with zero
/// `core::fmt` overhead and zero heap allocations when `out` has capacity.
#[inline]
pub fn segment_tag_into(out: &mut String, base: &str, index: usize) {
    out.clear();
    append_segment_tag_into(out, base, index);
}

/// Appends a pop-up button content description (`"{name}: {value}"`) directly into `out` without
/// clearing existing content or invoking `core::fmt`.
#[inline]
pub fn append_popup_description_into(out: &mut String, name: &str, value: &str) {
    out.push_str(name);
    out.push_str(": ");
    out.push_str(value);
}

/// Formats a pop-up button content description (`"{name}: {value}"`) directly into `out` with zero
/// `core::fmt` overhead and zero heap allocations when `out` has capacity.
#[inline]
pub fn popup_description_into(out: &mut String, name: &str, value: &str) {
    out.clear();
    append_popup_description_into(out, name, value);
}

/// A row of two or more choices. One of them is selected.
#[composable]
pub fn Segments(
    tag: String,
    labels_in: Vec<String>,
    selected: usize,
    on_select: impl Fn(usize) + 'static,
) {
    let p = palette();
    let on_select = Rc::new(on_select);
    let labels = remember(|| Rc::new(RefCell::new(Vec::<CachedText>::new()))).with(Rc::clone);
    {
        let mut slots = labels.borrow_mut();
        slots.resize_with(labels_in.len(), CachedText::new);
        for (slot, label) in slots.iter_mut().zip(labels_in) {
            let _ = slot.update_owned(label);
        }
    }
    let seg_tag = remember(|| Rc::new(RefCell::new(String::new()))).with(Rc::clone);
    Row(
        Modifier::empty()
            .height(metric::CONTROL_H)
            .background(p.control)
            .rounded_corners(radius::CONTROL)
            .padding(2.0),
        RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let count = labels.borrow().len();
            for index in 0..count {
                let text_val = labels.borrow()[index].0.clone();
                let choose = Rc::clone(&on_select);
                let on = index == selected;
                let modifier = {
                    let mut buf = seg_tag.borrow_mut();
                    segment_tag_into(&mut buf, &tag, index);
                    tagged(Modifier::empty(), &buf)
                };
                Button(
                    modifier
                        .semantics(move |c| c.selected = Some(on))
                        .fill_max_height()
                        .background(if on {
                            p.control_pressed
                        } else {
                            Color::TRANSPARENT
                        })
                        .rounded_corners(radius::SMALL)
                        .padding_symmetric(space::M, 1.5),
                    ButtonSpec::default(),
                    move || choose(index),
                    move || {
                        let ink = if on { p.label } else { p.label_secondary };
                        Text(
                            text_val.clone(),
                            Modifier::empty(),
                            text(ink, size::CAPTION),
                        );
                    },
                );
            }
        },
    );
}

/// Button that shows the chosen value and opens a menu with the other values.
#[composable]
pub fn PopUpButton(tag: String, name: String, value: String, on_click: impl Fn() + 'static) {
    let p = palette();
    let desc_slot = remember(|| RefCell::new(String::new()));
    let value_slot = remember(|| RefCell::new(CachedText::new()));
    let desc_mod = desc_slot.with(|cell| {
        let mut desc = cell.borrow_mut();
        popup_description_into(&mut desc, &name, &value);
        tagged(Modifier::empty(), &tag).content_description(desc.as_str())
    });
    let val_text = value_slot.with(|cell| cell.borrow_mut().update_owned(value));
    Button(
        desc_mod
            .height(metric::CONTROL_H)
            .background(p.control)
            .rounded_corners(radius::CONTROL)
            .padding_each(space::M, 0.0, space::XS, 0.0),
        ButtonSpec::default(),
        move || on_click(),
        move || {
            let val_text = val_text.clone();
            Row(
                Modifier::empty().fill_max_height(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    LabelAnnotated(
                        val_text.clone(),
                        text(p.label, size::BODY),
                        Modifier::empty().width_in(0.0, metric::POP_UP_MAX_W),
                    );
                    Box(
                        Modifier::empty()
                            .size_points(16.0, 16.0)
                            .background(p.accent)
                            .rounded_corners(radius::SMALL)
                            .draw_behind(move |scope| {
                                Symbol::Up.draw(scope, 3.5, 0.5, 9.0, p.on_accent);
                                Symbol::Down.draw(scope, 3.5, 6.5, 9.0, p.on_accent);
                            }),
                        BoxSpec::default(),
                        || {},
                    );
                },
            );
        },
    );
}

/// Text field with one line. The owner of the keyboard keeps the text. It gives the text cursor to the
/// field that gets the keys.
#[composable]
pub fn TextField(
    tag: String,
    symbol: Option<Symbol>,
    value: String,
    placeholder: String,
    cursor: Option<TextEdit>,
    modifier: Modifier,
    on_edit: OnEdit,
) {
    let p = palette();
    let focused = cursor.is_some();
    let edge = if focused { p.accent } else { p.outline };
    let width = if focused { 2.0 } else { 1.0 };
    let desc = if value.is_empty() {
        placeholder.clone()
    } else {
        value.clone()
    };
    let texts = remember(|| Rc::new(RefCell::new((String::new(), String::new())))).with(Rc::clone);
    *texts.borrow_mut() = (value, placeholder);
    let click = on_edit.clone();
    Button(
        tagged(modifier, &tag)
            .content_description(desc)
            .height(metric::ROW_H)
            .background(p.field)
            .rounded_corners(radius::CONTROL)
            .border(width, edge, RoundedCornerShape::uniform(radius::CONTROL))
            .padding_symmetric(space::S, 0.0),
        ButtonSpec::default(),
        // The keyboard, or a click beside the text.
        move || click.run(None),
        move || {
            let (texts, on_edit) = (Rc::clone(&texts), on_edit.clone());
            Row(
                Modifier::empty().fill_max_width().fill_max_height(),
                RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    if let Some(symbol) = symbol {
                        SymbolView(symbol, 14.0, p.label_secondary);
                        Spacer(Modifier::empty().width(space::XS + 2.0));
                    }
                    let place = Modifier::empty().weight(1.0);
                    let (v, ph) = {
                        let guard = texts.borrow();
                        (guard.0.clone(), guard.1.clone())
                    };
                    FieldText(v, ph, cursor, size::BODY, on_edit.clone(), place);
                },
            );
        },
    );
}

/// Builds an [`AnnotatedString`] with zero `SpanStyle` heap allocations when `selected` is empty.
#[inline]
pub fn cursor_annotated_string(
    value: &str,
    selected: Range<usize>,
    accent: Color,
) -> AnnotatedString {
    if selected.is_empty() || selected.start >= selected.end || selected.end > value.len() {
        return AnnotatedString::from(value);
    }
    let mark = SpanStyle {
        background: Some(accent.with_alpha(0.4)),
        ..SpanStyle::default()
    };
    AnnotatedString::builder()
        .append(&value[..selected.start])
        .push_style(mark)
        .append(&value[selected.clone()])
        .pop()
        .append(&value[selected.end..])
        .to_annotated_string()
}

/// A text with its selected part and its cursor. The cursor is a thin line behind the text, so the letters
/// keep their places. `one_line` keeps the text in one line.
#[composable]
pub fn CursorText(
    value: String,
    selected: Range<usize>,
    cursor: Option<usize>,
    one_line: bool,
    modifier: Modifier,
    style: TextStyle,
) {
    let accent = palette().accent;
    let shown = cursor_annotated_string(&value, selected, accent);
    let (plain, look) = if cursor.is_some() {
        (Some(shown.clone()), Some(style.clone()))
    } else {
        (None, None)
    };
    let modifier = modifier.draw_behind(move |scope| {
        let (Some(cursor), Some(plain), Some(look)) = (cursor, &plain, &look) else {
            return;
        };
        let room = (!one_line).then_some(scope.size().width);
        let place = prepare_text_layout(plain, look, TextLayoutOptions::default(), room)
            .layout
            .cursor_rect(cursor);
        scope.draw_rect_at(
            Rect {
                width: 1.5,
                ..place
            },
            Brush::solid(accent),
        );
    });
    let (overflow, lines) = if one_line {
        (TextOverflow::Ellipsis, 1)
    } else {
        (TextOverflow::Clip, usize::MAX)
    };
    BasicText(shown, modifier, style, overflow, !one_line, lines, 1);
}

// The text of a field with one line. The start of a line that is wider than the field goes out of view, so
// that the cursor stays in view. The mouse moves the cursor and selects.
#[composable]
pub(crate) fn FieldText(
    value: String,
    placeholder: String,
    edit: Option<TextEdit>,
    size: f32,
    on_edit: OnEdit,
    modifier: Modifier,
) {
    let mouse = remember(|| Rc::new(TextMouse::default())).with(Rc::clone);
    let first = remember(|| Rc::new(Cell::new(0))).with(Rc::clone);
    let empty_text: Rc<str> = remember(|| Rc::<str>::from("")).with(Rc::clone);
    let empty_spot: SpotFn = remember(|| Rc::new(|_| Spot::default()) as SpotFn).with(Rc::clone);
    let cache = remember(|| Rc::new(RefCell::new(Option::<FieldMouseCache>::None))).with(Rc::clone);
    let placeholder_slot = remember(|| RefCell::new(CachedText::new()));
    let placeholder_text =
        placeholder_slot.with(|cell| cell.borrow_mut().update_owned(placeholder));
    let value_slot = remember(|| Rc::new(RefCell::new(String::new()))).with(Rc::clone);
    {
        let mut slot = value_slot.borrow_mut();
        if *slot != value {
            *slot = value;
        }
    }
    let place = modifier.fill_max_height().then(mouse.modifier());
    Row(
        place,
        RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let p = palette();
            if value_slot.borrow().is_empty() {
                first.set(0);
                mouse.show_shared(
                    Rc::clone(&empty_text),
                    edit,
                    Rc::clone(&empty_spot),
                    on_edit.clone(),
                );
                if edit.is_some() {
                    Box(
                        Modifier::empty()
                            .size_points(1.5, size + 3.0)
                            .background(p.accent),
                        BoxSpec::default(),
                        || {},
                    );
                }
                LabelAnnotated(
                    placeholder_text.clone(),
                    text(p.label_tertiary, size),
                    Modifier::empty(),
                );
                return;
            }
            let (value_slot, on_edit, mouse, first, cache) = (
                Rc::clone(&value_slot),
                on_edit.clone(),
                Rc::clone(&mouse),
                Rc::clone(&first),
                Rc::clone(&cache),
            );
            BoxWithConstraints(Modifier::empty(), move |field| {
                let room = field.max_width().0 - space::S;
                let style = text(p.label, size);
                let (shown_visible, edit, from, shared_text, shared_spot) = {
                    let guard = value_slot.borrow();
                    let val = guard.as_str();
                    let edit = edit.map(|edit| edit.within(val));
                    let from = edit.map_or(0, |edit| {
                        first_visible(val, first.get(), edit.cursor(), |part| {
                            text_width(part, size) <= room
                        })
                    });
                    first.set(from);
                    let mut slot = cache.borrow_mut();
                    let rebuild = slot.as_ref().is_none_or(|c| {
                        &*c.text != val || c.from != from || c.font_size.to_bits() != size.to_bits()
                    });
                    if rebuild {
                        let text_rc: Rc<str> = Rc::from(val);
                        let visible = AnnotatedString::from(&val[from..]);
                        let look = style.clone();
                        let spot_text = Rc::clone(&text_rc);
                        let spot: SpotFn = Rc::new(move |at| {
                            let visible = &spot_text[from..];
                            let line = AnnotatedString::from(visible);
                            let layout = prepare_text_layout(
                                &line,
                                &look,
                                TextLayoutOptions::default(),
                                None,
                            );
                            Spot::in_layout(visible, &layout, Point { y: 0.0, ..at }).after(from)
                        });
                        *slot = Some(FieldMouseCache {
                            text: text_rc,
                            visible,
                            from,
                            font_size: size,
                            spot,
                        });
                    }
                    let cached = slot.as_ref().expect("field mouse cache populated");
                    (
                        cached.visible.clone(),
                        edit,
                        from,
                        Rc::clone(&cached.text),
                        Rc::clone(&cached.spot),
                    )
                };
                mouse.show_shared(shared_text, edit, shared_spot, on_edit.clone());
                let selected = edit.map_or(0..0, |edit| edit.selection());
                let selected = selected.start.max(from) - from..selected.end.max(from) - from;
                let cursor = edit.map(|edit| edit.cursor() - from);
                if selected.is_empty() && cursor.is_none() {
                    BasicText(
                        shown_visible,
                        Modifier::empty(),
                        style,
                        TextOverflow::Ellipsis,
                        false,
                        1,
                        1,
                    );
                } else {
                    CursorText(
                        String::from(shown_visible.text()),
                        selected,
                        cursor,
                        true,
                        Modifier::empty(),
                        style,
                    );
                }
            });
        },
    );
}

/// Name of a page at the top of its content.
#[composable]
pub fn PageTitle(title: String, trailing: impl Fn() + 'static) {
    let trailing = Rc::new(trailing);
    let title_slot = remember(|| RefCell::new(CachedText::new()));
    let title_text = title_slot.with(|cell| cell.borrow_mut().update_owned(title));
    Row(
        Modifier::empty()
            .fill_max_width()
            .padding_each(space::S, 0.0, 0.0, space::S),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::SpaceBetween)
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            Text(
                title_text.clone(),
                Modifier::empty(),
                strong(palette().label, size::TITLE),
            );
            let trailing = Rc::clone(&trailing);
            Row(
                Modifier::empty(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || trailing(),
            );
        },
    );
}

/// Explanation below or inside a group. The text wraps.
#[composable]
pub fn Note(value: String, color: Color) {
    Text(
        value,
        Modifier::empty()
            .fill_max_width()
            .padding_symmetric(space::S, space::XS),
        text(color, size::CAPTION),
    );
}

/// Short state text on a tint of its own color.
#[composable]
pub fn Badge(label: String, color: Color) {
    let label_slot = remember(|| RefCell::new(CachedText::new()));
    let label_text = label_slot.with(|cell| cell.borrow_mut().update_owned(label));
    Box(
        Modifier::empty()
            .background(color.with_alpha(0.16))
            .rounded_corners(radius::SMALL)
            .padding_symmetric(6.0, 2.0),
        BoxSpec::default(),
        move || {
            Text(
                label_text.clone(),
                Modifier::empty(),
                strong(color, size::SMALL),
            );
        },
    );
}

/// Line of one point across the parent. `inset` keeps it clear of the row symbol.
#[composable]
pub fn Separator(inset: f32) {
    Box(
        Modifier::empty()
            .fill_max_width()
            .padding_each(inset, 0.0, 0.0, 0.0)
            .height(1.0)
            .draw_behind(move |scope| {
                let s = scope.size();
                let line = Rect {
                    x: inset,
                    y: 0.0,
                    width: (s.width - inset).max(0.0),
                    height: 1.0,
                };
                scope.draw_rect_at(line, Brush::solid(palette().separator));
            }),
        BoxSpec::default(),
        || {},
    );
}

/// Name of a page section above its group.
#[composable]
pub fn SectionTitle(label: String) {
    Text(
        label,
        Modifier::empty().padding_each(space::S, space::S, 0.0, space::XS),
        strong(palette().label_secondary, size::BODY),
    );
}

/// Rows for a technician. A person sees them after a press on "Details".
#[composable(no_skip)]
pub fn Details(tag: String, content: impl Fn() + 'static) {
    let open = cranpose::rememberMutableStateOf(|| false);
    let content = Rc::new(content);
    Column(
        Modifier::empty().fill_max_width(),
        ColumnSpec::default(),
        move || {
            let shown = open.get();
            Button(
                tagged(Modifier::empty(), &tag)
                    .content_description(if shown { "Hide Details" } else { "Details" })
                    .height(metric::CONTROL_H)
                    .rounded_corners(radius::CONTROL)
                    .padding_symmetric(space::XS, 0.0),
                ButtonSpec::default(),
                move || open.set(!open.get_non_reactive()),
                move || {
                    Row(
                        Modifier::empty().fill_max_height(),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(space::XS))
                            .vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            let ink = palette().label_secondary;
                            SymbolView(if shown { Symbol::Down } else { Symbol::Right }, 12.0, ink);
                            Text("Details", Modifier::empty(), text(ink, size::BODY));
                        },
                    );
                },
            );
            if shown {
                content();
            }
        },
    );
}

/// Box around the rows of one section.
#[composable]
pub fn Group(content: impl Fn() + 'static) {
    let p = palette();
    Column(
        Modifier::empty()
            .fill_max_width()
            .background(p.group)
            .rounded_corners(radius::GROUP)
            .border(1.0, p.separator, RoundedCornerShape::uniform(radius::GROUP))
            .padding_symmetric(space::M, space::XS),
        ColumnSpec::default(),
        move || content(),
    );
}

/// Row of a group: name and explanation on the left, controls on the right.
#[composable]
pub fn GroupRow(title: String, detail: String, trailing: impl Fn() + 'static) {
    LeadingRow(None, title, detail, trailing);
}

/// Row of a group for a program, with its icon on the left.
#[composable]
pub fn ProgramRow(icon: AppIcon, title: String, detail: String, trailing: impl Fn() + 'static) {
    LeadingRow(Some(icon), title, detail, trailing);
}

#[composable]
fn LeadingRow(icon: Option<AppIcon>, title: String, detail: String, trailing: impl Fn() + 'static) {
    let p = palette();
    let trailing = Rc::new(trailing);
    let texts = remember(|| RefCell::new((CachedText::new(), CachedText::new())));
    let (title_text, detail_text) = texts.with(|cell| {
        let mut slot = cell.borrow_mut();
        (slot.0.update_owned(title), slot.1.update_owned(detail))
    });
    let icon = Rc::new(icon);
    Row(
        Modifier::empty()
            .fill_max_width()
            .padding_symmetric(0.0, space::S),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::M))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            if let Some(icon) = icon.as_ref() {
                AppIconView(icon.clone(), 32.0, String::new());
            }
            let (title_text, detail_text) = (title_text.clone(), detail_text.clone());
            Column(
                Modifier::empty().weight(1.0),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(2.0)),
                move || {
                    Text(
                        title_text.clone(),
                        Modifier::empty(),
                        text(p.label, size::BODY),
                    );
                    if !detail_text.text().is_empty() {
                        Text(
                            detail_text.clone(),
                            Modifier::empty(),
                            text(p.label_secondary, size::CAPTION),
                        );
                    }
                },
            );
            let trailing = Rc::clone(&trailing);
            Row(
                Modifier::empty(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || trailing(),
            );
        },
    );
}

/// Column of places or sections at the left edge of a window.
#[composable]
pub fn Sidebar(width: f32, content: impl Fn() + 'static) {
    let p = palette();
    Column(
        Modifier::empty()
            .width(width)
            .fill_max_height()
            .background(p.sidebar)
            .draw_behind(move |scope| {
                let s = scope.size();
                let edge = Rect {
                    x: s.width - 1.0,
                    y: 0.0,
                    width: 1.0,
                    height: s.height,
                };
                scope.draw_rect_at(edge, Brush::solid(p.separator));
            })
            .vertical_scroll(remember(|| ScrollState::new(0.0)).with(|s| *s), false)
            .padding_symmetric(space::S, space::S),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(1.0)),
        move || content(),
    );
}

/// Row of controls below the title bar.
#[composable]
pub fn Toolbar(content: impl Fn() + 'static) {
    Column(Modifier::empty().fill_max_width(), ColumnSpec::default(), {
        let content = Rc::new(content);
        move || {
            let content = Rc::clone(&content);
            Row(
                Modifier::empty()
                    .fill_max_width()
                    .height(metric::TOOLBAR_H)
                    .background(palette().window)
                    .padding_symmetric(space::M, 0.0),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || content(),
            );
            Separator(0.0);
        }
    });
}

/// Short message at the bottom of a window.
#[composable]
pub fn StatusBar(message: String) {
    let msg_slot = remember(|| RefCell::new(CachedText::new()));
    let msg_text = msg_slot.with(|cell| cell.borrow_mut().update_owned(message));
    Separator(0.0);
    Row(
        Modifier::empty()
            .fill_max_width()
            .height(metric::ROW_H)
            .background(palette().window)
            .padding_symmetric(space::M, 0.0),
        RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            LabelAnnotated(
                msg_text.clone(),
                text(palette().label_secondary, size::CAPTION),
                Modifier::empty(),
            )
        },
    );
}

/// Bar above a document or a result, with the actions on it.
#[composable]
pub fn ContentBar(title: String, trailing: impl Fn() + 'static) {
    let trailing = Rc::new(trailing);
    let title_slot = remember(|| RefCell::new(CachedText::new()));
    let title_text = title_slot.with(|cell| cell.borrow_mut().update_owned(title));
    Row(
        Modifier::empty()
            .fill_max_width()
            .padding_symmetric(space::M, space::S),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            LabelAnnotated(
                title_text.clone(),
                strong(palette().label, size::BODY),
                Modifier::empty().weight(1.0),
            );
            trailing();
        },
    );
}

/// Button that keeps its state. The accent color says that it is on.
#[composable]
pub fn ToggleButton(tag: String, label: String, on: bool, on_toggle: impl Fn() + 'static) {
    let p = palette();
    let label_slot = remember(|| RefCell::new(CachedText::new()));
    let label_text = label_slot.with(|cell| cell.borrow_mut().update_owned(label));
    Button(
        tagged(Modifier::empty(), &tag)
            .semantics(move |c| c.toggled = Some(on.into()))
            .height(metric::CONTROL_H)
            .background(if on { p.accent } else { p.control })
            .rounded_corners(radius::CONTROL)
            .padding_symmetric(space::M, 0.0),
        ButtonSpec::default(),
        move || on_toggle(),
        move || {
            let label_text = label_text.clone();
            Row(
                Modifier::empty().fill_max_height(),
                RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    Text(
                        label_text.clone(),
                        Modifier::empty(),
                        text(if on { p.on_accent } else { p.label }, size::BODY),
                    );
                },
            );
        },
    );
}

/// Field for a longer text. It grows with its lines.
#[composable]
pub fn TextArea(
    tag: String,
    value: String,
    placeholder: String,
    cursor: Option<TextEdit>,
    modifier: Modifier,
    on_edit: OnEdit,
) {
    let p = palette();
    let focused = cursor.is_some();
    let edge = if focused { p.accent } else { p.outline };
    let mouse = remember(|| Rc::new(TextMouse::default())).with(Rc::clone);
    let measured = remember(|| Rc::new(Cell::new(Size::default()))).with(Rc::clone);
    let cache = remember(|| Rc::new(RefCell::new(Option::<AreaMouseCache>::None))).with(Rc::clone);
    let texts = remember(|| Rc::new(RefCell::new((String::new(), String::new())))).with(Rc::clone);
    *texts.borrow_mut() = (value, placeholder);
    let click = on_edit.clone();
    Button(
        tagged(modifier, &tag)
            .background(p.field)
            .rounded_corners(radius::ROW)
            .border(
                if focused { 2.0 } else { 1.0 },
                edge,
                RoundedCornerShape::uniform(radius::ROW),
            )
            .padding_symmetric(space::M, 6.0),
        ButtonSpec::default(),
        // The keyboard, or a click beside the text.
        move || click.run(None),
        move || {
            let (is_empty, edit, shown, shared_text, shared_spot, style) = {
                let guard = texts.borrow();
                let val = guard.0.as_str();
                let is_empty = val.is_empty();
                let ink = if is_empty { p.label_tertiary } else { p.label };
                let style = text(ink, size::BODY);
                let mut slot = cache.borrow_mut();
                let rebuild = slot.as_ref().is_none_or(|c| &*c.text != val);
                if rebuild {
                    let text_rc: Rc<str> = Rc::from(val);
                    let spot_text = Rc::clone(&text_rc);
                    let look = style.clone();
                    let measured = Rc::clone(&measured);
                    let spot: SpotFn = Rc::new(move |at| {
                        let line = AnnotatedString::from(&*spot_text);
                        let layout = prepare_text_layout(
                            &line,
                            &look,
                            TextLayoutOptions::default(),
                            Some(measured.get().width),
                        );
                        Spot::in_layout(&spot_text, &layout, at)
                    });
                    *slot = Some(AreaMouseCache {
                        text: text_rc,
                        spot,
                    });
                }
                let cached = slot.as_ref().expect("area mouse cache populated");
                let edit = cursor.map(|edit| edit.within(val));
                let shown = if is_empty {
                    guard.1.clone()
                } else {
                    guard.0.clone()
                };
                (
                    is_empty,
                    edit,
                    shown,
                    Rc::clone(&cached.text),
                    Rc::clone(&cached.spot),
                    style,
                )
            };
            let _ = is_empty;
            let wide = Modifier::empty()
                .fill_max_width()
                .report_size(Rc::clone(&measured))
                .then(mouse.modifier());
            mouse.show_shared(shared_text, cursor, shared_spot, on_edit.clone());
            // One element for each state. A new one would lose the press that gives it the keyboard.
            let selected = edit.map_or(0..0, |edit| edit.selection());
            CursorText(
                shown,
                selected,
                edit.map(|edit| edit.cursor()),
                false,
                wide,
                style,
            );
        },
    );
}

/// Row of a list that opens something: a name, a place and a short text.
#[composable]
pub fn ResultRow(
    tag: String,
    title: String,
    place: String,
    detail: String,
    odd: bool,
    on_click: impl Fn() + 'static,
) {
    let p = palette();
    let texts =
        remember(|| RefCell::new((CachedText::new(), CachedText::new(), CachedText::new())));
    let (title_text, place_text, detail_text) = texts.with(|cell| {
        let mut slot = cell.borrow_mut();
        (
            slot.0.update_owned(title),
            slot.1.update_owned(place),
            slot.2.update_owned(detail),
        )
    });
    Button(
        tagged(Modifier::empty(), &tag)
            .fill_max_width()
            .background(if odd { p.group } else { Color::TRANSPARENT })
            .rounded_corners(radius::CONTROL)
            .padding_symmetric(space::M, space::S),
        ButtonSpec::default(),
        move || on_click(),
        move || {
            let (title_text, place_text, detail_text) =
                (title_text.clone(), place_text.clone(), detail_text.clone());
            Column(
                Modifier::empty().fill_max_width(),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(2.0)),
                move || {
                    LabelAnnotated(
                        title_text.clone(),
                        strong(p.label, size::BODY),
                        Modifier::empty(),
                    );
                    if !detail_text.text().is_empty() {
                        Text(
                            detail_text.clone(),
                            Modifier::empty(),
                            text(p.label, size::CAPTION),
                        );
                    }
                    LabelAnnotated(
                        place_text.clone(),
                        text(p.label_secondary, size::SMALL),
                        Modifier::empty(),
                    );
                },
            );
        },
    );
}

/// Message in the middle of an empty window.
#[composable]
pub fn EmptyState(symbol: Symbol, title: String, detail: String, trailing: impl Fn() + 'static) {
    let p = palette();
    let trailing = Rc::new(trailing);
    let texts = remember(|| RefCell::new((CachedText::new(), CachedText::new())));
    let (title_text, detail_text) = texts.with(|cell| {
        let mut slot = cell.borrow_mut();
        (slot.0.update_owned(title), slot.1.update_owned(detail))
    });
    Column(
        Modifier::empty().fill_max_width().padding(space::XL * 2.0),
        ColumnSpec::default()
            .horizontal_alignment(HorizontalAlignment::CenterHorizontally)
            .vertical_arrangement(LinearArrangement::spaced_by(space::M)),
        move || {
            SymbolView(symbol, 44.0, p.label_tertiary);
            Text(
                title_text.clone(),
                Modifier::empty(),
                strong(p.label, size::HEADING),
            );
            if !detail_text.text().is_empty() {
                Text(
                    detail_text.clone(),
                    Modifier::empty(),
                    text(p.label_secondary, size::BODY),
                );
            }
            trailing();
        },
    );
}

/// Gray name above a block of sidebar rows.
#[composable]
pub fn SidebarHeader(label: String) {
    Text(
        label,
        Modifier::empty().padding_each(space::S, space::S, 0.0, space::XS),
        strong(palette().label_tertiary, size::SMALL),
    );
}

/// Place or section in a sidebar. `tint` fills the square behind the symbol.
#[composable]
pub fn SidebarRow(
    tag: String,
    symbol: Symbol,
    tint: Option<Color>,
    label: String,
    selected: bool,
    on_click: impl Fn() + 'static,
) {
    SidebarLine(
        tag,
        symbol,
        tint,
        label,
        selected,
        6.0,
        Action::new(on_click),
    );
}

/// Button at the end of a sidebar row.
#[derive(Clone, PartialEq)]
pub struct RowButton {
    pub tag: String,
    /// What the button does, like "Eject PHOTOS".
    pub name: String,
    pub symbol: Symbol,
    pub run: Action,
}

const ROW_BUTTON: f32 = 22.0;

/// Sidebar row with a button inside it.
#[composable]
pub fn SidebarRowWithButton(
    tag: String,
    symbol: Symbol,
    label: String,
    selected: bool,
    on_click: Action,
    button: RowButton,
) {
    let whole = Modifier::empty().fill_max_width().height(metric::ROW_H);
    let data = remember(|| {
        Rc::new(RefCell::new((
            String::new(),
            String::new(),
            Option::<RowButton>::None,
        )))
    })
    .with(Rc::clone);
    *data.borrow_mut() = (tag, label, Some(button));
    Box(
        whole,
        BoxSpec::default().content_alignment(Alignment::CENTER_END),
        move || {
            let (tag, label) = {
                let guard = data.borrow();
                (guard.0.clone(), guard.1.clone())
            };
            SidebarLine(
                tag,
                symbol,
                None,
                label,
                selected,
                ROW_BUTTON + 6.0,
                on_click.clone(),
            );
            let data = Rc::clone(&data);
            Box(
                Modifier::empty().padding_each(0.0, 0.0, 4.0, 0.0),
                BoxSpec::default(),
                move || {
                    let button = data.borrow().2.clone();
                    if let Some(button) = button {
                        SmallButton(button, selected);
                    }
                },
            );
        },
    );
}

#[composable]
fn SmallButton(button: RowButton, on_accent: bool) {
    let p = palette();
    let over = cranpose::rememberMutableStateOf(|| false);
    let ink = if on_accent {
        p.on_accent
    } else {
        p.label_secondary
    };
    let RowButton {
        tag,
        name,
        symbol,
        run,
    } = button;
    Button(
        Modifier::empty()
            .test_tag(tag)
            .content_description(name)
            .size_points(ROW_BUTTON, ROW_BUTTON)
            .background(if over.get() {
                p.control_hover
            } else {
                Color::TRANSPARENT
            })
            .rounded_corners(radius::CONTROL)
            .pointer_input((), move |scope| hover(scope, move |on| over.set(on))),
        ButtonSpec::default(),
        move || run.run(),
        move || {
            Box(
                Modifier::empty().fill_max_size(),
                BoxSpec::default().content_alignment(Alignment::CENTER),
                move || SymbolView(symbol, 14.0, ink),
            );
        },
    );
}

// `end` is the free space after the label.
#[composable]
fn SidebarLine(
    tag: String,
    symbol: Symbol,
    tint: Option<Color>,
    label: String,
    selected: bool,
    end: f32,
    on_click: Action,
) {
    let p = palette();
    let ink = if selected { p.on_accent } else { p.label };
    let label_slot = remember(|| RefCell::new(CachedText::new()));
    let label_text = label_slot.with(|cell| cell.borrow_mut().update_owned(label));
    Button(
        tagged(Modifier::empty(), &tag)
            .semantics(move |c| c.selected = Some(selected))
            .fill_max_width()
            .height(metric::ROW_H)
            .background(if selected {
                p.accent
            } else {
                Color::TRANSPARENT
            })
            .rounded_corners(radius::CONTROL)
            .padding_each(6.0, 0.0, end, 0.0),
        ButtonSpec::default(),
        move || on_click.run(),
        move || {
            let label_text = label_text.clone();
            Row(
                Modifier::empty().fill_max_size(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    match tint {
                        Some(fill) => SymbolTile(symbol, fill, 20.0),
                        None => {
                            SymbolView(symbol, 17.0, if selected { p.on_accent } else { p.accent })
                        }
                    }
                    LabelAnnotated(label_text.clone(), text(ink, size::BODY), Modifier::empty());
                },
            );
        },
    );
}

/// White symbol on a small colored tile.
#[composable]
pub fn SymbolTile(symbol: Symbol, fill: Color, side: f32) {
    Box(
        Modifier::empty()
            .size_points(side, side)
            .background(fill)
            .rounded_corners(side * 0.26)
            .draw_behind(move |scope| {
                let inset = side * 0.16;
                symbol.draw(scope, inset, inset, side - 2.0 * inset, Color::WHITE);
            }),
        BoxSpec::default(),
        || {},
    );
}

/// Fill and edge of a menu, popover or notification. The host cuts the corners of its window.
pub fn panel(modifier: Modifier, corner: f32) -> Modifier {
    let p = palette();
    modifier
        .background(p.panel)
        .border(1.0, p.outline, RoundedCornerShape::uniform(corner))
}

/// Horizontal slider from 0 to 1.
///
/// The knob follows the pointer with a local state. `on_set` gets the value when the pointer
/// button goes up, so one drag stores one value.
#[composable]
pub fn Slider(
    tag: String,
    name: String,
    value: f32,
    enabled: bool,
    on_set: impl Fn(f32) + 'static,
) {
    let p = palette();
    let drag = cranpose::rememberMutableStateOf(|| None::<f32>);
    let width = remember(|| Rc::new(core::cell::Cell::new(1.0f32))).with(Rc::clone);
    let measured = Rc::clone(&width);
    let shown = drag.get().unwrap_or(value).clamp(0.0, 1.0);
    let on_set = Rc::new(on_set);
    Box(
        tagged(Modifier::empty(), &tag)
            .content_description(name)
            .fill_max_width()
            .height(metric::CONTROL_H)
            .draw_behind(move |scope| {
                let s = scope.size();
                measured.set(s.width);
                let y = s.height * 0.5;
                let track = Rect {
                    x: 0.0,
                    y: y - 3.0,
                    width: s.width,
                    height: 6.0,
                };
                scope.draw_round_rect_at(
                    track,
                    Brush::solid(p.control_pressed),
                    CornerRadii::uniform(3.0),
                );
                let x = KNOB * 0.5 + shown * (s.width - KNOB);
                let fill = Rect { width: x, ..track };
                let ink = if enabled { p.accent } else { p.gray };
                scope.draw_round_rect_at(fill, Brush::solid(ink), CornerRadii::uniform(3.0));
                let shade = Color::from_rgb_u8(0, 0, 0).with_alpha(0.25);
                scope.draw_circle(
                    Brush::solid(shade),
                    Point::new(x, y + 0.8),
                    KNOB * 0.5 + 0.3,
                );
                scope.draw_circle(Brush::solid(Color::WHITE), Point::new(x, y), KNOB * 0.5);
            })
            .pointer_input(enabled, move |scope| {
                let (width, on_set) = (Rc::clone(&width), Rc::clone(&on_set));
                async move {
                    scope
                        .await_pointer_event_scope(|events| async move {
                            loop {
                                let event = events.await_pointer_event().await;
                                if !enabled {
                                    continue;
                                }
                                let at = ((event.position.x - KNOB * 0.5)
                                    / (width.get() - KNOB).max(1.0))
                                .clamp(0.0, 1.0);
                                match event.kind {
                                    PointerEventKind::Down => drag.set(Some(at)),
                                    PointerEventKind::Move if drag.get_non_reactive().is_some() => {
                                        drag.set(Some(at))
                                    }
                                    PointerEventKind::Up if drag.get_non_reactive().is_some() => {
                                        drag.set(None);
                                        on_set(at);
                                    }
                                    PointerEventKind::Cancel => drag.set(None),
                                    _ => {}
                                }
                            }
                        })
                        .await;
                }
            }),
        BoxSpec::default(),
        || {},
    );
}

const KNOB: f32 = 18.0;

/// Reports when the pointer enters and leaves an element. The state stays inside the element,
/// so a pointer move recomposes nothing else.
pub async fn hover(scope: PointerInputScope, changed: impl Fn(bool) + 'static) {
    scope
        .await_pointer_event_scope(|events| async move {
            loop {
                match events.await_pointer_event().await.kind {
                    PointerEventKind::Enter => changed(true),
                    PointerEventKind::Exit | PointerEventKind::Cancel => changed(false),
                    _ => {}
                }
            }
        })
        .await;
}
