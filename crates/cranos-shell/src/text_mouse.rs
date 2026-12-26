//! Selects a text with the mouse. A press puts the cursor, and a drag selects. A double click takes a word,
//! and a triple click takes a line.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use cranos_runtime::text_edit::TextEdit;
use cranpose::prelude::*;
use cranpose_ui::PointerUptime;
use cranpose_ui::text::PreparedTextLayout;
use cranpose_ui::text_selection::{
    MULTI_TAP_TIMEOUT_MS, SelectionAnchor, SelectionGranularity, tap_selection_granularity,
};

/// Callback for a text field. The field gets the keyboard. A press or a drag of the mouse also brings the
/// new places of its cursor and of its selection.
#[derive(Clone)]
pub struct OnEdit(Rc<dyn Fn(Option<TextEdit>)>);

impl OnEdit {
    pub fn new(run: impl Fn(Option<TextEdit>) + 'static) -> Self {
        Self(Rc::new(run))
    }

    pub fn run(&self, edit: Option<TextEdit>) {
        (self.0)(edit);
    }
}

impl PartialEq for OnEdit {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

/// Place of the pointer in a text.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Spot {
    /// The nearest gap between two characters.
    pub gap: usize,
    /// Start of the character under the pointer.
    pub over: usize,
}

impl Spot {
    /// Finds the place in `text` at a point of its layout.
    pub fn in_layout(text: &str, prepared: &PreparedTextLayout, at: Point) -> Self {
        let gap = prepared.layout.offset_for_position(at.x, at.y).min(text.len());
        let before = text[..gap].char_indices().next_back().map_or(0, |(start, _)| start);
        let over = if at.x < prepared.layout.cursor_rect(gap).x { before } else { gap };
        Self { gap, over }
    }

    /// The same place in a longer text that has `bytes` more before this one.
    pub fn after(self, bytes: usize) -> Self {
        Self { gap: self.gap + bytes, over: self.over + bytes }
    }
}

// Way of the pointer between two clicks that still belong together. A finger needs more, a mouse does not.
const CLICK_SLOP: f32 = 5.0;

/// Presses of the mouse on one text.
#[derive(Default)]
pub struct Presses {
    clicks: u8,
    last: Option<(PointerUptime, Point)>,
    // What the press selected, while the button is down.
    held: Option<SelectionAnchor>,
}

impl Presses {
    /// `from` is the present selection when Shift is down. The press moves its end.
    pub fn press(&mut self, text: &str, spot: Spot, at: Point, when: PointerUptime, from: Option<TextEdit>) -> TextEdit {
        let near = self.last.is_some_and(|(time, place)| {
            when.millis_since(time).is_some_and(|ms| (0..=MULTI_TAP_TIMEOUT_MS).contains(&ms))
                && (at - place).distance() <= CLICK_SLOP
        });
        self.clicks = if near && from.is_none() { self.clicks.saturating_add(1) } else { 1 };
        self.last = Some((when, at));
        let unit = tap_selection_granularity(self.clicks);
        let anchor = match (from, unit) {
            (Some(edit), _) => SelectionAnchor::at(text, edit.within(text).mark(), SelectionGranularity::Caret),
            (None, SelectionGranularity::Word) => word(text, spot),
            (None, _) => SelectionAnchor::at(text, spot.gap, unit),
        };
        self.held = Some(anchor);
        self.drag(text, spot).unwrap_or_default()
    }

    /// The selection from the press to the pointer. It grows by whole words after a double click.
    pub fn drag(&self, text: &str, spot: Spot) -> Option<TextEdit> {
        let anchor = self.held?;
        let place = if anchor.granularity == SelectionGranularity::Word { spot.over } else { spot.gap };
        let range = anchor.dragged_to(text, place);
        Some(TextEdit::selecting(text, range.start..range.end))
    }

    /// Ends the drag. Returns false when no press was on this text.
    pub fn release(&mut self) -> bool {
        self.held.take().is_some()
    }
}

// The word under the pointer. Between words it is a row of one character, for example of spaces.
fn word(text: &str, spot: Spot) -> SelectionAnchor {
    let mut found = SelectionAnchor::at(text, spot.over, SelectionGranularity::Word);
    let under = text[spot.over..].chars().next().filter(|c| *c != '\n');
    if let Some(c) = under.filter(|_| found.start == found.end) {
        found.start = text[..spot.over].trim_end_matches(c).len();
        found.end = text.len() - text[spot.over..].trim_start_matches(c).len();
    }
    found
}

/// Text on the screen as the mouse finds it.
pub struct Shown {
    pub text: String,
    /// Cursor of the field with the keyboard.
    pub edit: Option<TextEdit>,
    /// Place in the text for a point of the element.
    pub spot: Box<dyn Fn(Point) -> Spot>,
    pub on_edit: OnEdit,
}

enum ShownEntry {
    Owned(Shown),
    Shared {
        text: Rc<str>,
        edit: Option<TextEdit>,
        spot: Rc<dyn Fn(Point) -> Spot>,
        on_edit: OnEdit,
    },
}

/// Mouse of one text element. The element remembers it and shows it each new text.
#[derive(Default)]
pub struct TextMouse {
    shown: RefCell<Option<ShownEntry>>,
    presses: RefCell<Presses>,
    // Cursor from the last press, until the cursor moves on.
    pressed: Cell<Option<TextEdit>>,
}

impl TextMouse {
    pub fn show(&self, shown: Shown) {
        self.shown.replace(Some(ShownEntry::Owned(shown)));
    }

    /// Registers shared text and layout hit-testing without cloning the text string or allocating
    /// a boxed closure on steady-state frames.
    pub fn show_shared(
        &self,
        text: Rc<str>,
        edit: Option<TextEdit>,
        spot: Rc<dyn Fn(Point) -> Spot>,
        on_edit: OnEdit,
    ) {
        self.shown.replace(Some(ShownEntry::Shared { text, edit, spot, on_edit }));
    }

    /// Tells if a press put this cursor. The text must not move under the next click. `before` is the
    /// cursor of the last picture.
    pub fn has_put(&self, edit: Option<TextEdit>, before: Option<TextEdit>) -> bool {
        let pressed = self.pressed.get();
        if pressed.is_some() && before == pressed && edit != before {
            self.pressed.set(None);
        }
        pressed.is_some() && edit == pressed
    }

    /// Ends the press of the mouse for an element inside the text that got the click. Returns false for a
    /// click of the keyboard.
    pub fn end_press(&self) -> bool {
        self.presses.borrow_mut().release()
    }

    /// The part of an element that takes the presses.
    pub fn modifier(self: &Rc<Self>) -> Modifier {
        let mouse = Rc::clone(self);
        Modifier::empty().pointer_input((), move |scope| {
            let mouse = Rc::clone(&mouse);
            async move {
                scope
                    .await_pointer_event_scope(|events| async move {
                        loop {
                            let event = events.await_pointer_event().await;
                            if mouse.event(&event) {
                                // Neither a button nor a scrolled page behind the text takes this press.
                                event.consume();
                            }
                        }
                    })
                    .await;
            }
        })
    }

    fn event(&self, event: &PointerEvent) -> bool {
        let new = {
            let (shown, mut presses) = (self.shown.borrow(), self.presses.borrow_mut());
            let Some(entry) = shown.as_ref() else {
                return false;
            };
            let (shown_text, shown_edit, on_edit): (&str, Option<TextEdit>, &OnEdit) = match entry {
                ShownEntry::Owned(s) => (&s.text, s.edit, &s.on_edit),
                ShownEntry::Shared { text, edit, on_edit, .. } => (text, *edit, on_edit),
            };
            let spot = || match entry {
                ShownEntry::Owned(s) => (s.spot)(event.position),
                ShownEntry::Shared { spot, .. } => spot(event.position),
            };
            let edit = match event.kind {
                PointerEventKind::Down => {
                    let shift = event.modifiers.is_some_and(|held| held.shift);
                    let from = shown_edit.filter(|_| shift);
                    let edit = presses.press(shown_text, spot(), event.position, event.uptime(), from);
                    self.pressed.set(Some(edit));
                    Some(edit)
                }
                PointerEventKind::Move => presses.drag(shown_text, spot()),
                PointerEventKind::Up | PointerEventKind::Cancel => return presses.release(),
                _ => None,
            };
            edit.map(|edit| (edit, on_edit.clone()))
        };
        // The callback can show a new text at once.
        let Some((edit, on_edit)) = new else {
            return false;
        };
        on_edit.run(Some(edit));
        true
    }
}

fn floor_char_boundary(text: &str, pos: usize) -> usize {
    let mut idx = pos.min(text.len());
    while idx > 0 && !text.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn min_fitting_start(text: &str, end: usize, fits: &impl Fn(&str) -> bool) -> usize {
    if end == 0 || fits(&text[..end]) {
        return 0;
    }
    let mut lo = 0usize;
    let mut hi = end;
    if text[..end].is_ascii() {
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if fits(&text[mid..end]) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        return lo;
    }
    while lo < hi {
        let mid = floor_char_boundary(text, lo + (hi - lo) / 2);
        if fits(&text[mid..end]) {
            hi = mid;
        } else {
            lo = (mid + text[mid..].chars().next().map_or(1, char::len_utf8)).min(end);
        }
    }
    lo
}

/// First visible byte of a line that is wider than its field. The cursor stays in view, and the text moves
/// only when it must. `fits` tells if a part of the text has room.
pub fn first_visible(text: &str, first: usize, cursor: usize, fits: impl Fn(&str) -> bool) -> usize {
    if text.is_empty() || fits(text) {
        return 0;
    }
    let cursor = floor_char_boundary(text, cursor);
    let most = min_fitting_start(text, text.len(), &fits).min(cursor);
    let least = min_fitting_start(text, cursor, &fits).min(most);
    floor_char_boundary(text, first.clamp(least, most)).max(least)
}

/// Scroll place that shows a part of a page from `top` to `bottom`. The page moves only when it must.
pub fn reveal(now: f32, height: f32, top: f32, bottom: f32) -> f32 {
    if top < now {
        top
    } else if bottom > now + height {
        // The start of a part that is higher than the view comes first.
        (bottom - height).min(top)
    } else {
        now
    }
}

#[cfg(test)]
#[path = "tests/text_mouse_tests.rs"]
mod tests;
