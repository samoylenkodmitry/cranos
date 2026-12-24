//! Text of an editor. Each line has a number and its own color.

use std::cell::{Cell, RefCell};
use std::ops::Range;
use std::rc::Rc;

use cranos_runtime::text_edit::TextEdit;
use cranpose::prelude::*;
use cranpose_ui::text::{AnnotatedString, TextLayoutOptions, prepare_text_layout};

use crate::controls::CursorText;
use crate::text_mouse::{OnEdit, Shown, Spot, TextMouse, reveal};
use crate::theme::{code, palette, size, space};

const NUMBER_W: f32 = 34.0;
const LINE_PAD: f32 = 2.0;
/// Height of a line that no layout measured yet.
const LINE_H: f32 = 20.0;

/// Sizes of the lines after the last layout.
type Sizes = Rc<RefCell<Vec<Rc<Cell<Size>>>>>;

/// Number, top and height of the first line that `wanted` takes, or of the last line.
fn find_line(sizes: &Sizes, wanted: impl Fn(usize, f32) -> bool) -> (usize, f32, f32) {
    let sizes = sizes.borrow();
    let mut place = (0, 0.0, LINE_H);
    let mut bottom = 0.0;
    for (index, size) in sizes.iter().enumerate() {
        let height = Some(size.get().height).filter(|&height| height > 0.0).unwrap_or(LINE_H);
        place = (index, bottom, height);
        bottom += height;
        if wanted(index, bottom) {
            break;
        }
    }
    place
}

/// Bytes of each line without its line end.
fn line_ranges(source: &str) -> Vec<Range<usize>> {
    let mut start = 0;
    source
        .split('\n')
        .map(|line| {
            let range = start..start + line.len();
            start = range.end + 1;
            range
        })
        .collect()
}

/// The scrolled text. `edit` comes with the keyboard, and the page then follows the cursor. `ink` gives the
/// color of a line. `tag` and the number of a line name the line.
#[composable(no_skip)]
#[allow(clippy::too_many_arguments)]
pub fn TextPage(
    tag: String,
    source: String,
    edit: Option<TextEdit>,
    caret: bool,
    ink: Rc<dyn Fn(&str) -> Color>,
    scroll: ScrollState,
    modifier: Modifier,
    on_edit: OnEdit,
) {
    let mouse = remember(|| Rc::new(TextMouse::default())).with(Rc::clone);
    let sizes = remember(Sizes::default).with(Rc::clone);
    let seen = remember(|| Rc::new(Cell::new(Seen::default()))).with(Rc::clone);
    BoxWithConstraints(modifier.background(palette().content), move |place| {
        let edit = edit.map(|edit| edit.within(&source));
        let lines = Rc::new(line_ranges(&source));
        sizes.borrow_mut().resize_with(lines.len(), Rc::default);
        if mouse.has_put(edit, seen.get().edit) {
            seen.set(Seen { edit, tries: 0 });
        } else {
            follow(&lines, &sizes, scroll, place.max_height().0, &seen, edit);
        }
        let room = place.max_width().0 - 2.0 * space::M - NUMBER_W;
        let (text, found, measured) = (source.clone(), Rc::clone(&lines), Rc::clone(&sizes));
        mouse.show(Shown {
            text: source.clone(),
            edit,
            spot: Box::new(move |at| {
                let (index, top, _) = find_line(&measured, |_, bottom| at.y < bottom);
                let line = &text[found[index].clone()];
                let at = Point { x: at.x - space::M - NUMBER_W, y: at.y - top - LINE_PAD };
                let style = code(Color::WHITE, size::BODY);
                let layout = prepare_text_layout(&AnnotatedString::from(line), &style, TextLayoutOptions::default(), Some(room));
                Spot::in_layout(line, &layout, at).after(found[index].start)
            }),
            on_edit: on_edit.clone(),
        });
        let (source, mouse, sizes) = (source.clone(), Rc::clone(&mouse), Rc::clone(&sizes));
        let (tag, ink, on_edit) = (tag.clone(), Rc::clone(&ink), on_edit.clone());
        Column(
            Modifier::empty().fill_max_size().vertical_scroll(scroll, false).padding_symmetric(0.0, space::S),
            ColumnSpec::default(),
            move || {
                let (source, lines, sizes) = (source.clone(), Rc::clone(&lines), Rc::clone(&sizes));
                let (tag, ink, on_edit, taken) = (tag.clone(), Rc::clone(&ink), on_edit.clone(), Rc::clone(&mouse));
                Column(Modifier::empty().fill_max_width().then(mouse.modifier()), ColumnSpec::default(), move || {
                    for (index, range) in lines.iter().enumerate() {
                        let line = &source[range.clone()];
                        let (mouse, on_edit, size) = (Rc::clone(&taken), on_edit.clone(), Rc::clone(&sizes.borrow()[index]));
                        let end = TextEdit::at(&source, range.end);
                        CodeLine(format!("{tag}:{}", index + 1), index, range.start, line.into(), edit, caret, ink(line), size, move || {
                            // The keyboard pressed this line. The mouse put the cursor already.
                            if !mouse.end_press() {
                                on_edit.run(Some(end));
                            }
                        });
                    }
                });
            },
        );
    });
}

/// The cursor that the page showed last, and the frames that tried to show the present one.
#[derive(Clone, Copy, Default)]
struct Seen {
    edit: Option<TextEdit>,
    tries: u8,
}

/// Scrolls to the cursor after it moved. The page stays where the person scrolled it until the next move.
fn follow(
    lines: &[Range<usize>],
    sizes: &Sizes,
    scroll: ScrollState,
    height: f32,
    seen: &Cell<Seen>,
    edit: Option<TextEdit>,
) {
    let Seen { edit: before, tries } = seen.replace(Seen { edit, tries: 0 });
    let (Some(edit), Some(_)) = (edit.filter(|_| before != edit), before) else {
        return;
    };
    let line = lines.iter().position(|line| edit.cursor() <= line.end).unwrap_or(0);
    let (_, top, line_height) = find_line(sizes, |index, _| index == line);
    // The padding of the page belongs to the first line and to the last one.
    let bottom = top + line_height + 2.0 * space::S;
    let now = scroll.value_non_reactive();
    let target = reveal(now, height, top, bottom);
    if target != now {
        scroll.scroll_to(target);
    }
    // A new line at the end makes the page longer in the next layout. The next frame then scrolls again.
    if (scroll.value_non_reactive() - target).abs() >= 1.0 && tries < 2 {
        seen.set(Seen { edit: before, tries: tries + 1 });
    }
}

/// One line: its number, its first byte in the text and its characters.
#[composable]
#[allow(clippy::too_many_arguments)]
fn CodeLine(
    tag: String,
    index: usize,
    start: usize,
    line: String,
    edit: Option<TextEdit>,
    caret: bool,
    ink: Color,
    measured: Rc<Cell<Size>>,
    on_key: impl Fn() + 'static,
) {
    let p = palette();
    let end = start + line.len();
    let cursor = edit.map(|edit| edit.cursor()).filter(|at| (start..=end).contains(at));
    let here = cursor.is_some();
    let selected = edit.map_or(0..0, |edit| edit.selection());
    let selected = selected.start.clamp(start, end) - start..selected.end.clamp(start, end) - start;
    let cursor = cursor.filter(|_| caret).map(|at| at - start);
    let shown = if line.is_empty() { String::from(" ") } else { line };
    Button(
        Modifier::empty()
            .fill_max_width()
            .report_size(measured)
            .test_tag(tag)
            .background(if here { p.group } else { Color::TRANSPARENT })
            .padding_symmetric(space::M, LINE_PAD),
        ButtonSpec::default(),
        on_key,
        move || {
            let (shown, selected) = (shown.clone(), selected.clone());
            Row(Modifier::empty().fill_max_width(), RowSpec::default(), move || {
                let number = if here { p.label } else { p.label_tertiary };
                Text(format!("{}", index + 1), Modifier::empty().width(NUMBER_W), code(number, size::CAPTION));
                CursorText(shown.clone(), selected.clone(), cursor, false, Modifier::empty(), code(ink, size::BODY));
            });
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_byte_belongs_to_one_line() {
        assert_eq!(line_ranges(""), [0..0]);
        assert_eq!(line_ranges("a\n\nжb\n"), [0..1, 2..2, 3..6, 7..7]);
    }

    #[test]
    fn the_place_of_a_line_follows_the_measured_ones() {
        let sizes = Sizes::default();
        for height in [30.0, 0.0, 10.0] {
            sizes.borrow_mut().push(Rc::new(Cell::new(Size { width: 1.0, height })));
        }
        assert_eq!(find_line(&sizes, |index, _| index == 0), (0, 0.0, 30.0));
        assert_eq!(find_line(&sizes, |index, _| index == 2), (2, 30.0 + LINE_H, 10.0));
        assert_eq!(find_line(&sizes, |_, bottom| 31.0 < bottom), (1, 30.0, LINE_H));
        assert_eq!(find_line(&sizes, |_, bottom| 900.0 < bottom).0, 2);
        assert_eq!(find_line(&Sizes::default(), |_, _| true), (0, 0.0, LINE_H));
    }
}
