//! The mouse on the text fields. The test draws them without a kernel.

use std::cell::RefCell;
use std::rc::Rc;

use cranos_runtime::text_edit::{EditKey, History, Rules, TextEdit};
use cranos_shell::FONTS;
use cranos_shell::controls::{Action, ButtonKind, PushButton, TextArea, TextField};
use cranos_shell::files::{Browser, BrowserView, Item, OnRow, Press};
use cranos_shell::icons::FileKind;
use cranos_shell::shell::text_width;
use cranos_shell::text_mouse::OnEdit;
use cranos_shell::text_page::TextPage;
use cranos_shell::theme::size;
use cranpose::prelude::*;
use cranpose_app_shell::placed_semantics::placed_semantics_from_shell;
use cranpose_app_shell::{AppShell, default_root_key};
use cranpose_render_common::text_fonts::TextFonts;
use cranpose_render_pixels::PixelsRenderer;
use cranpose_ui::{Key, KeyEvent, Modifiers};

const PAGE: Rules = Rules { lines: 100, max: 4000, secret: false };

/// The state of a program with one text. The callback of the field changes it.
#[derive(Default)]
struct Model {
    text: String,
    edit: Option<TextEdit>,
    history: History,
    /// Calls of the callback without a place in the text.
    focused: usize,
    /// Presses of the elements around the text.
    others: usize,
    changes: Option<MutableState<u32>>,
    scroll: Option<ScrollState>,
    /// Width of the text from the start of its line to each character. All characters have one byte.
    widths: Vec<f32>,
}

thread_local! {
    static MODEL: RefCell<Model> = RefCell::default();
}

fn model<T>(run: impl FnOnce(&mut Model) -> T) -> T {
    MODEL.with(|model| run(&mut model.borrow_mut()))
}

fn changed() {
    let changes = model(|m| m.changes).expect("the first frame");
    changes.set(changes.get_non_reactive() + 1);
}

/// Reads the state and hands it to a field.
#[composable(no_skip)]
fn Scene(field: fn(String, Option<TextEdit>, OnEdit)) {
    let changes = rememberMutableStateOf(|| 0);
    changes.get();
    let (text, edit) = model(|m| {
        m.changes = Some(changes);
        let ends = m.text.char_indices().map(|(at, _)| at).chain([m.text.len()]);
        let line = |end: usize| &m.text[m.text[..end].rfind('\n').map_or(0, |at| at + 1)..end];
        // The measure leaves out the spaces at the end of a text.
        let width = |text: &str| text_width(&format!("{text}."), size::BODY) - text_width(".", size::BODY);
        m.widths = ends.map(|end| width(line(end))).collect();
        (m.text.clone(), m.edit)
    });
    let on_edit = OnEdit::new(|edit| {
        model(|m| {
            m.focused += usize::from(edit.is_none());
            m.edit = edit.or(m.edit).or(Some(TextEdit::default()));
        });
        changed();
    });
    field(text, edit, on_edit);
}

struct Screen {
    shell: AppShell<PixelsRenderer>,
    nanos: u64,
}

impl Screen {
    fn new(text: &str, content: fn()) -> Self {
        model(|m| *m = Model { text: text.into(), ..Model::default() });
        let renderer = PixelsRenderer::with_text_fonts(TextFonts::from_fonts_or_default(&FONTS));
        let mut shell =
            AppShell::new_with_size_and_density(renderer, default_root_key(), content, (600, 400), (600.0, 400.0), 1.0);
        shell.set_semantics_enabled(true);
        let mut screen = Self { shell, nanos: 0 };
        screen.frames();
        screen
    }

    fn frames(&mut self) {
        for _ in 0..4 {
            self.nanos += 16_000_000;
            self.shell.update_at_frame_time_nanos(self.nanos);
        }
    }

    fn place(&mut self, tag: &str) -> Rect {
        let tree = placed_semantics_from_shell(&mut self.shell).expect("a frame");
        tree.find_by_tag(tag).unwrap_or_else(|| panic!("no {tag}")).layout_bounds
    }

    /// Presses at the first point, goes through the others and releases at the last one.
    fn drag(&mut self, points: &[(f32, f32)]) {
        for (index, &(x, y)) in points.iter().enumerate() {
            self.shell.primary().set_cursor(x, y);
            if index == 0 {
                self.shell.primary().pointer_pressed();
            }
            self.frames();
        }
        self.shell.primary().pointer_released();
        self.frames();
    }

    fn click(&mut self, x: f32, y: f32) {
        self.drag(&[(x, y)]);
    }

    /// The next click is the first one of a row.
    fn pause(&mut self) {
        self.nanos += 1_000_000_000;
        self.frames();
    }

    fn shift(&mut self, shift: bool) {
        self.shell.set_modifiers(Modifiers { shift, ..Modifiers::default() });
    }

    /// A key for the element with the focus ring.
    fn ring(&mut self, key: Key) {
        self.shell.on_key_event(&KeyEvent::key_down(key, ""));
        self.shell.on_key_event(&KeyEvent::key_up(key));
        self.frames();
    }

    fn press(&mut self, key: EditKey) {
        model(|m| {
            let edit = m.edit.get_or_insert_default();
            m.history.key(edit, &mut m.text, key, false, false, PAGE);
        });
        changed();
        self.frames();
    }
}

fn selected() -> String {
    model(|m| m.text[m.edit.expect("the keyboard").selection()].into())
}

fn cursor() -> usize {
    model(|m| m.edit.expect("the keyboard").cursor())
}

fn line() {
    Scene(|text, edit, on_edit| {
        TextField("field".into(), None, text, "Search".into(), edit, Modifier::empty().width(200.0), on_edit);
    });
}

#[test]
fn a_field_takes_clicks_and_a_drag() {
    let mut screen = Screen::new("one two three", line);
    let field = screen.place("field");
    let y = field.y + field.height * 0.5;
    // The text begins after the padding of the field. The cursor of an unfocused field has no place.
    let left = field.x + 8.0;
    let at = |byte: usize| left + model(|m| m.widths[byte]);
    screen.click(at(5) + 1.0, y);
    assert_eq!((cursor(), selected()), (5, String::new()));
    screen.click(at(5) + 1.0, y);
    assert_eq!(selected(), "two");
    screen.click(at(5) + 1.0, y);
    assert_eq!(selected(), "one two three");
    screen.pause();
    screen.drag(&[(at(8) + 1.0, y), (at(10), y + 40.0), (at(3) + 1.0, y)]);
    assert_eq!((cursor(), selected()), (3, " two ".into()));
    screen.shift(true);
    screen.click(at(13) + 30.0, y);
    assert_eq!((cursor(), selected()), (13, "three".into()));
    screen.shift(false);
    // No press went to the button behind the text.
    assert_eq!(model(|m| m.focused), 0);
    // The edge of the field gives only the keyboard.
    screen.click(field.x + 2.0, y);
    assert_eq!((cursor(), model(|m| m.focused)), (13, 1));
}

#[test]
fn a_long_line_stays_in_its_place_under_the_pointer() {
    let mut screen = Screen::new("one two three four five six seven eight nine ten", line);
    let field = screen.place("field");
    let (left, y) = (field.x + 8.0, field.y + field.height * 0.5);
    screen.click(left + 60.0, y);
    screen.press(EditKey::End);
    let end = cursor();
    assert_eq!(end, model(|m| m.text.len()));
    // The end of the text is visible now, and a click in the middle does not move the text.
    let widths = model(|m| m.widths.clone());
    let shift = |byte: usize| widths[end] - widths[byte];
    screen.click(left + 90.0, y);
    let first = cursor();
    screen.click(left + 150.0, y);
    let moved = shift(first) - shift(cursor());
    assert!((moved - 60.0).abs() < 8.0, "{moved}");
    screen.click(left + 90.0, y);
    assert_eq!(cursor(), first);
}

#[test]
fn a_message_takes_a_drag_over_two_lines() {
    let mut screen = Screen::new("one two\nthree four", || {
        Scene(|text, edit, on_edit| {
            TextArea("area".into(), text, "Message".into(), edit, Modifier::empty().width(300.0), on_edit);
        });
    });
    let area = screen.place("area");
    let left = area.x + 12.0;
    let (first, second) = (area.y + 14.0, area.y + area.height - 14.0);
    let width = |text: &str| model(|m| m.widths[m.text.find(text).expect("a part") + text.len()]);
    screen.drag(&[(left + width("one ") + 1.0, first), (left + width("three") + 1.0, second)]);
    assert_eq!(selected(), "two\nthree");
    screen.click(left + width("three") + 12.0, second);
    screen.click(left + width("three") + 12.0, second);
    assert_eq!(selected(), "four");
}

fn other() {
    model(|m| m.others += 1);
}

#[test]
fn a_release_over_a_button_does_not_press_it() {
    let mut screen = Screen::new("one two", || {
        Row(Modifier::empty(), RowSpec::default(), || {
            line();
            PushButton("button".into(), "Search".into(), ButtonKind::Normal, true, other);
        });
    });
    let (field, button) = (screen.place("field"), screen.place("button"));
    let y = field.y + field.height * 0.5;
    let over = button.x + button.width * 0.5;
    screen.drag(&[(field.x + 9.0, y), (field.x + 60.0, y), (over, y)]);
    assert_eq!((selected(), model(|m| m.others)), ("one two".into(), 0));
    // The pointer goes back without a press and selects nothing.
    screen.pause();
    let edit = model(|m| m.edit);
    screen.shell.primary().set_cursor(field.x + 20.0, y);
    screen.frames();
    assert_eq!(model(|m| m.edit), edit);
    screen.click(over, y);
    assert_eq!(model(|m| m.others), 1);
}

#[test]
fn the_name_of_a_file_takes_the_mouse_and_not_its_row() {
    let mut screen = Screen::new("letter one.txt", || {
        Box(Modifier::empty().size_points(600.0, 300.0), BoxSpec::default(), || {
            Scene(|text, edit, on_edit| {
                let name = String::from("letter one.txt");
                let item = |name: String, edit| Item { name, kind: FileKind::Text, kind_name: "Text", bytes: Some(5), selected: false, edit };
                let nothing = || Action::new(|| {});
                BrowserView(Browser {
                    places: Vec::new(),
                    title: "home".into(),
                    back: None,
                    forward: None,
                    up: None,
                    query: String::new(),
                    cursor: None,
                    edit_query: OnEdit::new(|_| {}),
                    more: nothing(),
                    items: vec![item(name, Some((text, edit, on_edit))), item("other.txt".into(), None)].into(),
                    on_row: OnRow::new(|_, press| {
                        if !matches!(press, Press::Menu) {
                            other();
                        }
                    }),
                    on_space: nothing(),
                    notice: None,
                    preview: None,
                    reading: false,
                    stop_reading: nothing(),
                    search: None,
                    stop_search: nothing(),
                    path: Vec::new(),
                    status: String::new(),
                }, 600.0, rememberLazyListState(), remember(|| ScrollState::new(0.0)).with(|scroll| *scroll));
            });
        });
    });
    let (name, row) = (screen.place("files:name"), screen.place("files:item:other.txt"));
    let y = name.y + name.height * 0.5;
    let left = name.x + 4.0;
    screen.click(left + 60.0, y);
    screen.click(left + 60.0, y);
    assert_eq!(selected(), "one");
    screen.pause();
    screen.drag(&[(left + 60.0, y), (left - 30.0, y + 24.0)]);
    let start = selected();
    assert!(start.starts_with("letter ") && cursor() == 0, "{start}");
    assert_eq!(model(|m| (m.others, m.focused)), (0, 0));
    screen.click(row.x + 60.0, row.y + row.height * 0.5);
    assert_eq!(model(|m| m.others), 1);
}

fn page() {
    Scene(|text, edit, on_edit| {
        let scroll = remember(|| ScrollState::new(0.0)).with(|state| *state);
        model(|m| m.scroll = Some(scroll));
        let ink = Rc::new(|_: &str| Color::WHITE);
        TextPage("line".into(), text, edit, true, ink, scroll, Modifier::empty().size_points(300.0, 200.0), on_edit);
    });
}

#[test]
fn an_editor_takes_a_drag_over_lines() {
    let mut screen = Screen::new("first line\n\nthird\na line that is longer than the page, so it has two rows or more", page);
    let line = |screen: &mut Screen, number: usize| {
        let place = screen.place(&format!("line:{number}"));
        (place.x + 12.0 + 34.0, place.y + 8.0)
    };
    let ((left, one), (_, two), (_, three), (_, four)) =
        (line(&mut screen, 1), line(&mut screen, 2), line(&mut screen, 3), line(&mut screen, 4));
    screen.click(left + 280.0 - 46.0, one);
    assert_eq!(cursor(), 10);
    screen.click(left + 1.0, three);
    screen.click(left + 1.0, three);
    assert_eq!(selected(), "third");
    screen.drag(&[(left - 20.0, one), (left + 90.0, two)]);
    assert_eq!(selected(), "first line\n");
    // The keyboard presses a line after the mouse did. Then the cursor goes to the end of the line.
    screen.click(left + 1.0, one);
    screen.shell.primary().set_cursor(left + 40.0, three);
    screen.frames();
    assert_eq!(cursor(), 0);
    screen.ring(Key::Tab);
    screen.ring(Key::Enter);
    assert_eq!((cursor(), model(|m| m.focused)), (10, 0));
    // The second row of the last line.
    screen.click(left + 1.0, four + 18.0);
    let row = cursor() - "first line\n\nthird\n".len();
    assert!((20..40).contains(&row), "{row}");
    assert_eq!(model(|m| m.focused), 0);
}

#[test]
fn an_editor_shows_its_cursor() {
    let text: Vec<String> = (1..=40).map(|number| format!("line {number}")).collect();
    let mut screen = Screen::new(&text.join("\n"), page);
    let scrolled = || model(|m| m.scroll).expect("a page").value_non_reactive();
    let visible = |screen: &mut Screen, number: usize| {
        let place = screen.place(&format!("line:{number}"));
        assert!(place.y >= 0.0 && place.y + place.height <= 200.0, "line {number}: {place:?}");
    };
    let first = screen.place("line:1");
    screen.click(first.x + 60.0, first.y + 8.0);
    assert_eq!(scrolled(), 0.0);
    for _ in 0..20 {
        screen.press(EditKey::Down);
    }
    visible(&mut screen, 21);
    // A move inside the visible part does not scroll.
    let place = scrolled();
    screen.press(EditKey::Up);
    assert_eq!(scrolled(), place);
    for _ in 0..19 {
        screen.press(EditKey::Up);
    }
    visible(&mut screen, 1);
    for _ in 0..39 {
        screen.press(EditKey::Down);
    }
    visible(&mut screen, 40);
    for number in 41..=44 {
        screen.press(EditKey::End);
        screen.press(EditKey::Enter);
        visible(&mut screen, number);
    }
    // The wheel moves the page away from the cursor, and the page stays there.
    model(|m| m.scroll).expect("a page").scroll_to(0.0);
    screen.frames();
    changed();
    screen.frames();
    assert_eq!(scrolled(), 0.0);
    screen.press(EditKey::Char('x'));
    visible(&mut screen, 44);
    // A click on a line at the edge keeps the page, so the second click finds the same word.
    model(|m| m.scroll).expect("a page").scroll_to(5.0);
    screen.frames();
    let edge = (1..40).map(|number| screen.place(&format!("line:{number}"))).find(|line| line.y + line.height > 200.0);
    let edge = edge.expect("a line at the edge");
    screen.click(first.x + 60.0, edge.y + 2.0);
    screen.click(first.x + 60.0, edge.y + 2.0);
    assert_eq!((scrolled(), selected()), (5.0, "line".into()));
    screen.press(EditKey::End);
    assert!(scrolled() > 5.0);
    // A drag to a place below the page moves the page with each move.
    model(|m| m.scroll).expect("a page").scroll_to(0.0);
    screen.frames();
    screen.pause();
    screen.drag(&[(first.x + 60.0, first.y + 8.0), (first.x + 60.0, 230.0), (first.x + 61.0, 230.0), (first.x + 60.0, 230.0)]);
    let lines = selected().lines().count();
    assert!(lines > 10 && scrolled() > 24.0, "{lines} {}", scrolled());
}
