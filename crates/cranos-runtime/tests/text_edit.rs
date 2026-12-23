use cranos_runtime::text_edit::{EditKey::*, *};

const LINE: Rules = Rules { lines: 1, max: 512, secret: false };
const PAGE: Rules = Rules { lines: 5, ..LINE };

/// The text with `|` at the cursor and `[` `]` around the selection.
fn show(text: &str, edit: TextEdit) -> String {
    let selected = edit.selection();
    let mut out = String::new();
    for at in 0..=text.len() {
        if !text.is_char_boundary(at) {
            continue;
        }
        if !selected.is_empty() && at == selected.end {
            out.push_str(if edit.cursor() == at { "|]" } else { "]" });
        } else if !selected.is_empty() && at == selected.start {
            out.push_str(if edit.cursor() == at { "[|" } else { "[" });
        } else if edit.cursor() == at {
            out.push('|');
        }
        out.extend(text[at..].chars().next());
    }
    out
}

struct Field {
    text: String,
    edit: TextEdit,
    rules: Rules,
}

impl Field {
    fn new(text: &str, rules: Rules) -> Self {
        Self { text: text.into(), edit: TextEdit::at_end(text), rules }
    }

    fn press(&mut self, key: EditKey, shift: bool, ctrl: bool) -> Reply {
        self.edit.key(&mut self.text, key, shift, ctrl, self.rules)
    }

    fn keys(&mut self, keys: &[EditKey]) -> String {
        for &key in keys {
            self.press(key, false, false);
        }
        show(&self.text, self.edit)
    }

    fn shift(&mut self, keys: &[EditKey]) -> String {
        for &key in keys {
            self.press(key, true, false);
        }
        show(&self.text, self.edit)
    }

    fn ctrl(&mut self, letter: char) -> Reply {
        self.press(Char(letter), false, true)
    }
}

#[test]
fn the_cursor_moves_in_the_text_and_not_the_page() {
    let mut field = Field::new("", LINE);
    assert_eq!(field.keys(&[Char('а'), Char('b'), Char('ß')]), "аbß|");
    assert_eq!(field.keys(&[Home, Char('x')]), "x|аbß");
    assert_eq!(field.keys(&[Right, Backspace]), "x|bß");
    assert_eq!(field.keys(&[End, Left, Delete]), "xb|");
    assert_eq!(field.keys(&[Right, Right]), "xb|");
    // A key at the end of its way still belongs to the field.
    assert_eq!(field.press(End, false, false), Reply::Used);
    assert_eq!(field.press(Delete, false, false), Reply::Used);
    assert_eq!(field.keys(&[Home, Left, Backspace]), "|xb");
    // One line has nothing above and below. The owner decides about Return.
    for key in [Up, Down, Enter] {
        assert_eq!(field.press(key, false, false), Reply::Ignored);
    }
}

#[test]
fn shift_selects_and_the_next_letter_replaces_the_selection() {
    let mut field = Field::new("one two", LINE);
    assert_eq!(field.shift(&[Left, Left, Left]), "one [|two]");
    assert_eq!(field.shift(&[Right]), "one t[|wo]");
    assert_eq!(field.keys(&[Left]), "one t|wo");
    assert_eq!(field.shift(&[End]), "one t[wo|]");
    assert_eq!(field.keys(&[Right]), "one two|");
    assert_eq!(field.shift(&[Home]), "[|one two]");
    assert_eq!(field.keys(&[Char('3')]), "3|");
    field = Field::new("one two", LINE);
    assert_eq!(field.ctrl('A'), Reply::Used);
    assert_eq!(show(&field.text, field.edit), "[one two|]");
    assert_eq!(field.keys(&[Backspace]), "|");
}

#[test]
fn the_clipboard_gets_and_gives_the_selected_text() {
    let mut field = Field::new("one two", LINE);
    // Ctrl+C without a selection can stop a program or an answer.
    assert_eq!(field.ctrl('c'), Reply::Ignored);
    assert_eq!(field.ctrl('x'), Reply::Used);
    field.shift(&[Left, Left, Left]);
    assert_eq!(field.ctrl('c'), Reply::Copy("two".into()));
    assert_eq!(field.ctrl('x'), Reply::Cut("two".into()));
    assert_eq!(field.text, "one ");
    assert_eq!(field.ctrl('v'), Reply::Paste);
    field.ctrl('a');
    assert_eq!(field.edit.paste(&mut field.text, "a\tb\r\nc\u{7}\n", LINE), Reply::Changed);
    assert_eq!(show(&field.text, field.edit), "a b c|");
    assert_eq!(field.edit.paste(&mut field.text, "\n", LINE), Reply::Used);
    // Other shortcuts belong to the window.
    assert_eq!(field.ctrl('l'), Reply::Ignored);
    // Nobody can copy a password, and the shortcut does nothing else.
    let mut password = Field::new("secret", Rules { secret: true, ..LINE });
    password.ctrl('a');
    assert_eq!(password.ctrl('c'), Reply::Used);
    assert_eq!(password.ctrl('x'), Reply::Used);
    assert_eq!(password.text, "secret");
}

#[test]
fn a_full_field_takes_the_part_that_has_room() {
    let mut field = Field::new("abcd", Rules { max: 6, ..LINE });
    assert_eq!(field.edit.paste(&mut field.text, "яя", field.rules), Reply::Full);
    assert_eq!(field.text, "abcdя");
    assert_eq!(field.press(Char('x'), false, false), Reply::Full);
    // The selected text makes room.
    field.shift(&[Home]);
    assert_eq!(field.edit.paste(&mut field.text, "1234567", field.rules), Reply::Full);
    assert_eq!(show(&field.text, field.edit), "123456|");
    // An editor has a largest number of lines too.
    let mut page = Field::new("1\n2", Rules { lines: 3, ..PAGE });
    assert_eq!(page.edit.paste(&mut page.text, "\n3\n4", page.rules), Reply::Full);
    assert_eq!(show(&page.text, page.edit), "1\n2\n3|");
    assert_eq!(page.press(Enter, false, false), Reply::Full);
    page.shift(&[Up]);
    assert_eq!(page.press(Enter, false, false), Reply::Changed);
    assert_eq!(show(&page.text, page.edit), "1\n2\n|");
}

#[test]
fn an_editor_has_lines() {
    let mut page = Field::new("first\nab\nthird", PAGE);
    assert_eq!(page.keys(&[Up]), "first\nab|\nthird");
    // The cursor goes back to its column after the short line.
    assert_eq!(page.keys(&[Up]), "first|\nab\nthird");
    assert_eq!(page.keys(&[Left, Down, Down]), "first\nab\nthir|d");
    assert_eq!(page.keys(&[Home, Backspace]), "first\nab|third");
    assert_eq!(page.keys(&[Enter, End, Down]), "first\nab\nthird|");
    assert_eq!(page.shift(&[Up, Home]), "first\n[|ab\nthird]");
    assert_eq!(page.ctrl('x'), Reply::Cut("ab\nthird".into()));
    assert_eq!(page.edit.paste(&mut page.text, "x\r\ny", PAGE), Reply::Changed);
    assert_eq!(show(&page.text, page.edit), "first\nx\ny|");
    page.press(Home, false, true);
    assert_eq!(show(&page.text, page.edit), "|first\nx\ny");
    assert_eq!(page.keys(&[Up, End, Up]), "|first\nx\ny");
    page.press(End, false, true);
    assert_eq!(show(&page.text, page.edit), "first\nx\ny|");
}

#[test]
fn a_text_that_changed_elsewhere_keeps_the_cursor_inside() {
    let mut field = Field::new("a long text", LINE);
    field.shift(&[Home]);
    field.text = "я".into();
    assert_eq!(show(&field.text, field.edit.within(&field.text)), "я|");
    // A longer text from a list, too.
    field = Field::new("a", LINE);
    field.text = "a longer one".into();
    assert_eq!(show(&field.text, field.edit.within(&field.text)), "a longer one|");
    assert_eq!(field.keys(&[Char('!')]), "a longer one!|");
    assert_eq!(TextEdit::at("яя", 3).cursor(), 2);
    field.text.clear();
    assert_eq!(field.press(Backspace, false, false), Reply::Used);
}

#[test]
fn a_password_shows_dots_with_the_same_cursor() {
    let mut field = Field::new("päss", Rules { secret: true, ..LINE });
    field.keys(&[Left]);
    field.shift(&[Left, Left]);
    let (dots, edit) = field.edit.hidden(&field.text);
    assert_eq!(show(&dots, edit), "\u{2022}[|\u{2022}\u{2022}]\u{2022}");
}
