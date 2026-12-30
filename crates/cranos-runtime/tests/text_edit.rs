use cranos_runtime::text_edit::{EditKey::*, *};

const LINE: Rules = Rules {
    lines: 1,
    max: 512,
    secret: false,
};
const PAGE: Rules = Rules { lines: 5, ..LINE };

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
        Self {
            text: text.into(),
            edit: TextEdit::at_end(text),
            rules,
        }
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
    assert_eq!(
        field.edit.paste(&mut field.text, "a\tb\r\nc\u{7}\n", LINE),
        Reply::Changed
    );
    assert_eq!(show(&field.text, field.edit), "a b c|");
    assert_eq!(field.edit.paste(&mut field.text, "\n", LINE), Reply::Used);
    // Other shortcuts belong to the window.
    assert_eq!(field.ctrl('l'), Reply::Ignored);
    // Nobody can copy a password, and the shortcut does nothing else.
    let mut password = Field::new(
        "secret",
        Rules {
            secret: true,
            ..LINE
        },
    );
    password.ctrl('a');
    assert_eq!(password.ctrl('c'), Reply::Used);
    assert_eq!(password.ctrl('x'), Reply::Used);
    assert_eq!(password.text, "secret");
}

#[test]
fn a_full_field_takes_the_part_that_has_room() {
    let mut field = Field::new("abcd", Rules { max: 6, ..LINE });
    assert_eq!(
        field.edit.paste(&mut field.text, "яя", field.rules),
        Reply::Full
    );
    assert_eq!(field.text, "abcdя");
    assert_eq!(field.press(Char('x'), false, false), Reply::Full);
    // The selected text makes room.
    field.shift(&[Home]);
    assert_eq!(
        field.edit.paste(&mut field.text, "1234567", field.rules),
        Reply::Full
    );
    assert_eq!(show(&field.text, field.edit), "123456|");
    // An editor has a largest number of lines too.
    let mut page = Field::new("1\n2", Rules { lines: 3, ..PAGE });
    assert_eq!(
        page.edit.paste(&mut page.text, "\n3\n4", page.rules),
        Reply::Full
    );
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
    assert_eq!(
        page.edit.paste(&mut page.text, "x\r\ny", PAGE),
        Reply::Changed
    );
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
    assert_eq!(
        show(&field.text, field.edit.within(&field.text)),
        "a longer one|"
    );
    assert_eq!(field.keys(&[Char('!')]), "a longer one!|");
    assert_eq!(TextEdit::at("яя", 3).cursor(), 2);
    field.text.clear();
    assert_eq!(field.press(Backspace, false, false), Reply::Used);
}

#[test]
fn a_password_shows_dots_with_the_same_cursor() {
    let mut field = Field::new(
        "päss",
        Rules {
            secret: true,
            ..LINE
        },
    );
    field.keys(&[Left]);
    field.shift(&[Left, Left]);
    let (dots, edit) = field.edit.hidden(&field.text);
    assert_eq!(show(&dots, edit), "\u{2022}[|\u{2022}\u{2022}]\u{2022}");
}

struct Undo {
    field: Field,
    history: History,
}

impl Undo {
    fn new(text: &str, rules: Rules) -> Self {
        Self {
            field: Field::new(text, rules),
            history: History::default(),
        }
    }

    fn press(&mut self, key: EditKey, shift: bool, ctrl: bool) -> Reply {
        let Field { text, edit, rules } = &mut self.field;
        self.history.key(edit, text, key, shift, ctrl, *rules)
    }

    fn keys(&mut self, keys: &[EditKey]) -> String {
        for &key in keys {
            self.press(key, false, false);
        }
        self.show()
    }

    fn text(&mut self, text: &str) -> String {
        for c in text.chars() {
            self.press(if c == '\n' { Enter } else { Char(c) }, false, false);
        }
        self.show()
    }

    fn paste(&mut self, new: &str) -> String {
        let Field { text, edit, rules } = &mut self.field;
        self.history.paste(edit, text, new, *rules);
        self.show()
    }

    fn undo(&mut self) -> String {
        self.press(Char('z'), false, true);
        self.show()
    }

    fn redo(&mut self) -> String {
        self.press(Char('Z'), true, true);
        self.show()
    }

    fn show(&self) -> String {
        show(&self.field.text, self.field.edit)
    }
}

#[test]
fn undo_takes_back_one_word() {
    let mut field = Undo::new("", LINE);
    assert_eq!(field.text("привет  мир"), "привет  мир|");
    assert_eq!(field.undo(), "привет  |");
    assert_eq!(field.undo(), "|");
    assert_eq!(field.press(Char('z'), false, true), Reply::Used);
    assert_eq!(field.redo(), "привет  |");
    assert_eq!(field.press(Char('y'), false, true), Reply::Changed);
    assert_eq!(field.show(), "привет  мир|");
    assert_eq!(field.press(Char('y'), false, true), Reply::Used);
    // A new key after Ctrl+Z ends the way forward. It also starts a new step.
    field.undo();
    assert_eq!(field.text("ы"), "привет  ы|");
    assert_eq!(field.press(Char('y'), false, true), Reply::Used);
    assert_eq!(field.undo(), "привет  |");
}

#[test]
fn the_menu_knows_whether_undo_and_redo_have_a_step() {
    let mut field = Undo::new("one", LINE);
    let steps = |field: &Undo| field.history.has_steps(&field.field.text);
    assert_eq!(steps(&field), (false, false));
    field.text(" two");
    assert_eq!(steps(&field), (true, false));
    field.undo();
    assert!(steps(&field).1);
    field.redo();
    assert_eq!(steps(&field), (true, false));
    // Another part of CranOS wrote a new text, so the old steps do not fit.
    field.field.text = "other".into();
    assert_eq!(steps(&field), (false, false));
}

#[test]
fn undo_brings_the_selection_and_the_deleted_text_back() {
    let mut field = Undo::new("one two", LINE);
    field.keys(&[Home]);
    for _ in 0..3 {
        field.press(Right, true, false);
    }
    assert_eq!(field.text("ten"), "ten| two");
    assert_eq!(field.undo(), "[one|] two");
    assert_eq!(field.redo(), "ten| two");
    // Both keys that delete make one step for a row of characters.
    assert_eq!(field.keys(&[End, Backspace, Backspace, Backspace]), "ten |");
    assert_eq!(field.keys(&[Home, Delete, Delete]), "|n ");
    assert_eq!(field.undo(), "|ten ");
    assert_eq!(field.undo(), "ten two|");
    assert_eq!(field.undo(), "[one|] two");
    // A move of the cursor starts a new step.
    field.keys(&[End, Char('a'), Left, Right, Char('b')]);
    assert_eq!(field.undo(), "one two|");
    field.keys(&[End, Char('a'), Left, Char('b')]);
    assert_eq!(field.undo(), "one two|a");
}

#[test]
fn undo_knows_cut_paste_and_new_lines() {
    let mut page = Undo::new("", PAGE);
    page.text("a\nb");
    assert_eq!(page.undo(), "a\n|");
    assert_eq!(page.undo(), "a|");
    assert_eq!(page.paste("aa\naa"), "aaa\naa|");
    assert_eq!(page.text("c"), "aaa\naac|");
    assert_eq!(page.undo(), "aaa\naa|");
    assert_eq!(page.undo(), "a|");
    assert_eq!(page.redo(), "aaa\naa|");
    page.press(Char('a'), false, true);
    assert_eq!(
        page.press(Char('x'), false, true),
        Reply::Cut("aaa\naa".into())
    );
    assert_eq!(page.undo(), "[aaa\naa|]");
    // The same letter on both sides of the cursor.
    let mut same = Undo::new("ll", LINE);
    same.keys(&[Home, Char('l'), Char('l')]);
    assert_eq!(same.undo(), "|ll");
}

#[test]
fn a_field_with_undo_keeps_the_column_over_a_short_line() {
    let mut page = Undo::new("long line\nab\nlong line", PAGE);
    page.press(Home, false, true);
    assert_eq!(
        page.keys(&[Right, Right, Right, Right, Down]),
        "long line\nab|\nlong line"
    );
    assert_eq!(page.keys(&[Down]), "long line\nab\nlong| line");
    assert_eq!(
        page.keys(&[Char('x'), Char('y')]),
        "long line\nab\nlongxy| line"
    );
    assert_eq!(page.undo(), "long line\nab\nlong| line");
}

#[test]
fn undo_forgets_a_text_that_somebody_else_wrote() {
    let mut field = Undo::new("", LINE);
    field.text("old");
    field.field.text = "other file".into();
    assert_eq!(field.press(Char('z'), false, true), Reply::Used);
    assert_eq!(field.show(), "other file|");
    // A password has no history.
    let mut secret = Undo::new(
        "",
        Rules {
            secret: true,
            ..LINE
        },
    );
    secret.text("word");
    assert_eq!(secret.press(Char('z'), false, true), Reply::Used);
    assert_eq!(secret.show(), "word|");
    assert!(!format!("{:?}", secret.history).contains("word"));
}

#[test]
fn undo_keeps_a_limited_number_of_steps() {
    let mut field = Undo::new("", LINE);
    for _ in 0..150 {
        field.text("a b ");
    }
    let mut steps = 0;
    while field.press(Char('z'), false, true) == Reply::Changed {
        steps += 1;
    }
    assert_eq!(steps, 200);
}

#[test]
fn the_mouse_selects_in_both_directions_and_between_dots() {
    let text = "aжz";
    assert_eq!(
        show(
            text,
            TextEdit::selecting(text, std::ops::Range { start: 3, end: 1 })
        ),
        "a[|ж]z"
    );
    let (dots, _) = TextEdit::at_end(text).hidden(text);
    let hidden = TextEdit::selecting(&dots, std::ops::Range { start: 6, end: 3 });
    assert_eq!(show(text, hidden.revealed(text)), "a[|ж]z");
    assert_eq!(show(text, TextEdit::at_end(&dots).revealed(text)), "aжz|");
    assert_eq!((hidden.mark(), hidden.cursor()), (6, 3));
}
