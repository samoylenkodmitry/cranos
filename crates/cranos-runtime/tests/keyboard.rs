use cranos_runtime::keyboard::{
    CAPS_LOCK, Keyboard, Layout, MAX_LAYOUTS, Modifiers, Ps2Light, Repeat, Typed, ps2_usage,
    us_key, usb_lights,
};

const NONE: Modifiers = Modifiers(0);
const CTRL: Modifiers = Modifiers(0x01);
const SHIFT: Modifiers = Modifiers(0x02);
const ALT: Modifiers = Modifiers(0x04);
const SUPER: Modifiers = Modifiers(0x08);
const RIGHT_ALT: Modifiers = Modifiers(0x40);

fn keyboard(list: &str) -> Keyboard {
    let mut keyboard = Keyboard::new();
    keyboard.set_layouts(Layout::parse_list(list).expect("layouts"));
    keyboard
}

fn usage(c: char) -> u8 {
    (0x04..=0x64)
        .find(|&usage| Layout::us().key(usage, false, false) == Some(c))
        .expect("key")
}

fn only(key: char) -> Typed {
    Typed {
        before: None,
        key: Some(key),
    }
}

fn text(keyboard: &mut Keyboard, keys: &str) -> String {
    let mut out = String::new();
    for c in keys.chars() {
        let modifiers = if c.is_ascii_uppercase() { SHIFT } else { NONE };
        let key = usage(c.to_ascii_lowercase());
        let typed = keyboard.press(key, modifiers);
        out.extend(typed.before.into_iter().chain(typed.key));
        assert_eq!(keyboard.release(key), typed.key);
    }
    out
}

#[test]
fn the_table_has_every_layout() {
    let ids: Vec<_> = Layout::all().map(Layout::id).collect();
    assert_eq!(ids, ["us", "gb", "de", "fr", "es", "pl", "ru", "ua"]);
    assert_eq!(Layout::us().id(), "us");
    for layout in Layout::all() {
        assert!(!layout.short().is_empty() && !layout.name().is_empty());
        assert_eq!(layout.is_latin(), !["ru", "ua"].contains(&layout.id()));
        // Every key has a character with and without Shift.
        for usage in (0x04..=0x27)
            .chain(0x2C..=0x31)
            .chain(0x33..=0x38)
            .chain([0x64])
        {
            for shift in [false, true] {
                assert!(
                    layout.key(usage, shift, false).is_some(),
                    "{} {usage:02x} {shift}",
                    layout.id()
                );
            }
        }
    }
}

#[test]
fn each_layout_types_its_letters() {
    for (layout, keys, letters) in [
        ("us", "Hello, world.", "Hello, world."),
        ("ru", "Ghbdtn vbh`", "Привет мирё"),
        ("ua", "Ghbdsn 'ks]", "Привіт єлії"),
        ("de", "yes;'[-", "zesöäüß"),
        ("fr", "qwerty;", "azertym"),
        ("es", ";a", "ña"),
    ] {
        assert_eq!(text(&mut keyboard(layout), keys), letters, "{layout}");
    }
}

#[test]
fn alt_gr_gives_the_third_character() {
    let mut polish = keyboard("pl");
    let word: String = "aslxz"
        .chars()
        .filter_map(|c| polish.press(usage(c), RIGHT_ALT).key)
        .collect();
    assert_eq!(word, "ąśłźż");
    assert_eq!(polish.press(usage('e'), Modifiers(0x42)), only('Ę'));
    assert_eq!(keyboard("de").press(usage('q'), RIGHT_ALT), only('@'));
    // The US layout has no AltGr, so both Alt keys work for shortcuts there.
    assert!(RIGHT_ALT.alt(Layout::us()) && ALT.alt(Layout::us()));
    let german = Layout::find("de").unwrap();
    assert!(!RIGHT_ALT.alt(german) && ALT.alt(german));
}

#[test]
fn a_dead_key_waits_for_the_next_letter() {
    let mut french = keyboard("fr");
    let circumflex = usage('[');
    assert_eq!(french.press(circumflex, NONE), Typed::default());
    assert_eq!(
        french.press(circumflex, NONE),
        Typed::default(),
        "a repeat of the held key"
    );
    assert_eq!(french.release(circumflex), None);
    assert_eq!(french.press(usage('e'), NONE), only('ê'));
    assert_eq!(french.release(usage('e')), Some('ê'));
    assert_eq!(text(&mut french, "[["), "^");
    assert_eq!(text(&mut french, "[ "), "^");
    assert_eq!(
        text(&mut french, "[r"),
        "^r",
        "no letter r with a circumflex"
    );
    // A shortcut and a change of the layout drop the dead key.
    french.press(circumflex, NONE);
    french.release(circumflex);
    assert_eq!(french.press(usage('c'), CTRL), only('c'));
    french.release(usage('c'));
    assert_eq!(text(&mut french, "e"), "e");
}

#[test]
fn caps_lock_changes_letters_and_leaves_digits() {
    let mut german = keyboard("de,ru");
    german.press(CAPS_LOCK, NONE);
    german.press(CAPS_LOCK, NONE);
    assert!(
        german.caps_lock(),
        "a repeat of the held key changes nothing"
    );
    german.release(CAPS_LOCK);
    assert_eq!(text(&mut german, "a1;A"), "A1Öa");
    german.next_layout();
    assert_eq!(text(&mut german, "a1A"), "Ф1ф");
    german.press(CAPS_LOCK, NONE);
    assert_eq!(text(&mut german, "a"), "ф");
}

#[test]
fn a_shortcut_has_the_letter_of_a_latin_layout() {
    let mut keys = keyboard("us,ru");
    keys.next_layout();
    assert_eq!(keys.layout().id(), "ru");
    for modifiers in [CTRL, ALT, SUPER] {
        assert_eq!(keys.press(usage('c'), modifiers), only('c'));
        keys.release(usage('c'));
    }
    assert_eq!(keys.press(usage('v'), Modifiers(0x03)), only('V'));
    // The letter on the key counts, also when a layout with other letters is active.
    assert_eq!(keyboard("de").shortcut(usage('y'), false), Some('z'));
    let mut keys = keyboard("de,ru");
    keys.next_layout();
    assert_eq!(keys.shortcut(usage('y'), false), Some('z'));
    assert_eq!(keyboard("ru").shortcut(usage('y'), false), Some('y'));
    // A French keyboard has the digits behind Shift.
    let french = keyboard("fr");
    assert_eq!(
        [
            french.shortcut(usage('1'), false),
            french.shortcut(usage('m'), false)
        ],
        [Some('1'), Some(',')]
    );
}

#[test]
fn a_held_key_keeps_its_character_after_a_switch() {
    let mut keys = keyboard("us,ru");
    let key = usage('/');
    assert_eq!(keys.press(key, NONE), only('/'));
    keys.next_layout();
    assert_eq!(keys.press(key, SHIFT), only('/'), "a repeat");
    assert_eq!(keys.release(key), Some('/'));
    assert_eq!(keys.press(key, NONE), only('.'));
    assert_eq!(keys.release(key), Some('.'));
    assert_eq!(keys.release(key), None);
}

#[test]
fn a_new_list_keeps_the_active_layout() {
    let mut keys = keyboard("us,ru");
    keys.next_layout();
    keys.set_layouts(Layout::parse_list("de,ru,us").unwrap());
    assert_eq!(keys.layout().id(), "ru");
    keys.next_layout();
    assert_eq!(keys.layout().id(), "us");
    keys.next_layout();
    assert_eq!(keys.layout().id(), "de");
    keys.set_layouts(Layout::parse_list("us").unwrap());
    assert_eq!(keys.layout().id(), "us");
    keys.next_layout();
    assert_eq!(keys.layout().id(), "us");
    assert_eq!(Keyboard::new().layout().id(), "us");
}

#[test]
fn a_us_guest_gets_a_us_key_for_every_letter() {
    let key = usage('a');
    assert_eq!(us_key(key, 'ф', false), Some(('a', false)));
    assert_eq!(us_key(key, 'Ф', false), Some(('A', true)), "Caps Lock");
    // An ASCII character keeps its value. The key of a German z has the US letter y.
    assert_eq!(us_key(usage('y'), 'z', false), Some(('z', false)));
    assert_eq!(us_key(usage('7'), '/', true), Some(('/', false)));
    assert_eq!(us_key(usage('q'), '@', false), Some(('@', true)));
    assert_eq!(us_key(0x2C, ' ', true), Some((' ', true)));
    // The release of a key gives the same US key as its press.
    assert_eq!(us_key(key, 'ф', true).map(|key| key.0), Some('a'));
}

#[test]
fn both_kinds_of_keyboard_have_the_same_keys() {
    let row = |codes: std::ops::RangeInclusive<u8>| -> String {
        codes
            .filter_map(|code| Layout::us().key(ps2_usage(code, false)?, false, false))
            .collect()
    };
    assert_eq!(row(0x02..=0x0D), "1234567890-=");
    assert_eq!(row(0x10..=0x1B), "qwertyuiop[]");
    assert_eq!(row(0x1E..=0x29), "asdfghjkl;'`");
    assert_eq!(row(0x2B..=0x35), "\\zxcvbnm,./");
    assert_eq!(row(0x47..=0x53), "789-456+1230.");
    assert_eq!(ps2_usage(0x56, false), Some(0x64));
    assert_eq!(ps2_usage(0x3A, false), Some(CAPS_LOCK));
    assert_eq!(
        [ps2_usage(0x38, false), ps2_usage(0x38, true)],
        [Some(0xE2), Some(0xE6)]
    );
    // F1 to F12, then the keys with the prefix E0.
    let keys: Vec<_> = (0x3B..=0x44)
        .chain([0x57, 0x58])
        .map(|code| ps2_usage(code, false).unwrap())
        .collect();
    assert_eq!(keys, (0x3A..=0x45).collect::<Vec<_>>());
    let arrows = [0x4D, 0x4B, 0x50, 0x48].map(|code| ps2_usage(code, true).unwrap());
    assert_eq!(arrows, [0x4F, 0x50, 0x51, 0x52]);
    assert_eq!(
        [
            ps2_usage(0x59, false),
            ps2_usage(0x2A, true),
            ps2_usage(0xFF, false)
        ],
        [None; 3]
    );
}

#[test]
fn the_first_guess_comes_from_a_linux_system() {
    let ids = |files: &[&str]| {
        Layout::guess(files)
            .into_iter()
            .map(Layout::id)
            .collect::<Vec<_>>()
    };
    assert_eq!(ids(&["KEYMAP=de-latin1\nFONT=lat9w-16\n"]), ["de"]);
    assert_eq!(ids(&["# comment\nKEYMAP=\"ua-utf\"\n"]), ["us", "ua"]);
    assert_eq!(ids(&["KEYMAP=uk"]), ["gb"]);
    assert_eq!(ids(&["KEYMAP=pl2"]), ["pl"]);
    for other in [
        "KEYMAP=de_CH-latin1",
        "KEYMAP=fr-bepo",
        "KEYMAP=espanol",
        "KEYMAP=",
        "",
        "XKBLAYOUT=jp",
    ] {
        assert_eq!(ids(&[other]), [""; 0], "{other}");
    }
    let xorg = "Section \"InputClass\"\n    Option \"XkbLayout\" \"us,es\"\n    Option \"XkbModel\" \"pc105\"\nEndSection\n";
    assert_eq!(ids(&["KEYMAP=us\n", xorg]), ["us", "es"]);
    assert_eq!(ids(&["KEYMAP=us\nXKBLAYOUT=fr\n"]), ["fr"]);
    assert_eq!(ids(&["XKBLAYOUT=\"ua,ru\"\n"]), ["us", "ua", "ru"]);
    assert!(ids(&["XKBLAYOUT=ru,ua,de,fr,es,pl"]).len() <= MAX_LAYOUTS);
}

#[test]
fn a_found_list_starts_with_latin_letters_and_a_chosen_one_with_its_first_layout() {
    let start = |layouts: Vec<Layout>| {
        let mut keys = Keyboard::new();
        // The desktop runs with the US layout until the disks are ready.
        keys.start(vec![Layout::us()]);
        keys.start(layouts);
        let list: Vec<_> = keys.layouts().iter().map(|layout| layout.id()).collect();
        (list.join(","), keys.layout().id())
    };
    for (file, list, first) in [
        ("XKBLAYOUT=de", "de", "de"),
        ("XKBLAYOUT=de,us", "de,us", "de"),
        ("XKBLAYOUT=ru,us", "us,ru", "us"),
        ("XKBLAYOUT=ru,ua,fr", "fr,ru,ua", "fr"),
        ("KEYMAP=ru", "us,ru", "us"),
    ] {
        assert_eq!(
            start(Layout::guess(&[file])),
            (list.into(), first),
            "{file}"
        );
    }
    for (list, first) in [("ru,us", "ru"), ("de,us", "de"), ("us,ru", "us")] {
        assert_eq!(
            start(Layout::parse_list(list).unwrap()),
            (list.into(), first)
        );
    }
}

#[test]
fn a_list_with_an_unknown_name_is_invalid() {
    for text in ["", "us,", "us,jp", "us,us", "us,gb,de,fr,es"] {
        assert_eq!(Layout::parse_list(text), None, "{text}");
    }
    assert_eq!(Layout::parse_list("fr, us").unwrap().len(), 2);
}

fn repeats(repeat: &mut Repeat, from_ms: u64, to_ms: u64) -> usize {
    (from_ms..to_ms)
        .step_by(4)
        .filter(|ms| repeat.due(ms * 1_000_000).is_some())
        .count()
}

#[test]
fn a_held_key_repeats_after_a_short_time() {
    let mut repeat = Repeat::new();
    assert_eq!(repeat.due(u64::MAX), None);
    assert!(repeat.press(0x2A, 0));
    assert_eq!(repeats(&mut repeat, 0, 400), 0);
    assert_eq!(repeats(&mut repeat, 400, 1400), 25);
    // A PS/2 keyboard repeats the press by itself.
    assert!(!repeat.press(0x2A, 1_400_000_000));
    assert_eq!(repeats(&mut repeat, 1400, 1600), 5);
    // A late reader gets one repeat, and the next one comes after a whole step.
    assert_eq!(repeat.due(9_000_000_000), Some(0x2A));
    assert_eq!(repeat.due(9_039_000_000), None);
    repeat.release(0x2A);
    assert_eq!(repeat.due(u64::MAX), None);
    assert!(repeat.press(0x2A, 0));
}

#[test]
fn the_last_key_repeats_alone() {
    let mut repeat = Repeat::new();
    repeat.press(0x04, 0);
    repeat.press(0x05, 300_000_000);
    assert_eq!(repeat.due(500_000_000), None);
    assert_eq!(repeat.due(700_000_000), Some(0x05));
    repeat.release(0x04);
    assert_eq!(repeat.due(800_000_000), Some(0x05));
    // Escape, the function keys and Caps Lock end the repeat of the other key and have none.
    for once in [0x29, 0x3A, 0x45, 0x46, CAPS_LOCK] {
        repeat.press(0x4F, 0);
        repeat.press(once, 0);
        assert_eq!(repeat.due(u64::MAX - 1), None, "{once:02x}");
        repeat.release(once);
        repeat.release(0x4F);
    }
}

#[test]
fn modifiers_have_the_bits_of_a_usb_report() {
    let new = Modifiers::new;
    let keys = [
        new(true, false, false, false),
        new(false, true, false, false),
        new(false, false, true, false),
        new(false, false, false, true),
    ];
    assert_eq!(keys, [SHIFT, CTRL, ALT, SUPER]);
}

#[test]
fn a_shortcut_ends_with_its_modifier() {
    let mut repeat = Repeat::new();
    repeat.press(usage('t'), 0);
    repeat.change_modifiers(CTRL, NONE);
    assert_eq!(repeat.due(u64::MAX), None);
    // The lock screen gets nothing from a key that the desktop took.
    repeat.release(usage('t'));
    repeat.press(usage('t'), 0);
    repeat.stop();
    assert_eq!(repeat.due(u64::MAX), None);
    // Shift makes a selection from the next steps of an arrow key.
    repeat.press(0x4F, 0);
    repeat.change_modifiers(NONE, SHIFT);
    assert_eq!(repeat.due(u64::MAX), Some(0x4F));
}

#[test]
fn the_light_of_caps_lock_needs_two_answers() {
    let mut light = Ps2Light::new();
    assert_eq!(light.next(false, 0), None);
    assert_eq!(light.next(true, 0), Some(0xED));
    assert_eq!(light.next(true, 1), None);
    // The release of a key can come before the answer.
    assert!(!light.answer(0xBA));
    assert!(light.answer(0xFA));
    assert_eq!(light.next(true, 2), Some(4));
    assert!(light.answer(0xFA));
    assert_eq!(light.next(true, 3), None);
    // Without a question the same byte belongs to a key.
    assert!(!light.answer(0xFA));
    // The person presses Caps Lock again before the keyboard took the state.
    assert_eq!(light.next(false, 4), Some(0xED));
    assert!(light.answer(0xFA));
    assert_eq!(light.next(false, 5), Some(0));
    assert!(light.answer(0xFA));
    assert_eq!(light.next(true, 6), Some(0xED));
    assert_eq!([usb_lights(true), usb_lights(false)], [2, 0]);
}

#[test]
fn a_keyboard_without_an_answer_gets_no_more_bytes() {
    let mut silent = Ps2Light::new();
    assert_eq!(silent.next(true, 0), Some(0xED));
    assert_eq!(silent.next(true, 500_000_000), None);
    assert_eq!(silent.next(true, 600_000_000), None);
    assert!(!silent.answer(0x1E));
    let mut broken = Ps2Light::new();
    for _ in 0..3 {
        assert_eq!(broken.next(true, 0), Some(0xED));
        assert!(broken.answer(0xFE));
    }
    assert_eq!(broken.next(true, 0), None);
}
