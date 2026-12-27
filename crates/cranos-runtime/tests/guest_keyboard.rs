use cranos_runtime::guest_keyboard::{
    Event, GuestKey, GuestKeyboard, GuestLayouts, Layouts, linux_code,
};
use cranos_runtime::keyboard::{LEFT_DEAD_KEY, Layout, Modifiers, ps2_usage};
use cranos_runtime::surface::{KEY, KEYBOARD};
use cranos_runtime::win_platform::evdev_to_xt_set1;

const CTRL: u8 = 0x01;
const SHIFT: u8 = 0x02;
const ALT: u8 = 0x04;
const SUPER: u8 = 0x08;
const ALT_GR: u8 = 0x40;

fn layouts(list: &str, active: &str, caps_lock: bool) -> Layouts {
    Layouts::new(
        &Layout::parse_list(list).unwrap(),
        Layout::find(active).unwrap(),
        caps_lock,
    )
}

fn key(usage: u8, modifiers: u8, us: Option<u32>, layouts: &Layouts) -> GuestKey {
    let held = Modifiers(modifiers);
    GuestKey {
        usage,
        repeat: false,
        modifiers: held,
        text: None,
        us_code: us,
        us_modifiers: [held.shift(), held.ctrl(), held.left_alt()],
        layouts: *layouts,
    }
}

fn text(c: char, us: Option<u32>, us_modifiers: [bool; 3], layouts: &Layouts) -> GuestKey {
    GuestKey {
        usage: 0,
        repeat: false,
        modifiers: Modifiers(0),
        text: Some(c),
        us_code: us,
        us_modifiers,
        layouts: *layouts,
    }
}

fn show(layouts: &Layouts) -> Event {
    let (a, b) = layouts.words();
    (KEYBOARD, a, b)
}

fn down(code: u32) -> Event {
    (KEY, code, 1)
}

fn up(code: u32) -> Event {
    (KEY, code, 0)
}

fn guest(first: &Layouts) -> GuestKeyboard {
    let mut keyboard = GuestKeyboard::default();
    keyboard.share();
    assert_eq!(keyboard.focus(first), Some(show(first)));
    keyboard
}

#[test]
fn the_words_of_the_event_hold_the_whole_state() {
    // The test of the Linux side reads the same numbers.
    assert_eq!(layouts("us,ru", "ru", true).words(), (5_854_899, 0));
    assert_eq!(layouts("us,ru", "us", false).words(), (612_019, 0));
    assert_eq!(
        layouts("us,gb,de,fr", "fr", false).words(),
        (3_377_843, 215_173)
    );
    // A shortcut needs Latin letters, so the guest gets the US layout too.
    assert_eq!(layouts("ru", "ru", false), layouts("ru,us", "ru", false));
    assert_eq!(
        Layouts::new(&[], Layout::us(), false),
        layouts("us", "us", false)
    );
}

#[test]
fn a_guest_gets_the_key_and_the_layout() {
    let [us, ru] = ["us", "ru"].map(|active| layouts("us,ru", active, false));
    let mut guest = guest(&us);
    assert_eq!(guest.press(&key(0x04, 0, Some(30), &us)), [down(30)]);
    assert_eq!(guest.release(30), [up(30)]);
    // The layout comes before the first letter after the switch and only once.
    assert_eq!(
        guest.press(&key(0x04, SHIFT, Some(30), &ru)),
        [show(&ru), down(42), down(30)]
    );
    assert_eq!(guest.release(30), [up(30), up(42)]);
    assert_eq!(guest.press(&key(0x05, 0, Some(48), &ru)), [down(48)]);
    assert_eq!(guest.release(48), [up(48)]);
    let caps = layouts("us,ru", "ru", true);
    assert_eq!(
        guest.press(&key(0x05, 0, Some(48), &caps)),
        [show(&caps), down(48)]
    );
}

#[test]
fn a_shortcut_uses_the_latin_layout_for_its_own_key_only() {
    let [us, ru] = ["us", "ru"].map(|active| layouts("us,ru", active, false));
    let caps = layouts("us,ru", "ru", true);
    for modifier in [(CTRL, 29), (ALT, 56), (SUPER, 125)] {
        let mut guest = guest(&caps);
        assert_eq!(
            guest.press(&key(0x06, modifier.0, Some(46), &caps)),
            [show(&us), down(modifier.1), down(46)]
        );
        // The person releases the modifier first. The next letter comes while the key is still down.
        assert_eq!(
            guest.press(&key(0x04, 0, Some(30), &ru)),
            [show(&ru), up(modifier.1), down(30)]
        );
        assert_eq!(guest.release(46), [up(46)]);
        assert_eq!(guest.release(30), [up(30)]);
        assert_eq!(guest.press(&key(0x04, 0, Some(30), &ru)), [down(30)]);
    }
    // The active layout has Latin letters, so the letter of its key counts.
    let de = layouts("us,de", "de", false);
    let mut guest = guest(&de);
    assert_eq!(
        guest.press(&key(0x1D, CTRL, Some(21), &de)),
        [down(29), down(44)]
    );
}

#[test]
fn alt_gr_selects_a_character() {
    let pl = layouts("us,pl", "pl", false);
    let mut guest = guest(&pl);
    assert_eq!(
        guest.press(&key(0x04, ALT_GR, Some(30), &pl)),
        [down(100), down(30)]
    );
    assert_eq!(guest.release(30), [up(30), up(100)]);
    let ru = layouts("us,ru", "ru", false);
    let events = guest.press(&key(0x25, CTRL | ALT_GR, None, &ru));
    assert_eq!(events, [show(&ru), down(29), down(100), down(9)]);
}

#[test]
fn a_guest_joins_the_dead_keys_by_itself() {
    let de = layouts("de", "de", false);
    // The dead key ^ gives no character. Then x: the desktop writes ^ and x.
    let left = GuestKey {
        usage: LEFT_DEAD_KEY,
        ..key(0, 0, Some(7), &de)
    };
    let mut new = guest(&de);
    assert_eq!(new.press(&key(0x35, 0, None, &de)), [down(41)]);
    assert_eq!(new.release(41), [up(41)]);
    assert_eq!(new.press(&left), []);
    assert_eq!(new.release(left.id()), []);
    assert_eq!(new.press(&key(0x1B, 0, Some(45), &de)), [down(45)]);

    let mut old = GuestKeyboard::default();
    assert_eq!(old.press(&key(0x35, 0, None, &de)), []);
    assert_eq!(old.press(&left).last(), Some(&down(7)));
}

#[test]
fn an_older_guest_keeps_the_us_keys() {
    let us = layouts("us", "us", false);
    let de = layouts("de", "de", true);
    let mut old = GuestKeyboard::default();
    // The guest does not know the event. A new guest without its message yet needs it.
    assert_eq!(old.focus(&de), Some(show(&us)));
    // The key Y of the US keyboard gives z.
    let z = key(0x1C, SHIFT, Some(44), &de);
    assert_eq!(z.id(), 21);
    assert_eq!(old.press(&z), [down(42), down(44)]);
    assert_eq!(old.release(21), [up(44), up(42)]);
}

#[test]
fn windows_keeps_its_own_layout() {
    let caps = layouts("de,ru", "de", true);
    let mut windows = GuestKeyboard::new(GuestLayouts::Own);
    windows.share();
    assert_eq!(windows.kind(), GuestLayouts::Own);
    assert_eq!(windows.focus(&caps), None);
    let mut press = |usage, modifiers, us| {
        let key = key(usage, modifiers, us, &caps);
        let events = windows.press(&key);
        windows.release(key.id());
        events
    };
    assert_eq!(press(0x1C, 0, Some(44)), [down(42), down(21)]);
    assert_eq!(press(0x1C, SHIFT, Some(44)), [down(21)]);
    assert_eq!(press(0x1E, 0, Some(2)), [down(2)]);
    assert_eq!(press(0x06, CTRL, Some(46)), [down(29), down(46)]);
    assert_eq!(press(0x14, ALT_GR, None), [down(100), down(16)]);
    assert_eq!(press(0x15, SUPER, Some(19)), [down(125), down(19)]);
    // Keypad 7 as a digit.
    assert_eq!(press(0x5F, 0, Some(8)), [down(8)]);
}

#[test]
fn a_held_key_keeps_its_layout_until_the_release() {
    let [us, ru] = ["us", "ru"].map(|active| layouts("us,ru", active, false));
    let mut new = guest(&us);
    new.press(&key(0x04, 0, Some(30), &us));
    // A repeat after the switch.
    assert_eq!(new.press(&key(0x04, 0, Some(30), &ru)), [down(30)]);
    assert_eq!(new.release(30), [up(30)]);
    assert_eq!(
        new.press(&key(0x04, 0, Some(30), &ru)),
        [show(&ru), down(30)]
    );

    // An older guest and the key Y: z in German, y in US.
    let mut old = GuestKeyboard::default();
    old.press(&key(0x1C, 0, Some(44), &us));
    assert_eq!(old.press(&key(0x1C, 0, Some(21), &us)), [down(44)]);
    assert_eq!(old.release(21), [up(44)]);
}

#[test]
fn a_guest_from_its_saved_memory_gets_everything_again() {
    let ru = layouts("us,ru", "ru", false);
    let mut restored = GuestKeyboard::default();
    let us = layouts("us,ru", "us", false);
    // The guest may still have the Russian layout. It gets US keys until it speaks.
    assert_eq!(restored.focus(&ru), Some(show(&us)));
    restored.share();
    assert_eq!(
        restored.press(&key(0x04, 0, Some(30), &ru)),
        [show(&ru), down(30)]
    );
    // The same window, but the guest speaks again.
    restored.release(30);
    restored.share();
    assert_eq!(
        restored.press(&key(0x04, 0, Some(30), &ru)),
        [show(&ru), down(30)]
    );
}

#[test]
fn a_blur_forgets_the_held_keys() {
    let us = layouts("us", "us", false);
    let mut guest = guest(&us);
    guest.press(&key(0x04, SHIFT, Some(30), &us));
    guest.blur();
    assert_eq!(guest.release(30), []);
    assert_eq!(guest.focus(&us), Some(show(&us)));
    assert_eq!(guest.press(&key(0x04, 0, Some(30), &us)), [down(30)]);
}

#[test]
fn text_from_another_source_finds_its_key() {
    let [us, ru] = ["us", "ru"].map(|active| layouts("us,ru", active, false));
    let mut guest = guest(&ru);
    let mut type_one = |c: char, us_code, us_modifiers, layouts: &Layouts| {
        let key = text(c, us_code, us_modifiers, layouts);
        let events = guest.press(&key);
        guest.release(key.id());
        events
    };
    let plain = [false; 3];
    assert_eq!(
        type_one('A', Some(30), [true, false, false], &ru),
        [show(&us), down(42), down(30)]
    );
    assert_eq!(type_one('b', Some(48), plain, &ru), [down(48)]);
    assert_eq!(
        type_one('c', Some(46), [false, true, false], &ru),
        [down(29), down(46)]
    );
    assert_eq!(type_one('я', None, plain, &us), [show(&ru), down(44)]);
    assert_eq!(type_one('Я', None, plain, &ru), [down(42), down(44)]);
    // No layout of the list has this character. The guest gets nothing.
    assert_eq!(type_one('ß', None, plain, &ru), []);
    // Two characters have two numbers, and a capital letter has the number of its key.
    let id = |c| text(c, None, plain, &ru).id();
    assert_eq!(id('я'), id('Я'));
    assert_ne!(id('я'), id('ю'));
    // French digits need Shift. A program without the event gets the US key.
    let fr = layouts("fr", "fr", false);
    let mut french = GuestKeyboard::default();
    french.share();
    assert_eq!(
        french.press(&text('1', Some(2), plain, &fr)),
        [show(&fr), down(42), down(2)]
    );
    let mut windows = GuestKeyboard::new(GuestLayouts::Own);
    assert_eq!(windows.press(&text('1', Some(2), plain, &fr)), [down(2)]);
}

#[test]
fn a_key_has_the_same_code_in_linux_and_on_the_old_keyboard() {
    let mut checked = 0;
    for code in 1..=0x58u8 {
        // Caps Lock and Num Lock stay in the desktop.
        if let Some(usage) =
            ps2_usage(code, false).filter(|usage| *usage < 0xE0 && !matches!(code, 0x3A | 0x45))
        {
            // Print Screen has a second code, 0x54.
            let expected = if code == 0x54 { 99 } else { u32::from(code) };
            assert_eq!(linux_code(usage), Some(expected), "{code:#x}");
            checked += 1;
        }
    }
    assert_eq!(checked, 81);
    for code in 0x1C..=0x5Du8 {
        if let Some(usage) = ps2_usage(code, true).filter(|usage| *usage < 0xE0) {
            assert_eq!(
                linux_code(usage).and_then(evdev_to_xt_set1),
                Some((true, code)),
                "{code:#x}"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 95);
    assert_eq!(
        [
            linux_code(0x39),
            linux_code(0x53),
            linux_code(0),
            linux_code(0xE1)
        ],
        [None; 4]
    );
}

#[test]
fn only_windows_gets_the_repeats_of_a_key() {
    let us = layouts("us", "us", false);
    let repeat = |usage, code| GuestKey {
        repeat: true,
        ..key(usage, CTRL, Some(code), &us)
    };
    let mut linux = guest(&us);
    let mut old = GuestKeyboard::default();
    let mut windows = GuestKeyboard::new(GuestLayouts::Own);
    for keyboard in [&mut linux, &mut old, &mut windows] {
        keyboard.press(&key(0x2A, CTRL, Some(14), &us));
    }
    assert_eq!(linux.press(&repeat(0x2A, 14)), []);
    assert_eq!(old.press(&repeat(0x2A, 14)), []);
    assert_eq!(windows.press(&repeat(0x2A, 14)), [down(14)]);
    assert_eq!(windows.release(14), [up(14), up(29)]);
    // Another window got the press of this key.
    assert_eq!(windows.press(&repeat(0x04, 30)), []);
}

#[test]
fn a_click_comes_with_shift_ctrl_and_alt() {
    let us = layouts("us", "us", false);
    let mut keyboards = [
        guest(&us),
        GuestKeyboard::default(),
        GuestKeyboard::new(GuestLayouts::Own),
    ];
    for keyboard in &mut keyboards {
        // The keys alone say nothing to the guest. The click brings them, and only once.
        assert_eq!(keyboard.hold(Modifiers(CTRL), false), []);
        assert_eq!(keyboard.hold(Modifiers(CTRL), true), [down(29)]);
        assert_eq!(keyboard.hold(Modifiers(CTRL), true), []);
        // Shift goes down during a drag.
        assert_eq!(keyboard.hold(Modifiers(CTRL | SHIFT), true), [down(42)]);
        assert_eq!(keyboard.hold(Modifiers(CTRL | ALT), false), [up(42)]);
        assert_eq!(keyboard.hold(Modifiers(0), false), [up(29)]);
        assert_eq!(keyboard.hold(Modifiers(ALT | SUPER), true), [down(56)]);
        keyboard.blur();
        assert_eq!(keyboard.hold(Modifiers(0), false), []);
    }
}
