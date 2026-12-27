use cranos_runtime::guest_request::{
    ANSWER_NOT_ALLOWED, ANSWER_TAKEN, ANSWER_TOO_MANY, ANSWER_UNKNOWN, FIELD_LAUNCH, FIELD_PICTURE,
    FIELD_TEXT, FIELD_TITLE, Frame, KIND_LINK, KIND_NOTICE, KIND_NOTICE_ASK, KIND_NOTICE_BACK,
};
use cranos_runtime::notices::{
    BANNER_NS, Door, MAX_BANNERS, MAX_TEXT_LETTERS, Message, NoticeList, QUESTION_NS, Request,
    Source, age, plain,
};
use cranos_runtime::surface::Binding;

const CHAT: Binding = Binding {
    instance: 1,
    surface: 7,
};
const MAIL: Binding = Binding {
    instance: 2,
    surface: 9,
};
const SECOND: u64 = 1_000_000_000;

fn frame(number: u32, title: &str, text: &str) -> Frame {
    let fields = vec![(FIELD_TITLE, title.into()), (FIELD_TEXT, text.into())];
    Frame {
        kind: KIND_NOTICE,
        number,
        fields,
    }
}

fn shown(door: &mut Door) -> Message {
    match door.take() {
        Some(Request::Show(message)) => message,
        other => panic!("{other:?}"),
    }
}

fn message(guest: Binding, number: u32, title: &str) -> Message {
    Message {
        guest,
        launch_id: 0,
        number,
        title: title.into(),
        text: String::new(),
        picture: None,
    }
}

fn names(list: &NoticeList) -> Vec<String> {
    list.recent()
        .map(|n| format!("{}:{}{}", n.name, n.title, n.text))
        .collect()
}

#[test]
fn a_message_passes_with_all_its_parts() {
    let mut door = Door::new();
    let mut full = frame(
        5,
        "New <b>mail</b>",
        "From Ann &amp; Bob\n<a href=\"https://evil.example\">Read</a>",
    );
    let mut picture = vec![2, 0, 1, 0];
    picture.extend([1, 2, 3, 4, 5, 6, 7, 8]);
    full.fields.push((FIELD_PICTURE, picture));
    full.fields.push((FIELD_LAUNCH, vec![3, 0, 0, 0]));
    let full = Frame::decode(&full.encode().unwrap()).unwrap();
    assert_eq!(door.receive(CHAT, &full, 0), ANSWER_TAKEN);
    let message = shown(&mut door);
    assert_eq!(
        (message.guest, message.launch_id, message.number),
        (CHAT, 3, 5)
    );
    assert_eq!(
        (message.title.as_str(), message.text.as_str()),
        ("New mail", "From Ann & Bob\nRead")
    );
    let picture = message.picture.unwrap();
    assert_eq!(
        (picture.width, picture.height, picture.rgba.len()),
        (2, 1, 8)
    );
    assert_eq!(door.take(), None);

    let ask = Frame {
        kind: KIND_NOTICE_ASK,
        number: 0,
        fields: Vec::new(),
    };
    assert_eq!(door.receive(CHAT, &ask, 0), ANSWER_TAKEN);
    let link = Frame {
        kind: KIND_LINK,
        number: 0,
        fields: Vec::new(),
    };
    assert_eq!(door.receive(CHAT, &link, 0), ANSWER_UNKNOWN);
    assert_eq!(door.take(), None);
}

#[test]
fn a_bad_message_does_not_pass() {
    let mut door = Door::new();
    for (tag, bytes) in [
        (FIELD_PICTURE, vec![2, 0, 2, 0, 1, 2, 3]),
        (FIELD_PICTURE, vec![0, 0, 0, 0]),
        (FIELD_PICTURE, [vec![97, 0, 1, 0], vec![0; 97 * 4]].concat()),
        (FIELD_PICTURE, vec![1]),
        (FIELD_LAUNCH, vec![1, 2]),
    ] {
        let mut bad = frame(1, "title", "");
        bad.fields.push((tag, bytes));
        assert_eq!(door.receive(MAIL, &bad, 100 * SECOND), ANSWER_NOT_ALLOWED);
    }
    let mut door = Door::new();
    assert_eq!(
        door.receive(MAIL, &frame(1, "\u{202e}\u{7}", " \n "), 0),
        ANSWER_NOT_ALLOWED
    );
    assert_eq!(door.take(), None);
}

#[test]
fn a_text_cannot_deceive_or_flood() {
    assert_eq!(
        plain("a\u{202e}b\u{2066}c\u{0}d\u{1b}[31m", 50, 1),
        "abcd[31m"
    );
    assert_eq!(plain("  one\ttwo\n\n three ", 50, 1), "one two three");
    assert_eq!(plain("one\n\n\ntwo\nthree", 50, 2), "one\ntwo three");
    assert_eq!(
        plain("2 < 3 & 4 > 1 &lt;b&gt; <3 <big>", 50, 1),
        "2 < 3 & 4 > 1 <b> <3 <big>"
    );
    assert_eq!(plain("abcdef", 6, 1), "abcdef");
    assert_eq!(plain("abcdefg", 6, 1), "abcdef…");
    assert_eq!(plain("ééééééé", 6, 1), "éééééé…");
    let long = plain(&"x".repeat(100_000), MAX_TEXT_LETTERS, 8);
    assert_eq!(long.chars().count(), MAX_TEXT_LETTERS + 1);
    assert!(plain(&"\u{202e}".repeat(1_000_000), 50, 1).chars().count() <= 1);
}

#[test]
fn one_guest_cannot_block_the_others() {
    let mut door = Door::new();
    let answers: Vec<_> = (0..50)
        .map(|n| door.receive(CHAT, &frame(n, "spam", ""), SECOND))
        .collect();
    assert_eq!(answers.iter().filter(|a| **a == ANSWER_TAKEN).count(), 6);
    assert!(answers[6..].iter().all(|a| *a == ANSWER_TOO_MANY));
    let back = Frame {
        kind: KIND_NOTICE_BACK,
        number: 1,
        fields: Vec::new(),
    };
    let taken = (0..50)
        .filter(|_| door.receive(CHAT, &back, SECOND) == ANSWER_TAKEN)
        .count();
    assert_eq!(taken, 2);
    assert_eq!(
        door.receive(MAIL, &frame(1, "mail", ""), SECOND),
        ANSWER_TAKEN
    );
    let mut waiting = 0;
    while door.take().is_some() {
        waiting += 1;
    }
    assert_eq!(waiting, 9);
    // One message in each two seconds is fine for ever.
    let mut sent = 0;
    for n in 0..100 {
        sent += u64::from(
            door.receive(CHAT, &frame(n, "x", ""), (100 + 2 * u64::from(n)) * SECOND)
                == ANSWER_TAKEN,
        );
        door.take();
    }
    assert_eq!(sent, 100);
}

#[test]
fn the_list_has_programs_and_the_desktop() {
    let mut list = NoticeList::new();
    list.add_own("Display mode applied", 0, false);
    list.add(message(CHAT, 1, "Hello"), "Chat".into(), false, SECOND);
    list.add_own("Paint ended", 2 * SECOND, false);
    list.add_own("Paint ended", 3 * SECOND, false);
    assert_eq!(
        names(&list),
        [
            "CranOS:Paint ended",
            "Chat:Hello",
            "CranOS:Display mode applied"
        ]
    );
    assert_eq!(list.recent().next().unwrap().at_ns, 3 * SECOND);
    // The person saw the messages of the desktop in their own banner.
    assert_eq!(list.unseen(), 1);
    list.see_all();
    assert_eq!((list.unseen(), list.banners().count()), (0, 0));
    list.add_own("One more", 4 * SECOND, false);
    assert_eq!(list.unseen(), 0);
    // Nobody saw this one, because the lock screen covered the desktop.
    list.add_own("The disk is full", 4 * SECOND, true);
    assert_eq!(list.unseen(), 1);
    list.see_all();
    list.add(message(MAIL, 1, "Hello"), "Mail".into(), true, 5 * SECOND);
    assert_eq!(list.unseen(), 1);
    list.clear();
    assert_eq!((list.unseen(), list.recent().count()), (0, 0));
}

#[test]
fn a_question_stays_until_its_setting_has_a_value() {
    let mut list = NoticeList::new();
    list.ask("Choose your city.", "time:zone", 0);
    list.ask("Choose a printer.", "printer", SECOND);
    list.add_own("Paint ended", SECOND, false);
    let settings = |list: &NoticeList| list.recent().map(|n| n.setting).collect::<Vec<_>>();
    assert_eq!(settings(&list), [None, Some("printer"), Some("time:zone")]);
    assert_eq!((list.banners().count(), list.unseen()), (2, 2));
    // The banner ends. The question waits in the list and counts as new.
    list.expire(QUESTION_NS);
    assert_eq!((list.banners().count(), list.unseen()), (1, 2));
    // A second question for one setting replaces the first one.
    list.ask("Choose your city.", "time:zone", 2 * SECOND);
    assert_eq!(settings(&list), [Some("time:zone"), None, Some("printer")]);
    assert!(list.answered("time:zone"));
    assert!(!list.answered("time:zone"));
    assert_eq!(
        (settings(&list), list.banners().count()),
        (vec![None, Some("printer")], 1)
    );
    list.see_all();
    assert_eq!(
        (list.unseen(), list.banners().count(), list.recent().count()),
        (0, 0, 2)
    );
}

#[test]
fn a_banner_ends_and_the_message_stays() {
    let mut list = NoticeList::new();
    list.add(message(CHAT, 1, "one"), "Chat".into(), false, 0);
    // The person turned the messages of this program off.
    list.add(message(MAIL, 1, "quiet"), "Mail".into(), true, 0);
    assert_eq!(
        list.banners().map(|n| n.title.as_str()).collect::<Vec<_>>(),
        ["one"]
    );
    assert!(!list.expire(BANNER_NS - 1) && list.expire(BANNER_NS) && !list.expire(BANNER_NS));
    assert_eq!((list.banners().count(), list.recent().count()), (0, 2));

    for n in 0..5 {
        list.add(message(CHAT, 10 + n, "more"), "Chat".into(), false, SECOND);
    }
    assert_eq!(list.banners().count(), MAX_BANNERS);
    let first = list.banners().next().unwrap();
    assert!(!first.takes_click(SECOND + 1) && first.takes_click(2 * SECOND));
    let id = first.id;
    list.end_banner(id);
    assert!(list.banners().all(|n| n.id != id) && list.find(id).is_some());
}

#[test]
fn a_message_about_a_disk_waits_for_the_person() {
    let mut list = NoticeList::new();
    list.add_disk(
        "A disk is almost full".into(),
        "text".into(),
        "vol0:/".into(),
        0,
    );
    list.add_own("Paint ended", 0, false);
    assert_eq!((list.unseen(), list.banners().count()), (1, 1));
    let disk = list.banners().next().unwrap();
    assert_eq!(
        (disk.folder.as_str(), disk.source),
        ("vol0:/", Source::Desktop)
    );
    assert!(!list.expire(2 * BANNER_NS) && list.expire(3 * BANNER_NS));
    // The bell still counts the message when the person did not see the banner.
    assert_eq!((list.unseen(), list.banners().count()), (1, 0));
    list.see_all();
    assert_eq!(list.unseen(), 0);
}

#[test]
fn a_program_replaces_and_takes_back_only_its_own_message() {
    let mut list = NoticeList::new();
    list.add(message(CHAT, 1, "10 %"), "Chat".into(), false, 0);
    list.add(message(MAIL, 1, "mail"), "Mail".into(), false, 0);
    list.add(message(CHAT, 1, "20 %"), "Chat".into(), false, 0);
    assert_eq!(names(&list), ["Chat:20 %", "Mail:mail"]);
    list.take_back(CHAT, 1);
    assert_eq!(names(&list), ["Mail:mail"]);
    assert_eq!(
        list.recent().next().unwrap().source,
        Source::Program {
            guest: MAIL,
            launch_id: 0,
            number: 1
        }
    );
}

#[test]
fn a_program_with_many_messages_does_not_push_the_others_out() {
    let mut list = NoticeList::new();
    list.add(message(MAIL, 1, "mail"), "Mail".into(), false, 0);
    for n in 0..500 {
        list.add(message(CHAT, n, "x"), "Chat".into(), false, 0);
    }
    assert!(names(&list).contains(&"Mail:mail".into()) && list.recent().count() == 21);
    for n in 0..500 {
        list.add_own(&format!("{n}"), 0, false);
    }
    assert!(names(&list).contains(&"Mail:mail".into()) && list.recent().count() == 41);
    for n in 0..500 {
        list.add(
            message(
                Binding {
                    instance: n,
                    surface: 50,
                },
                1,
                "x",
            ),
            "Many".into(),
            false,
            0,
        );
    }
    assert_eq!(list.recent().count(), 60);
}

#[test]
fn the_age_has_simple_words() {
    let minute = 60 * SECOND;
    for (passed, words) in [
        (0, "now"),
        (59 * SECOND, "now"),
        (minute, "1 min ago"),
        (59 * minute, "59 min ago"),
        (60 * minute, "1 h ago"),
        (24 * 60 * minute, "1 day ago"),
        (49 * 60 * minute, "2 days ago"),
    ] {
        assert_eq!(age(5, 5 + passed), words);
    }
    assert_eq!(age(9, 5), "now");
}

#[test]
fn a_message_about_a_disk_is_above_the_newer_ones() {
    let mut list = NoticeList::new();
    list.add_disk(
        "A disk is almost full".into(),
        "text".into(),
        "vol0:/".into(),
        0,
    );
    list.ask("The memory has a fault.", "diagnostics", SECOND);
    list.ask("Choose your city.", "time:zone", 2 * SECOND);
    list.add(message(CHAT, 1, "Hello"), "Chat".into(), false, 3 * SECOND);
    let shown: Vec<_> = list
        .banners()
        .map(|n| {
            if n.title.is_empty() {
                n.text.as_str()
            } else {
                n.title.as_str()
            }
        })
        .collect();
    assert_eq!(
        shown,
        ["A disk is almost full", "Hello", "Choose your city."]
    );
    assert_eq!(list.unseen(), 4);
    // The list keeps the order of the time.
    assert_eq!(list.recent().last().unwrap().title, "A disk is almost full");
}
