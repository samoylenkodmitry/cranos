use cranos_runtime::guest_request::*;
use cranos_runtime::intent::{IntentTarget, MediaType};
use cranos_runtime::surface::Binding;

fn link_frame(address: &str) -> Vec<u8> {
    Frame { kind: KIND_LINK, number: 7, fields: vec![(FIELD_ADDRESS, address.into())] }.encode().unwrap()
}

#[test]
fn a_frame_survives_the_way_and_a_broken_one_does_not() {
    let raw = link_frame("https://example.org/");
    assert_eq!(&raw[..16], b"GRQ1\x01\x00\x01\x00\x07\x00\x00\x00\x18\x00\x00\x00");
    let frame = Frame::decode(&raw).unwrap();
    assert_eq!((frame.kind, frame.number), (KIND_LINK, 7));
    assert_eq!(frame.text(FIELD_ADDRESS), Some("https://example.org/"));
    assert_eq!(frame.encode().unwrap(), raw);

    // A newer guest can send a field that this desktop does not know.
    let newer = Frame { kind: 9, number: 1, fields: vec![(500, vec![0xff, 0]), (FIELD_ADDRESS, b"x".to_vec())] };
    let back = Frame::decode(&newer.encode().unwrap()).unwrap();
    assert_eq!(back, newer);
    assert_eq!(back.text(500), None);

    for cut in 0..raw.len() {
        assert!(Frame::decode(&raw[..cut]).is_err(), "{cut}");
    }
    let mut longer = raw.clone();
    longer.push(0);
    assert!(Frame::decode(&longer).is_err());
    let mut version = raw.clone();
    version[4] = 2;
    assert!(Frame::decode(&version).is_err());
    let mut field = raw.clone();
    field[18] = 0xff;
    assert!(Frame::decode(&field).is_err());
    let twice = Frame { kind: 1, number: 1, fields: vec![(1, vec![]), (1, vec![])] };
    assert!(Frame::decode(&twice.encode().unwrap()).is_err());
    let big = Frame { kind: 1, number: 1, fields: vec![(1, vec![0; 40_000]), (2, vec![0; 40_000])] };
    assert!(big.encode().is_err());
}

#[test]
fn an_older_desktop_refuses_a_request_and_keeps_its_clipboard() {
    let raw = link_frame("https://example.org/");
    assert!(is_frame(&raw));
    assert!(cranos_runtime::clipboard::decode_bundle(&raw).is_err());
    let bundle = cranos_runtime::clipboard::encode_bundle(&[]);
    assert!(bundle.is_err() || !is_frame(&bundle.unwrap()));
}

#[test]
fn only_a_clear_address_passes() {
    let place = |text: &str| Link::parse(text).map(|link| link.place);
    let link = Link::parse("HTTPS://user:pw@Example.org:8080/a?b=it's&c=\"`<>\\#d").unwrap();
    assert_eq!(link.media, MediaType::WebLink);
    assert_eq!(link.address, "https://user:pw@Example.org:8080/a?b=it%27s&c=%22%60%3C%3E%5C#d");
    assert_eq!(link.place, "Example.org:8080");
    // The name before "@" is no host.
    assert_eq!(place("https://bank.example@evil.example/").unwrap(), "evil.example");
    assert_eq!(place("https://evil.example?@bank.example").unwrap(), "evil.example");
    assert_eq!(place("https://evil.example#@bank.example").unwrap(), "evil.example");
    assert_eq!(place("http://[::1]:80/").unwrap(), "[::1]:80");

    let mail = Link::parse("mailto:a@example.org?subject=Hello%20you&body=x").unwrap();
    assert_eq!((mail.media, mail.place.as_str()), (MediaType::MailLink, "a@example.org"));

    // The person reads about each receiver, also about a hidden copy.
    for (text, shown) in [
        ("mailto:a@good.example?bcc=b@other.example", "a@good.example and 1 more"),
        ("mailto:?To=a@good.example", "a@good.example"),
        ("mailto:a@x.example,b@x.example;c@x.example?cc=d@x.example%2Ce@x.example&body=two%0Alines", "a@x.example and 4 more"),
        ("mailto:a%40x.example?cc=", "a@x.example"),
        ("mailto:%d0%b0@x.example", "%d0%b0@x.example"),
        ("mailto:?subject=x", "a mail without a receiver"),
    ] {
        assert_eq!(place(text).unwrap(), shown, "{text}");
    }

    for bad in [
        "", "example.org", "file:///etc/passwd", "javascript:alert(1)", "ssh://host", "cranos:x",
        "https:example.org", "https://", "https:///path", "https://:80/", "https://user@/",
        "https://bank.example\\@evil.example/", "https://a b/", "https://a\n/", "https://a\u{1b}[2J/",
        "https://\u{43f}\u{440}\u{438}\u{43c}\u{435}\u{440}/",
        "mailto:a@b?attach=/etc/passwd", "mailto:a@b?subject=x&Attachment=/x", "mailto:a@b?%61ttach=/x",
        "mailto:a@b?subject=x%0D%0ABcc:%20c@d", "mailto:a@b%0abcc:c@d", "mailto:a@b?cc=x%0a",
    ] {
        assert!(Link::parse(bad).is_err(), "{bad:?}");
    }
    let long = format!("https://example.org/{}", "a".repeat(MAX_LINK_BYTES - 20));
    assert_eq!(long.len(), MAX_LINK_BYTES);
    assert!(Link::parse(&long).is_ok());
    assert!(Link::parse(&format!("{long}a")).is_err());
    // The safe form of a quote is longer.
    assert!(Link::parse(&long.replace("aaa", "'''")).is_err());
}

#[test]
fn a_program_without_network_needs_the_person_to_send_data_out() {
    assert!(must_ask(false, true, false));
    assert!(!must_ask(false, true, true));
    assert!(!must_ask(true, true, false));
    // A mail program without network sends nothing.
    assert!(!must_ask(false, false, false));
}

#[test]
fn the_page_for_an_older_browser_holds_the_same_address() {
    let link = Link::parse("https://example.org/?a=1&copy=2").unwrap();
    let page = link_page(&link);
    assert!(page.contains("content=\"0;url=https://example.org/?a=1&amp;copy=2\""), "{page}");
    // The address cannot end the attribute or open a tag.
    let hostile = Link::parse("https://example.org/\"><script>alert(1)</script>").unwrap();
    assert!(!link_page(&hostile).contains("<script"));
}

#[test]
fn a_start_script_gets_the_link_as_one_word() {
    let catalog = cranos_runtime::linux_app::parse(b"venus chrome+web+render=venus Chrome\n").unwrap();
    let link = Link::parse("https://example.org/?a=1&b=$(x)'").unwrap();
    let script = catalog[0].script_with_open_file(Some(&link.address));
    assert!(script.contains("export CRANOS_OPEN_URL='https://example.org/?a=1&b=$(x)%27'\n"), "{script}");
    assert!(!script.contains("CRANOS_OPEN_FILE"));
    for bad in ["https://example.org/'; x", "https://a b/", "javascript:x"] {
        assert!(!catalog[0].script_with_open_file(Some(bad)).contains("CRANOS_OPEN"), "{bad}");
    }
}

const S: u64 = 1_000_000_000;
const START: u64 = 100 * S;

fn guest(instance: u64) -> Binding {
    Binding { instance, surface: instance + 100 }
}

#[test]
fn a_program_cannot_open_links_without_end() {
    let send = |desk: &mut LinkDesk, now: u64| {
        let answer = desk.receive(guest(1), 0, "https://example.org/", Some(now), now);
        assert_eq!(desk.take(now).is_some(), answer == ANSWER_TAKEN);
        answer
    };
    let mut desk = LinkDesk::new();
    assert!((0..3).all(|_| send(&mut desk, START) == ANSWER_TAKEN));
    assert_eq!(send(&mut desk, START), ANSWER_TOO_MANY);
    assert_eq!(send(&mut desk, START + S / 2), ANSWER_TOO_MANY);
    assert_eq!(send(&mut desk, START + S), ANSWER_TAKEN);
    assert_eq!(send(&mut desk, START + S), ANSWER_TOO_MANY);
    // Another guest has its own limit.
    assert_eq!(desk.receive(guest(2), 0, "https://example.org/", Some(START), START), ANSWER_TAKEN);
    desk.take(START);
    // A refused request costs nothing. After a pause the first three pass again.
    assert!((0..3).all(|_| send(&mut desk, START + 60 * S) == ANSWER_TAKEN));
    assert_eq!(send(&mut desk, START + 60 * S), ANSWER_TOO_MANY);
    // In a long run one link passes in each second.
    let mut desk = LinkDesk::new();
    let passed = (0..1000u64).filter(|i| send(&mut desk, START + i * S / 10) == ANSWER_TAKEN).count();
    assert!((100..=103).contains(&passed), "{passed}");
    // The desktop does not collect links that nobody opens.
    let mut desk = LinkDesk::new();
    let answers: Vec<_> = (1..=5)
        .map(|n| desk.receive(guest(n), 0, "https://example.org/", Some(START), START))
        .collect();
    assert_eq!(answers, [ANSWER_TAKEN, ANSWER_TAKEN, ANSWER_TAKEN, ANSWER_TAKEN, ANSWER_TOO_MANY]);
}

#[test]
fn a_link_needs_a_click_or_a_key_in_the_sender() {
    let mut desk = LinkDesk::new();
    let mut send = |input: Option<u64>, now: u64| desk.receive(guest(1), 4, "mailto:a@b.c", input, now);
    assert_eq!(send(None, START), ANSWER_NOT_ALLOWED);
    assert_eq!(send(Some(START - PERSON_NS - 1), START), ANSWER_NOT_ALLOWED);
    assert_eq!(send(Some(START - PERSON_NS), START), ANSWER_TAKEN);
    // The clock of another core can be a little ahead.
    assert_eq!(send(Some(START + 5), START), ANSWER_TAKEN);
    let request = desk.take(START).unwrap();
    assert_eq!((request.sender, request.launch_id), (guest(1), 4));
    assert_eq!(request.link.address, "mailto:a@b.c");
}

#[test]
fn a_question_is_asked_once_for_a_click() {
    let mut desk = LinkDesk::new();
    let link = "https://example.org/?data=1";
    for _ in 0..2 {
        assert_eq!(desk.receive(guest(1), 0, link, Some(START), START), ANSWER_TAKEN);
    }
    assert_eq!(desk.receive(guest(2), 0, link, Some(START), START), ANSWER_TAKEN);
    assert_eq!(desk.take(START).unwrap().sender, guest(1));
    desk.asked(guest(1), START + S);
    // The second link of the first program is gone. The link of the other program waits.
    assert_eq!(desk.take(START).unwrap().sender, guest(2));
    assert!(desk.take(START).is_none());
    // The click before the question allows no new question.
    assert_eq!(desk.receive(guest(1), 0, link, Some(START), START + 2 * S), ANSWER_NOT_ALLOWED);
    assert_eq!(desk.receive(guest(1), 0, link, Some(START + 3 * S), START + 3 * S), ANSWER_TAKEN);
}

#[test]
fn an_answer_for_the_session_counts_for_one_sender_and_one_program() {
    let web = IntentTarget::Container { key: "a".into() };
    let other = IntentTarget::Container { key: "b".into() };
    let mut desk = LinkDesk::new();
    assert!(!desk.is_allowed(guest(1), &web));
    desk.allow(guest(1), web.clone());
    assert!(desk.is_allowed(guest(1), &web));
    assert!(!desk.is_allowed(guest(1), &other));
    // The next session of the same program has a new number.
    assert!(!desk.is_allowed(guest(2), &web));
}

#[test]
fn a_link_does_not_wait_for_long() {
    let mut desk = LinkDesk::new();
    let link = "https://example.org/";
    assert_eq!(desk.receive(guest(1), 0, link, Some(START), START), ANSWER_TAKEN);
    assert!(desk.take(START + LINK_WAIT_NS - 1).is_some());
    for n in 1..=4 {
        assert_eq!(desk.receive(guest(n), 0, link, Some(START), START), ANSWER_TAKEN);
    }
    let later = START + LINK_WAIT_NS;
    // The old links take no place from a new one.
    assert_eq!(desk.receive(guest(5), 0, link, Some(later), later), ANSWER_TAKEN);
    assert_eq!(desk.take(later).unwrap().sender, guest(5));
    assert!(desk.take(later).is_none());
}

#[test]
fn a_new_question_takes_no_answer_from_an_earlier_click() {
    let mut gate = AnswerGate::default();
    // The desktop drew the question late. The time starts after the first picture.
    assert!(!gate.turn(START) && !gate.is_open());
    assert!(!gate.turn(START + ANSWER_WAIT_NS - 1) && !gate.is_open());
    assert!(!gate.takes(START + ANSWER_WAIT_NS - 1));
    let free = START + ANSWER_WAIT_NS + 7;
    assert!(gate.turn(free) && gate.is_open());
    // The desktop draws the buttons again once.
    assert!(!gate.turn(free + 1) && gate.is_open());
    // This press began before the buttons were free. Its release can come later.
    assert!(!gate.takes(free - 1));
    assert!(gate.takes(free));
}
