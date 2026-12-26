// Differential parity, 0-allocation steady-state proofs, adversarial probes,
// and paired ABAB benchmarks for `files`, `notices`, `guest_request`,
// `guest_keyboard`, `home_mark`, `unsaved_files`, and `stick`.

use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use cranos_runtime::files::{
    BANK, Config, FRAME, KEY, MAX_FILE, MAX_FILES, PAGE, QUOTA, READ, SIZE, Volume, WRITE, header,
    header_into, header_matches,
};
use cranos_runtime::guest_keyboard::{
    Event, GuestKey, GuestKeyboard, GuestLayouts, Layouts, linux_code,
};
use cranos_runtime::guest_request::{
    ANSWER_NOT_ALLOWED, ANSWER_TAKEN, ANSWER_TOO_MANY, ANSWER_UNKNOWN, FIELD_ADDRESS, FIELD_LAUNCH,
    FIELD_PICTURE, FIELD_TEXT, FIELD_TITLE, Frame, KIND_LINK, KIND_NOTICE, KIND_NOTICE_ASK,
    KIND_NOTICE_BACK, Link, MAX_FRAME_BYTES, MAX_LINK_BYTES, link_page, link_page_into,
};
use cranos_runtime::home_mark::{
    CHECK_NS, Folder, Homes, Question, Save, Start, WATCH_NS, Watch, Watched, compared,
    compared_into,
};
use cranos_runtime::keyboard::{LEFT_DEAD_KEY, Layout, Modifiers};
use cranos_runtime::notices::{Door, MAX_TEXT_LETTERS, Request, age, age_into, plain, plain_into};
use cranos_runtime::stick::tidy_label_into;
use cranos_runtime::storage_rpc::{RpcTicket, VfsMessage};
use cranos_runtime::surface::Binding;
use cranos_runtime::unsaved_files::{EXT4_NAMES_AFTER, Loss, UnsavedFiles};
use cranos_runtime::vfs_bridge::{STATUS_EAGAIN, STATUS_ENOENT, STATUS_ESTALE, STATUS_OK};
use sha2::{Digest, Sha256};

struct CountingAlloc;

static TOTAL_ALLOCS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static COUNTING_DEPTH: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

// SAFETY: forwards directly to the system allocator and increments thread-local/global counters.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        let _ = TOTAL_ALLOCS.fetch_add(1, Ordering::Relaxed);
        COUNTING_DEPTH.with(|depth| {
            if depth.get() > 0 {
                THREAD_ALLOCS.with(|count| count.set(count.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        let _ = TOTAL_ALLOCS.fetch_add(1, Ordering::Relaxed);
        COUNTING_DEPTH.with(|depth| {
            if depth.get() > 0 {
                THREAD_ALLOCS.with(|count| count.set(count.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (usize, R) {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            COUNTING_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
        }
    }
    THREAD_ALLOCS.with(|count| count.set(0));
    COUNTING_DEPTH.with(|depth| depth.set(depth.get() + 1));
    let guard = Guard;
    let out = f();
    drop(guard);
    let allocs = THREAD_ALLOCS.with(|count| count.get());
    (allocs, out)
}

fn ref_tidy_label(label: &str) -> String {
    let hidden = |c: char| {
        c.is_control()
            || matches!(
                c,
                '\u{200B}'..='\u{200F}'
                    | '\u{202A}'..='\u{202E}'
                    | '\u{2060}'..='\u{2069}'
                    | '\u{FEFF}'
            )
    };
    let clean: String = label
        .chars()
        .map(|c| if hidden(c) { ' ' } else { c })
        .collect();
    clean
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(32)
        .collect()
}

type DecodedFields = Vec<(u16, Vec<u8>)>;

fn ref_frame_decode_bytes(raw: &[u8]) -> Result<(u16, u32, DecodedFields), &'static str> {
    let frame = Frame::decode(raw)?;
    Ok((frame.kind, frame.number, frame.fields))
}

#[test]
fn files_header_parity_and_zero_allocs() {
    let mut page = [0u8; PAGE];
    for fill in [0x00u8, 0x11, 0xA5, 0xFF] {
        let id = [fill; 16];
        let expected = header(&id);
        header_into(&id, &mut page);
        assert_eq!(&page[..], &expected[..]);
        assert!(header_matches(&page, &id));

        assert!(!header_matches(&page[..PAGE - 1], &id));
        let mut wrong_id = id;
        wrong_id[15] ^= 1;
        assert!(!header_matches(&page, &wrong_id));

        let mut tampered = page;
        tampered[40] = 1;
        assert!(!header_matches(&tampered, &id));

        let mut bad_crc = page;
        bad_crc[PAGE - 1] ^= 0x80;
        assert!(!header_matches(&bad_crc, &id));
    }

    let id = [0x42u8; 16];
    header_into(&id, &mut page);
    let (allocs, ok) = measure_allocs(|| {
        let mut all = true;
        for i in 0..5_000u32 {
            let mut cur_id = id;
            cur_id[0] = (i & 0xFF) as u8;
            header_into(&cur_id, &mut page);
            all &= header_matches(&page, &cur_id);
        }
        all
    });
    assert!(ok);
    assert_eq!(
        allocs, 0,
        "files header_into + header_matches must allocate 0 bytes"
    );

    struct MemDisk(Vec<u8>);
    impl Volume for MemDisk {
        fn read(&mut self, offset: usize, out: &mut [u8]) -> cranos_runtime::files::Result<()> {
            out.copy_from_slice(&self.0[offset..offset + out.len()]);
            Ok(())
        }
        fn write(&mut self, offset: usize, data: &[u8]) -> cranos_runtime::files::Result<()> {
            self.0[offset..offset + data.len()].copy_from_slice(data);
            Ok(())
        }
    }
    let code = b"test-app-binary";
    let cfg = Config::parse(&format!(
        "{}\n0 APP.ELF {:x}",
        "42".repeat(16),
        Sha256::digest(code)
    ))
    .unwrap();
    let ns = cfg.open("APP.ELF", code).unwrap();
    let mut disk = MemDisk(vec![0u8; SIZE]);
    disk.0[..PAGE].copy_from_slice(&page);
    header_into(&[0x42u8; 16], (&mut disk.0[..PAGE]).try_into().unwrap());
    let mut msg = vec![0u8; FRAME];
    msg[..5].copy_from_slice(b"state");
    msg[KEY..KEY + 9].copy_from_slice(b"saved-val");
    assert_eq!(ns.access(&mut disk, WRITE, 9, &mut msg), Ok(9));
    let mut rd = vec![0u8; FRAME];
    rd[..5].copy_from_slice(b"state");
    assert_eq!(ns.access(&mut disk, READ, 0, &mut rd), Ok(9));
    assert_eq!(&rd[KEY..KEY + 9], b"saved-val");
    let _ = (MAX_FILE, MAX_FILES, QUOTA, BANK);
}

#[test]
fn notices_parity_and_zero_allocs() {
    let mut buf = String::with_capacity(1024);
    let samples = [
        ("", 50, 1),
        ("  \u{202e}\u{7} \n ", 50, 2),
        (
            "New <b>mail</b> from <A href=\"https://evil.example\">Ann</a> &amp; Bob",
            100,
            4,
        ),
        ("one\n\ntwo\n\n\nthree\nfour", 50, 2),
        ("<b><i>nested</i></b> &lt;script&gt; <3 <custom>", 40, 1),
        ("abcdef", 6, 1),
        ("abcdefg", 6, 1),
        ("ééééééé", 6, 2),
        ("日本語のテスト文字列です", 5, 1),
        (
            "prefix\u{2066}hidden\u{2069}suffix\u{feff}\u{1b}[31m!",
            50,
            1,
        ),
    ];
    for (raw, max_l, max_lines) in samples {
        let expected = plain(raw, max_l, max_lines);
        plain_into(raw, max_l, max_lines, &mut buf);
        assert_eq!(buf, expected, "plain_into mismatch for {raw:?}");
    }
    let long = "x".repeat(20_000);
    plain_into(&long, MAX_TEXT_LETTERS, 8, &mut buf);
    assert_eq!(buf, plain(&long, MAX_TEXT_LETTERS, 8));

    let sec = 1_000_000_000u64;
    let min = 60 * sec;
    for (at, now) in [
        (10, 5),
        (5, 5),
        (5, 5 + 59 * sec),
        (5, 5 + min),
        (5, 5 + 59 * min),
        (5, 5 + 60 * min),
        (5, 5 + 23 * 60 * min),
        (5, 5 + 24 * 60 * min),
        (5, 5 + 49 * 60 * min),
        (0, u64::MAX),
    ] {
        let expected = age(at, now);
        age_into(at, now, &mut buf);
        assert_eq!(buf, expected);
    }

    // Differential Door::receive vs Door::receive_view parity across valid, invalid, malformed UTF-8, and rate limits.
    let guest = Binding {
        instance: 9,
        surface: 17,
    };
    let mut door_frame = Door::new();
    let mut door_view = Door::new();
    let frames = [
        Frame {
            kind: KIND_NOTICE_ASK,
            number: 0,
            fields: Vec::new(),
        },
        Frame {
            kind: KIND_LINK,
            number: 1,
            fields: Vec::new(),
        },
        Frame {
            kind: KIND_NOTICE,
            number: 1,
            fields: vec![
                (FIELD_TITLE, b"<b>Hello</b>".to_vec()),
                (FIELD_TEXT, b"Line 1\n&amp; Line 2".to_vec()),
                (FIELD_LAUNCH, 77u32.to_le_bytes().to_vec()),
                (FIELD_PICTURE, vec![1, 0, 1, 0, 10, 20, 30, 40]),
            ],
        },
        Frame {
            kind: KIND_NOTICE,
            number: 2,
            fields: vec![
                (FIELD_TITLE, vec![0xFF, 0xFE, b'A', b'B']),
                (FIELD_TEXT, b"Body \xF0\x9F\x98\x80".to_vec()),
            ],
        },
        Frame {
            kind: KIND_NOTICE,
            number: 3,
            fields: vec![
                (FIELD_TITLE, "\u{202e}\u{7}".into()),
                (FIELD_TEXT, "  \n ".into()),
            ],
        },
        Frame {
            kind: KIND_NOTICE,
            number: 4,
            fields: vec![(FIELD_TITLE, b"ok".to_vec()), (FIELD_LAUNCH, vec![1])],
        },
        Frame {
            kind: KIND_NOTICE_BACK,
            number: 1,
            fields: Vec::new(),
        },
    ];
    for (idx, frame) in frames.iter().enumerate() {
        let raw = frame.encode().unwrap();
        let view = Frame::parse_view(&raw).unwrap();
        let ts = (idx as u64) * sec;
        let a = door_frame.receive(guest, frame, ts);
        let b = door_view.receive_view(guest, &view, ts);
        assert_eq!(a, b, "Door answer mismatch at {idx}");
        assert_eq!(
            door_frame.take(),
            door_view.take(),
            "Door queued msg mismatch at {idx}"
        );
    }
    let ask_raw = Frame {
        kind: KIND_NOTICE_ASK,
        number: 0,
        fields: Vec::new(),
    }
    .encode()
    .unwrap();
    let take_back_raw = Frame {
        kind: KIND_NOTICE_BACK,
        number: 99,
        fields: Vec::new(),
    }
    .encode()
    .unwrap();
    let spam_raw = Frame {
        kind: KIND_NOTICE,
        number: 5,
        fields: vec![
            (FIELD_TITLE, b"Burst".to_vec()),
            (FIELD_TEXT, b"Test".to_vec()),
        ],
    }
    .encode()
    .unwrap();
    // Pre-warm waiting queue slots once; Door::take_back after limit checks must stay 0 alloc once sender exists.
    let mut steady_door = Door::new();
    let warm_view = Frame::parse_view(&spam_raw).unwrap();
    for _ in 0..8 {
        let _ = steady_door.receive_view(guest, &warm_view, sec);
    }
    let mut plain_buf = String::with_capacity(2048);
    let mut age_buf = String::with_capacity(64);
    let (allocs, count) = measure_allocs(|| {
        let mut ok_count = 0usize;
        let ask_view = Frame::parse_view(&ask_raw).unwrap();
        let back_view = Frame::parse_view(&take_back_raw).unwrap();
        for i in 0..5_000u64 {
            plain_into(
                "Hello <b>World</b> &amp; friends\nsecond line",
                100,
                4,
                &mut plain_buf,
            );
            age_into(5, 5 + (i % 4000) * 1_000_000_000, &mut age_buf);
            ok_count +=
                usize::from(steady_door.receive_view(guest, &ask_view, sec) == ANSWER_TAKEN);
            ok_count +=
                usize::from(steady_door.receive_view(guest, &warm_view, sec) == ANSWER_TOO_MANY);
            let _ = (steady_door.receive_view(guest, &back_view, sec) == ANSWER_TAKEN)
                .then(|| steady_door.take());
        }
        ok_count
    });
    assert_eq!(count, 10_000);
    let _ = (
        ANSWER_NOT_ALLOWED,
        ANSWER_UNKNOWN,
        Request::TakeBack { guest, number: 0 },
    );
    assert_eq!(
        allocs, 0,
        "steady-state notices hot paths must allocate 0 bytes"
    );
}

#[test]
fn guest_request_frame_link_parity_and_zero_allocs() {
    // <= 8 fields AND > 8 fields (overflow vector path).
    let mut many_fields = Vec::new();
    for tag in 1..=12u16 {
        many_fields.push((tag, vec![tag as u8; 8]));
    }
    let big_frame = Frame {
        kind: KIND_NOTICE,
        number: 0x1234_5678,
        fields: many_fields,
    };
    let big_raw = big_frame.encode().unwrap();
    let big_view = Frame::parse_view(&big_raw).unwrap();
    assert_eq!(big_view.kind, big_frame.kind);
    assert_eq!(big_view.number, big_frame.number);
    assert_eq!(big_view.fields_len(), 12);
    for (tag, bytes) in &big_frame.fields {
        assert_eq!(big_view.bytes(*tag), Some(bytes.as_slice()));
    }
    let mut enc_buf = Vec::new();
    big_frame.encode_into(&mut enc_buf).unwrap();
    assert_eq!(enc_buf, big_raw);

    let small_frame = Frame {
        kind: KIND_LINK,
        number: 7,
        fields: vec![
            (FIELD_ADDRESS, b"https://example.org/watch?v=1&t=2".to_vec()),
            (FIELD_LAUNCH, 9u32.to_le_bytes().to_vec()),
        ],
    };
    let small_raw = small_frame.encode().unwrap();
    let (_, _, decoded_fields) = ref_frame_decode_bytes(&small_raw).unwrap();
    assert_eq!(decoded_fields, small_frame.fields);

    // Link::parse and link_page_into parity across web & multi-recipient mail links.
    let link_cases = [
        ("https://example.org/path?a=1&b=2", "example.org"),
        (
            "HTTPS://user@Host.Example:8443/a?b=it's&c=\"`<>\\#d",
            "Host.Example:8443",
        ),
        (
            "MAILTO:a@x.example,b@x.example?cc=c@x.example%3Bd@x.example&Bcc=e@x.example&body=h%0Ai",
            "a@x.example and 4 more",
        ),
        (
            "mailto:?to=single%40example.org&subject=hi",
            "single@example.org",
        ),
        ("mailto:?subject=empty", "a mail without a receiver"),
    ];
    let mut page_buf = String::with_capacity(512);
    for (input, expected_place) in link_cases {
        let parsed = Link::parse(input).unwrap();
        assert_eq!(parsed.place, expected_place, "{input}");
        link_page_into(&parsed, &mut page_buf);
        assert_eq!(
            page_buf,
            link_page(&parsed),
            "link_page mismatch for {input}"
        );
    }

    let sample_link = Link::parse("https://example.org/search?q=cranos&page=1&sort=fast").unwrap();
    let no_amp_link = Link::parse("https://example.org/clean/path").unwrap();
    small_frame.encode_into(&mut enc_buf).unwrap();
    link_page_into(&sample_link, &mut page_buf);

    let (allocs, total) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..5_000usize {
            let view = Frame::parse_view(&small_raw).unwrap();
            acc += view.bytes(FIELD_ADDRESS).map_or(0, |b| b.len());
            small_frame.encode_into(&mut enc_buf).unwrap();
            acc += enc_buf.len();
            let link = if i & 1 == 0 {
                &sample_link
            } else {
                &no_amp_link
            };
            link_page_into(link, &mut page_buf);
            acc += page_buf.len();
        }
        acc
    });
    assert!(total > 0);
    assert_eq!(
        allocs, 0,
        "Frame::parse_view/encode_into and link_page_into must allocate 0 bytes"
    );
    let _ = (MAX_FRAME_BYTES, MAX_LINK_BYTES);
}

#[test]
fn guest_keyboard_parity_copy_and_zero_allocs() {
    let us = Layout::find("us").unwrap();
    let ru = Layout::find("ru").unwrap();
    let ua = Layout::find("ua").unwrap();
    let de = Layout::find("de").unwrap();
    let fr = Layout::find("fr").unwrap();
    let es = Layout::find("es").unwrap();

    // Test >4 layouts does not panic or corrupt bits in Layouts::words().
    let five = [ru, ua, de, fr, es];
    let l5 = Layouts::new(&five, de, true);
    let (_, w1) = l5.words();
    assert_eq!(l5.words(), Layouts::new(&five[..4], de, true).words());
    assert_eq!(w1 >> 20, 0);
    // 5th layout outside the 4-slot guest array falls back to single active layout cleanly.
    assert_eq!(
        Layouts::new(&five, es, false).words(),
        Layouts::new(&[es], es, false).words()
    );

    // 4 non-latin layouts without room for US stays bounded without panic.
    let four_non_latin = [ru, ua, ru, ua];
    let l_full = Layouts::new(&four_non_latin, ua, false);
    assert_eq!((l_full.words().0 >> 20) & 3, 1);

    let list_us_ru = [us, ru];
    let lay_us = Layouts::new(&list_us_ru, us, false);
    let lay_ru = Layouts::new(&list_us_ru, ru, false);
    let lay_de = Layouts::new(&[us, de], de, true);
    let lay_fr = Layouts::new(&[fr], fr, false);

    let make_key = |usage, mods, us_code, text, layouts: Layouts| GuestKey {
        usage,
        repeat: false,
        modifiers: Modifiers(mods),
        text,
        us_code,
        us_modifiers: [
            Modifiers(mods).shift(),
            Modifiers(mods).ctrl(),
            Modifiers(mods).left_alt(),
        ],
        layouts,
    };

    for kind in [GuestLayouts::Us, GuestLayouts::Own, GuestLayouts::Desktop] {
        let mut kb_alloc = GuestKeyboard::new(kind);
        let mut kb_into = GuestKeyboard::new(kind);
        kb_alloc.share();
        kb_into.share();
        assert_eq!(kb_alloc.focus(&lay_us), kb_into.focus(&lay_us));

        let mut ev_buf: Vec<Event> = Vec::with_capacity(16);
        let sequence = [
            make_key(0x04, 0, Some(30), None, lay_us),
            make_key(0x04, 0x02, Some(30), None, lay_ru),
            make_key(0x06, 0x01, Some(46), None, lay_de),
            make_key(0, 0, Some(2), Some('1'), lay_fr),
            make_key(0, 0, None, Some('я'), lay_ru),
            make_key(LEFT_DEAD_KEY, 0, Some(7), None, lay_de),
        ];
        for key in &sequence {
            let expected = kb_alloc.press(key);
            kb_into.press_into(key, &mut ev_buf);
            assert_eq!(ev_buf, expected, "press parity failed for kind {kind:?}");

            let held = kb_alloc.hold(Modifiers(0x03), true);
            kb_into.hold_into(Modifiers(0x03), true, &mut ev_buf);
            assert_eq!(ev_buf, held);

            let released = kb_alloc.release(key.id());
            kb_into.release_into(key.id(), &mut ev_buf);
            assert_eq!(ev_buf, released);
        }
        kb_alloc.blur();
        kb_into.blur();
        assert_eq!(kb_alloc.focus(&lay_ru), kb_into.focus(&lay_ru));
    }

    // Zero-allocation steady state proof across press_into, hold_into, release_into, focus, blur.
    let mut kb = GuestKeyboard::new(GuestLayouts::Desktop);
    kb.share();
    let k_a = make_key(0x04, 0x02, Some(30), None, lay_us);
    let k_c = make_key(0x06, 0x01, Some(46), None, lay_ru);
    let mut out = Vec::with_capacity(16);
    // Warm the single held Vec capacity to hold 2 keys simultaneously.
    kb.press_into(&k_a, &mut out);
    kb.press_into(&k_c, &mut out);
    kb.blur();
    let _ = kb.focus(&lay_us);

    let (allocs, emitted) = measure_allocs(|| {
        let mut events = 0usize;
        for i in 0..5_000u32 {
            let l = if i & 1 == 0 { lay_us } else { lay_ru };
            let _ = kb.focus(&l);
            let k = if i & 1 == 0 { &k_a } else { &k_c };
            kb.press_into(k, &mut out);
            events += out.len();
            kb.hold_into(Modifiers((i & 7) as u8), i & 2 == 0, &mut out);
            events += out.len();
            kb.release_into(k.id(), &mut out);
            events += out.len();
            kb.blur();
        }
        events
    });
    assert!(emitted > 0);
    assert!(linux_code(0x04).is_some());
    assert_eq!(
        allocs, 0,
        "steady-state guest_keyboard cycle must allocate 0 bytes"
    );
}

#[test]
fn home_mark_unsaved_files_and_stick_parity_and_zero_allocs() {
    // 1. home_mark parity + zero allocs.
    let mut out = String::with_capacity(256);
    for (state, expected) in [
        (Start::Continue(1), None),
        (Start::New, None),
        (Start::Changed, Start::Changed.notice("Mail")),
        (Start::Stale, Start::Stale.notice("Mail")),
        (Start::Unknown, Start::Unknown.notice("Mail")),
    ] {
        let ok = state.notice_into("Mail", &mut out);
        assert_eq!(ok.then(|| out.clone()), expected);
    }
    let reply = VfsMessage {
        status: STATUS_OK,
        arg0: 412_900,
        arg1: 30_002,
        aux0: 0,
        aux1: 0,
        payload: Vec::new(),
    };
    assert!(compared_into("Mail", &reply, &mut out));
    assert_eq!(Some(out.as_str()), compared("Mail", &reply).as_deref());
    let empty_reply = VfsMessage {
        status: STATUS_OK,
        arg0: 100,
        arg1: 0,
        aux0: 0,
        aux1: 0,
        payload: Vec::new(),
    };
    assert!(!compared_into("Mail", &empty_reply, &mut out));

    let mut q_ref = Question::new(10);
    let mut q_into = Question::new(10);
    assert!(!q_into.notice_into("Editor", 10 + CHECK_NS - 1, &mut out));
    assert_eq!(q_ref.notice("Editor", 10 + CHECK_NS - 1), None);
    assert!(q_into.notice_into("Editor", 10 + CHECK_NS, &mut out));
    assert_eq!(Some(out.clone()), q_ref.notice("Editor", 10 + CHECK_NS));
    assert!(!q_into.notice_into("Editor", u64::MAX, &mut out));

    let binding = Binding {
        instance: 5,
        surface: 50,
    };
    let close = Save {
        surface: 50,
        exit_after: true,
    };
    let mut homes_a = Homes::new();
    homes_a.open(
        binding,
        Folder {
            vol: "vol0".into(),
            path: "/vol0/h/app".into(),
        },
        true,
    );
    let Watch::Send(_) = homes_a.watch(close, 99) else {
        panic!("expected Watch::Send")
    };
    homes_a.sent(close, 99, RpcTicket(1), 0);
    let mut homes_b = Homes::new();
    homes_b.open(
        binding,
        Folder {
            vol: "vol0".into(),
            path: "/vol0/h/app".into(),
        },
        true,
    );
    let Watch::Send(_) = homes_b.watch(close, 99) else {
        panic!("expected Watch::Send")
    };
    homes_b.sent(close, 99, RpcTicket(1), 0);
    let expected_ends = homes_a.poll(WATCH_NS, |_| Some(STATUS_OK));
    let mut ends_buf: Vec<Watched> = Vec::with_capacity(8);
    homes_b.poll_into(WATCH_NS, |_| Some(STATUS_OK), &mut ends_buf);
    assert_eq!(ends_buf, expected_ends);

    // 2. unsaved_files parity + >128 distinct guests overflow path for stack `last` array.
    let mut uf = UnsavedFiles::new();
    for i in 1..=140u64 {
        let g = Binding {
            instance: i,
            surface: i + 1000,
        };
        uf.changed(g, "vol0", "/home/doc.tmp", 100);
        uf.moved(
            g,
            "vol0",
            "/home/doc.tmp",
            "/home/doc.txt",
            101,
            EXT4_NAMES_AFTER,
        );
    }
    let mut nameless = Vec::with_capacity(200);
    uf.nameless_into(&mut nameless);
    assert_eq!(nameless.len(), 140);
    assert_eq!(nameless, uf.nameless());
    let mut lost_buf: Vec<Loss> = Vec::with_capacity(200);
    uf.take_lost_into(|vol| (vol == "vol0").then_some(102), &mut lost_buf);
    assert_eq!(lost_buf.len(), 140);
    assert!(lost_buf.iter().all(|l| l.path == "/home/doc.txt"));

    // 3. stick tidy_label_into differential parity across tricky edge strings.
    let mut tidy_buf = String::with_capacity(128);
    let labels = [
        "",
        "   ",
        "HOLIDAY 26   ",
        "\r\n\t\u{202e}My\u{200b}  USB\u{feff}\u{7}Drive\u{2066}26  ",
        "Фото 2026 — Архив",
        "1234567890123456789012345678901 2",
        "12345678901234567890123456789012 345",
        "12345678901234567890123456789012345",
        "  a   \n  b \t c   d  ",
        "日本語ラベル🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉🎉",
    ];
    for label in labels {
        let expected = ref_tidy_label(label);
        tidy_label_into(label, &mut tidy_buf);
        assert_eq!(tidy_buf, expected, "tidy_label_into mismatch for {label:?}");
    }

    // Zero-alloc steady-state proof for home_mark + unsaved_files + stick.
    let g_warm = Binding {
        instance: 1,
        surface: 10,
    };
    let mut uf_warm = UnsavedFiles::new();
    uf_warm.changed(g_warm, "vol0", "/very/long/preallocated/file/path_a", 10);
    uf_warm.name(g_warm, "Editor");
    let _ = (STATUS_EAGAIN, STATUS_ENOENT, STATUS_ESTALE);
    let (allocs, total) = measure_allocs(|| {
        let mut count = 0usize;
        for i in 0..5_000u64 {
            let _ = Start::Changed.notice_into("Text Editor", &mut out);
            count += out.len();
            let _ = compared_into("Mail", &reply, &mut out);
            count += out.len();
            homes_b.poll_into(WATCH_NS, |_| None, &mut ends_buf);
            count += ends_buf.len();
            uf_warm.changed(
                g_warm,
                "vol0",
                "/very/long/preallocated/file/path_a",
                20 + i as u32,
            );
            uf_warm.nameless_into(&mut nameless);
            uf_warm.take_lost_into(|_| None, &mut lost_buf);
            tidy_label_into("  USB\u{202e}\tDrive  2026  ", &mut tidy_buf);
            count += tidy_buf.len();
        }
        count
    });
    assert!(total > 0);
    assert_eq!(
        allocs, 0,
        "steady-state home_mark/unsaved_files/stick hot paths must allocate 0 bytes"
    );
}

#[test]
fn adversarial_malformed_inputs_never_panic() {
    let mut seed = 0x517c_c1b7_2722_0a95u64;
    let mut next_u64 = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };

    let mut frame_buf = [0u8; 256];
    let mut link_out = String::with_capacity(512);
    let mut plain_out = String::with_capacity(512);
    let mut tidy_out = String::with_capacity(128);
    let mut page_buf = [0u8; PAGE];

    // 600 adversarial malformed inputs across Frame, Link, plain_into, tidy_label_into, header_matches.
    for round in 0..600usize {
        for b in &mut frame_buf {
            *b = (next_u64() >> 56) as u8;
        }
        if round % 3 == 0 {
            frame_buf[..4].copy_from_slice(b"GRQ1");
        }
        let len = (round % 256).max(1);
        let slice = &frame_buf[..len];
        let _ = Frame::parse_view(slice);
        let _ = Frame::decode(slice);

        let host_char = if round % 5 == 0 { '\\' } else { 'a' };
        let link_str = format!(
            "https://u@{host_char}.example/{round}?x=1&y={}",
            "\x1b".repeat(round % 3)
        );
        if let Ok(parsed) = Link::parse(&link_str) {
            link_page_into(&parsed, &mut link_out);
            assert!(!link_out.contains("<script"));
        }

        let s = String::from_utf8_lossy(slice);
        plain_into(&s, 64, 4, &mut plain_out);
        assert!(plain_out.chars().count() <= 65);

        tidy_label_into(&s, &mut tidy_out);
        assert!(tidy_out.chars().count() <= 32);

        header_into(&[round as u8; 16], &mut page_buf);
        page_buf[(round * 37) % PAGE] ^= 0xFF;
        assert!(!header_matches(&page_buf, &[round as u8; 16]));
    }
}

#[test]
#[ignore]
fn bench_rt_files_notices_guest_hotpaths() {
    use std::hint::black_box;

    fn run_paired<A, B>(
        iters: usize,
        mut a_op: impl FnMut() -> A,
        mut b_op: impl FnMut() -> B,
    ) -> (f64, f64) {
        let mut a_ns = 0.0f64;
        let mut b_ns = 0.0f64;
        for _ in 0..2 {
            let t0 = Instant::now();
            for _ in 0..iters {
                black_box(a_op());
            }
            a_ns += t0.elapsed().as_nanos() as f64;

            let t1 = Instant::now();
            for _ in 0..iters {
                black_box(b_op());
            }
            b_ns += t1.elapsed().as_nanos() as f64;
        }
        let denom = (iters * 2) as f64;
        (a_ns / denom, b_ns / denom)
    }

    let id = [0x5Au8; 16];
    let mut page = [0u8; PAGE];
    header_into(&id, &mut page);
    let expected_hdr = header(&id);
    let (hv_old, hv_new) = run_paired(
        20_000,
        || expected_hdr.as_slice() == header(black_box(&id)).as_slice(),
        || header_matches(black_box(&page), black_box(&id)),
    );

    let mut plain_buf = String::with_capacity(512);
    let text = "<b>Incoming</b> notice &amp; status update with <a href=\"https://example.org\">link</a> and more text";
    let (p_old, p_new) = run_paired(
        40_000,
        || plain(black_box(text), 120, 4),
        || plain_into(black_box(text), 120, 4, &mut plain_buf),
    );

    let mut age_buf = String::with_capacity(32);
    let (age_old, age_new) = run_paired(
        80_000,
        || age(black_box(5), black_box(5 + 42 * 60_000_000_000)),
        || {
            age_into(
                black_box(5),
                black_box(5 + 42 * 60_000_000_000),
                &mut age_buf,
            )
        },
    );

    let raw_frame = Frame {
        kind: KIND_NOTICE,
        number: 42,
        fields: vec![
            (FIELD_TITLE, b"Build complete".to_vec()),
            (FIELD_TEXT, b"All crates compiled in 1.2s".to_vec()),
            (FIELD_LAUNCH, 3u32.to_le_bytes().to_vec()),
        ],
    }
    .encode()
    .unwrap();
    let (f_old, f_new) = run_paired(
        80_000,
        || Frame::decode(black_box(&raw_frame)).unwrap().fields.len(),
        || {
            Frame::parse_view(black_box(&raw_frame))
                .unwrap()
                .fields_len()
        },
    );

    let link = Link::parse("https://example.org/docs/guide.html").unwrap();
    let mut page_out = String::with_capacity(512);
    let (lp_old, lp_new) = run_paired(
        40_000,
        || link_page(black_box(&link)),
        || link_page_into(black_box(&link), &mut page_out),
    );

    let us = Layout::find("us").unwrap();
    let ru = Layout::find("ru").unwrap();
    let lay = Layouts::new(&[us, ru], ru, false);
    let k = GuestKey {
        usage: 0x04,
        repeat: false,
        modifiers: Modifiers(0x02),
        text: None,
        us_code: Some(30),
        us_modifiers: [true, false, false],
        layouts: lay,
    };
    let mut kb_a = GuestKeyboard::new(GuestLayouts::Desktop);
    let mut kb_b = GuestKeyboard::new(GuestLayouts::Desktop);
    kb_a.share();
    kb_b.share();
    let mut ev_buf = Vec::with_capacity(16);
    let (kb_old, kb_new) = run_paired(
        40_000,
        || {
            let e1 = kb_a.press(black_box(&k));
            let e2 = kb_a.release(30);
            e1.len() + e2.len()
        },
        || {
            kb_b.press_into(black_box(&k), &mut ev_buf);
            let n = ev_buf.len();
            kb_b.release_into(30, &mut ev_buf);
            n + ev_buf.len()
        },
    );

    let mut cmp_buf = String::with_capacity(128);
    let vfs_msg = VfsMessage {
        status: STATUS_OK,
        arg0: 412_900,
        arg1: 30_002,
        aux0: 0,
        aux1: 0,
        payload: Vec::new(),
    };
    let (hm_old, hm_new) = run_paired(
        80_000,
        || compared(black_box("Mail"), black_box(&vfs_msg)),
        || compared_into(black_box("Mail"), black_box(&vfs_msg), &mut cmp_buf),
    );

    let mut tidy_buf = String::with_capacity(64);
    let raw_label = "\r\n  HOLIDAY\u{202e}  2026 \t Backup  ";
    let (st_old, st_new) = run_paired(
        80_000,
        || ref_tidy_label(black_box(raw_label)),
        || tidy_label_into(black_box(raw_label), &mut tidy_buf),
    );

    println!(
        "ABAB_BENCH files_header_verify_old={hv_old:.1}ns new={hv_new:.1}ns speedup={:.2}x",
        hv_old / hv_new
    );
    println!(
        "ABAB_BENCH notices_plain_old={p_old:.1}ns new={p_new:.1}ns speedup={:.2}x",
        p_old / p_new
    );
    println!(
        "ABAB_BENCH notices_age_old={age_old:.1}ns new={age_new:.1}ns speedup={:.2}x",
        age_old / age_new
    );
    println!(
        "ABAB_BENCH guest_frame_old={f_old:.1}ns new={f_new:.1}ns speedup={:.2}x",
        f_old / f_new
    );
    println!(
        "ABAB_BENCH link_page_old={lp_old:.1}ns new={lp_new:.1}ns speedup={:.2}x",
        lp_old / lp_new
    );
    println!(
        "ABAB_BENCH guest_kbd_old={kb_old:.1}ns new={kb_new:.1}ns speedup={:.2}x",
        kb_old / kb_new
    );
    println!(
        "ABAB_BENCH home_mark_cmp_old={hm_old:.1}ns new={hm_new:.1}ns speedup={:.2}x",
        hm_old / hm_new
    );
    println!(
        "ABAB_BENCH stick_tidy_old={st_old:.1}ns new={st_new:.1}ns speedup={:.2}x",
        st_old / st_new
    );
}
