use cranos_runtime::interactive::{Clock, Program, State};

#[test]
fn delayed_ticks_pause_resume_and_failed_action_do_not_lose_time() {
    let mut clock = Clock::default();
    let toggle = |s: State| {
        Ok::<_, ()>(State {
            running: !s.running,
            ..s
        })
    };
    clock.press(100, toggle).unwrap();
    assert_eq!(clock.read(1600).ms, 1500);
    assert!(clock.press(1900, |_| Err("trap")).is_err());
    clock.press(2250, toggle).unwrap();
    assert_eq!(clock.read(9000).ms, 2150);
    clock.press(10000, toggle).unwrap();
    assert_eq!(clock.read(11008).time(), "00:00:03.15");
    assert_eq!(clock.read(11008).ms, 3158);
}

#[test]
fn result_fields_are_disjoint_and_tagged() {
    let word = (5 << 61) | (1 << 60) | (99 << 40) | 90061003;
    let s = State::decode(word).unwrap();
    assert_eq!(
        s,
        State {
            ms: 90061003,
            count: 99,
            running: true
        }
    );
    assert_eq!(s.time(), "25:01:01.00");
    assert!(State::decode(0).is_err());
    assert!(State::decode(u64::MAX).is_err());
}

#[test]
fn preview_checks_every_button_on_copies_including_the_live_snapshot() {
    let p = Program::parse("Match", "Point: count+=1;\nClear: count=0;", "Goals").unwrap();
    let original = State {
        count: 99,
        ms: 123,
        running: true,
    };
    let action = |b, mut s: State| {
        match b {
            1 => s.count += 1,
            2 => s.count = 0,
            _ => {}
        }
        Ok(s)
    };
    p.preview(original, action).unwrap();
    assert!(
        p.preview(original, |_, s| Ok(s))
            .unwrap_err()
            .contains("no effect")
    );
    assert!(
        p.preview(original, |b, s| if b == 2 && s == original {
            Err("failed".into())
        } else {
            action(b, s)
        })
        .unwrap_err()
        .contains("Clear")
    );
    assert!(p.preview(original, |b, s| action(b.max(1), s)).is_err());
    assert_eq!(original.count, 99);
}

#[test]
fn reject_ambiguous_buttons_and_oversize_source() {
    for text in [
        "",
        "Go:",
        "Point",
        "Go: a\ngo: b",
        "A: x\nB: y\nC: z\nD: n\nE: m",
    ] {
        assert!(Program::parse("A", text, "").is_err());
    }
    assert!(Program::parse("X", &format!("Add: {}", "x".repeat(1536)), "").is_err());
    assert!(Program::parse("", "Go: running=true;", "").is_err());
}

#[test]
fn preview_detects_laps_left_behind_even_before_the_first_lap() {
    let p = Program::parse("Timer", "Reset: running=false; ms=0;", "").unwrap();
    let partial = |key, state: State| {
        Ok(if key == 0 {
            state
        } else {
            State {
                count: state.count,
                ..State::default()
            }
        })
    };
    assert!(
        p.preview(State::default(), partial)
            .unwrap_err()
            .contains("Reset left state behind")
    );
    p.preview(State::default(), |key, s| {
        Ok(if key == 0 { s } else { State::default() })
    })
    .unwrap();
}
