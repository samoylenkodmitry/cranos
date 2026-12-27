use cranos_runtime::time_zone::{ClockStyle, DateTime, Month, Rule, Zone, file_date, offset_text};

fn utc(year: i32, month: u8, day: u8, hour: i64, minute: i64) -> i64 {
    let mut at = 0;
    for y in 1970..year {
        at += (1..=12)
            .map(|month| i64::from(Month { year: y, month }.days()))
            .sum::<i64>();
    }
    at += (1..month)
        .map(|month| i64::from(Month { year, month }.days()))
        .sum::<i64>();
    (at + i64::from(day) - 1) * 86_400 + hour * 3600 + minute * 60
}

#[test]
fn the_clock_changes_at_the_right_second() {
    // Zone, first second of the new offset in UTC, offset before and after in minutes.
    for (name, at, before, after) in [
        ("Europe/Paris", utc(2027, 3, 28, 1, 0), 60, 120),
        ("Europe/Paris", utc(2027, 10, 31, 1, 0), 120, 60),
        ("Europe/London", utc(2027, 3, 28, 1, 0), 0, 60),
        ("Europe/Kyiv", utc(2027, 10, 31, 1, 0), 180, 120),
        ("America/New_York", utc(2027, 3, 14, 7, 0), -300, -240),
        ("America/New_York", utc(2027, 11, 7, 6, 0), -240, -300),
        ("America/St_Johns", utc(2027, 3, 14, 5, 30), -210, -150),
        ("Australia/Sydney", utc(2027, 4, 3, 16, 0), 660, 600),
        ("Australia/Sydney", utc(2027, 10, 2, 16, 0), 600, 660),
        ("Australia/Lord_Howe", utc(2027, 10, 2, 15, 30), 630, 660),
        ("Pacific/Chatham", utc(2027, 9, 25, 14, 0), 765, 825),
        ("America/Nuuk", utc(2027, 3, 28, 1, 0), -120, -60),
        ("America/Santiago", utc(2027, 9, 5, 4, 0), -240, -180),
        ("Africa/Cairo", utc(2027, 10, 28, 21, 0), 180, 120),
    ] {
        let zone = Zone::find(name).unwrap();
        assert_eq!(
            (zone.offset(at - 1) / 60, zone.offset(at) / 60),
            (before, after),
            "{name}"
        );
    }
    for (name, minutes) in [
        ("Asia/Kolkata", 330),
        ("Asia/Kathmandu", 345),
        ("America/Sao_Paulo", -180),
        ("UTC", 0),
    ] {
        let zone = Zone::find(name).unwrap();
        assert!(
            (0..36).all(|n| zone.offset(utc(2027, 1, 1, 0, 0) + n * 20 * 86_400) == minutes * 60),
            "{name}"
        );
    }
    // Cuba keeps its summer time in the winter of 2026. One year later it follows its rule.
    let havana = Zone::find("America/Havana").unwrap();
    assert_eq!(
        [utc(2026, 12, 23, 0, 0), utc(2027, 3, 14, 5, 0) - 1].map(|at| havana.offset(at)),
        [-14_400; 2]
    );
    assert_eq!(
        [utc(2027, 7, 1, 0, 0), utc(2027, 12, 23, 0, 0)].map(|at| havana.offset(at)),
        [-14_400, -18_000]
    );
    // A file from January 2026 keeps its time after Vancouver ended the change of the clock.
    let vancouver = Zone::find("America/Vancouver").unwrap();
    let times = [
        utc(2025, 7, 1, 0, 0),
        utc(2026, 1, 15, 0, 0),
        utc(2026, 7, 1, 0, 0),
        utc(2026, 12, 23, 0, 0),
    ];
    assert_eq!(
        times.map(|at| vancouver.offset(at) / 3600),
        [-7, -8, -7, -7]
    );
    // The change is on a Sunday that follows the fourth Thursday, 50 hours after its midnight.
    let gaza = Rule::parse("EET-2EEST,M3.4.4/50,M10.4.4/50").unwrap();
    assert_eq!(
        (
            gaza.offset(utc(2027, 3, 27, 0, 0) - 1),
            gaza.offset(utc(2027, 3, 27, 0, 0))
        ),
        (7200, 10_800)
    );
}

#[test]
fn a_damaged_rule_gives_no_zone() {
    for bad in [
        "",
        "CET",
        "-1",
        "CET-1CEST",
        "CET-1CEST,M3.5.0",
        "CET-1CEST,M13.5.0,M10.5.0",
        "CET-1CEST,M3.6.0,M10.5.0",
        "CET-1CEST,M3.0.0,M10.5.0",
        "CET-1CEST,M3.5.7,M10.5.0",
        "CET-1CEST,J60,J300",
        "<+05-5",
        "CET-1CEST,M3.5.0,M10.5.0,",
        "CET-x",
        "CET-1:",
        "CET-999",
        "CET-1CEST,M3.5,M10.5.0",
    ] {
        assert_eq!(Rule::parse(bad), None, "{bad}");
    }
}

#[test]
fn every_zone_has_a_rule_and_one_name() {
    let zones: Vec<_> = Zone::all().collect();
    assert!(zones.len() > 400, "{}", zones.len());
    for zone in &zones {
        assert_eq!(Zone::find(zone.name()), Some(*zone));
        assert!(!zone.city().contains(['_', '/']) && !zone.city().is_empty());
        assert!(
            zone.name()
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'_' | b'-' | b'+'))
        );
    }
    let names = |name: &str| {
        Zone::find(name)
            .map(|zone| (zone.region(), zone.city()))
            .unwrap()
    };
    assert_eq!(names("America/New_York"), ("America", "New York".into()));
    assert_eq!(
        names("America/North_Dakota/Center"),
        ("America", "Center, North Dakota".into())
    );
    assert_eq!(names("UTC"), ("UTC", "UTC".into()));
}

#[test]
fn the_link_of_a_linux_system_names_the_zone() {
    let zone = |path: &str| Zone::from_link(path).map(Zone::name);
    assert_eq!(zone("/usr/share/zoneinfo/Asia/Tokyo"), Some("Asia/Tokyo"));
    assert_eq!(
        zone("../usr/share/zoneinfo/posix/America/Lima"),
        Some("America/Lima")
    );
    // A system keeps the name that its owner chose once.
    for (old, name) in [
        ("Asia/Calcutta", "Asia/Kolkata"),
        ("Europe/Kiev", "Europe/Kyiv"),
        ("US/Eastern", "America/New_York"),
        ("Etc/UTC", "UTC"),
        ("GMT", "UTC"),
        ("Asia/Istanbul", "Europe/Istanbul"),
    ] {
        assert_eq!(zone(&format!("../usr/share/zoneinfo/{old}")), Some(name));
    }
    // A copied file and a damaged link give no answer. The user chooses then.
    for path in [
        "/etc/localtime",
        "",
        "/usr/share/zoneinfo/",
        "/usr/share/zoneinfo/Mars/Base",
        "Asia/Tokyo",
    ] {
        assert_eq!(zone(path), None, "{path}");
    }
}

#[test]
fn dates_and_times_have_the_right_text() {
    let date = |at| DateTime::from_unix(at);
    for (at, short) in [
        (utc(2026, 12, 23, 12, 0), "Wed Dec 23"),
        (utc(2024, 2, 29, 0, 0), "Thu Feb 29"),
        (utc(2024, 3, 1, 0, 0), "Fri Mar 1"),
        (utc(2000, 1, 1, 0, 0), "Sat Jan 1"),
        (utc(2100, 3, 1, 23, 59), "Mon Mar 1"),
        (0, "Thu Jan 1"),
        (-1, "Wed Dec 31"),
    ] {
        assert_eq!(date(at).short_date(), short);
    }
    assert_eq!(date(-1).year, 1969);
    assert_eq!(
        date(utc(2026, 12, 23, 0, 0)).long_date(),
        "Wednesday, December 23"
    );

    let text = |hour, minute| {
        let at = date(utc(2026, 1, 1, hour, minute));
        [ClockStyle::Hours24.time(&at), ClockStyle::Hours12.time(&at)]
    };
    assert_eq!(text(0, 5), ["00:05", "12:05 AM"]);
    assert_eq!(text(9, 41), ["09:41", "9:41 AM"]);
    assert_eq!(text(12, 0), ["12:00", "12:00 PM"]);
    assert_eq!(text(23, 59), ["23:59", "11:59 PM"]);

    for (seconds, text) in [
        (0, "UTC"),
        (3600, "UTC+1"),
        (-12_600, "UTC-3:30"),
        (20_700, "UTC+5:45"),
        (-1800, "UTC-0:30"),
    ] {
        assert_eq!(offset_text(seconds), text);
    }
}

#[test]
fn a_file_date_uses_the_day_of_the_zone() {
    let tokyo = Zone::find("Asia/Tokyo").unwrap();
    let now = utc(2026, 12, 23, 16, 0); // One o'clock on December 24 in Tokyo.
    let text = |at, zone| file_date(at, now, zone, ClockStyle::Hours24);
    assert_eq!(text(now - 1800, tokyo), "Today, 00:30");
    assert_eq!(text(now - 7200, tokyo), "Yesterday, 23:00");
    assert_eq!(text(now - 7200, Zone::UTC), "Today, 14:00");
    assert_eq!(text(utc(2025, 12, 3, 5, 5), tokyo), "Dec 3, 2025, 14:05");
    // A clock that was wrong can give a file a date in the future.
    assert_eq!(text(now + 86_400, tokyo), "Dec 25, 2026, 01:00");
}

#[test]
fn a_month_page_starts_on_monday() {
    let page = |year, month| (Month { year, month }.lead(), Month { year, month }.days());
    assert_eq!(page(2026, 12), (1, 31)); // Tuesday
    assert_eq!(page(2026, 2), (6, 28)); // Sunday
    assert_eq!(page(2027, 2), (0, 28)); // Monday
    assert_eq!(page(2028, 2), (1, 29));
    let december = Month {
        year: 2026,
        month: 12,
    };
    assert_eq!(
        december.next(),
        Month {
            year: 2027,
            month: 1
        }
    );
    assert_eq!(december.next().previous(), december);
    assert_eq!(december.title(), "December 2026");
}
