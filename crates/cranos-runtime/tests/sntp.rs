use cranos_runtime::sntp::{
    DEFAULT_PORT, Judge, NetworkClock, NtpTarget, PACKET_LEN, RESYNC_INTERVAL_NS, SntpError,
    SntpSample, SntpSchedule, Verdict, build_request, ntp_to_unix_ns, parse_net_cfg_ntp,
    parse_ntp_endpoint, parse_reply, source_text, unix_to_ntp,
};
use cranos_runtime::unix_clock::UnixClock;

fn make_reply(
    li: u8,
    vn: u8,
    mode: u8,
    stratum: u8,
    orig: (u32, u32),
    t2: (u32, u32),
    t3: (u32, u32),
) -> [u8; PACKET_LEN] {
    let mut pkt = [0u8; PACKET_LEN];
    pkt[0] = ((li & 0x03) << 6) | ((vn & 0x07) << 3) | (mode & 0x07);
    pkt[1] = stratum;
    pkt[24..28].copy_from_slice(&orig.0.to_be_bytes());
    pkt[28..32].copy_from_slice(&orig.1.to_be_bytes());
    pkt[32..36].copy_from_slice(&t2.0.to_be_bytes());
    pkt[36..40].copy_from_slice(&t2.1.to_be_bytes());
    pkt[40..44].copy_from_slice(&t3.0.to_be_bytes());
    pkt[44..48].copy_from_slice(&t3.1.to_be_bytes());
    pkt
}

#[test]
fn request_and_reply_roundtrip_subtracts_server_processing_and_half_rtt() {
    let orig = (0xDEAD_BEEF, 0xCAFE_BAB1);
    let req = build_request(orig.0, orig.1);
    assert_eq!(req[0], 0x23);
    assert_eq!(&req[40..44], &orig.0.to_be_bytes());
    assert_eq!(&req[44..48], &orig.1.to_be_bytes());

    // Target: 2028-11-20T16:42:10Z = 1_858_351_330.
    // Server receives at .100s, holds for 400ms, transmits at .500s.
    // Client measures total RTT = 420ms -> network delay = 20ms -> synced = .510s.
    let target_unix = 1_858_351_330u64;
    let t2 = unix_to_ntp(target_unix, 100_000_000);
    let t3 = unix_to_ntp(target_unix, 500_000_000);
    let reply = make_reply(0, 4, 4, 2, orig, t2, t3);

    let mono_t1 = 10_000_000_000u64;
    let mono_t4 = mono_t1 + 420_000_000;
    let sample = parse_reply(&reply, orig.0, orig.1, mono_t1, mono_t4).unwrap();
    assert_eq!(sample.stratum, 2);
    assert_eq!(sample.mono_ns, mono_t4);
    assert!((sample.delay_ns as i64 - 20_000_000).abs() <= 2);
    let expected_ns = (target_unix as i64) * 1_000_000_000 + 510_000_000;
    assert!((sample.unix_ns - expected_ns).abs() <= 2);
    assert_eq!(sample.unix_secs(), target_unix as i64);

    let mut network = NetworkClock::new();
    assert_eq!((network.sync_count(), network.server()), (0, None));
    network.apply_sample(sample, String::from("10.0.2.2:123"));
    assert_eq!(
        (network.sync_count(), network.server()),
        (1, Some("10.0.2.2:123"))
    );

    // The clock goes on from the answer. It never touches the hardware clock.
    let clock = UnixClock::new();
    clock.set(sample.unix_ns, sample.mono_ns);
    assert_eq!(clock.now(mono_t4), Some(target_unix as i64));
    assert_eq!(
        clock.now(mono_t4 + 90_500_000_000),
        Some(target_unix as i64 + 91)
    );
}

const SECOND: i64 = 1_000_000_000;
const HOUR: i64 = 3_600;
const DAY: i64 = 24 * HOUR;
const YEAR: i64 = 365 * DAY;
const BOOT: i64 = 1_858_351_330;
const BUILT: i64 = BOOT - 30 * DAY;
const FIRST: ([u8; 4], u16) = ([192, 0, 2, 1], 123);
const SECOND_SERVER: ([u8; 4], u16) = ([198, 51, 100, 7], 123);
const THIRD: ([u8; 4], u16) = ([203, 0, 113, 9], 123);

fn answer(after: i64, wrong: i64) -> SntpSample {
    let mono_ns = (after * SECOND) as u64;
    SntpSample {
        unix_ns: (BOOT + after + wrong) * SECOND,
        mono_ns,
        delay_ns: 20_000_000,
        stratum: 2,
    }
}

fn judge(wrong: i64) -> Judge {
    Judge::new(Some((BOOT + wrong) * SECOND), BUILT, false)
}

#[test]
fn the_settings_name_the_source_of_the_time() {
    let text = |on, servers, answer| source_text(on, servers, answer);
    assert_eq!(
        text(true, true, Some("08:20")),
        "Time from the network, last at 08:20"
    );
    assert_eq!(
        text(true, true, None),
        "Time from the clock of the computer, no answer yet"
    );
    assert_eq!(
        text(false, true, None),
        "Time from the clock of the computer"
    );
    assert_eq!(
        text(false, true, Some("08:20")),
        "CranOS asks no time server. The last answer came at 08:20."
    );
    assert!(text(true, false, None).contains("NET.CFG"));
}

#[test]
fn a_near_answer_counts_alone() {
    for wrong in [0, 59, -59, HOUR, -HOUR] {
        assert_eq!(
            judge(wrong).hear(FIRST, &answer(4, 0)),
            Verdict::Good,
            "{wrong}"
        );
    }
}

#[test]
fn a_far_answer_needs_a_second_server() {
    for wrong in [HOUR + 1, -HOUR - 1, DAY, -DAY, 5 * YEAR, -5 * YEAR] {
        let mut judge = judge(wrong);
        assert_eq!(judge.hear(FIRST, &answer(4, 0)), Verdict::Far, "{wrong}");
        // The first server cannot confirm itself.
        assert_eq!(judge.hear(FIRST, &answer(5, 0)), Verdict::Far, "{wrong}");
        // The answers have 9 seconds between them. The clocks of the servers differ by 2 seconds.
        assert_eq!(
            judge.hear(SECOND_SERVER, &answer(13, -2)),
            Verdict::Good,
            "{wrong}"
        );
    }
}

#[test]
fn servers_that_disagree_leave_the_clock_alone() {
    let mut judge = judge(-5 * YEAR);
    assert_eq!(judge.hear(FIRST, &answer(4, DAY)), Verdict::Far);
    assert_eq!(judge.hear(SECOND_SERVER, &answer(5, 0)), Verdict::Far);
    assert_eq!(judge.hear(SECOND_SERVER, &answer(5, 6)), Verdict::Far);
    // The third server agrees with the second one.
    assert_eq!(judge.hear(THIRD, &answer(6, 1)), Verdict::Good);
}

#[test]
fn one_wrong_server_cannot_move_a_good_clock() {
    let mut judge = judge(3);
    assert_eq!(judge.hear(FIRST, &answer(4, 2 * YEAR)), Verdict::Far);
    assert_eq!(judge.hear(SECOND_SERVER, &answer(5, 0)), Verdict::Good);
}

#[test]
fn an_answer_from_before_the_build_never_counts() {
    // Two servers agree on a time in which old certificates still count.
    let mut judge = judge(-60 * DAY);
    for server in [FIRST, SECOND_SERVER, THIRD] {
        assert_eq!(judge.hear(server, &answer(4, -30 * DAY - 5)), Verdict::Old);
    }
    assert_eq!(judge.hear(FIRST, &answer(5, -30 * DAY)), Verdict::Far);
}

#[test]
fn a_computer_without_a_time_needs_two_answers() {
    let mut judge = Judge::new(None, BUILT, false);
    assert_eq!(judge.hear(FIRST, &answer(4, 0)), Verdict::Far);
    assert_eq!(judge.hear(SECOND_SERVER, &answer(5, 0)), Verdict::Good);
}

#[test]
fn the_only_server_of_the_person_confirms_itself() {
    let mut judge = Judge::new(Some((BOOT - DAY) * SECOND), BUILT, true);
    assert_eq!(judge.hear(FIRST, &answer(4, 0)), Verdict::Far);
    assert_eq!(judge.hear(FIRST, &answer(5, 60)), Verdict::Far);
    assert_eq!(judge.hear(FIRST, &answer(6, 0)), Verdict::Good);
}

#[test]
fn handles_ntp_era1_2036_rollover_smoothly() {
    // 2036-02-07T06:28:15Z is the last second of NTP era 0 (0xFFFF_FFFF).
    let before = 2_085_978_495u64;
    let after = 2_085_978_497u64; // era 1, secs = 1
    let (s0, f0) = unix_to_ntp(before, 250_000_000);
    let (s1, f1) = unix_to_ntp(after, 750_000_000);
    assert_eq!(s0, u32::MAX);
    assert_eq!(s1, 1);

    let ns0 = ntp_to_unix_ns(s0, f0);
    let ns1 = ntp_to_unix_ns(s1, f1);
    assert!((ns0 - (before as i128 * 1_000_000_000 + 250_000_000)).abs() <= 1);
    assert!((ns1 - (after as i128 * 1_000_000_000 + 750_000_000)).abs() <= 1);

    let orig = (11, 22);
    let reply = make_reply(0, 4, 4, 1, orig, (s1, f1), (s1, f1));
    let sample = parse_reply(&reply, orig.0, orig.1, 1000, 3000).unwrap();
    assert_eq!(sample.unix_secs(), after as i64);
}

#[test]
fn rejects_malformed_unsynced_kod_spoofed_and_delayed_replies() {
    let orig = (0x1234_5678, 0x9ABC_DEF1);
    let valid_ts = unix_to_ntp(1_858_351_330, 0);
    let good = make_reply(0, 4, 4, 2, orig, valid_ts, valid_ts);

    assert_eq!(
        parse_reply(&good, 0, 0, 100, 200),
        Err(SntpError::InvalidOriginateNonce)
    );
    assert_eq!(
        parse_reply(&good[..47], orig.0, orig.1, 100, 200),
        Err(SntpError::PacketTooShort)
    );
    assert_eq!(
        parse_reply(&good, orig.0, orig.1, 300, 200),
        Err(SntpError::ClockReversed)
    );

    let unsynced = make_reply(3, 4, 4, 2, orig, valid_ts, valid_ts);
    assert_eq!(
        parse_reply(&unsynced, orig.0, orig.1, 100, 200),
        Err(SntpError::Unsynchronized)
    );

    let bad_vn = make_reply(0, 2, 4, 2, orig, valid_ts, valid_ts);
    assert_eq!(
        parse_reply(&bad_vn, orig.0, orig.1, 100, 200),
        Err(SntpError::UnsupportedVersion)
    );

    let bad_mode = make_reply(0, 4, 3, 2, orig, valid_ts, valid_ts);
    assert_eq!(
        parse_reply(&bad_mode, orig.0, orig.1, 100, 200),
        Err(SntpError::UnexpectedMode)
    );

    let kod = make_reply(0, 4, 4, 0, orig, valid_ts, valid_ts);
    assert_eq!(
        parse_reply(&kod, orig.0, orig.1, 100, 200),
        Err(SntpError::KissOfDeath)
    );

    let bad_stratum = make_reply(0, 4, 4, 16, orig, valid_ts, valid_ts);
    assert_eq!(
        parse_reply(&bad_stratum, orig.0, orig.1, 100, 200),
        Err(SntpError::InvalidStratum)
    );

    let spoofed = make_reply(0, 4, 4, 2, (orig.0, orig.1 ^ 1), valid_ts, valid_ts);
    assert_eq!(
        parse_reply(&spoofed, orig.0, orig.1, 100, 200),
        Err(SntpError::OriginateMismatch)
    );

    let zero_tx = make_reply(0, 4, 4, 2, orig, valid_ts, (0, 0));
    assert_eq!(
        parse_reply(&zero_tx, orig.0, orig.1, 100, 200),
        Err(SntpError::ZeroTransmitTimestamp)
    );

    assert_eq!(
        parse_reply(&good, orig.0, orig.1, 100, 100 + 6_000_000_000),
        Err(SntpError::ExcessiveDelay)
    );

    // Pre-2020 timestamp (2015-01-01) is rejected as implausible.
    let old_ts = unix_to_ntp(1_420_070_400, 0);
    let old_reply = make_reply(0, 4, 4, 2, orig, old_ts, old_ts);
    assert_eq!(
        parse_reply(&old_reply, orig.0, orig.1, 100, 200),
        Err(SntpError::ImplausibleTime)
    );
}

#[test]
fn parses_net_cfg_ntp_overrides_and_rejects_bad_values() {
    assert_eq!(
        parse_net_cfg_ntp("ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"),
        None
    );
    assert_eq!(
        parse_net_cfg_ntp("ip=10.0.2.15 ntp=10.0.2.2:12345"),
        Some(Ok(vec![NtpTarget::Ip([10, 0, 2, 2], 12345)]))
    );
    assert_eq!(
        parse_net_cfg_ntp("ntp=192.168.1.1"),
        Some(Ok(vec![NtpTarget::Ip([192, 168, 1, 1], DEFAULT_PORT)]))
    );
    assert_eq!(
        parse_net_cfg_ntp("ntp=time.cloudflare.com"),
        Some(Ok(vec![NtpTarget::Host(
            String::from("time.cloudflare.com"),
            DEFAULT_PORT
        )]))
    );
    assert_eq!(parse_net_cfg_ntp("ntp=off"), Some(Ok(vec![])));
    let first = || NtpTarget::Ip([192, 0, 2, 1], DEFAULT_PORT);
    let second = || NtpTarget::Ip([192, 0, 2, 2], 1123);
    assert_eq!(
        parse_net_cfg_ntp("ntp=192.0.2.1 dns=10.0.2.3 ntp=192.0.2.2:1123"),
        Some(Ok(vec![first(), second()]))
    );
    assert_eq!(parse_net_cfg_ntp("ntp=192.0.2.1 ntp=off"), Some(Ok(vec![])));
    assert_eq!(
        parse_net_cfg_ntp("ntp=off ntp=192.0.2.1"),
        Some(Ok(vec![first()]))
    );
    assert!(
        parse_net_cfg_ntp("ntp=192.0.2.1 ntp=0.0.0.0")
            .unwrap()
            .is_err()
    );
    assert!(parse_ntp_endpoint("999.1.2.3").is_err());
    assert!(parse_ntp_endpoint("0.0.0.0").is_err());
    assert!(parse_ntp_endpoint("127.0.0.1").is_err());
    assert!(parse_ntp_endpoint("224.0.1.1").is_err());
    assert!(parse_ntp_endpoint("10.0.2.2:0").is_err());
    assert!(parse_ntp_endpoint(":123").is_err());
}

#[test]
fn schedule_syncs_once_on_online_then_slow_repeat_and_respects_airgap() {
    let mut sched = SntpSchedule::new();
    let sec = 1_000_000_000u64;

    // Offline and Air-Gap never start.
    assert!(!sched.should_start(sec, false, false, false, 1));
    assert!(!sched.should_start(2 * sec, true, true, false, 1));
    assert!(!sched.should_start(3 * sec, true, false, true, 1));

    // First time online starts immediately.
    assert!(sched.should_start(4 * sec, true, false, false, 1));
    sched.mark_started(1);
    assert!(!sched.should_start(5 * sec, true, false, false, 1));

    // Failure backs off 15 s on the same interface.
    sched.mark_failed(5 * sec);
    assert!(!sched.should_start(19 * sec, true, false, false, 1));
    assert!(sched.should_start(20 * sec, true, false, false, 1));
    sched.mark_started(1);
    sched.mark_failed(20 * sec);
    // Second failure backs off 60 s, unless a new interface comes up while still unsynced.
    assert!(!sched.should_start(50 * sec, true, false, false, 1));
    assert!(sched.should_start(50 * sec, true, false, false, 2));
    sched.mark_started(2);

    // Success switches to the 1-hour slow repeat; link flaps do not cause spam.
    sched.mark_succeeded(51 * sec);
    assert!(!sched.should_start(52 * sec, true, false, false, 2));
    assert!(!sched.should_start(60 * sec, false, false, false, 2));
    assert!(!sched.should_start(65 * sec, true, false, false, 3));
    assert!(!sched.should_start(51 * sec + RESYNC_INTERVAL_NS - 1, true, false, false, 3));
    assert!(sched.should_start(51 * sec + RESYNC_INTERVAL_NS, true, false, false, 3));
}
