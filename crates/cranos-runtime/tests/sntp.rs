use cranos_runtime::sntp::{
    DEFAULT_PORT, NetworkClock, NtpTarget, PACKET_LEN, RESYNC_INTERVAL_NS, SntpError,
    SntpSchedule, build_request, ntp_to_unix_ns, parse_net_cfg_ntp, parse_ntp_endpoint,
    parse_reply, unix_to_ntp,
};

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

    // NetworkClock advances monotonically without touching hardware RTC.
    let mut clock = NetworkClock::new();
    assert_eq!(clock.unix_secs(mono_t4), None);
    clock.apply_sample(sample, String::from("10.0.2.2:123"));
    assert_eq!(clock.sync_count(), 1);
    assert_eq!(clock.server(), Some("10.0.2.2:123"));
    assert_eq!(clock.unix_secs(mono_t4), Some(target_unix as i64));
    assert_eq!(
        clock.unix_secs(mono_t4 + 90_500_000_000),
        Some(target_unix as i64 + 91)
    );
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
        Some(Ok(NtpTarget::Ip([10, 0, 2, 2], 12345)))
    );
    assert_eq!(
        parse_net_cfg_ntp("ntp=192.168.1.1"),
        Some(Ok(NtpTarget::Ip([192, 168, 1, 1], DEFAULT_PORT)))
    );
    assert_eq!(
        parse_net_cfg_ntp("ntp=time.cloudflare.com"),
        Some(Ok(NtpTarget::Host(
            String::from("time.cloudflare.com"),
            DEFAULT_PORT
        )))
    );
    assert_eq!(
        parse_net_cfg_ntp("ntp=off"),
        Some(Ok(NtpTarget::Disabled))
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
