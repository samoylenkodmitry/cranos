use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::time_zone::{DateTime, Zone};
use cranos_runtime::win_platform::{RtcUtc, VirtualCmos, VirtualRtc};

const DATE: [u8; 7] = [0x00, 0x02, 0x04, 0x07, 0x08, 0x09, 0x32];

fn registers(rtc: &mut VirtualRtc, unix: i64) -> [u8; 7] {
    DATE.map(|index| {
        rtc.write_index(index);
        rtc.read_data(RtcUtc::from_unix(unix)).unwrap()
    })
}

#[test]
fn the_registers_give_utc_in_bcd() {
    let mut rtc = VirtualRtc::default();
    // 24 December 2026, 02:37:59.
    assert_eq!(
        registers(&mut rtc, 1_798_079_879),
        [0x59, 0x37, 0x02, 0x24, 0x12, 0x26, 0x20]
    );
    rtc.write_index(0x0B);
    let mode = rtc.read_data(RtcUtc::default()).unwrap();
    assert_eq!(mode & 0x02, 0x02, "24 hours");
    assert_eq!(mode & 0x04, 0, "BCD");
}

#[test]
fn a_guest_can_choose_binary_numbers() {
    let mut rtc = VirtualRtc::default();
    rtc.write_index(0x0B);
    rtc.write_data(0x06);
    assert_eq!(rtc.read_data(RtcUtc::default()), Some(0x06));
    assert_eq!(
        registers(&mut rtc, 1_798_079_879),
        [59, 37, 2, 24, 12, 26, 20]
    );
    rtc.write_index(0x0B);
    rtc.write_data(0x02);
    assert_eq!(
        registers(&mut rtc, 1_798_079_879),
        [0x59, 0x37, 0x02, 0x24, 0x12, 0x26, 0x20]
    );
}

#[test]
fn a_guest_cannot_set_the_date() {
    let mut rtc = VirtualRtc::default();
    for index in DATE {
        rtc.write_index(index);
        rtc.write_data(0x01);
    }
    assert_eq!(
        registers(&mut rtc, 1_798_079_879),
        [0x59, 0x37, 0x02, 0x24, 0x12, 0x26, 0x20]
    );
}

#[test]
fn a_day_ends_at_the_right_month_year_and_century() {
    let mut rtc = VirtualRtc::default();
    for (unix, last, first) in [
        // The last second of a day, then the first second of the next day: day, month, year, century.
        (
            1_798_761_599,
            [0x31, 0x12, 0x26, 0x20],
            [0x01, 0x01, 0x27, 0x20],
        ),
        (
            1_777_593_599,
            [0x30, 0x04, 0x26, 0x20],
            [0x01, 0x05, 0x26, 0x20],
        ),
        // 2026 has no 29 February. 2028 has one. 2100 has none, 2000 has one.
        (
            1_772_323_199,
            [0x28, 0x02, 0x26, 0x20],
            [0x01, 0x03, 0x26, 0x20],
        ),
        (
            1_835_395_199,
            [0x28, 0x02, 0x28, 0x20],
            [0x29, 0x02, 0x28, 0x20],
        ),
        (
            1_835_481_599,
            [0x29, 0x02, 0x28, 0x20],
            [0x01, 0x03, 0x28, 0x20],
        ),
        (
            951_868_799,
            [0x29, 0x02, 0x00, 0x20],
            [0x01, 0x03, 0x00, 0x20],
        ),
        (
            4_107_542_399,
            [0x28, 0x02, 0x00, 0x21],
            [0x01, 0x03, 0x00, 0x21],
        ),
        (
            946_684_799,
            [0x31, 0x12, 0x99, 0x19],
            [0x01, 0x01, 0x00, 0x20],
        ),
    ] {
        let before = registers(&mut rtc, unix);
        assert_eq!(before[..3], [0x59, 0x59, 0x23], "{unix}");
        assert_eq!(before[3..], last, "{unix}");
        let after = registers(&mut rtc, unix + 1);
        assert_eq!(after[..3], [0, 0, 0], "{unix}");
        assert_eq!(after[3..], first, "{unix}");
    }
}

#[test]
fn a_guest_reads_back_every_day() {
    let mut rtc = VirtualRtc::default();
    let bcd = |v: u8| i64::from(v >> 4) * 10 + i64::from(v & 15);
    for day in 0..60_000 {
        let unix = day * 86_400 + day * 7_919 % 86_400;
        let [second, minute, hour, date, month, year, century] = registers(&mut rtc, unix).map(bcd);
        let (y, m) = (century * 100 + year, month);
        // Days since 1 January 1970, as `mktime64` of Linux counts them.
        let (m, y) = if m <= 2 { (m + 10, y - 1) } else { (m - 2, y) };
        let days = y / 4 - y / 100 + y / 400 + 367 * m / 12 + date + y * 365 - 719_499;
        assert_eq!(
            ((days * 24 + hour) * 60 + minute) * 60 + second,
            unix,
            "{:?}",
            DateTime::from_unix(unix)
        );
    }
}

#[test]
fn other_registers_belong_to_the_machine() {
    let mut rtc = VirtualRtc::default();
    let utc = RtcUtc::from_unix(1_798_079_879);
    for index in [0x0Fu8, 0x15, 0x34, 0x5F, 0x7F] {
        rtc.write_index(index);
        assert_eq!(rtc.read_data(utc), None, "{index:#x}");
    }
    // The first bit chooses the interrupt mask of the processor and no register.
    rtc.write_index(0x80 | 0x09);
    assert_eq!(rtc.read_data(utc), Some(0x26));

    // A Windows guest reads the same clock beside the size of its memory.
    let mut cmos = VirtualCmos::new(GuestRamLayout::new(4 << 30), 4);
    for (index, value) in [
        (0x09, 0x26),
        (0x32, 0x20),
        (0x0D, 0x80),
        (0x15, 0x80),
        (0x16, 0x02),
        (0x5F, 3),
        (0x7F, 0),
    ] {
        cmos.write_index(index);
        assert_eq!(cmos.read_data(utc), value, "{index:#x}");
    }
}

#[test]
fn a_guest_gets_no_date_while_cranos_does_not_know_the_time() {
    let mut rtc = VirtualRtc::default();
    for index in 0..0x80 {
        rtc.write_index(index);
        assert_eq!(rtc.answer(None), 0, "{index:#x}");
    }
    rtc.write_index(0x09);
    assert_eq!(rtc.answer(Some(1_798_079_879)), 0x26);
    rtc.write_index(0x15);
    assert_eq!(rtc.answer(Some(1_798_079_879)), 0);
}

#[test]
fn windows_cmos_gives_local_time_across_zones_dst_and_unknown_clock() {
    let mut cmos = VirtualCmos::new(GuestRamLayout::new(4 << 30), 4);
    let read_date = |cmos: &mut VirtualCmos, clock: Option<RtcUtc>| {
        DATE.map(|index| {
            cmos.write_index(index);
            cmos.answer(clock)
        })
    };

    // Positive offset crossing year boundary: 2026-12-31 23:30:00 UTC -> 2027-01-01 08:30:00 in Asia/Tokyo (+9).
    let tokyo = Zone::find("Asia/Tokyo").unwrap();
    assert_eq!(
        read_date(&mut cmos, Some(RtcUtc::from_local(1_798_759_800, tokyo))),
        [0x00, 0x30, 0x08, 0x01, 0x01, 0x27, 0x20]
    );

    // Negative offset crossing year boundary backwards: 2027-01-01 02:15:30 UTC -> 2026-12-31 21:15:30 in New York (-5).
    let ny = Zone::find("America/New_York").unwrap();
    assert_eq!(
        read_date(&mut cmos, Some(RtcUtc::from_local(1_798_769_730, ny))),
        [0x30, 0x15, 0x21, 0x31, 0x12, 0x26, 0x20]
    );

    // Non-integer offset: 2026-12-24 02:37:59 UTC -> 08:07:59 in Asia/Kolkata (+5:30).
    let kolkata = Zone::find("Asia/Kolkata").unwrap();
    assert_eq!(
        read_date(&mut cmos, Some(RtcUtc::from_local(1_798_079_879, kolkata))),
        [0x59, 0x07, 0x08, 0x24, 0x12, 0x26, 0x20]
    );

    // DST shift in Europe/Berlin: +1 in December (03:37), +2 in July (2026-07-15 12:00:00 UTC -> 14:00:00).
    let berlin = Zone::find("Europe/Berlin").unwrap();
    assert_eq!(
        read_date(&mut cmos, Some(RtcUtc::from_local(1_798_079_879, berlin))),
        [0x59, 0x37, 0x03, 0x24, 0x12, 0x26, 0x20]
    );
    assert_eq!(
        read_date(&mut cmos, Some(RtcUtc::from_local(1_784_116_800, berlin))),
        [0x00, 0x00, 0x14, 0x15, 0x07, 0x26, 0x20]
    );

    // Binary mode via port 0x71 write works through VirtualCmos, and guest clock-set writes are ignored.
    cmos.write_index(0x0B);
    cmos.write_data(0x06);
    cmos.write_index(0x09);
    cmos.write_data(0x99);
    assert_eq!(
        read_date(&mut cmos, Some(RtcUtc::from_local(1_798_759_800, tokyo))),
        [0, 30, 8, 1, 1, 27, 20]
    );
    cmos.write_index(0x0B);
    cmos.write_data(0x02);

    // When CranOS does not know the time, clock registers return 0 while RAM & SMP registers stay intact.
    assert_eq!(read_date(&mut cmos, None), [0; 7]);
    for (index, want) in [
        (0x0A, 0),
        (0x0B, 0),
        (0x0D, 0),
        (0x15, 0x80),
        (0x16, 0x02),
        (0x5F, 3),
    ] {
        cmos.write_index(index);
        assert_eq!(cmos.answer(None), want, "{index:#x}");
    }
}
