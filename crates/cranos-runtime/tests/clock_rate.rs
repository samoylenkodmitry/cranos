use cranos_runtime::clock_rate::{
    Check, Clock, First, ONE, Rate, Reading, guest_ratio, is_same, scale, text, timer_port,
};
use cranos_runtime::win_platform::HyperVState;

const TRUE_HZ: u64 = 3_493_300_000;
const MS: u64 = 1_000_000;

fn reading(ns: u64, offset: u32, width: u64) -> Reading {
    let tsc = 1_000_000_000 + (ns as u128 * TRUE_HZ as u128 / 1_000_000_000) as u64;
    let ticks = (ns as u128 * 3_579_545 / 1_000_000_000) as u32;
    Reading {
        before: tsc - width / 2,
        timer: offset.wrapping_add(ticks) & 0xFF_FFFF,
        after: tsc + width / 2,
    }
}

fn run(
    first_hz: u64,
    offset: u32,
    width: u64,
    change: impl Fn(u64, Reading) -> Reading,
) -> (Vec<Rate>, u64) {
    let read = |ms: u64| change(ms, reading(ms * MS, offset, width));
    let mut check = Check::new(first_hz, read(0));
    let mut results = Vec::new();
    for ms in (50..=60_000).step_by(50) {
        match check.add(read(ms)) {
            Rate::Early => {}
            Rate::Far(hz) => results.push(Rate::Far(hz)),
            end => {
                results.push(end);
                return (results, ms);
            }
        }
    }
    panic!("the check has no end: {results:?}");
}

fn assert_close(rate: Rate, ppm: u64) {
    let Rate::Found(hz) = rate else {
        panic!("{rate:?}")
    };
    assert!(hz.abs_diff(TRUE_HZ) * 1_000_000 < TRUE_HZ * ppm, "{hz}");
}

#[test]
fn two_short_measurements_agree_on_the_first_rate() {
    let find = |values: &[u64]| {
        let mut values = values.iter().copied();
        First::find(|| values.next())
    };
    let good = TRUE_HZ + 2_000_000;
    assert_eq!(
        find(&[good, TRUE_HZ]),
        Some(First {
            hz: TRUE_HZ,
            agree: true
        })
    );
    // A pause in the first measurement, in the second one, and two that are longer than the measurement.
    assert_eq!(
        find(&[4_724_000_000, TRUE_HZ, good]),
        Some(First {
            hz: TRUE_HZ,
            agree: true
        })
    );
    assert_eq!(
        find(&[TRUE_HZ, 4_724_000_000, good]),
        Some(First {
            hz: TRUE_HZ,
            agree: true
        })
    );
    assert_eq!(
        find(&[350_000_000_000, TRUE_HZ, 350_000_000_000, TRUE_HZ]),
        Some(First {
            hz: TRUE_HZ,
            agree: true
        })
    );
    // Regular pauses give equal false results.
    assert_eq!(
        find(&[7_578_000_000, TRUE_HZ, 7_579_000_000, good]),
        Some(First {
            hz: TRUE_HZ,
            agree: true
        })
    );
    // Every measurement has a pause of another length. The lowest rate is the nearest one.
    let paused: Vec<u64> = [9, 7, 5, 3, 1, 2, 4, 6]
        .iter()
        .map(|part| TRUE_HZ / 100 * (100 + part * 5))
        .collect();
    assert_eq!(
        find(&paused),
        Some(First {
            hz: TRUE_HZ / 100 * 105,
            agree: false
        })
    );
    // A computer without this timer.
    assert_eq!(First::find(|| None), None);
}

#[test]
fn a_wrong_first_rate_is_corrected() {
    // The nominal rate, then two short measurements on a loaded host.
    for first in [3_500_000_000, 3_547_861_167, 3_330_000_000] {
        for offset in [0, 1_000_000, 0xFF_FFFF] {
            for (width, limit_ms) in [(3_000, 150), (40_000, 1_000), (200_000, 2_050)] {
                let (results, ms) = run(first, offset, width, |_, reading| reading);
                assert_eq!(results.len(), 1, "{results:?}");
                assert_close(results[0], if width == 200_000 { 200 } else { 25 });
                assert!(ms <= limit_ms, "{width}: {ms}");
            }
        }
    }
}

#[test]
fn a_far_result_counts_when_a_longer_measurement_agrees() {
    // A pause during the first measurement, and rates from a broken one.
    for first in [4_724_000_000, 9_900_000_000, 2_300_000_000, 1_200_000_000] {
        for offset in [0, 0xFF_0000] {
            let (results, ms) = run(first, offset, 3_000, |_, reading| reading);
            assert!(
                matches!(results[..], [Rate::Far(_), Rate::Found(_)]),
                "{first}: {results:?}"
            );
            assert_close(results[1], 25);
            assert!((300..2_000).contains(&ms), "{first}: {ms}");
        }
    }
}

#[test]
fn one_false_reading_of_the_timer_does_not_count() {
    let false_at = |at: u64, error: u32| {
        move |ms: u64, reading: Reading| {
            if ms == at {
                Reading {
                    timer: reading.timer ^ error,
                    ..reading
                }
            } else {
                reading
            }
        }
    };
    for first in [3_500_000_000, 4_724_000_000] {
        for at in [0, 50, 100, 150, 300] {
            for error in [0xFF_FFFF, 0x80_0000, 0x04_0000, 0x01_0000] {
                let (results, ms) = run(first, 0, 3_000, false_at(at, error));
                assert_close(*results.last().unwrap(), 25);
                assert!(ms < 12_000, "{first} {at} {error:x}: {ms}");
            }
        }
    }
}

#[test]
fn a_pause_between_two_readings_changes_nothing() {
    // The TSC and the timer go on while the processor stands still for 200 ms or for 3 s.
    for first in [3_500_000_000, 4_724_000_000] {
        for pause in [200, 3_000] {
            let later =
                |ms: u64, _| reading((if ms > 50 { ms + pause } else { ms }) * MS, 0, 3_000);
            assert_close(*run(first, 0, 3_000, later).0.last().unwrap(), 25);
        }
    }
}

#[test]
fn a_wrong_rate_does_not_confirm_itself_after_a_long_time_without_a_reading() {
    // The timer started again many times. Its rounds are a guess from the first rate.
    for first in [4_724_000_000, 3_500_000_000] {
        let mut check = Check::new(first, reading(0, 0, 3_000));
        assert_eq!(check.add(reading(11_000 * MS, 0, 3_000)), Rate::Early);
        let next = (1..100).map(|n| check.add(reading((11_000 + n * 50) * MS, 0, 3_000)));
        let result = next
            .into_iter()
            .find(|rate| !matches!(rate, Rate::Early | Rate::Far(_)))
            .unwrap();
        assert!(
            !matches!(result, Rate::Found(hz) if hz.abs_diff(TRUE_HZ) > TRUE_HZ / 1_000),
            "{first}: {result:?}"
        );
    }
}

#[test]
fn a_timer_without_sense_keeps_the_first_rate() {
    let still = |_, reading: Reading| Reading {
        timer: 7,
        ..reading
    };
    assert_eq!(run(3_500_000_000, 0, 3_000, still).0, [Rate::Unusable(0)]);
    // Each measurement gives another rate.
    let wild = |ms: u64, reading: Reading| Reading {
        timer: (ms * ms * 97) as u32 & 0xFF_FFFF,
        ..reading
    };
    let (results, ms) = run(3_500_000_000, 0, 3_000, wild);
    assert!(
        matches!(results.last(), Some(Rate::Unusable(_))),
        "{results:?}"
    );
    assert!((11_000..14_000).contains(&ms), "{ms}");
    // Slow readings give no result at all.
    let (results, ms) = run(3_500_000_000, 0, 100_000_000, |_, reading| reading);
    assert!(
        matches!(results[..], [Rate::Unusable(0)]) && ms < 13_000,
        "{results:?} {ms}"
    );
}

#[test]
fn a_person_reads_both_rates() {
    let first = First {
        hz: 4_724_100_000,
        agree: true,
    };
    assert_eq!(
        text("pit", first, TRUE_HZ, TRUE_HZ, false),
        "3493.3 MHz, from the ACPI timer. At the start the PIT timer gave 4724.1 MHz."
    );
    assert_eq!(
        text(
            "amd_p0",
            First {
                hz: 3_500_000_000,
                agree: true
            },
            0,
            3_500_000_000,
            false
        ),
        "3500.0 MHz, from the processor (P-state). No second timer checked it."
    );
    assert_eq!(
        text("pit", first, 0, first.hz, true),
        "4724.1 MHz, from the PIT timer. The check with a second timer runs."
    );
    assert_eq!(
        text(
            "pit",
            First {
                agree: false,
                ..first
            },
            TRUE_HZ,
            first.hz,
            false
        ),
        "4724.1 MHz, from the PIT timer. The ACPI timer gave 3493.3 MHz and did not repeat it. The first measurements did not agree."
    );
}

#[test]
fn the_shortest_reading_counts() {
    let mut widths = [900, 40, 700].into_iter().cycle();
    let best = Reading::best(|| reading(0, 0, widths.next().unwrap()));
    assert_eq!(best, reading(0, 0, 40));
}

#[test]
fn a_correction_neither_jumps_nor_goes_back() {
    let old = Clock {
        tsc: 5_000,
        ns: 0,
        hz: 3_547_861_167,
    };
    let at = 5_000 + TRUE_HZ;
    let new = old.with_rate(at, TRUE_HZ);
    assert_eq!(new.now(at), old.now(at));
    assert_eq!(new.now(at + TRUE_HZ) - new.now(at), 1_000_000_000);
    // A reading of another processor from just before the change.
    assert!(new.now(at - 500) >= old.now(at - 500));
}

#[test]
fn a_guest_keeps_the_rate_of_its_boot() {
    assert!(is_same(TRUE_HZ, TRUE_HZ + 100_000));
    assert!(!is_same(3_500_000_000, TRUE_HZ) && !is_same(TRUE_HZ, 3_500_000_000));
    assert!(!is_same(0, TRUE_HZ));
}

#[test]
fn a_guest_from_a_boot_with_another_rate_sees_its_own_rate() {
    for guest_hz in [3_500_000_000, 3_547_861_167, 2_400_000_000, 4_200_000_000] {
        let ratio = guest_ratio(guest_hz, TRUE_HZ);
        let day = 86_400;
        let seen = scale(day * TRUE_HZ, ratio);
        assert!(
            seen.abs_diff(day * guest_hz) < day * 2,
            "{guest_hz}: {seen}"
        );
    }
    // The clock of this guest is right without a scale.
    assert_eq!(guest_ratio(TRUE_HZ + 100_000, TRUE_HZ), ONE);
    assert_eq!(scale(12_345, ONE), 12_345);
    // An old copy without a rate, and one that the processor cannot scale.
    assert_eq!(guest_ratio(0, TRUE_HZ), ONE);
    assert_eq!(guest_ratio(TRUE_HZ * 300 / 256, TRUE_HZ / 256), ONE);
}

#[test]
fn the_table_names_the_port_of_the_timer() {
    let mut old = vec![0; 116];
    old[76..80].copy_from_slice(&0x608_u32.to_le_bytes());
    assert_eq!(timer_port(&old), None);
    old[91] = 4;
    assert_eq!(timer_port(&old), Some(0x608));
    let mut new = vec![0; 244];
    new[..116].copy_from_slice(&old);
    assert_eq!(timer_port(&new), Some(0x608));
    new[208] = 1;
    new[212..220].copy_from_slice(&0x808_u64.to_le_bytes());
    assert_eq!(timer_port(&new), Some(0x808));
    // A timer in the memory has another way of access.
    new[208] = 0;
    assert_eq!(timer_port(&new), None);
    assert_eq!(timer_port(&old[..40]), None);
}

#[test]
fn a_guest_from_a_copy_has_the_same_time_on_both_clocks() {
    const HOUR: u64 = 3600 * 1_000_000_000;
    for (next_tsc, next_hz) in [(TRUE_HZ * 100, TRUE_HZ), (TRUE_HZ, TRUE_HZ + 3_000_000)] {
        // Work can lie between two readings of the counter.
        let counter = |mut tsc: u64, work_us: u64| {
            move || {
                tsc += TRUE_HZ / 1_000_000 * work_us;
                tsc
            }
        };
        let clock = Clock {
            tsc: 1_000,
            ns: 0,
            hz: TRUE_HZ,
        };
        let first = HyperVState::new(0, TRUE_HZ);
        // The counter of a new guest is the one of the processor.
        let page = first.reference_tsc_page(clock.now(TRUE_HZ), TRUE_HZ);
        let by_page = |guest_tsc: u64| {
            let field = |at: usize| u64::from_le_bytes(page[at..at + 8].try_into().unwrap());
            (((guest_tsc as u128 * field(8) as u128) >> 64) as u64).wrapping_add(field(16))
        };

        let end = clock.moment(counter(TRUE_HZ * 50, 1));
        let (copy, saved_tsc) = (first.encode_snapshot(end.ns), end.tsc);

        let clock = Clock {
            tsc: 0,
            ns: 0,
            hz: next_hz,
        };
        let start = clock.moment(counter(next_tsc, 400));
        let guest = HyperVState::decode_snapshot(&copy, start.ns, TRUE_HZ).unwrap();
        let ratio = guest_ratio(TRUE_HZ, next_hz);
        for later in [0, 1_000_000, HOUR, 12 * HOUR] {
            let tsc = start.tsc + (later as u128 * next_hz as u128 / 1_000_000_000) as u64;
            let guest_tsc = saved_tsc + scale(tsc, ratio) - scale(start.tsc, ratio);
            let difference = by_page(guest_tsc).abs_diff(guest.elapsed_ns(clock.now(tsc)) / 100);
            // In steps of 100 ns. The scale of the processor has 32 bits after the point.
            assert!(
                difference <= 10 + ((later / 100) >> 31),
                "{later} ns after the start: {difference}"
            );
        }
    }
}
