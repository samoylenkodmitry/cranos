use cranos_runtime::clock_rate::{Clock, ONE, Rate, Reading, guest_ratio, is_same, measure, scale, timer_port};

const TRUE_HZ: u64 = 3_493_300_000;

/// A reading at `ns` after the start. The timer had `offset` ticks at the start.
fn reading(ns: u64, offset: u32, width: u64) -> Reading {
    let tsc = 1_000_000_000 + (ns as u128 * TRUE_HZ as u128 / 1_000_000_000) as u64;
    let ticks = (ns as u128 * 3_579_545 / 1_000_000_000) as u32;
    Reading { before: tsc - width / 2, timer: offset.wrapping_add(ticks) & 0xFF_FFFF, after: tsc + width / 2 }
}

fn rate(first_hz: u64, ns: u64, offset: u32, width: u64) -> Rate {
    measure(first_hz, reading(0, offset, width), reading(ns, offset, width), false)
}

fn assert_close(rate: Rate) {
    let Rate::Found(hz) = rate else { panic!("{rate:?}") };
    assert!(hz.abs_diff(TRUE_HZ) * 1_000_000 < TRUE_HZ * 20, "{hz}");
}

#[test]
fn a_wrong_first_rate_is_corrected() {
    // The nominal rate, then two short measurements on a loaded host.
    for first in [3_500_000_000, 3_547_861_167, 3_330_000_000] {
        for offset in [0, 1_000_000, 0xFF_FFFF] {
            assert_close(rate(first, 100_000_000, offset, 3_000));
            assert_close(rate(first, 1_000_000_000, offset, 40_000));
        }
    }
}

#[test]
fn the_timer_can_start_again_at_zero_many_times() {
    for ns in (1..=29).map(|s| s * 1_000_000_000) {
        assert_close(rate(3_547_861_167, ns, 0xFF_0000, 40_000));
        assert_close(rate(3_440_000_000, ns, 0xFF_0000, 40_000));
    }
}

#[test]
fn slow_readings_need_more_time() {
    assert_eq!(rate(3_500_000_000, 10_000_000, 0, 3_000), Rate::Early);
    assert_eq!(rate(3_500_000_000, 1_000_000_000, 0, 200_000), Rate::Early);
    assert_close(rate(3_500_000_000, 4_000_000_000, 0, 200_000));
    // The first guest waits. A result with a larger error is still better than the first rate.
    let last = |width| measure(3_500_000_000, reading(0, 0, width), reading(2_000_000_000, 0, width), true);
    let Rate::Found(hz) = last(1_000_000) else { panic!() };
    assert!(hz.abs_diff(TRUE_HZ) * 1_000_000 < TRUE_HZ * 200, "{hz}");
    assert_eq!(last(100_000_000), Rate::Unusable(0));
}

#[test]
fn an_impossible_rate_keeps_the_first_one() {
    let still = Reading { timer: 7, ..reading(1_000_000_000, 0, 3_000) };
    let start = Reading { timer: 7, ..reading(0, 0, 3_000) };
    assert_eq!(measure(3_500_000_000, start, still, false), Rate::Unusable(0));
    assert_eq!(rate(3_200_000_000, 1_000_000_000, 0, 3_000), Rate::Unusable(TRUE_HZ));
}

#[test]
fn the_shortest_reading_counts() {
    let mut widths = [900, 40, 700].into_iter().cycle();
    let best = Reading::best(|| reading(0, 0, widths.next().unwrap()));
    assert_eq!(best, reading(0, 0, 40));
}

#[test]
fn a_correction_neither_jumps_nor_goes_back() {
    let old = Clock { tsc: 5_000, ns: 0, hz: 3_547_861_167 };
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
        assert!(seen.abs_diff(day * guest_hz) < day * 2, "{guest_hz}: {seen}");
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
