use cranos_runtime::entropy::{NO_SOURCE, Pool, REPEATS, Words};
use std::collections::BTreeSet;

fn words(from: u64) -> Words {
    core::array::from_fn(|i| (from + i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

fn draw(pool: &mut Pool, words: Option<Words>, time: u64) -> ([u8; 32], Result<(), &'static str>) {
    let mut out = [0; 32];
    let quality = pool.draw(words.as_ref(), &[time], &mut out);
    (out, quality)
}

#[test]
fn each_source_changes_all_later_bytes() {
    let first = |change: fn(&mut Pool), from, time| {
        let mut pool = Pool::new();
        change(&mut pool);
        draw(&mut pool, Some(words(from)), time).0
    };
    let results = BTreeSet::from([
        first(|_| {}, 0, 0),
        first(|_| {}, 100, 0),
        first(|_| {}, 0, 1),
        first(|pool| pool.mix(&[1]), 0, 0),
        first(|pool| pool.add_firmware(&[7; 64]), 0, 0),
    ]);
    assert_eq!(results.len(), 5);
}

#[test]
fn a_draw_gives_new_bytes_also_from_a_dead_source() {
    let mut pool = Pool::new();
    let drawn: BTreeSet<_> = (0..1000).map(|_| draw(&mut pool, Some([u64::MAX; 8]), 5).0).collect();
    assert_eq!(drawn.len(), 1000);
    let mut long = [0; 100];
    pool.draw(None, &[], &mut long).unwrap_err();
    assert!(long.chunks(4).collect::<BTreeSet<_>>().len() == 25);
}

#[test]
fn a_source_that_repeats_itself_makes_no_key() {
    let mut pool = Pool::new();
    assert_eq!(draw(&mut pool, Some(words(0)), 0).1, Ok(()));
    // The same number in one request, over two requests, and the constant after a sleep.
    let mut twice = words(10);
    twice[6] = twice[1];
    assert_eq!(draw(&mut pool, Some(twice), 0).1, Err(REPEATS));
    assert_eq!(draw(&mut pool, Some(words(20)), 0).1, Ok(()));
    let mut next = words(30);
    next[0] = words(20)[7];
    assert_eq!(draw(&mut pool, Some(next), 0).1, Err(REPEATS));
    for dead in [0, u64::MAX, 42] {
        assert_eq!(draw(&mut pool, Some([dead; 8]), 0).1, Err(REPEATS));
    }
    // Good bytes of the firmware do not hide this fault.
    pool.add_firmware(&words(40).map(u64::to_le_bytes).concat());
    assert_eq!(draw(&mut pool, Some([42; 8]), 0).1, Err(REPEATS));
    assert_eq!(draw(&mut pool, Some(words(50)), 0).1, Ok(()));
}

#[test]
fn a_processor_without_the_instruction_needs_the_firmware() {
    for (bytes, quality) in [
        (vec![], Err(NO_SOURCE)),
        (vec![9; 64], Err(NO_SOURCE)),
        (words(0).map(u64::to_le_bytes).concat()[..24].to_vec(), Err(NO_SOURCE)),
        (words(0).map(u64::to_le_bytes).concat(), Ok(())),
    ] {
        let mut pool = Pool::new();
        pool.add_firmware(&bytes);
        assert_eq!(draw(&mut pool, None, 0).1, quality, "{bytes:?}");
    }
}
