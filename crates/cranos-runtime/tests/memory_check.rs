use cranos_boot_info::bad_memory::BadPages;
use cranos_runtime::memory_check::*;

const START: u64 = 0x1_2340_0000;
const END: u64 = START + BLOCK;
const WORD_COUNT: usize = (BLOCK / 8) as usize;
const WORD: u64 = START + 0x5_3748;
const PAGE_OF_WORD: u64 = START + 0x5_3000;

/// Good memory with one fault in it. A read before `settle` would get the cache, so it is an error.
#[derive(Default)]
struct Fake {
    words: Vec<u64>,
    written: Vec<u64>,
    written_count: usize,
    settled: bool,
    reads: u32,
    fault: Option<fn(&mut Fake, u64, u64) -> u64>,
    /// The second address reaches the word of the first one.
    same: Option<(u64, u64)>,
}

impl Fake {
    #[inline]
    fn word_index(address: u64) -> usize {
        assert!((START..END).contains(&address) && address.is_multiple_of(8));
        ((address - START) / 8) as usize
    }
}

impl Memory for Fake {
    fn write(&mut self, address: u64, value: u64) {
        assert!((START..END).contains(&address));
        self.settled = false;
        let address = self
            .same
            .filter(|same| same.1 == address)
            .map_or(address, |same| same.0);
        let idx = Self::word_index(address);
        if self.words.is_empty() {
            self.words = vec![0u64; WORD_COUNT];
            self.written = vec![0u64; WORD_COUNT.div_ceil(64)];
        }
        self.words[idx] = value;
        let bit = 1u64 << (idx % 64);
        let slot = &mut self.written[idx / 64];
        if *slot & bit == 0 {
            *slot |= bit;
            self.written_count += 1;
        }
    }

    fn settle(&mut self) {
        self.settled = true;
    }

    fn read(&mut self, address: u64) -> u64 {
        assert!(self.settled);
        let place = self
            .same
            .filter(|same| same.1 == address)
            .map_or(address, |same| same.0);
        let idx = Self::word_index(place);
        assert!(
            !self.written.is_empty() && (self.written[idx / 64] & (1u64 << (idx % 64))) != 0,
            "read of unwritten address {place:#x}"
        );
        let value = self.words[idx];
        match self.fault {
            Some(fault) => fault(self, address, value),
            None => value,
        }
    }
}

fn run(memory: &mut Fake) -> (Vec<u64>, Vec<u64>) {
    let found = check(memory, START, END, || true).unwrap();
    (found.bad().collect(), found.doubtful().collect())
}

fn faulty(fault: fn(&mut Fake, u64, u64) -> u64) -> (Vec<u64>, Vec<u64>) {
    run(&mut Fake {
        fault: Some(fault),
        ..Fake::default()
    })
}

const BIT: u64 = 1 << 37;

#[test]
fn good_memory_has_no_bad_page() {
    let mut memory = Fake::default();
    let found = check(&mut memory, START, END, || true).unwrap();
    assert_eq!(
        (found.first, found.bad().count(), found.doubtful().count()),
        (None, 0, 0)
    );
    assert_eq!(memory.written_count as u64, BLOCK / 8);
}

#[test]
fn a_bit_that_always_fails_makes_the_page_bad() {
    let lost = |_: &mut Fake, address, value| if address == WORD { value & !BIT } else { value };
    assert_eq!(faulty(lost), (vec![PAGE_OF_WORD], vec![]));
    let stuck = |_: &mut Fake, address, value| if address == WORD { value | BIT } else { value };
    assert_eq!(faulty(stuck), (vec![PAGE_OF_WORD], vec![]));
}

/// The fault of the test computer. Bit 37 reads 0 in place of 1 in 6 of 7 reads.
#[test]
fn a_bit_that_fails_in_six_of_seven_reads_makes_the_page_bad() {
    for first in 0..7 {
        let mut memory = Fake {
            reads: first,
            ..Fake::default()
        };
        memory.fault = Some(|memory, address, value| {
            if address != WORD || value & BIT == 0 {
                return value;
            }
            memory.reads += 1;
            if memory.reads.is_multiple_of(7) {
                value
            } else {
                value & !BIT
            }
        });
        assert_eq!(
            run(&mut memory),
            (vec![PAGE_OF_WORD], vec![]),
            "good read {first}"
        );
    }
}

/// Another writer has the same effect as one wrong read, so the page is not on the list.
#[test]
fn a_single_wrong_read_makes_the_page_doubtful() {
    let once = |memory: &mut Fake, address, value| {
        if address != WORD {
            return value;
        }
        memory.reads += 1;
        if memory.reads == 2 {
            value ^ 0xff
        } else {
            value
        }
    };
    assert_eq!(faulty(once), (vec![], vec![PAGE_OF_WORD]));
}

#[test]
fn two_addresses_with_one_word_are_found() {
    let mut memory = Fake {
        same: Some((WORD, WORD + 0x10_0000)),
        ..Fake::default()
    };
    assert_eq!(run(&mut memory).0, [PAGE_OF_WORD]);
}

#[test]
fn a_stopped_check_gives_no_result_and_leaves_the_memory() {
    // Four passes write and read the block in steps.
    let steps = BLOCK / STEP * 8;
    for stop in [0, 1, steps / 2, steps - 1] {
        let mut memory = Fake {
            fault: Some(|_, _, value| value & !BIT),
            ..Fake::default()
        };
        let mut left = stop;
        let mut calls = 0;
        let result = check(&mut memory, START, END, || {
            calls += 1;
            left = left.wrapping_sub(1);
            left != u64::MAX
        });
        assert_eq!((result, calls), (None, stop + 1));
    }
    let mut calls = 0;
    assert!(
        check(&mut Fake::default(), START, START + MIN_BLOCK, || {
            calls += 1;
            true
        })
        .is_some()
    );
    assert_eq!(calls, MIN_BLOCK / STEP * 8);
}

const MIB: u64 = 1 << 20;

fn areas() -> Vec<Area> {
    vec![
        Area {
            start: 3 * MIB,
            end: 9 * MIB,
            guests: false,
        },
        Area {
            start: 16 * MIB,
            end: 22 * MIB,
            guests: true,
        },
    ]
}

#[test]
fn a_round_visits_each_block_one_time() {
    let mut round = Round::new(areas());
    let mut seen = Vec::new();
    while let Some(block) = round.next() {
        seen.push((block.0 / MIB, block.1 / MIB));
        round.done(Some(block));
    }
    assert_eq!(
        seen,
        [(3, 4), (4, 6), (6, 8), (8, 9), (20, 22), (18, 20), (16, 18)]
    );
    assert_eq!((round.checked(), round.total()), (12 * MIB, 12 * MIB));
    round.done(None);
    round.stopped();
    assert_eq!(round.next(), None);
}

#[test]
fn a_round_checks_each_free_part_and_leaves_used_memory() {
    let used = [
        (5 * MIB, 5 * MIB + PAGE),
        (6 * MIB, 8 * MIB),
        (18 * MIB, 20 * MIB),
    ];
    let mut round = Round::new(areas());
    let mut parts = Vec::new();
    while let Some((start, end)) = round.next() {
        // The first free part of the block.
        let (mut from, mut to) = (start, end);
        for &(a, b) in &used {
            if a <= from && from < b {
                from = b.min(end);
            } else if from < a && a < to {
                to = a;
            }
        }
        let part = (from < to).then_some((from, to));
        parts.extend(part);
        round.done(part);
    }
    assert_eq!(
        parts,
        [
            (3 * MIB, 4 * MIB),
            (4 * MIB, 5 * MIB),
            (5 * MIB + PAGE, 6 * MIB),
            (8 * MIB, 9 * MIB),
            (20 * MIB, 22 * MIB),
            (16 * MIB, 18 * MIB),
        ]
    );
    assert_eq!(round.checked(), 8 * MIB - PAGE);
}

const PAGE: u64 = 4096;

#[test]
fn a_block_that_never_gets_its_time_does_not_hold_the_round() {
    let mut round = Round::new(areas());
    let first = round.next();
    for _ in 0..7 {
        round.stopped();
        assert_eq!(round.next(), first);
    }
    round.stopped();
    assert_eq!(round.next(), Some((4 * MIB, 6 * MIB)));
    assert_eq!(round.checked(), 0);
}

#[test]
fn the_report_names_the_numbers_and_the_addresses() {
    let mut round = Round::new(vec![Area {
        start: 0,
        end: 62 << 30,
        guests: true,
    }]);
    let mut bad = BadPages::new(0);
    let report = Report::new(&round, true, &bad, 0);
    assert_eq!(
        report.line(),
        "Memory: checked 0.0 of 62.0 GiB, no bad page"
    );
    assert_eq!(
        report.detail(),
        "CranOS checks the free memory once after each start. CranOS does not check memory in use."
    );
    for _ in 0..100 {
        round.done(round.next());
    }
    bad.add(0x3_1234_5748);
    let report = Report::new(&round, true, &bad, 0);
    assert_eq!(report.line(), "Memory: checked 0.1 of 62.0 GiB, 1 bad page");
    assert_eq!(
        report.detail(),
        "CranOS does not use the bad memory. Test the memory modules. Address 0x312345000. CranOS does not check memory in use."
    );
    // The firmware can hold a page of the list. Then the text must not say that nobody uses it.
    let held = Report::new(&round, true, &bad, 1);
    assert!(
        held.detail()
            .starts_with("The firmware or CranOS still uses this page. Test the memory modules. ")
    );
    assert_eq!(
        report.json(),
        r#"{"state":"runs","checked_mib":200,"total_mib":63488,"bad_pages":1,"in_use":0,"bad":["0x312345000"]}"#
    );
    for page in 0..10 {
        bad.add(0x3_1234_6000 + page * PAGE);
    }
    let report = Report::new(&round, false, &bad, 3);
    assert_eq!((report.bad_pages, report.bad.len()), (11, 8));
    assert!(report.line().ends_with("11 bad pages") && report.detail().contains(" and more. "));
    assert!(
        report
            .detail()
            .starts_with("The firmware or CranOS still uses 3 of these pages. ")
    );
    assert!(report.json().starts_with(r#"{"state":"done""#));
}

#[test]
fn a_notice_comes_only_with_a_change() {
    let [a, b, c] = [5, 9, 11].map(|page| page * PAGE);
    let mut notices = Notices::new(BadPages::new(7));
    // A round finds two pages that are free. One notice is enough.
    assert_eq!(notices.next(true, &[]), Some(NOTICE));
    assert_eq!(notices.next(true, &[]), None);
    // A page in use is another thing.
    assert_eq!(notices.next(true, &[a]), Some(NOTICE_IN_USE));
    assert_eq!(notices.next(true, &[a, b]), None);
    assert_eq!(notices.next(true, &[a, b]), None);
    // The next start reads the pages from the file.
    let mut notices = Notices::new(notices.in_use);
    assert_eq!(notices.next(false, &[a, b]), None);
    assert_eq!(notices.next(false, &[b]), None);
    assert_eq!(notices.next(false, &[a, c]), Some(NOTICE_IN_USE));
    // A new round tells about a new page again.
    assert_eq!(notices.next(true, &[a, c]), None);
    notices.next_round();
    assert_eq!(notices.next(false, &[a, c]), None);
    assert_eq!(notices.next(true, &[a, c]), Some(NOTICE));
}
