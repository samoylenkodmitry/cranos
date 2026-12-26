use cranos_runtime::start_record::{Part, StartRecord, Step};

const MS: u64 = 1_000_000;

#[test]
fn a_start_names_its_steps_and_its_waits() {
    let start = StartRecord::new(500 * MS);
    assert!(start.mark(Step::Runs, || 521 * MS));
    assert!(start.mark(Step::Read, || 530 * MS));
    // Only the first time counts.
    assert!(!start.mark(Step::Read, || panic!("the step has its time")));
    start.read(4096, 2 * MS);
    start.read(131_072, 3 * MS);
    std::thread::scope(|all| {
        for _ in 0..4 {
            all.spawn(|| (0..100).for_each(|_| start.ran(MS)));
        }
    });
    for (part, count, ms) in [(Part::Inside, 300, 1), (Part::Copy, 40, 2), (Part::Wait, 5, 3)] {
        (0..count).for_each(|_| start.part(part, || ms * MS));
    }
    assert_eq!(start.line(), None, "the start has no picture yet");
    assert!(start.mark(Step::Picture, || 1312 * MS));
    let line = "first picture after 812 ms: guest runs 21, first read 30, window -, \
                2 reads with 132 KiB took 5 ms, processors worked 400 ms, 300 runs of the guest 300 ms, \
                40 copies of 2 MiB 80 ms, 0 empty 2 MiB 0 ms, 5 short waits 15 ms";
    assert_eq!(start.line().as_deref(), Some(line));
    // The work of the open program is no part of its start.
    start.read(4096, MS);
    start.ran(MS);
    start.part(Part::Copy, || panic!("nobody reads the clock for an open program"));
    assert!(!start.mark(Step::Picture, || 9000 * MS));
    assert_eq!(start.line().as_deref(), Some(line));
}

#[test]
fn a_guest_without_a_person_who_waits_has_no_record() {
    let start = StartRecord::new(0);
    start.part(Part::Inside, || panic!("nobody reads the clock for this guest"));
    start.mark(Step::Picture, || 5 * MS);
    assert_eq!(start.line(), None);
}
