use cranos_runtime::start_record::{StartRecord, Step};

const MS: u64 = 1_000_000;

#[test]
fn a_start_names_its_steps_and_its_waits() {
    let start = StartRecord::new(500 * MS);
    start.mark(Step::Runs, || 521 * MS);
    start.mark(Step::Command, || 524 * MS);
    start.mark(Step::Read, || 530 * MS);
    // Only the first time counts.
    start.mark(Step::Read, || panic!("the step has its time"));
    start.read(4096, 2 * MS);
    start.read(131_072, 3 * MS);
    std::thread::scope(|all| {
        for _ in 0..4 {
            all.spawn(|| (0..100).for_each(|_| start.ran(MS)));
        }
    });
    assert_eq!(
        start.line(1312 * MS),
        "first picture after 812 ms: guest runs 21, command 24, first read 30, window -, \
         2 reads with 132 KiB took 5 ms, processors worked 400 ms"
    );
}
