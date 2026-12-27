use cranos_runtime::start_record::{Part, StartRecord, Step, Stop};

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
    for (part, count, ms) in [(Part::Inside, 300, 1), (Part::Copy, 40, 2), (Part::Wait, 5, 3), (Part::Taken, 2, 1)] {
        (0..count).for_each(|_| start.part(part, || ms * MS));
    }
    for (stop, count, ns) in [(Stop::Io, 4182, 2_500), (Stop::Device, 3370, 12_000), (Stop::Hlt, 1, 0)] {
        (0..count).for_each(|_| start.answered(stop, ns));
    }
    assert_eq!(start.line(), None, "the start has no picture yet");
    assert_eq!(start.stops(), None, "the start has no picture yet");
    assert!(start.mark(Step::Picture, || 1312 * MS));
    let line = "first picture after 812 ms: guest runs 21, first read 30, window -, \
                2 reads with 132 KiB took 5 ms, processors worked 400 ms, 300 runs of the guest 300 ms, \
                40 copies of 2 MiB 80 ms, 0 empty 2 MiB 0 ms, 5 short waits 15 ms, \
                2 reads waited for the desktop core 2 ms";
    assert_eq!(start.line().as_deref(), Some(line));
    // The work of the open program is no part of its start.
    start.read(4096, MS);
    start.ran(MS);
    start.part(Part::Copy, || panic!("nobody reads the clock for an open program"));
    start.answered(Stop::Io, MS);
    assert!(!start.mark(Step::Picture, || 9000 * MS));
    assert_eq!(start.line().as_deref(), Some(line));
    let stops = "work of CranOS for the stops of the guest: device 3370 in 40.4 ms, io 4182 in 10.4 ms, hlt 1 in 0.0 ms";
    assert_eq!(start.stops().as_deref(), Some(stops));
}

#[test]
fn a_stop_has_the_name_of_its_work() {
    for (code, address, msr, stop) in [
        (0x60, 0, 0, Stop::Intr),
        (0x64, 0, 0, Stop::Vintr),
        (0x78, 0, 0, Stop::Hlt),
        (0x7B, 0, 0, Stop::Io),
        (0x7C, 0, 0x830, Stop::X2apicMsr),
        (0x7C, 0, 0x1B, Stop::Msr),
        (0x72, 0, 0x830, Stop::Cpuid),
        (0x81, 0, 0, Stop::Vmmcall),
        (0x400, 0xD000_1050, 0, Stop::Device),
        (0x400, 0xFEE0_00B0, 0, Stop::Device),
        (0x400, 0xBFFF_FFFF, 0, Stop::Memory),
        (0x400, 0x1_0000_0000, 0, Stop::Memory),
        (0x77, 0, 0, Stop::Other),
    ] {
        assert_eq!(Stop::of(code, address, msr), stop, "{code:#x} {address:#x} {msr:#x}");
    }
}

#[test]
fn a_guest_without_a_person_who_waits_has_no_record() {
    let start = StartRecord::new(0);
    start.part(Part::Inside, || panic!("nobody reads the clock for this guest"));
    start.answered(Stop::Io, MS);
    start.mark(Step::Picture, || 5 * MS);
    assert_eq!((start.line(), start.stops()), (None, None));
}
