use cranos_runtime::start_record::{Clock, Part, Request, StartRecord, Step, Stop};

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
            all.spawn(|| (0..100).for_each(|_| start.ran(MS, None)));
        }
    });
    for (part, count, ms) in [
        (Part::Inside, 300, 1),
        (Part::Copy, 40, 2),
        (Part::Wait, 5, 3),
        (Part::Taken, 2, 1),
        (Part::Direct, 7, 1),
    ] {
        (0..count).for_each(|_| start.part(part, || ms * MS));
    }
    for (stop, count, ns) in [
        (Stop::Io, 4182, 2_500),
        (Stop::Device, 3370, 12_000),
        (Stop::Hlt, 1, 0),
    ] {
        (0..count).for_each(|_| start.answered(stop, ns));
    }
    assert_eq!(start.line(), None, "the start has no picture yet");
    assert_eq!(start.stops(), None, "the start has no picture yet");
    assert!(start.mark(Step::Picture, || 1312 * MS));
    let line = "first picture after 812 ms: guest runs 21, first read 30, window -, \
                2 reads with 132 KiB took 5 ms, processors worked 400 ms, 300 runs of the guest 300 ms, \
                40 copies of 2 MiB 80 ms, 0 empty 2 MiB 0 ms, 5 short waits 15 ms, \
                2 reads waited for the desktop core 2 ms, 7 reads needed no desktop core 7 ms";
    assert_eq!(start.line().as_deref(), Some(line));
    // The work of the open program is no part of its start.
    start.read(4096, MS);
    start.ran(MS, None);
    start.part(Part::Copy, || {
        panic!("nobody reads the clock for an open program")
    });
    start.answered(Stop::Io, MS);
    assert!(!start.mark(Step::Picture, || 9000 * MS));
    assert_eq!(start.line().as_deref(), Some(line));
    let stops = "work of CranOS for the stops of the guest: device 3370 in 40.4 ms, io 4182 in 10.4 ms, hlt 1 in 0.0 ms";
    assert_eq!(start.stops().as_deref(), Some(stops));
}

#[test]
fn a_start_names_the_times_in_which_no_processor_worked() {
    let start = StartRecord::new(500 * MS);
    let none = || None;
    start.works(0, none, || 510 * MS);
    start.works(1, none, || panic!("another processor worked"));
    start.sleeps(0, || false, || panic!("the other processor goes on"));
    // The last processor goes to sleep. It tells this at each look for work.
    start.sleeps(1, || false, || 520 * MS);
    start.sleeps(1, || false, || panic!("the processor sleeps already"));
    start.works(0, || Some(0xEC), || 580 * MS);
    start.works(
        0,
        || panic!("the processor works already"),
        || panic!("the processor works already"),
    );
    for (at, ms, end) in [
        (600, 12, Some(0x35)),
        (620, 1, Some(0x35)),
        (640, 30, None),
        (680, 5, Some(0xFD)),
    ] {
        start.sleeps(0, || false, || at * MS);
        start.works(0, || end, || (at + ms) * MS);
    }
    start.card_asked();
    start.sleeps(0, || true, || 700 * MS);
    assert_eq!(start.waits(), None, "the start has no picture yet");
    assert!(start.mark(Step::Picture, || 708 * MS));
    let line = "no processor worked for 116 ms: 60 ms from 20 until the timer, \
                30 ms from 140 until a step without an interrupt, 12 ms from 100 until device 5, \
                8 ms from 200 until the picture with requests to the card and a disk, \
                5 ms from 180 until another processor";
    assert_eq!(start.waits().as_deref(), Some(line));
    let ends = "these 6 waits by their end: the timer: 1 in 60.0 ms, a step without an interrupt: 1 in 30.0 ms, \
                device 5: 2 in 13.0 ms, the picture: 1 in 8.0 ms, another processor: 1 in 5.0 ms. \
                Open requests in them: nothing: 5 in 108.0 ms, the card and a disk: 1 in 8.0 ms";
    assert_eq!(start.ends().as_deref(), Some(ends));
    start.works(0, none, || panic!("the start is over"));
    start.sleeps(0, || false, || panic!("the start is over"));
    assert_eq!(start.waits().as_deref(), Some(line));
}

#[test]
fn a_record_keeps_the_longest_waits() {
    let start = StartRecord::new(MS);
    start.works(3, || None, || 2 * MS);
    for nr in 1..=20 {
        start.sleeps(3, || false, || nr * 1000 * MS);
        start.works(3, || Some(0xEC), || (nr * 1000 + 2 + nr) * MS);
    }
    assert!(start.mark(Step::Picture, || 30_000 * MS));
    let line = start.waits().expect("the start has its picture");
    assert!(
        line.starts_with(
            "no processor worked for 250 ms: 22 ms from 19999 until the timer, 21 ms from"
        ),
        "{line}"
    );
    assert_eq!(line.matches("the timer").count(), 8, "{line}");
    assert!(line.ends_with("15 ms from 12999 until the timer"), "{line}");
}

#[test]
fn a_wait_goes_on_after_a_short_work() {
    let start = StartRecord::new(500 * MS);
    // The program waits for the card, and a helper looks for work every 4 ms. Each look takes 0.2 ms.
    start.card_asked();
    start.works(0, || None, || 550 * MS);
    start.sleeps(0, || false, || 550 * MS);
    for look in 1..=50 {
        start.works(
            0,
            || Some(if look == 50 { 0x32 } else { 0xEC }),
            || (550 + look * 4) * MS,
        );
        if look == 50 {
            start.card_worked(200 * MS);
        }
        start.sleeps(
            0,
            || look == 50,
            || (550 + look * 4) * MS + if look == 50 { 10 * MS } else { MS / 5 },
        );
    }
    start.works(0, || Some(0xEC), || 763 * MS);
    assert!(start.mark(Step::Picture, || 800 * MS));
    let line = "no processor worked for 193 ms: 190 ms in 50 pieces from 50, most until the timer with a request to the card, \
                3 ms from 260 until the timer with a request to a disk";
    assert_eq!(start.waits().as_deref(), Some(line));
    // Only the last piece ended with the device.
    let ends = "these 51 waits by their end: the timer: 50 in 189.4 ms, device 2: 1 in 3.8 ms. \
                Open requests in them: the card: 50 in 190.2 ms, a disk: 1 in 3.0 ms";
    assert_eq!(start.ends().as_deref(), Some(ends));
}

#[test]
fn a_start_names_the_sizes_of_its_requests_to_the_image() {
    let start = StartRecord::new(500 * MS);
    for (count, bytes, pieces) in [
        (3, 4096, 1),
        (2, 4097, 2),
        (40, 131_072, 32),
        (5, 253_952, 62),
        (1, 1 << 20, 4),
        (1, 4 << 20, 62),
    ] {
        (0..count).for_each(|_| start.answered_read(bytes, pieces, pieces >= 62));
    }
    start.copied(2 * MS, 7 * MS);
    start.copied(MS / 2, 4 * MS + MS / 10);
    assert_eq!(start.sizes(), None, "the start has no picture yet");
    assert!(start.mark(Step::Picture, || 900 * MS));
    let sizes = "52 requests to the image: 3 up to 4 KiB with 12 KiB, 2 up to 16 KiB with 8 KiB, \
                 45 up to 256 KiB with 6360 KiB, 1 up to 1 MiB with 1024 KiB, 1 above 1 MiB with 4096 KiB. \
                 Their memory lies in 1663 places, 6 requests are full. The copy took 11.1 ms, the memory for it 2.5 ms";
    assert_eq!(start.sizes().as_deref(), Some(sizes));
    // The open program reads more. This is no part of its start.
    start.answered_read(4096, 1, false);
    start.copied(MS, MS);
    assert_eq!(start.sizes().as_deref(), Some(sizes));
    assert_eq!(start.lines().last().as_deref(), Some(sizes));
}

#[test]
fn a_start_without_a_request_to_the_image_names_no_sizes() {
    let start = StartRecord::new(500 * MS);
    assert!(start.mark(Step::Picture, || 900 * MS));
    assert_eq!(start.sizes(), None);
}

#[test]
fn a_start_names_the_clock_of_its_processors() {
    let start = StartRecord::new(500 * MS);
    let slow = Clock {
        mhz: 2200,
        boost: false,
        celsius: 85,
    };
    let fast = Clock {
        mhz: 3500,
        boost: true,
        celsius: 83,
    };
    // One processor works on a slow core for 3 ms. The other one gets the wanted clock after 1 ms.
    start.wants(|| slow);
    start.ran(3 * MS, Some(6_600_000));
    start.ran(MS, Some(2_200_000));
    start.wants(|| fast);
    start.ran(2 * MS, Some(7_000_000));
    // The mean holds only the time with a count.
    start.ran(100 * MS, None);
    assert_eq!(start.clock(), None, "the start has no picture yet");
    assert!(start.mark(Step::Picture, || 900 * MS));
    let line = "the processors worked at 2633 MHz, CranOS wanted first 2200 MHz at 85 C and last 3500 MHz or more at 83 C";
    assert_eq!(start.clock().as_deref(), Some(line));
    start.ran(MS, Some(1));
    start.wants(|| panic!("the start is over"));
    start.cycles(|| panic!("the start is over"));
    assert_eq!(start.clock().as_deref(), Some(line));
    assert_eq!(start.lines().last().as_deref(), Some(line));
}

#[test]
fn a_core_without_a_count_has_no_clock() {
    let start = StartRecord::new(500 * MS);
    start.wants(|| Clock {
        mhz: 0,
        boost: false,
        celsius: 0,
    });
    start.ran(MS, None);
    assert!(start.mark(Step::Picture, || 900 * MS));
    assert_eq!(start.clock(), None);
}

#[test]
fn a_start_names_its_requests_to_the_card() {
    let start = StartRecord::new(500 * MS);
    // Two requests can wait at the same time.
    for (kind, ns) in [
        (0x010C, 2 * MS),
        (0x0207, 5 * MS),
        (0x0207, 7 * MS),
        (0x0208, MS / 5),
        (0x0202, 0),
    ] {
        start.requested(Request::of(kind), ns);
    }
    start.card_worked(9 * MS);
    start.card_worked(MS / 2);
    assert_eq!(start.card(), None, "the start has no picture yet");
    assert!(start.mark(Step::Picture, || 900 * MS));
    let line = "the card had a request for 9.5 ms: commands 2 in 12.0 ms, memory 1 in 2.0 ms, map 1 in 0.2 ms, other 1 in 0.0 ms";
    assert_eq!(start.card().as_deref(), Some(line));
    start.requested(Request::Map, MS);
    start.card_worked(MS);
    assert_eq!(start.card().as_deref(), Some(line), "the start is over");

    let without = StartRecord::new(500 * MS);
    assert!(without.mark(Step::Picture, || 900 * MS));
    assert_eq!(without.card(), None);
}

#[test]
fn a_stop_has_the_name_of_its_work() {
    for (code, address, msr, stop) in [
        (0x60, 0, 0, Stop::Intr),
        (0x64, 0, 0, Stop::Vintr),
        (0x78, 0, 0, Stop::Hlt),
        (0x7B, 0, 0, Stop::Io),
        (0x7C, 0, 0x830, Stop::X2apicMsr),
        (0x7C, 0, 0x4000_0070, Stop::HvApicMsr),
        (0x7C, 0, 0x4000_0072, Stop::HvApicMsr),
        (0x7C, 0, 0x48, Stop::SpecCtrlMsr),
        (0x7C, 0, 0x49, Stop::SpecCtrlMsr),
        (0x7C, 0, 0x1B, Stop::Msr),
        (0x72, 0, 0x830, Stop::Cpuid),
        (0x81, 0, 0, Stop::Vmmcall),
        (0x400, 0xD000_1050, 0, Stop::Device),
        (0x400, 0xFEE0_00B0, 0, Stop::Device),
        (0x400, 0xBFFF_FFFF, 0, Stop::Memory),
        (0x400, 0x1_0000_0000, 0, Stop::Memory),
        (0x77, 0, 0, Stop::Other),
    ] {
        assert_eq!(
            Stop::of(code, address, msr),
            stop,
            "{code:#x} {address:#x} {msr:#x}"
        );
    }
    let nvme_bar = Some(0x7_FFFF_C000..0x8_0000_0000);
    let xhci_bar = Some(0x7_FFFF_8000..0x7_FFFF_C000);
    assert_eq!(
        Stop::of_with_bars(0x400, 0x7_FFFF_D010, 0, nvme_bar.clone(), xhci_bar.clone()),
        Stop::Disk
    );
    assert_eq!(
        Stop::of_with_bars(0x400, 0x7_FFFF_8020, 0, nvme_bar.clone(), xhci_bar.clone()),
        Stop::Device
    );
    assert_eq!(
        Stop::of_with_bars(0x400, 0x1_0000_0000, 0, nvme_bar.clone(), xhci_bar.clone()),
        Stop::Memory
    );
    assert_eq!(
        Stop::of_with_bars(0x7C, 0x7_FFFF_D010, 0x48, nvme_bar, xhci_bar),
        Stop::SpecCtrlMsr
    );
}

#[test]
fn a_guest_without_a_person_who_waits_has_no_record() {
    let start = StartRecord::new(0);
    start.part(Part::Inside, || {
        panic!("nobody reads the clock for this guest")
    });
    start.answered(Stop::Io, MS);
    start.mark(Step::Picture, || 5 * MS);
    assert_eq!((start.line(), start.stops()), (None, None));
}

#[test]
fn a_start_in_another_system_names_only_what_happened() {
    let start = StartRecord::of_other_system(500 * MS);
    assert!(start.mark(Step::Runs, || 540 * MS));
    start.works(0, || None, || 540 * MS);
    assert!(start.mark(Step::Told, || 560 * MS));
    start.part(Part::Inside, || MS);
    start.part(Part::Lock, || 3 * MS);
    start.part(Part::Lock, || 4 * MS);
    start.sleeps(0, || false, || 600 * MS);
    // Linux would call them the timer and a device.
    start.works(0, || Some(0xEC), || 640 * MS);
    start.sleeps(0, || false, || 700 * MS);
    start.works(0, || Some(0x35), || 720 * MS);
    assert!(start.mark(Step::Opened, || 730 * MS));
    assert_eq!(start.lines().count(), 0, "the start has no picture yet");
    assert!(start.mark(Step::Picture, || 900 * MS));
    let lines: Vec<_> = start.lines().collect();
    assert_eq!(
        lines,
        [
            "first picture after 400 ms: guest runs 40, first read -, told the system 60, program opened 230, window -, \
         0 reads with 0 KiB took 0 ms, processors worked 0 ms, 1 runs of the guest 1 ms, 2 waits for another processor 7 ms",
            "work of CranOS for the stops of the guest",
            "no processor worked for 60 ms: 40 ms from 100 until interrupt 0xec, 20 ms from 200 until interrupt 0x35",
        ]
    );
}
