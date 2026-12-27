use cranos_runtime::nvme_recovery::*;

const MS: u64 = 1_000_000;

struct Device {
    csts: u32,
    present: bool,
    enabled: bool,
    bus_master: bool,
    held: Option<u16>,
    abort_works: bool,
    stops: bool,
    starts: bool,
    fatal_start: bool,
    setup: Setup,
    aborts: Vec<u16>,
    resets: usize,
}

impl Device {
    fn new() -> Self {
        Self {
            csts: READY,
            present: true,
            enabled: true,
            bus_master: true,
            held: None,
            abort_works: true,
            stops: true,
            starts: true,
            fatal_start: false,
            setup: Setup::Done,
            aborts: Vec::new(),
            resets: 0,
        }
    }

    fn may_write_memory(&self) -> bool {
        self.present && self.bus_master && self.held.is_some()
    }
}

impl Controller for Device {
    fn status(&mut self) -> Option<u32> {
        if !self.present {
            return None;
        }
        if !self.enabled && self.stops {
            self.held = None;
            self.csts = 0;
        } else if self.enabled && self.csts & READY == 0 && self.starts {
            self.csts = if self.fatal_start { FATAL } else { READY };
        }
        Some(self.csts)
    }
    fn abort(&mut self, cid: u16) -> bool {
        self.aborts.push(cid);
        true
    }
    fn lost_command(&mut self) -> Lost {
        if self.abort_works {
            self.held = None;
        }
        if self.held.is_some() {
            Lost::Pending
        } else {
            Lost::Finished
        }
    }
    fn disable(&mut self) {
        self.enabled = false;
    }
    fn isolate(&mut self) {
        self.bus_master = false;
    }
    fn enable(&mut self) {
        assert!(
            !self.may_write_memory(),
            "the queues are reused while the device owns them"
        );
        self.enabled = true;
        self.bus_master = true;
        self.resets += 1;
    }
    fn setup(&mut self) -> Setup {
        self.setup
    }
    fn restore(&mut self) -> bool {
        if self.present {
            (self.enabled, self.csts, self.held) = (false, 0, None);
        }
        self.present
    }
}

fn run(r: &mut Recovery, d: &mut Device, now: &mut u64, limit: u64) -> Vec<Event> {
    let mut events = Vec::new();
    for _ in 0..limit {
        *now += MS;
        events.extend(r.step(*now, d));
        if r.is_ready() {
            assert!(
                !d.may_write_memory(),
                "a ready queue still has an old owner"
            );
            break;
        }
    }
    events
}

#[test]
fn a_finished_abort_needs_no_reset() {
    let (mut r, mut d, mut now) = (Recovery::new(500), Device::new(), 0);
    d.held = Some(7);
    let before = r.epoch();
    assert_eq!(
        r.fault(now, Fault::Timeout(7), &mut d),
        Some(Event::AbortSent(7))
    );
    assert_eq!(r.health(), Health::Recovering);
    assert_eq!(run(&mut r, &mut d, &mut now, 100), [Event::Finished]);
    assert_eq!((d.aborts, d.resets, r.epoch()), (vec![7], 0, before));
}

#[test]
fn an_abort_without_effect_leads_to_a_reset() {
    let (mut r, mut d, mut now) = (Recovery::new(500), Device::new(), 0);
    (d.held, d.abort_works) = (Some(7), false);
    let before = r.epoch();
    r.fault(now, Fault::Timeout(7), &mut d);
    assert_eq!(
        run(&mut r, &mut d, &mut now, 30_000),
        [Event::ResetStarted, Event::ResetDone]
    );
    assert!((25_000 * MS..25_100 * MS).contains(&now), "{now}");
    assert_eq!(d.resets, 1);
    assert_ne!(r.epoch(), before);
}

#[test]
fn a_fatal_status_resets_without_an_abort() {
    let (mut r, mut d, mut now) = (Recovery::new(500), Device::new(), 0);
    (d.held, d.csts) = (Some(7), READY | FATAL);
    assert_eq!(
        r.fault(now, Fault::Timeout(7), &mut d),
        Some(Event::ResetStarted)
    );
    assert_eq!(run(&mut r, &mut d, &mut now, 100), [Event::ResetDone]);
    assert!(d.aborts.is_empty());
}

#[test]
fn a_controller_that_does_not_stop_loses_the_bus() {
    let (mut r, mut d, mut now) = (Recovery::new(1_000), Device::new(), 0);
    (d.held, d.abort_works, d.stops) = (Some(7), false, false);
    r.fault(now, Fault::Broken, &mut d);
    let events = run(&mut r, &mut d, &mut now, 1_500);
    assert_eq!(events, [Event::Failed("the controller does not stop")]);
    assert_eq!(r.health(), Health::Failed);
    assert!(!d.bus_master && d.resets == 0, "the queues stay untouched");
    // A later try finds a controller that works again.
    d.stops = true;
    assert_eq!(run(&mut r, &mut d, &mut now, 10_000), [Event::ResetDone]);
    assert_eq!(r.health(), Health::Ready);
}

#[test]
fn a_disk_that_stays_broken_reports_once_and_waits_longer() {
    let (mut r, mut d, mut now) = (Recovery::new(1_000), Device::new(), 0);
    d.fatal_start = true;
    r.fault(now, Fault::Broken, &mut d);
    let events = run(&mut r, &mut d, &mut now, 300_000);
    assert_eq!(
        events,
        [Event::Failed(
            "the controller reports a fatal error after the reset"
        )]
    );
    assert_eq!(r.health(), Health::Failed);
    assert!((6..=9).contains(&d.resets), "{} tries in 300 s", d.resets);
}

#[test]
fn commands_that_never_finish_do_not_cause_endless_resets() {
    let (mut r, mut d, mut now) = (Recovery::new(500), Device::new(), 0);
    d.abort_works = false;
    let mut events = Vec::new();
    for cid in 1..=4 {
        d.held = Some(cid);
        events.extend(r.fault(now, Fault::Timeout(cid), &mut d));
        if r.health() == Health::Failed {
            break;
        }
        events.extend(run(&mut r, &mut d, &mut now, 30_000));
    }
    assert_eq!(
        events.last(),
        Some(&Event::Failed("the disk lost several commands in a row"))
    );
    assert_eq!(d.resets, 3);
    // One answered command starts the count again.
    assert_eq!(run(&mut r, &mut d, &mut now, 10_000), [Event::ResetDone]);
    r.answered();
    d.held = Some(9);
    assert_eq!(
        r.fault(now, Fault::Timeout(9), &mut d),
        Some(Event::AbortSent(9))
    );
}

#[test]
fn a_removed_disk_waits_for_its_return() {
    let (mut r, mut d, mut now) = (Recovery::new(500), Device::new(), 0);
    let old = Client::new(r.epoch());
    (d.held, d.present) = (Some(7), false);
    assert_eq!(
        r.fault(now, Fault::Timeout(7), &mut d),
        Some(Event::Removed)
    );
    assert!(run(&mut r, &mut d, &mut now, 5_000).is_empty());
    assert_eq!(r.health(), Health::Removed);
    d.present = true;
    assert_eq!(
        run(&mut r, &mut d, &mut now, 2_000),
        [Event::Returned, Event::ResetDone]
    );
    assert!(
        old.check(r.epoch()).is_err(),
        "an old mount works on a returned disk"
    );
    assert!(Client::new(r.epoch()).check(r.epoch()).is_ok());
}

#[test]
fn another_disk_in_the_same_slot_is_refused() {
    let (mut r, mut d, mut now) = (Recovery::new(500), Device::new(), 0);
    let old = Client::new(r.epoch());
    d.present = false;
    r.fault(now, Fault::Broken, &mut d);
    (d.present, d.setup) = (true, Setup::Refused("another disk is in the slot"));
    let events = run(&mut r, &mut d, &mut now, 3_000);
    assert_eq!(
        events,
        [
            Event::Returned,
            Event::Failed("another disk is in the slot")
        ]
    );
    assert!(!d.bus_master);
    // The right disk comes back after that. Old mounts still end.
    d.setup = Setup::Done;
    assert_eq!(run(&mut r, &mut d, &mut now, 10_000), [Event::ResetDone]);
    assert!(old.check(r.epoch()).is_err());
}

#[test]
fn a_disk_can_leave_in_every_step() {
    for leave in 0..1_010 {
        let (mut r, mut d, mut now) = (Recovery::new(500), Device::new(), 0);
        (d.held, d.abort_works) = (Some(7), false);
        r.fault(now, Fault::Timeout(7), &mut d);
        run(&mut r, &mut d, &mut now, leave);
        if r.is_ready() {
            assert!(leave > 1_000);
            continue;
        }
        d.present = false;
        assert_eq!(
            run(&mut r, &mut d, &mut now, 2),
            [Event::Removed],
            "after {leave} ms"
        );
    }
}

#[test]
fn a_reset_between_a_write_and_its_flush_fails_the_flush() {
    let (mut r, mut d, mut now) = (Recovery::new(500), Device::new(), 0);
    let mut writer = Client::new(r.epoch());
    let mut idle = Client::new(r.epoch());
    writer.wrote(r.epoch());
    idle.wrote(r.epoch());
    idle.flushed();
    r.fault(now, Fault::Broken, &mut d);
    run(&mut r, &mut d, &mut now, 100);
    assert!(writer.check(r.epoch()).is_err());
    // A later write does not hide the lost one.
    writer.wrote(r.epoch());
    assert!(writer.check(r.epoch()).is_err());
    assert!(
        idle.check(r.epoch()).is_ok(),
        "everything of this client was flushed"
    );
}

#[test]
fn command_identifiers_continue_and_skip_the_reserved_value() {
    let mut ids = CommandIds::default();
    let first: Vec<u16> = (0..3).map(|_| ids.next()).collect();
    assert_eq!(first, [1, 2, 3]);
    let all: Vec<u16> = (0..0xFFFF).map(|_| ids.next()).collect();
    assert!(!all.contains(&0xFFFF) && !all.contains(&0));
    assert_eq!(
        all[0xFFFE - 1],
        3,
        "each identifier returns after all others"
    );
}
