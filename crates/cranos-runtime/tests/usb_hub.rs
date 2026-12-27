use cranos_runtime::usb_hub::{Port, Position, Started, Status, Step};

const MS: u64 = 1_000_000;
const HIGH: u32 = 3;
const SUPER: u32 = 4;

const CONNECTED: u16 = 1;
const ENABLED: u16 = 1 << 1;
const IN_RESET: u16 = 1 << 4;
const POWER: u16 = 1 << 8;

struct Desk {
    port: Port,
    now: u64,
    status: Status,
    reset_ends: Option<u64>,
    needs: u32,
    resets: u32,
    speed: u32,
    steps: Vec<(u64, Step)>,
}

impl Desk {
    fn new() -> Self {
        let status = Status {
            now: POWER,
            changes: 0,
        };
        Self {
            port: Port::new(100 * MS),
            now: 0,
            status,
            reset_ends: None,
            needs: 1,
            resets: 0,
            speed: HIGH,
            steps: Vec::new(),
        }
    }

    fn change(&mut self, bits: u16) {
        self.status.changes |= bits;
        self.port.has_news();
    }

    fn plug(&mut self) {
        self.status.now = POWER | CONNECTED;
        self.change(1);
    }

    fn pull(&mut self) {
        self.status.now = POWER;
        self.reset_ends = None;
        self.change(1);
    }

    fn run(&mut self, ms: u64, result: Started) -> Vec<Step> {
        let first = self.steps.len();
        for _ in 0..ms / 5 {
            self.now += 5 * MS;
            if self.reset_ends.is_some_and(|end| self.now >= end) {
                self.reset_ends = None;
                let enabled = if self.resets >= self.needs {
                    ENABLED
                } else {
                    0
                };
                self.status.now = POWER | CONNECTED | enabled;
                self.change(1 << 4);
            }
            if !self.port.is_due(self.now) {
                continue;
            }
            let step = self.port.look(self.status, self.speed, self.now);
            self.status.changes = 0;
            match step {
                Step::Nothing => continue,
                Step::Reset => {
                    self.status.now |= IN_RESET;
                    self.reset_ends = Some(self.now + 50 * MS);
                    self.resets += 1;
                }
                Step::Start(_) => self.port.started(result, self.now),
                Step::Forget => {}
            }
            self.steps.push((self.now / MS, step));
        }
        self.steps[first..].iter().map(|(_, step)| *step).collect()
    }
}

#[test]
fn a_device_starts_after_its_plug_settles_and_its_reset() {
    let mut desk = Desk::new();
    assert_eq!(desk.run(1000, Started::Yes), []);
    desk.plug();
    assert_eq!(desk.run(1000, Started::Yes), [Step::Reset, Step::Start(1)]);
    let [(reset, _), (start, _)] = desk.steps[..] else {
        panic!()
    };
    assert!(
        (1150..1170).contains(&reset) && (75..100).contains(&(start - reset)),
        "{:?}",
        desk.steps
    );
    assert_eq!(
        desk.run(60_000, Started::Yes),
        [],
        "a port at rest needs no work"
    );
    desk.pull();
    assert_eq!(desk.run(1000, Started::Yes), [Step::Forget]);
    desk.plug();
    assert_eq!(desk.run(1000, Started::Yes), [Step::Reset, Step::Start(1)]);
}

#[test]
fn a_device_from_the_start_needs_no_change() {
    let mut desk = Desk::new();
    desk.status.now = POWER | CONNECTED;
    assert_eq!(desk.run(95, Started::Yes), [], "the port has no power yet");
    assert_eq!(desk.run(1000, Started::Yes), [Step::Reset, Step::Start(1)]);
}

#[test]
fn a_quick_swap_ends_the_first_device() {
    let mut desk = Desk::new();
    desk.plug();
    desk.run(1000, Started::Yes);
    // The driver sees only the second device.
    desk.plug();
    assert_eq!(
        desk.run(1000, Started::Yes),
        [Step::Forget, Step::Reset, Step::Start(1)]
    );
}

#[test]
fn a_device_gets_four_tries() {
    let mut desk = Desk::new();
    desk.plug();
    assert_eq!(
        desk.run(10_000, Started::NotYet),
        [Step::Reset, Step::Start(1)].repeat(4)
    );
    assert_eq!(desk.run(60_000, Started::Yes), []);
    // The next plug gets new tries.
    desk.pull();
    assert_eq!(desk.run(1000, Started::Yes), [Step::Forget]);
    desk.plug();
    assert_eq!(desk.run(1000, Started::Yes), [Step::Reset, Step::Start(1)]);
}

#[test]
fn a_device_can_need_a_second_reset() {
    let mut desk = Desk::new();
    desk.needs = 2;
    desk.plug();
    assert_eq!(
        desk.run(3000, Started::Yes),
        [Step::Reset, Step::Reset, Step::Start(1)]
    );
}

#[test]
fn a_device_without_a_driver_stays_alone() {
    let mut desk = Desk::new();
    desk.plug();
    assert_eq!(
        desk.run(1000, Started::Never),
        [Step::Reset, Step::Start(1)]
    );
    assert_eq!(desk.run(60_000, Started::Yes), []);
    desk.pull();
    assert_eq!(
        desk.run(1000, Started::Yes),
        [Step::Forget],
        "the list of the devices has it"
    );
}

#[test]
fn a_port_that_the_hub_switched_off_starts_again() {
    let mut desk = Desk::new();
    desk.plug();
    desk.run(1000, Started::Yes);
    desk.status.now = POWER | CONNECTED;
    desk.change(1 << 1);
    assert_eq!(
        desk.run(1000, Started::Yes),
        [Step::Forget, Step::Reset, Step::Start(1)]
    );
}

#[test]
fn a_pull_in_the_middle_of_a_start_ends_it() {
    for ms in [100, 170, 215] {
        let mut desk = Desk::new();
        desk.run(200, Started::Yes);
        desk.plug();
        desk.run(ms, Started::Yes);
        desk.pull();
        let steps = desk.run(5000, Started::Yes);
        assert!(
            !steps
                .iter()
                .any(|step| matches!(step, Step::Start(_) | Step::Forget)),
            "{ms}: {:?}",
            desk.steps
        );
    }
}

#[test]
fn the_speed_comes_from_the_port() {
    let status = |bits: u16| Status {
        now: POWER | CONNECTED | ENABLED | bits,
        changes: 0,
    };
    let start = |status: Status, hub: u32| {
        let mut port = Port::new(0);
        port.look(status, hub, 0);
        port.look(status, hub, 200 * MS);
        port.look(status, hub, 210 * MS);
        port.look(status, hub, 300 * MS)
    };
    assert_eq!(start(status(0), HIGH), Step::Start(1));
    assert_eq!(start(status(1 << 9), HIGH), Step::Start(2));
    assert_eq!(start(status(1 << 10), HIGH), Step::Start(3));
    // A hub for USB 3 has other bits in these places.
    assert_eq!(start(status(1 << 9), SUPER), Step::Start(SUPER));
}

#[test]
fn each_change_has_a_feature_that_clears_it() {
    let status = Status::from_bytes([0x03, 0x01, 0b1001_0001, 0]);
    assert_eq!((status.now, status.changes), (0x0103, 0x91));
    assert_eq!(status.features().collect::<Vec<_>>(), [16, 20, 26]);
    assert_eq!(
        Status {
            now: 0,
            changes: 0xFF
        }
        .features()
        .count(),
        8
    );
}

#[test]
fn a_hub_holds_the_devices_behind_it() {
    let at = |root_port, route| Position { root_port, route };
    let hub = at(2, 0x3);
    for (other, inside) in [
        (at(2, 0x3), true),
        (at(2, 0x13), true),
        (at(2, 0xF13), true),
        (at(2, 0x4), false),
        (at(2, 0x31), false),
        (at(1, 0x3), false),
        (at(2, 0), false),
    ] {
        assert_eq!(hub.holds(other), inside, "{other:?}");
    }
    assert!(
        at(2, 0).holds(at(2, 0)) && at(2, 0).holds(at(2, 0x12345)) && !at(2, 0).holds(at(3, 0))
    );
    assert!(
        at(2, 0x21).holds(at(2, 0x321))
            && !at(2, 0x21).holds(at(2, 0x31))
            && !at(2, 0x21).holds(at(2, 0x1))
    );
}
