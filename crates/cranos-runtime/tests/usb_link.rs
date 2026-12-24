//! A host controller and a stick in memory check the steps after an error. Each side has its own
//! packet count, like the hardware.
use cranos_runtime::usb_storage::{Broken, Endpoint, Host, Link, Order, PIECE, Trouble, Wire};
use std::cell::RefCell;
use std::collections::HashMap;
use std::future::Future;
use std::task::{Context, Poll, Waker};

fn now<T>(job: impl Future<Output = T>) -> T {
    match std::pin::pin!(job).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(result) => result,
        Poll::Pending => panic!("the link waits"),
    }
}

const INPUT: Endpoint = Endpoint::new(0x81);
const OUTPUT: Endpoint = Endpoint::new(0x02);
/// The code of the controller for an order that does not fit to the state of the endpoint.
const WRONG_STATE: u32 = 19;

#[derive(Clone, Copy, Debug, PartialEq)]
enum State {
    Runs,
    Halted,
    Stopped,
}

/// One endpoint at both sides of the cable.
#[derive(Clone, Copy, Debug)]
struct Ends {
    state: State,
    /// The controller still holds a transfer that did not end.
    holds: bool,
    /// The packet counts of the controller and of the stick.
    counts: [u8; 2],
    stick_halted: bool,
}

/// What happens to the next bulk transfer.
#[derive(Clone, Copy, PartialEq)]
enum Next {
    Stall(usize),
    Error,
    Silence,
}

#[derive(Default)]
struct Machine {
    ends: HashMap<u8, Ends>,
    next: Option<Next>,
    /// The stick refuses control requests. `Silence`: it gives no answer.
    control: Option<Next>,
    /// The cable is out after this number of orders.
    leaves: Option<usize>,
    orders: Vec<Order>,
    pauses: Vec<u64>,
    buffer: Vec<u8>,
}

struct Bus(RefCell<Machine>);

impl Bus {
    fn new(next: Option<Next>) -> Self {
        let fresh = Ends { state: State::Runs, holds: false, counts: [1, 1], stick_halted: false };
        let ends = [1, INPUT.place, OUTPUT.place].map(|place| (place, fresh)).into();
        Self(RefCell::new(Machine { ends, next, ..Machine::default() }))
    }

    fn link(&self) -> Link<&Self> {
        Link::new(self, 5, INPUT, OUTPUT, 0)
    }

    fn orders(&self) -> Vec<Order> {
        self.0.borrow().orders.clone()
    }

    /// Both sides agree, and no old transfer is left.
    fn assert_ready(&self) {
        for (place, ends) in &self.0.borrow().ends {
            assert!(!ends.holds, "the endpoint {place} holds an old transfer");
            assert!(ends.state != State::Halted && !ends.stick_halted, "the endpoint {place} is halted");
            // A control request starts its own count.
            assert!(*place == 1 || ends.counts[0] == ends.counts[1], "the packet counts of the endpoint {place}");
        }
    }
}

impl Host for &Bus {
    async fn ask(&self, order: Order, limit: u64) -> Result<usize, Trouble> {
        assert!(limit > 0);
        let machine = &mut *self.0.borrow_mut();
        machine.orders.push(order);
        if machine.leaves.is_some_and(|last| machine.orders.len() > last) {
            return Err(Trouble::Gone);
        }
        match order {
            Order::Bulk { input, len } => {
                let place = if input { INPUT.place } else { OUTPUT.place };
                let ends = machine.ends.get_mut(&place).unwrap();
                assert!(ends.state != State::Halted, "a transfer on a halted endpoint");
                assert!(!ends.holds, "a transfer behind an old one");
                ends.state = State::Runs;
                match machine.next.take() {
                    None if ends.stick_halted => {
                        ends.state = State::Halted;
                        return Err(Trouble::Stall(0));
                    }
                    None if ends.counts[0] != ends.counts[1] => {}
                    None => {
                        ends.counts = ends.counts.map(|count| count ^ 1);
                        return Ok(len);
                    }
                    Some(Next::Stall(moved)) => {
                        (ends.state, ends.stick_halted) = (State::Halted, true);
                        return Err(Trouble::Stall(moved));
                    }
                    Some(Next::Error) => {
                        ends.state = State::Halted;
                        // The stick got the packet, but its answer was lost.
                        ends.counts[1] ^= 1;
                        return Err(Trouble::Code(4));
                    }
                    Some(Next::Silence) => {}
                }
                ends.holds = true;
                Err(Trouble::Late)
            }
            Order::Control(setup) => {
                let ends = machine.ends.get_mut(&1).unwrap();
                assert!(ends.state != State::Halted && !ends.holds, "a request on a halted endpoint");
                ends.state = State::Runs;
                match machine.control {
                    None => {}
                    Some(Next::Silence) => {
                        ends.holds = true;
                        return Err(Trouble::Late);
                    }
                    Some(_) => {
                        ends.state = State::Halted;
                        return Err(Trouble::Stall(0));
                    }
                }
                let [kind, request, .., index, _, _, _] = setup.to_le_bytes();
                match (kind, request) {
                    (0x02, 1) => {
                        let cleared = machine.ends.get_mut(&Endpoint::new(index).place).unwrap();
                        (cleared.stick_halted, cleared.counts[1]) = (false, 0);
                    }
                    (0x21, 0xFF) => assert_eq!(index, 5, "the interface"),
                    other => panic!("unknown request {other:?}"),
                }
                Ok(0)
            }
            Order::Stop(place) => {
                let ends = machine.ends.get_mut(&place).unwrap();
                if ends.state != State::Runs {
                    return Err(Trouble::Code(WRONG_STATE));
                }
                ends.state = State::Stopped;
                Ok(0)
            }
            Order::Unhalt(place) => {
                let ends = machine.ends.get_mut(&place).unwrap();
                if ends.state != State::Halted {
                    return Err(Trouble::Code(WRONG_STATE));
                }
                (ends.state, ends.counts[0]) = (State::Stopped, 0);
                Ok(0)
            }
            Order::Rewind(place) => {
                let ends = machine.ends.get_mut(&place).unwrap();
                if ends.state != State::Stopped {
                    return Err(Trouble::Code(WRONG_STATE));
                }
                ends.holds = false;
                Ok(0)
            }
            Order::Renew => {
                for place in [INPUT.place, OUTPUT.place] {
                    let ends = machine.ends.get_mut(&place).unwrap();
                    assert!(ends.state != State::Runs || !ends.holds, "the endpoint {place} still runs");
                    (ends.state, ends.holds, ends.counts[0]) = (State::Runs, false, 0);
                }
                Ok(0)
            }
        }
    }

    async fn pause(&self, ns: u64) {
        self.0.borrow_mut().pauses.push(ns);
    }

    fn put(&self, data: &[u8]) {
        self.0.borrow_mut().buffer = data.to_vec();
    }

    fn get(&self, len: usize) -> Vec<u8> {
        vec![7; len]
    }

    fn note(&self, _: Order, _: Trouble) {}
}

#[test]
fn the_places_come_from_the_addresses() {
    assert_eq!((INPUT.place, OUTPUT.place), (3, 4));
    assert_eq!((Endpoint::new(0x8F).place, Endpoint::new(0x0F).place), (31, 30));
}

#[test]
fn a_transfer_needs_one_order() {
    let bus = Bus::new(None);
    let mut link = bus.link();
    assert_eq!(now(link.output(&[1, 2, 3], 9)), Ok(3));
    assert_eq!(bus.0.borrow().buffer, [1, 2, 3]);
    assert_eq!(now(link.input(4, 9)), Ok(vec![7; 4]));
    // The buffer has this size.
    assert_eq!(now(link.input(PIECE + 1, 9)).unwrap().len(), PIECE);
    assert_eq!(bus.orders().len(), 3);
    assert_eq!((link.tag(), link.tag()), (1, 2));
}

#[test]
fn a_stall_keeps_the_bytes_before_it() {
    for (input, end) in [(true, INPUT), (false, OUTPUT)] {
        let bus = Bus::new(Some(Next::Stall(100)));
        let mut link = bus.link();
        if input {
            assert_eq!(now(link.input(512, 9)), Ok(vec![7; 100]));
        } else {
            assert_eq!(now(link.output(&[0; 512], 9)), Ok(100));
        }
        let steps = &bus.orders()[1..];
        assert_eq!(steps[..2], [Order::Unhalt(end.place), Order::Rewind(end.place)]);
        assert_eq!(steps.len(), 3, "{steps:?}");
        bus.assert_ready();
        assert_eq!(now(link.output(&[0; 31], 9)), Ok(31));
        assert_eq!(now(link.input(13, 9)).unwrap().len(), 13);
    }
}

#[test]
fn after_a_reset_both_sides_agree() {
    for next in [Next::Error, Next::Silence] {
        for input in [true, false] {
            let bus = Bus::new(Some(next));
            let mut link = bus.link();
            let failed = if input { now(link.input(512, 9)).err() } else { now(link.output(&[0; 31], 9)).err() };
            assert_eq!(failed, Some(Broken::Failed));
            assert_eq!(now(link.reset()), Ok(()));
            assert!(bus.0.borrow().pauses.iter().sum::<u64>() >= 20_000_000, "the stick needs time");
            bus.assert_ready();
            assert_eq!(now(link.output(&[0; 31], 9)), Ok(31));
            assert_eq!(now(link.input(13, 9)).unwrap().len(), 13);
        }
    }
}

#[test]
fn a_stick_that_refuses_the_reset_can_try_again() {
    for control in [Next::Error, Next::Silence] {
        let bus = Bus::new(Some(Next::Silence));
        let mut link = bus.link();
        assert_eq!(now(link.input(512, 9)), Err(Broken::Failed));
        bus.0.borrow_mut().control = Some(control);
        assert_eq!(now(link.reset()), Err(Broken::Failed));
        bus.0.borrow_mut().control = None;
        assert_eq!(now(link.reset()), Ok(()));
        bus.assert_ready();
        assert_eq!(now(link.output(&[0; 31], 9)), Ok(31));
    }
}

#[test]
fn no_order_follows_when_the_stick_is_gone() {
    let bus = Bus::new(None);
    now(bus.link().reset()).unwrap();
    for last in 0..bus.orders().len() {
        let bus = Bus::new(None);
        bus.0.borrow_mut().leaves = Some(last);
        assert_eq!(now(bus.link().reset()), Err(Broken::Gone));
        assert_eq!(bus.orders().len(), last + 1, "after {last} orders");
    }
}
