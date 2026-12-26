//! The steps of a host controller behind the transfers of a stick, also after an error.
//!
//! Both sides count the packets of an endpoint with one bit. After an error the counts must be equal
//! again. If they are not, the stick takes the next packet for an old one.
use super::{Broken, Moved, PIECE, Wire};
use alloc::vec::Vec;
use core::future::Future;

const MS: u64 = 1_000_000;
// A control request and a command of the controller end in this time.
const CONTROL: u64 = 2_000 * MS;
const COMMAND: u64 = 500 * MS;
// A stick gets this time after a reset.
const AFTER_RESET: u64 = 100 * MS;

/// What the controller has to do. A number is the place of an endpoint in the context of the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// Moves bytes between the buffer and the stick.
    Bulk { input: bool, len: usize },
    /// Sends this control request without data.
    Control(u64),
    /// Stops a running endpoint.
    Stop(u8),
    /// Takes an endpoint out of its halt. The packet count of the controller starts new.
    Unhalt(u8),
    /// The next transfer starts at the present place of the ring.
    Rewind(u8),
    /// Both bulk endpoints start new, also with their packet counts.
    Renew,
}

/// Why an order did not work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trouble {
    /// The endpoint stalled after this number of bytes.
    Stall(usize),
    /// The completion code of the controller.
    Code(u32),
    /// No answer came in time.
    Late,
    Gone,
}

pub trait Host {
    /// Carries out one order. The caller sends no other order meanwhile.
    fn ask(&self, order: Order, limit_ns: u64) -> impl Future<Output = Result<usize, Trouble>>;
    fn pause(&self, ns: u64) -> impl Future<Output = ()>;
    /// Copies up to [`PIECE`] bytes into the buffer for the next transfer.
    fn put(&self, data: &[u8]);
    /// Copies the bytes of the last transfer out of the buffer.
    fn get(&self, len: usize) -> Vec<u8>;
    /// Copies the bytes of the last transfer directly into caller-owned `dst` (reusing its capacity).
    fn get_into(&self, len: usize, dst: &mut Vec<u8>) {
        dst.clear();
        dst.extend_from_slice(&self.get(len));
    }
    fn note(&self, order: Order, trouble: Trouble);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Endpoint {
    /// The address in the descriptor of the device.
    pub address: u8,
    /// The place in the context of the device.
    pub place: u8,
}

impl Endpoint {
    pub const fn new(address: u8) -> Self {
        Self {
            address,
            place: (address & 0xF) * 2 + (address >> 7),
        }
    }
}

/// A stick behind a host controller.
pub struct Link<H> {
    host: H,
    interface: u8,
    input: Endpoint,
    output: Endpoint,
    tag: u32,
}

const fn request(kind: u8, request: u8, index: u8) -> u64 {
    kind as u64 | (request as u64) << 8 | (index as u64) << 32
}

impl<H: Host> Link<H> {
    /// `tag` is the number of the last command.
    pub const fn new(host: H, interface: u8, input: Endpoint, output: Endpoint, tag: u32) -> Self {
        Self {
            host,
            interface,
            input,
            output,
            tag,
        }
    }

    // Sends an order that can fail without harm.
    async fn attempt(&self, order: Order) -> Moved<()> {
        match self.host.ask(order, COMMAND).await {
            Err(Trouble::Gone) => Err(Broken::Gone),
            _ => Ok(()),
        }
    }

    // Sends a control request. The control endpoint takes the next request also after an error.
    async fn control(&self, setup: u64) -> Moved<()> {
        let trouble = match self.host.ask(Order::Control(setup), CONTROL).await {
            Ok(_) => return Ok(()),
            Err(Trouble::Gone) => return Err(Broken::Gone),
            Err(trouble) => trouble,
        };
        self.attempt(if trouble == Trouble::Late {
            Order::Stop(1)
        } else {
            Order::Unhalt(1)
        })
        .await?;
        self.attempt(Order::Rewind(1)).await?;
        Err(Broken::Failed)
    }

    async fn clear_halt(&self, endpoint: Endpoint) -> Moved<()> {
        self.control(request(0x02, 1, endpoint.address)).await
    }

    async fn bulk(&self, input: bool, len: usize, limit: u64) -> Moved<usize> {
        let endpoint = if input { self.input } else { self.output };
        let order = Order::Bulk { input, len };
        match self.host.ask(order, limit).await {
            Ok(moved) => Ok(moved),
            Err(Trouble::Stall(moved)) => {
                self.attempt(Order::Unhalt(endpoint.place)).await?;
                self.attempt(Order::Rewind(endpoint.place)).await?;
                self.clear_halt(endpoint).await?;
                Ok(moved)
            }
            Err(Trouble::Gone) => Err(Broken::Gone),
            Err(trouble) => {
                self.host.note(order, trouble);
                Err(Broken::Failed)
            }
        }
    }
}

impl<H: Host> Wire for Link<H> {
    async fn output(&mut self, data: &[u8], limit: u64) -> Moved<usize> {
        let len = data.len().min(PIECE);
        self.host.put(&data[..len]);
        self.bulk(false, len, limit).await
    }

    async fn input(&mut self, len: usize, limit: u64) -> Moved<Vec<u8>> {
        let moved = self.bulk(true, len.min(PIECE), limit).await?;
        Ok(self.host.get(moved))
    }

    async fn input_into(&mut self, len: usize, limit: u64, dst: &mut Vec<u8>) -> Moved<()> {
        let moved = self.bulk(true, len.min(PIECE), limit).await?;
        self.host.get_into(moved, dst);
        Ok(())
    }

    async fn reset(&mut self) -> Moved<()> {
        let both = [self.input, self.output];
        for endpoint in both {
            // An endpoint that stopped after an error refuses this order.
            self.attempt(Order::Stop(endpoint.place)).await?;
        }
        let told = self.control(request(0x21, 0xFF, self.interface)).await;
        if told == Err(Broken::Gone) {
            return told;
        }
        self.pause(AFTER_RESET).await;
        let mut cleared = Ok(());
        for endpoint in both {
            match self.clear_halt(endpoint).await {
                Err(Broken::Gone) => return Err(Broken::Gone),
                result => cleared = cleared.and(result),
            }
        }
        match self.host.ask(Order::Renew, COMMAND).await {
            Ok(_) => told.and(cleared),
            Err(Trouble::Gone) => Err(Broken::Gone),
            Err(_) => Err(Broken::Failed),
        }
    }

    async fn pause(&mut self, ns: u64) {
        self.host.pause(ns).await;
    }

    fn tag(&mut self) -> u32 {
        self.tag = self.tag.wrapping_add(1).max(1);
        self.tag
    }
}
