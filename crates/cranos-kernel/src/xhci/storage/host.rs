use alloc::rc::Rc;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::Cell;
use core::future::poll_fn;
use core::sync::atomic::{AtomicUsize, Ordering, fence};
use core::task::Poll;

use cranos_runtime::usb_storage::{Fault, Host, Order, PIECE, Shape, Trouble};

use crate::cpu;
use crate::kprintln;
use crate::sync::SpinMutex;

const MS: u64 = 1_000_000;
pub(super) const PORT_LOOK: u64 = MS;
pub(super) const AWAKE: u64 = 3 * MS;
pub(super) const NEXT_TRY: u64 = 500 * MS;
pub(super) const NEXT_CARD: u64 = 2_000 * MS;
pub(super) const TRIES: u8 = 3;
pub(super) const PATIENCE: u64 = 3_000 * MS;

pub(super) static NUMBERS: AtomicUsize = AtomicUsize::new(0);

pub(super) fn new_number() -> usize {
    NUMBERS.fetch_add(1, Ordering::Relaxed)
}

pub(super) struct Line {
    pub(super) order: Cell<Option<Order>>,
    pub(super) answer: Cell<Option<Result<usize, Trouble>>>,
    pub(super) buffer: u64,
    pub(super) notes: Cell<u8>,
    pub(super) slot: u8,
}

pub(super) struct Side(pub(super) Rc<Line>);

impl Host for Side {
    async fn ask(&self, order: Order, limit: u64) -> Result<usize, Trouble> {
        self.0.answer.set(None);
        self.0.order.set(Some(order));
        let end = cpu::now_nanos().saturating_add(limit);
        poll_fn(|_| match self.0.answer.take() {
            Some(answer) => Poll::Ready(answer),
            None if cpu::now_nanos() >= end => Poll::Ready(Err(Trouble::Late)),
            None => Poll::Pending,
        })
        .await
    }

    async fn pause(&self, ns: u64) {
        let end = cpu::now_nanos().saturating_add(ns);
        poll_fn(|_| {
            if cpu::now_nanos() < end {
                Poll::Pending
            } else {
                Poll::Ready(())
            }
        })
        .await
    }

    fn put(&self, data: &[u8]) {
        let len = data.len().min(PIECE);
        // SAFETY: The buffer holds `PIECE` bytes. No transfer runs now.
        unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), self.0.buffer as *mut u8, len) };
    }

    fn get(&self, len: usize) -> Vec<u8> {
        fence(Ordering::SeqCst);
        // SAFETY: The buffer holds `PIECE` bytes, and the transfer ended.
        unsafe { core::slice::from_raw_parts(self.0.buffer as *const u8, len.min(PIECE)) }.to_vec()
    }

    fn note(&self, order: Order, trouble: Trouble) {
        if self.0.notes.get() < 8 {
            self.0.notes.set(self.0.notes.get() + 1);
            kprintln!(
                "[xhci] USB disk slot={}: {order:?} failed: {trouble:?}",
                self.0.slot
            );
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Limits {
    pub(super) packet: u16,
    pub(super) burst: u8,
}

pub(super) type Outcome = Result<Vec<u8>, Fault>;

/// The caller gets the outcome here. It can go away at any time.
pub struct Reply(Arc<SpinMutex<Option<Outcome>>>);

impl Reply {
    pub fn take(&self) -> Option<Outcome> {
        self.0.lock().take()
    }
}

pub(super) struct Answer(Arc<SpinMutex<Option<Outcome>>>);

impl Answer {
    pub(super) fn new() -> (Self, Reply) {
        let place = Arc::new(SpinMutex::new(None));
        (Self(Arc::clone(&place)), Reply(place))
    }

    pub(super) fn give(&self, outcome: Outcome) {
        *self.0.lock() = Some(outcome);
    }

    pub(super) fn has_reader(&self) -> bool {
        Arc::strong_count(&self.0) > 1
    }
}

impl Drop for Answer {
    fn drop(&mut self) {
        self.0.lock().get_or_insert(Err(Fault::Gone));
    }
}

pub(super) struct Request {
    pub(super) offset: u64,
    pub(super) len: usize,
    pub(super) answer: Answer,
}

pub(super) enum Done {
    Opened(Result<Shape, Fault>),
    Read(Answer, Outcome),
}

pub(super) enum Waits {
    Nothing,
    Transfer {
        dci: u8,
        first: u64,
        last: u64,
        len: usize,
    },
    Command(u64),
}

pub(super) enum State {
    Opens { tries: u8, next: u64 },
    Open(Shape),
    Failed,
}
