//! One request of a guest to its virtio block device.
//!
//! The device takes one request at a time in the order of the queue. So a write ends before the next
//! flush starts. A request moves its data in steps. No step holds an address in the memory of the
//! guest between two calls.
use alloc::vec::Vec;

const SECTOR: u64 = 512;
/// One step moves at most this number of bytes. It limits the memory of the host for one request.
pub const STEP: usize = 1 << 20;

/// A guest CPU waits at most this time for a disk before it returns to the guest. The program that
/// reads then never sleeps for a fast disk. A program that sleeps needs a wake, and the guest can
/// move it to a CPU without the disk interrupt. Each of its reads then needs two wakes. The time is
/// one time slice of a guest CPU.
pub const SHORT_WAIT: u64 = 2_000_000;

/// Remembers whether a disk ends its requests in time. The device runs one request at a time.
#[derive(Debug, Default)]
pub struct Pace {
    started: Option<u64>,
    slow: bool,
}

impl Pace {
    pub fn start(&mut self, now: u64) {
        self.started = Some(now);
    }

    /// `replied`: the disk had the last reply at this time. A guest CPU can take the reply much
    /// later, when it did not wait. This says nothing about the disk.
    pub fn end(&mut self, replied: u64) {
        if let Some(started) = self.started.take() {
            self.slow = replied.saturating_sub(started) >= SHORT_WAIT;
        }
    }

    /// A wait for the running request can help. After a slow request it cannot, until a request
    /// ends in time again.
    pub fn is_fast(&self, now: u64) -> bool {
        !self.slow && self.started.is_some_and(|started| now.saturating_sub(started) < SHORT_WAIT)
    }
}

pub const OK: u8 = 0;
pub const IO_ERROR: u8 = 1;
pub const UNSUPPORTED: u8 = 2;

const READ: u32 = 0;
const WRITE: u32 = 1;
const FLUSH: u32 = 4;
const GET_ID: u32 = 8;

/// A part of the memory of the guest. The guest accepts data only in a writable part.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Descriptor {
    pub addr: u64,
    pub len: u32,
    pub writable: bool,
}

/// The first descriptor of a request holds the type and the sector.
#[derive(Clone, Copy, Debug)]
pub struct Header {
    pub kind: u32,
    pub sector: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Disk {
    pub len: u64,
    pub writable: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Read { offset: u64, len: usize },
    Write { offset: u64, len: usize },
    Flush,
    /// The guest gets the name of the device in this number of bytes.
    Identify { len: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Read,
    Write,
    Flush,
    Identify,
    Refused,
}

#[derive(Debug)]
pub struct Request {
    /// The first descriptor of the chain. The guest finds its request by this number.
    pub head: u16,
    status_addr: Option<u64>,
    status: u8,
    kind: Kind,
    data: Vec<Descriptor>,
    offset: u64,
    done: usize,
    total: usize,
    ended: bool,
}

impl Request {
    /// `header` reads the first descriptor. `exists` checks a part of the memory of the guest.
    pub fn new(
        head: u16,
        chain: &[Descriptor],
        disk: Disk,
        header: impl FnOnce(u64) -> Option<Header>,
        exists: impl Fn(u64, usize) -> bool,
    ) -> Self {
        let mut request = Self {
            head,
            status_addr: None,
            status: IO_ERROR,
            kind: Kind::Refused,
            data: Vec::new(),
            offset: 0,
            done: 0,
            total: 0,
            ended: true,
        };
        let [first, data @ .., last] = chain else {
            return request;
        };
        if first.writable || first.len < 16 || !last.writable || last.len == 0 {
            return request;
        }
        request.status_addr = Some(last.addr);
        let Some(header) = header(first.addr) else {
            return request;
        };
        let kind = match header.kind {
            READ if !data.is_empty() => Kind::Read,
            WRITE if disk.writable && !data.is_empty() => Kind::Write,
            FLUSH => Kind::Flush,
            GET_ID if !data.is_empty() => Kind::Identify,
            _ => {
                request.status = UNSUPPORTED;
                return request;
            }
        };
        if kind == Kind::Read || kind == Kind::Write {
            let total = data.iter().try_fold(0usize, |total, part| {
                let fits = part.writable == (kind == Kind::Read)
                    && part.len as u64 % SECTOR == 0
                    && exists(part.addr, part.len as usize);
                total.checked_add(part.len as usize).filter(|_| fits)
            });
            let offset = header.sector.checked_mul(SECTOR);
            let (Some(total), Some(offset)) = (total, offset) else {
                return request;
            };
            if offset.checked_add(total as u64).is_none_or(|end| end > disk.len) {
                return request;
            }
            (request.total, request.offset) = (total, offset);
            request.data = data.to_vec();
        } else if kind == Kind::Identify {
            let part = data[0];
            if !part.writable || !exists(part.addr, part.len as usize) {
                return request;
            }
            request.data = alloc::vec![part];
            request.total = part.len as usize;
        }
        request.kind = kind;
        request.status = OK;
        // A disk without writes has nothing to flush.
        request.ended = kind == Kind::Flush && !disk.writable;
        request
    }

    /// The next work for the disk. `None`: the request is at its end.
    pub fn step(&self) -> Option<Step> {
        if self.ended {
            return None;
        }
        let offset = self.offset + self.done as u64;
        let len = (self.total - self.done).min(STEP);
        Some(match self.kind {
            Kind::Read => Step::Read { offset, len },
            Kind::Write => Step::Write { offset, len },
            Kind::Flush => Step::Flush,
            Kind::Identify => Step::Identify { len: self.total },
            Kind::Refused => return None,
        })
    }

    /// The memory of the guest for the next `len` bytes.
    pub fn memory(&self, mut len: usize) -> impl Iterator<Item = (u64, usize)> + '_ {
        let mut skip = self.done;
        self.data.iter().filter_map(move |part| {
            let size = part.len as usize;
            let start = skip.min(size);
            skip -= start;
            let take = (size - start).min(len);
            len -= take;
            (take > 0).then_some((part.addr + start as u64, take))
        })
    }

    /// The step ended. An error ends the request.
    pub fn advance(&mut self, len: usize, ok: bool) {
        if ok {
            self.done += len;
        } else {
            self.status = IO_ERROR;
        }
        self.ended = !ok
            || self.done >= self.total
            || !matches!(self.kind, Kind::Read | Kind::Write);
    }

    pub fn is_read(&self) -> bool {
        self.kind == Kind::Read
    }

    pub fn is_write(&self) -> bool {
        self.kind == Kind::Write
    }

    /// The address and the value of the status byte.
    pub fn status(&self) -> Option<(u64, u8)> {
        Some((self.status_addr?, self.status))
    }

    /// The number of bytes that the guest finds in its memory, with the status byte.
    pub fn written(&self) -> u32 {
        let data = match self.kind {
            Kind::Read | Kind::Identify if self.status == OK => self.done as u32,
            _ => 0,
        };
        data + self.status_addr.is_some() as u32
    }
}
