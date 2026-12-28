#![forbid(unsafe_code)]

//! One request of a guest to its virtio block device.
//!
//! The device takes one request at a time in the order of the queue. So a write ends before the next
//! flush starts. A request moves its data in steps. No step holds an address in the memory of the
//! guest between two calls.
use alloc::vec::Vec;

const SECTOR: u64 = 512;
const INLINE_DESCRIPTORS: usize = 16;
const EMPTY_DESCRIPTOR: Descriptor = Descriptor {
    addr: 0,
    len: 0,
    writable: false,
};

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
    /// The disk gets a part of the request. Only the first part counts.
    #[inline]
    pub fn start(&mut self, now: u64) {
        self.started.get_or_insert(now);
    }

    /// `replied`: the disk had the last reply at this time. A guest CPU can take the reply much
    /// later, when it did not wait. This says nothing about the disk.
    #[inline]
    pub fn end(&mut self, replied: u64) {
        if let Some(started) = self.started.take() {
            self.slow = replied.saturating_sub(started) >= SHORT_WAIT;
        }
    }

    /// A wait for the running request can help. After a slow request it cannot, until a request
    /// ends in time again.
    #[inline]
    pub fn is_fast(&self, now: u64) -> bool {
        !self.slow
            && self
                .started
                .is_some_and(|started| now.saturating_sub(started) < SHORT_WAIT)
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
    Read {
        offset: u64,
        len: usize,
    },
    Write {
        offset: u64,
        len: usize,
    },
    Flush,
    /// The guest gets the name of the device in this number of bytes.
    Identify {
        len: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Read,
    Write,
    Flush,
    Identify,
    Refused,
}

// Inline storage avoids a heap allocation on all requests with <= 16 data descriptors.
#[derive(Debug)]
#[expect(clippy::large_enum_variant)]
enum DescriptorList {
    Inline {
        items: [Descriptor; INLINE_DESCRIPTORS],
        len: u8,
    },
    Heap(Vec<Descriptor>),
}

impl DescriptorList {
    #[inline]
    const fn empty() -> Self {
        Self::Inline {
            items: [EMPTY_DESCRIPTOR; INLINE_DESCRIPTORS],
            len: 0,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[Descriptor] {
        match self {
            Self::Inline { items, len } => &items[..usize::from(*len)],
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    #[inline]
    fn clear(&mut self) {
        match self {
            Self::Inline { len, .. } => *len = 0,
            Self::Heap(vec) => vec.clear(),
        }
    }

    #[inline]
    fn set_one(&mut self, part: Descriptor) {
        match self {
            Self::Inline { items, len } => {
                items[0] = part;
                *len = 1;
            }
            Self::Heap(vec) => {
                vec.clear();
                vec.push(part);
            }
        }
    }

    #[inline]
    fn set_slice(&mut self, data: &[Descriptor]) {
        if data.len() <= INLINE_DESCRIPTORS {
            match self {
                Self::Inline { items, len } => {
                    items[..data.len()].copy_from_slice(data);
                    *len = data.len() as u8;
                }
                Self::Heap(vec) => {
                    vec.clear();
                    vec.extend_from_slice(data);
                }
            }
        } else {
            match self {
                Self::Heap(vec) => {
                    vec.clear();
                    vec.extend_from_slice(data);
                }
                Self::Inline { .. } => {
                    *self = Self::Heap(data.to_vec());
                }
            }
        }
    }
}

#[derive(Debug)]
pub struct Request {
    /// The first descriptor of the chain. The guest finds its request by this number.
    pub head: u16,
    status_addr: Option<u64>,
    status: u8,
    kind: Kind,
    data: DescriptorList,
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
            data: DescriptorList::empty(),
            offset: 0,
            done: 0,
            total: 0,
            ended: true,
        };
        request.reset(head, chain, disk, header, exists);
        request
    }

    /// Reinitializes `self` from a new descriptor chain, reusing any prior heap spill capacity.
    pub fn reset(
        &mut self,
        head: u16,
        chain: &[Descriptor],
        disk: Disk,
        header: impl FnOnce(u64) -> Option<Header>,
        exists: impl Fn(u64, usize) -> bool,
    ) {
        self.head = head;
        self.status_addr = None;
        self.status = IO_ERROR;
        self.kind = Kind::Refused;
        self.data.clear();
        self.offset = 0;
        self.done = 0;
        self.total = 0;
        self.ended = true;

        let [first, data @ .., last] = chain else {
            return;
        };
        if first.writable || first.len < 16 || !last.writable || last.len == 0 {
            return;
        }
        self.status_addr = Some(last.addr);
        let Some(header) = header(first.addr) else {
            return;
        };
        let kind = match header.kind {
            READ if !data.is_empty() => Kind::Read,
            WRITE if disk.writable && !data.is_empty() => Kind::Write,
            FLUSH => Kind::Flush,
            GET_ID if !data.is_empty() => Kind::Identify,
            _ => {
                self.status = UNSUPPORTED;
                return;
            }
        };
        if kind == Kind::Read || kind == Kind::Write {
            let want_writable = kind == Kind::Read;
            let mut total = 0usize;
            for part in data {
                if part.writable != want_writable
                    || (u64::from(part.len) & (SECTOR - 1)) != 0
                    || !exists(part.addr, part.len as usize)
                {
                    return;
                }
                let Some(next_total) = total.checked_add(part.len as usize) else {
                    return;
                };
                total = next_total;
            }
            let Some(offset) = header.sector.checked_mul(SECTOR) else {
                return;
            };
            if offset
                .checked_add(total as u64)
                .is_none_or(|end| end > disk.len)
            {
                return;
            }
            self.total = total;
            self.offset = offset;
            self.data.set_slice(data);
        } else if kind == Kind::Identify {
            let part = data[0];
            if !part.writable || !exists(part.addr, part.len as usize) {
                return;
            }
            self.data.set_one(part);
            self.total = part.len as usize;
        }
        self.kind = kind;
        self.status = OK;
        // A disk without writes has nothing to flush.
        self.ended = kind == Kind::Flush && !disk.writable;
    }

    /// The next work for the disk. `None`: the request is at its end.
    #[inline]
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

    /// Visits each guest memory slice `(addr, take)` for the next `len` bytes without scanning
    /// past the end of `len`.
    #[inline]
    pub fn visit_memory(&self, mut len: usize, mut f: impl FnMut(u64, usize)) {
        if len == 0 {
            return;
        }
        let mut skip = self.done;
        for part in self.data.as_slice() {
            let size = part.len as usize;
            if skip >= size {
                skip -= size;
                continue;
            }
            let start = skip;
            skip = 0;
            let take = (size - start).min(len);
            if take > 0 {
                f(part.addr + start as u64, take);
                len -= take;
                if len == 0 {
                    break;
                }
            }
        }
    }

    /// The memory of the guest for the next `len` bytes.
    pub fn memory(&self, mut len: usize) -> impl Iterator<Item = (u64, usize)> + '_ {
        let mut skip = self.done;
        let mut iter = self.data.as_slice().iter();
        core::iter::from_fn(move || {
            while len > 0 {
                let part = iter.next()?;
                let size = part.len as usize;
                if skip >= size {
                    skip -= size;
                    continue;
                }
                let start = skip;
                skip = 0;
                let take = (size - start).min(len);
                len -= take;
                if take > 0 {
                    return Some((part.addr + start as u64, take));
                }
            }
            None
        })
    }

    /// The step ended. An error ends the request.
    #[inline]
    pub fn advance(&mut self, len: usize, ok: bool) {
        if ok {
            self.done += len;
        } else {
            self.status = IO_ERROR;
        }
        self.ended =
            !ok || self.done >= self.total || !matches!(self.kind, Kind::Read | Kind::Write);
    }

    #[inline]
    pub fn is_read(&self) -> bool {
        self.kind == Kind::Read
    }

    #[inline]
    pub fn is_write(&self) -> bool {
        self.kind == Kind::Write
    }

    /// The number of bytes of the whole request.
    #[inline]
    pub fn size(&self) -> usize {
        self.total
    }

    /// The number of places in the memory of the guest that hold the data.
    #[inline]
    pub fn pieces(&self) -> usize {
        self.data.as_slice().len()
    }

    /// The address and the value of the status byte.
    #[inline]
    pub fn status(&self) -> Option<(u64, u8)> {
        Some((self.status_addr?, self.status))
    }

    /// The number of bytes that the guest finds in its memory, with the status byte.
    #[inline]
    pub fn written(&self) -> u32 {
        let data = match self.kind {
            Kind::Read | Kind::Identify if self.status == OK => self.done as u32,
            _ => 0,
        };
        data + self.status_addr.is_some() as u32
    }
}
