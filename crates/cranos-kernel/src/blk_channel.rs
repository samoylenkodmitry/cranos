//! A disk request on its way from a guest to the desktop core and back.
//!
//! The guest CPU leaves a request and continues. The desktop core works on it in its loop and
//! leaves the reply. The request and the reply own their data, so a guest can end or reset its
//! device at any time. The desktop core still finishes the request, because a volume must see the
//! result of each write.
use alloc::vec::Vec;
use core::ops::Deref;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use cranos_runtime::ap_service::{ApBlkMailbox, ReplyWait};
use cranos_runtime::virtio_blk::SHORT_WAIT;

use crate::guest_volume::Volume;
use crate::nvme::{Job, RECOVERY_WAIT};
use crate::svm_mmio::GuestDiskFile;
use crate::sync::SpinMutex;

/// The offset counts from the start of the disk of the guest.
#[derive(Debug, PartialEq, Eq)]
pub enum Request {
    Read(u64, usize),
    /// The data can stay in the write cache of the drive until a flush.
    Write(u64, Vec<u8>),
    Flush,
}

/// The bytes of one read. The buffer behind them can be longer and hold bytes of an older read. No
/// one can see those.
#[derive(Debug, Default)]
pub struct Bytes {
    buffer: Vec<u8>,
    len: usize,
}

impl Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.buffer[..self.len]
    }
}

impl From<Vec<u8>> for Bytes {
    fn from(buffer: Vec<u8>) -> Self {
        Self { len: buffer.len(), buffer }
    }
}

impl PartialEq for Bytes {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

pub type Reply = Result<Bytes, ()>;

/// Reads into an old buffer. New memory of the host costs time, because it needs zeros first.
fn read(file: &mut GuestDiskFile, offset: u64, len: usize, mut buffer: Vec<u8>) -> Reply {
    if buffer.len() < len {
        buffer.resize(len, 0);
    }
    let mut done = 0;
    while done < len {
        match file.read_at(offset + done as u64, &mut buffer[done..len]) {
            Ok(0) | Err(_) => return Err(()),
            Ok(n) => done += n,
        }
    }
    Ok(Bytes { buffer, len })
}

/// Holds one request at a time.
pub struct ApBlkChannel {
    mailbox: ApBlkMailbox,
    request: SpinMutex<Option<Request>>,
    reply: SpinMutex<Bytes>,
    /// The buffer for the next read of the image.
    spare: SpinMutex<Vec<u8>>,
    /// The desktop core holds this lock during each step.
    job: SpinMutex<Option<Job>>,
    /// A read of the image ends with an error at this time.
    limit: SpinMutex<Option<u64>>,
    replied: AtomicU64,
    failed: AtomicBool,
}

impl ApBlkChannel {
    pub const fn new() -> Self {
        Self {
            mailbox: ApBlkMailbox::new(),
            request: SpinMutex::new(None),
            reply: SpinMutex::new(Bytes { buffer: Vec::new(), len: 0 }),
            spare: SpinMutex::new(Vec::new()),
            job: SpinMutex::new(None),
            limit: SpinMutex::new(None),
            replied: AtomicU64::new(0),
            failed: AtomicBool::new(false),
        }
    }

    fn clear(&self) {
        *self.job.lock() = None;
        *self.limit.lock() = None;
        *self.request.lock() = None;
        *self.reply.lock() = Bytes::default();
        *self.spare.lock() = Vec::new();
    }

    /// Prepares the channel for a new guest.
    pub fn reset(&self) {
        self.clear();
        self.failed.store(false, Ordering::Relaxed);
        self.mailbox.reset();
    }

    /// Ends the current request and each later request of this guest with an error.
    pub fn abort(&self) {
        self.mailbox.abort();
        self.clear();
    }

    /// The desktop core has work.
    #[inline]
    pub fn has_pending(&self) -> bool {
        self.mailbox.has_pending()
    }

    /// The guest can get a reply.
    #[inline]
    pub fn has_reply(&self) -> bool {
        self.mailbox.has_reply()
    }

    /// The time of the last reply of the desktop core.
    pub fn replied(&self) -> u64 {
        self.replied.load(Ordering::Relaxed)
    }

    /// The volume lost a write of the guest.
    #[inline]
    pub fn failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    /// Leaves a request. The caller takes the reply to the last request first.
    pub fn submit(&self, request: Request) {
        *self.request.lock() = Some(request);
        // An aborted channel gives an error as its reply.
        if self.mailbox.submit() {
            crate::smp::wake_bsp();
        }
    }

    /// The CPU that left a request waits for the reply for a short time. It holds no lock. `ended`
    /// returns `true` when the guest closes or something else needs this CPU. See [`ReplyWait::wait`]
    /// for `take`.
    pub fn wait(
        &self,
        waits: &ReplyWait,
        ended: impl Fn() -> bool,
        other_reply: impl Fn() -> bool,
        take: impl FnMut() -> bool,
    ) {
        let end = crate::cpu::now_nanos().saturating_add(SHORT_WAIT);
        waits.wait(
            || crate::cpu::now_nanos() < end && !ended(),
            || !self.has_pending() || other_reply(),
            take,
        );
    }

    /// Takes the reply. `None`: the request still runs.
    pub fn take_reply(&self) -> Option<Reply> {
        if !self.mailbox.has_reply() {
            return None;
        }
        // The next request can use the channel after `poll_result`.
        let data = core::mem::take(&mut *self.reply.lock());
        Some(self.mailbox.poll_result()?.then_some(data).ok_or(()))
    }

    /// Gives the buffer of an image read back for the next one.
    pub fn give_back(&self, data: Bytes) {
        *self.spare.lock() = data.buffer;
    }

    /// One step of the desktop core. `work` gets a new request once. Then it gets `None` until it
    /// returns a reply, unless it puts the request back. Returns `true` at the end of the request.
    pub fn step(
        &self,
        work: impl FnOnce(Option<Request>, &mut Option<Job>) -> Option<Reply>,
    ) -> bool {
        if !self.mailbox.has_pending() {
            return false;
        }
        let mut job = self.job.lock();
        let request = self.request.lock().take();
        let Some(reply) = work(request, &mut job) else {
            return false;
        };
        *job = None;
        *self.limit.lock() = None;
        let ok = reply.is_ok();
        *self.reply.lock() = reply.unwrap_or_default();
        self.replied.store(crate::cpu::now_nanos(), Ordering::Relaxed);
        self.mailbox.complete(ok)
    }

    /// Reads from the image of the guest. No one changes the image, so a read can run again. It
    /// waits for a short recovery of the controller, like the requests to a volume.
    pub fn service_once(&self, file: &mut GuestDiskFile) -> bool {
        self.step(|request, _| {
            let Some(Request::Read(offset, len)) = request else {
                return Some(Err(()));
            };
            let buffer = core::mem::take(&mut *self.spare.lock());
            let reply = read(file, offset, len, buffer);
            if reply.is_err() && file.is_recovering() {
                let now = crate::cpu::now_nanos();
                if now < *self.limit.lock().get_or_insert(now + RECOVERY_WAIT) {
                    // The next step gets the request again.
                    *self.request.lock() = Some(Request::Read(offset, len));
                    return None;
                }
            }
            Some(reply)
        })
    }

    /// Advances a request to the volume of the guest. The desktop core continues with its other
    /// work between two calls.
    pub fn service_volume_once(&self, volume: &mut Volume) -> bool {
        self.step(|request, job| {
            if let Some(request) = request {
                *job = volume.start(request);
            }
            let reply = match job {
                None => Err(()),
                Some(job) => {
                    let (disk, result) = job.poll()?;
                    volume.finish(disk, result.is_ok());
                    result.map(Bytes::from).map_err(|_| ())
                }
            };
            if volume.failed() {
                self.failed.store(true, Ordering::Release);
            }
            Some(reply)
        })
    }
}
