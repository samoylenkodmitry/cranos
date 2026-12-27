//! A disk request on its way from a guest to the desktop core and back.
//!
//! The guest CPU leaves a request and continues. The desktop core works on it in its loop and
//! leaves the reply. The request and the reply own their data, so a guest can end or reset its
//! device at any time. The desktop core still finishes the request, because a volume must see the
//! result of each write.
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use cranos_runtime::ap_service::{ApBlkMailbox, ReplyWait};
use cranos_runtime::virtio_blk::SHORT_WAIT;

use crate::guest_volume::Volume;
use crate::nvme::{Job, RECOVERY_WAIT, Work};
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

pub type Reply = Result<Vec<u8>, ()>;

/// A read of the image of the guest.
struct ImageRead {
    offset: u64,
    len: usize,
    work: Work<Result<Vec<u8>, &'static str>>,
    /// The recovery of the disk has time until then.
    limit: Option<u64>,
}

/// Holds one request at a time.
pub struct ApBlkChannel {
    mailbox: ApBlkMailbox,
    request: SpinMutex<Option<Request>>,
    reply: SpinMutex<Vec<u8>>,
    /// The desktop core holds this lock during each step.
    job: SpinMutex<Option<Job>>,
    image: SpinMutex<Option<ImageRead>>,
    replied: AtomicU64,
    asked: AtomicU64,
    /// The bytes of the last reply, its time and the time until the desktop core took the request. Only the
    /// desktop core uses them.
    last: [AtomicU64; 3],
    failed: AtomicBool,
}

impl ApBlkChannel {
    pub const fn new() -> Self {
        Self {
            mailbox: ApBlkMailbox::new(),
            request: SpinMutex::new(None),
            reply: SpinMutex::new(Vec::new()),
            job: SpinMutex::new(None),
            image: SpinMutex::new(None),
            replied: AtomicU64::new(0),
            asked: AtomicU64::new(0),
            last: [const { AtomicU64::new(0) }; 3],
            failed: AtomicBool::new(false),
        }
    }

    fn clear(&self) {
        *self.job.lock() = None;
        *self.image.lock() = None;
        *self.request.lock() = None;
        *self.reply.lock() = Vec::new();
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

    /// The bytes of the reply that ended last, the time from its request, and the part of this time until
    /// the desktop core took the request. Only for the desktop core.
    pub fn last_reply(&self) -> [u64; 3] {
        self.last.each_ref().map(|value| value.load(Ordering::Relaxed))
    }

    /// The volume lost a write of the guest.
    #[inline]
    pub fn failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    /// Leaves a request. The caller takes the reply to the last request first.
    pub fn submit(&self, request: Request) {
        self.asked.store(crate::cpu::now_nanos(), Ordering::Relaxed);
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

    /// One step of the desktop core. `work` gets a new request once. Then it gets `None` until it
    /// returns a reply. Returns `true` at the end of the request.
    pub fn step(
        &self,
        work: impl FnOnce(Option<Request>, &mut Option<Job>) -> Option<Reply>,
    ) -> bool {
        if !self.mailbox.has_pending() {
            return false;
        }
        let mut job = self.job.lock();
        let request = self.request.lock().take();
        let asked = self.asked.load(Ordering::Relaxed);
        if request.is_some() {
            self.last[2].store(crate::cpu::now_nanos().saturating_sub(asked), Ordering::Relaxed);
        }
        let Some(reply) = work(request, &mut job) else {
            return false;
        };
        *job = None;
        let ok = reply.is_ok();
        let reply = reply.unwrap_or_default();
        let now = crate::cpu::now_nanos();
        self.last[0].store(reply.len() as u64, Ordering::Relaxed);
        self.last[1].store(now.saturating_sub(asked), Ordering::Relaxed);
        *self.reply.lock() = reply;
        self.replied.store(now, Ordering::Relaxed);
        self.mailbox.complete(ok)
    }

    /// Advances a read of the image of the guest. No one changes the image, so a read can run again. It
    /// waits for a short recovery of the controller, like the requests to a volume.
    pub fn service_once(&self, file: &mut GuestDiskFile) -> bool {
        self.step(|request, _| {
            let mut image = self.image.lock();
            if let Some(request) = request {
                let Request::Read(offset, len) = request else {
                    return Some(Err(()));
                };
                *image = Some(ImageRead { offset, len, work: file.read_later(offset, len), limit: None });
            }
            let Some(read) = image.as_mut() else {
                return Some(Err(()));
            };
            let result = loop {
                let result = read.work.poll();
                if file.is_recovering() && !matches!(result, Some(Ok(_))) {
                    // The driver also waits for the recovery, so the time counts from its start.
                    let now = crate::cpu::now_nanos();
                    if now >= *read.limit.get_or_insert(now + RECOVERY_WAIT) {
                        break Some(Err("the disk does not answer"));
                    }
                    if result.is_some() {
                        read.work = file.read_later(read.offset, read.len);
                    }
                    return None;
                }
                // The recovery ended after this error.
                if matches!(result, Some(Err(_))) && read.limit.take().is_some() {
                    read.work = file.read_later(read.offset, read.len);
                    continue;
                }
                break result;
            };
            let result = result?;
            // The image can end before the last byte of the request.
            let reply = result.ok().filter(|data| data.len() == read.len).ok_or(());
            *image = None;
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
                    result.map_err(|_| ())
                }
            };
            if !self.failed() && volume.failed() {
                self.failed.store(true, Ordering::Release);
            }
            Some(reply)
        })
    }
}
