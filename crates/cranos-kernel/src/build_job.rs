//! One pinned future, polled on the BSP between input and presentation. A caller
//! can detach without dropping the job. Receipts stay valid across slot reuse.
use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll, Waker};
use std::sync::{Arc, OnceLock};

pub struct Receipt<T> {
    pub id: u64,
    result: Arc<OnceLock<T>>,
}

impl<T> Clone for Receipt<T> {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            result: Arc::clone(&self.result),
        }
    }
}

impl<T> Receipt<T> {
    pub fn result(&self) -> Option<&T> {
        self.result.get()
    }
}

type Work<T> = Pin<Box<dyn Future<Output = T> + Send>>;

pub struct Slot<T> {
    receipt: Option<Receipt<T>>,
    work: Option<Work<T>>,
    pub polls: u64,
    pub longest_ns: u64,
}

impl<T: 'static> Slot<T> {
    pub const fn new() -> Self {
        Self {
            receipt: None,
            work: None,
            polls: 0,
            longest_ns: 0,
        }
    }

    pub fn running_id(&self) -> Option<u64> {
        self.work.as_ref()?;
        self.receipt.as_ref().map(|r| r.id)
    }

    pub fn busy(&self) -> bool {
        self.work.is_some()
    }

    pub fn start<F: Future<Output = T> + Send + 'static>(
        &mut self,
        prepare: impl FnOnce() -> (u64, F),
    ) -> Result<Receipt<T>, &'static str> {
        if self.busy() {
            return Err("builder busy");
        }
        let (id, job) = prepare();
        let receipt = Receipt {
            id,
            result: Arc::new(OnceLock::new()),
        };
        self.receipt = Some(receipt.clone());
        self.work = Some(Box::pin(job));
        self.polls = 0;
        self.longest_ns = 0;
        Ok(receipt)
    }

    pub fn lookup(&self, id: u64) -> Option<&Receipt<T>> {
        self.receipt.as_ref().filter(|r| r.id == id)
    }

    pub fn cancel(&mut self, id: u64, report: impl FnOnce() -> T) -> bool {
        if self.lookup(id).is_none() || !self.busy() {
            return false;
        }
        // Drop guest RAM and devices before recording or returning completion.
        self.work = None;
        self.finish(report());
        true
    }

    fn finish(&self, value: T) {
        let cell = &self.receipt.as_ref().expect("job has a receipt").result;
        assert!(cell.set(value).is_ok());
    }

    pub fn tick(&mut self, now: impl Fn() -> u64) {
        let Some(job) = self.work.as_mut() else {
            return;
        };
        let begin = now();
        let result = job.as_mut().poll(&mut Context::from_waker(Waker::noop()));
        self.polls += 1;
        self.longest_ns = self.longest_ns.max(now().saturating_sub(begin));
        if let Poll::Ready(value) = result {
            self.work = None;
            self.finish(value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn cancel_between_slices_releases_memory_before_reporting_and_readmits() {
        let count = Arc::new(AtomicUsize::new(0));
        struct Arena(Arc<AtomicUsize>);
        impl Drop for Arena {
            fn drop(&mut self) {
                self.0.store(0, Ordering::SeqCst);
            }
        }
        let mut slot = Slot::new();
        let active = Arc::clone(&count);
        let old = slot
            .start(|| {
                (4, async move {
                    let _arena = Arena(active.clone());
                    active.store(1, Ordering::SeqCst);
                    std::future::pending::<()>().await;
                    "unreachable"
                })
            })
            .unwrap();
        slot.tick(|| 0);
        assert_eq!(slot.running_id(), Some(4));
        assert_eq!(count.load(Ordering::SeqCst), 1);
        assert!(!slot.cancel(3, || "stale"));
        assert!(slot.start(|| (5, async { "busy" })).is_err());
        assert!(slot.cancel(4, || {
            assert_eq!(count.load(Ordering::SeqCst), 0);
            "cancelled"
        }));
        let next = slot.start(|| (5, async { "done" })).unwrap();
        assert!(!slot.cancel(4, || "stale"));
        slot.tick(|| 0);
        slot.tick(|| 0);
        assert_eq!(slot.running_id(), None);
        assert_eq!(slot.polls, 1);
        assert_eq!(next.result(), Some(&"done"));
        assert_eq!(old.result(), Some(&"cancelled"));
        assert!(!slot.busy());
    }
}
