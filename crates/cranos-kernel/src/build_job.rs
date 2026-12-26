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
#[path = "tests/build_job_tests.rs"]
mod tests;
