use core::sync::atomic::{AtomicBool, Ordering};

use cranos_llm::ParallelRunner;

use crate::smp;

pub struct SmpRunner {
    pub(in crate::llm_session) workers: usize,
}

impl SmpRunner {
    pub fn new(workers: usize) -> Self {
        Self {
            workers: workers.max(1),
        }
    }
}

impl ParallelRunner for SmpRunner {
    fn worker_count(&self) -> usize {
        self.workers
    }

    fn run_parallel(&self, work: &(dyn Fn(usize, usize) + Sync)) {
        smp::parallel_run(self.workers, &|wid, total| work(wid, total));
    }

    fn poll_progress(&self) {
        crate::fb::pump_live_mid_inference();
    }
}

pub(in crate::llm_session) struct BspFallbackRunner {
    pub(in crate::llm_session) cancelled: AtomicBool,
    pub(in crate::llm_session) api_conn: Option<usize>,
}

impl BspFallbackRunner {
    pub(in crate::llm_session) fn new(api_conn: Option<usize>) -> Self {
        Self {
            cancelled: AtomicBool::new(false),
            api_conn,
        }
    }
}

impl ParallelRunner for BspFallbackRunner {
    fn worker_count(&self) -> usize {
        1
    }

    fn run_parallel(&self, work: &(dyn Fn(usize, usize) + Sync)) {
        work(0, 1);
    }

    fn poll_progress(&self) {
        crate::fb::pump_live_mid_inference();
        for _ in 0..4 {
            if !crate::net::poll_nonblocking_progress() {
                break;
            }
        }
        crate::input::poll_serial();
        let cancelled = match self.api_conn {
            Some(idx) => !crate::net::is_api_conn_alive(idx),
            None => crate::input::live_cancel_requested(),
        };
        if cancelled {
            self.cancelled.store(true, Ordering::Release);
        }
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}
