use alloc::collections::VecDeque;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use cranos_runtime::model_load::{ContiguousWatermark, ExtentCursor, StreamStep};

use crate::cpu;
use crate::nvme::{self, Stream, Ticket};
use crate::spare_work::{self, Work};
use crate::sync::SpinMutex;

use super::copy_pool::{
    CopyShared, MAX_INFLIGHT_COPIES, SPARE_HELP_NS, drain_inflight_copies, make_copy_work,
    make_zero_work,
};

struct PendingTicket {
    ticket: Ticket,
    skip: usize,
    file_off: u64,
    copy_len: usize,
}

pub(super) struct NvmePipeline {
    stream: Stream,
    cursor: ExtentCursor,
    pending_step: Option<StreamStep>,
    tickets: VecDeque<PendingTicket>,
    shared: Arc<CopyShared>,
}

impl NvmePipeline {
    pub(super) fn new(stream: Stream, cursor: ExtentCursor, dst_phys: u64) -> Self {
        let shared = Arc::new(CopyShared {
            dst_phys,
            copied_bytes: AtomicU64::new(0),
            contiguous_bytes: AtomicU64::new(0),
            watermark: SpinMutex::new(ContiguousWatermark::new()),
            inflight: AtomicUsize::new(0),
            cancelled: AtomicBool::new(false),
        });
        Self {
            stream,
            cursor,
            pending_step: None,
            tickets: VecDeque::with_capacity(16),
            shared,
        }
    }

    pub(super) fn copied_bytes(&self) -> u64 {
        self.shared.copied_bytes.load(Ordering::Acquire)
    }

    pub(super) fn contiguous_ready_bytes(&self) -> u64 {
        self.shared.contiguous_bytes.load(Ordering::Acquire)
    }

    pub(super) fn cancel_and_drain(&mut self) {
        self.shared.cancelled.store(true, Ordering::Release);
        self.tickets.clear();
        drain_inflight_copies(&self.shared);
    }

    pub(super) fn poll(&mut self, deadline: u64) -> Option<Result<(), &'static str>> {
        nvme::background::poll();
        // 1. Reap completed NVMe reads and hand their copies to idle APs via `spare_work`.
        let mut works: Vec<Work> = Vec::new();
        let mut reap_err: Option<&'static str> = None;
        let mut i = 0usize;
        while i < self.tickets.len() {
            if let Some(res) = self.tickets[i].ticket.poll() {
                let Some(pt) = self.tickets.swap_remove_back(i) else {
                    break;
                };
                match res {
                    Ok(answer) => {
                        if works.is_empty() {
                            works.reserve(self.tickets.len().clamp(1, 8));
                        }
                        works.push(make_copy_work(
                            self.shared.clone(),
                            answer,
                            pt.skip,
                            pt.file_off,
                            pt.copy_len,
                        ));
                    }
                    Err(e) => {
                        reap_err = Some(e);
                        break;
                    }
                }
            } else {
                i += 1;
            }
        }
        if !works.is_empty() {
            spare_work::give(works);
        }
        if let Some(e) = reap_err {
            self.cancel_and_drain();
            return Some(Err(e));
        }

        // 2. Submit new NVMe Queue #2 reads and bounded zero-fills within budget.
        let mut zero_works: Vec<Work> = Vec::new();
        while cpu::now_nanos() < deadline {
            if self.shared.inflight.load(Ordering::Acquire) + self.tickets.len()
                >= MAX_INFLIGHT_COPIES
            {
                break;
            }
            let step = match self.pending_step.take().or_else(|| self.cursor.next_step()) {
                Some(s) => s,
                None => break,
            };
            match step {
                StreamStep::Zero { file_off, len } => {
                    if zero_works.is_empty() {
                        zero_works.reserve(4);
                    }
                    zero_works.push(make_zero_work(self.shared.clone(), file_off, len));
                    if zero_works.len() >= 4 {
                        break;
                    }
                }
                StreamStep::Read {
                    disk_off,
                    read_len,
                    skip,
                    file_off,
                    copy_len,
                } => match self.stream.read(disk_off, read_len, true) {
                    Ok(Some(ticket)) => {
                        self.tickets.push_back(PendingTicket {
                            ticket,
                            skip,
                            file_off,
                            copy_len,
                        });
                    }
                    Ok(None) => {
                        self.pending_step = Some(step);
                        break;
                    }
                    Err(e) => {
                        self.cancel_and_drain();
                        return Some(Err(e));
                    }
                },
            }
        }
        if !zero_works.is_empty() {
            spare_work::give(zero_works);
        }

        // 3. Help only when zero spare APs are free (single-core or busy-AP hosts).
        let help_limit = cpu::now_nanos().saturating_add(SPARE_HELP_NS).min(deadline);
        spare_work::help(help_limit);

        if self.pending_step.is_none()
            && self.cursor.is_finished()
            && self.tickets.is_empty()
            && self.shared.inflight.load(Ordering::Acquire) == 0
        {
            return Some(Ok(()));
        }
        None
    }
}
