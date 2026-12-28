use alloc::boxed::Box;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::kprintln;
use crate::llm_session::{LlmSession, ParsedModel};
use crate::read_later::Look;
use crate::smp::{self, ApHandle};

struct ParsePayload {
    phys_addr: u64,
    size: u64,
    max_seq_len: usize,
    result: Option<Result<ParsedModel, &'static str>>,
    finished: AtomicBool,
}

// SAFETY: `phys_addr..phys_addr+size` points to the exclusively owned model arena which stays
// alive and immutable until `ParseApJob` finishes or is dropped (`Drop` joins the AP first).
unsafe impl Send for ParsePayload {}
unsafe impl Sync for ParsePayload {}

extern "C" fn parse_ap_entry(ctx: *mut ()) {
    let payload = unsafe { &mut *(ctx as *mut ParsePayload) };
    let res = unsafe {
        LlmSession::parse_from_phys(payload.phys_addr, payload.size, payload.max_seq_len)
    };
    payload.result = Some(res);
    payload.finished.store(true, Ordering::Release);
    smp::wake_bsp();
}

enum ParseApPhase {
    Reclaiming {
        phys_addr: u64,
        size: u64,
        max_seq_len: usize,
        ap_look: Look<Option<ApHandle>>,
    },
    Running {
        handle: ApHandle,
        payload: Box<ParsePayload>,
    },
    Done(Option<Result<ParsedModel, &'static str>>),
}

pub(super) struct ParseApJob {
    phase: ParseApPhase,
}

unsafe fn launch_parse_with_ap(
    phys_addr: u64,
    size: u64,
    max_seq_len: usize,
    handle: Option<ApHandle>,
) -> ParseApPhase {
    if let Some(handle) = handle {
        let mut payload = Box::new(ParsePayload {
            phys_addr,
            size,
            max_seq_len,
            result: None,
            finished: AtomicBool::new(false),
        });
        let ptr = (&mut *payload) as *mut ParsePayload as *mut ();
        unsafe { smp::start_dedicated_aps(&[(handle, parse_ap_entry, ptr)]) };
        ParseApPhase::Running { handle, payload }
    } else {
        kprintln!(
            "[llm] warn: ParseApJob running synchronously on BSP (physical_cores={}, avail_dedicated_aps={})",
            smp::physical_cores(),
            smp::available_dedicated_aps(),
        );
        let res = unsafe { LlmSession::parse_from_phys(phys_addr, size, max_seq_len) };
        ParseApPhase::Done(Some(res))
    }
}

impl ParseApJob {
    pub(super) unsafe fn start(phys_addr: u64, size: u64, max_seq_len: usize) -> Self {
        if smp::physical_cores() >= 2 && smp::lapic_timer_ready() {
            let mut ap_look = Look::new();
            ap_look.start(async {
                let _claim = crate::svm_smp::reclaim_pool_aps_for_dedicated(1).await;
                smp::alloc_dedicated_ap()
            });
            if let Some(handle) = ap_look.poll() {
                Self {
                    phase: unsafe { launch_parse_with_ap(phys_addr, size, max_seq_len, handle) },
                }
            } else {
                Self {
                    phase: ParseApPhase::Reclaiming {
                        phys_addr,
                        size,
                        max_seq_len,
                        ap_look,
                    },
                }
            }
        } else {
            Self {
                phase: unsafe { launch_parse_with_ap(phys_addr, size, max_seq_len, None) },
            }
        }
    }

    pub(super) fn poll(&mut self) -> Option<Result<ParsedModel, &'static str>> {
        match &mut self.phase {
            ParseApPhase::Done(res) => res.take(),
            ParseApPhase::Reclaiming {
                phys_addr,
                size,
                max_seq_len,
                ap_look,
            } => {
                let handle = ap_look.poll()?;
                let (pa, sz, msl) = (*phys_addr, *size, *max_seq_len);
                self.phase = unsafe { launch_parse_with_ap(pa, sz, msl, handle) };
                if let ParseApPhase::Done(res) = &mut self.phase {
                    res.take()
                } else {
                    None
                }
            }
            ParseApPhase::Running { handle, payload } => {
                if !payload.finished.load(Ordering::Acquire) || !smp::is_ap_done(*handle) {
                    return None;
                }
                let h = *handle;
                let res = payload
                    .result
                    .take()
                    .unwrap_or(Err("model parse AP aborted"));
                smp::release_dedicated_ap_handle(h);
                self.phase = ParseApPhase::Done(None);
                Some(res)
            }
        }
    }
}

impl Drop for ParseApJob {
    fn drop(&mut self) {
        if let ParseApPhase::Running { handle, payload } = &mut self.phase {
            while !payload.finished.load(Ordering::Acquire) || !smp::is_ap_done(*handle) {
                core::hint::spin_loop();
            }
            smp::release_dedicated_ap_handle(*handle);
        }
    }
}
