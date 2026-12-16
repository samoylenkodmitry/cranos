//! One outstanding command per queue. Both polling paths use the same
//! recovery state before touching shared DMA memory.
use super::cpu;
use core::sync::atomic::{Ordering, fence};

pub(super) const Q_DEPTH: usize = 32;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct NvmeCmd {
    pub(super) cdw0: u32,
    pub(super) nsid: u32,
    rsvd: [u32; 2],
    mptr: u64,
    pub(super) prp1: u64,
    pub(super) prp2: u64,
    pub(super) cdw10: u32,
    pub(super) cdw11: u32,
    pub(super) cdw12: u32,
    pub(super) cdw13: u32,
    pub(super) cdw14: u32,
    pub(super) cdw15: u32,
}

impl NvmeCmd {
    pub(super) const ZERO: Self = Self {
        cdw0: 0,
        nsid: 0,
        rsvd: [0; 2],
        mptr: 0,
        prp1: 0,
        prp2: 0,
        cdw10: 0,
        cdw11: 0,
        cdw12: 0,
        cdw13: 0,
        cdw14: 0,
        cdw15: 0,
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NvmeCqe {
    dw0: u32,
    dw1: u32,
    dw2: u32,
    dw3: u32,
}

enum Recovery {
    Ready,
    LateRead(u16),
    Retired,
}

pub(super) struct NvmeQueue {
    recovery: Recovery,
    sq_phys: u64,
    cq_phys: u64,
    sq_tail: usize,
    cq_head: usize,
    cq_phase: bool,
    next_cid: u16,
    sq_db: u64,
    cq_db: u64,
}

impl NvmeQueue {
    pub(super) fn new(sq_phys: u64, cq_phys: u64, sq_db: u64, cq_db: u64) -> Self {
        Self {
            recovery: Recovery::Ready,
            sq_phys,
            cq_phys,
            sq_db,
            cq_db,
            sq_tail: 0,
            cq_head: 0,
            cq_phase: true,
            next_cid: 1,
        }
    }

    // A read can finish after its caller has gone away. Never deliver that
    // reply to a new caller. A write or flush has an uncertain commit result
    // and requires reset. An unrelated completion proves nothing about DMA.
    pub(super) fn timeout(&mut self, cid: u16, read: bool) {
        self.recovery = if read {
            Recovery::LateRead(cid)
        } else {
            Recovery::Retired
        };
    }

    pub(super) fn retire(&mut self) {
        self.recovery = Recovery::Retired;
    }

    pub(super) fn prepare(&mut self) -> Result<(), &'static str> {
        match self.recovery {
            Recovery::Ready => Ok(()),
            Recovery::Retired => Err("NVMe queue retired"),
            Recovery::LateRead(cid) => match self.completion(cid) {
                None => Err("NVMe read still outstanding"),
                Some(Err(error)) => {
                    self.retire();
                    Err(error)
                }
                Some(Ok(_)) => {
                    self.recovery = Recovery::Ready;
                    Ok(())
                }
            },
        }
    }

    // The caller must prepare the queue before filling the DMA buffer.
    pub(super) fn submit(&mut self, mut cmd: NvmeCmd) -> u16 {
        debug_assert!(matches!(self.recovery, Recovery::Ready));
        let cid = self.next_cid;
        self.next_cid = self.next_cid.wrapping_add(1);
        cmd.cdw0 = (cmd.cdw0 & 0xFFFF) | ((cid as u32) << 16);

        unsafe {
            let sq_slot = (self.sq_phys as *mut NvmeCmd).add(self.sq_tail);
            sq_slot.write_volatile(cmd);
        }
        self.sq_tail = (self.sq_tail + 1) % Q_DEPTH;
        fence(Ordering::SeqCst);
        unsafe {
            (self.sq_db as *mut u32).write_volatile(self.sq_tail as u32);
        }

        cid
    }

    pub(super) fn completion(&mut self, cid: u16) -> Option<Result<u32, &'static str>> {
        let cqe = unsafe { ((self.cq_phys as *const NvmeCqe).add(self.cq_head)).read_volatile() };
        if ((cqe.dw3 >> 16) & 1 != 0) != self.cq_phase {
            return None;
        }
        self.cq_head += 1;
        if self.cq_head == Q_DEPTH {
            self.cq_head = 0;
            self.cq_phase = !self.cq_phase;
        }
        fence(Ordering::SeqCst);
        unsafe {
            (self.cq_db as *mut u32).write_volatile(self.cq_head as u32);
        }
        Some(if cqe.dw3 as u16 != cid {
            self.retire();
            Err("unexpected NVMe completion")
        } else if (cqe.dw3 >> 17) != 0 {
            Err("NVMe command failed")
        } else {
            Ok(cqe.dw0)
        })
    }

    pub(super) fn submit_and_wait(
        &mut self,
        cmd: NvmeCmd,
        timeout_ms: u64,
    ) -> Result<u32, &'static str> {
        self.prepare()?;
        let cid = self.submit(cmd);
        let deadline = cpu::now_nanos().saturating_add(timeout_ms.saturating_mul(1_000_000));
        loop {
            if let Some(result) = self.completion(cid) {
                return result;
            }
            if cpu::now_nanos() >= deadline {
                // Opcode 2 is Read on the I/O queue or Get Log Page on admin.
                self.timeout(cid, cmd.cdw0 & 0xff == 2);
                return Err("NVMe command timeout");
            }
            core::hint::spin_loop();
        }
    }
}
