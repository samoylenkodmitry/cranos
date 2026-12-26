//! A submission queue and its completion queue. A command without a caller keeps
//! the queue and its DMA memory until its completion or a controller reset.
//! Only the queue in `bulk.rs` has several outstanding commands.
use super::cpu;
use core::sync::atomic::{Ordering, fence};
use cranos_runtime::kernel_queues_rpc_svc_hotpath::{
    NVME_NO_NAMESPACE_ERR, advance_nvme_cq_cursor, advance_nvme_sq_tail, decode_nvme_cqe_words,
    nvme_cqe_phase_matches, pack_nvme_cdw0_cid,
};
use cranos_runtime::nvme_recovery::{CommandIds, Fault};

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

type NvmeCqe = [u32; 4];

/// One answer of the drive. The memory of its command has no other owner after it.
pub(super) struct Completion {
    pub(super) cid: u16,
    /// The number of the submission queue.
    pub(super) queue: u16,
    pub(super) result: Result<u32, &'static str>,
}

/// The controller has no namespace with the number of the command.
pub(super) const NO_NAMESPACE: &str = NVME_NO_NAMESPACE_ERR;

/// The controller publishes an entry with its phase bit. A volatile read of
/// the whole entry can fetch an old result before it sees the new phase.
pub(super) fn read_completion(phase: bool, mut word: impl FnMut(usize) -> u32) -> Option<Completion> {
    let status = word(3);
    if !nvme_cqe_phase_matches(status, phase) {
        return None;
    }
    // The DMA buffer is coherent on x86. Keep all payload loads after the phase check.
    fence(Ordering::Acquire);
    let dw2 = word(2);
    let dw0 = if (status >> 17) == 0 { word(0) } else { 0 };
    let decoded = decode_nvme_cqe_words(dw0, dw2, status);
    Some(Completion {
        cid: decoded.cid,
        queue: decoded.queue,
        result: decoded.result,
    })
}

pub(super) struct NvmeQueue {
    /// The queue accepts no new command while this field has a value.
    fault: Option<Fault>,
    ids: CommandIds,
    sq_phys: u64,
    cq_phys: u64,
    sq_tail: usize,
    cq_head: usize,
    cq_phase: bool,
    sq_db: u64,
    cq_db: u64,
}

impl NvmeQueue {
    pub(super) fn new(sq_phys: u64, cq_phys: u64, sq_db: u64, cq_db: u64) -> Self {
        Self {
            fault: None,
            ids: CommandIds::default(),
            sq_phys,
            cq_phys,
            sq_db,
            cq_db,
            sq_tail: 0,
            cq_head: 0,
            cq_phase: true,
        }
    }

    /// The caller stops its wait. The controller can still use the DMA memory.
    /// The late reply never reaches a new caller.
    pub(super) fn abandon(&mut self, cid: u16) {
        self.fault = Some(Fault::Timeout(cid));
    }

    /// Only a controller reset brings this queue back.
    pub(super) fn retire(&mut self) {
        self.fault = Some(Fault::Broken);
    }

    /// The drive has answered all commands, also the lost one.
    pub(super) fn settle(&mut self) {
        if matches!(self.fault, Some(Fault::Timeout(_))) {
            self.fault = None;
        }
    }

    pub(super) fn fault(&self) -> Option<Fault> {
        self.fault
    }

    pub(super) fn rings(&self) -> (u64, u64) {
        (self.sq_phys, self.cq_phys)
    }

    pub(super) fn prepare(&mut self) -> Result<(), &'static str> {
        // A completion of another command proves nothing about DMA. It retires
        // the queue. The matching one ends the DMA with any status.
        if let Some(Fault::Timeout(cid)) = self.fault
            && self.completion(cid).is_some()
            && self.fault != Some(Fault::Broken)
        {
            self.fault = None;
        }
        match self.fault {
            None => Ok(()),
            Some(Fault::Timeout(_)) => Err("NVMe command still outstanding"),
            Some(Fault::Broken) => Err("NVMe queue retired"),
        }
    }

    /// The controller must be unable to read or write memory at this point.
    /// Command identifiers continue. An old completion matches no new command.
    pub(super) fn reset(&mut self) {
        unsafe {
            core::ptr::write_bytes(self.sq_phys as *mut NvmeCmd, 0, Q_DEPTH);
            core::ptr::write_bytes(self.cq_phys as *mut NvmeCqe, 0, Q_DEPTH);
        }
        fence(Ordering::SeqCst);
        (self.sq_tail, self.cq_head, self.cq_phase) = (0, 0, true);
        self.fault = None;
    }

    // The caller must prepare the queue before filling the DMA buffer.
    pub(super) fn submit(&mut self, cmd: NvmeCmd) -> u16 {
        self.submit_beside(cmd, |_| false)
    }

    /// Like [`Self::submit`], for a queue with several commands. `is_taken` names the numbers in use.
    pub(super) fn submit_beside(&mut self, mut cmd: NvmeCmd, is_taken: impl Fn(u16) -> bool) -> u16 {
        debug_assert!(self.fault.is_none());
        let mut cid = self.ids.next();
        while is_taken(cid) {
            cid = self.ids.next();
        }
        cmd.cdw0 = pack_nvme_cdw0_cid(cmd.cdw0, cid);

        unsafe {
            let sq_slot = (self.sq_phys as *mut NvmeCmd).add(self.sq_tail);
            sq_slot.write_volatile(cmd);
        }
        self.sq_tail = advance_nvme_sq_tail(self.sq_tail, Q_DEPTH);
        fence(Ordering::SeqCst);
        unsafe {
            (self.sq_db as *mut u32).write_volatile(self.sq_tail as u32);
        }

        cid
    }

    /// The only outstanding command must have this number.
    pub(super) fn completion(&mut self, cid: u16) -> Option<Result<u32, &'static str>> {
        let done = self.next_completion()?;
        if done.cid != cid {
            self.retire();
            return Some(Err("unexpected NVMe completion"));
        }
        Some(done.result)
    }

    pub(super) fn next_completion(&mut self) -> Option<Completion> {
        let entry = (self.cq_phys as *const NvmeCqe).wrapping_add(self.cq_head);
        let done = read_completion(self.cq_phase, |index| {
            // SAFETY: the completion ring stays mapped and cq_head is below Q_DEPTH.
            unsafe { (&raw const (*entry)[index]).read_volatile() }
        })?;
        (self.cq_head, self.cq_phase) =
            advance_nvme_cq_cursor(self.cq_head, self.cq_phase, Q_DEPTH);
        fence(Ordering::SeqCst);
        unsafe {
            (self.cq_db as *mut u32).write_volatile(self.cq_head as u32);
        }
        Some(done)
    }

    pub(super) fn submit_and_wait(
        &mut self,
        cmd: NvmeCmd,
        timeout_ms: u64,
    ) -> Result<u32, &'static str> {
        let _wait = super::pass_time::disk_wait();
        self.prepare()?;
        let cid = self.submit(cmd);
        let deadline = cpu::now_nanos().saturating_add(timeout_ms.saturating_mul(1_000_000));
        loop {
            if let Some(result) = self.completion(cid) {
                return result;
            }
            if cpu::now_nanos() >= deadline {
                self.abandon(cid);
                return Err("NVMe command timeout");
            }
            core::hint::spin_loop();
        }
    }
}
