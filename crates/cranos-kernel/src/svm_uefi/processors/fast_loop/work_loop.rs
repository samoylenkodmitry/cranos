use core::sync::atomic::Ordering;

use cranos_runtime::start_record::{Part, Step, Stop};
use cranos_runtime::vcpu_sched::UEFI_SLOT;
use cranos_runtime::virtual_nvme::VIRTUAL_NVME_BAR0_SIZE;
use cranos_runtime::virtual_xhci::VIRTUAL_XHCI_BAR0_SIZE;

use crate::cpu;
use crate::svm::{VMCB_EXITINFO2, VMEXIT_INTR, VMEXIT_NMI, rd_u64};
use crate::svm_smp::{self, Turn};
use crate::svm_uefi::api::{Slice, UEFI_WAKES};

use super::super::pool::{FastWindow, PooledRun};
use super::super::run::CameFrom;
use super::fast_exit::service_host_interrupt;

impl PooledRun<'_> {
    pub(in crate::svm_uefi::processors) fn work(&self, id: usize, core: &mut Turn) -> Slice {
        let mut came = CameFrom::Outside;
        let mut stopped: Option<(Stop, u64)> = None;
        let answered = |stopped: &mut Option<(Stop, u64)>| {
            if let Some((stop, left)) = stopped.take() {
                self.start.answered(stop, self.ns_since(left));
            }
        };
        loop {
            let mut run = self.lock();
            let slice = run.go_on(&self.all, id, core, came);
            came = CameFrom::Guest(run.starts);
            let wakes = run
                .now
                .as_mut()
                .map(|boot| boot.apics.take_wakes())
                .into_iter()
                .flatten();
            // The other processors look at this number under the lock.
            wakes.clone().for_each(|other| {
                UEFI_WAKES[other].fetch_add(1, Ordering::AcqRel);
            });
            // Record any NVMe reads served directly from RAM via `StartReads` without hitting BSP.
            run.guest.disk.drain_prefetched_reads(|bytes, ns| {
                self.start.mark(Step::Read, cpu::now_nanos);
                self.start.read(bytes, ns);
            });
            // Compute the earliest timer/peripheral/slice deadline before releasing `self.run`
            // so processor-private MSR exits (`0x48`/`0x49`/`0xC000_0103`), safe `HV_X64_MSR_TPR`
            // accesses, `PAUSE`, and physical `INTR` / NPT shootdown exits can loop lock-free,
            // and so dedicated AP cores arm stable oneshot LAPIC timers.
            let mut handoff_wake = None;
            let fast = if slice.is_none() && core.worker.is_some() {
                self.compute_fast_deadlines(&mut run, id)
            } else {
                if matches!(slice, Some(Slice::Preempted)) {
                    let global_dl = Self::global_deadline_ns(&run);
                    if let Some(boot) = run.now.as_ref() {
                        handoff_wake = boot.global_timer.handoff_on_preempt(
                            id,
                            global_dl,
                            boot.halted,
                            self.all.count(),
                        );
                    }
                }
                FastWindow::default()
            };
            // This processor is outside the guest, so nobody waits for it during the read or learn.
            let fetch = matches!(slice, Some(Slice::Preempted))
                .then(|| run.guest.disk.take_fetch())
                .flatten();
            let pending_learn = run.now.as_mut().and_then(|boot| boot.pending_learn.take());
            drop(run);
            for other in wakes {
                svm_smp::wake_processor(UEFI_SLOT, other);
            }
            if let Some(other) = handoff_wake {
                svm_smp::wake_processor(UEFI_SLOT, other);
            }
            if let Some((copy, changed)) = pending_learn {
                copy.learn(changed);
            }
            if let Some(mut fetch) = fetch {
                answered(&mut stopped);
                fetch.read();
                self.start.mark(Step::Read, cpu::now_nanos);
                self.start
                    .read(fetch.piece.bytes.len() as u64, fetch.took_ns);
                self.lock().guest.disk.bring(fetch);
                came = CameFrom::Disk;
                continue;
            }
            answered(&mut stopped);
            if let Some(slice) = slice {
                return slice;
            }
            // SAFETY: this core runs the processor, and `before` made it ready inside `in_guest`.
            let p = unsafe { self.all.at(id) };
            let (code, timing, intr_serviced) = self.run_in_guest_burst(id, p, core, &fast);
            if matches!(code, VMEXIT_INTR | VMEXIT_NMI) && !intr_serviced {
                core.note_intr_exit();
                // Open the host interrupt window OUTSIDE `self.run` so physical LAPIC timer,
                // IPI, and device IRQ handlers run lock-free without stalling sibling vCPUs.
                service_host_interrupt();
            }
            if let Some((entered, left)) = timing {
                let address = unsafe { rd_u64(p.vmcb, VMCB_EXITINFO2) };
                self.start
                    .part(Part::Inside, || self.ns(left.saturating_sub(entered)));
                let disk_bar = (fast.nvme_bar != 0)
                    .then_some(fast.nvme_bar..fast.nvme_bar.saturating_add(VIRTUAL_NVME_BAR0_SIZE));
                let dev_bar = (fast.xhci_bar != 0)
                    .then_some(fast.xhci_bar..fast.xhci_bar.saturating_add(VIRTUAL_XHCI_BAR0_SIZE));
                stopped = Some((
                    Stop::of_with_bars(code, address, p.regs.rcx as u32, disk_bar, dev_bar),
                    left,
                ));
            }
        }
    }
}
