use alloc::string::String;
use alloc::sync::Arc;

use cranos_runtime::guest_apics::Start;

use super::super::api::{Boot, Guest, PrebuiltMemory, Slice};
use super::super::stored;
use super::vcpu::Processors;
use crate::cpu;
use crate::svm_smp::Turn;

#[derive(Clone, Copy)]
pub(super) enum CameFrom {
    Outside,
    Guest(u64),
    Disk,
}

pub(in crate::svm_uefi) struct Run<'a> {
    pub(in crate::svm_uefi) guest: Guest<'a>,
    pub(in crate::svm_uefi) copy: Option<Arc<stored::StoredGuest>>,
    pub(in crate::svm_uefi) prebuilt: Option<PrebuiltMemory>,
    pub(in crate::svm_uefi) now: Option<Boot>,
    pub(in crate::svm_uefi) starts: u64,
    pub(in crate::svm_uefi) result: Option<Result<String, String>>,
}

impl Run<'_> {
    pub(super) fn go_on(
        &mut self,
        all: &Processors,
        id: usize,
        core: &mut Turn,
        came: CameFrom,
    ) -> Option<Slice> {
        if self.result.is_some() {
            return Some(Slice::Ended);
        }
        if matches!(came, CameFrom::Guest(start) if start != self.starts || self.now.is_none()) {
            return Some(Slice::Preempted);
        }
        let result = match self.try_go_on(all, id, core, came) {
            Ok(Some(Slice::Ended)) => {
                all.others_leave();
                let boot = self.now.as_mut().expect("the end follows a start");
                // SAFETY: this processor has the lock and nobody is inside the guest.
                let first = unsafe { all.at(0) };
                if let Some(source) = boot.reset_req {
                    self.guest.reset(boot, first, source);
                    // The next start takes the same amount of memory, so this one gives it back before.
                    self.now = None;
                    self.guest.yielded_ns = Some(cpu::now_nanos());
                    return Some(Slice::Preempted);
                }
                Ok(self.guest.end(boot, first))
            }
            Ok(slice) => return slice,
            Err(why) => {
                all.others_leave();
                Err(why)
            }
        };
        self.now = None;
        self.result = Some(result);
        Some(Slice::Ended)
    }

    fn try_go_on(
        &mut self,
        all: &Processors,
        id: usize,
        core: &mut Turn,
        came: CameFrom,
    ) -> Result<Option<Slice>, String> {
        if self.now.is_none() {
            // A container of a stored guest goes on from the copy. A reset inside it starts the firmware.
            self.now = Some(
                self.guest
                    .start(self.copy.take(), self.prebuilt.take(), all)?,
            );
            self.starts += 1;
        }
        let boot = self.now.as_mut().expect("the guest has a start");
        boot.global_timer.on_enter_lock(id);
        boot.apics.set_holder(id);
        // SAFETY: this core runs the processor.
        let p = unsafe { all.at(id) };
        if p.fast_exits > 0 {
            self.guest.exits = self
                .guest
                .exits
                .saturating_add(core::mem::take(&mut p.fast_exits));
            boot.draws = true;
        }
        if p.pending_fast_eois > 0 {
            let count = core::mem::take(&mut p.pending_fast_eois);
            if boot.apics[id].start == Start::Runs {
                for _ in 0..count {
                    boot.apics[id].lapic.eoi();
                }
            }
        }
        match came {
            // INIT came while the processor was inside the guest. Then its last step does not count.
            CameFrom::Guest(_) if boot.apics[id].start == Start::Runs => {
                if let Some(slice) = self.guest.after(boot, p, core)? {
                    return Ok(Some(slice));
                }
            }
            CameFrom::Guest(_) | CameFrom::Disk => {}
            CameFrom::Outside => self.guest.go_on(p),
        }
        if self.guest.disk.arrived
            && let Some(slice) = self.guest.go_on_with_disk(boot, p)?
        {
            return Ok(Some(slice));
        }
        if self.guest.disk.wants_blocks() {
            return Ok(Some(Slice::Preempted));
        }
        unsafe { p.come_to(core, self.guest.flush_tlb_ctrl) };
        self.guest.before(boot, all, p, core)
    }
}
