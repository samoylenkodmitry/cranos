use super::super::{cpu, log};
use super::state::{NvmeController, Result, SetupProgress};
use cranos_runtime::nvme_recovery::{Controller, Epoch, FATAL, Fault, Health, READY, Recovery};

const SECOND: u64 = 1_000_000_000;
const SILENCE: u64 = 2 * SECOND;

impl NvmeController {
    pub(in super::super) fn is_working(&mut self) -> bool {
        matches!(self.status(), Some(status) if status & (READY | FATAL) == READY)
    }

    pub(in super::super) fn admin_ready(&mut self) -> bool {
        self.recovery.is_ready()
            && !self.is_recovering()
            && !self.background.has_admin()
            && self.admin_q.prepare().is_ok()
    }

    pub(in super::super) fn epoch(&self) -> Epoch {
        self.recovery.epoch()
    }

    pub(in super::super) fn stopped_during_command(&mut self, now: u64) -> bool {
        if now < self.next_check {
            return false;
        }
        self.next_check = now + SECOND / 100;
        !self.is_working()
    }

    pub(in super::super) fn command_started(&mut self, now: u64) {
        self.next_check = now + SECOND / 100;
        self.used = now;
        self.waits_since.get_or_insert(now);
    }

    pub(in super::super) fn answered(&mut self) {
        self.recovery.answered();
        self.waits_since = None;
    }

    pub(in super::super) fn is_silent(&self) -> bool {
        self.waits_since
            .is_some_and(|since| cpu::now_nanos() >= since + SILENCE)
    }

    pub(in super::super) fn others_work(&self, time: u64) -> bool {
        self.background.has_command() || self.used != 0 && cpu::now_nanos() < self.used + time
    }

    pub(in super::super) fn command_started_beside(&mut self, now: u64) {
        self.next_check = self.next_check.min(now + SECOND / 100);
    }

    pub(in super::super) fn mark_resumed(&mut self, ready_limit_ms: u64) {
        self.recovery = Recovery::new(ready_limit_ms);
        self.waits_since = None;
        self.next_check = 0;
        self.setup = SetupProgress::default();
    }

    pub(in super::super) fn check_now(&mut self) {
        self.next_check = 0;
    }

    pub(in super::super) fn has_fault(&self) -> bool {
        self.io_q.fault().or(self.bulk.queue.fault()).is_some()
    }

    fn state(&self) -> Result<()> {
        match self.recovery.health() {
            Health::Ready => Ok(()),
            Health::Recovering => Err("the NVMe controller is in recovery"),
            Health::Failed => Err("the NVMe controller failed"),
            Health::Removed => Err("the NVMe disk was removed"),
        }
    }

    pub(in super::super) fn accepts(&self) -> Result<()> {
        self.state()?;
        match self.recovery.is_ready() && !self.has_fault() {
            true => Ok(()),
            false => Err("the NVMe controller is in recovery"),
        }
    }

    pub(in super::super) fn recover(&mut self) -> Result<()> {
        let now = cpu::now_nanos();
        let mut recovery = core::mem::take(&mut self.recovery);
        let event = if !recovery.is_ready() {
            recovery.step(now, self)
        } else if self.io_q.prepare().is_err() || self.has_fault() {
            let fault = self.io_q.fault().or(self.bulk.queue.fault());
            fault.and_then(|fault| recovery.fault(now, fault, self))
        } else if now >= self.next_check {
            self.next_check = now + SECOND;
            if self.is_working() {
                None
            } else {
                recovery.fault(now, Fault::Broken, self)
            }
        } else {
            None
        };
        self.recovery = recovery;
        if !self.recovery.is_ready() {
            self.waits_since.get_or_insert(now);
        } else if event.is_some() {
            self.waits_since = None;
        }
        if let Some(event) = event {
            log(self.pci_loc, event);
        }
        if !self.recovery.keeps_commands() {
            // The buffers wait for `enable`.
            self.bulk.end_all("the NVMe controller stopped");
        }
        self.state()
    }

    pub(in super::super) fn is_recovering(&self) -> bool {
        match self.recovery.health() {
            // The next look at the controller starts the recovery.
            Health::Ready => self.has_fault(),
            health => health == Health::Recovering,
        }
    }

    pub(in super::super) fn next_step(&self, now: u64) -> u64 {
        if self.recovery.is_ready() {
            self.next_check
        } else if self.recovery.is_waiting() {
            now + SECOND / 4
        } else {
            now
        }
    }
}
