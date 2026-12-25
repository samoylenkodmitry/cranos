//! One controller: its registers, its DMA memory and the hardware steps of its recovery.
use super::queue::{NO_NAMESPACE, NvmeCmd, NvmeQueue, Q_DEPTH};
use super::bulk::{self, Bulk};
use super::{background, cpu, kprintln, log, pci_read32, pci_write32, rd32, wr32, wr64};
use cranos_runtime::nvme_recovery::{
    Controller, Epoch, FATAL, Fault, Health, Lost, READY, Recovery, Setup,
};

type Result<T> = core::result::Result<T, &'static str>;

const CC: u64 = 0x14;
const CSTS: u64 = 0x1C;
const COMMAND: u8 = 0x04;
const BAR: u8 = 0x10;
const MEMORY_SPACE: u32 = 0x0002;
const BUS_MASTER: u32 = 0x0004;
const SECOND: u64 = 1_000_000_000;
const SILENCE: u64 = 2 * SECOND;

pub(super) struct NvmeController {
    pub(super) pci_loc: (u8, u8, u8),
    pub(super) bar0: u64,
    pub(super) model: String,
    pub(super) serial: String,
    pub(super) firmware: String,
    pub(super) max_xfer_bytes: usize,
    pub(super) admin_q: NvmeQueue,
    pub(super) admin_buf_phys: u64,
    pub(super) io_q: NvmeQueue,
    pub(super) background: background::Slot,
    pub(super) bulk: Bulk,
    pub(super) prp_list_phys: u64,
    pub(super) bounce_phys: u64,
    /// Identifier, sector size and number of sectors.
    pub(super) namespaces: Vec<(u32, usize, u64)>,
    pub(super) recovery: Recovery,
    ready_limit_ms: u64,
    pci: PciState,
    setup: SetupProgress,
    /// The time of the next look at the status register.
    next_check: u64,
    /// The time of the last command in the first queue.
    used: u64,
    /// The first queue waits for an answer since this time. A lost command counts until the controller works
    /// again.
    waits_since: Option<u64>,
}

/// Values of the firmware. A device that comes back has lost them.
struct PciState {
    id: u32,
    command: u32,
    bar: [u32; 2],
    /// Offset and value of the PCIe device control register. It holds the payload size limits.
    device_control: Option<(u8, u32)>,
}

impl PciState {
    fn read((bus, dev, func): (u8, u8, u8)) -> Self {
        let read = |at| pci_read32(bus, dev, func, at);
        let mut device_control = None;
        let mut at = if read(COMMAND) & (1 << 20) != 0 { read(0x34) as u8 & !3 } else { 0 };
        for _ in 0..48 {
            if at < 0x40 {
                break;
            }
            let header = read(at);
            if header as u8 == 0x10 {
                device_control = Some((at + 8, read(at + 8) & 0xFFFF));
                break;
            }
            at = (header >> 8) as u8 & !3;
        }
        Self {
            id: read(0),
            command: read(COMMAND) & 0xFFFF,
            bar: [read(BAR), read(BAR + 4)],
            device_control,
        }
    }
}

#[derive(Default)]
struct SetupProgress {
    step: usize,
    cid: Option<u16>,
}

/// The steps before the first namespace.
pub(super) const IDENTIFY: usize = 0;
pub(super) const QUEUE_COUNT: usize = 1;
pub(super) const COMPLETION_QUEUE: usize = 2;
pub(super) const SUBMISSION_QUEUE: usize = 3;
pub(super) const BULK_COMPLETIONS: usize = 4;
pub(super) const BULK_SUBMISSIONS: usize = 5;
const NAMESPACES: usize = 6;

/// Serial number and model from an Identify Controller reply.
pub(super) fn identity(reply: &[u8]) -> (String, String) {
    let text = |bytes| core::str::from_utf8(bytes).unwrap_or("").trim();
    let model = match text(&reply[24..64]) {
        "" => "NVMe SSD",
        model => model,
    };
    (text(&reply[4..24]).into(), model.into())
}

/// Sector size and number of sectors from an Identify Namespace reply.
pub(super) fn geometry(reply: &[u8]) -> Option<(usize, u64)> {
    let sectors = u64::from_le_bytes(reply[..8].try_into().unwrap());
    let format = (reply[26] & 0x0F) as usize;
    let shift = reply[128 + format * 4 + 2];
    (sectors != 0 && (9..=12).contains(&shift)).then(|| (1usize << shift, sectors))
}

/// Reads the answer to an Identify Namespace command at the power-on. `None`: no namespace has this number.
pub(super) fn namespace(answer: Result<u32>, reply: &[u8]) -> Result<Option<(usize, u64)>> {
    match answer {
        Err(NO_NAMESPACE) => Ok(None),
        Err(why) => Err(why),
        Ok(_) if reply[..8] == [0; 8] => Ok(None),
        Ok(_) => geometry(reply).map(Some).ok_or("a namespace has a sector size without support"),
    }
}

impl NvmeController {
    pub(super) fn new(
        pci_loc: (u8, u8, u8),
        bar0: u64,
        ready_limit_ms: u64,
        admin_q: NvmeQueue,
        io_q: NvmeQueue,
        bulk_q: NvmeQueue,
        admin_buf_phys: u64,
        prp_list_phys: u64,
    ) -> Self {
        Self {
            pci_loc,
            bar0,
            admin_q,
            io_q,
            admin_buf_phys,
            prp_list_phys,
            pci: PciState::read(pci_loc),
            recovery: Recovery::new(ready_limit_ms),
            ready_limit_ms,
            model: String::new(),
            serial: String::new(),
            firmware: String::new(),
            max_xfer_bytes: 0,
            bounce_phys: 0,
            namespaces: Vec::new(),
            background: background::Slot::default(),
            bulk: Bulk::new(bulk_q),
            setup: SetupProgress::default(),
            next_check: 0,
            used: 0,
            waits_since: None,
        }
    }

    pub(super) fn admin_reply(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.admin_buf_phys as *const u8, 4096) }
    }

    pub(super) fn setup_command(&self, step: usize) -> NvmeCmd {
        const SIZE: u32 = ((Q_DEPTH - 1) as u32) << 16;
        let mut cmd = NvmeCmd::ZERO;
        match step {
            IDENTIFY => (cmd.cdw0, cmd.prp1, cmd.cdw10) = (0x06, self.admin_buf_phys, 1),
            // Strict controllers need the number of queues before the first queue. This asks for two
            // submission queues and two completion queues. The numbers start at zero.
            QUEUE_COUNT => (cmd.cdw0, cmd.cdw10, cmd.cdw11) = (0x09, 0x07, 1 << 16 | 1),
            COMPLETION_QUEUE | SUBMISSION_QUEUE | BULK_COMPLETIONS | BULK_SUBMISSIONS => {
                let (rings, number) = match step {
                    COMPLETION_QUEUE | SUBMISSION_QUEUE => (self.io_q.rings(), 1),
                    _ => (self.bulk.queue.rings(), bulk::QUEUE as u32),
                };
                cmd.cdw10 = SIZE | number;
                // The queue memory is contiguous. The queue sends no interrupt.
                (cmd.cdw0, cmd.prp1, cmd.cdw11) = match step {
                    COMPLETION_QUEUE | BULK_COMPLETIONS => (0x05, rings.1, 1),
                    _ => (0x01, rings.0, number << 16 | 1),
                };
            }
            _ => cmd = self.identify_namespace(self.namespaces[step - NAMESPACES].0),
        }
        cmd
    }

    pub(super) fn identify_namespace(&self, nsid: u32) -> NvmeCmd {
        let mut cmd = NvmeCmd::ZERO;
        (cmd.cdw0, cmd.nsid, cmd.prp1) = (0x06, nsid, self.admin_buf_phys);
        cmd
    }

    /// Looks at the answer to a step for the second queue. A controller can work without this queue.
    pub(super) fn check_second_queue(&mut self, step: usize, result: Result<u32>) {
        // Each half of the answer holds the last number of its queues, from zero.
        let granted = match step {
            QUEUE_COUNT => result.is_ok_and(|count| count as u16 != 0 && count >> 16 != 0),
            _ => result.is_ok(),
        };
        if self.bulk.works && !granted {
            let (bus, dev, func) = self.pci_loc;
            kprintln!("[nvme] {bus:02x}:{dev:02x}.{func} has no second queue, so the store reads one piece at a time");
            self.bulk.works = false;
        }
    }

    /// The disk in the slot must be the known one.
    fn check_setup(&mut self, step: usize, result: Result<u32>) -> Result<()> {
        match step {
            QUEUE_COUNT | BULK_COMPLETIONS | BULK_SUBMISSIONS => {
                self.check_second_queue(step, result);
                return Ok(());
            }
            _ => result?,
        };
        let same = match step {
            IDENTIFY => identity(self.admin_reply()) == (self.serial.clone(), self.model.clone()),
            COMPLETION_QUEUE | SUBMISSION_QUEUE => true,
            _ => {
                let (_, sector, count) = self.namespaces[step - NAMESPACES];
                geometry(self.admin_reply()) == Some((sector, count))
            }
        };
        if same { Ok(()) } else { Err("another disk is in the slot") }
    }

    /// The controller accepts commands and reports no fatal error.
    pub(super) fn is_working(&mut self) -> bool {
        matches!(self.status(), Some(status) if status & (READY | FATAL) == READY)
    }

    /// Admin commands change no recovery state. They wait for a working controller.
    pub(super) fn admin_ready(&mut self) -> bool {
        self.recovery.is_ready()
            && !self.is_recovering()
            && !self.background.has_admin()
            && self.admin_q.prepare().is_ok()
    }

    pub(super) fn epoch(&self) -> Epoch {
        self.recovery.epoch()
    }

    /// Checks the status register while a command is in flight. The caller asks in each poll. Most
    /// calls read no register.
    pub(super) fn stopped_during_command(&mut self, now: u64) -> bool {
        if now < self.next_check {
            return false;
        }
        self.next_check = now + SECOND / 100;
        !self.is_working()
    }

    pub(super) fn command_started(&mut self, now: u64) {
        self.next_check = now + SECOND / 100;
        self.used = now;
        self.waits_since.get_or_insert(now);
    }

    /// The first queue got an answer.
    pub(super) fn answered(&mut self) {
        self.recovery.answered();
        self.waits_since = None;
    }

    /// The disk gives no answer for a longer time than a slow one needs.
    pub(super) fn is_silent(&self) -> bool {
        self.waits_since.is_some_and(|since| cpu::now_nanos() >= since + SILENCE)
    }

    /// The first queue got a command in this time, or it still works on one.
    pub(super) fn others_work(&self, time: u64) -> bool {
        self.background.has_command() || self.used != 0 && cpu::now_nanos() < self.used + time
    }

    /// The same for a command in another queue. It does not delay the check for the first queue.
    pub(super) fn command_started_beside(&mut self, now: u64) {
        self.next_check = self.next_check.min(now + SECOND / 100);
    }

    /// Resets software recovery state after a synchronous S3 resume brought the controller back up.
    pub(super) fn mark_resumed(&mut self, ready_limit_ms: u64) {
        self.recovery = Recovery::new(ready_limit_ms);
        self.waits_since = None;
        self.next_check = 0;
        self.setup = SetupProgress::default();
    }

    pub(super) fn ready_limit_ms(&self) -> u64 {
        self.ready_limit_ms
    }

    /// Forces the next `recover()` step to re-check controller status immediately.
    pub(super) fn check_now(&mut self) {
        self.next_check = 0;
    }

    /// A queue lost a command or got a wrong answer. The recovery has not started yet.
    pub(super) fn has_fault(&self) -> bool {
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

    /// The controller takes a command for the second queue now.
    pub(super) fn accepts(&self) -> Result<()> {
        self.state()?;
        match self.recovery.is_ready() && !self.has_fault() {
            true => Ok(()),
            false => Err("the NVMe controller is in recovery"),
        }
    }

    /// Advances the recovery by one step. No call waits. The first queue may have no command in flight.
    pub(super) fn recover(&mut self) -> Result<()> {
        let now = cpu::now_nanos();
        let mut recovery = core::mem::take(&mut self.recovery);
        let event = if !recovery.is_ready() {
            recovery.step(now, self)
        } else if self.io_q.prepare().is_err() || self.has_fault() {
            let fault = self.io_q.fault().or(self.bulk.queue.fault());
            fault.and_then(|fault| recovery.fault(now, fault, self))
        } else if now >= self.next_check {
            self.next_check = now + SECOND;
            if self.is_working() { None } else { recovery.fault(now, Fault::Broken, self) }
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

    pub(super) fn is_recovering(&self) -> bool {
        match self.recovery.health() {
            // The next look at the controller starts the recovery.
            Health::Ready => self.has_fault(),
            health => health == Health::Recovering,
        }
    }

    /// The time of the next useful call to `recover`.
    pub(super) fn next_step(&self, now: u64) -> u64 {
        if self.recovery.is_ready() {
            self.next_check
        } else if self.recovery.is_waiting() {
            now + SECOND / 4
        } else {
            now
        }
    }

    fn config(&self, at: u8) -> u32 {
        pci_read32(self.pci_loc.0, self.pci_loc.1, self.pci_loc.2, at)
    }

    fn set_config(&self, at: u8, value: u32) {
        pci_write32(self.pci_loc.0, self.pci_loc.1, self.pci_loc.2, at, value);
    }
}

impl Controller for NvmeController {
    fn status(&mut self) -> Option<u32> {
        let status = rd32(self.bar0 + CSTS);
        // A read without a device returns all ones on hardware. Some hosts return zero. A new
        // device in the slot has no address yet.
        if status & READY != 0 && status != u32::MAX {
            return Some(status);
        }
        let present = self.config(0) == self.pci.id
            && self.config(COMMAND) & MEMORY_SPACE != 0
            && self.config(BAR) == self.pci.bar[0];
        (present && status != u32::MAX).then_some(status)
    }

    fn abort(&mut self, cid: u16) -> bool {
        if self.background.has_admin() || self.admin_q.prepare().is_err() {
            return false;
        }
        let mut cmd = NvmeCmd::ZERO;
        let queue = if self.io_q.fault().is_some() { 1 } else { bulk::QUEUE as u32 };
        (cmd.cdw0, cmd.cdw10) = (0x08, (cid as u32) << 16 | queue);
        // Nobody waits for the reply. The queue drops it.
        let abort = self.admin_q.submit(cmd);
        self.admin_q.abandon(abort);
        true
    }

    fn lost_command(&mut self) -> Lost {
        // `reap` has already looked at the second queue.
        let _ = self.io_q.prepare();
        match (self.io_q.fault(), self.bulk.queue.fault()) {
            (None, None) => Lost::Finished,
            (Some(Fault::Broken), _) | (_, Some(Fault::Broken)) => Lost::Unknown,
            _ => Lost::Pending,
        }
    }

    fn disable(&mut self) {
        wr32(self.bar0 + CC, rd32(self.bar0 + CC) & !1);
    }

    fn isolate(&mut self) {
        self.set_config(COMMAND, self.pci.command & !BUS_MASTER);
        // The write has reached the device when this read returns.
        self.config(COMMAND);
    }

    fn enable(&mut self) {
        self.admin_q.reset();
        self.io_q.reset();
        self.bulk.drive_stopped();
        self.setup = SetupProgress::default();
        self.set_config(COMMAND, self.pci.command | BUS_MASTER);
        let (submissions, completions) = self.admin_q.rings();
        wr32(self.bar0 + 0x24, (((Q_DEPTH - 1) as u32) << 16) | (Q_DEPTH - 1) as u32);
        wr64(self.bar0 + 0x28, submissions);
        wr64(self.bar0 + 0x30, completions);
        // Pages of 4 KiB, submission entries of 64 bytes, completion entries of 16 bytes.
        wr32(self.bar0 + CC, (4 << 20) | (6 << 16) | 1);
    }

    fn setup(&mut self) -> Setup {
        if let Some(cid) = self.setup.cid {
            let Some(result) = self.admin_q.completion(cid) else {
                return Setup::Pending;
            };
            if let Err(reason) = self.check_setup(self.setup.step, result) {
                return Setup::Refused(reason);
            }
            self.setup.cid = None;
            self.setup.step += 1;
        }
        if self.setup.step == BULK_COMPLETIONS && !self.bulk.works {
            self.setup.step = NAMESPACES;
        }
        if self.setup.step == NAMESPACES + self.namespaces.len() {
            return Setup::Done;
        }
        if self.admin_q.prepare().is_err() {
            return Setup::Refused("the admin queue broke during the setup");
        }
        self.setup.cid = Some(self.admin_q.submit(self.setup_command(self.setup.step)));
        Setup::Pending
    }

    fn restore(&mut self) -> bool {
        if self.config(0) != self.pci.id {
            return false;
        }
        // The device decodes no address while its address changes.
        self.set_config(COMMAND, self.pci.command & !(MEMORY_SPACE | BUS_MASTER));
        self.set_config(BAR, self.pci.bar[0]);
        if self.pci.bar[0] & 4 != 0 {
            self.set_config(BAR + 4, self.pci.bar[1]);
        }
        if let Some((at, value)) = self.pci.device_control {
            self.set_config(at, value);
        }
        self.set_config(COMMAND, self.pci.command & !BUS_MASTER);
        self.status().is_some()
    }
}
