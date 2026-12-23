//! Non-blocking parallel xHCI controller and root-port startup state machine.
//!
//! Advances every discovered PCI xHCI controller through BIOS handoff, halt,
//! host-controller reset (`HCRST`), run (`RS`), post-start settle, and parallel
//! root-port reset/settle without blocking the desktop frame loop. At most one
//! settled root port is addressed per [`ParallelXhciInit::step`] call so USB
//! control transfers yield back to desktop input and rendering between devices.

use alloc::vec::Vec;

/// Maximum time to wait for firmware to clear `USBLEGSUP.BIOS_OWNED` (bit 16).
pub const BIOS_HANDOFF_TIMEOUT_NS: u64 = 500_000_000;
/// Maximum time to wait for `USBSTS.HCH` (bit 0) after clearing `USBCMD.RS`.
pub const HALT_TIMEOUT_NS: u64 = 100_000_000;
/// Maximum time to wait for `USBCMD.HCRST` (bit 1) and `USBSTS.CNR` (bit 11) to clear.
pub const RESET_TIMEOUT_NS: u64 = 500_000_000;
/// Maximum time to wait for `USBSTS.HCH` (bit 0) to clear after setting `USBCMD.RS`.
pub const RUN_TIMEOUT_NS: u64 = 200_000_000;
/// Post-run controller settle delay before sampling root-hub `PORTSC` registers.
pub const CONTROLLER_SETTLE_NS: u64 = 30_000_000;
/// Maximum time to wait for a root-port reset (`PORTSC.PR` clear and `PED` set).
pub const PORT_RESET_TIMEOUT_NS: u64 = 300_000_000;
/// Post-reset recovery settle delay before sending `Enable Slot` + `Address Device`.
pub const PORT_SETTLE_NS: u64 = 20_000_000;

/// Bits preserved when writing `PORTSC` without accidentally clearing RW1C status bits.
pub const PORTSC_PRESERVE_MASK: u32 = 0x0E00_C200;
/// Write-1-to-clear status-change bits in `PORTSC` (bits 17..=23).
pub const PORTSC_CHANGE_BITS: u32 = 0x00FE_0000;
/// `PORTSC.CCS`: Current Connect Status (bit 0).
pub const PORTSC_CCS: u32 = 1 << 0;
/// `PORTSC.PED`: Port Enabled/Disabled (bit 1).
pub const PORTSC_PED: u32 = 1 << 1;
/// `PORTSC.PR`: Port Reset (bit 4).
pub const PORTSC_PR: u32 = 1 << 4;
/// `PORTSC.CSC`: Connect Status Change (bit 17).
pub const PORTSC_CSC: u32 = 1 << 17;
/// `PORTSC.PRC`: Port Reset Change (bit 21).
pub const PORTSC_PRC: u32 = 1 << 21;

/// Computes the `PORTSC` value that asserts root-port reset while clearing `PRC`.
#[must_use]
pub const fn portsc_reset_value(sc: u32) -> u32 {
    (sc & PORTSC_PRESERVE_MASK) | PORTSC_PR | PORTSC_PRC
}

/// Computes the `PORTSC` value that clears all active RW1C status-change bits.
#[must_use]
pub const fn portsc_clear_changes_value(sc: u32) -> u32 {
    (sc & PORTSC_PRESERVE_MASK) | (sc & PORTSC_CHANGE_BITS)
}

/// Result of validating MMIO capability registers and initiating BIOS handoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControllerStart {
    /// Controller is unresponsive, invalid, or DMA allocation failed.
    Skip,
    /// `USBLEGSUP` OS ownership was requested; poll until BIOS releases bit 16.
    WaitBiosHandoff,
    /// No active BIOS ownership remains; proceed directly to halting the controller.
    ReadyToHalt,
}

/// Reason a controller was abandoned during startup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControllerFailReason {
    /// `USBSTS.HCH` never asserted after clearing `USBCMD.RS`.
    HaltTimeout,
    /// `USBCMD.HCRST` or `USBSTS.CNR` never cleared after host-controller reset.
    ResetTimeout,
    /// `USBSTS.HCH` never cleared after asserting `USBCMD.RS`.
    RunTimeout,
}

impl ControllerFailReason {
    /// Short diagnostic label matching existing `[xhci]` serial logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HaltTimeout => "halt timeout",
            Self::ResetTimeout => "reset timeout",
            Self::RunTimeout => "run timeout",
        }
    }
}

/// Hardware operations invoked by [`ParallelXhciInit`] for controller `idx`.
pub trait XhciInitOps {
    /// Maps BAR0, validates capability offsets, allocates rings, and starts BIOS handoff.
    fn begin_controller(&mut self, idx: usize) -> ControllerStart;
    /// Returns `true` once firmware has cleared `USBLEGSUP.BIOS_OWNED` (bit 16).
    fn poll_bios_handoff(&mut self, idx: usize) -> bool;
    /// Clears legacy SMI enables in `USBLEGCTLSTS` once handoff finishes or expires.
    fn finish_bios_handoff(&mut self, idx: usize);
    /// Clears `USBCMD.RS` to halt controller `idx`.
    fn start_halt(&mut self, idx: usize);
    /// Returns `true` once `USBSTS.HCH` is asserted.
    fn is_halted(&mut self, idx: usize) -> bool;
    /// Asserts `USBCMD.HCRST` to reset controller `idx`.
    fn start_reset(&mut self, idx: usize);
    /// Returns `true` once `USBCMD.HCRST == 0` and `USBSTS.CNR == 0`.
    fn is_reset_done(&mut self, idx: usize) -> bool;
    /// Routes Intel PCH switchable ports, programs DCBAA/CRCR/ERST, and asserts `USBCMD.RS`.
    fn configure_and_start(&mut self, idx: usize);
    /// Returns `true` once `USBSTS.HCH == 0`.
    fn is_running(&mut self, idx: usize) -> bool;
    /// Called once when controller `idx` enters Running; returns the clamped `max_port` count.
    fn on_controller_running(&mut self, idx: usize) -> u8;
    /// Called when controller `idx` fails a startup timeout and should be dropped.
    fn on_controller_failed(&mut self, idx: usize, reason: ControllerFailReason);
    /// Non-blockingly drains pending events from controller `idx`'s event ring.
    fn drain_events(&mut self, idx: usize);
    /// Reads `PORTSC` for 1-based root port `port` on controller `idx`.
    fn read_portsc(&mut self, idx: usize, port: u8) -> u32;
    /// Writes `PORTSC` for 1-based root port `port` on controller `idx`.
    fn write_portsc(&mut self, idx: usize, port: u8, val: u32);
    /// Addresses and probes an already-reset, settled root port on controller `idx`.
    fn address_port(&mut self, idx: usize, port: u8);
    /// Called once all connected ports on controller `idx` have finished probing.
    fn on_controller_ready(&mut self, idx: usize, now_ns: u64);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PortStage {
    Resetting { deadline_ns: u64 },
    Settling { until_ns: u64 },
    Ready,
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PortEntry {
    port: u8,
    stage: PortStage,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ControllerStage {
    Unstarted,
    BiosHandoff { deadline_ns: u64 },
    Halting { deadline_ns: u64 },
    Resetting { deadline_ns: u64 },
    Starting { deadline_ns: u64 },
    Settling { until_ns: u64, max_port: u8 },
    ProbingPorts { ports: Vec<PortEntry> },
    Ready,
    Failed,
}

/// Outcome of one non-blocking [`ParallelXhciInit::step`] tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepOutcome {
    /// Every controller has either completed probing or failed cleanly.
    Done,
    /// At least one controller/port transitioned or one device was addressed.
    Progressed,
    /// All active controllers and ports are waiting on hardware timers or resets.
    Waiting {
        /// Earliest timer deadline across all pending controllers/ports, if any.
        earliest_deadline_ns: Option<u64>,
    },
}

/// Parallel non-blocking boot-time xHCI initialization scheduler.
pub struct ParallelXhciInit {
    stages: Vec<ControllerStage>,
}

impl ParallelXhciInit {
    /// Creates a new scheduler for `controller_count` PCI-discovered xHCI controllers.
    #[must_use]
    pub fn new(controller_count: usize) -> Self {
        let mut stages = Vec::with_capacity(controller_count);
        for _ in 0..controller_count {
            stages.push(ControllerStage::Unstarted);
        }
        Self { stages }
    }

    /// Returns the number of tracked controllers.
    #[must_use]
    pub fn controller_count(&self) -> usize {
        self.stages.len()
    }

    /// Returns `true` if controller `idx` has finished all port probes and is ready to poll.
    #[must_use]
    pub fn is_controller_ready(&self, idx: usize) -> bool {
        matches!(self.stages.get(idx), Some(ControllerStage::Ready))
    }

    /// Returns `true` if all controllers have finished (either ready or failed).
    #[must_use]
    pub fn is_done(&self) -> bool {
        self.stages
            .iter()
            .all(|s| matches!(s, ControllerStage::Ready | ControllerStage::Failed))
    }

    /// Advances all controllers and root ports non-blockingly at timestamp `now_ns`.
    ///
    /// At most one settled root port is addressed per call so the desktop loop
    /// keeps polling input and presenting frames between USB device probes.
    pub fn step(&mut self, now_ns: u64, ops: &mut impl XhciInitOps) -> StepOutcome {
        let mut progressed = false;
        let mut earliest_deadline: Option<u64> = None;

        // 1. Advance controller-level stages across every controller in parallel.
        for idx in 0..self.stages.len() {
            let (changed, wait_ns) = self.advance_controller(idx, now_ns, ops);
            progressed |= changed;
            if let Some(t) = wait_ns {
                earliest_deadline = Some(earliest_deadline.map_or(t, |cur| cur.min(t)));
            }
        }

        // 2. Advance port-level reset/settle stages across every ProbingPorts controller.
        for idx in 0..self.stages.len() {
            let ControllerStage::ProbingPorts { ports } = &mut self.stages[idx] else {
                continue;
            };
            ops.drain_events(idx);
            for entry in ports.iter_mut() {
                match entry.stage {
                    PortStage::Resetting { deadline_ns } => {
                        let sc = ops.read_portsc(idx, entry.port);
                        if (sc & PORTSC_CCS) == 0 {
                            entry.stage = PortStage::Done;
                            progressed = true;
                        } else if (sc & PORTSC_PR) == 0 && (sc & PORTSC_PED) != 0 {
                            ops.write_portsc(idx, entry.port, portsc_clear_changes_value(sc));
                            let until = now_ns.saturating_add(PORT_SETTLE_NS);
                            entry.stage = PortStage::Settling { until_ns: until };
                            earliest_deadline =
                                Some(earliest_deadline.map_or(until, |cur| cur.min(until)));
                            progressed = true;
                        } else if now_ns >= deadline_ns {
                            entry.stage = PortStage::Done;
                            progressed = true;
                        } else {
                            earliest_deadline = Some(
                                earliest_deadline.map_or(deadline_ns, |cur| cur.min(deadline_ns)),
                            );
                        }
                    }
                    PortStage::Settling { until_ns } => {
                        let sc = ops.read_portsc(idx, entry.port);
                        if (sc & PORTSC_CCS) == 0
                            || (sc & PORTSC_PED) == 0
                            || (sc & PORTSC_CSC) != 0
                        {
                            // Unplug or hot-replug during settle: hand back to runtime hotplug
                            // without clearing CSC.
                            entry.stage = PortStage::Done;
                            progressed = true;
                        } else if now_ns >= until_ns {
                            entry.stage = PortStage::Ready;
                            progressed = true;
                        } else {
                            earliest_deadline =
                                Some(earliest_deadline.map_or(until_ns, |cur| cur.min(until_ns)));
                        }
                    }
                    PortStage::Ready | PortStage::Done => {}
                }
            }
        }

        // 3. Address at most ONE ready port per tick across all controllers (PCI order).
        'address: for idx in 0..self.stages.len() {
            let ControllerStage::ProbingPorts { ports } = &mut self.stages[idx] else {
                continue;
            };
            for entry in ports.iter_mut() {
                if entry.stage == PortStage::Ready {
                    let port = entry.port;
                    entry.stage = PortStage::Done;
                    progressed = true;
                    // Re-verify live connection/enable with no pending connect-status change
                    // before allocating a device slot; leave CSC intact for runtime hotplug.
                    let sc = ops.read_portsc(idx, port);
                    if (sc & PORTSC_CCS) != 0 && (sc & PORTSC_PED) != 0 && (sc & PORTSC_CSC) == 0 {
                        ops.address_port(idx, port);
                        break 'address;
                    }
                }
            }
        }

        // 4. Mark any controller whose ports are all Done as Ready.
        for idx in 0..self.stages.len() {
            let finished = match &self.stages[idx] {
                ControllerStage::ProbingPorts { ports } => {
                    ports.iter().all(|p| p.stage == PortStage::Done)
                }
                _ => false,
            };
            if finished {
                self.stages[idx] = ControllerStage::Ready;
                ops.on_controller_ready(idx, now_ns);
                progressed = true;
            }
        }

        if self.is_done() {
            StepOutcome::Done
        } else if progressed {
            StepOutcome::Progressed
        } else {
            StepOutcome::Waiting {
                earliest_deadline_ns: earliest_deadline,
            }
        }
    }

    fn advance_controller(
        &mut self,
        idx: usize,
        now_ns: u64,
        ops: &mut impl XhciInitOps,
    ) -> (bool, Option<u64>) {
        let mut progressed = false;
        loop {
            match self.stages[idx] {
                ControllerStage::Unstarted => {
                    progressed = true;
                    match ops.begin_controller(idx) {
                        ControllerStart::Skip => {
                            self.stages[idx] = ControllerStage::Failed;
                            return (true, None);
                        }
                        ControllerStart::WaitBiosHandoff => {
                            self.stages[idx] = ControllerStage::BiosHandoff {
                                deadline_ns: now_ns.saturating_add(BIOS_HANDOFF_TIMEOUT_NS),
                            };
                        }
                        ControllerStart::ReadyToHalt => {
                            ops.start_halt(idx);
                            self.stages[idx] = ControllerStage::Halting {
                                deadline_ns: now_ns.saturating_add(HALT_TIMEOUT_NS),
                            };
                        }
                    }
                }
                ControllerStage::BiosHandoff { deadline_ns } => {
                    if ops.poll_bios_handoff(idx) || now_ns >= deadline_ns {
                        ops.finish_bios_handoff(idx);
                        ops.start_halt(idx);
                        self.stages[idx] = ControllerStage::Halting {
                            deadline_ns: now_ns.saturating_add(HALT_TIMEOUT_NS),
                        };
                        progressed = true;
                    } else {
                        return (progressed, Some(deadline_ns));
                    }
                }
                ControllerStage::Halting { deadline_ns } => {
                    if ops.is_halted(idx) {
                        ops.start_reset(idx);
                        self.stages[idx] = ControllerStage::Resetting {
                            deadline_ns: now_ns.saturating_add(RESET_TIMEOUT_NS),
                        };
                        progressed = true;
                    } else if now_ns >= deadline_ns {
                        ops.on_controller_failed(idx, ControllerFailReason::HaltTimeout);
                        self.stages[idx] = ControllerStage::Failed;
                        return (true, None);
                    } else {
                        return (progressed, Some(deadline_ns));
                    }
                }
                ControllerStage::Resetting { deadline_ns } => {
                    if ops.is_reset_done(idx) {
                        ops.configure_and_start(idx);
                        self.stages[idx] = ControllerStage::Starting {
                            deadline_ns: now_ns.saturating_add(RUN_TIMEOUT_NS),
                        };
                        progressed = true;
                    } else if now_ns >= deadline_ns {
                        ops.on_controller_failed(idx, ControllerFailReason::ResetTimeout);
                        self.stages[idx] = ControllerStage::Failed;
                        return (true, None);
                    } else {
                        return (progressed, Some(deadline_ns));
                    }
                }
                ControllerStage::Starting { deadline_ns } => {
                    if ops.is_running(idx) {
                        let max_port = ops.on_controller_running(idx);
                        let until = now_ns.saturating_add(CONTROLLER_SETTLE_NS);
                        self.stages[idx] = ControllerStage::Settling {
                            until_ns: until,
                            max_port,
                        };
                        return (true, Some(until));
                    } else if now_ns >= deadline_ns {
                        ops.on_controller_failed(idx, ControllerFailReason::RunTimeout);
                        self.stages[idx] = ControllerStage::Failed;
                        return (true, None);
                    } else {
                        return (progressed, Some(deadline_ns));
                    }
                }
                ControllerStage::Settling { until_ns, max_port } => {
                    ops.drain_events(idx);
                    if now_ns < until_ns {
                        return (progressed, Some(until_ns));
                    }
                    // Controller settled: kick off resets for all connected ports in parallel.
                    let mut ports = Vec::new();
                    let mut earliest: Option<u64> = None;
                    for port in 1..=max_port {
                        let sc = ops.read_portsc(idx, port);
                        if (sc & PORTSC_CCS) == 0 {
                            continue;
                        }
                        if (sc & PORTSC_PED) == 0 {
                            ops.write_portsc(idx, port, portsc_reset_value(sc));
                            let dl = now_ns.saturating_add(PORT_RESET_TIMEOUT_NS);
                            ports.push(PortEntry {
                                port,
                                stage: PortStage::Resetting { deadline_ns: dl },
                            });
                            earliest = Some(earliest.map_or(dl, |cur| cur.min(dl)));
                        } else {
                            ops.write_portsc(idx, port, portsc_clear_changes_value(sc));
                            let until = now_ns.saturating_add(PORT_SETTLE_NS);
                            ports.push(PortEntry {
                                port,
                                stage: PortStage::Settling { until_ns: until },
                            });
                            earliest = Some(earliest.map_or(until, |cur| cur.min(until)));
                        }
                    }
                    if ports.is_empty() {
                        self.stages[idx] = ControllerStage::Ready;
                        ops.on_controller_ready(idx, now_ns);
                        return (true, None);
                    }
                    self.stages[idx] = ControllerStage::ProbingPorts { ports };
                    return (true, earliest);
                }
                ControllerStage::ProbingPorts { .. }
                | ControllerStage::Ready
                | ControllerStage::Failed => {
                    return (progressed, None);
                }
            }
        }
    }
}
