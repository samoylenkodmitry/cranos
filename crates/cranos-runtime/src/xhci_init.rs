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
pub const CONTROLLER_SETTLE_NS: u64 = 10_000_000;
/// Maximum time to wait for a root-port reset (`PORTSC.PR` clear and `PED` set).
pub const PORT_RESET_TIMEOUT_NS: u64 = 300_000_000;
/// Post-reset recovery settle delay before sending `Enable Slot` + `Address Device`
/// (USB 2.0 §7.1.7.3 `TRSTRCY` = 10 ms).
pub const PORT_SETTLE_NS: u64 = 10_000_000;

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

/// Initial Default Control Endpoint (EP0) Max Packet Size per xHCI Spec §4.3.3.
///
/// Full-Speed (`speed == 1`) starts at 64 bytes so modern `bMaxPacketSize0 == 64`
/// devices skip the `Evaluate Context` command while devices advertising 8, 16, or
/// 32 bytes in their initial 8-byte device descriptor read are updated via
/// [`full_speed_ep0_mps_update`].
#[must_use]
pub const fn initial_ep0_mps(speed: u32) -> u32 {
    match speed {
        2 => 8,
        1 | 3 => 64,
        4..=6 => 512,
        _ => 64,
    }
}

/// Returns `Some(new_mps)` when a Full-Speed (`speed == 1`) device's first 8 bytes of
/// Device Descriptor advertise a valid `bMaxPacketSize0` that differs from
/// [`initial_ep0_mps`].
#[must_use]
pub const fn full_speed_ep0_mps_update(speed: u32, desc8: &[u8]) -> Option<u32> {
    if speed != 1 || desc8.len() < 8 || desc8[0] < 8 || desc8[1] != 1 {
        return None;
    }
    let mps = desc8[7] as u32;
    if matches!(mps, 8 | 16 | 32 | 64) && mps != initial_ep0_mps(speed) {
        Some(mps)
    } else {
        None
    }
}

/// Next EP0 action after an initial 18-byte `GET_DESCRIPTOR(Device)` attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceDescriptorFollowup {
    /// Initial 18-byte descriptor read succeeded; optionally update EP0 MPS before
    /// reading larger descriptors (e.g., 32-byte Full-Speed EP0 returned all 18 bytes
    /// in one packet, while 64-byte Full-Speed and non-Full-Speed slots need no update).
    Complete {
        /// New EP0 Max Packet Size to apply via `Evaluate Context`, if different from initial.
        update_ep0_mps: Option<u32>,
    },
    /// Initial 18-byte read returned a short packet (`8..18` bytes) from a Full-Speed
    /// device whose `bMaxPacketSize0` is smaller than [`initial_ep0_mps`]. Update EP0
    /// MPS to `update_ep0_mps` and re-issue the 18-byte `GET_DESCRIPTOR(Device)`.
    UpdateMpsAndReread {
        /// Advertised `bMaxPacketSize0` from byte 7 of the short descriptor packet.
        update_ep0_mps: u32,
    },
    /// Initial 18-byte read failed or returned fewer than 8 bytes on a Full-Speed device.
    /// Fall back to the legacy 8-byte `GET_DESCRIPTOR(Device)` probe, update EP0 MPS
    /// if needed, and retry the 18-byte read.
    FallbackShortProbe,
    /// Initial read failed or returned fewer than 18 bytes on a non-Full-Speed device
    /// (or yielded no usable Full-Speed MPS update); leave device metadata zeroed.
    Unavailable,
}

/// Decides the follow-up EP0 action after an initial 18-byte `GET_DESCRIPTOR(Device)` read.
///
/// Per xHCI Spec §4.3.3, Full-Speed (`speed == 1`) slots start at EP0 MPS = 64 bytes.
/// Because a USB Device Descriptor is 18 bytes (never an exact multiple of any valid
/// EP0 MPS in `{8, 16, 32, 64}`), requesting 18 bytes directly completes in one
/// transfer on 64-byte and 32-byte Full-Speed devices, returns a short 8- or 16-byte
/// packet on smaller Full-Speed EP0 devices so we can update EP0 MPS and re-read, and
/// falls back to the 8-byte probe if a legacy Full-Speed device rejects the 18-byte
/// request.
#[must_use]
pub const fn plan_device_descriptor_followup(
    speed: u32,
    initial_read: Option<&[u8]>,
) -> DeviceDescriptorFollowup {
    match initial_read {
        Some(bytes) if bytes.len() >= 18 => DeviceDescriptorFollowup::Complete {
            update_ep0_mps: full_speed_ep0_mps_update(speed, bytes),
        },
        Some(bytes) if speed == 1 && bytes.len() >= 8 => {
            if let Some(new_mps) = full_speed_ep0_mps_update(speed, bytes) {
                DeviceDescriptorFollowup::UpdateMpsAndReread {
                    update_ep0_mps: new_mps,
                }
            } else {
                DeviceDescriptorFollowup::Unavailable
            }
        }
        None if speed == 1 => DeviceDescriptorFollowup::FallbackShortProbe,
        Some(_) if speed == 1 => DeviceDescriptorFollowup::FallbackShortProbe,
        _ => DeviceDescriptorFollowup::Unavailable,
    }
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

/// Result of offering a batch of simultaneously settled root ports to [`XhciInitOps::start_port_batch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortBatchStart {
    /// Implementation does not support batched/async probing; fall back to [`XhciInitOps::address_port`].
    Declined,
    /// Non-blocking batch accepted and queued; drive to completion via [`XhciInitOps::step_port_batch`].
    InProgress,
    /// Batch completed synchronously inside [`XhciInitOps::start_port_batch`].
    Done,
}

/// Outcome of one non-blocking [`XhciInitOps::step_port_batch`] tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortBatchOutcome {
    /// All ports in this batch have completed enumeration and binding.
    Done,
    /// Non-blocking command/transfer state advanced without performing a blocking device bind.
    Progressed,
    /// One device in this batch was finalized/bound; remaining ports still wait to bind.
    BoundOne,
    /// All active ports in this batch are waiting on hardware completions or recovery timers.
    Waiting {
        /// Earliest timer/timeout deadline across pending ports, if any.
        earliest_deadline_ns: Option<u64>,
    },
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
    ///
    /// Not invoked while an asynchronous batch started by [`start_port_batch`](Self::start_port_batch)
    /// is in flight on controller `idx`, so the batch retains ownership of the event ring.
    fn drain_events(&mut self, idx: usize);
    /// Reads `PORTSC` for 1-based root port `port` on controller `idx`.
    fn read_portsc(&mut self, idx: usize, port: u8) -> u32;
    /// Writes `PORTSC` for 1-based root port `port` on controller `idx`.
    fn write_portsc(&mut self, idx: usize, port: u8, val: u32);
    /// Addresses and probes an already-reset, settled root port on controller `idx`.
    fn address_port(&mut self, idx: usize, port: u8);
    /// Starts addressing and probing one or more simultaneously settled root ports on
    /// controller `idx`.
    ///
    /// Returning [`PortBatchStart::InProgress`] keeps all offered ports in flight across
    /// subsequent ticks via [`step_port_batch`](Self::step_port_batch), allowing multiple
    /// controllers and desktop input/rendering to run concurrently. Returning
    /// [`PortBatchStart::Declined`] falls back to bounded single-port
    /// [`address_port`](Self::address_port) probing.
    fn start_port_batch(&mut self, _idx: usize, _ports: &[u8], _now_ns: u64) -> PortBatchStart {
        PortBatchStart::Declined
    }
    /// Advances an in-flight asynchronous batch started by
    /// [`start_port_batch`](Self::start_port_batch) on controller `idx`.
    ///
    /// When `allow_bind` is `true`, the batch may finalize at most one ready device after all
    /// in-flight async commands/transfers on controller `idx` have completed.
    fn step_port_batch(
        &mut self,
        _idx: usize,
        _now_ns: u64,
        _allow_bind: bool,
    ) -> PortBatchOutcome {
        PortBatchOutcome::Done
    }
    /// Called once all connected ports on controller `idx` have finished probing.
    fn on_controller_ready(&mut self, idx: usize, now_ns: u64);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PortStage {
    Resetting { deadline_ns: u64 },
    Settling { until_ns: u64 },
    Ready,
    Addressing,
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PortEntry {
    port: u8,
    stage: PortStage,
}

const INLINE_XHCI_PORTS: usize = 16;

#[derive(Clone, Debug, PartialEq, Eq)]
struct PortList {
    inline: [PortEntry; INLINE_XHCI_PORTS],
    inline_len: u8,
    extra: Vec<PortEntry>,
}

impl PortList {
    const fn new() -> Self {
        Self {
            inline: [PortEntry {
                port: 0,
                stage: PortStage::Done,
            }; INLINE_XHCI_PORTS],
            inline_len: 0,
            extra: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.inline_len = 0;
        self.extra.clear();
    }

    fn is_empty(&self) -> bool {
        self.inline_len == 0 && self.extra.is_empty()
    }

    fn push(&mut self, entry: PortEntry) {
        let idx = usize::from(self.inline_len);
        if idx < INLINE_XHCI_PORTS {
            self.inline[idx] = entry;
            self.inline_len += 1;
        } else {
            self.extra.push(entry);
        }
    }

    fn for_each_mut(&mut self, mut f: impl FnMut(&mut PortEntry)) {
        for entry in &mut self.inline[..usize::from(self.inline_len)] {
            f(entry);
        }
        for entry in &mut self.extra {
            f(entry);
        }
    }

    fn find_map_mut<R>(&mut self, mut f: impl FnMut(&mut PortEntry) -> Option<R>) -> Option<R> {
        for entry in &mut self.inline[..usize::from(self.inline_len)] {
            if let Some(res) = f(entry) {
                return Some(res);
            }
        }
        for entry in &mut self.extra {
            if let Some(res) = f(entry) {
                return Some(res);
            }
        }
        None
    }

    fn any_addressing(&self) -> bool {
        self.inline[..usize::from(self.inline_len)]
            .iter()
            .any(|p| p.stage == PortStage::Addressing)
            || self.extra.iter().any(|p| p.stage == PortStage::Addressing)
    }

    fn all_done(&self) -> bool {
        self.inline[..usize::from(self.inline_len)]
            .iter()
            .all(|p| p.stage == PortStage::Done)
            && self.extra.iter().all(|p| p.stage == PortStage::Done)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ControllerStage {
    Unstarted,
    BiosHandoff { deadline_ns: u64 },
    Halting { deadline_ns: u64 },
    Resetting { deadline_ns: u64 },
    Starting { deadline_ns: u64 },
    Settling { until_ns: u64, max_port: u8 },
    ProbingPorts,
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
    port_lists: Vec<PortList>,
}

impl ParallelXhciInit {
    /// Creates a new scheduler for `controller_count` PCI-discovered xHCI controllers.
    #[must_use]
    pub fn new(controller_count: usize) -> Self {
        let mut stages = Vec::with_capacity(controller_count);
        let mut port_lists = Vec::with_capacity(controller_count);
        for _ in 0..controller_count {
            stages.push(ControllerStage::Unstarted);
            port_lists.push(PortList::new());
        }
        Self { stages, port_lists }
    }

    /// Returns the number of tracked controllers.
    #[must_use]
    pub fn controller_count(&self) -> usize {
        self.stages.len()
    }

    /// Resets all tracked controllers back to `Unstarted` without reallocating internal storage.
    pub fn reset(&mut self) {
        self.stages.fill(ControllerStage::Unstarted);
        for list in &mut self.port_lists {
            list.clear();
        }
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
        self.step_with(now_ns, ops, true)
    }

    /// Advances controller and port reset/settle stages at timestamp `now_ns`.
    ///
    /// When `allow_address_port` is `false`, Phase 3 (`address_port`) is skipped so
    /// early pre-frame boot steps overlap BIOS handoff, HCRST reset, controller settle,
    /// and port resets with NVMe/SMP/UI bringup without any blocking USB control transfers.
    pub fn step_with(
        &mut self,
        now_ns: u64,
        ops: &mut impl XhciInitOps,
        allow_address_port: bool,
    ) -> StepOutcome {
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

        // 2. Advance port-level reset/settle stages and any in-flight async batches across
        // every ProbingPorts controller in parallel.
        let mut did_blocking_bind = false;
        for idx in 0..self.stages.len() {
            if !matches!(self.stages[idx], ControllerStage::ProbingPorts) {
                continue;
            }
            let has_active_batch = self.port_lists[idx].any_addressing();
            if !has_active_batch {
                ops.drain_events(idx);
            }
            self.port_lists[idx].for_each_mut(|entry| {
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
                    PortStage::Ready | PortStage::Addressing | PortStage::Done => {}
                }
            });
            if has_active_batch {
                match ops.step_port_batch(idx, now_ns, allow_address_port && !did_blocking_bind) {
                    PortBatchOutcome::Done => {
                        self.port_lists[idx].for_each_mut(|entry| {
                            if entry.stage == PortStage::Addressing {
                                entry.stage = PortStage::Done;
                            }
                        });
                        progressed = true;
                        did_blocking_bind = true;
                    }
                    PortBatchOutcome::BoundOne => {
                        progressed = true;
                        did_blocking_bind = true;
                    }
                    PortBatchOutcome::Progressed => {
                        progressed = true;
                    }
                    PortBatchOutcome::Waiting {
                        earliest_deadline_ns,
                    } => {
                        if let Some(t) = earliest_deadline_ns {
                            earliest_deadline = Some(earliest_deadline.map_or(t, |cur| cur.min(t)));
                        }
                    }
                }
            }
        }

        // 3. Start port addressing batches across every idle ProbingPorts controller (PCI order).
        // Non-blocking batches (`PortBatchStart::InProgress`) launch across all controllers on
        // the same tick so independent xHCI controllers enumerate concurrently while desktop
        // input, rendering, Ethernet DHCP, Wi-Fi, and background services run between ticks.
        // Synchronous batches (`PortBatchStart::Done`) and single-port fallbacks (`address_port`)
        // remain capped at one blocking bind per tick.
        //
        // If a sibling port on the same controller is already in `Settling` (guaranteed <= 10 ms
        // `PORT_SETTLE_NS`), wait briefly so slightly staggered USB2 root ports coalesce into one
        // parallel batch instead of serializing the earliest port ahead of its siblings. Ports
        // still in `Resetting` never block ready siblings (so USB3 and healthy ports beside a
        // stuck port address immediately).
        if allow_address_port {
            for idx in 0..self.stages.len() {
                if !matches!(self.stages[idx], ControllerStage::ProbingPorts)
                    || self.port_lists[idx].any_addressing()
                {
                    continue;
                }
                let mut live_ports = [0u8; INLINE_XHCI_PORTS];
                let mut live_len = 0usize;
                let mut live_extra: Vec<u8> = Vec::new();
                let mut settling_sibling = false;
                self.port_lists[idx].for_each_mut(|entry| match entry.stage {
                    PortStage::Ready => {
                        let port = entry.port;
                        // Re-verify live connection/enable with no pending connect-status change
                        // before allocating a device slot; leave CSC intact for runtime hotplug.
                        let sc = ops.read_portsc(idx, port);
                        if (sc & PORTSC_CCS) != 0
                            && (sc & PORTSC_PED) != 0
                            && (sc & PORTSC_CSC) == 0
                        {
                            if live_len < live_ports.len() {
                                live_ports[live_len] = port;
                                live_len += 1;
                            } else {
                                live_extra.push(port);
                            }
                        } else {
                            entry.stage = PortStage::Done;
                            progressed = true;
                        }
                    }
                    PortStage::Settling { .. } => {
                        settling_sibling = true;
                    }
                    PortStage::Resetting { .. } | PortStage::Addressing | PortStage::Done => {}
                });
                let total_live = live_len + live_extra.len();
                if total_live == 0 || settling_sibling {
                    continue;
                }
                let start = if live_extra.is_empty() {
                    ops.start_port_batch(idx, &live_ports[..live_len], now_ns)
                } else {
                    let mut all = Vec::with_capacity(total_live);
                    all.extend_from_slice(&live_ports[..live_len]);
                    all.extend_from_slice(&live_extra);
                    ops.start_port_batch(idx, &all, now_ns)
                };
                match start {
                    PortBatchStart::InProgress => {
                        self.port_lists[idx].for_each_mut(|entry| {
                            if entry.stage == PortStage::Ready {
                                entry.stage = PortStage::Addressing;
                            }
                        });
                        progressed = true;
                    }
                    PortBatchStart::Done => {
                        self.port_lists[idx].for_each_mut(|entry| {
                            if entry.stage == PortStage::Ready {
                                entry.stage = PortStage::Done;
                            }
                        });
                        progressed = true;
                        break;
                    }
                    PortBatchStart::Declined => {
                        if did_blocking_bind {
                            continue;
                        }
                        let first_port = live_ports[0];
                        let _ = self.port_lists[idx].find_map_mut(|entry| {
                            if entry.stage == PortStage::Ready && entry.port == first_port {
                                entry.stage = PortStage::Done;
                                Some(())
                            } else {
                                None
                            }
                        });
                        ops.address_port(idx, first_port);
                        progressed = true;
                        break;
                    }
                }
            }
        }

        // 4. Mark any controller whose ports are all Done as Ready.
        for idx in 0..self.stages.len() {
            let finished = matches!(self.stages[idx], ControllerStage::ProbingPorts)
                && self.port_lists[idx].all_done();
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
                    let ports = &mut self.port_lists[idx];
                    ports.clear();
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
                    self.stages[idx] = ControllerStage::ProbingPorts;
                    return (true, earliest);
                }
                ControllerStage::ProbingPorts
                | ControllerStage::Ready
                | ControllerStage::Failed => {
                    return (progressed, None);
                }
            }
        }
    }
}
