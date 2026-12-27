//! Recovery of an NVMe controller that stops answering or leaves the bus.
//!
//! The controller owns the transfer buffer of a command and both rings until one of these events: the
//! completion of that command or `CSTS.RDY = 0` after a disable. The driver never reuses this memory
//! earlier, also when the device left the bus.
//!
//! No call waits. The caller polls [`Recovery::step`] and passes the time.

#![forbid(unsafe_code)]

use alloc::string::String;
use core::fmt::Write as _;

pub const READY: u32 = 1;
pub const FATAL: u32 = 2;

const MS: u64 = 1_000_000;
// The controller gets this time to finish a command after an Abort. The caller already has its
// error. A slow drive needs no reset, and a reset can drop the write cache of other users.
const ABORT: u64 = 25_000 * MS;
const SETUP: u64 = 10_000 * MS;
const PROBE: u64 = 1_000 * MS;
const FIRST_RETRY: u64 = 5_000 * MS;
const LAST_RETRY: u64 = 60_000 * MS;
// The disk counts as failed after this number of lost commands without an answer in between.
const MAX_LOST: u8 = 3;

/// Command identifiers continue after a reset. An old completion never matches a new command.
#[derive(Debug, Default)]
pub struct CommandIds(u16);

impl CommandIds {
    #[expect(clippy::should_implement_trait)]
    pub fn next(&mut self) -> u16 {
        // The error log uses 0xFFFF for an entry without a command.
        self.0 = if self.0 >= 0xFFFE { 1 } else { self.0 + 1 };
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// The command with this identifier did not finish before its deadline.
    Timeout(u16),
    /// The status register shows an error, or a completion belongs to no command.
    Broken,
}

/// The state of the commands that their callers gave up. A stall with many commands is one fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lost {
    Pending,
    /// The completion of each one arrived. The controller no longer uses their memory.
    Finished,
    /// A queue shows a completion of another command.
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Setup {
    Pending,
    Done,
    Refused(&'static str),
}

/// The hardware access of the recovery. No function waits.
pub trait Controller {
    /// Reads `CSTS`. `None`: the device left the bus or lost its configuration.
    fn status(&mut self) -> Option<u32>;
    /// Sends an Abort. `false`: the admin queue accepts no command.
    fn abort(&mut self, cid: u16) -> bool;
    fn lost_command(&mut self) -> Lost;
    /// Clears `CC.EN`.
    fn disable(&mut self);
    /// Clears the bus master bit. The device can start no transfer after that.
    fn isolate(&mut self);
    /// Clears both queues and sets `CC.EN`. The recovery calls this only after `CSTS.RDY = 0`.
    fn enable(&mut self);
    /// Creates the I/O queue and compares the identity of the disk.
    fn setup(&mut self) -> Setup;
    /// Looks for the same device on the bus and restores its configuration.
    fn restore(&mut self) -> bool;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Health {
    Ready,
    Recovering,
    Failed,
    Removed,
}

impl Health {
    pub fn label(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Recovering => "recovering",
            Self::Failed => "failed",
            Self::Removed => "removed",
        }
    }
}

/// Lines for the kernel log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    AbortSent(u16),
    /// The lost command finished. No reset was necessary.
    Finished,
    ResetStarted,
    ResetDone,
    Failed(&'static str),
    Removed,
    Returned,
}

/// Tells the users of a disk what happened since they opened it. The value changes only while the
/// disk accepts no command.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Epoch {
    resets: u32,
    returns: u32,
}

/// One user of a disk that keeps state between its requests, for example a mounted filesystem.
#[derive(Clone, Copy, Debug)]
pub struct Client {
    opened: Epoch,
    unflushed: Option<Epoch>,
}

impl Client {
    pub fn new(now: Epoch) -> Self {
        Self {
            opened: now,
            unflushed: None,
        }
    }

    /// A removed disk can come back with other contents. A reset can drop the write cache. An old
    /// mount must stop in both cases, because its view of the disk may be wrong.
    pub fn check(&self, now: Epoch) -> Result<(), &'static str> {
        if self.opened.returns != now.returns {
            return Err("the disk was removed");
        }
        if self.unflushed.is_some_and(|written| written != now) {
            return Err("a reset came between a write and its flush");
        }
        Ok(())
    }

    pub fn wrote(&mut self, now: Epoch) {
        self.unflushed.get_or_insert(now);
    }

    pub fn flushed(&mut self) {
        self.unflushed = None;
    }

    pub fn needs_flush(&self) -> bool {
        self.unflushed.is_some()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Ready,
    Aborting { until: u64 },
    Disabling { until: u64 },
    Enabling { until: u64 },
    SettingUp { until: u64 },
    Failed { retry: u64 },
    Removed { probe: u64 },
}

#[derive(Debug)]
pub struct Recovery {
    state: State,
    // `CAP.TO`: the time limit of the controller for a change of `CSTS.RDY`.
    ready_limit: u64,
    lost: u8,
    retry: u64,
    reason: &'static str,
    returned: bool,
    epoch: Epoch,
}

impl Default for Recovery {
    fn default() -> Self {
        Self::new(10_000)
    }
}

impl Recovery {
    pub fn new(ready_limit_ms: u64) -> Self {
        Self {
            state: State::Ready,
            ready_limit: ready_limit_ms.max(1_000) * MS,
            lost: 0,
            retry: FIRST_RETRY,
            reason: "",
            returned: false,
            epoch: Epoch::default(),
        }
    }

    pub fn health(&self) -> Health {
        match self.state {
            State::Ready => Health::Ready,
            State::Failed { .. } => Health::Failed,
            State::Removed { .. } => Health::Removed,
            // A retry of a failed disk reports the old state until it succeeds.
            _ if !self.reason.is_empty() => Health::Failed,
            _ if self.returned => Health::Removed,
            _ => Health::Recovering,
        }
    }

    /// The state waits for a time in the future, not for the controller.
    pub fn is_waiting(&self) -> bool {
        matches!(self.state, State::Failed { .. } | State::Removed { .. })
    }

    pub fn is_ready(&self) -> bool {
        self.state == State::Ready
    }

    /// The controller can still answer commands from before the fault.
    pub fn keeps_commands(&self) -> bool {
        matches!(self.state, State::Ready | State::Aborting { .. })
    }

    pub fn epoch(&self) -> Epoch {
        self.epoch
    }

    /// A command finished. The disk answers again.
    pub fn answered(&mut self) {
        self.lost = 0;
    }

    /// Starts the recovery. The caller has already given up the command.
    pub fn fault(&mut self, now: u64, fault: Fault, c: &mut impl Controller) -> Option<Event> {
        if !self.is_ready() {
            return None;
        }
        let Some(status) = c.status() else {
            return Some(self.remove(now));
        };
        self.lost = self.lost.saturating_add(1);
        if self.lost > MAX_LOST {
            return self.fail(now, "the disk lost several commands in a row", c);
        }
        if status & (READY | FATAL) == READY
            && let Fault::Timeout(cid) = fault
            && c.abort(cid)
        {
            self.state = State::Aborting { until: now + ABORT };
            return Some(Event::AbortSent(cid));
        }
        self.reset(now, c);
        Some(Event::ResetStarted)
    }

    /// Advances the recovery. An event tells the caller about a change.
    pub fn step(&mut self, now: u64, c: &mut impl Controller) -> Option<Event> {
        match self.state {
            State::Ready => return None,
            State::Removed { probe } if now >= probe => {
                if !c.restore() {
                    self.state = State::Removed { probe: now + PROBE };
                    return None;
                }
                self.returned = true;
                // Old users of the disk stop before the first command can reach it.
                self.epoch.returns = self.epoch.returns.wrapping_add(1);
                self.reset(now, c);
                return Some(Event::Returned);
            }
            State::Failed { retry } if now >= retry => {
                self.reset(now, c);
                return None;
            }
            State::Removed { .. } | State::Failed { .. } => return None,
            _ => {}
        }
        // Read the state of the lost command before the register. A device that finished it and
        // then left the bus needs no abort.
        let Some(status) = c.status() else {
            return Some(self.remove(now));
        };
        match self.state {
            State::Aborting { until } => match c.lost_command() {
                Lost::Finished if status & (READY | FATAL) == READY => {
                    self.state = State::Ready;
                    return Some(Event::Finished);
                }
                Lost::Pending if status & (READY | FATAL) == READY && now < until => {}
                _ => {
                    self.reset(now, c);
                    return Some(Event::ResetStarted);
                }
            },
            State::Disabling { until } => {
                if status & READY == 0 {
                    self.epoch.resets = self.epoch.resets.wrapping_add(1);
                    c.enable();
                    self.state = State::Enabling {
                        until: now + self.ready_limit,
                    };
                } else if now >= until {
                    return self.fail(now, "the controller does not stop", c);
                }
            }
            State::Enabling { until } => {
                if status & FATAL != 0 {
                    return self.fail(
                        now,
                        "the controller reports a fatal error after the reset",
                        c,
                    );
                } else if status & READY != 0 {
                    self.state = State::SettingUp { until: now + SETUP };
                } else if now >= until {
                    return self.fail(now, "the controller does not start", c);
                }
            }
            State::SettingUp { until } => match c.setup() {
                _ if status & (READY | FATAL) != READY => {
                    return self.fail(now, "the controller stopped during the setup", c);
                }
                Setup::Done => {
                    self.returned = false;
                    self.state = State::Ready;
                    self.retry = FIRST_RETRY;
                    self.reason = "";
                    return Some(Event::ResetDone);
                }
                Setup::Refused(reason) => return self.fail(now, reason, c),
                Setup::Pending if now >= until => {
                    return self.fail(now, "the controller does not answer the setup", c);
                }
                Setup::Pending => {}
            },
            State::Ready | State::Failed { .. } | State::Removed { .. } => {}
        }
        None
    }

    /// Formats live NVMe recovery state as compact JSON directly into `out` without allocating
    /// when `out` has sufficient capacity.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        let _ = write!(
            out,
            "{{\"health\":\"{}\",\"ready\":{},\"waiting\":{},\"keeps_commands\":{},\"lost\":{},\"resets\":{},\"returns\":{},\"reason\":\"{}\"}}",
            self.health().label(),
            self.is_ready(),
            self.is_waiting(),
            self.keeps_commands(),
            self.lost,
            self.epoch.resets,
            self.epoch.returns,
            self.reason,
        );
    }

    fn reset(&mut self, now: u64, c: &mut impl Controller) {
        c.disable();
        self.state = State::Disabling {
            until: now + self.ready_limit,
        };
    }

    fn remove(&mut self, now: u64) -> Event {
        self.state = State::Removed { probe: now + PROBE };
        self.reason = "";
        self.lost = 0;
        self.retry = FIRST_RETRY;
        Event::Removed
    }

    fn fail(&mut self, now: u64, reason: &'static str, c: &mut impl Controller) -> Option<Event> {
        c.isolate();
        self.state = State::Failed {
            retry: now + self.retry,
        };
        self.retry = (self.retry * 2).min(LAST_RETRY);
        // A later try with the same result adds no second line to the log.
        (core::mem::replace(&mut self.reason, reason) != reason).then_some(Event::Failed(reason))
    }
}

/// Per-controller boot bringup state for overlapped multi-NVMe initialization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BootPollState {
    Disabling { deadline: u64 },
    Enabling { deadline: u64 },
    Ready,
    DisableTimeout,
    ReadyTimeout,
    Fatal(u32),
    EnableAllocFailed,
}

impl BootPollState {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Disabling { .. } => "disabling",
            Self::Enabling { .. } => "enabling",
            Self::Ready => "ready",
            Self::DisableTimeout => "disable_timeout",
            Self::ReadyTimeout => "ready_timeout",
            Self::Fatal(_) => "fatal",
            Self::EnableAllocFailed => "enable_alloc_failed",
        }
    }

    /// Formats this controller's boot bringup state as JSON directly into `out`.
    pub fn write_status_json_into(self, controller_id: usize, out: &mut String) {
        out.clear();
        let _ = write!(
            out,
            "{{\"id\":{controller_id},\"state\":\"{}\"}}",
            self.label()
        );
    }
}

/// Polls all NVMe controllers concurrently during shutdown without heap allocation (safe from
/// fault/panic handlers): sends `CC.SHN = 0b01` to every enabled, present controller, waits up to
/// `timeout_ns` until all enabled, present controllers reach `CSTS.SHST == 0b10`, and disables bus
/// mastering on every controller.
pub fn shutdown_controllers_concurrent<T>(
    ctrls: &[T],
    mut read_cc: impl FnMut(&T) -> u32,
    mut write_cc: impl FnMut(&T, u32),
    mut read_csts: impl FnMut(&T) -> u32,
    mut disable_bus_master: impl FnMut(&T),
    mut now_ns: impl FnMut() -> u64,
    timeout_ns: u64,
) {
    let mut pending_mask: u64 = 0;
    let mut any_notified = false;
    for (idx, c) in ctrls.iter().enumerate() {
        let cc = read_cc(c);
        // A removed disk reads as all ones.
        if (cc & 1) != 0 && cc != u32::MAX {
            write_cc(c, (cc & !(3 << 14)) | (1 << 14));
            any_notified = true;
            if idx < 64 {
                pending_mask |= 1u64 << idx;
            }
        }
    }
    if any_notified {
        let dl = now_ns().saturating_add(timeout_ns);
        if ctrls.len() <= 64 {
            while pending_mask != 0 && now_ns() < dl {
                let mut mask = pending_mask;
                while mask != 0 {
                    let idx = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let csts = read_csts(&ctrls[idx]);
                    if csts == u32::MAX || ((csts >> 2) & 3) == 2 {
                        pending_mask &= !(1u64 << idx);
                    }
                }
                if pending_mask != 0 {
                    core::hint::spin_loop();
                }
            }
        } else {
            while now_ns() < dl {
                let mut remaining = false;
                for c in ctrls {
                    let cc = read_cc(c);
                    if (cc & 1) == 0 || cc == u32::MAX {
                        continue;
                    }
                    let csts = read_csts(c);
                    if csts != u32::MAX && ((csts >> 2) & 3) != 2 {
                        remaining = true;
                        break;
                    }
                }
                if !remaining {
                    break;
                }
                core::hint::spin_loop();
            }
        }
    }
    for c in ctrls {
        disable_bus_master(c);
    }
}

/// Advances all NVMe controllers concurrently from `Disabling` (`CC.EN = 0`) through
/// `on_disabled` (`CC.EN = 1`) to `Ready` (`CSTS.RDY = 1`) with `10..=250 us` exponential
/// backoff. A slow or failing controller never delays another controller's `Disabling ->
/// Enabling -> Ready` transition. `wait` gets the states and a time in us. It ends the polling with `false`, and a
/// later call goes on from the same states.
pub fn poll_boot_controllers<T>(
    items: &mut [(T, BootPollState)],
    mut read_csts: impl FnMut(&T) -> u32,
    mut on_disabled: impl FnMut(&mut T) -> Option<u64>,
    mut now_ns: impl FnMut() -> u64,
    mut wait: impl FnMut(&mut [(T, BootPollState)], u64) -> bool,
) {
    let mut backoff_us = 10u64;
    loop {
        let mut remaining = false;
        let now = now_ns();
        for (item, state) in items.iter_mut() {
            match *state {
                BootPollState::Disabling { deadline } => {
                    let csts = read_csts(item);
                    if csts == u32::MAX {
                        *state = BootPollState::Fatal(csts);
                    } else if (csts & READY) == 0 {
                        *state = match on_disabled(item) {
                            Some(enable_deadline) => {
                                backoff_us = 10;
                                remaining = true;
                                BootPollState::Enabling {
                                    deadline: enable_deadline,
                                }
                            }
                            None => BootPollState::EnableAllocFailed,
                        };
                    } else if now >= deadline {
                        *state = BootPollState::DisableTimeout;
                    } else {
                        remaining = true;
                    }
                }
                BootPollState::Enabling { deadline } => {
                    let csts = read_csts(item);
                    if (csts & FATAL) != 0 || csts == u32::MAX {
                        *state = BootPollState::Fatal(csts);
                    } else if (csts & READY) != 0 {
                        *state = BootPollState::Ready;
                    } else if now >= deadline {
                        *state = BootPollState::ReadyTimeout;
                    } else {
                        remaining = true;
                    }
                }
                BootPollState::Ready
                | BootPollState::DisableTimeout
                | BootPollState::ReadyTimeout
                | BootPollState::Fatal(_)
                | BootPollState::EnableAllocFailed => {}
            }
        }
        if !remaining {
            break;
        }
        if !wait(items, backoff_us) {
            break;
        }
        backoff_us = (backoff_us * 2).min(250);
    }
}

#[cfg(test)]
mod boot_wait_tests {
    use super::*;
    use alloc::vec::Vec;
    use core::cell::Cell;

    #[test]
    fn dual_nvme_slow_and_failed_ctrl0_never_blocks_ctrl1_ready() {
        // Case 1: Controller 0 is stuck in Disabling (times out at 1 ms) while controller 1
        // disables at 30 us, immediately transitions to Enabling (not blocked by ctrl 0),
        // and reaches Ready at 70 us.
        let clock = Cell::new(0u64);
        let mut sleeps = Vec::new();
        let ctrl1_enabled_at = Cell::new(None);
        let mut items = [
            (
                0usize,
                BootPollState::Disabling {
                    deadline: 1_000_000,
                },
            ),
            (
                1usize,
                BootPollState::Disabling {
                    deadline: 1_000_000,
                },
            ),
        ];
        poll_boot_controllers(
            &mut items,
            |&id| {
                if id == 0 {
                    READY // stuck enabled -> DisableTimeout
                } else if let Some(en_t) = ctrl1_enabled_at.get() {
                    if clock.get() >= en_t + 40_000 {
                        READY
                    } else {
                        0
                    }
                } else if clock.get() >= 30_000 {
                    0
                } else {
                    READY
                }
            },
            |id| {
                assert_eq!(*id, 1);
                let now = clock.get();
                ctrl1_enabled_at.set(Some(now));
                Some(now + 1_000_000)
            },
            || clock.get(),
            |_, us| {
                sleeps.push(us);
                clock.set(clock.get() + us * 1_000);
                true
            },
        );
        assert_eq!(items[0].1, BootPollState::DisableTimeout);
        assert_eq!(items[1].1, BootPollState::Ready);
        assert!(ctrl1_enabled_at.get().unwrap() < 100_000);
        // Backoff resets to 10 us when ctrl1 transitions Disabling -> Enabling at t=30 us.
        assert_eq!(&sleeps[..7], &[10, 20, 10, 20, 40, 80, 160]);
        assert!(sleeps.iter().all(|&s| s <= 250));

        // Case 2: Controller 0 hits FATAL during enable while controller 1 becomes Ready.
        let clock = Cell::new(0u64);
        let mut items = [
            (
                0usize,
                BootPollState::Disabling {
                    deadline: 2_000_000,
                },
            ),
            (
                1usize,
                BootPollState::Disabling {
                    deadline: 2_000_000,
                },
            ),
        ];
        let enabled = [Cell::new(false), Cell::new(false)];
        poll_boot_controllers(
            &mut items,
            |&id| {
                if !enabled[id].get() {
                    0
                } else if id == 0 {
                    if clock.get() >= 30_000 { FATAL } else { 0 }
                } else if clock.get() >= 70_000 {
                    READY
                } else {
                    0
                }
            },
            |id| {
                enabled[*id].set(true);
                Some(clock.get() + 2_000_000)
            },
            || clock.get(),
            |_, us| {
                clock.set(clock.get() + us * 1_000);
                true
            },
        );
        assert_eq!(items[0].1, BootPollState::Fatal(FATAL));
        assert_eq!(items[1].1, BootPollState::Ready);

        // Case 3: Both succeed overlapped (ctrl 0 slow 400 us disable + 400 us enable;
        // ctrl 1 fast 10 us disable + 10 us enable) -> finishes in ~800 us, not 1600+ us.
        let clock = Cell::new(0u64);
        let mut items = [
            (
                0usize,
                BootPollState::Disabling {
                    deadline: 5_000_000,
                },
            ),
            (
                1usize,
                BootPollState::Disabling {
                    deadline: 5_000_000,
                },
            ),
        ];
        let en_t = [Cell::new(None), Cell::new(None)];
        poll_boot_controllers(
            &mut items,
            |&id| {
                let d = if id == 0 { 400_000 } else { 10_000 };
                if let Some(t) = en_t[id].get() {
                    if clock.get() >= t + d { READY } else { 0 }
                } else if clock.get() >= d {
                    0
                } else {
                    READY
                }
            },
            |id| {
                let now = clock.get();
                en_t[*id].set(Some(now));
                Some(now + 5_000_000)
            },
            || clock.get(),
            |_, us| {
                clock.set(clock.get() + us * 1_000);
                true
            },
        );
        assert_eq!(items[0].1, BootPollState::Ready);
        assert_eq!(items[1].1, BootPollState::Ready);
        assert!(en_t[1].get().unwrap() < en_t[0].get().unwrap());
    }

    #[test]
    fn shutdown_handles_removed_stuck_and_completing_controllers_without_alloc() {
        // ctrl 0: removed (0xFFFF_FFFF) -> never notified, never waited on
        // ctrl 1: enabled, completes SHST=0b10 immediately after SHN write
        // ctrl 2: enabled, stuck at SHST=0b01 until bounded timeout
        let cc = [Cell::new(u32::MAX), Cell::new(1u32), Cell::new(1u32)];
        let csts = [
            Cell::new(u32::MAX),
            Cell::new(READY),
            Cell::new(READY | (1 << 2)),
        ];
        let mut notified = [false; 3];
        let mut bm_disabled = [false; 3];
        let ticks = Cell::new(0u64);

        shutdown_controllers_concurrent(
            &[0usize, 1, 2],
            |&i| cc[i].get(),
            |&i, val| {
                cc[i].set(val);
                notified[i] = true;
                if i == 1 {
                    csts[1].set(READY | (2 << 2)); // SHST == 0b10 complete
                }
            },
            |&i| csts[i].get(),
            |&i| bm_disabled[i] = true,
            || {
                let t = ticks.get();
                ticks.set(t + 50_000_000);
                t
            },
            250_000_000,
        );
        assert_eq!(notified, [false, true, true]);
        assert_eq!(bm_disabled, [true, true, true]);
        assert_eq!((cc[1].get() >> 14) & 3, 1);
        assert_eq!((cc[2].get() >> 14) & 3, 1);
        assert!(ticks.get() >= 250_000_000);

        // Removed controller + completing controller exits immediately without waiting for timeout.
        let cc2 = [Cell::new(u32::MAX), Cell::new(1u32)];
        let csts2 = [Cell::new(u32::MAX), Cell::new(READY)];
        let mut bm2 = [false; 2];
        let polls2 = Cell::new(0u64);
        shutdown_controllers_concurrent(
            &[0usize, 1],
            |&i| cc2[i].get(),
            |&i, val| {
                cc2[i].set(val);
                if i == 1 {
                    csts2[1].set(READY | (2 << 2));
                }
            },
            |&i| csts2[i].get(),
            |&i| bm2[i] = true,
            || {
                let p = polls2.get();
                polls2.set(p + 1);
                p
            },
            250_000_000,
        );
        assert_eq!(bm2, [true, true]);
        assert!(
            polls2.get() <= 3,
            "expected immediate exit, got {} polls",
            polls2.get()
        );
    }
}

#[cfg(test)]
mod late_disk_tests {
    use super::*;
    use core::cell::Cell;

    /// The first disk works after 2 ms and the second one after 35 ms.
    #[test]
    fn the_start_goes_on_with_the_first_disk_and_gets_the_second_one_later() {
        let clock = Cell::new(0u64);
        let started = [Cell::new(false), Cell::new(false)];
        let mut disks = [0usize, 1].map(|id| {
            (
                id,
                BootPollState::Disabling {
                    deadline: 1_000_000_000,
                },
            )
        });
        let poll =
            |disks: &mut [_], wait: &mut dyn FnMut(&mut [(usize, BootPollState)], u64) -> bool| {
                poll_boot_controllers(
                    disks,
                    |&id| {
                        if started[id].get() && clock.get() >= [2_000_000, 35_000_000][id] {
                            READY
                        } else {
                            0
                        }
                    },
                    |id| {
                        assert!(!started[*id].replace(true), "a disk starts once");
                        Some(1_000_000_000)
                    },
                    || clock.get(),
                    wait,
                )
            };
        poll(&mut disks, &mut |disks, us| {
            clock.set(clock.get() + us * 1_000);
            disks[0].1 != BootPollState::Ready
        });
        assert!(
            clock.get() < 3_000_000,
            "the start waited {} us",
            clock.get() / 1_000
        );
        assert!(matches!(disks[1].1, BootPollState::Enabling { .. }));

        // The desktop looks once in each pass.
        let mut passes = 0;
        while disks[1].1 != BootPollState::Ready {
            poll(&mut disks, &mut |_, _| false);
            clock.set(clock.get() + 1_000_000);
            passes += 1;
        }
        assert!((30..40).contains(&passes), "{passes} passes");
        assert_eq!(disks[0].1, BootPollState::Ready);
    }
}
