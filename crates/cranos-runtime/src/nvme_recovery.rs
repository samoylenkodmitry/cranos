//! Recovery of an NVMe controller that stops answering or leaves the bus.
//!
//! A queue has one command in flight. The controller owns the transfer buffer and both rings until
//! one of these events: the completion of that command, `CSTS.RDY = 0` after a disable, or a config
//! space without the device. The driver never reuses this memory earlier.
//!
//! No call waits. The caller polls [`Recovery::step`] and passes the time.

pub const READY: u32 = 1;
pub const FATAL: u32 = 2;

const MS: u64 = 1_000_000;
/// The controller gets this time to finish a command after an Abort. The caller already has its
/// error. A slow drive needs no reset, and a reset can drop the write cache of other users.
const ABORT: u64 = 25_000 * MS;
const SETUP: u64 = 10_000 * MS;
const PROBE: u64 = 1_000 * MS;
const FIRST_RETRY: u64 = 5_000 * MS;
const LAST_RETRY: u64 = 60_000 * MS;
/// The disk counts as failed after this number of lost commands without an answer in between.
const MAX_LOST: u8 = 3;

/// Command identifiers continue after a reset. An old completion never matches a new command.
#[derive(Debug, Default)]
pub struct CommandIds(u16);

impl CommandIds {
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

/// The state of the command that a caller gave up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lost {
    Pending,
    /// Its completion arrived. The controller no longer uses its memory.
    Finished,
    /// The queue shows a completion of another command.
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
        Self { opened: now, unflushed: None }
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
    /// `CAP.TO`: the time limit of the controller for a change of `CSTS.RDY`.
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
                    self.state = State::Enabling { until: now + self.ready_limit };
                } else if now >= until {
                    return self.fail(now, "the controller does not stop", c);
                }
            }
            State::Enabling { until } => {
                if status & FATAL != 0 {
                    return self.fail(now, "the controller reports a fatal error after the reset", c);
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

    fn reset(&mut self, now: u64, c: &mut impl Controller) {
        c.disable();
        self.state = State::Disabling { until: now + self.ready_limit };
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
        self.state = State::Failed { retry: now + self.retry };
        self.retry = (self.retry * 2).min(LAST_RETRY);
        // A later try with the same result adds no second line to the log.
        (core::mem::replace(&mut self.reason, reason) != reason).then_some(Event::Failed(reason))
    }
}
