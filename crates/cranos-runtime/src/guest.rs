//! Execution limits for the shared guest arena. Only an installed application
//! can renew its budget. A compiler with a window remains a finite job.
use crate::surface::Binding;
use alloc::string::String;

#[derive(Clone, Copy)]
pub enum Window {
    Job(Binding),
    Application(
        Binding,
        Option<crate::render::Backend>,
        Option<crate::block_volume::Id>,
    ),
}

impl Window {
    pub fn binding(self) -> Binding {
        match self {
            Self::Job(id) | Self::Application(id, ..) => id,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limit {
    Cycles(u64),
    Exits(u32),
}

/// The allowance that ended a guest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exhausted {
    pub limit: Limit,
    pub had_output: bool,
}

impl Exhausted {
    /// Formats the exhaustion message into caller-provided `out` with zero heap
    /// allocations once `out` has capacity.
    pub fn write_reason(self, label: Option<&str>, cycles_per_second: u64, out: &mut String) {
        out.clear();
        let extra = label.map_or(0, str::len);
        out.reserve(extra + 80);
        match label {
            None => out.push_str("builder used its budget of "),
            Some(name) if self.had_output => {
                out.push_str("Linux container '");
                out.push_str(name);
                out.push_str("' used its budget of ");
            }
            Some(name) => {
                out.push_str("Linux container '");
                out.push_str(name);
                out.push_str("' used its startup budget of ");
            }
        }
        match self.limit {
            Limit::Cycles(n) => {
                push_u64_dec(out, n / cycles_per_second.max(1));
                out.push_str(" s");
            }
            Limit::Exits(n) => {
                push_u64_dec(out, u64::from(n));
                out.push_str(" exits");
            }
        }
        if label.is_some() {
            out.push_str(if self.had_output {
                " without an idle poll"
            } else {
                " without a frame"
            });
        }
    }

    /// The desktop shows the first 115 characters of this line after it closes
    /// the window. The longest label still leaves room for the limit.
    pub fn reason(self, label: Option<&str>, cycles_per_second: u64) -> String {
        let mut out = String::new();
        self.write_reason(label, cycles_per_second, &mut out);
        out
    }
}

fn push_u64_dec(out: &mut String, mut val: u64) {
    let mut digits = [0u8; 20];
    let mut len = 0usize;
    if val == 0 {
        out.push('0');
        return;
    }
    while val > 0 {
        digits[len] = b'0' + (val % 10) as u8;
        val /= 10;
        len += 1;
    }
    for i in (0..len).rev() {
        out.push(digits[i] as char);
    }
}

pub struct Budget {
    window: Option<Window>,
    had_output: bool,
    cycles: u64,
    exits: u32,
    remaining_cycles: u64,
    remaining_exits: u32,
}

impl Budget {
    pub fn new(window: Option<Window>, cycles: u64, exits: u32) -> Self {
        Self {
            window,
            had_output: false,
            cycles,
            exits,
            remaining_cycles: cycles,
            remaining_exits: exits,
        }
    }

    /// Elapsed time counts cycles since the last scheduler checkpoint.
    #[inline]
    pub fn can_enter(&self, elapsed: u64) -> bool {
        self.remaining_exits > 0 && elapsed < self.remaining_cycles
    }

    /// Names the limit after `can_enter` refused the guest.
    pub fn exhausted(&self, elapsed: u64) -> Option<Exhausted> {
        let limit = if self.remaining_exits == 0 {
            Limit::Exits(self.exits)
        } else if elapsed >= self.remaining_cycles {
            Limit::Cycles(self.cycles)
        } else {
            return None;
        };
        Some(Exhausted {
            limit,
            had_output: self.had_output,
        })
    }

    #[inline]
    pub fn exited(&mut self) {
        self.remaining_exits = self.remaining_exits.saturating_sub(1);
    }

    /// A normal scheduling tick always consumes the current allowance.
    /// An idle yield (or completed hardware NVENC frame) from a live desktop
    /// or VR application once it has produced output starts a new allowance.
    /// A hung guest cannot accumulate unused cycles.
    pub fn suspend(&mut self, elapsed: u64, idle: bool, has_output: bool) {
        self.had_output |= has_output;
        if matches!(self.window, Some(Window::Application(..)))
            && idle
            && has_output
            && self.can_enter(elapsed)
        {
            self.remaining_cycles = self.cycles;
            self.remaining_exits = self.exits;
        } else {
            self.remaining_cycles = self.remaining_cycles.saturating_sub(elapsed);
        }
    }

    /// Renews the cooperative budget of a healthy on-demand GPU-service micro-VM after a clean
    /// slice yield once its `OP_HELLO` handshake has succeeded.
    pub fn renew_service(&mut self, elapsed: u64) {
        if self.can_enter(elapsed) {
            self.remaining_cycles = self.cycles;
            self.remaining_exits = self.exits;
        } else {
            self.remaining_cycles = self.remaining_cycles.saturating_sub(elapsed);
        }
    }
}

/// Scheduling state of one application or build guest slot during a desktop poll pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotState {
    /// No guest is active in this slot, or the guest is idle-sleeping.
    Idle,
    /// Guest is runnable with no completed GPU/NVENC reply waiting.
    Runnable,
    /// Guest is runnable and has a completed GPU/NVENC reply waiting to be consumed.
    GpuReplyReady,
}

/// Which cooperative guest executes on the current desktop poll pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    GpuService,
    Guest(usize),
}

/// Cooperative turn selector for the on-demand GPU-service micro-VM and app/build guests.
///
/// Prioritizes low-latency RPC handoff (`app -> gpu-service -> waiting app`) while bounding
/// consecutive reply preemptions so runnable non-GPU guests cannot starve.
#[derive(Clone, Copy, Debug)]
pub struct TurnPicker {
    next_guest: usize,
    last_gpu_service: bool,
    reply_streak: u8,
}

const MAX_REPLY_STREAK: u8 = 3;

impl TurnPicker {
    pub const fn new() -> Self {
        Self {
            next_guest: 0,
            last_gpu_service: false,
            reply_streak: 0,
        }
    }

    pub fn pick(
        &mut self,
        gpu_busy: bool,
        service_needs_poll: bool,
        service_has_urgent_tx: bool,
        slots: &[SlotState],
    ) -> Option<Turn> {
        let count = slots.len();
        if gpu_busy && service_has_urgent_tx && !self.last_gpu_service {
            self.last_gpu_service = true;
            return Some(Turn::GpuService);
        }

        if count > 0 {
            let start = self.next_guest % count;
            let mut first_reply: Option<usize> = None;
            let mut first_runnable: Option<usize> = None;
            for offset in 0..count {
                let idx = (start + offset) % count;
                match slots[idx] {
                    SlotState::GpuReplyReady if first_reply.is_none() => first_reply = Some(idx),
                    SlotState::Runnable if first_runnable.is_none() => first_runnable = Some(idx),
                    SlotState::Idle | SlotState::GpuReplyReady | SlotState::Runnable => {}
                }
            }
            let has_plain_runnable = first_runnable.is_some();
            let allow_reply_priority = !has_plain_runnable || self.reply_streak < MAX_REPLY_STREAK;
            if allow_reply_priority && let Some(idx) = first_reply {
                self.next_guest = (idx + 1) % count;
                self.last_gpu_service = false;
                self.reply_streak = if has_plain_runnable {
                    self.reply_streak.saturating_add(1)
                } else {
                    0
                };
                return Some(Turn::Guest(idx));
            }
            if !allow_reply_priority && let Some(idx) = first_runnable {
                self.next_guest = (idx + 1) % count;
                self.last_gpu_service = false;
                self.reply_streak = 0;
                return Some(Turn::Guest(idx));
            }
            if gpu_busy && service_needs_poll && !self.last_gpu_service {
                self.last_gpu_service = true;
                return Some(Turn::GpuService);
            }
            if let Some(idx) = first_runnable.or(first_reply) {
                self.next_guest = (idx + 1) % count;
                self.last_gpu_service = false;
                self.reply_streak = 0;
                return Some(Turn::Guest(idx));
            }
        } else if gpu_busy && service_needs_poll && !self.last_gpu_service {
            self.last_gpu_service = true;
            return Some(Turn::GpuService);
        }

        if gpu_busy {
            self.last_gpu_service = true;
            return Some(Turn::GpuService);
        }
        None
    }
}

impl Default for TurnPicker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[path = "tests/guest_tests.rs"]
mod tests;
