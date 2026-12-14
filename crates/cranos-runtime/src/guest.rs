//! Execution limits for the shared guest arena. Only an installed application
//! can renew its budget. A compiler with a window remains a finite job.
use crate::surface::Binding;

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

/// Venus rings carry work between two VMs without an MMIO exit. A spinning
/// peer must give the other VM a turn at the fence polling cadence. Explicit
/// handoffs and HLT still yield earlier. Independent jobs keep a 4 ms slice.
pub fn slice_cycles(tsc_hz: u64, gpu_peer: bool) -> u64 {
    (tsc_hz / if gpu_peer { 1000 } else { 250 }).max(1)
}

pub struct Budget {
    window: Option<Window>,
    cycles: u64,
    exits: u32,
    remaining_cycles: u64,
    remaining_exits: u32,
}

impl Budget {
    pub fn new(window: Option<Window>, cycles: u64, exits: u32) -> Self {
        Self {
            window,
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

    #[inline]
    pub fn exited(&mut self) {
        self.remaining_exits = self.remaining_exits.saturating_sub(1);
    }

    /// A normal scheduling tick always consumes the current allowance.
    /// An idle yield (or completed hardware NVENC frame) from a live desktop
    /// or VR application once it has produced output starts a new allowance.
    /// A hung guest cannot accumulate unused cycles.
    pub fn suspend(&mut self, elapsed: u64, idle: bool, has_output: bool) {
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

/// One desktop pass may hand work between GPU peers. Keep one millisecond
/// for the final cooperative slice and bound the number of very short exits.
/// A non-GPU job gets its normal, independent pass.
#[derive(Default)]
pub struct DesktopPass {
    previous: Option<Turn>,
    turns: u8,
}

impl DesktopPass {
    pub fn admit(&mut self, turn: Turn, gpu_peer: bool, elapsed_ns: u64) -> bool {
        if self.turns != 0
            && (!gpu_peer || self.previous == Some(turn) || self.turns >= 16 || elapsed_ns >= 3_000_000)
        {
            return false;
        }
        self.previous = Some(turn);
        self.turns += 1;
        true
    }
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
            let has_plain_runnable = slots.iter().any(|&s| s == SlotState::Runnable);
            let allow_reply_priority = !has_plain_runnable || self.reply_streak < MAX_REPLY_STREAK;
            if allow_reply_priority
                && let Some(idx) = self.find_from(slots, |s| s == SlotState::GpuReplyReady)
            {
                self.next_guest = (idx + 1) % count;
                self.last_gpu_service = false;
                self.reply_streak = if has_plain_runnable {
                    self.reply_streak.saturating_add(1)
                } else {
                    0
                };
                return Some(Turn::Guest(idx));
            }
            if !allow_reply_priority
                && let Some(idx) = self.find_from(slots, |s| s == SlotState::Runnable)
            {
                self.next_guest = (idx + 1) % count;
                self.last_gpu_service = false;
                self.reply_streak = 0;
                return Some(Turn::Guest(idx));
            }
        }

        if gpu_busy && service_needs_poll && !self.last_gpu_service {
            self.last_gpu_service = true;
            return Some(Turn::GpuService);
        }

        if count > 0
            && let Some(idx) = self.find_from(slots, |s| s != SlotState::Idle)
        {
            self.next_guest = (idx + 1) % count;
            self.last_gpu_service = false;
            self.reply_streak = 0;
            return Some(Turn::Guest(idx));
        }

        if gpu_busy {
            self.last_gpu_service = true;
            return Some(Turn::GpuService);
        }
        None
    }

    fn find_from(
        &self,
        slots: &[SlotState],
        mut pred: impl FnMut(SlotState) -> bool,
    ) -> Option<usize> {
        let count = slots.len();
        if count == 0 {
            return None;
        }
        let start = self.next_guest % count;
        for offset in 0..count {
            let idx = (start + offset) % count;
            if pred(slots[idx]) {
                return Some(idx);
            }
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
mod tests {
    use super::*;

    const ID: Binding = Binding {
        instance: 7,
        surface: 2,
    };

    #[test]
    fn a_busy_gpu_peer_yields_within_one_fence_interval() {
        let hz = 3_600_000_000;
        let slice = slice_cycles(hz, true);
        assert_eq!(slice * 1_000_000_000 / hz, crate::venus_bridge::FENCE_POLL_INTERVAL_NS);
        assert_eq!(slice_cycles(hz, false), 14_400_000);
        assert_eq!(slice_cycles(0, true), 1);

        // More checkpoints must not grant extra cycles or exits.
        let mut b = Budget::new(None, slice * 2, 3);
        b.exited();
        b.suspend(slice, false, false);
        assert!(b.can_enter(slice - 1));
        assert!(!b.can_enter(slice));
        b.exited();
        b.exited();
        assert!(!b.can_enter(0));
    }

    #[test]
    fn gpu_handoffs_end_before_an_independent_job_or_repeat() {
        let mut pass = DesktopPass::default();
        assert!(pass.admit(Turn::Guest(0), true, 0));
        assert!(pass.admit(Turn::GpuService, true, 50_000));
        assert!(pass.admit(Turn::Guest(1), true, 70_000));
        assert!(!pass.admit(Turn::Guest(1), true, 90_000));
        assert!(!pass.admit(Turn::Guest(2), false, 90_000));
        assert!(DesktopPass::default().admit(Turn::Guest(2), false, 0));
    }

    #[test]
    fn a_busy_service_cannot_take_over_the_desktop_pass() {
        let mut pass = DesktopPass::default();
        assert!(pass.admit(Turn::Guest(0), true, 0));
        assert!(pass.admit(Turn::GpuService, true, 2_999_999));
        assert!(!pass.admit(Turn::Guest(0), true, 3_000_000));
        let mut pass = DesktopPass::default();
        for _ in 0..8 {
            assert!(pass.admit(Turn::Guest(0), true, 0));
            assert!(pass.admit(Turn::GpuService, true, 0));
        }
        assert!(!pass.admit(Turn::Guest(0), true, 0));
    }

    #[test]
    fn only_installed_clients_renew_after_presentation_and_idle() {
        for (window, idle, frame) in [
            (None, true, true),
            (Some(Window::Job(ID)), true, true),
            (Some(Window::Application(ID, None, None)), false, true),
            (Some(Window::Application(ID, None, None)), true, false),
        ] {
            let mut b = Budget::new(window, 10, 2);
            b.exited();
            b.suspend(8, idle, frame);
            assert!(b.can_enter(1));
            assert!(!b.can_enter(2));
            b.exited();
            assert!(!b.can_enter(0));
        }
    }

    #[test]
    fn repeated_yields_keep_a_client_alive_without_banking_credit() {
        let mut b = Budget::new(Some(Window::Application(ID, None, None)), 10, 2);
        for _ in 0..50 {
            assert!(b.can_enter(9));
            b.exited();
            b.suspend(9, true, true);
        }
        assert!(!b.can_enter(10));
        b.exited();
        b.exited();
        b.suspend(1, true, true);
        assert!(!b.can_enter(0));
    }

    #[test]
    fn turn_picker_routes_rpc_ping_pong_to_waiting_guest_without_extra_hops() {
        let mut p = TurnPicker::new();
        // Guest 1 submits an urgent GPU/NVENC RPC while Guest 0 is also runnable.
        assert_eq!(
            p.pick(true, true, true, &[SlotState::Runnable, SlotState::Runnable]),
            Some(Turn::GpuService),
        );
        // Service finishes and delivers a reply to Guest 1; Guest 1 runs immediately ahead of Guest 0.
        assert_eq!(
            p.pick(true, true, false, &[SlotState::Runnable, SlotState::GpuReplyReady]),
            Some(Turn::Guest(1)),
        );
        // Guest 1 submits its next urgent RPC; service immediately gets the next turn.
        assert_eq!(
            p.pick(true, true, true, &[SlotState::Runnable, SlotState::Runnable]),
            Some(Turn::GpuService),
        );
    }

    #[test]
    fn turn_picker_bounds_reply_preemption_so_non_gpu_guests_never_starve() {
        let mut p = TurnPicker::new();
        let mut plain_turns = 0;
        let mut reply_turns = 0;
        for _ in 0..8 {
            // Simulate continuous reply readiness on slot 1 alongside a runnable plain guest on slot 0.
            match p.pick(true, true, false, &[SlotState::Runnable, SlotState::GpuReplyReady]) {
                Some(Turn::Guest(1)) => reply_turns += 1,
                Some(Turn::Guest(0)) => plain_turns += 1,
                Some(Turn::GpuService) => {}
                other => panic!("unexpected turn: {other:?}"),
            }
        }
        assert!(reply_turns >= 3);
        assert!(plain_turns >= 1, "plain runnable guest starved");

        // Even with two constantly reply-ready GPU guests, a third plain guest must still run.
        let mut p3 = TurnPicker::new();
        let mut third_turns = 0;
        for _ in 0..8 {
            if p3.pick(
                true,
                true,
                false,
                &[
                    SlotState::GpuReplyReady,
                    SlotState::GpuReplyReady,
                    SlotState::Runnable,
                ],
            ) == Some(Turn::Guest(2))
            {
                third_turns += 1;
            }
        }
        assert!(third_turns >= 1, "third plain guest starved behind two GPU guests");
    }

    #[test]
    fn turn_picker_alternates_fairly_between_multiple_guests_with_ready_replies() {
        let mut p = TurnPicker::new();
        assert_eq!(
            p.pick(true, true, false, &[SlotState::GpuReplyReady, SlotState::GpuReplyReady]),
            Some(Turn::Guest(0)),
        );
        assert_eq!(
            p.pick(true, true, false, &[SlotState::GpuReplyReady, SlotState::GpuReplyReady]),
            Some(Turn::Guest(1)),
        );
        assert_eq!(
            p.pick(true, true, false, &[SlotState::GpuReplyReady, SlotState::GpuReplyReady]),
            Some(Turn::Guest(0)),
        );
    }

    #[test]
    fn turn_picker_tracks_fallback_service_turn_so_waking_guest_runs_next() {
        let mut p = TurnPicker::new();
        // All app guests sleeping -> fallback runs gpu-service and sets last_gpu_service.
        assert_eq!(
            p.pick(true, true, false, &[SlotState::Idle, SlotState::Idle]),
            Some(Turn::GpuService),
        );
        // Guest 0 wakes up with a ready reply; even if service_has_urgent_tx is true (e.g. fence poll),
        // Guest 0 runs immediately instead of running gpu-service twice in a row.
        assert_eq!(
            p.pick(true, true, true, &[SlotState::GpuReplyReady, SlotState::Idle]),
            Some(Turn::Guest(0)),
        );
    }
}
