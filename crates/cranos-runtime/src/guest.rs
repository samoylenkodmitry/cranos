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
    /// An idle poll from a live desktop client after its first frame starts
    /// a new allowance. A hung guest cannot accumulate unused cycles.
    pub fn suspend(&mut self, elapsed: u64, idle: bool, has_frame: bool) {
        if matches!(self.window, Some(Window::Application(..)))
            && idle
            && has_frame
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

#[cfg(test)]
mod tests {
    use super::*;

    const ID: Binding = Binding {
        instance: 7,
        surface: 2,
    };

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
}
