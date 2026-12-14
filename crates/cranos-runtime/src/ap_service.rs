//! Pure lifecycle and block-proxy state machine for running the on-demand
//! GPU-service micro-VM on a dedicated application processor (AP) core.
//!
//! Enforces strict teardown ordering:
//! 1. While any Venus client, pending NPT revocation, or renderer drain is
//!    still in flight, the AP remains in `Running` so the service VM can finish
//!    `OP_RENDERER_DRAIN` and reply.
//! 2. Only once the bridge clears `waiting_for_renderers` (or on explicit
//!    cancellation) does BSP transition to `Stopping`, aborting any blocked
//!    AP disk read so the AP cannot deadlock during exit.
//! 3. Memory (`NptTable`, `GpuIsolationGuard`, guest RAM) may be reclaimed
//!    only after the AP records an explicit shutdown acknowledgement (`Acked`).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApServicePhase {
    Idle,
    Running,
    Stopping,
    Acked,
    Reclaimed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApBlkState {
    Idle,
    Pending,
    DoneOk,
    DoneErr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApServiceLifecycle {
    phase: ApServicePhase,
    blk_state: ApBlkState,
    in_flight_ops: usize,
    pending_unmaps: usize,
    renderer_draining: bool,
}

impl ApServiceLifecycle {
    pub const fn new() -> Self {
        Self {
            phase: ApServicePhase::Idle,
            blk_state: ApBlkState::Idle,
            in_flight_ops: 0,
            pending_unmaps: 0,
            renderer_draining: false,
        }
    }

    pub const fn phase(&self) -> ApServicePhase {
        self.phase
    }

    pub const fn blk_state(&self) -> ApBlkState {
        self.blk_state
    }

    pub fn start(&mut self) -> Result<(), &'static str> {
        if !matches!(self.phase, ApServicePhase::Idle | ApServicePhase::Reclaimed) {
            return Err("AP service already active");
        }
        self.phase = ApServicePhase::Running;
        self.blk_state = ApBlkState::Idle;
        self.in_flight_ops = 0;
        self.pending_unmaps = 0;
        self.renderer_draining = false;
        Ok(())
    }

    pub fn set_bridge_activity(
        &mut self,
        in_flight_ops: usize,
        pending_unmaps: usize,
        renderer_draining: bool,
    ) {
        self.in_flight_ops = in_flight_ops;
        self.pending_unmaps = pending_unmaps;
        self.renderer_draining = renderer_draining;
    }

    pub fn submit_blk_read(&mut self) -> Result<(), &'static str> {
        if self.phase != ApServicePhase::Running {
            return Err("AP service is not running");
        }
        if self.blk_state != ApBlkState::Idle {
            return Err("AP block proxy already busy");
        }
        self.blk_state = ApBlkState::Pending;
        Ok(())
    }

    pub fn complete_blk_read(&mut self, ok: bool) -> Result<(), &'static str> {
        if self.blk_state != ApBlkState::Pending {
            return Err("no pending AP block read");
        }
        self.blk_state = if ok {
            ApBlkState::DoneOk
        } else {
            ApBlkState::DoneErr
        };
        Ok(())
    }

    pub fn take_blk_result(&mut self) -> Option<bool> {
        match self.blk_state {
            ApBlkState::DoneOk => {
                self.blk_state = ApBlkState::Idle;
                Some(true)
            }
            ApBlkState::DoneErr => {
                self.blk_state = ApBlkState::Idle;
                Some(false)
            }
            ApBlkState::Idle | ApBlkState::Pending => None,
        }
    }

    /// Requests normal shutdown. Keeps the AP `Running` while pending NPT
    /// revocations or `OP_RENDERER_DRAIN` still require service execution.
    pub fn request_stop(&mut self) -> bool {
        if self.phase != ApServicePhase::Running {
            return matches!(self.phase, ApServicePhase::Stopping | ApServicePhase::Acked);
        }
        if self.pending_unmaps > 0 || self.renderer_draining || self.in_flight_ops > 0 {
            return false;
        }
        self.phase = ApServicePhase::Stopping;
        if self.blk_state == ApBlkState::Pending {
            self.blk_state = ApBlkState::DoneErr;
        }
        true
    }

    /// Forces immediate cancellation (e.g. future drop / timeout). Aborts any
    /// pending block read so the AP exits `VMRUN` promptly and can acknowledge.
    pub fn force_stop(&mut self) {
        if self.phase == ApServicePhase::Running {
            self.phase = ApServicePhase::Stopping;
        }
        if self.blk_state == ApBlkState::Pending {
            self.blk_state = ApBlkState::DoneErr;
        }
    }

    pub fn should_ap_exit(&self) -> bool {
        self.phase == ApServicePhase::Stopping
    }

    /// Recorded by the AP only after exiting `VMRUN`, restoring `EFER`/`HSAVE`,
    /// and disabling its local preemption timer.
    pub fn acknowledge_ap_shutdown(&mut self) -> Result<(), &'static str> {
        if !matches!(self.phase, ApServicePhase::Running | ApServicePhase::Stopping) {
            return Err("unexpected AP shutdown acknowledgement");
        }
        self.phase = ApServicePhase::Acked;
        Ok(())
    }

    /// Validates that the AP has explicitly acknowledged shutdown before BSP
    /// runs AMD-Vi FLR or reclaims NPT/guest RAM.
    pub fn reclaim(&mut self) -> Result<(), &'static str> {
        if self.phase != ApServicePhase::Acked {
            return Err("cannot reclaim AP service memory before AP shutdown acknowledgement");
        }
        self.phase = ApServicePhase::Reclaimed;
        self.blk_state = ApBlkState::Idle;
        Ok(())
    }
}

impl Default for ApServiceLifecycle {
    fn default() -> Self {
        Self::new()
    }
}
