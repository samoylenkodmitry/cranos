#![forbid(unsafe_code)]

//! Non-blocking state machine for Intel AX200 Wi-Fi initialization.
//!
//! Splits firmware discovery/zstd decompression, `prepare_card_hw` retries,
//! `5 ms` software reset delay, firmware `ALIVE`, and `INIT_COMPLETE` waits
//! into bounded ticks so Wi-Fi startup overlaps with xHCI enumeration without
//! blocking the desktop loop. Post-ALIVE HCD commands in `send_init_cmds` and
//! `finish_mvm` remain synchronous (bounded by the driver's per-command
//! timeout, typically `< 1 ms` once firmware is alive).

use alloc::string::String;

/// Initial `CSR_HW_IF_CONFIG_REG_BIT_NIC_READY` poll timeout (50 ms).
pub const HW_READY_TIMEOUT_NS: u64 = 50_000_000;
/// Delay after asserting `CSR_RESET_LINK_PWR_MGMT_DISABLED` (1 ms).
pub const PREPARE_PWR_MGMT_DELAY_NS: u64 = 1_000_000;
/// Per-attempt poll timeout after asserting `CSR_HW_IF_CONFIG_REG_PREPARE` (150 ms).
pub const PREPARE_ATTEMPT_TIMEOUT_NS: u64 = 150_000_000;
/// Backoff delay between `prepare_card_hw` retry attempts (25 ms).
pub const PREPARE_RETRY_DELAY_NS: u64 = 25_000_000;
/// Maximum `prepare_card_hw` attempts before failing initialization.
pub const PREPARE_MAX_ATTEMPTS: u8 = 10;
/// Settle time after asserting `CSR_RESET_REG_FLAG_SW_RESET` (5 ms).
pub const SW_RESET_DELAY_NS: u64 = 5_000_000;
/// Timeout waiting for the AX200 firmware `ALIVE` notification (2000 ms).
pub const ALIVE_TIMEOUT_NS: u64 = 2_000_000_000;
/// Timeout waiting for `INIT_COMPLETE_NOTIF` after NVM handshake (2000 ms).
pub const INIT_COMPLETE_TIMEOUT_NS: u64 = 2_000_000_000;

/// Result of advancing [`WifiInitScheduler::step`] by one non-blocking tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WifiInitOutcome {
    /// Initialization completed (`ready == true` when hardware is ready to register).
    Done { ready: bool },
    /// At least one state transition or bounded decode slice ran on this tick.
    Progressed,
    /// Waiting for hardware or a timer deadline (or late volume mount if `None`).
    Waiting { earliest_deadline_ns: Option<u64> },
}

/// Progress reported by [`WifiInitOps::step_firmware`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FirmwareStep {
    /// Firmware bytes are not yet available on early volumes; wait until late volumes mount.
    Deferred,
    /// Performed one bounded decompression/parse slice; call again on the next tick.
    More,
    /// Firmware is parsed and the AX200 DMA rings/handle are allocated.
    Ready,
    /// Terminal error while reading, decompressing, parsing, or allocating DMA rings.
    Failed(String),
}

/// Hardware callbacks executed by [`WifiInitScheduler`].
pub trait WifiInitOps {
    /// Advances firmware discovery/decompression/parsing and DMA ring allocation.
    ///
    /// When `volumes_ready` is `false`, a missing firmware file should return
    /// [`FirmwareStep::Deferred`] rather than failing so USB-backed volumes can
    /// mount before concluding the firmware is absent.
    fn step_firmware(&mut self, volumes_ready: bool) -> FirmwareStep;

    /// Requests NIC readiness (`CSR_HW_IF_CONFIG_REG_BIT_NIC_READY`).
    fn request_hw_ready(&mut self);

    /// Performs a single non-blocking poll of `CSR_HW_IF_CONFIG_REG_BIT_NIC_READY`.
    /// When ready, asserts `CSR_MBOX_SET_REG_OS_ALIVE` and returns `true`.
    fn poll_hw_ready(&mut self) -> bool;

    /// Disables PCIe link power management prior to `prepare_card_hw` retries.
    fn disable_link_pwr_mgmt(&mut self);

    /// Asserts `CSR_HW_IF_CONFIG_REG_PREPARE` for one retry attempt.
    fn request_prepare(&mut self);

    /// Clears the persistence bit and asserts `CSR_RESET_REG_FLAG_SW_RESET`.
    fn start_sw_reset(&mut self) -> Result<(), String>;

    /// Configures APM/rings, uploads firmware sections to DMA, and starts the firmware CPU.
    fn start_firmware_load(&mut self) -> Result<(), String>;

    /// Drains hardware events once and returns `true` once firmware `ALIVE` has succeeded.
    fn poll_alive(&mut self) -> Result<bool, String>;

    /// Builds the diagnostic timeout message when firmware `ALIVE` never arrives.
    fn alive_timeout_error(&mut self) -> String;

    /// Sends the post-ALIVE extended config and NVM access completion commands.
    fn send_init_cmds(&mut self) -> Result<(), String>;

    /// Drains hardware events once and returns `true` once `INIT_COMPLETE_NOTIF` arrives.
    fn poll_init_complete(&mut self) -> Result<bool, String>;

    /// Reads the hardware MAC address and applies base MVM configuration.
    fn finish_mvm(&mut self) -> Result<(), String>;

    /// Records the failure and quiesces any started hardware DMA.
    fn on_failed(&mut self, err: String);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Firmware,
    FirmwareDeferred,
    InitialHwReady { deadline_ns: u64 },
    PreparePwrDelay { until_ns: u64 },
    PrepareAttempt { attempt: u8, deadline_ns: u64 },
    PrepareRetryDelay { next_attempt: u8, until_ns: u64 },
    SwResetWait { until_ns: u64 },
    WaitAlive { deadline_ns: u64 },
    WaitInitComplete { deadline_ns: u64 },
    FinishMvm,
    Finished { ready: bool },
}

/// Non-blocking state machine for Intel AX200 boot initialization.
#[derive(Clone, Debug)]
pub struct WifiInitScheduler {
    stage: Stage,
}

impl Default for WifiInitScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl WifiInitScheduler {
    /// Creates a new scheduler starting at firmware loading.
    pub const fn new() -> Self {
        Self {
            stage: Stage::Firmware,
        }
    }

    /// Returns `true` once initialization has reached a terminal state.
    #[inline]
    pub const fn is_done(&self) -> bool {
        matches!(self.stage, Stage::Finished { .. })
    }

    /// Returns `true` once initialization succeeded and the device is ready to register.
    #[inline]
    pub const fn is_ready(&self) -> bool {
        matches!(self.stage, Stage::Finished { ready: true })
    }

    /// Static telemetry label for the current stage without heap allocation.
    #[inline]
    pub const fn stage_name(&self) -> &'static str {
        match self.stage {
            Stage::Firmware => "firmware",
            Stage::FirmwareDeferred => "firmware_deferred",
            Stage::InitialHwReady { .. } => "initial_hw_ready",
            Stage::PreparePwrDelay { .. } => "prepare_pwr_delay",
            Stage::PrepareAttempt { .. } => "prepare_attempt",
            Stage::PrepareRetryDelay { .. } => "prepare_retry_delay",
            Stage::SwResetWait { .. } => "sw_reset_wait",
            Stage::WaitAlive { .. } => "wait_alive",
            Stage::WaitInitComplete { .. } => "wait_init_complete",
            Stage::FinishMvm => "finish_mvm",
            Stage::Finished { ready: true } => "ready",
            Stage::Finished { ready: false } => "failed",
        }
    }

    /// Returns the active timer deadline or settle timestamp without polling hardware callbacks.
    #[inline]
    pub const fn next_deadline_ns(&self) -> Option<u64> {
        match self.stage {
            Stage::InitialHwReady { deadline_ns }
            | Stage::PrepareAttempt { deadline_ns, .. }
            | Stage::WaitAlive { deadline_ns }
            | Stage::WaitInitComplete { deadline_ns } => Some(deadline_ns),
            Stage::PreparePwrDelay { until_ns }
            | Stage::PrepareRetryDelay { until_ns, .. }
            | Stage::SwResetWait { until_ns } => Some(until_ns),
            Stage::Firmware
            | Stage::FirmwareDeferred
            | Stage::FinishMvm
            | Stage::Finished { .. } => None,
        }
    }

    /// Advances initialization by one non-blocking tick at monotonic timestamp `now_ns`.
    #[inline]
    pub fn step(
        &mut self,
        now_ns: u64,
        volumes_ready: bool,
        ops: &mut impl WifiInitOps,
    ) -> WifiInitOutcome {
        match self.stage {
            Stage::Firmware => self.advance_firmware(now_ns, volumes_ready, ops),
            Stage::FirmwareDeferred => {
                if !volumes_ready {
                    WifiInitOutcome::Waiting {
                        earliest_deadline_ns: None,
                    }
                } else {
                    self.stage = Stage::Firmware;
                    self.advance_firmware(now_ns, true, ops)
                }
            }
            Stage::InitialHwReady { deadline_ns } => {
                if ops.poll_hw_ready() {
                    self.enter_sw_reset(now_ns, ops)
                } else if now_ns >= deadline_ns {
                    ops.disable_link_pwr_mgmt();
                    self.stage = Stage::PreparePwrDelay {
                        until_ns: now_ns.saturating_add(PREPARE_PWR_MGMT_DELAY_NS),
                    };
                    WifiInitOutcome::Progressed
                } else {
                    WifiInitOutcome::Waiting {
                        earliest_deadline_ns: Some(deadline_ns),
                    }
                }
            }
            Stage::PreparePwrDelay { until_ns } => {
                if now_ns >= until_ns {
                    self.begin_prepare_attempt(0, now_ns, ops)
                } else {
                    WifiInitOutcome::Waiting {
                        earliest_deadline_ns: Some(until_ns),
                    }
                }
            }
            Stage::PrepareAttempt {
                attempt,
                deadline_ns,
            } => {
                ops.request_hw_ready();
                if ops.poll_hw_ready() {
                    self.enter_sw_reset(now_ns, ops)
                } else if now_ns >= deadline_ns {
                    let next = attempt.saturating_add(1);
                    if next < PREPARE_MAX_ATTEMPTS {
                        self.stage = Stage::PrepareRetryDelay {
                            next_attempt: next,
                            until_ns: now_ns.saturating_add(PREPARE_RETRY_DELAY_NS),
                        };
                        WifiInitOutcome::Progressed
                    } else {
                        self.fail(String::from("AX200 prepare_card_hw timed out"), ops)
                    }
                } else {
                    WifiInitOutcome::Waiting {
                        earliest_deadline_ns: Some(deadline_ns),
                    }
                }
            }
            Stage::PrepareRetryDelay {
                next_attempt,
                until_ns,
            } => {
                if now_ns >= until_ns {
                    self.begin_prepare_attempt(next_attempt, now_ns, ops)
                } else {
                    WifiInitOutcome::Waiting {
                        earliest_deadline_ns: Some(until_ns),
                    }
                }
            }
            Stage::SwResetWait { until_ns } => {
                if now_ns < until_ns {
                    return WifiInitOutcome::Waiting {
                        earliest_deadline_ns: Some(until_ns),
                    };
                }
                match ops.start_firmware_load() {
                    Ok(()) => {
                        self.stage = Stage::WaitAlive {
                            deadline_ns: now_ns.saturating_add(ALIVE_TIMEOUT_NS),
                        };
                        WifiInitOutcome::Progressed
                    }
                    Err(err) => self.fail(err, ops),
                }
            }
            Stage::WaitAlive { deadline_ns } => match ops.poll_alive() {
                Ok(true) => match ops.send_init_cmds() {
                    Ok(()) => {
                        self.stage = Stage::WaitInitComplete {
                            deadline_ns: now_ns.saturating_add(INIT_COMPLETE_TIMEOUT_NS),
                        };
                        WifiInitOutcome::Progressed
                    }
                    Err(err) => self.fail(err, ops),
                },
                Ok(false) => {
                    if now_ns >= deadline_ns {
                        let msg = ops.alive_timeout_error();
                        self.fail(msg, ops)
                    } else {
                        WifiInitOutcome::Waiting {
                            earliest_deadline_ns: Some(deadline_ns),
                        }
                    }
                }
                Err(err) => self.fail(err, ops),
            },
            Stage::WaitInitComplete { deadline_ns } => match ops.poll_init_complete() {
                Ok(true) => {
                    self.stage = Stage::FinishMvm;
                    WifiInitOutcome::Progressed
                }
                Ok(false) => {
                    if now_ns >= deadline_ns {
                        self.fail(String::from("AX200 INIT_COMPLETE_NOTIF timeout"), ops)
                    } else {
                        WifiInitOutcome::Waiting {
                            earliest_deadline_ns: Some(deadline_ns),
                        }
                    }
                }
                Err(err) => self.fail(err, ops),
            },
            Stage::FinishMvm => match ops.finish_mvm() {
                Ok(()) => {
                    self.stage = Stage::Finished { ready: true };
                    WifiInitOutcome::Done { ready: true }
                }
                Err(err) => self.fail(err, ops),
            },
            Stage::Finished { ready } => WifiInitOutcome::Done { ready },
        }
    }

    fn advance_firmware(
        &mut self,
        now_ns: u64,
        volumes_ready: bool,
        ops: &mut impl WifiInitOps,
    ) -> WifiInitOutcome {
        match ops.step_firmware(volumes_ready) {
            FirmwareStep::Deferred => {
                if !volumes_ready {
                    self.stage = Stage::FirmwareDeferred;
                }
                WifiInitOutcome::Waiting {
                    earliest_deadline_ns: None,
                }
            }
            FirmwareStep::More => WifiInitOutcome::Progressed,
            FirmwareStep::Ready => {
                ops.request_hw_ready();
                if ops.poll_hw_ready() {
                    self.enter_sw_reset(now_ns, ops)
                } else {
                    self.stage = Stage::InitialHwReady {
                        deadline_ns: now_ns.saturating_add(HW_READY_TIMEOUT_NS),
                    };
                    WifiInitOutcome::Progressed
                }
            }
            FirmwareStep::Failed(err) => self.fail(err, ops),
        }
    }

    fn begin_prepare_attempt(
        &mut self,
        attempt: u8,
        now_ns: u64,
        ops: &mut impl WifiInitOps,
    ) -> WifiInitOutcome {
        ops.request_prepare();
        ops.request_hw_ready();
        if ops.poll_hw_ready() {
            self.enter_sw_reset(now_ns, ops)
        } else {
            self.stage = Stage::PrepareAttempt {
                attempt,
                deadline_ns: now_ns.saturating_add(PREPARE_ATTEMPT_TIMEOUT_NS),
            };
            WifiInitOutcome::Progressed
        }
    }

    fn enter_sw_reset(&mut self, now_ns: u64, ops: &mut impl WifiInitOps) -> WifiInitOutcome {
        match ops.start_sw_reset() {
            Ok(()) => {
                self.stage = Stage::SwResetWait {
                    until_ns: now_ns.saturating_add(SW_RESET_DELAY_NS),
                };
                WifiInitOutcome::Progressed
            }
            Err(err) => self.fail(err, ops),
        }
    }

    fn fail(&mut self, err: String, ops: &mut impl WifiInitOps) -> WifiInitOutcome {
        ops.on_failed(err);
        self.stage = Stage::Finished { ready: false };
        WifiInitOutcome::Done { ready: false }
    }
}
