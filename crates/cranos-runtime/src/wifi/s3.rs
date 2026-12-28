#![forbid(unsafe_code)]

//! Pure `no_std + alloc` ACPI S3 suspend/resume lifecycle coordinator for Intel AX200 Wi-Fi.
//!
//! Tracks whether Wi-Fi hardware was active or initializing before sleep, preserves the active
//! or connecting [`WifiProfile`] (including unsaved or `auto_connect == false` sessions) across
//! S3 without exposing secret material in `Debug`, enforces airgap and no-hardware fail-closed
//! skipping on wake, and produces a one-shot [`WifiS3ReconnectPlan`] once asynchronous firmware
//! bring-up and PCI MSI restoration complete.

use core::fmt;

use crate::wifi::profile::WifiProfile;

/// Current ACPI S3 suspend/resume lifecycle phase for Wi-Fi.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WifiS3Phase {
    /// Normal post-boot or post-resume operation.
    #[default]
    Running,
    /// Quiesced for ACPI S3 sleep; hardware DMA and PCI MSI are disabled.
    Suspended,
    /// Non-blocking asynchronous S3 bring-up is in progress after wake.
    Resuming,
}

/// Decision returned by [`WifiS3State::begin_resume`] upon waking from ACPI S3.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WifiS3ResumeDecision {
    /// Airgap mode is active; wireless hardware must remain untouched.
    SkipAirgap,
    /// No Wi-Fi hardware was active or initializing before suspend (or not suspended).
    SkipNoPriorHardware,
    /// Kick off non-blocking Intel AX200 initialization and PCI MSI restoration.
    StartNonBlockingInit,
}

/// Post-bringup reconnection action produced once AX200 firmware & MSI become ready.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WifiS3ReconnectPlan {
    /// Stay idle until the user requests a scan or connection.
    None,
    /// Reconnect directly to the profile that was active or connecting before S3 sleep.
    DirectProfile(WifiProfile),
    /// Run a scan and connect to the highest-priority saved `auto_connect` profile.
    SavedAutoConnect,
}

/// Fail-closed ACPI S3 suspend/resume state machine for Wi-Fi.
#[derive(Clone, Default)]
pub struct WifiS3State {
    phase: WifiS3Phase,
    had_hardware_before_suspend: bool,
    airgap_blocked: bool,
    resume_profile: Option<WifiProfile>,
    pending_autoconnect: bool,
    suspend_count: u64,
    resume_started_count: u64,
    resume_completed_count: u64,
}

impl fmt::Debug for WifiS3State {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WifiS3State")
            .field("phase", &self.phase)
            .field(
                "had_hardware_before_suspend",
                &self.had_hardware_before_suspend,
            )
            .field("airgap_blocked", &self.airgap_blocked)
            .field("resume_profile", &self.resume_profile)
            .field("pending_autoconnect", &self.pending_autoconnect)
            .field("suspend_count", &self.suspend_count)
            .field("resume_started_count", &self.resume_started_count)
            .field("resume_completed_count", &self.resume_completed_count)
            .finish()
    }
}

impl WifiS3State {
    /// Creates a fresh S3 state tracker in [`WifiS3Phase::Running`].
    pub const fn new() -> Self {
        Self {
            phase: WifiS3Phase::Running,
            had_hardware_before_suspend: false,
            airgap_blocked: false,
            resume_profile: None,
            pending_autoconnect: false,
            suspend_count: 0,
            resume_started_count: 0,
            resume_completed_count: 0,
        }
    }

    /// Returns the current [`WifiS3Phase`].
    #[inline]
    pub const fn phase(&self) -> WifiS3Phase {
        self.phase
    }

    /// Returns `true` while suspended in ACPI S3.
    #[inline]
    pub const fn is_suspended(&self) -> bool {
        matches!(self.phase, WifiS3Phase::Suspended)
    }

    /// Returns `true` while asynchronous S3 bring-up is active.
    #[inline]
    pub const fn is_resuming(&self) -> bool {
        matches!(self.phase, WifiS3Phase::Resuming)
    }

    /// Returns `(suspend_count, resume_started_count, resume_completed_count)`.
    #[inline]
    pub const fn counts(&self) -> (u64, u64, u64) {
        (
            self.suspend_count,
            self.resume_started_count,
            self.resume_completed_count,
        )
    }

    /// Returns `true` if an active/connecting pre-S3 profile is staged for reconnect.
    #[inline]
    pub fn has_resume_profile(&self) -> bool {
        self.resume_profile.is_some()
    }

    /// Returns the redacted SSID of any staged pre-S3 reconnect profile.
    #[inline]
    pub fn resume_profile_ssid(&self) -> Option<&str> {
        self.resume_profile.as_ref().map(|p| p.ssid.as_str())
    }

    /// Records transition into ACPI S3 suspend, preserving prior hardware presence and any
    /// active/connecting profile for automatic post-wake reconnection.
    ///
    /// Idempotent if already [`WifiS3Phase::Suspended`]. If suspend re-enters while a previous
    /// asynchronous resume is still in flight ([`WifiS3Phase::Resuming`]), any unconsumed
    /// pre-sleep profile and hardware-presence flag are retained so the next wake still reconnects.
    pub fn on_suspend(
        &mut self,
        had_ready_or_init: bool,
        airgap_blocked: bool,
        active_profile: Option<WifiProfile>,
        pending_autoconnect: bool,
    ) {
        if self.phase == WifiS3Phase::Suspended {
            return;
        }
        let was_resuming = self.phase == WifiS3Phase::Resuming;
        self.had_hardware_before_suspend =
            had_ready_or_init || (was_resuming && self.had_hardware_before_suspend);
        self.airgap_blocked = airgap_blocked;
        if active_profile.is_some() {
            self.resume_profile = active_profile;
        } else if !was_resuming {
            self.resume_profile = None;
        }
        self.pending_autoconnect = if was_resuming {
            self.pending_autoconnect || pending_autoconnect
        } else {
            pending_autoconnect
        };
        if self.airgap_blocked {
            self.resume_profile = None;
            self.pending_autoconnect = false;
        }
        self.phase = WifiS3Phase::Suspended;
        self.suspend_count = self.suspend_count.saturating_add(1);
    }

    /// Evaluates whether ACPI S3 resume should kick off non-blocking Wi-Fi re-initialization.
    pub fn begin_resume(&mut self, airgap_blocked: bool) -> WifiS3ResumeDecision {
        let effective_airgap = airgap_blocked || self.airgap_blocked;
        if self.phase != WifiS3Phase::Suspended {
            return if effective_airgap {
                WifiS3ResumeDecision::SkipAirgap
            } else {
                WifiS3ResumeDecision::SkipNoPriorHardware
            };
        }
        self.airgap_blocked = effective_airgap;
        if effective_airgap {
            self.phase = WifiS3Phase::Running;
            self.resume_profile = None;
            self.pending_autoconnect = false;
            return WifiS3ResumeDecision::SkipAirgap;
        }
        if !self.had_hardware_before_suspend {
            self.phase = WifiS3Phase::Running;
            self.resume_profile = None;
            self.pending_autoconnect = false;
            return WifiS3ResumeDecision::SkipNoPriorHardware;
        }
        self.phase = WifiS3Phase::Resuming;
        self.resume_started_count = self.resume_started_count.saturating_add(1);
        WifiS3ResumeDecision::StartNonBlockingInit
    }

    /// Consumes the staged reconnection plan once AX200 firmware & PCI MSI initialization
    /// succeeds (works uniformly on both cold boot and ACPI S3 resume).
    pub fn on_init_ready(&mut self, has_saved_autoconnect: bool) -> WifiS3ReconnectPlan {
        if self.phase == WifiS3Phase::Resuming {
            self.phase = WifiS3Phase::Running;
            self.resume_completed_count = self.resume_completed_count.saturating_add(1);
        }
        self.had_hardware_before_suspend = true;
        let direct = self.resume_profile.take();
        let had_pending_auto = core::mem::take(&mut self.pending_autoconnect);
        if let Some(profile) = direct {
            WifiS3ReconnectPlan::DirectProfile(profile)
        } else if had_pending_auto || has_saved_autoconnect {
            WifiS3ReconnectPlan::SavedAutoConnect
        } else {
            WifiS3ReconnectPlan::None
        }
    }

    /// Records a failed asynchronous S3 bring-up attempt without forgetting that hardware
    /// existed prior to suspend so a subsequent S3 cycle can retry cleanly.
    pub fn on_resume_failed(&mut self) {
        if self.phase == WifiS3Phase::Resuming {
            self.phase = WifiS3Phase::Running;
        }
    }

    /// Scrubs staged credentials and resets S3 state on permanent reboot or power-off.
    pub fn on_reboot_shutdown(&mut self) {
        self.phase = WifiS3Phase::Running;
        self.had_hardware_before_suspend = false;
        self.resume_profile = None;
        self.pending_autoconnect = false;
    }
}
