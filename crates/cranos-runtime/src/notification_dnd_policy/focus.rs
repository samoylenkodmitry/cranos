use core::fmt::{Display, Formatter};

/// Maximum minute-of-day index (`0..1440`).
pub const MINUTES_PER_DAY: u16 = 1_440;

/// Errors raised by Focus/DND configuration, quota settings, and binary ledger validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FocusError {
    /// Quiet-hours start or end exceeded `0..1440` or collapsed to an empty range while enabled.
    InvalidQuietHours(&'static str),
    /// Per-sender anti-spam quota bounds were invalid or zero.
    InvalidQuotaConfig(&'static str),
    /// Muted-sender table reached `MAX_MUTED_SENDERS`.
    MutedTableFull,
    /// `CRNDND01` persistence blob failed header, bounds, reserved-bit, or CRC32 checks.
    CorruptLedger(&'static str),
}

impl Display for FocusError {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidQuietHours(msg)
            | Self::InvalidQuotaConfig(msg)
            | Self::CorruptLedger(msg) => write!(f, "{msg}"),
            Self::MutedTableFull => write!(f, "muted sender table capacity exhausted"),
        }
    }
}

/// Active Focus / Do-Not-Disturb mode shaping notification routing and redaction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum FocusMode {
    /// Standard desktop delivery.
    #[default]
    Normal = 0,
    /// Work focus allowing `Important` alerts while queuing `Ambient` and `Normal` banners.
    WorkFocus = 1,
    /// Gaming or active CranVR session: only host `CriticalHardware` interrupts scanout.
    GamingAndVr = 2,
    /// Screen sharing, projection, or recording: redacts private bodies on screen.
    PresentationScreenShare = 3,
    /// Overnight quiet hours: silences everything except host `CriticalHardware`.
    SleepQuiet = 4,
}

impl FocusMode {
    /// Stable lowercase identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::WorkFocus => "work_focus",
            Self::GamingAndVr => "gaming_and_vr",
            Self::PresentationScreenShare => "presentation_screen_share",
            Self::SleepQuiet => "sleep_quiet",
        }
    }

    /// Encodes mode to wire byte.
    pub const fn to_wire(self) -> u8 {
        self as u8
    }

    /// Decodes mode from wire byte.
    pub const fn from_wire(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Normal),
            1 => Some(Self::WorkFocus),
            2 => Some(Self::GamingAndVr),
            3 => Some(Self::PresentationScreenShare),
            4 => Some(Self::SleepQuiet),
            _ => None,
        }
    }
}

/// Recurring daily quiet-hours schedule (`[start, end)` supporting midnight wraparound).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuietHoursWindow {
    /// Whether automatic sleep quiet hours are enabled.
    pub enabled: bool,
    /// Inclusive start minute of day (`0..1440`, default `22:30` = `1350`).
    pub start_minute_of_day: u16,
    /// Exclusive end minute of day (`0..1440`, default `07:30` = `450`).
    pub end_minute_of_day: u16,
}

impl Default for QuietHoursWindow {
    fn default() -> Self {
        Self {
            enabled: false,
            start_minute_of_day: 22 * 60 + 30,
            end_minute_of_day: 7 * 60 + 30,
        }
    }
}

impl QuietHoursWindow {
    /// Validates quiet-hours endpoints (`0..1440`) and non-empty window when enabled.
    pub fn validate(self) -> Result<(), FocusError> {
        if self.start_minute_of_day >= MINUTES_PER_DAY || self.end_minute_of_day >= MINUTES_PER_DAY
        {
            return Err(FocusError::InvalidQuietHours(
                "quiet-hours minutes must be < 1440",
            ));
        }
        if self.enabled && self.start_minute_of_day == self.end_minute_of_day {
            return Err(FocusError::InvalidQuietHours(
                "enabled quiet-hours window must have distinct start and end minutes",
            ));
        }
        Ok(())
    }

    /// Returns `true` when `minute_of_day` falls inside `[start, end)`, wrapping over midnight
    /// cleanly when `start > end` (e.g. `22:30 -> 07:30`).
    #[inline]
    pub const fn is_active_at(self, minute_of_day: u16) -> bool {
        if !self.enabled
            || self.start_minute_of_day >= MINUTES_PER_DAY
            || self.end_minute_of_day >= MINUTES_PER_DAY
            || minute_of_day >= MINUTES_PER_DAY
            || self.start_minute_of_day == self.end_minute_of_day
        {
            return false;
        }
        if self.start_minute_of_day < self.end_minute_of_day {
            minute_of_day >= self.start_minute_of_day && minute_of_day < self.end_minute_of_day
        } else {
            minute_of_day >= self.start_minute_of_day || minute_of_day < self.end_minute_of_day
        }
    }
}

/// Urgency level attached to a desktop or system alert.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum AlertUrgency {
    /// Passive background status (build finish, sync tick).
    Ambient = 0,
    /// Standard user-facing notification (chat, mail, app update).
    #[default]
    Normal = 1,
    /// High-priority user interruption (call, calendar alarm).
    Important = 2,
    /// Kernel/host-only critical safety alert (`battery <= 6%`, `95°C` thermal trip).
    CriticalHardware = 3,
}

impl AlertUrgency {
    /// Stable lowercase urgency label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ambient => "ambient",
            Self::Normal => "normal",
            Self::Important => "important",
            Self::CriticalHardware => "critical_hardware",
        }
    }
}

/// Trust domain originating the notification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotificationOrigin {
    /// Bare-metal CranOS kernel safety monitor (power, thermal, hardware fault).
    KernelHardware,
    /// Trusted CranOS host subsystem (system compositor, updates, storage service).
    HostSystemService,
    /// Native CranOS desktop application (`app_id`).
    NativeApp(u32),
    /// Sandboxed Linux or Windows guest container (`container_id`).
    Container {
        /// Numeric container instance identifier.
        container_id: u32,
    },
}

impl NotificationOrigin {
    /// Only kernel hardware and trusted host system services may emit `CriticalHardware`.
    #[inline]
    pub const fn may_emit_critical_hardware(self) -> bool {
        matches!(self, Self::KernelHardware | Self::HostSystemService)
    }

    /// Lowercase trust classification label.
    pub const fn domain_str(self) -> &'static str {
        match self {
            Self::KernelHardware => "kernel_hardware",
            Self::HostSystemService => "host_system_service",
            Self::NativeApp(_) => "native_app",
            Self::Container { .. } => "container",
        }
    }
}

/// Live compositor/VR/lock-screen state driving automatic DND and privacy redaction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DesktopContext {
    /// Explicitly selected focus profile.
    pub manual_mode: FocusMode,
    /// Automatically enters `GamingAndVr` whenever fullscreen direct scanout or CranVR runs.
    pub auto_dnd_on_vr_or_fullscreen: bool,
    /// Active CranVR streaming session is live.
    pub vr_streaming_active: bool,
    /// Compositor has promoted a fullscreen game/video window to direct scanout.
    pub fullscreen_direct_scanout: bool,
    /// Presentation, screen sharing, recording, or remote viewing is active.
    pub screen_sharing_active: bool,
    /// Desktop lock screen is active.
    pub lock_screen_active: bool,
    /// Replace private notification bodies when `lock_screen_active` is `true`.
    pub redact_on_lock_screen: bool,
    /// Replace private notification bodies when `PresentationScreenShare` is effective.
    pub redact_on_presentation: bool,
    /// Replace private bodies during active VR mirroring / capture.
    pub redact_during_vr_mirror: bool,
    /// Local wall clock minute of day (`0..1440`) for quiet-hours evaluation.
    pub minute_of_day: u16,
    /// Configured quiet-hours schedule.
    pub quiet_hours: QuietHoursWindow,
}

impl Default for DesktopContext {
    fn default() -> Self {
        Self {
            manual_mode: FocusMode::Normal,
            auto_dnd_on_vr_or_fullscreen: true,
            vr_streaming_active: false,
            fullscreen_direct_scanout: false,
            screen_sharing_active: false,
            lock_screen_active: false,
            redact_on_lock_screen: true,
            redact_on_presentation: true,
            redact_during_vr_mirror: true,
            minute_of_day: 12 * 60,
            quiet_hours: QuietHoursWindow::default(),
        }
    }
}

impl DesktopContext {
    /// Resolves the active effective focus mode from manual selection, fullscreen/VR state,
    /// active screen share, and quiet hours (with optional privacy-indicator capture signal).
    #[inline]
    pub const fn effective_mode(self, privacy_capture_live: bool) -> FocusMode {
        if matches!(self.manual_mode, FocusMode::SleepQuiet) {
            return FocusMode::SleepQuiet;
        }
        if self.auto_dnd_on_vr_or_fullscreen
            && (self.vr_streaming_active || self.fullscreen_direct_scanout)
        {
            return FocusMode::GamingAndVr;
        }
        if self.screen_sharing_active || privacy_capture_live {
            return FocusMode::PresentationScreenShare;
        }
        if self.quiet_hours.is_active_at(self.minute_of_day) {
            return FocusMode::SleepQuiet;
        }
        self.manual_mode
    }
}

/// Zero-allocation borrowed input describing an incoming notification event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IncomingNotification<'a> {
    /// Event timestamp in monotonic microseconds.
    pub timestamp_us: u64,
    /// Trust origin of the emitter.
    pub origin: NotificationOrigin,
    /// Logical sender identifier (app/container identifier, hashed cleanly via FNV-1a).
    pub sender_id: &'a str,
    /// Optional collapse key for in-place progress/thread coalescing (`""` disables coalescing).
    pub collapse_key: &'a str,
    /// Notification summary title.
    pub title: &'a str,
    /// Notification private preview body (redacted automatically on lock screen / screen share).
    pub body: &'a str,
    /// Claimed urgency level (verified against `origin`).
    pub urgency: AlertUrgency,
}

/// Policy routing outcome produced for an [`IncomingNotification`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryDecision {
    /// Present visible banner immediately with full title and body.
    ShowBanner,
    /// Present visible banner immediately with private body hidden (`body_redacted = true`).
    ShowRedactedBanner,
    /// Queue silently inside inbox without popping a banner or breaking direct scanout / VR.
    QueueSilentlyInInbox,
    /// Dropped cleanly by the per-sender anti-spam token bucket.
    RateLimitedDropped,
    /// Suppressed cleanly because sender is explicitly muted.
    SuppressedMutedSender,
    /// Rejected fail-closed because an untrusted domain attempted to spoof `CriticalHardware`.
    RejectedSpoofedCritical,
}

impl DeliveryDecision {
    /// Stable lowercase outcome label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ShowBanner => "show_banner",
            Self::ShowRedactedBanner => "show_redacted_banner",
            Self::QueueSilentlyInInbox => "queue_silently_in_inbox",
            Self::RateLimitedDropped => "rate_limited_dropped",
            Self::SuppressedMutedSender => "suppressed_muted_sender",
            Self::RejectedSpoofedCritical => "rejected_spoofed_critical",
        }
    }

    /// Returns `true` when an on-screen toast/HUD popup may interrupt the active frame.
    #[inline]
    pub const fn shows_popup(self) -> bool {
        matches!(self, Self::ShowBanner | Self::ShowRedactedBanner)
    }
}

/// Complete policy decision returned by [`super::NotificationDndEngine::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotificationDecision {
    /// Routing action applied to this notification.
    pub decision: DeliveryDecision,
    /// Effective [`FocusMode`] active during evaluation.
    pub effective_mode: FocusMode,
    /// Validated effective urgency (never `CriticalHardware` for untrusted senders).
    pub effective_urgency: AlertUrgency,
    /// `true` when untrusted `CriticalHardware` claim was blocked fail-closed.
    pub spoof_blocked: bool,
    /// `true` when banner body was withheld for lock-screen, screen-share, or VR privacy.
    pub body_redacted: bool,
    /// `true` when notification updated an existing inbox slot in place via `collapse_key`.
    pub coalesced: bool,
    /// FNV-1a 64-bit sender key used for mute/rate-limit/inbox tracking.
    pub sender_hash: u64,
}
