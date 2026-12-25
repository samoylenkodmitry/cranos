use core::fmt::{Display, Formatter};

/// Maximum concurrent active privacy indicator leases across host and containers.
pub const MAX_PRIVACY_LEASES: usize = 32;

/// Unique monotonic identifier assigned to an active system-bar/VR-HUD privacy lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PrivacyLeaseId(pub u64);

/// Sensitive hardware/screen activity surfaced in the CranOS system bar and CranVR HUD.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PrivacyActivityKind {
    /// Physical camera stream active.
    CameraActive = 0,
    /// Microphone audio capture active.
    MicrophoneActive = 1,
    /// Desktop screen recording, capture, or projection active.
    ScreenCaptureActive = 2,
    /// Remote VNC viewer attached to the desktop.
    RemoteVncActive = 3,
    /// CranVR desktop mirror / Quest eye mirror stream active.
    VrMirrorActive = 4,
}

impl PrivacyActivityKind {
    /// Stable lowercase activity identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CameraActive => "camera_active",
            Self::MicrophoneActive => "microphone_active",
            Self::ScreenCaptureActive => "screen_capture_active",
            Self::RemoteVncActive => "remote_vnc_active",
            Self::VrMirrorActive => "vr_mirror_active",
        }
    }

    /// Returns `true` when this indicator represents screen visibility exposure.
    pub const fn exposes_screen(self) -> bool {
        matches!(
            self,
            Self::ScreenCaptureActive | Self::RemoteVncActive | Self::VrMirrorActive
        )
    }
}

/// Authenticated holder attributed on a privacy indicator lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrivacyHolder {
    /// CranOS host kernel / compositor / privileged system service.
    System,
    /// Native CranOS desktop app (`app_id`).
    NativeApp(u32),
    /// Sandboxed container instance (`container_id`).
    Container(u32),
}

/// Failures raised when an untrusted holder tries to forge or clear a privacy indicator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrivacyError {
    /// Reached `MAX_PRIVACY_LEASES` active privacy leases.
    CapacityExceeded,
    /// Referenced lease identifier does not exist or already ended.
    UnknownLease(u64),
    /// Untrusted caller attempted to clear a privacy lease owned by another domain/holder.
    UnauthorizedClear {
        /// Domain that attempted the clear operation.
        requested_by: PrivacyHolder,
        /// Actual owner of the active lease.
        lease_owner: PrivacyHolder,
    },
    /// Non-system caller attempted to register or reclaim a lease under another holder's ID.
    UnauthorizedHolderIdentity,
}

impl Display for PrivacyError {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::CapacityExceeded => write!(f, "privacy lease capacity exceeded"),
            Self::UnknownLease(id) => write!(f, "unknown privacy lease {id}"),
            Self::UnauthorizedClear { .. } => {
                write!(
                    f,
                    "unauthorized attempt to clear foreign or host privacy indicator"
                )
            }
            Self::UnauthorizedHolderIdentity => {
                write!(
                    f,
                    "caller cannot register or reclaim privacy lease for another holder"
                )
            }
        }
    }
}

/// Active lease record stored inline in [`PrivacyIndicatorTracker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrivacyLease {
    /// Unique lease identifier.
    pub id: PrivacyLeaseId,
    /// Activity being surfaced in the system bar / VR HUD.
    pub kind: PrivacyActivityKind,
    /// Verified owner of the lease.
    pub holder: PrivacyHolder,
    /// Monotonic start timestamp in microseconds.
    pub started_us: u64,
}

/// Aggregated unforgeable indicator flags read by the desktop status bar and VR HUD.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrivacyIndicatorSnapshot {
    /// At least one verified camera capture lease is active.
    pub camera_active: bool,
    /// At least one verified microphone capture lease is active.
    pub microphone_active: bool,
    /// At least one verified screen capture/share lease is active.
    pub screen_capture_active: bool,
    /// At least one verified remote VNC session is active.
    pub remote_vnc_active: bool,
    /// At least one verified CranVR mirror lease is active.
    pub vr_mirror_active: bool,
    /// Total live privacy leases across all kinds.
    pub active_lease_count: u8,
    /// Cumulative fail-closed unauthorized clear attempts blocked.
    pub unauthorized_clear_attempts: u64,
}

impl PrivacyIndicatorSnapshot {
    /// Returns `true` when screen capture, remote VNC, or VR mirroring is live.
    pub const fn any_screen_exposure(self) -> bool {
        self.screen_capture_active || self.remote_vnc_active || self.vr_mirror_active
    }
}

/// Fixed-capacity unforgeable tracker for Camera, Microphone, ScreenCapture, VNC, and VR Mirror
/// privacy indicators (zero heap allocation).
#[derive(Clone, Debug)]
pub struct PrivacyIndicatorTracker {
    leases: [Option<PrivacyLease>; MAX_PRIVACY_LEASES],
    next_lease_id: u64,
    unauthorized_clear_attempts: u64,
}

impl Default for PrivacyIndicatorTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl PrivacyIndicatorTracker {
    /// Creates an empty privacy indicator tracker with zero heap allocations.
    pub const fn new() -> Self {
        Self {
            leases: [None; MAX_PRIVACY_LEASES],
            next_lease_id: 1,
            unauthorized_clear_attempts: 0,
        }
    }

    /// Registers a verified privacy indicator lease owned by `holder`.
    /// Only [`PrivacyHolder::System`] or `holder` itself may register a lease for `holder`.
    pub fn begin_activity(
        &mut self,
        caller: PrivacyHolder,
        holder: PrivacyHolder,
        kind: PrivacyActivityKind,
        started_us: u64,
    ) -> Result<PrivacyLeaseId, PrivacyError> {
        if caller != PrivacyHolder::System && caller != holder {
            return Err(PrivacyError::UnauthorizedHolderIdentity);
        }
        let Some(slot) = self.leases.iter_mut().find(|s| s.is_none()) else {
            return Err(PrivacyError::CapacityExceeded);
        };
        let id = PrivacyLeaseId(self.next_lease_id);
        self.next_lease_id = self.next_lease_id.saturating_add(1);
        *slot = Some(PrivacyLease {
            id,
            kind,
            holder,
            started_us,
        });
        Ok(id)
    }

    /// Ends lease `id`. Containers or other apps can NEVER clear a lease owned by another holder
    /// or by `System`; unauthorized calls fail closed and increment `unauthorized_clear_attempts`.
    pub fn end_activity(
        &mut self,
        caller: PrivacyHolder,
        id: PrivacyLeaseId,
    ) -> Result<(), PrivacyError> {
        let Some(idx) = self
            .leases
            .iter()
            .position(|slot| slot.is_some_and(|l| l.id == id))
        else {
            return Err(PrivacyError::UnknownLease(id.0));
        };
        let owner = self.leases[idx].expect("position matched Some").holder;
        if caller != PrivacyHolder::System && caller != owner {
            self.unauthorized_clear_attempts = self.unauthorized_clear_attempts.saturating_add(1);
            return Err(PrivacyError::UnauthorizedClear {
                requested_by: caller,
                lease_owner: owner,
            });
        }
        self.leases[idx] = None;
        Ok(())
    }

    /// Reclaims all active leases held by `holder` upon clean exit or forced termination.
    pub fn reclaim_holder(
        &mut self,
        caller: PrivacyHolder,
        holder: PrivacyHolder,
    ) -> Result<usize, PrivacyError> {
        if caller != PrivacyHolder::System && caller != holder {
            self.unauthorized_clear_attempts = self.unauthorized_clear_attempts.saturating_add(1);
            return Err(PrivacyError::UnauthorizedHolderIdentity);
        }
        let mut reclaimed = 0usize;
        for slot in &mut self.leases {
            if slot.is_some_and(|l| l.holder == holder) {
                *slot = None;
                reclaimed += 1;
            }
        }
        Ok(reclaimed)
    }

    /// Computes live unforgeable indicator flags with zero heap allocations.
    pub fn snapshot(&self) -> PrivacyIndicatorSnapshot {
        let mut snap = PrivacyIndicatorSnapshot {
            unauthorized_clear_attempts: self.unauthorized_clear_attempts,
            ..PrivacyIndicatorSnapshot::default()
        };
        for lease in self.leases.iter().flatten() {
            snap.active_lease_count = snap.active_lease_count.saturating_add(1);
            match lease.kind {
                PrivacyActivityKind::CameraActive => snap.camera_active = true,
                PrivacyActivityKind::MicrophoneActive => snap.microphone_active = true,
                PrivacyActivityKind::ScreenCaptureActive => snap.screen_capture_active = true,
                PrivacyActivityKind::RemoteVncActive => snap.remote_vnc_active = true,
                PrivacyActivityKind::VrMirrorActive => snap.vr_mirror_active = true,
            }
        }
        snap
    }
}
