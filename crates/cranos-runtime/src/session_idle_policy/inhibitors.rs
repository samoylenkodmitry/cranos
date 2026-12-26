use super::timers::IdleError;

/// Maximum concurrent active wake-inhibitor leases stored inline without heap allocation.
pub const MAX_INHIBITOR_LEASES: usize = 32;
/// Default maximum single-lease TTL (`30 min` = `1_800 s`).
pub const DEFAULT_MAX_INHIBITOR_TTL_SECS: u32 = 1_800;
/// Hard ceiling on single-lease TTL (`1 hr` = `3_600 s`) preventing leaked infinite wake locks.
pub const HARD_MAX_INHIBITOR_TTL_SECS: u32 = 3_600;

/// Unique monotonic identifier referencing an expiring wake-inhibitor lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InhibitorLeaseId(pub u64);

/// Trust domain holding a wake-inhibitor lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum InhibitorHolder {
    /// Privileged CranOS kernel / compositor / VR host daemon.
    HostSystem,
    /// Native desktop application (`app_id`).
    NativeApp(u32),
    /// Sandboxed Linux or Windows container (`container_id`).
    Container(u32),
}

/// Scope of idle suppression requested by a wake-inhibitor lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum InhibitorScope {
    /// Prevents dim, screen blank, idle-lock, and S3 suspend (video playback, presentation).
    KeepDisplayAwake = 0,
    /// Allows display dim/blank/lock normally while keeping CPU/network awake (builds, sync, SSH).
    KeepSystemAwakeAllowBlank = 1,
    /// Prevents dim/blank/idle-lock/S3 during active CranVR streaming (`HostSystem`-only scope!).
    KeepVrAndDisplayAwake = 2,
}

impl InhibitorScope {
    /// Stable lowercase identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::KeepDisplayAwake => "keep_display_awake",
            Self::KeepSystemAwakeAllowBlank => "keep_system_awake_allow_blank",
            Self::KeepVrAndDisplayAwake => "keep_vr_and_display_awake",
        }
    }

    /// Returns `true` when this scope suppresses display dimming/blanking/idle-lock.
    pub const fn blocks_display_sleep(self) -> bool {
        matches!(self, Self::KeepDisplayAwake | Self::KeepVrAndDisplayAwake)
    }
}

/// Categorized workload justifying an expiring wake lock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum InhibitorReason {
    /// Active media playback.
    VideoPlayback = 0,
    /// Presentation / fullscreen slide deck.
    Presentation = 1,
    /// Active compiler / Track F build job.
    CompilerBuild = 2,
    /// Background disk sync / backup / snapshot replication.
    BackgroundSync = 3,
    /// Remote shell / VNC / transfer session.
    RemoteSession = 4,
    /// Live CranVR Quest headset streaming session.
    VrStreaming = 5,
    /// Privileged system maintenance window.
    SystemMaintenance = 6,
}

/// One expiring inline wake-inhibitor lease stored without heap allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InhibitorLease {
    /// Monotonic lease handle.
    pub id: InhibitorLeaseId,
    /// Authenticated lease owner.
    pub holder: InhibitorHolder,
    /// Display vs system-only inhibit scope.
    pub scope: InhibitorScope,
    /// Workload category.
    pub reason: InhibitorReason,
    /// Acquisition or last-renewed monotonic second timestamp.
    pub acquired_secs: u64,
    /// Hard expiration deadline in seconds (`<= now_secs + max_inhibitor_ttl_secs`).
    pub expires_at_secs: u64,
}

/// Fixed-capacity expiring wake-inhibitor registry preventing leaked browser/app wake locks.
#[derive(Clone, Debug)]
pub struct InhibitorRegistry {
    leases: [Option<InhibitorLease>; MAX_INHIBITOR_LEASES],
    next_id: u64,
    total_acquired: u64,
    total_expired: u64,
    spoofed_scope_denied: u64,
}

impl Default for InhibitorRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl InhibitorRegistry {
    /// Creates an empty fixed-capacity registry with zero heap allocations.
    pub const fn new() -> Self {
        Self {
            leases: [None; MAX_INHIBITOR_LEASES],
            next_id: 1,
            total_acquired: 0,
            total_expired: 0,
            spoofed_scope_denied: 0,
        }
    }

    /// Acquires a bounded expiring lease. Untrusted domains attempting `KeepVrAndDisplayAwake`
    /// fail closed with [`IdleError::PrivilegedInhibitorScopeDenied`].
    #[allow(clippy::too_many_arguments)]
    pub fn acquire(
        &mut self,
        caller: InhibitorHolder,
        holder: InhibitorHolder,
        scope: InhibitorScope,
        reason: InhibitorReason,
        now_secs: u64,
        ttl_secs: u32,
        max_ttl_secs: u32,
        allow_container_display_inhibit: bool,
    ) -> Result<InhibitorLeaseId, IdleError> {
        if !matches!(caller, InhibitorHolder::HostSystem) && caller != holder {
            return Err(IdleError::UnauthorizedLeaseControl);
        }
        if matches!(scope, InhibitorScope::KeepVrAndDisplayAwake)
            && (!matches!(caller, InhibitorHolder::HostSystem)
                || !matches!(holder, InhibitorHolder::HostSystem))
        {
            self.spoofed_scope_denied = self.spoofed_scope_denied.saturating_add(1);
            return Err(IdleError::PrivilegedInhibitorScopeDenied);
        }
        if matches!(holder, InhibitorHolder::Container(_))
            && scope.blocks_display_sleep()
            && !allow_container_display_inhibit
        {
            self.spoofed_scope_denied = self.spoofed_scope_denied.saturating_add(1);
            return Err(IdleError::PrivilegedInhibitorScopeDenied);
        }
        if ttl_secs == 0 || ttl_secs > max_ttl_secs {
            return Err(IdleError::InvalidTtl(ttl_secs));
        }

        // First opportunistically reclaim expired slots so short-lived leases never starve capacity.
        let _ = self.prune_expired(now_secs);
        let Some(slot) = self.leases.iter_mut().find(|s| s.is_none()) else {
            return Err(IdleError::InhibitorTableFull);
        };
        let id = InhibitorLeaseId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        *slot = Some(InhibitorLease {
            id,
            holder,
            scope,
            reason,
            acquired_secs: now_secs,
            expires_at_secs: now_secs.saturating_add(u64::from(ttl_secs)),
        });
        self.total_acquired = self.total_acquired.saturating_add(1);
        Ok(id)
    }

    /// Renews an active lease's TTL via heartbeat cleanly.
    pub fn renew(
        &mut self,
        caller: InhibitorHolder,
        id: InhibitorLeaseId,
        now_secs: u64,
        ttl_secs: u32,
        max_ttl_secs: u32,
    ) -> Result<(), IdleError> {
        if ttl_secs == 0 || ttl_secs > max_ttl_secs {
            return Err(IdleError::InvalidTtl(ttl_secs));
        }
        let Some(idx) = self
            .leases
            .iter()
            .position(|s| s.is_some_and(|l| l.id == id && l.expires_at_secs > now_secs))
        else {
            return Err(IdleError::UnknownLease(id.0));
        };
        let lease = self.leases[idx].as_mut().expect("position found Some");
        if !matches!(caller, InhibitorHolder::HostSystem) && caller != lease.holder {
            return Err(IdleError::UnauthorizedLeaseControl);
        }
        lease.acquired_secs = now_secs;
        lease.expires_at_secs = now_secs.saturating_add(u64::from(ttl_secs));
        Ok(())
    }

    /// Releases a lease early (`HostSystem` or owning holder only).
    pub fn release(
        &mut self,
        caller: InhibitorHolder,
        id: InhibitorLeaseId,
    ) -> Result<(), IdleError> {
        let Some(idx) = self
            .leases
            .iter()
            .position(|s| s.is_some_and(|l| l.id == id))
        else {
            return Err(IdleError::UnknownLease(id.0));
        };
        let owner = self.leases[idx].expect("position found Some").holder;
        if !matches!(caller, InhibitorHolder::HostSystem) && caller != owner {
            return Err(IdleError::UnauthorizedLeaseControl);
        }
        self.leases[idx] = None;
        Ok(())
    }

    /// Revokes every lease belonging to an exited or crashed `holder` (zero leak guarantee!).
    pub fn on_holder_exit(
        &mut self,
        caller: InhibitorHolder,
        holder: InhibitorHolder,
    ) -> Result<usize, IdleError> {
        if !matches!(caller, InhibitorHolder::HostSystem) && caller != holder {
            return Err(IdleError::UnauthorizedLeaseControl);
        }
        let mut removed = 0usize;
        for slot in &mut self.leases {
            if slot.is_some_and(|l| l.holder == holder) {
                *slot = None;
                removed += 1;
            }
        }
        Ok(removed)
    }

    /// Reclaims all expired leases whose `expires_at_secs <= now_secs`.
    pub fn prune_expired(&mut self, now_secs: u64) -> usize {
        let mut pruned = 0usize;
        for slot in &mut self.leases {
            if slot.is_some_and(|l| l.expires_at_secs <= now_secs) {
                *slot = None;
                pruned += 1;
            }
        }
        self.total_expired = self.total_expired.saturating_add(pruned as u64);
        pruned
    }

    /// Evaluates active non-expired display & suspend inhibitions at `now_secs` with zero allocs.
    pub fn effective_flags(&self, now_secs: u64, host_only: bool) -> (bool, bool, usize) {
        let mut display_inhibited = false;
        let mut suspend_inhibited = false;
        let mut count = 0usize;
        for lease in self.leases.iter().flatten() {
            if lease.expires_at_secs <= now_secs {
                continue;
            }
            count += 1;
            if host_only && !matches!(lease.holder, InhibitorHolder::HostSystem) {
                continue;
            }
            suspend_inhibited = true;
            if lease.scope.blocks_display_sleep() {
                display_inhibited = true;
            }
        }
        (display_inhibited, suspend_inhibited, count)
    }

    /// Current occupied slot count.
    pub fn active_count(&self) -> usize {
        self.leases.iter().filter(|s| s.is_some()).count()
    }

    /// Cumulative leases acquired.
    pub const fn total_acquired(&self) -> u64 {
        self.total_acquired
    }

    /// Cumulative leases expired cleanly.
    pub const fn total_expired(&self) -> u64 {
        self.total_expired
    }

    /// Cumulative privileged scope spoof attempts rejected fail-closed.
    pub const fn spoofed_scope_denied(&self) -> u64 {
        self.spoofed_scope_denied
    }
}
