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
    occupied_mask: u32,
    display_mask: u32,
    host_mask: u32,
    min_expires_at: u64,
    next_id: u64,
    total_acquired: u64,
    total_expired: u64,
    spoofed_scope_denied: u64,
}

const _: () = assert!(MAX_INHIBITOR_LEASES == 32);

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
            occupied_mask: 0,
            display_mask: 0,
            host_mask: 0,
            min_expires_at: u64::MAX,
            next_id: 1,
            total_acquired: 0,
            total_expired: 0,
            spoofed_scope_denied: 0,
        }
    }

    #[inline]
    fn recompute_min_expires(&mut self) {
        let mut mask = self.occupied_mask;
        let mut min_exp = u64::MAX;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(lease) = self.leases[idx]
                && lease.expires_at_secs < min_exp
            {
                min_exp = lease.expires_at_secs;
            }
        }
        self.min_expires_at = min_exp;
    }

    /// Acquires a bounded expiring lease. Untrusted domains attempting `KeepVrAndDisplayAwake`
    /// fail closed with [`IdleError::PrivilegedInhibitorScopeDenied`].
    #[expect(
        clippy::too_many_arguments,
        reason = "public inhibitor lease API preserves flat authorization and TTL arguments"
    )]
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
        let free_mask = !self.occupied_mask;
        if free_mask == 0 {
            return Err(IdleError::InhibitorTableFull);
        }
        let idx = free_mask.trailing_zeros() as usize;
        let bit = 1u32 << idx;
        let id = InhibitorLeaseId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        let expires_at_secs = now_secs.saturating_add(u64::from(ttl_secs));
        self.leases[idx] = Some(InhibitorLease {
            id,
            holder,
            scope,
            reason,
            acquired_secs: now_secs,
            expires_at_secs,
        });
        self.occupied_mask |= bit;
        if scope.blocks_display_sleep() {
            self.display_mask |= bit;
        }
        if matches!(holder, InhibitorHolder::HostSystem) {
            self.host_mask |= bit;
        }
        if expires_at_secs < self.min_expires_at {
            self.min_expires_at = expires_at_secs;
        }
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
        let mut mask = self.occupied_mask;
        let mut found = None;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(l) = self.leases[idx]
                && l.id == id
                && l.expires_at_secs > now_secs
            {
                found = Some(idx);
                break;
            }
        }
        let Some(idx) = found else {
            return Err(IdleError::UnknownLease(id.0));
        };
        let lease = self.leases[idx]
            .as_mut()
            .expect("occupied bit guarantees Some");
        if !matches!(caller, InhibitorHolder::HostSystem) && caller != lease.holder {
            return Err(IdleError::UnauthorizedLeaseControl);
        }
        let old_exp = lease.expires_at_secs;
        let new_exp = now_secs.saturating_add(u64::from(ttl_secs));
        lease.acquired_secs = now_secs;
        lease.expires_at_secs = new_exp;
        if new_exp < self.min_expires_at {
            self.min_expires_at = new_exp;
        } else if old_exp == self.min_expires_at && new_exp > old_exp {
            self.recompute_min_expires();
        }
        Ok(())
    }

    /// Releases a lease early (`HostSystem` or owning holder only).
    pub fn release(
        &mut self,
        caller: InhibitorHolder,
        id: InhibitorLeaseId,
    ) -> Result<(), IdleError> {
        let mut mask = self.occupied_mask;
        let mut found = None;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(l) = self.leases[idx]
                && l.id == id
            {
                found = Some((idx, l.holder, l.expires_at_secs));
                break;
            }
        }
        let Some((idx, owner, removed_exp)) = found else {
            return Err(IdleError::UnknownLease(id.0));
        };
        if !matches!(caller, InhibitorHolder::HostSystem) && caller != owner {
            return Err(IdleError::UnauthorizedLeaseControl);
        }
        let bit = 1u32 << idx;
        self.leases[idx] = None;
        self.occupied_mask &= !bit;
        self.display_mask &= !bit;
        self.host_mask &= !bit;
        if removed_exp == self.min_expires_at {
            self.recompute_min_expires();
        }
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
        let mut mask = if matches!(holder, InhibitorHolder::HostSystem) {
            self.occupied_mask & self.host_mask
        } else {
            self.occupied_mask & !self.host_mask
        };
        if mask == 0 {
            return Ok(0);
        }
        let mut removed = 0usize;
        let mut touched_min = false;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(l) = self.leases[idx]
                && l.holder == holder
            {
                if l.expires_at_secs == self.min_expires_at {
                    touched_min = true;
                }
                let bit = 1u32 << idx;
                self.leases[idx] = None;
                self.occupied_mask &= !bit;
                self.display_mask &= !bit;
                self.host_mask &= !bit;
                removed += 1;
            }
        }
        if touched_min {
            self.recompute_min_expires();
        }
        Ok(removed)
    }

    /// Reclaims all expired leases whose `expires_at_secs <= now_secs`.
    #[inline]
    pub fn prune_expired(&mut self, now_secs: u64) -> usize {
        if self.occupied_mask == 0 || now_secs < self.min_expires_at {
            return 0;
        }
        let mut mask = self.occupied_mask;
        let mut pruned = 0usize;
        let mut next_min = u64::MAX;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(l) = self.leases[idx] {
                if l.expires_at_secs <= now_secs {
                    let bit = 1u32 << idx;
                    self.leases[idx] = None;
                    self.occupied_mask &= !bit;
                    self.display_mask &= !bit;
                    self.host_mask &= !bit;
                    pruned += 1;
                } else if l.expires_at_secs < next_min {
                    next_min = l.expires_at_secs;
                }
            }
        }
        self.min_expires_at = next_min;
        self.total_expired = self.total_expired.saturating_add(pruned as u64);
        pruned
    }

    /// Evaluates active non-expired display & suspend inhibitions at `now_secs` with zero allocs.
    #[inline]
    pub fn effective_flags(&self, now_secs: u64, host_only: bool) -> (bool, bool, usize) {
        if self.occupied_mask == 0 {
            return (false, false, 0);
        }
        if now_secs < self.min_expires_at {
            let count = self.occupied_mask.count_ones() as usize;
            let eff = if host_only {
                self.occupied_mask & self.host_mask
            } else {
                self.occupied_mask
            };
            return ((eff & self.display_mask) != 0, eff != 0, count);
        }
        let mut display_inhibited = false;
        let mut suspend_inhibited = false;
        let mut count = 0usize;
        let mut mask = self.occupied_mask;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(lease) = self.leases[idx] {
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
        }
        (display_inhibited, suspend_inhibited, count)
    }

    /// Current occupied slot count.
    #[inline]
    pub const fn active_count(&self) -> usize {
        self.occupied_mask.count_ones() as usize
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
