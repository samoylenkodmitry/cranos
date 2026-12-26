#![forbid(unsafe_code)]
//! Effect-agnostic compositor scoped backdrop primitive, capability grants,
//! size-classed VRAM scratch budgeting, and protected-surface redaction contract.
//!
//! Enforces strict fail-closed isolation invariants for trusted-WGSL compositor
//! backdrop passes:
//! - Pass count capped at [`MAX_BACKDROP_PASSES`] (`<= 4`).
//! - Cumulative sampling margin across all passes capped at [`MAX_CUMULATIVE_MARGIN_PX`] (`<= 64 px`).
//! - Uniform parameter block capped at [`MAX_UNIFORM_BYTES`] (`<= 256 B`).
//! - Zero storage writes, zero atomics, zero queries, and zero CPU readback
//!   ([`BackdropEffectFlags`]).
//! - Per-app capability grants ([`BackdropGrantTable`]) required before any client may attach
//!   a backdrop effect.
//! - Size-classed VRAM scratch pool ([`BackdropScratchPool`]) enforcing per-surface, per-class,
//!   and cumulative global caps with deterministic reclamation on window close or client death.
//! - Unconditional opaque redaction color substitution over protected surfaces so protected
//!   pixels never leak into any backdrop sample or blur halo.

use alloc::vec::Vec;

use crate::focus_contract::HostWindowId;

/// Hard maximum number of passes permitted in one scoped backdrop effect chain.
pub const MAX_BACKDROP_PASSES: usize = 4;

/// Hard maximum cumulative spatial sampling margin (pixels) across all passes of one surface.
pub const MAX_CUMULATIVE_MARGIN_PX: u32 = 64;

/// Hard maximum uniform parameter block size (bytes) per scoped backdrop effect.
pub const MAX_UNIFORM_BYTES: usize = 256;

/// Maximum per-pass downscale shift (`0` = 1x, `1` = 1/2x, `2` = 1/4x).
pub const MAX_PASS_SCALE_SHIFT: u8 = 2;

/// Default per-surface VRAM scratch footprint ceiling (16 MiB).
pub const DEFAULT_PER_SURFACE_SCRATCH_CAP_BYTES: u64 = 16 << 20;

/// Default cumulative global VRAM scratch footprint ceiling across all clients (48 MiB).
pub const DEFAULT_GLOBAL_SCRATCH_CAP_BYTES: u64 = 48 << 20;

/// Default per-size-class slot ceilings (`Small`, `Medium`, `Large`, `XLarge`).
pub const DEFAULT_SCRATCH_CLASS_SLOT_CAPS: [usize; 4] = [16, 8, 4, 2];

/// Default opaque neutral substitution color used when a backdrop sampler overlaps
/// any protected surface or its sampling neighborhood.
pub const DEFAULT_PROTECTED_REDACTION_RGBA: [u8; 4] = [20, 24, 32, 255];

/// Trusted built-in shader digest for the compositor's separable box-frost backdrop pass.
pub const TRUSTED_FROST_BOX_DIGEST: u64 = 0x4352_4E53_4652_5354;

/// Opaque client/application identifier owning backdrop capability grants and scratch leases.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BackdropClientId(pub u64);

/// Declared shader-operation capabilities of a candidate trusted-WGSL backdrop effect.
///
/// The compositor scoped-backdrop primitive is strictly read-only over its scoped backdrop
/// texture; requesting any prohibited operation is rejected fail-closed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BackdropEffectFlags {
    pub storage_write: bool,
    pub atomics: bool,
    pub queries: bool,
    pub cpu_readback: bool,
}

impl BackdropEffectFlags {
    /// Read-only scoped-backdrop flags with every prohibited capability disabled.
    pub const READ_ONLY: Self = Self {
        storage_write: false,
        atomics: false,
        queries: false,
        cpu_readback: false,
    };

    /// Returns the first prohibited capability requested, or `None` when read-only.
    #[inline]
    pub const fn first_violation(self) -> Option<BackdropRejectReason> {
        if self.cpu_readback {
            Some(BackdropRejectReason::ReadbackDenied)
        } else if self.storage_write {
            Some(BackdropRejectReason::StorageWriteDenied)
        } else if self.atomics {
            Some(BackdropRejectReason::AtomicsDenied)
        } else if self.queries {
            Some(BackdropRejectReason::QueriesDenied)
        } else {
            None
        }
    }
}

/// Fixed VRAM scratch size classes charged to backdrop clients to cap fragmentation and footprint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ScratchSizeClass {
    /// Up to 256 KiB (tooltips, badges, small popovers).
    Small,
    /// Up to 2 MiB (dialogs, sidebars, medium overlays).
    Medium,
    /// Up to 8 MiB (1080p single-pass/half-res glass panels).
    Large,
    /// Up to 16 MiB (1080p ping-pong / 1440p full-window effects).
    XLarge,
}

impl ScratchSizeClass {
    /// Byte footprint charged for one allocation in this size class.
    #[inline]
    pub const fn class_bytes(self) -> u64 {
        match self {
            Self::Small => 256 << 10,
            Self::Medium => 2 << 20,
            Self::Large => 8 << 20,
            Self::XLarge => 16 << 20,
        }
    }

    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::Small => 0,
            Self::Medium => 1,
            Self::Large => 2,
            Self::XLarge => 3,
        }
    }

    /// Selects the smallest size class covering `bytes`, or `None` when `bytes` is 0 or > 16 MiB.
    #[inline]
    pub const fn for_bytes(bytes: u64) -> Option<Self> {
        if bytes == 0 {
            None
        } else if bytes <= Self::Small.class_bytes() {
            Some(Self::Small)
        } else if bytes <= Self::Medium.class_bytes() {
            Some(Self::Medium)
        } else if bytes <= Self::Large.class_bytes() {
            Some(Self::Large)
        } else if bytes <= Self::XLarge.class_bytes() {
            Some(Self::XLarge)
        } else {
            None
        }
    }
}

/// Fail-closed reason why a scoped backdrop effect request or scratch allocation was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackdropRejectReason {
    /// Application/client holds no active backdrop capability grant.
    CapabilityNotGranted,
    /// Effect declared zero passes.
    EmptyPassList,
    /// Effect exceeded [`MAX_BACKDROP_PASSES`] or the client grant pass ceiling.
    TooManyPasses { requested: usize, max: usize },
    /// Cumulative sampling margin exceeded [`MAX_CUMULATIVE_MARGIN_PX`] or the client grant cap.
    SamplingMarginExceeded { requested_px: u32, max_px: u32 },
    /// Uniform parameter block exceeded [`MAX_UNIFORM_BYTES`] (256 B).
    UniformBlockTooLarge {
        requested_bytes: usize,
        max_bytes: usize,
    },
    /// Effect requested CPU readback of the scoped backdrop texture.
    ReadbackDenied,
    /// Effect requested storage buffer or storage texture writes.
    StorageWriteDenied,
    /// Effect requested atomic operations.
    AtomicsDenied,
    /// Effect requested GPU queries (timestamp, occlusion, or pipeline statistics).
    QueriesDenied,
    /// Pass referenced an untrusted/zero shader digest.
    UntrustedShaderDigest,
    /// Pass declared an unsupported downscale shift (`> MAX_PASS_SCALE_SHIFT`).
    InvalidScaleShift { requested: u8, max: u8 },
    /// Surface or scratch dimensions were zero or overflowed footprint arithmetic.
    InvalidScratchExtent,
    /// Charged scratch size exceeded the per-surface or client grant cap.
    PerSurfaceScratchCapExceeded {
        requested_bytes: u64,
        cap_bytes: u64,
    },
    /// Charged scratch size exceeded the cumulative global VRAM scratch cap.
    GlobalScratchCapExceeded {
        requested_bytes: u64,
        available_bytes: u64,
        cap_bytes: u64,
    },
    /// Size-class bucket reached its configured concurrent allocation cap.
    SizeClassExhausted { class: ScratchSizeClass },
    /// Target window was not mapped in the active compositor scene.
    UnknownWindow,
}

/// Descriptor for one trusted-WGSL pass inside a scoped backdrop effect chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackdropPassSpec {
    /// Non-zero digest identifying a compositor-trusted WGSL backdrop shader stage.
    pub shader_digest: u64,
    /// Spatial sampling radius in pixels contributed by this pass.
    pub sampling_margin_px: u32,
    /// Intermediate target downscale shift (`0` = full, `1` = 1/2, `2` = 1/4).
    pub scale_shift: u8,
}

/// Candidate effect-agnostic scoped backdrop descriptor submitted by a client surface.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackdropEffectSpec {
    pub passes: Vec<BackdropPassSpec>,
    pub uniform_bytes: usize,
    pub flags: BackdropEffectFlags,
    /// Optional opaque RGB substitution color over protected surfaces (alpha forced to 255).
    pub protected_fallback_rgba: Option<[u8; 4]>,
}

impl BackdropEffectSpec {
    /// Builds the standard 2-pass separable box-frost pass list without heap allocation.
    pub const fn box_frost_passes(radius_px: u32) -> [BackdropPassSpec; 2] {
        [
            BackdropPassSpec {
                shader_digest: TRUSTED_FROST_BOX_DIGEST,
                sampling_margin_px: radius_px,
                scale_shift: 0,
            },
            BackdropPassSpec {
                shader_digest: TRUSTED_FROST_BOX_DIGEST ^ 1,
                sampling_margin_px: 0,
                scale_shift: 0,
            },
        ]
    }

    /// Builds a standard 2-pass separable box-frost backdrop effect of `radius` pixels.
    pub fn box_frost(radius_px: u32) -> Self {
        Self {
            passes: Self::box_frost_passes(radius_px).to_vec(),
            uniform_bytes: 32,
            flags: BackdropEffectFlags::READ_ONLY,
            protected_fallback_rgba: None,
        }
    }

    /// Returns a zero-allocation borrowed view of this backdrop descriptor.
    #[inline]
    pub fn as_ref(&self) -> BackdropEffectRef<'_> {
        BackdropEffectRef {
            passes: &self.passes,
            uniform_bytes: self.uniform_bytes,
            flags: self.flags,
            protected_fallback_rgba: self.protected_fallback_rgba,
        }
    }
}

/// Zero-allocation borrowed backdrop effect descriptor matching [`BackdropEffectSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackdropEffectRef<'a> {
    pub passes: &'a [BackdropPassSpec],
    pub uniform_bytes: usize,
    pub flags: BackdropEffectFlags,
    pub protected_fallback_rgba: Option<[u8; 4]>,
}

impl<'a> BackdropEffectRef<'a> {
    /// Builds a borrowed 2-pass separable box-frost descriptor backed by `passes`.
    #[inline]
    pub const fn box_frost(passes: &'a [BackdropPassSpec; 2]) -> Self {
        Self {
            passes,
            uniform_bytes: 32,
            flags: BackdropEffectFlags::READ_ONLY,
            protected_fallback_rgba: None,
        }
    }
}

/// Per-application capability grant permitting bounded scoped backdrop sampling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackdropGrant {
    pub client_id: BackdropClientId,
    pub max_passes: usize,
    pub max_margin_px: u32,
    pub max_scratch_bytes: u64,
}

impl BackdropGrant {
    /// Creates a grant using the compositor's standard hard ceilings.
    pub const fn standard(client_id: BackdropClientId) -> Self {
        Self {
            client_id,
            max_passes: MAX_BACKDROP_PASSES,
            max_margin_px: MAX_CUMULATIVE_MARGIN_PX,
            max_scratch_bytes: DEFAULT_PER_SURFACE_SCRATCH_CAP_BYTES,
        }
    }

    /// Clamps requested grant limits so no grant can ever exceed static security ceilings.
    #[inline]
    pub const fn clamped(self) -> Self {
        let max_passes = if self.max_passes > MAX_BACKDROP_PASSES {
            MAX_BACKDROP_PASSES
        } else {
            self.max_passes
        };
        let max_margin_px = if self.max_margin_px > MAX_CUMULATIVE_MARGIN_PX {
            MAX_CUMULATIVE_MARGIN_PX
        } else {
            self.max_margin_px
        };
        let max_scratch_bytes = if self.max_scratch_bytes > DEFAULT_PER_SURFACE_SCRATCH_CAP_BYTES {
            DEFAULT_PER_SURFACE_SCRATCH_CAP_BYTES
        } else {
            self.max_scratch_bytes
        };
        Self {
            client_id: self.client_id,
            max_passes,
            max_margin_px,
            max_scratch_bytes,
        }
    }
}

/// Proof-carrying validated scoped backdrop effect guaranteed to satisfy all static
/// pass-count, sampling-margin, uniform-size, read-only, and per-app grant limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidatedBackdropEffect {
    pass_count: u8,
    cumulative_margin_px: u32,
    uniform_bytes: u16,
    protected_fallback_rgba: [u8; 4],
    passes: [Option<BackdropPassSpec>; MAX_BACKDROP_PASSES],
}

impl ValidatedBackdropEffect {
    #[inline]
    pub const fn pass_count(&self) -> usize {
        self.pass_count as usize
    }

    #[inline]
    pub const fn cumulative_margin_px(&self) -> u32 {
        self.cumulative_margin_px
    }

    #[inline]
    pub const fn uniform_bytes(&self) -> usize {
        self.uniform_bytes as usize
    }

    #[inline]
    pub const fn protected_fallback_rgba(&self) -> [u8; 4] {
        self.protected_fallback_rgba
    }

    pub fn pass(&self, idx: usize) -> Option<BackdropPassSpec> {
        self.passes.get(idx).copied().flatten()
    }

    /// Computes the intermediate RGBA8 scratch bytes required for a surface of `width x height`.
    /// Single-pass effects need 1 scoped backdrop copy; multi-pass effects need up to 2 ping-pong
    /// buffers sized by each pass's validated downscale shift.
    pub fn required_scratch_bytes(&self, width: u32, height: u32) -> Option<u64> {
        if width == 0 || height == 0 {
            return None;
        }
        let margin = self.cumulative_margin_px;
        let padded_w = u64::from(width).checked_add(u64::from(margin).checked_mul(2)?)?;
        let padded_h = u64::from(height).checked_add(u64::from(margin).checked_mul(2)?)?;
        let mut max_a = 0u64;
        let mut max_b = 0u64;
        for pass in self.passes.iter().take(self.pass_count()).flatten() {
            let shift = u32::from(pass.scale_shift);
            let pw = padded_w.div_ceil(1u64 << shift).max(1);
            let ph = padded_h.div_ceil(1u64 << shift).max(1);
            let pitch = (pw.checked_mul(4)?).checked_next_multiple_of(256)?;
            let bytes = pitch.checked_mul(ph)?.checked_next_multiple_of(4096)?;
            if bytes >= max_a {
                max_b = max_a;
                max_a = bytes;
            } else if bytes > max_b {
                max_b = bytes;
            }
        }
        if self.pass_count() <= 1 {
            Some(max_a)
        } else {
            max_a.checked_add(max_b)
        }
    }
}

/// Validates a borrowed [`BackdropEffectRef`] against static ceilings and `grant` fail-closed.
pub fn validate_backdrop_effect_ref(
    spec: BackdropEffectRef<'_>,
    grant: BackdropGrant,
) -> Result<ValidatedBackdropEffect, BackdropRejectReason> {
    if let Some(violation) = spec.flags.first_violation() {
        return Err(violation);
    }
    let grant = grant.clamped();
    if spec.passes.is_empty() {
        return Err(BackdropRejectReason::EmptyPassList);
    }
    let max_passes = MAX_BACKDROP_PASSES.min(grant.max_passes);
    if spec.passes.len() > max_passes {
        return Err(BackdropRejectReason::TooManyPasses {
            requested: spec.passes.len(),
            max: max_passes,
        });
    }
    if spec.uniform_bytes > MAX_UNIFORM_BYTES {
        return Err(BackdropRejectReason::UniformBlockTooLarge {
            requested_bytes: spec.uniform_bytes,
            max_bytes: MAX_UNIFORM_BYTES,
        });
    }
    let max_margin = MAX_CUMULATIVE_MARGIN_PX.min(grant.max_margin_px);
    let mut cumulative_margin: u32 = 0;
    let mut passes = [None; MAX_BACKDROP_PASSES];
    for (idx, pass) in spec.passes.iter().enumerate() {
        if pass.shader_digest == 0 {
            return Err(BackdropRejectReason::UntrustedShaderDigest);
        }
        if pass.scale_shift > MAX_PASS_SCALE_SHIFT {
            return Err(BackdropRejectReason::InvalidScaleShift {
                requested: pass.scale_shift,
                max: MAX_PASS_SCALE_SHIFT,
            });
        }
        let next = cumulative_margin.saturating_add(pass.sampling_margin_px);
        if next > max_margin {
            return Err(BackdropRejectReason::SamplingMarginExceeded {
                requested_px: next,
                max_px: max_margin,
            });
        }
        cumulative_margin = next;
        passes[idx] = Some(*pass);
    }
    let mut fallback = spec
        .protected_fallback_rgba
        .unwrap_or(DEFAULT_PROTECTED_REDACTION_RGBA);
    // Protected redaction color MUST be fully opaque so underlying pixels never show through.
    fallback[3] = 255;
    Ok(ValidatedBackdropEffect {
        pass_count: spec.passes.len() as u8,
        cumulative_margin_px: cumulative_margin,
        uniform_bytes: spec.uniform_bytes as u16,
        protected_fallback_rgba: fallback,
        passes,
    })
}

/// Validates `spec` against both static security ceilings and `grant` (fail-closed).
pub fn validate_backdrop_effect(
    spec: &BackdropEffectSpec,
    grant: BackdropGrant,
) -> Result<ValidatedBackdropEffect, BackdropRejectReason> {
    validate_backdrop_effect_ref(spec.as_ref(), grant)
}

/// Registry of per-app scoped backdrop capability grants.
#[derive(Clone, Debug, Default)]
pub struct BackdropGrantTable {
    grants: Vec<BackdropGrant>,
}

impl BackdropGrantTable {
    pub const fn new() -> Self {
        Self { grants: Vec::new() }
    }

    /// Inserts or replaces a client's backdrop capability grant (clamped to static limits).
    pub fn grant(&mut self, grant: BackdropGrant) {
        let clamped = grant.clamped();
        if let Some(existing) = self
            .grants
            .iter_mut()
            .find(|g| g.client_id == clamped.client_id)
        {
            *existing = clamped;
        } else {
            self.grants.push(clamped);
        }
    }

    /// Revokes a client's backdrop capability grant. Returns `true` if a grant existed.
    pub fn revoke(&mut self, client_id: BackdropClientId) -> bool {
        let before = self.grants.len();
        self.grants.retain(|g| g.client_id != client_id);
        self.grants.len() != before
    }

    #[inline]
    pub fn get(&self, client_id: BackdropClientId) -> Option<BackdropGrant> {
        self.grants
            .iter()
            .copied()
            .find(|g| g.client_id == client_id)
    }

    #[inline]
    pub fn is_granted(&self, client_id: BackdropClientId) -> bool {
        self.get(client_id).is_some()
    }

    pub fn active_grant_count(&self) -> usize {
        self.grants.len()
    }

    pub fn grants(&self) -> &[BackdropGrant] {
        &self.grants
    }

    /// Validates a borrowed `spec` for `client_id` fail-closed without heap allocation.
    #[inline]
    pub fn validate_for_client_ref(
        &self,
        client_id: BackdropClientId,
        spec: BackdropEffectRef<'_>,
    ) -> Result<(ValidatedBackdropEffect, BackdropGrant), BackdropRejectReason> {
        let grant = self
            .get(client_id)
            .ok_or(BackdropRejectReason::CapabilityNotGranted)?;
        let validated = validate_backdrop_effect_ref(spec, grant)?;
        Ok((validated, grant))
    }

    /// Validates `spec` for `client_id` fail-closed: ungranted clients are always rejected.
    pub fn validate_for_client(
        &self,
        client_id: BackdropClientId,
        spec: &BackdropEffectSpec,
    ) -> Result<(ValidatedBackdropEffect, BackdropGrant), BackdropRejectReason> {
        self.validate_for_client_ref(client_id, spec.as_ref())
    }
}

/// Opaque, single-use handle representing a live size-classed VRAM scratch reservation.
#[derive(Debug, PartialEq, Eq)]
pub struct BackdropScratchLease {
    lease_id: u64,
    client_id: BackdropClientId,
    window_id: HostWindowId,
    class: ScratchSizeClass,
    charged_bytes: u64,
}

impl BackdropScratchLease {
    #[inline]
    pub const fn lease_id(&self) -> u64 {
        self.lease_id
    }

    #[inline]
    pub const fn client_id(&self) -> BackdropClientId {
        self.client_id
    }

    #[inline]
    pub const fn window_id(&self) -> HostWindowId {
        self.window_id
    }

    #[inline]
    pub const fn class(&self) -> ScratchSizeClass {
        self.class
    }

    #[inline]
    pub const fn charged_bytes(&self) -> u64 {
        self.charged_bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ScratchAllocation {
    lease_id: u64,
    client_id: BackdropClientId,
    window_id: HostWindowId,
    class: ScratchSizeClass,
    charged_bytes: u64,
}

/// Snapshot of live backdrop VRAM scratch accounting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BackdropScratchStats {
    pub used_bytes: u64,
    pub global_cap_bytes: u64,
    pub per_surface_cap_bytes: u64,
    pub peak_used_bytes: u64,
    pub live_leases: usize,
    pub class_used_slots: [usize; 4],
    pub total_allocs: u64,
    pub total_reclaims: u64,
    pub denied_allocs: u64,
    pub client_death_reclaims: u64,
}

/// Size-classed VRAM scratch budgeter enforcing per-surface, per-class, and cumulative
/// global footprint caps with guaranteed reclamation on window unmap or client death.
#[derive(Clone, Debug)]
pub struct BackdropScratchPool {
    global_cap_bytes: u64,
    per_surface_cap_bytes: u64,
    class_slot_caps: [usize; 4],
    next_lease_id: u64,
    live: Vec<ScratchAllocation>,
    used_bytes: u64,
    class_used_slots: [usize; 4],
    peak_used_bytes: u64,
    total_allocs: u64,
    total_reclaims: u64,
    denied_allocs: u64,
    client_death_reclaims: u64,
}

impl BackdropScratchPool {
    pub fn new(global_cap_bytes: u64, per_surface_cap_bytes: u64) -> Self {
        Self::with_class_caps(
            global_cap_bytes,
            per_surface_cap_bytes,
            DEFAULT_SCRATCH_CLASS_SLOT_CAPS,
        )
    }

    pub fn with_class_caps(
        global_cap_bytes: u64,
        per_surface_cap_bytes: u64,
        class_slot_caps: [usize; 4],
    ) -> Self {
        Self {
            global_cap_bytes,
            per_surface_cap_bytes,
            class_slot_caps,
            next_lease_id: 1,
            live: Vec::new(),
            used_bytes: 0,
            class_used_slots: [0; 4],
            peak_used_bytes: 0,
            total_allocs: 0,
            total_reclaims: 0,
            denied_allocs: 0,
            client_death_reclaims: 0,
        }
    }

    pub fn with_defaults() -> Self {
        Self::new(
            DEFAULT_GLOBAL_SCRATCH_CAP_BYTES,
            DEFAULT_PER_SURFACE_SCRATCH_CAP_BYTES,
        )
    }

    fn validate_scratch_request(
        &mut self,
        requested_bytes: u64,
        client_cap_bytes: u64,
    ) -> Result<(ScratchSizeClass, u64), BackdropRejectReason> {
        if requested_bytes == 0 {
            self.denied_allocs += 1;
            return Err(BackdropRejectReason::InvalidScratchExtent);
        }
        let effective_cap = self.per_surface_cap_bytes.min(client_cap_bytes);
        let Some(class) = ScratchSizeClass::for_bytes(requested_bytes) else {
            self.denied_allocs += 1;
            return Err(BackdropRejectReason::PerSurfaceScratchCapExceeded {
                requested_bytes,
                cap_bytes: effective_cap,
            });
        };
        let charged = class.class_bytes();
        if charged > effective_cap {
            self.denied_allocs += 1;
            return Err(BackdropRejectReason::PerSurfaceScratchCapExceeded {
                requested_bytes: charged,
                cap_bytes: effective_cap,
            });
        }
        let ci = class.index();
        if self.class_used_slots[ci] >= self.class_slot_caps[ci] {
            self.denied_allocs += 1;
            return Err(BackdropRejectReason::SizeClassExhausted { class });
        }
        let available = self.global_cap_bytes.saturating_sub(self.used_bytes);
        if charged > available {
            self.denied_allocs += 1;
            return Err(BackdropRejectReason::GlobalScratchCapExceeded {
                requested_bytes: charged,
                available_bytes: available,
                cap_bytes: self.global_cap_bytes,
            });
        }
        Ok((class, charged))
    }

    fn alloc_lease_id(&mut self) -> u64 {
        let lease_id = self.next_lease_id;
        self.next_lease_id = self.next_lease_id.wrapping_add(1).max(1);
        lease_id
    }

    fn commit_allocation(
        &mut self,
        alloc: ScratchAllocation,
        replace_idx: Option<usize>,
    ) -> BackdropScratchLease {
        match replace_idx {
            Some(idx) => {
                self.live[idx] = alloc;
                self.total_reclaims += 1;
            }
            None => self.live.push(alloc),
        }
        self.used_bytes = self.used_bytes.saturating_add(alloc.charged_bytes);
        self.class_used_slots[alloc.class.index()] += 1;
        if self.used_bytes > self.peak_used_bytes {
            self.peak_used_bytes = self.used_bytes;
        }
        self.total_allocs += 1;
        BackdropScratchLease {
            lease_id: alloc.lease_id,
            client_id: alloc.client_id,
            window_id: alloc.window_id,
            class: alloc.class,
            charged_bytes: alloc.charged_bytes,
        }
    }

    fn reclaim_matching(&mut self, mut matches: impl FnMut(&ScratchAllocation) -> bool) -> u64 {
        let mut freed = 0u64;
        let mut i = 0;
        while i < self.live.len() {
            if matches(&self.live[i]) {
                let removed = self.live.swap_remove(i);
                self.used_bytes = self.used_bytes.saturating_sub(removed.charged_bytes);
                self.class_used_slots[removed.class.index()] =
                    self.class_used_slots[removed.class.index()].saturating_sub(1);
                freed = freed.saturating_add(removed.charged_bytes);
                self.total_reclaims += 1;
            } else {
                i += 1;
            }
        }
        freed
    }

    /// Reserves a size-classed scratch slice for `(client_id, window_id)` fail-closed.
    pub fn acquire(
        &mut self,
        client_id: BackdropClientId,
        window_id: HostWindowId,
        requested_bytes: u64,
        client_cap_bytes: u64,
    ) -> Result<BackdropScratchLease, BackdropRejectReason> {
        let (class, charged_bytes) =
            self.validate_scratch_request(requested_bytes, client_cap_bytes)?;
        let lease_id = self.alloc_lease_id();
        Ok(self.commit_allocation(
            ScratchAllocation {
                lease_id,
                client_id,
                window_id,
                class,
                charged_bytes,
            },
            None,
        ))
    }

    /// Atomically replaces any prior scratch reservation owned by `window_id` with a new
    /// reservation sized for `requested_bytes`. If the replacement fails, the previous
    /// reservation remains intact.
    pub fn replace_window_reservation(
        &mut self,
        client_id: BackdropClientId,
        window_id: HostWindowId,
        requested_bytes: u64,
        client_cap_bytes: u64,
    ) -> Result<BackdropScratchLease, BackdropRejectReason> {
        // Credit an existing reservation first so in-place resize never double-counts its old slot.
        let existing_idx = self.live.iter().position(|a| a.window_id == window_id);
        let existing = existing_idx.map(|i| self.live[i]);
        if let Some(old) = existing {
            self.used_bytes = self.used_bytes.saturating_sub(old.charged_bytes);
            self.class_used_slots[old.class.index()] =
                self.class_used_slots[old.class.index()].saturating_sub(1);
        }
        match self.validate_scratch_request(requested_bytes, client_cap_bytes) {
            Ok((class, charged_bytes)) => {
                let lease_id = self.alloc_lease_id();
                Ok(self.commit_allocation(
                    ScratchAllocation {
                        lease_id,
                        client_id,
                        window_id,
                        class,
                        charged_bytes,
                    },
                    existing_idx,
                ))
            }
            Err(err) => {
                if let Some(old) = existing {
                    self.used_bytes = self.used_bytes.saturating_add(old.charged_bytes);
                    self.class_used_slots[old.class.index()] += 1;
                }
                Err(err)
            }
        }
    }

    /// Releases a single scratch lease cleanly.
    pub fn release(&mut self, lease: BackdropScratchLease) -> bool {
        let Some(pos) = self.live.iter().position(|a| a.lease_id == lease.lease_id) else {
            return false;
        };
        let removed = self.live.swap_remove(pos);
        self.used_bytes = self.used_bytes.saturating_sub(removed.charged_bytes);
        self.class_used_slots[removed.class.index()] =
            self.class_used_slots[removed.class.index()].saturating_sub(1);
        self.total_reclaims += 1;
        true
    }

    /// Reclaims every scratch allocation held by `window_id`, returning reclaimed bytes.
    pub fn reclaim_window(&mut self, window_id: HostWindowId) -> u64 {
        self.reclaim_matching(|a| a.window_id == window_id)
    }

    /// Reclaims 100% of VRAM scratch allocations owned by `client_id` (e.g. on client crash,
    /// exit, or capability revocation), returning the exact reclaimed byte count.
    pub fn reclaim_client(&mut self, client_id: BackdropClientId) -> u64 {
        let freed = self.reclaim_matching(|a| a.client_id == client_id);
        if freed > 0 {
            self.client_death_reclaims += 1;
        }
        freed
    }

    pub fn client_used_bytes(&self, client_id: BackdropClientId) -> u64 {
        self.live
            .iter()
            .filter(|a| a.client_id == client_id)
            .map(|a| a.charged_bytes)
            .sum()
    }

    pub fn stats(&self) -> BackdropScratchStats {
        BackdropScratchStats {
            used_bytes: self.used_bytes,
            global_cap_bytes: self.global_cap_bytes,
            per_surface_cap_bytes: self.per_surface_cap_bytes,
            peak_used_bytes: self.peak_used_bytes,
            live_leases: self.live.len(),
            class_used_slots: self.class_used_slots,
            total_allocs: self.total_allocs,
            total_reclaims: self.total_reclaims,
            denied_allocs: self.denied_allocs,
            client_death_reclaims: self.client_death_reclaims,
        }
    }
}
