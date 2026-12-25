#![forbid(unsafe_code)]
//! Multi-container Copy-on-Write shared snapshot page pool and demand-paging isolator
//! (`#1` / `#7` / `#274`).
//!
//! Enables `N` completely isolated Linux or Windows Zygote containers to fork instantaneously
//! from shared immutable NVMe base snapshots with zero upfront page duplication:
//! - Demand-loaded shared base pages are mapped read-only across all forks referencing a base
//!   snapshot and can be cleanly evicted via LRU under memory pressure, then reloaded transparently
//!   from NVMe on demand.
//! - First write to any shared page in a container triggers atomic Copy-on-Write allocation of a
//!   private 4 KiB host frame strictly owned by that fork (accounting 2 MiB -> 4 KiB huge-page
//!   splits without duplicating untouched sibling 4 KiB pages) and never mutates the shared base
//!   or any sibling fork.
//! - Enforces exact physical frame conservation (`shared + private + free == capacity`) across
//!   every operation and zero-leak reclamation on container teardown.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use sha2::{Digest, Sha256};

/// Protocol and telemetry version of the Copy-on-Write snapshot page pool.
pub const COW_POOL_VERSION: u32 = 1;
/// Standard 4 KiB guest and host page size in bytes.
pub const PAGE_SIZE_4K: usize = 4096;
/// Huge 2 MiB page size in bytes.
pub const PAGE_SIZE_2M: usize = 2 * 1024 * 1024;
/// Number of 4 KiB guest frames inside one 2 MiB huge-page region.
pub const PAGES_PER_2M: u64 = (PAGE_SIZE_2M / PAGE_SIZE_4K) as u64;
/// Maximum simultaneously registered immutable base snapshots.
pub const MAX_SNAPSHOT_BASES: usize = 32;
/// Maximum simultaneously active container forks across all bases.
pub const MAX_CONTAINER_FORKS: usize = 256;
/// Maximum physical frame pool capacity supported by the isolator.
pub const MAX_POOL_CAPACITY_FRAMES: usize = 1 << 20;
/// Maximum guest frames per registered base snapshot (1 TiB logical guest RAM).
pub const MAX_BASE_GFNS: u64 = 1 << 28;
/// Maximum entries in a snapshot's hot working-set prefetch manifest.
pub const MAX_HOT_WORKING_SET: usize = 4096;

const ZERO_HASH: [u8; 32] = [0u8; 32];

/// Unique non-zero identifier for an immutable NVMe-backed base snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SnapshotBaseId(pub u64);

/// Unique monotonic non-zero identifier for one isolated container fork (never reused).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContainerForkId(pub u64);

/// 4 KiB guest frame number inside a container's guest physical address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Gfn(pub u64);

impl Gfn {
    /// Returns the enclosing 2 MiB huge-page region index (`gfn / 512`).
    pub const fn huge_2m_index(self) -> u64 {
        self.0 / PAGES_PER_2M
    }

    /// Returns the 4 KiB subpage offset (`0..512`) inside the enclosing 2 MiB region.
    pub const fn subpage_index(self) -> u16 {
        (self.0 % PAGES_PER_2M) as u16
    }
}

/// Unique 1-based physical host frame identifier allocated from [`CowSnapshotPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HostFrameId(pub u64);

/// Guest page-table mapping granularity tracked for a container fork.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PageGranularity {
    /// Fine-grained 4 KiB page mapping (private CoW page, split huge region, or tail page).
    Page4KiB,
    /// Unsplit 2 MiB shared read-only huge-page mapping backed by immutable base snapshot pages.
    Page2MiB,
}

impl PageGranularity {
    /// Canonical granularity label string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Page4KiB => "4KiB",
            Self::Page2MiB => "2MiB",
        }
    }

    /// Number of 4 KiB base pages covered by this granularity.
    pub const fn page_count(self) -> u64 {
        match self {
            Self::Page4KiB => 1,
            Self::Page2MiB => PAGES_PER_2M,
        }
    }
}

/// Requested or granted memory access mode on a mapped guest frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AccessMode {
    /// Read-only access (valid on both shared base frames and private CoW frames).
    Read,
    /// Read-write access (valid exclusively on private CoW frames owned by the fork).
    Write,
}

impl AccessMode {
    /// Canonical lowercase access mode string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Write => "write",
        }
    }
}

/// Operating system family of an immutable Zygote base snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SnapshotGuestKind {
    /// Shared immutable Linux Zygote base snapshot.
    LinuxBase,
    /// Shared immutable Windows Zygote base snapshot.
    WindowsBase,
}

impl SnapshotGuestKind {
    /// Canonical lowercase guest kind string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LinuxBase => "linux_base",
            Self::WindowsBase => "windows_base",
        }
    }
}

/// Immutable manifest describing one shared NVMe base snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotBaseDescriptor {
    /// Unique non-zero snapshot base identifier.
    pub base_id: SnapshotBaseId,
    /// Guest OS family (`LinuxBase` or `WindowsBase`).
    pub guest_kind: SnapshotGuestKind,
    /// Total number of 4 KiB guest frames in this snapshot's guest physical address space.
    pub total_gfns: u64,
    /// Backing NVMe 4 KiB block count covering this snapshot (must be `>= total_gfns`).
    pub backing_nvme_blocks: u64,
    /// Ordered hot working-set GFNs eligible for bounded prefetching.
    pub hot_working_set: Vec<Gfn>,
    /// Non-zero SHA-256 integrity digest of the immutable base snapshot image.
    pub digest_sha256: [u8; 32],
}

impl SnapshotBaseDescriptor {
    /// Validates base ID, frame bounds, NVMe backing coverage, working-set uniqueness, and digest.
    pub fn validate(&self) -> Result<(), CowPoolError> {
        if self.base_id.0 == 0 {
            return Err(CowPoolError::InvalidDescriptor("base_id must be non-zero"));
        }
        if self.total_gfns == 0 || self.total_gfns > MAX_BASE_GFNS {
            return Err(CowPoolError::InvalidDescriptor(
                "total_gfns must be in 1..=MAX_BASE_GFNS",
            ));
        }
        if self.backing_nvme_blocks < self.total_gfns {
            return Err(CowPoolError::InvalidDescriptor(
                "backing_nvme_blocks must cover total_gfns",
            ));
        }
        if self.digest_sha256 == ZERO_HASH {
            return Err(CowPoolError::InvalidDescriptor(
                "digest_sha256 must be non-zero",
            ));
        }
        if self.hot_working_set.len() > MAX_HOT_WORKING_SET {
            return Err(CowPoolError::InvalidDescriptor(
                "hot_working_set exceeds MAX_HOT_WORKING_SET",
            ));
        }
        let mut seen = BTreeSet::new();
        for &gfn in &self.hot_working_set {
            if gfn.0 >= self.total_gfns {
                return Err(CowPoolError::GfnOutOfRange {
                    gfn,
                    total_gfns: self.total_gfns,
                });
            }
            if !seen.insert(gfn) {
                return Err(CowPoolError::InvalidDescriptor(
                    "duplicate GFN in hot_working_set",
                ));
            }
        }
        Ok(())
    }
}

/// Fail-closed error returned by [`CowSnapshotPool`] operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CowPoolError {
    /// Pool capacity was zero or exceeded [`MAX_POOL_CAPACITY_FRAMES`].
    InvalidCapacity,
    /// Snapshot base descriptor failed structural validation.
    InvalidDescriptor(&'static str),
    /// A base snapshot with the same [`SnapshotBaseId`] is already registered.
    DuplicateBase(SnapshotBaseId),
    /// Maximum registered snapshot base limit reached.
    BaseLimitExceeded,
    /// Referenced base snapshot is not registered.
    BaseNotFound(SnapshotBaseId),
    /// Attempted to unregister a base snapshot while active container forks still reference it.
    BaseStillReferenced {
        /// Referenced base snapshot identifier.
        base_id: SnapshotBaseId,
        /// Number of active container forks attached to this base.
        active_forks: usize,
    },
    /// Maximum active container fork limit reached.
    ForkLimitExceeded,
    /// Referenced container fork does not exist or has already been destroyed.
    ForkNotFound(ContainerForkId),
    /// Guest frame number is outside `[0 .. total_gfns)`.
    GfnOutOfRange {
        /// Faulting guest frame number.
        gfn: Gfn,
        /// Total valid guest frames in the snapshot.
        total_gfns: u64,
    },
    /// Physical frame pool has zero free frames and zero clean evictable shared base frames.
    PoolExhausted {
        /// Frames required for the requested operation.
        needed: usize,
        /// Currently free frames.
        free: usize,
        /// Currently evictable clean shared base frames.
        evictable: usize,
    },
    /// Backing NVMe demand-load failed cleanly without corrupting pool state.
    BackingStoreError(String),
    /// Slice write offset or length exceeded a 4 KiB page boundary.
    PageSliceOutOfBounds {
        /// Byte offset inside the 4 KiB page.
        offset: usize,
        /// Requested write length in bytes.
        len: usize,
    },
    /// Direct write access attempted against a shared read-only mapping without CoW fault resolution.
    AccessModeDenied {
        /// Guest frame number.
        gfn: Gfn,
        /// Denied access mode.
        mode: AccessMode,
    },
    /// Internal frame conservation check detected a structural mismatch.
    ConservationViolation(String),
}

impl CowPoolError {
    /// Stable machine-readable diagnostic error code.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::InvalidCapacity => "invalid_capacity",
            Self::InvalidDescriptor(_) => "invalid_descriptor",
            Self::DuplicateBase(_) => "duplicate_base",
            Self::BaseLimitExceeded => "base_limit_exceeded",
            Self::BaseNotFound(_) => "base_not_found",
            Self::BaseStillReferenced { .. } => "base_still_referenced",
            Self::ForkLimitExceeded => "fork_limit_exceeded",
            Self::ForkNotFound(_) => "fork_not_found",
            Self::GfnOutOfRange { .. } => "gfn_out_of_range",
            Self::PoolExhausted { .. } => "pool_exhausted",
            Self::BackingStoreError(_) => "backing_store_error",
            Self::PageSliceOutOfBounds { .. } => "page_slice_out_of_bounds",
            Self::AccessModeDenied { .. } => "access_mode_denied",
            Self::ConservationViolation(_) => "conservation_violation",
        }
    }
}

impl fmt::Display for CowPoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCapacity => {
                write!(
                    f,
                    "pool capacity must be in 1..={MAX_POOL_CAPACITY_FRAMES} frames"
                )
            }
            Self::InvalidDescriptor(msg) => write!(f, "invalid snapshot descriptor: {msg}"),
            Self::DuplicateBase(id) => write!(f, "snapshot base {} is already registered", id.0),
            Self::BaseLimitExceeded => {
                write!(f, "snapshot base limit ({MAX_SNAPSHOT_BASES}) reached")
            }
            Self::BaseNotFound(id) => write!(f, "snapshot base {} not found", id.0),
            Self::BaseStillReferenced {
                base_id,
                active_forks,
            } => write!(
                f,
                "cannot unregister snapshot base {}: {active_forks} active fork(s) still attached",
                base_id.0
            ),
            Self::ForkLimitExceeded => {
                write!(f, "container fork limit ({MAX_CONTAINER_FORKS}) reached")
            }
            Self::ForkNotFound(id) => write!(f, "container fork {} not found or destroyed", id.0),
            Self::GfnOutOfRange { gfn, total_gfns } => {
                write!(f, "GFN {} out of range (total_gfns={total_gfns})", gfn.0)
            }
            Self::PoolExhausted {
                needed,
                free,
                evictable,
            } => write!(
                f,
                "physical frame pool exhausted: needed={needed}, free={free}, evictable={evictable}"
            ),
            Self::BackingStoreError(msg) => write!(f, "NVMe backing store error: {msg}"),
            Self::PageSliceOutOfBounds { offset, len } => write!(
                f,
                "page slice [{}..+{}) exceeds {PAGE_SIZE_4K}-byte page",
                offset, len
            ),
            Self::AccessModeDenied { gfn, mode } => {
                write!(
                    f,
                    "{} access denied on shared read-only GFN {}",
                    mode.as_str(),
                    gfn.0
                )
            }
            Self::ConservationViolation(msg) => write!(f, "frame conservation violation: {msg}"),
        }
    }
}

/// Abstract immutable NVMe snapshot backing store supplying 4 KiB base pages on demand.
pub trait SnapshotBackingStore {
    /// Reads the exact 4 KiB immutable base snapshot page for `(base_id, gfn)` into `out`.
    fn read_base_page(
        &self,
        base_id: SnapshotBaseId,
        gfn: Gfn,
        out: &mut [u8; PAGE_SIZE_4K],
    ) -> Result<(), CowPoolError>;
}

/// Deterministic NVMe backing store generating collision-free verifiable 4 KiB base pages
/// without holding unmapped snapshot images in RAM.
#[derive(Clone, Debug, Default)]
pub struct DeterministicNvmeStore {
    overrides: BTreeMap<(SnapshotBaseId, Gfn), Vec<u8>>,
    fail_on: Option<(SnapshotBaseId, Gfn)>,
}

impl DeterministicNvmeStore {
    /// Creates a deterministic backing store with no explicit page overrides.
    pub const fn new() -> Self {
        Self {
            overrides: BTreeMap::new(),
            fail_on: None,
        }
    }

    /// Inserts an explicit 4 KiB page image override for `(base_id, gfn)`.
    pub fn insert_page(&mut self, base_id: SnapshotBaseId, gfn: Gfn, page: [u8; PAGE_SIZE_4K]) {
        self.overrides.insert((base_id, gfn), page.to_vec());
    }

    /// Arms a simulated NVMe I/O failure for one `(base_id, gfn)` demand load.
    pub fn set_fail_on(&mut self, target: Option<(SnapshotBaseId, Gfn)>) {
        self.fail_on = target;
    }

    /// Computes the deterministic canonical 4 KiB base page bytes for `(base_id, gfn)`.
    pub fn fill_deterministic_page(
        base_id: SnapshotBaseId,
        gfn: Gfn,
        out: &mut [u8; PAGE_SIZE_4K],
    ) {
        let mut seed = base_id.0.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ gfn.0.wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ 0x94D0_49BB_1331_11EB;
        let mut i = 0usize;
        while i < PAGE_SIZE_4K {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let word = seed ^ (seed >> 32);
            let bytes = word.to_le_bytes();
            out[i..i + 8].copy_from_slice(&bytes);
            i += 8;
        }
        // Stamp unmistakable base_id and gfn header words in the first 16 bytes for auditing.
        out[0..8].copy_from_slice(&base_id.0.to_le_bytes());
        out[8..16].copy_from_slice(&gfn.0.to_le_bytes());
    }
}

impl SnapshotBackingStore for DeterministicNvmeStore {
    fn read_base_page(
        &self,
        base_id: SnapshotBaseId,
        gfn: Gfn,
        out: &mut [u8; PAGE_SIZE_4K],
    ) -> Result<(), CowPoolError> {
        if self.fail_on == Some((base_id, gfn)) {
            return Err(CowPoolError::BackingStoreError(format!(
                "simulated NVMe read error on base={} gfn={}",
                base_id.0, gfn.0
            )));
        }
        if let Some(custom) = self.overrides.get(&(base_id, gfn))
            && custom.len() == PAGE_SIZE_4K
        {
            out.copy_from_slice(custom);
            return Ok(());
        }
        Self::fill_deterministic_page(base_id, gfn, out);
        Ok(())
    }
}

/// Outcome of resolving a read or write access for one `(fork_id, gfn)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedMapping {
    /// Owning container fork identifier.
    pub fork_id: ContainerForkId,
    /// Guest frame number resolved.
    pub gfn: Gfn,
    /// Physical host frame backing this guest frame.
    pub host_frame: HostFrameId,
    /// Active page-table granularity (`Page2MiB` unsplit shared base vs `Page4KiB`).
    pub granularity: PageGranularity,
    /// Effective access permission (`Read` for shared base, `Write` for private CoW).
    pub access: AccessMode,
    /// `true` when backed by an immutable read-only shared base frame.
    pub is_shared_base: bool,
    /// `true` when this call demand-loaded the base page from NVMe.
    pub demand_loaded_from_nvme: bool,
    /// `true` when this call performed a Copy-on-Write copy into a new private frame.
    pub triggered_cow_copy: bool,
    /// `true` when this write split a 2 MiB shared base region into 4 KiB granularity.
    pub triggered_huge_split: bool,
}

/// Summary returned by [`CowSnapshotPool::prefetch_working_set`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefetchReport {
    /// Working-set pages newly demand-loaded from NVMe into the shared base pool.
    pub loaded: usize,
    /// Working-set pages already resident in the shared base pool.
    pub already_resident: usize,
    /// Working-set pages skipped because no free frames remained without evicting active pages.
    pub skipped_no_free_frames: usize,
}

/// Summary returned by [`CowSnapshotPool::destroy_fork`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForkDestroyReport {
    /// Destroyed container fork identifier.
    pub fork_id: ContainerForkId,
    /// Base snapshot identifier this fork was attached to.
    pub base_id: SnapshotBaseId,
    /// Private CoW frames reclaimed back to the physical free list.
    pub reclaimed_private_frames: usize,
    /// Remaining active forks still attached to `base_id`.
    pub remaining_base_forks: usize,
}

/// Conservation and deduplication telemetry snapshot for [`CowSnapshotPool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CowPoolTelemetry {
    /// Total physical frame capacity managed by the pool.
    pub capacity_frames: usize,
    /// Resident clean shared base frames currently mapped read-only across forks.
    pub shared_resident_frames: usize,
    /// Resident dirty private CoW frames strictly owned by individual container forks.
    pub private_cow_frames: usize,
    /// Unallocated physical frames currently on the free list.
    pub free_frames: usize,
    /// Registered immutable base snapshots.
    pub registered_bases: usize,
    /// Currently active isolated container forks.
    pub active_forks: usize,
    /// Cumulative demand page loads served from NVMe backing storage.
    pub nvme_demand_loads: u64,
    /// Cumulative clean shared base frames evicted via LRU under memory pressure.
    pub clean_base_evictions: u64,
    /// Cumulative Copy-on-Write private frame allocations performed on guest writes.
    pub cow_copies: u64,
    /// Cumulative 2 MiB -> 4 KiB huge-page region splits performed on first region write.
    pub cow_splits: u64,
    /// Total logical resident frame mappings across all active forks (shared * forks + private).
    pub logical_mapped_frames: u64,
    /// Physical RAM savings in basis points (`0..=10_000`; `8000` = 80.00% RAM saved).
    pub dedup_savings_bps: u32,
    /// Deduplication ratio scaled by `100` (`500` = `5.00x` RAM reduction).
    pub dedup_ratio_x100: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FrameOwner {
    SharedBase {
        base_id: SnapshotBaseId,
        gfn: Gfn,
        last_touch_tick: u64,
    },
    PrivateCow {
        fork_id: ContainerForkId,
        base_id: SnapshotBaseId,
        gfn: Gfn,
    },
}

#[derive(Clone, Debug)]
struct FrameRecord {
    owner: FrameOwner,
    data: Vec<u8>,
}

#[derive(Clone, Debug)]
struct RegisteredBase {
    descriptor: SnapshotBaseDescriptor,
    active_forks: BTreeSet<ContainerForkId>,
    resident_gfns: BTreeSet<Gfn>,
}

#[derive(Clone, Debug)]
struct ContainerFork {
    fork_id: ContainerForkId,
    base_id: SnapshotBaseId,
    private_pages: BTreeMap<Gfn, HostFrameId>,
    split_huge_regions: BTreeSet<u64>,
}

/// Bounded physical frame pool isolating multi-container Copy-on-Write shared snapshot pages
/// with LRU clean-base eviction, NVMe demand paging, and strict physical frame conservation.
#[derive(Clone, Debug)]
pub struct CowSnapshotPool {
    capacity_frames: usize,
    free_list: Vec<HostFrameId>,
    frames: BTreeMap<HostFrameId, FrameRecord>,
    shared_index: BTreeMap<(SnapshotBaseId, Gfn), HostFrameId>,
    bases: BTreeMap<SnapshotBaseId, RegisteredBase>,
    forks: BTreeMap<ContainerForkId, ContainerFork>,
    next_fork_id: u64,
    lru_tick: u64,
    shared_resident_frames: usize,
    private_cow_frames: usize,
    nvme_demand_loads: u64,
    clean_base_evictions: u64,
    cow_copies: u64,
    cow_splits: u64,
}

impl CowSnapshotPool {
    /// Creates an empty physical frame pool with exact capacity `capacity_frames`.
    pub fn new(capacity_frames: usize) -> Result<Self, CowPoolError> {
        if capacity_frames == 0 || capacity_frames > MAX_POOL_CAPACITY_FRAMES {
            return Err(CowPoolError::InvalidCapacity);
        }
        let mut free_list = Vec::with_capacity(capacity_frames);
        for id in (1..=capacity_frames as u64).rev() {
            free_list.push(HostFrameId(id));
        }
        Ok(Self {
            capacity_frames,
            free_list,
            frames: BTreeMap::new(),
            shared_index: BTreeMap::new(),
            bases: BTreeMap::new(),
            forks: BTreeMap::new(),
            next_fork_id: 1,
            lru_tick: 1,
            shared_resident_frames: 0,
            private_cow_frames: 0,
            nvme_demand_loads: 0,
            clean_base_evictions: 0,
            cow_copies: 0,
            cow_splits: 0,
        })
    }

    /// Registers an immutable NVMe-backed base snapshot descriptor.
    pub fn register_base(&mut self, desc: SnapshotBaseDescriptor) -> Result<(), CowPoolError> {
        desc.validate()?;
        if self.bases.contains_key(&desc.base_id) {
            return Err(CowPoolError::DuplicateBase(desc.base_id));
        }
        if self.bases.len() >= MAX_SNAPSHOT_BASES {
            return Err(CowPoolError::BaseLimitExceeded);
        }
        let base_id = desc.base_id;
        self.bases.insert(
            base_id,
            RegisteredBase {
                descriptor: desc,
                active_forks: BTreeSet::new(),
                resident_gfns: BTreeSet::new(),
            },
        );
        Ok(())
    }

    /// Unregisters a base snapshot and reclaims all cached shared base frames for it.
    /// Fails closed with [`CowPoolError::BaseStillReferenced`] while any fork remains attached.
    pub fn unregister_base(&mut self, base_id: SnapshotBaseId) -> Result<usize, CowPoolError> {
        let Some(base) = self.bases.get(&base_id) else {
            return Err(CowPoolError::BaseNotFound(base_id));
        };
        if !base.active_forks.is_empty() {
            return Err(CowPoolError::BaseStillReferenced {
                base_id,
                active_forks: base.active_forks.len(),
            });
        }
        let removed = self.bases.remove(&base_id).unwrap();
        let mut reclaimed = 0usize;
        for gfn in removed.resident_gfns {
            if let Some(frame_id) = self.shared_index.remove(&(base_id, gfn)) {
                self.frames.remove(&frame_id);
                self.free_list.push(frame_id);
                self.shared_resident_frames = self.shared_resident_frames.saturating_sub(1);
                reclaimed += 1;
            }
        }
        Ok(reclaimed)
    }

    /// Instantaneously forks a new isolated container from `base_id` with `0` private pages
    /// (`100%` shared read-only base mapping).
    pub fn fork_from_base(
        &mut self,
        base_id: SnapshotBaseId,
    ) -> Result<ContainerForkId, CowPoolError> {
        if self.forks.len() >= MAX_CONTAINER_FORKS {
            return Err(CowPoolError::ForkLimitExceeded);
        }
        let Some(base) = self.bases.get_mut(&base_id) else {
            return Err(CowPoolError::BaseNotFound(base_id));
        };
        let fork_id = ContainerForkId(self.next_fork_id);
        self.next_fork_id = self.next_fork_id.saturating_add(1);
        base.active_forks.insert(fork_id);
        self.forks.insert(
            fork_id,
            ContainerFork {
                fork_id,
                base_id,
                private_pages: BTreeMap::new(),
                split_huge_regions: BTreeSet::new(),
            },
        );
        Ok(fork_id)
    }

    /// Returns the number of private CoW frames currently owned by `fork_id`.
    pub fn fork_private_frame_count(
        &self,
        fork_id: ContainerForkId,
    ) -> Result<usize, CowPoolError> {
        self.forks
            .get(&fork_id)
            .map(|f| f.private_pages.len())
            .ok_or(CowPoolError::ForkNotFound(fork_id))
    }

    /// Returns the number of 2 MiB huge-page regions split into 4 KiB granularity for `fork_id`.
    pub fn fork_split_region_count(&self, fork_id: ContainerForkId) -> Result<usize, CowPoolError> {
        self.forks
            .get(&fork_id)
            .map(|f| f.split_huge_regions.len())
            .ok_or(CowPoolError::ForkNotFound(fork_id))
    }

    /// Returns the active fork reference count attached to `base_id`.
    pub fn base_refcount(&self, base_id: SnapshotBaseId) -> Result<usize, CowPoolError> {
        self.bases
            .get(&base_id)
            .map(|b| b.active_forks.len())
            .ok_or(CowPoolError::BaseNotFound(base_id))
    }

    /// Bounded demand prefetch of `base_id`'s `hot_working_set` into the shared read-only cache.
    /// Consumes only currently free frames so prefetching never evicts active private pages.
    pub fn prefetch_working_set(
        &mut self,
        base_id: SnapshotBaseId,
        max_pages: usize,
        store: &dyn SnapshotBackingStore,
    ) -> Result<PrefetchReport, CowPoolError> {
        let gfns: Vec<Gfn> = self
            .bases
            .get(&base_id)
            .ok_or(CowPoolError::BaseNotFound(base_id))?
            .descriptor
            .hot_working_set
            .iter()
            .copied()
            .take(max_pages)
            .collect();
        let mut report = PrefetchReport::default();
        for gfn in gfns {
            if let Some(&frame_id) = self.shared_index.get(&(base_id, gfn)) {
                self.touch_shared_frame(frame_id);
                report.already_resident += 1;
                continue;
            }
            if self.free_list.is_empty() {
                report.skipped_no_free_frames += 1;
                continue;
            }
            let _ = self.demand_load_shared_base_page(base_id, gfn, store, false)?;
            report.loaded += 1;
        }
        Ok(report)
    }

    /// Checks whether `fork_id` currently holds direct mapping permission `mode` on `gfn`
    /// without mutating mappings (shared base frames fail closed on [`AccessMode::Write`]).
    pub fn enforce_access(
        &self,
        fork_id: ContainerForkId,
        gfn: Gfn,
        mode: AccessMode,
    ) -> Result<HostFrameId, CowPoolError> {
        let fork = self
            .forks
            .get(&fork_id)
            .ok_or(CowPoolError::ForkNotFound(fork_id))?;
        let base = self
            .bases
            .get(&fork.base_id)
            .ok_or(CowPoolError::BaseNotFound(fork.base_id))?;
        if gfn.0 >= base.descriptor.total_gfns {
            return Err(CowPoolError::GfnOutOfRange {
                gfn,
                total_gfns: base.descriptor.total_gfns,
            });
        }
        if let Some(&priv_frame) = fork.private_pages.get(&gfn) {
            return Ok(priv_frame);
        }
        if mode == AccessMode::Write {
            return Err(CowPoolError::AccessModeDenied { gfn, mode });
        }
        self.shared_index
            .get(&(fork.base_id, gfn))
            .copied()
            .ok_or(CowPoolError::AccessModeDenied { gfn, mode })
    }

    /// Resolves a guest read on `(fork_id, gfn)`:
    /// - Returns the fork's private CoW frame if already split.
    /// - Otherwise returns the resident shared read-only base frame, demand-loading from NVMe
    ///   (and cleanly evicting the LRU unmodified base frame if needed) when absent.
    pub fn resolve_read(
        &mut self,
        fork_id: ContainerForkId,
        gfn: Gfn,
        store: &dyn SnapshotBackingStore,
    ) -> Result<ResolvedMapping, CowPoolError> {
        let (base_id, total_gfns, existing_priv, region_split) =
            self.lookup_fork_gfn(fork_id, gfn)?;
        if let Some(frame_id) = existing_priv {
            return Ok(ResolvedMapping {
                fork_id,
                gfn,
                host_frame: frame_id,
                granularity: PageGranularity::Page4KiB,
                access: AccessMode::Write,
                is_shared_base: false,
                demand_loaded_from_nvme: false,
                triggered_cow_copy: false,
                triggered_huge_split: false,
            });
        }

        let (frame_id, demand_loaded) =
            if let Some(&shared_id) = self.shared_index.get(&(base_id, gfn)) {
                self.touch_shared_frame(shared_id);
                (shared_id, false)
            } else {
                let loaded = self.demand_load_shared_base_page(base_id, gfn, store, true)?;
                (loaded, true)
            };

        let granularity = shared_granularity(gfn, total_gfns, region_split);
        Ok(ResolvedMapping {
            fork_id,
            gfn,
            host_frame: frame_id,
            granularity,
            access: AccessMode::Read,
            is_shared_base: true,
            demand_loaded_from_nvme: demand_loaded,
            triggered_cow_copy: false,
            triggered_huge_split: false,
        })
    }

    /// Resolves a guest read and returns both the mapping metadata and an exact 4 KiB page copy.
    pub fn read_page(
        &mut self,
        fork_id: ContainerForkId,
        gfn: Gfn,
        store: &dyn SnapshotBackingStore,
    ) -> Result<(ResolvedMapping, Vec<u8>), CowPoolError> {
        let mapping = self.resolve_read(fork_id, gfn, store)?;
        let bytes = self
            .frames
            .get(&mapping.host_frame)
            .ok_or_else(|| {
                CowPoolError::ConservationViolation(String::from("resolved frame missing"))
            })?
            .data
            .clone();
        Ok((mapping, bytes))
    }

    /// Resolves a guest write on `(fork_id, gfn)` with atomic Copy-on-Write isolation:
    /// - If `fork_id` already owns a private CoW frame for `gfn`, returns it immediately.
    /// - Otherwise allocates a private 4 KiB frame (evicting only clean LRU shared base frames if
    ///   needed, NEVER private CoW frames), copies the exact immutable base content, records any
    ///   2 MiB -> 4 KiB huge-page split, and maps the private frame read-write for `fork_id` only.
    pub fn resolve_write(
        &mut self,
        fork_id: ContainerForkId,
        gfn: Gfn,
        store: &dyn SnapshotBackingStore,
    ) -> Result<ResolvedMapping, CowPoolError> {
        let (base_id, total_gfns, existing_priv, region_split) =
            self.lookup_fork_gfn(fork_id, gfn)?;
        if let Some(frame_id) = existing_priv {
            return Ok(ResolvedMapping {
                fork_id,
                gfn,
                host_frame: frame_id,
                granularity: PageGranularity::Page4KiB,
                access: AccessMode::Write,
                is_shared_base: false,
                demand_loaded_from_nvme: false,
                triggered_cow_copy: false,
                triggered_huge_split: false,
            });
        }

        // First obtain the exact 4 KiB base image without mutating pool state if NVMe fails or
        // pool is exhausted with zero evictable clean base frames.
        let mut page_copy = [0u8; PAGE_SIZE_4K];
        let existing_shared = self.shared_index.get(&(base_id, gfn)).copied();
        let demand_loaded = if let Some(shared_id) = existing_shared {
            if self.free_list.is_empty() && self.shared_resident_frames == 0 {
                return Err(CowPoolError::PoolExhausted {
                    needed: 1,
                    free: 0,
                    evictable: 0,
                });
            }
            let src = self.frames.get(&shared_id).ok_or_else(|| {
                CowPoolError::ConservationViolation(String::from("shared index dangling frame"))
            })?;
            page_copy.copy_from_slice(&src.data);
            false
        } else {
            if self.free_list.is_empty() && self.shared_resident_frames == 0 {
                return Err(CowPoolError::PoolExhausted {
                    needed: 1,
                    free: 0,
                    evictable: 0,
                });
            }
            store.read_base_page(base_id, gfn, &mut page_copy)?;
            true
        };

        // Allocate private frame: prefer free list, otherwise evict LRU clean shared base frame
        // (preferring a frame other than `existing_shared` so sibling forks keep it cached).
        let priv_frame = self.allocate_frame_with_lru_eviction(existing_shared)?;
        if let Some(shared_id) = existing_shared
            && self.frames.contains_key(&shared_id)
        {
            self.touch_shared_frame(shared_id);
        }
        if demand_loaded {
            self.nvme_demand_loads += 1;
        }

        self.frames.insert(
            priv_frame,
            FrameRecord {
                owner: FrameOwner::PrivateCow {
                    fork_id,
                    base_id,
                    gfn,
                },
                data: page_copy.to_vec(),
            },
        );
        self.private_cow_frames += 1;
        self.cow_copies += 1;

        let region_idx = gfn.huge_2m_index();
        let was_full_huge_region = !region_split && is_full_2m_region(region_idx, total_gfns);
        let fork = self.forks.get_mut(&fork_id).unwrap();
        fork.private_pages.insert(gfn, priv_frame);
        let triggered_huge_split =
            if was_full_huge_region && fork.split_huge_regions.insert(region_idx) {
                self.cow_splits += 1;
                true
            } else {
                false
            };

        Ok(ResolvedMapping {
            fork_id,
            gfn,
            host_frame: priv_frame,
            granularity: PageGranularity::Page4KiB,
            access: AccessMode::Write,
            is_shared_base: false,
            demand_loaded_from_nvme: demand_loaded,
            triggered_cow_copy: true,
            triggered_huge_split,
        })
    }

    /// Writes `data` at `offset` inside `fork_id`'s private CoW page for `gfn`, triggering atomic
    /// Copy-on-Write if needed while leaving the shared base and all sibling forks untouched.
    pub fn write_page_slice(
        &mut self,
        fork_id: ContainerForkId,
        gfn: Gfn,
        offset: usize,
        data: &[u8],
        store: &dyn SnapshotBackingStore,
    ) -> Result<ResolvedMapping, CowPoolError> {
        let end = offset
            .checked_add(data.len())
            .filter(|&e| e <= PAGE_SIZE_4K)
            .ok_or(CowPoolError::PageSliceOutOfBounds {
                offset,
                len: data.len(),
            })?;
        let mapping = self.resolve_write(fork_id, gfn, store)?;
        let record = self.frames.get_mut(&mapping.host_frame).ok_or_else(|| {
            CowPoolError::ConservationViolation(String::from("private CoW frame missing"))
        })?;
        record.data[offset..end].copy_from_slice(data);
        Ok(mapping)
    }

    /// Destroys `fork_id`, immediately reclaiming 100% of its private CoW frames back to the
    /// physical free list and decrementing its base snapshot reference count.
    pub fn destroy_fork(
        &mut self,
        fork_id: ContainerForkId,
    ) -> Result<ForkDestroyReport, CowPoolError> {
        let fork = self
            .forks
            .remove(&fork_id)
            .ok_or(CowPoolError::ForkNotFound(fork_id))?;
        let mut reclaimed = 0usize;
        for (_, frame_id) in fork.private_pages {
            self.frames.remove(&frame_id);
            self.free_list.push(frame_id);
            self.private_cow_frames = self.private_cow_frames.saturating_sub(1);
            reclaimed += 1;
        }
        let remaining_base_forks = if let Some(base) = self.bases.get_mut(&fork.base_id) {
            base.active_forks.remove(&fork.fork_id);
            base.active_forks.len()
        } else {
            0
        };
        Ok(ForkDestroyReport {
            fork_id,
            base_id: fork.base_id,
            reclaimed_private_frames: reclaimed,
            remaining_base_forks,
        })
    }

    /// Returns a live conservation and deduplication telemetry snapshot.
    pub fn telemetry(&self) -> CowPoolTelemetry {
        let mut logical_mapped_frames = 0u64;
        for fork in self.forks.values() {
            let priv_count = fork.private_pages.len() as u64;
            let shared_visible = self.bases.get(&fork.base_id).map_or(0u64, |b| {
                let mut count = 0u64;
                for &gfn in &b.resident_gfns {
                    if !fork.private_pages.contains_key(&gfn) {
                        count += 1;
                    }
                }
                count
            });
            logical_mapped_frames = logical_mapped_frames
                .saturating_add(priv_count)
                .saturating_add(shared_visible);
        }
        let physical_used = (self.shared_resident_frames + self.private_cow_frames) as u64;
        let saved = logical_mapped_frames.saturating_sub(physical_used);
        let dedup_savings_bps = saved
            .saturating_mul(10_000)
            .checked_div(logical_mapped_frames)
            .unwrap_or(0) as u32;
        let dedup_ratio_x100 = logical_mapped_frames
            .saturating_mul(100)
            .checked_div(physical_used)
            .unwrap_or(100) as u32;
        CowPoolTelemetry {
            capacity_frames: self.capacity_frames,
            shared_resident_frames: self.shared_resident_frames,
            private_cow_frames: self.private_cow_frames,
            free_frames: self.free_list.len(),
            registered_bases: self.bases.len(),
            active_forks: self.forks.len(),
            nvme_demand_loads: self.nvme_demand_loads,
            clean_base_evictions: self.clean_base_evictions,
            cow_copies: self.cow_copies,
            cow_splits: self.cow_splits,
            logical_mapped_frames,
            dedup_savings_bps,
            dedup_ratio_x100,
        }
    }

    /// Exhaustively verifies exact physical frame conservation, ownership disjointness,
    /// index consistency, and base reference-count accuracy.
    pub fn verify_conservation(&self) -> Result<(), CowPoolError> {
        let free = self.free_list.len();
        let total = self.shared_resident_frames + self.private_cow_frames + free;
        if total != self.capacity_frames {
            return Err(CowPoolError::ConservationViolation(format!(
                "shared({}) + private({}) + free({}) = {} != capacity({})",
                self.shared_resident_frames,
                self.private_cow_frames,
                free,
                total,
                self.capacity_frames
            )));
        }
        if self.frames.len() != self.shared_resident_frames + self.private_cow_frames {
            return Err(CowPoolError::ConservationViolation(format!(
                "frames map len {} != resident {}",
                self.frames.len(),
                self.shared_resident_frames + self.private_cow_frames
            )));
        }
        let mut seen_frames = BTreeSet::new();
        for &fid in &self.free_list {
            if fid.0 == 0 || fid.0 > self.capacity_frames as u64 {
                return Err(CowPoolError::ConservationViolation(format!(
                    "free_list contains out-of-range frame {}",
                    fid.0
                )));
            }
            if !seen_frames.insert(fid) {
                return Err(CowPoolError::ConservationViolation(format!(
                    "duplicate free frame {}",
                    fid.0
                )));
            }
        }
        let mut counted_shared = 0usize;
        let mut counted_private = 0usize;
        for (&fid, rec) in &self.frames {
            if fid.0 == 0 || fid.0 > self.capacity_frames as u64 {
                return Err(CowPoolError::ConservationViolation(format!(
                    "active frame {} out of range",
                    fid.0
                )));
            }
            if !seen_frames.insert(fid) {
                return Err(CowPoolError::ConservationViolation(format!(
                    "frame {} appears in both free list and active map",
                    fid.0
                )));
            }
            if rec.data.len() != PAGE_SIZE_4K {
                return Err(CowPoolError::ConservationViolation(format!(
                    "frame {} data len {} != {PAGE_SIZE_4K}",
                    fid.0,
                    rec.data.len()
                )));
            }
            match rec.owner {
                FrameOwner::SharedBase { base_id, gfn, .. } => {
                    counted_shared += 1;
                    if self.shared_index.get(&(base_id, gfn)) != Some(&fid) {
                        return Err(CowPoolError::ConservationViolation(format!(
                            "shared_index mismatch for base={} gfn={}",
                            base_id.0, gfn.0
                        )));
                    }
                    let Some(base) = self.bases.get(&base_id) else {
                        return Err(CowPoolError::ConservationViolation(format!(
                            "shared frame {} references unregistered base {}",
                            fid.0, base_id.0
                        )));
                    };
                    if !base.resident_gfns.contains(&gfn) {
                        return Err(CowPoolError::ConservationViolation(format!(
                            "base {} resident_gfns missing gfn {}",
                            base_id.0, gfn.0
                        )));
                    }
                }
                FrameOwner::PrivateCow {
                    fork_id,
                    base_id,
                    gfn,
                } => {
                    counted_private += 1;
                    let Some(fork) = self.forks.get(&fork_id) else {
                        return Err(CowPoolError::ConservationViolation(format!(
                            "private frame {} owned by missing fork {}",
                            fid.0, fork_id.0
                        )));
                    };
                    if fork.base_id != base_id || fork.private_pages.get(&gfn) != Some(&fid) {
                        return Err(CowPoolError::ConservationViolation(format!(
                            "private frame {} ownership mismatch for fork {} gfn {}",
                            fid.0, fork_id.0, gfn.0
                        )));
                    }
                }
            }
        }
        if seen_frames.len() != self.capacity_frames
            || counted_shared != self.shared_resident_frames
            || counted_private != self.private_cow_frames
            || self.shared_index.len() != self.shared_resident_frames
        {
            return Err(CowPoolError::ConservationViolation(String::from(
                "frame inventory counts disagree with capacity",
            )));
        }
        for (&base_id, base) in &self.bases {
            for &fork_id in &base.active_forks {
                let Some(fork) = self.forks.get(&fork_id) else {
                    return Err(CowPoolError::ConservationViolation(format!(
                        "base {} tracks missing fork {}",
                        base_id.0, fork_id.0
                    )));
                };
                if fork.base_id != base_id {
                    return Err(CowPoolError::ConservationViolation(format!(
                        "fork {} base mismatch",
                        fork_id.0
                    )));
                }
            }
        }
        Ok(())
    }

    fn lookup_fork_gfn(
        &self,
        fork_id: ContainerForkId,
        gfn: Gfn,
    ) -> Result<(SnapshotBaseId, u64, Option<HostFrameId>, bool), CowPoolError> {
        let fork = self
            .forks
            .get(&fork_id)
            .ok_or(CowPoolError::ForkNotFound(fork_id))?;
        let base = self
            .bases
            .get(&fork.base_id)
            .ok_or(CowPoolError::BaseNotFound(fork.base_id))?;
        let total_gfns = base.descriptor.total_gfns;
        if gfn.0 >= total_gfns {
            return Err(CowPoolError::GfnOutOfRange { gfn, total_gfns });
        }
        let existing_priv = fork.private_pages.get(&gfn).copied();
        let region_split = fork.split_huge_regions.contains(&gfn.huge_2m_index());
        Ok((fork.base_id, total_gfns, existing_priv, region_split))
    }

    fn next_tick(&mut self) -> u64 {
        let t = self.lru_tick;
        self.lru_tick = self.lru_tick.saturating_add(1);
        t
    }

    fn touch_shared_frame(&mut self, frame_id: HostFrameId) {
        let tick = self.next_tick();
        if let Some(rec) = self.frames.get_mut(&frame_id)
            && let FrameOwner::SharedBase {
                last_touch_tick, ..
            } = &mut rec.owner
        {
            *last_touch_tick = tick;
        }
    }

    fn allocate_frame_with_lru_eviction(
        &mut self,
        prefer_keep: Option<HostFrameId>,
    ) -> Result<HostFrameId, CowPoolError> {
        if let Some(fid) = self.free_list.pop() {
            return Ok(fid);
        }
        if self.shared_resident_frames == 0 {
            return Err(CowPoolError::PoolExhausted {
                needed: 1,
                free: 0,
                evictable: 0,
            });
        }
        // Choose the least-recently-used clean shared base frame (preferring one other than
        // `prefer_keep`, falling back to `prefer_keep` only if it is the sole evictable frame).
        let mut best_other: Option<(u64, HostFrameId, SnapshotBaseId, Gfn)> = None;
        let mut best_fallback: Option<(u64, HostFrameId, SnapshotBaseId, Gfn)> = None;
        for (&fid, rec) in &self.frames {
            if let FrameOwner::SharedBase {
                base_id,
                gfn,
                last_touch_tick,
            } = rec.owner
            {
                let cand = (last_touch_tick, fid, base_id, gfn);
                if Some(fid) == prefer_keep {
                    best_fallback = Some(cand);
                } else if best_other.is_none_or(|cur| cand.0 < cur.0) {
                    best_other = Some(cand);
                }
            }
        }
        let Some((_, victim_fid, victim_base, victim_gfn)) = best_other.or(best_fallback) else {
            return Err(CowPoolError::PoolExhausted {
                needed: 1,
                free: 0,
                evictable: 0,
            });
        };
        self.shared_index.remove(&(victim_base, victim_gfn));
        if let Some(base) = self.bases.get_mut(&victim_base) {
            base.resident_gfns.remove(&victim_gfn);
        }
        self.frames.remove(&victim_fid);
        self.shared_resident_frames = self.shared_resident_frames.saturating_sub(1);
        self.clean_base_evictions += 1;
        Ok(victim_fid)
    }

    fn demand_load_shared_base_page(
        &mut self,
        base_id: SnapshotBaseId,
        gfn: Gfn,
        store: &dyn SnapshotBackingStore,
        allow_evict: bool,
    ) -> Result<HostFrameId, CowPoolError> {
        if self.free_list.is_empty() && (!allow_evict || self.shared_resident_frames == 0) {
            return Err(CowPoolError::PoolExhausted {
                needed: 1,
                free: 0,
                evictable: if allow_evict {
                    self.shared_resident_frames
                } else {
                    0
                },
            });
        }
        let mut buf = [0u8; PAGE_SIZE_4K];
        store.read_base_page(base_id, gfn, &mut buf)?;
        let fid = if allow_evict {
            self.allocate_frame_with_lru_eviction(None)?
        } else {
            self.free_list.pop().ok_or(CowPoolError::PoolExhausted {
                needed: 1,
                free: 0,
                evictable: 0,
            })?
        };
        let tick = self.next_tick();
        self.frames.insert(
            fid,
            FrameRecord {
                owner: FrameOwner::SharedBase {
                    base_id,
                    gfn,
                    last_touch_tick: tick,
                },
                data: buf.to_vec(),
            },
        );
        self.shared_index.insert((base_id, gfn), fid);
        if let Some(base) = self.bases.get_mut(&base_id) {
            base.resident_gfns.insert(gfn);
        }
        self.shared_resident_frames += 1;
        self.nvme_demand_loads += 1;
        Ok(fid)
    }
}

/// Summary produced by [`run_selftest`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CowPoolSelftestReport {
    /// Physical pool capacity exercised during the self-test.
    pub capacity_frames: usize,
    /// Total Linux container forks tested concurrently.
    pub linux_forks_tested: usize,
    /// Total Windows container forks tested concurrently.
    pub windows_forks_tested: usize,
    /// Peak deduplication ratio scaled by `100` (`500` = `5.00x`).
    pub peak_dedup_ratio_x100: u32,
    /// Peak RAM savings in basis points (`0..=10_000`).
    pub peak_dedup_savings_bps: u32,
    /// Total Copy-on-Write private frame copies performed.
    pub cow_copies: u64,
    /// Total 2 MiB -> 4 KiB huge-page splits performed.
    pub cow_splits: u64,
    /// Total clean shared base frames evicted via LRU under pressure.
    pub clean_base_evictions: u64,
    /// Total NVMe demand page loads executed.
    pub nvme_demand_loads: u64,
    /// Unauthorized or cross-container isolation probes blocked fail-closed.
    pub blocked_invalid_probes: u64,
    /// Leaked frames remaining after full teardown (must be `0`).
    pub leaked_frames: usize,
    /// Whether exact frame conservation held at every step.
    pub conservation_verified: bool,
}

/// Runs a deterministic end-to-end multi-container CoW isolation, deduplication, LRU eviction,
/// NVMe demand-reload, and zero-leak teardown self-test suitable for host tests and live kernel
/// `POST /vm/cow-pool/selftest` verification.
pub fn run_selftest() -> Result<CowPoolSelftestReport, CowPoolError> {
    let capacity = 96usize;
    let mut pool = CowSnapshotPool::new(capacity)?;
    let store = DeterministicNvmeStore::new();

    let linux_base = SnapshotBaseId(1);
    let win_base = SnapshotBaseId(2);
    let linux_hot: Vec<Gfn> = (0..32).map(Gfn).collect();
    let win_hot: Vec<Gfn> = (0..16).map(Gfn).collect();

    pool.register_base(SnapshotBaseDescriptor {
        base_id: linux_base,
        guest_kind: SnapshotGuestKind::LinuxBase,
        total_gfns: PAGES_PER_2M * 4,
        backing_nvme_blocks: PAGES_PER_2M * 4,
        hot_working_set: linux_hot,
        digest_sha256: Sha256::digest(b"cranos-linux-zygote-base-v1").into(),
    })?;
    pool.register_base(SnapshotBaseDescriptor {
        base_id: win_base,
        guest_kind: SnapshotGuestKind::WindowsBase,
        total_gfns: PAGES_PER_2M * 4,
        backing_nvme_blocks: PAGES_PER_2M * 4,
        hot_working_set: win_hot,
        digest_sha256: Sha256::digest(b"cranos-windows-zygote-base-v1").into(),
    })?;

    pool.prefetch_working_set(linux_base, 32, &store)?;
    pool.prefetch_working_set(win_base, 16, &store)?;

    let mut linux_forks = Vec::with_capacity(8);
    for _ in 0..8 {
        let fid = pool.fork_from_base(linux_base)?;
        if pool.fork_private_frame_count(fid)? != 0 {
            return Err(CowPoolError::ConservationViolation(String::from(
                "new fork had non-zero private pages",
            )));
        }
        linux_forks.push(fid);
    }
    let mut win_forks = Vec::with_capacity(4);
    for _ in 0..4 {
        win_forks.push(pool.fork_from_base(win_base)?);
    }

    // Write unique tags into each fork on GFN 0 and verify 2 MiB -> 4 KiB split + isolation.
    for (idx, &fid) in linux_forks.iter().enumerate() {
        let tag = [0xA0u8.wrapping_add(idx as u8); 16];
        let m = pool.write_page_slice(fid, Gfn(0), 64, &tag, &store)?;
        if !m.triggered_cow_copy
            || !m.triggered_huge_split
            || m.granularity != PageGranularity::Page4KiB
        {
            return Err(CowPoolError::ConservationViolation(String::from(
                "expected CoW copy and 2 MiB split on first write",
            )));
        }
    }
    for (idx, &fid) in win_forks.iter().enumerate() {
        let tag = [0xC0u8.wrapping_add(idx as u8); 16];
        pool.write_page_slice(fid, Gfn(0), 64, &tag, &store)?;
    }

    // Verify byte-exact isolation on both written GFN 0 and untouched shared sibling GFN 1.
    let mut expected_linux_gfn1 = [0u8; PAGE_SIZE_4K];
    DeterministicNvmeStore::fill_deterministic_page(linux_base, Gfn(1), &mut expected_linux_gfn1);
    for (idx, &fid) in linux_forks.iter().enumerate() {
        let (_, page0) = pool.read_page(fid, Gfn(0), &store)?;
        if page0[64..80] != [0xA0u8.wrapping_add(idx as u8); 16] {
            return Err(CowPoolError::ConservationViolation(String::from(
                "cross-container CoW contamination detected",
            )));
        }
        let (m1, page1) = pool.read_page(fid, Gfn(1), &store)?;
        if !m1.is_shared_base || page1.as_slice() != expected_linux_gfn1.as_slice() {
            return Err(CowPoolError::ConservationViolation(String::from(
                "untouched sibling page mutated or not shared",
            )));
        }
    }

    let peak_tel = pool.telemetry();
    pool.verify_conservation()?;

    // Drive clean-base LRU eviction by reading 64 extra cold GFNs on Linux fork 0.
    for g in 32..96u64 {
        let _ = pool.read_page(linux_forks[0], Gfn(g), &store)?;
    }
    // Verify private CoW frames survived eviction untouched and evicted base pages demand-reload.
    let (_, reloaded) = pool.read_page(linux_forks[1], Gfn(1), &store)?;
    if reloaded.as_slice() != expected_linux_gfn1.as_slice() {
        return Err(CowPoolError::ConservationViolation(String::from(
            "demand-reloaded base page mismatch",
        )));
    }
    let (_, priv_check) = pool.read_page(linux_forks[0], Gfn(0), &store)?;
    if priv_check[64..80] != [0xA0u8; 16] {
        return Err(CowPoolError::ConservationViolation(String::from(
            "private CoW page corrupted during clean eviction",
        )));
    }

    // Negative / fail-closed probes.
    let mut blocked = 0u64;
    if pool.unregister_base(linux_base).is_err() {
        blocked += 1;
    }
    if pool
        .read_page(linux_forks[0], Gfn(PAGES_PER_2M * 4), &store)
        .is_err()
    {
        blocked += 1;
    }
    if pool
        .read_page(ContainerForkId(999_999), Gfn(0), &store)
        .is_err()
    {
        blocked += 1;
    }
    if pool
        .enforce_access(linux_forks[0], Gfn(1), AccessMode::Write)
        .is_err()
    {
        blocked += 1;
    }

    // Destroy all forks and unregister both bases -> exact zero-leak conservation.
    for fid in linux_forks.into_iter().chain(win_forks) {
        pool.destroy_fork(fid)?;
    }
    pool.unregister_base(linux_base)?;
    pool.unregister_base(win_base)?;
    pool.verify_conservation()?;

    let end_tel = pool.telemetry();
    let leaked_frames = capacity.saturating_sub(end_tel.free_frames);
    Ok(CowPoolSelftestReport {
        capacity_frames: capacity,
        linux_forks_tested: 8,
        windows_forks_tested: 4,
        peak_dedup_ratio_x100: peak_tel.dedup_ratio_x100,
        peak_dedup_savings_bps: peak_tel.dedup_savings_bps,
        cow_copies: end_tel.cow_copies,
        cow_splits: end_tel.cow_splits,
        clean_base_evictions: end_tel.clean_base_evictions,
        nvme_demand_loads: end_tel.nvme_demand_loads,
        blocked_invalid_probes: blocked,
        leaked_frames,
        conservation_verified: leaked_frames == 0 && end_tel.free_frames == capacity,
    })
}

const fn is_full_2m_region(region_idx: u64, total_gfns: u64) -> bool {
    let Some(next) = region_idx.checked_add(1) else {
        return false;
    };
    match next.checked_mul(PAGES_PER_2M) {
        Some(end_gfn) => end_gfn <= total_gfns,
        None => false,
    }
}

const fn shared_granularity(gfn: Gfn, total_gfns: u64, region_split: bool) -> PageGranularity {
    if !region_split && is_full_2m_region(gfn.huge_2m_index(), total_gfns) {
        PageGranularity::Page2MiB
    } else {
        PageGranularity::Page4KiB
    }
}
