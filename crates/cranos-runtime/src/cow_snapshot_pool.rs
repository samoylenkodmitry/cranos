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

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use sha2::{Digest, Sha256};

use crate::notices::push_u64_dec;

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
        let mut prev = 0u64;
        let mut is_sorted_unique = true;
        for (idx, &gfn) in self.hot_working_set.iter().enumerate() {
            if gfn.0 >= self.total_gfns {
                return Err(CowPoolError::GfnOutOfRange {
                    gfn,
                    total_gfns: self.total_gfns,
                });
            }
            if idx > 0 && gfn.0 <= prev {
                is_sorted_unique = false;
            }
            prev = gfn.0;
        }
        if !is_sorted_unique {
            let n = self.hot_working_set.len();
            if n <= 256 {
                let mut stack = [0u64; 256];
                for (i, &gfn) in self.hot_working_set.iter().enumerate() {
                    stack[i] = gfn.0;
                }
                stack[..n].sort_unstable();
                for pair in stack[..n].windows(2) {
                    if pair[0] == pair[1] {
                        return Err(CowPoolError::InvalidDescriptor(
                            "duplicate GFN in hot_working_set",
                        ));
                    }
                }
            } else {
                let mut sorted = Vec::with_capacity(n);
                for &g in &self.hot_working_set {
                    sorted.push(g.0);
                }
                sorted.sort_unstable();
                for pair in sorted.windows(2) {
                    if pair[0] == pair[1] {
                        return Err(CowPoolError::InvalidDescriptor(
                            "duplicate GFN in hot_working_set",
                        ));
                    }
                }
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
    overrides: Vec<((SnapshotBaseId, Gfn), Vec<u8>)>,
    fail_on: Option<(SnapshotBaseId, Gfn)>,
}

impl DeterministicNvmeStore {
    /// Creates a deterministic backing store with no explicit page overrides.
    pub const fn new() -> Self {
        Self {
            overrides: Vec::new(),
            fail_on: None,
        }
    }

    /// Inserts or overwrites an explicit 4 KiB page image override from a borrowed reference,
    /// avoiding a 4 KiB by-value stack copy and reusing existing page storage in place.
    pub fn insert_page_ref(
        &mut self,
        base_id: SnapshotBaseId,
        gfn: Gfn,
        page: &[u8; PAGE_SIZE_4K],
    ) {
        let key = (base_id, gfn);
        match self.overrides.binary_search_by_key(&key, |(k, _)| *k) {
            Ok(idx) => {
                let buf = &mut self.overrides[idx].1;
                if buf.len() == PAGE_SIZE_4K {
                    buf.copy_from_slice(page);
                } else {
                    buf.clear();
                    buf.extend_from_slice(page);
                }
            }
            Err(pos) => {
                self.overrides.insert(pos, (key, page.to_vec()));
            }
        }
    }

    /// Inserts an explicit 4 KiB page image override for `(base_id, gfn)`, reusing existing page
    /// storage in place when overwriting the same key.
    pub fn insert_page(&mut self, base_id: SnapshotBaseId, gfn: Gfn, page: [u8; PAGE_SIZE_4K]) {
        self.insert_page_ref(base_id, gfn, &page);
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
            return Err(cold_backing_err(base_id, gfn));
        }
        if let Ok(idx) = self
            .overrides
            .binary_search_by_key(&(base_id, gfn), |(k, _)| *k)
        {
            let custom = &self.overrides[idx].1;
            if custom.len() == PAGE_SIZE_4K {
                out.copy_from_slice(custom);
                return Ok(());
            }
        }
        Self::fill_deterministic_page(base_id, gfn, out);
        Ok(())
    }
}

#[cold]
#[inline(never)]
fn cold_backing_err(base_id: SnapshotBaseId, gfn: Gfn) -> CowPoolError {
    let mut msg = String::with_capacity(64);
    msg.push_str("simulated NVMe read error on base=");
    push_u64_dec(&mut msg, base_id.0);
    msg.push_str(" gfn=");
    push_u64_dec(&mut msg, gfn.0);
    CowPoolError::BackingStoreError(msg)
}

#[cold]
#[inline(never)]
fn cold_conservation_str(msg: &'static str) -> CowPoolError {
    CowPoolError::ConservationViolation(String::from(msg))
}

#[cold]
#[inline(never)]
fn cold_conservation_u64(prefix: &'static str, v0: u64, suffix: &'static str) -> CowPoolError {
    let mut msg = String::with_capacity(prefix.len() + suffix.len() + 20);
    msg.push_str(prefix);
    push_u64_dec(&mut msg, v0);
    msg.push_str(suffix);
    CowPoolError::ConservationViolation(msg)
}

#[cold]
#[inline(never)]
fn cold_conservation_pair(p0: &'static str, v0: u64, p1: &'static str, v1: u64) -> CowPoolError {
    let mut msg = String::with_capacity(p0.len() + p1.len() + 40);
    msg.push_str(p0);
    push_u64_dec(&mut msg, v0);
    msg.push_str(p1);
    push_u64_dec(&mut msg, v1);
    CowPoolError::ConservationViolation(msg)
}

#[cold]
#[inline(never)]
fn cold_conservation_triple(
    p0: &'static str,
    v0: u64,
    p1: &'static str,
    v1: u64,
    p2: &'static str,
    v2: u64,
    suffix: &'static str,
) -> CowPoolError {
    let mut msg = String::with_capacity(p0.len() + p1.len() + p2.len() + suffix.len() + 60);
    msg.push_str(p0);
    push_u64_dec(&mut msg, v0);
    msg.push_str(p1);
    push_u64_dec(&mut msg, v1);
    msg.push_str(p2);
    push_u64_dec(&mut msg, v2);
    msg.push_str(suffix);
    CowPoolError::ConservationViolation(msg)
}

#[cold]
#[inline(never)]
fn cold_conservation_capacity(
    shared: usize,
    private: usize,
    free: usize,
    total: usize,
    capacity: usize,
) -> CowPoolError {
    let mut msg = String::with_capacity(96);
    msg.push_str("shared(");
    push_u64_dec(&mut msg, shared as u64);
    msg.push_str(") + private(");
    push_u64_dec(&mut msg, private as u64);
    msg.push_str(") + free(");
    push_u64_dec(&mut msg, free as u64);
    msg.push_str(") = ");
    push_u64_dec(&mut msg, total as u64);
    msg.push_str(" != capacity(");
    push_u64_dec(&mut msg, capacity as u64);
    msg.push(')');
    CowPoolError::ConservationViolation(msg)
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

const NONE_U32: u32 = u32::MAX;
const SLAB_SHIFT: usize = 4;
const SLAB_LEN: usize = 1 << SLAB_SHIFT;
const SLAB_MASK: usize = SLAB_LEN - 1;
const FORK_BUCKET_CAP: usize = 512;
const _: () = assert!(MAX_CONTAINER_FORKS * 2 <= FORK_BUCKET_CAP);
const CONSERVATION_STACK_WORDS: usize = 128;

#[inline]
const fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[derive(Clone, Debug)]
struct GenHashTable {
    entries: Vec<(u64, u32)>,
    buckets: Vec<(u32, u32)>,
    epoch: u32,
}

impl GenHashTable {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            buckets: Vec::new(),
            epoch: 1,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    fn clear_keep_capacity(&mut self) {
        self.entries.clear();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.buckets.fill((0, 0));
            self.epoch = 1;
        }
    }

    fn ensure_capacity_for_insert(&mut self) {
        if (self.entries.len() + 1) * 4 <= self.buckets.len() * 3 {
            return;
        }
        let new_cap = (self.buckets.len() * 2).max(16);
        self.buckets.clear();
        self.buckets.resize(new_cap, (0, 0));
        self.epoch = 1;
        let mask = new_cap - 1;
        for (idx, &(key, _)) in self.entries.iter().enumerate() {
            let mut pos = (mix64(key) as usize) & mask;
            while self.buckets[pos].0 == 1 {
                pos = (pos + 1) & mask;
            }
            self.buckets[pos] = (1, idx as u32);
        }
    }

    #[inline]
    fn get(&self, key: u64) -> Option<u32> {
        if self.buckets.is_empty() {
            return None;
        }
        let mask = self.buckets.len() - 1;
        let mut pos = (mix64(key) as usize) & mask;
        loop {
            let (b_epoch, entry_idx) = self.buckets[pos];
            if b_epoch != self.epoch {
                return None;
            }
            let entry = self.entries[entry_idx as usize];
            if entry.0 == key {
                return Some(entry.1);
            }
            pos = (pos + 1) & mask;
        }
    }

    #[inline]
    fn contains_key(&self, key: u64) -> bool {
        self.get(key).is_some()
    }

    fn insert(&mut self, key: u64, val: u32) -> bool {
        let hash = mix64(key) as usize;
        if !self.buckets.is_empty() {
            let mask = self.buckets.len() - 1;
            let mut pos = hash & mask;
            loop {
                let (b_epoch, entry_idx) = self.buckets[pos];
                if b_epoch != self.epoch {
                    if (self.entries.len() + 1) * 4 <= self.buckets.len() * 3 {
                        let new_idx = self.entries.len() as u32;
                        self.entries.push((key, val));
                        self.buckets[pos] = (self.epoch, new_idx);
                        return true;
                    }
                    break;
                }
                if self.entries[entry_idx as usize].0 == key {
                    self.entries[entry_idx as usize].1 = val;
                    return false;
                }
                pos = (pos + 1) & mask;
            }
        }
        self.ensure_capacity_for_insert();
        let entry_idx = self.entries.len() as u32;
        self.entries.push((key, val));
        let mask = self.buckets.len() - 1;
        let mut pos = hash & mask;
        while self.buckets[pos].0 == self.epoch {
            pos = (pos + 1) & mask;
        }
        self.buckets[pos] = (self.epoch, entry_idx);
        true
    }
}

#[derive(Clone, Copy)]
struct ForkGfnLookup {
    fork_slot: usize,
    base_slot: usize,
    base_id: SnapshotBaseId,
    total_gfns: u64,
    existing_priv: Option<u32>,
    region_split: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotState {
    Free {
        next_free: u32,
    },
    SharedBase {
        base_slot: u16,
        base_id: SnapshotBaseId,
        gfn: Gfn,
        base_prev: u32,
        base_next: u32,
    },
    PrivateCow {
        fork_id: ContainerForkId,
        base_id: SnapshotBaseId,
        gfn: Gfn,
    },
}

#[derive(Clone, Debug)]
struct FrameSlot {
    state: SlotState,
    lru_prev: u32,
    lru_next: u32,
}

#[derive(Clone, Debug)]
struct RegisteredBase {
    descriptor: SnapshotBaseDescriptor,
    active_fork_count: usize,
    shared_head: u32,
    shared_resident_count: usize,
}

#[derive(Clone, Debug)]
struct ContainerFork {
    active: bool,
    fork_id: ContainerForkId,
    base_id: SnapshotBaseId,
    base_slot: usize,
    active_pos: u16,
    private_pages: GenHashTable,
    split_huge_regions: GenHashTable,
}

impl ContainerFork {
    fn new_active(
        fork_id: ContainerForkId,
        base_id: SnapshotBaseId,
        base_slot: usize,
        active_pos: u16,
    ) -> Self {
        Self {
            active: true,
            fork_id,
            base_id,
            base_slot,
            active_pos,
            private_pages: GenHashTable::new(),
            split_huge_regions: GenHashTable::new(),
        }
    }

    fn reuse(
        &mut self,
        fork_id: ContainerForkId,
        base_id: SnapshotBaseId,
        base_slot: usize,
        active_pos: u16,
    ) {
        self.active = true;
        self.fork_id = fork_id;
        self.base_id = base_id;
        self.base_slot = base_slot;
        self.active_pos = active_pos;
        self.private_pages.clear_keep_capacity();
        self.split_huge_regions.clear_keep_capacity();
    }
}

/// Bounded physical frame pool isolating multi-container Copy-on-Write shared snapshot pages
/// with LRU clean-base eviction, NVMe demand paging, and strict physical frame conservation.
#[derive(Clone, Debug)]
pub struct CowSnapshotPool {
    capacity_frames: usize,
    slots: Vec<FrameSlot>,
    frame_slabs: Vec<Vec<[u8; PAGE_SIZE_4K]>>,
    free_head: u32,
    lru_head: u32,
    lru_tail: u32,
    shared_buckets: Vec<u32>,
    bases: Vec<Option<RegisteredBase>>,
    base_ids: [u64; MAX_SNAPSHOT_BASES],
    fork_slots: Vec<ContainerFork>,
    free_fork_slots: Vec<u16>,
    active_forks: Vec<u16>,
    fork_hash_buckets: [u16; FORK_BUCKET_CAP],
    next_fork_id: u64,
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
        let initial_buckets = capacity_frames
            .min(16_384)
            .saturating_mul(2)
            .next_power_of_two()
            .max(64);
        Ok(Self {
            capacity_frames,
            slots: Vec::with_capacity(capacity_frames.min(1024)),
            frame_slabs: Vec::with_capacity(capacity_frames.min(1024).div_ceil(SLAB_LEN)),
            free_head: NONE_U32,
            lru_head: NONE_U32,
            lru_tail: NONE_U32,
            shared_buckets: alloc::vec![NONE_U32; initial_buckets],
            bases: Vec::new(),
            base_ids: [0u64; MAX_SNAPSHOT_BASES],
            fork_slots: Vec::new(),
            free_fork_slots: Vec::new(),
            active_forks: Vec::new(),
            fork_hash_buckets: [0u16; FORK_BUCKET_CAP],
            next_fork_id: 1,
            shared_resident_frames: 0,
            private_cow_frames: 0,
            nvme_demand_loads: 0,
            clean_base_evictions: 0,
            cow_copies: 0,
            cow_splits: 0,
        })
    }

    #[inline]
    fn page_slice(&self, slot_idx: usize) -> &[u8; PAGE_SIZE_4K] {
        &self.frame_slabs[slot_idx >> SLAB_SHIFT][slot_idx & SLAB_MASK]
    }

    #[inline]
    fn page_slice_mut(&mut self, slot_idx: usize) -> &mut [u8; PAGE_SIZE_4K] {
        &mut self.frame_slabs[slot_idx >> SLAB_SHIFT][slot_idx & SLAB_MASK]
    }

    #[inline]
    fn free_frames_count(&self) -> usize {
        self.capacity_frames
            .saturating_sub(self.shared_resident_frames + self.private_cow_frames)
    }

    #[inline]
    fn shared_hash(base_id: SnapshotBaseId, gfn: Gfn) -> usize {
        mix64(base_id.0.rotate_left(19) ^ gfn.0.wrapping_mul(0x9E37_79B9_7F4A_7C15)) as usize
    }

    #[inline]
    fn base_slot_of(&self, base_id: SnapshotBaseId) -> Option<usize> {
        let len = self.bases.len().min(MAX_SNAPSHOT_BASES);
        self.base_ids[..len].iter().position(|&id| id == base_id.0)
    }

    #[inline]
    fn fork_slot_of(&self, fork_id: ContainerForkId) -> Option<usize> {
        let mask = FORK_BUCKET_CAP - 1;
        let mut pos = (mix64(fork_id.0) as usize) & mask;
        loop {
            let enc = self.fork_hash_buckets[pos];
            if enc == 0 {
                return None;
            }
            let slot = (enc - 1) as usize;
            let f = &self.fork_slots[slot];
            if f.active && f.fork_id == fork_id {
                return Some(slot);
            }
            pos = (pos + 1) & mask;
        }
    }

    fn insert_fork_hash(&mut self, fork_id: ContainerForkId, fork_slot: u16) {
        let mask = FORK_BUCKET_CAP - 1;
        let mut pos = (mix64(fork_id.0) as usize) & mask;
        while self.fork_hash_buckets[pos] != 0 {
            pos = (pos + 1) & mask;
        }
        self.fork_hash_buckets[pos] = fork_slot + 1;
    }

    fn remove_fork_hash(&mut self, fork_id: ContainerForkId) -> Option<usize> {
        let mask = FORK_BUCKET_CAP - 1;
        let mut hole = (mix64(fork_id.0) as usize) & mask;
        let found_slot = loop {
            let enc = self.fork_hash_buckets[hole];
            if enc == 0 {
                return None;
            }
            let slot = (enc - 1) as usize;
            let f = &self.fork_slots[slot];
            if f.active && f.fork_id == fork_id {
                break slot;
            }
            hole = (hole + 1) & mask;
        };
        let mut cur = (hole + 1) & mask;
        loop {
            let enc = self.fork_hash_buckets[cur];
            if enc == 0 {
                self.fork_hash_buckets[hole] = 0;
                break;
            }
            let slot = (enc - 1) as usize;
            let home = (mix64(self.fork_slots[slot].fork_id.0) as usize) & mask;
            if (hole.wrapping_sub(home) & mask) < (cur.wrapping_sub(home) & mask) {
                self.fork_hash_buckets[hole] = enc;
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
        Some(found_slot)
    }

    /// Registers an immutable NVMe-backed base snapshot descriptor.
    pub fn register_base(&mut self, desc: SnapshotBaseDescriptor) -> Result<(), CowPoolError> {
        desc.validate()?;
        if self.base_slot_of(desc.base_id).is_some() {
            return Err(CowPoolError::DuplicateBase(desc.base_id));
        }
        let active_bases = self.bases.iter().filter(|b| b.is_some()).count();
        if active_bases >= MAX_SNAPSHOT_BASES {
            return Err(CowPoolError::BaseLimitExceeded);
        }
        let id_u64 = desc.base_id.0;
        let reg = RegisteredBase {
            descriptor: desc,
            active_fork_count: 0,
            shared_head: NONE_U32,
            shared_resident_count: 0,
        };
        if let Some(idx) = self.bases.iter().position(Option::is_none) {
            self.bases[idx] = Some(reg);
            self.base_ids[idx] = id_u64;
        } else {
            let idx = self.bases.len();
            self.bases.push(Some(reg));
            self.base_ids[idx] = id_u64;
        }
        Ok(())
    }

    /// Unregisters a base snapshot and reclaims all cached shared base frames for it.
    /// Fails closed with [`CowPoolError::BaseStillReferenced`] while any fork remains attached.
    pub fn unregister_base(&mut self, base_id: SnapshotBaseId) -> Result<usize, CowPoolError> {
        let Some(base_slot) = self.base_slot_of(base_id) else {
            return Err(CowPoolError::BaseNotFound(base_id));
        };
        let active_forks = self.bases[base_slot].as_ref().unwrap().active_fork_count;
        if active_forks != 0 {
            return Err(CowPoolError::BaseStillReferenced {
                base_id,
                active_forks,
            });
        }
        let mut cur = self.bases[base_slot].as_ref().unwrap().shared_head;
        let mut reclaimed = 0usize;
        while cur != NONE_U32 {
            let SlotState::SharedBase { gfn, base_next, .. } = self.slots[cur as usize].state
            else {
                break;
            };
            self.lru_remove(cur);
            self.remove_shared_slot(base_id, gfn);
            self.push_free_slot(cur);
            self.shared_resident_frames = self.shared_resident_frames.saturating_sub(1);
            reclaimed += 1;
            cur = base_next;
        }
        self.bases[base_slot] = None;
        self.base_ids[base_slot] = 0;
        Ok(reclaimed)
    }

    /// Instantaneously forks a new isolated container from `base_id` with `0` private pages
    /// (`100%` shared read-only base mapping).
    pub fn fork_from_base(
        &mut self,
        base_id: SnapshotBaseId,
    ) -> Result<ContainerForkId, CowPoolError> {
        if self.active_forks.len() >= MAX_CONTAINER_FORKS {
            return Err(CowPoolError::ForkLimitExceeded);
        }
        let Some(base_slot) = self.base_slot_of(base_id) else {
            return Err(CowPoolError::BaseNotFound(base_id));
        };
        let fork_id = ContainerForkId(self.next_fork_id);
        self.next_fork_id = self.next_fork_id.saturating_add(1);
        self.bases[base_slot].as_mut().unwrap().active_fork_count += 1;
        let active_pos = self.active_forks.len() as u16;

        let fork_slot = if let Some(recycled_idx) = self.free_fork_slots.pop() {
            self.fork_slots[recycled_idx as usize].reuse(fork_id, base_id, base_slot, active_pos);
            recycled_idx
        } else {
            let idx = self.fork_slots.len() as u16;
            self.fork_slots.push(ContainerFork::new_active(
                fork_id, base_id, base_slot, active_pos,
            ));
            idx
        };
        self.active_forks.push(fork_slot);
        self.insert_fork_hash(fork_id, fork_slot);
        Ok(fork_id)
    }

    /// Returns the number of private CoW frames currently owned by `fork_id`.
    pub fn fork_private_frame_count(
        &self,
        fork_id: ContainerForkId,
    ) -> Result<usize, CowPoolError> {
        let fork_slot = self
            .fork_slot_of(fork_id)
            .ok_or(CowPoolError::ForkNotFound(fork_id))?;
        Ok(self.fork_slots[fork_slot].private_pages.len())
    }

    /// Returns the number of 2 MiB huge-page regions split into 4 KiB granularity for `fork_id`.
    pub fn fork_split_region_count(&self, fork_id: ContainerForkId) -> Result<usize, CowPoolError> {
        let fork_slot = self
            .fork_slot_of(fork_id)
            .ok_or(CowPoolError::ForkNotFound(fork_id))?;
        Ok(self.fork_slots[fork_slot].split_huge_regions.len())
    }

    /// Returns the active fork reference count attached to `base_id`.
    pub fn base_refcount(&self, base_id: SnapshotBaseId) -> Result<usize, CowPoolError> {
        let base_slot = self
            .base_slot_of(base_id)
            .ok_or(CowPoolError::BaseNotFound(base_id))?;
        Ok(self.bases[base_slot].as_ref().unwrap().active_fork_count)
    }

    /// Bounded demand prefetch of `base_id`'s `hot_working_set` into the shared read-only cache.
    /// Consumes only currently free frames so prefetching never evicts active private pages.
    pub fn prefetch_working_set(
        &mut self,
        base_id: SnapshotBaseId,
        max_pages: usize,
        store: &dyn SnapshotBackingStore,
    ) -> Result<PrefetchReport, CowPoolError> {
        let base_slot = self
            .base_slot_of(base_id)
            .ok_or(CowPoolError::BaseNotFound(base_id))?;
        let count = self.bases[base_slot]
            .as_ref()
            .unwrap()
            .descriptor
            .hot_working_set
            .len()
            .min(max_pages);
        let mut report = PrefetchReport::default();
        for idx in 0..count {
            let gfn = self.bases[base_slot]
                .as_ref()
                .unwrap()
                .descriptor
                .hot_working_set[idx];
            if let Some(slot_idx) = self.lookup_shared_slot(base_id, gfn) {
                self.lru_touch(slot_idx);
                report.already_resident += 1;
                continue;
            }
            if self.free_frames_count() == 0 {
                report.skipped_no_free_frames += 1;
                continue;
            }
            let _ = self.demand_load_shared_base_page(base_slot, base_id, gfn, store, false)?;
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
        let fork_slot = self
            .fork_slot_of(fork_id)
            .ok_or(CowPoolError::ForkNotFound(fork_id))?;
        let fork = &self.fork_slots[fork_slot];
        let base = self.bases[fork.base_slot]
            .as_ref()
            .ok_or(CowPoolError::BaseNotFound(fork.base_id))?;
        if gfn.0 >= base.descriptor.total_gfns {
            return Err(CowPoolError::GfnOutOfRange {
                gfn,
                total_gfns: base.descriptor.total_gfns,
            });
        }
        if let Some(priv_slot) = fork.private_pages.get(gfn.0) {
            return Ok(HostFrameId(priv_slot as u64 + 1));
        }
        if mode == AccessMode::Write {
            return Err(CowPoolError::AccessModeDenied { gfn, mode });
        }
        self.lookup_shared_slot(fork.base_id, gfn)
            .map(|slot_idx| HostFrameId(slot_idx as u64 + 1))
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
        let lookup = self.lookup_fork_gfn(fork_id, gfn)?;
        if let Some(priv_slot) = lookup.existing_priv {
            return Ok(ResolvedMapping {
                fork_id,
                gfn,
                host_frame: HostFrameId(priv_slot as u64 + 1),
                granularity: PageGranularity::Page4KiB,
                access: AccessMode::Write,
                is_shared_base: false,
                demand_loaded_from_nvme: false,
                triggered_cow_copy: false,
                triggered_huge_split: false,
            });
        }

        let (slot_idx, demand_loaded) =
            if let Some(shared_slot) = self.lookup_shared_slot(lookup.base_id, gfn) {
                self.lru_touch(shared_slot);
                (shared_slot, false)
            } else {
                let loaded = self.demand_load_shared_base_page(
                    lookup.base_slot,
                    lookup.base_id,
                    gfn,
                    store,
                    true,
                )?;
                (loaded, true)
            };

        let granularity = shared_granularity(gfn, lookup.total_gfns, lookup.region_split);
        Ok(ResolvedMapping {
            fork_id,
            gfn,
            host_frame: HostFrameId(slot_idx as u64 + 1),
            granularity,
            access: AccessMode::Read,
            is_shared_base: true,
            demand_loaded_from_nvme: demand_loaded,
            triggered_cow_copy: false,
            triggered_huge_split: false,
        })
    }

    /// Resolves a guest read into caller-provided `out` with zero heap allocations.
    pub fn read_page_into(
        &mut self,
        fork_id: ContainerForkId,
        gfn: Gfn,
        store: &dyn SnapshotBackingStore,
        out: &mut [u8; PAGE_SIZE_4K],
    ) -> Result<ResolvedMapping, CowPoolError> {
        let mapping = self.resolve_read(fork_id, gfn, store)?;
        let slot_idx = usize::try_from(mapping.host_frame.0.saturating_sub(1))
            .ok()
            .filter(|&idx| idx < self.slots.len())
            .ok_or_else(|| cold_conservation_str("resolved frame missing"))?;
        out.copy_from_slice(self.page_slice(slot_idx));
        Ok(mapping)
    }

    /// Resolves a guest read and returns both the mapping metadata and an exact 4 KiB page copy.
    pub fn read_page(
        &mut self,
        fork_id: ContainerForkId,
        gfn: Gfn,
        store: &dyn SnapshotBackingStore,
    ) -> Result<(ResolvedMapping, Vec<u8>), CowPoolError> {
        let mapping = self.resolve_read(fork_id, gfn, store)?;
        let slot_idx = usize::try_from(mapping.host_frame.0.saturating_sub(1))
            .ok()
            .filter(|&idx| idx < self.slots.len())
            .ok_or_else(|| cold_conservation_str("resolved frame missing"))?;
        let bytes = self.page_slice(slot_idx).to_vec();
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
        let lookup = self.lookup_fork_gfn(fork_id, gfn)?;
        if let Some(priv_slot) = lookup.existing_priv {
            return Ok(ResolvedMapping {
                fork_id,
                gfn,
                host_frame: HostFrameId(priv_slot as u64 + 1),
                granularity: PageGranularity::Page4KiB,
                access: AccessMode::Write,
                is_shared_base: false,
                demand_loaded_from_nvme: false,
                triggered_cow_copy: false,
                triggered_huge_split: false,
            });
        }

        if self.free_frames_count() == 0 && self.shared_resident_frames == 0 {
            return Err(CowPoolError::PoolExhausted {
                needed: 1,
                free: 0,
                evictable: 0,
            });
        }

        let existing_shared = self.lookup_shared_slot(lookup.base_id, gfn);
        let (priv_slot, demand_loaded) = if let Some(shared_slot) = existing_shared {
            let dst_slot = self.allocate_slot_with_lru_eviction(Some(shared_slot))?;
            if dst_slot != shared_slot {
                self.copy_slot_bytes(dst_slot, shared_slot);
                self.lru_touch(shared_slot);
            }
            (dst_slot, false)
        } else {
            // Read from NVMe into a temporary stack buffer first so backing-store failures
            // never evict a clean cached frame or mutate pool state.
            let mut page_copy = [0u8; PAGE_SIZE_4K];
            store.read_base_page(lookup.base_id, gfn, &mut page_copy)?;
            let dst_slot = self.allocate_slot_with_lru_eviction(None)?;
            self.page_slice_mut(dst_slot as usize)
                .copy_from_slice(&page_copy);
            self.nvme_demand_loads += 1;
            (dst_slot, true)
        };

        self.slots[priv_slot as usize].state = SlotState::PrivateCow {
            fork_id,
            base_id: lookup.base_id,
            gfn,
        };
        self.private_cow_frames += 1;
        self.cow_copies += 1;

        let region_idx = gfn.huge_2m_index();
        let was_full_huge_region =
            !lookup.region_split && is_full_2m_region(region_idx, lookup.total_gfns);
        let fork = &mut self.fork_slots[lookup.fork_slot];
        fork.private_pages.insert(gfn.0, priv_slot);
        let triggered_huge_split =
            if was_full_huge_region && fork.split_huge_regions.insert(region_idx, 1) {
                self.cow_splits += 1;
                true
            } else {
                false
            };

        Ok(ResolvedMapping {
            fork_id,
            gfn,
            host_frame: HostFrameId(priv_slot as u64 + 1),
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
        let slot_idx = usize::try_from(mapping.host_frame.0.saturating_sub(1))
            .ok()
            .filter(|&idx| idx < self.slots.len())
            .ok_or_else(|| cold_conservation_str("private CoW frame missing"))?;
        self.page_slice_mut(slot_idx)[offset..end].copy_from_slice(data);
        Ok(mapping)
    }

    /// Destroys `fork_id`, immediately reclaiming 100% of its private CoW frames back to the
    /// physical free list and decrementing its base snapshot reference count.
    pub fn destroy_fork(
        &mut self,
        fork_id: ContainerForkId,
    ) -> Result<ForkDestroyReport, CowPoolError> {
        let fork_slot = self
            .remove_fork_hash(fork_id)
            .ok_or(CowPoolError::ForkNotFound(fork_id))?;
        let active_pos = self.fork_slots[fork_slot].active_pos as usize;
        self.active_forks.swap_remove(active_pos);
        if active_pos < self.active_forks.len() {
            let moved_slot = self.active_forks[active_pos] as usize;
            self.fork_slots[moved_slot].active_pos = active_pos as u16;
        }
        let base_id = self.fork_slots[fork_slot].base_id;
        let base_slot = self.fork_slots[fork_slot].base_slot;
        let mut reclaimed = 0usize;
        let entry_len = self.fork_slots[fork_slot].private_pages.entries.len();
        for i in 0..entry_len {
            let frame_slot = self.fork_slots[fork_slot].private_pages.entries[i].1;
            self.push_free_slot(frame_slot);
            self.private_cow_frames = self.private_cow_frames.saturating_sub(1);
            reclaimed += 1;
        }
        self.fork_slots[fork_slot].active = false;
        self.fork_slots[fork_slot]
            .private_pages
            .clear_keep_capacity();
        self.fork_slots[fork_slot]
            .split_huge_regions
            .clear_keep_capacity();
        self.free_fork_slots.push(fork_slot as u16);

        let remaining_base_forks = if let Some(base) = self.bases[base_slot].as_mut() {
            base.active_fork_count = base.active_fork_count.saturating_sub(1);
            base.active_fork_count
        } else {
            0
        };
        Ok(ForkDestroyReport {
            fork_id,
            base_id,
            reclaimed_private_frames: reclaimed,
            remaining_base_forks,
        })
    }

    /// Returns a live conservation and deduplication telemetry snapshot.
    pub fn telemetry(&self) -> CowPoolTelemetry {
        let mut logical_mapped_frames = 0u64;
        for &fork_slot in &self.active_forks {
            let fork = &self.fork_slots[fork_slot as usize];
            let priv_count = fork.private_pages.len() as u64;
            let shared_visible = self.bases[fork.base_slot].as_ref().map_or(0u64, |base| {
                if fork.private_pages.is_empty() {
                    return base.shared_resident_count as u64;
                }
                if fork.private_pages.len() <= base.shared_resident_count {
                    let mut overridden = 0u64;
                    for &(raw_gfn, _) in &fork.private_pages.entries {
                        if self
                            .lookup_shared_slot(fork.base_id, Gfn(raw_gfn))
                            .is_some()
                        {
                            overridden += 1;
                        }
                    }
                    (base.shared_resident_count as u64).saturating_sub(overridden)
                } else {
                    let mut count = 0u64;
                    let mut cur = base.shared_head;
                    while cur != NONE_U32 {
                        let SlotState::SharedBase { gfn, base_next, .. } =
                            self.slots[cur as usize].state
                        else {
                            break;
                        };
                        if !fork.private_pages.contains_key(gfn.0) {
                            count += 1;
                        }
                        cur = base_next;
                    }
                    count
                }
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
            free_frames: self.free_frames_count(),
            registered_bases: self.bases.iter().filter(|b| b.is_some()).count(),
            active_forks: self.active_forks.len(),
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
        let free = self.free_frames_count();
        let total = self.shared_resident_frames + self.private_cow_frames + free;
        if total != self.capacity_frames || self.slots.len() > self.capacity_frames {
            return Err(cold_conservation_capacity(
                self.shared_resident_frames,
                self.private_cow_frames,
                free,
                total,
                self.capacity_frames,
            ));
        }

        let slab_pages: usize = self.frame_slabs.iter().map(Vec::len).sum();
        if slab_pages < self.slots.len() {
            return Err(cold_conservation_str(
                "frame slab backing fewer pages than active slot table",
            ));
        }

        let needed_words = self.slots.len().div_ceil(32);
        let mut stack_seen = [0u64; CONSERVATION_STACK_WORDS];
        let mut heap_seen = if needed_words > CONSERVATION_STACK_WORDS {
            alloc::vec![0u64; needed_words]
        } else {
            Vec::new()
        };
        let seen_words: &mut [u64] = if needed_words <= CONSERVATION_STACK_WORDS {
            &mut stack_seen[..needed_words]
        } else {
            &mut heap_seen[..]
        };

        #[inline]
        fn get_seen(words: &[u64], idx: usize) -> u8 {
            ((words[idx >> 5] >> ((idx & 31) * 2)) & 0b11) as u8
        }
        #[inline]
        fn set_seen(words: &mut [u64], idx: usize, val: u8) {
            let shift = (idx & 31) * 2;
            words[idx >> 5] =
                (words[idx >> 5] & !(0b11u64 << shift)) | (u64::from(val & 0b11) << shift);
        }

        let mut free_chain_count = 0usize;
        let mut cur_free = self.free_head;
        while cur_free != NONE_U32 {
            let idx = cur_free as usize;
            if idx >= self.slots.len() {
                return Err(cold_conservation_u64(
                    "free list contains out-of-range slot ",
                    idx as u64,
                    "",
                ));
            }
            if get_seen(seen_words, idx) != 0 {
                return Err(cold_conservation_u64(
                    "duplicate free slot ",
                    idx as u64,
                    "",
                ));
            }
            set_seen(seen_words, idx, 1);
            let SlotState::Free { next_free } = self.slots[idx].state else {
                return Err(cold_conservation_u64(
                    "slot ",
                    idx as u64,
                    " on free list has active state",
                ));
            };
            free_chain_count += 1;
            cur_free = next_free;
        }
        let unallocated = self.capacity_frames - self.slots.len();
        if free_chain_count + unallocated != free {
            return Err(cold_conservation_triple(
                "free chain(",
                free_chain_count as u64,
                ") + unallocated(",
                unallocated as u64,
                ") != free(",
                free as u64,
                ")",
            ));
        }

        let mut counted_shared = 0usize;
        let mut counted_private = 0usize;
        for (idx, slot) in self.slots.iter().enumerate() {
            match slot.state {
                SlotState::Free { .. } => {
                    if get_seen(seen_words, idx) != 1 {
                        return Err(cold_conservation_u64("orphaned free slot ", idx as u64, ""));
                    }
                }
                SlotState::SharedBase {
                    base_slot,
                    base_id,
                    gfn,
                    ..
                } => {
                    if get_seen(seen_words, idx) != 0 {
                        return Err(cold_conservation_u64(
                            "slot ",
                            idx as u64,
                            " appears in both free list and active shared state",
                        ));
                    }
                    set_seen(seen_words, idx, 2);
                    counted_shared += 1;
                    if self.lookup_shared_slot(base_id, gfn) != Some(idx as u32) {
                        return Err(cold_conservation_pair(
                            "shared_index mismatch for base=",
                            base_id.0,
                            " gfn=",
                            gfn.0,
                        ));
                    }
                    let Some(base) = self.bases.get(base_slot as usize).and_then(Option::as_ref)
                    else {
                        return Err(cold_conservation_pair(
                            "shared frame ",
                            (idx + 1) as u64,
                            " references unregistered base slot ",
                            u64::from(base_slot),
                        ));
                    };
                    if base.descriptor.base_id != base_id {
                        return Err(cold_conservation_triple(
                            "shared frame ",
                            (idx + 1) as u64,
                            " base_id ",
                            base_id.0,
                            " mismatches slot base_id ",
                            base.descriptor.base_id.0,
                            "",
                        ));
                    }
                }
                SlotState::PrivateCow {
                    fork_id,
                    base_id,
                    gfn,
                } => {
                    if get_seen(seen_words, idx) != 0 {
                        return Err(cold_conservation_u64(
                            "slot ",
                            idx as u64,
                            " appears in both free list and active private state",
                        ));
                    }
                    set_seen(seen_words, idx, 3);
                    counted_private += 1;
                    let Some(fork_slot) = self.fork_slot_of(fork_id) else {
                        return Err(cold_conservation_pair(
                            "private frame ",
                            (idx + 1) as u64,
                            " owned by missing fork ",
                            fork_id.0,
                        ));
                    };
                    let fork = &self.fork_slots[fork_slot];
                    if fork.base_id != base_id || fork.private_pages.get(gfn.0) != Some(idx as u32)
                    {
                        return Err(cold_conservation_triple(
                            "private frame ",
                            (idx + 1) as u64,
                            " ownership mismatch for fork ",
                            fork_id.0,
                            " gfn ",
                            gfn.0,
                            "",
                        ));
                    }
                }
            }
        }
        if counted_shared != self.shared_resident_frames
            || counted_private != self.private_cow_frames
        {
            return Err(cold_conservation_str(
                "frame inventory counts disagree with capacity",
            ));
        }

        // Verify LRU doubly-linked list covers every SharedBase slot cleanly without cycles.
        let mut lru_count = 0usize;
        let mut cur_lru = self.lru_head;
        let mut prev_lru = NONE_U32;
        while cur_lru != NONE_U32 {
            let idx = cur_lru as usize;
            if idx >= self.slots.len()
                || get_seen(seen_words, idx) != 2
                || lru_count >= counted_shared
            {
                return Err(cold_conservation_str("corrupt LRU chain in shared frames"));
            }
            if self.slots[idx].lru_prev != prev_lru {
                return Err(cold_conservation_str("LRU prev link mismatch"));
            }
            lru_count += 1;
            prev_lru = cur_lru;
            cur_lru = self.slots[idx].lru_next;
        }
        if lru_count != counted_shared || prev_lru != self.lru_tail {
            return Err(cold_conservation_str("LRU list length or tail mismatch"));
        }

        // Verify per-base fork refcounts and intrusive shared lists.
        let mut fork_counts_per_base = [0usize; MAX_SNAPSHOT_BASES];
        for &fork_slot in &self.active_forks {
            let fork = &self.fork_slots[fork_slot as usize];
            if !fork.active {
                return Err(cold_conservation_u64(
                    "inactive fork ",
                    fork.fork_id.0,
                    " present in active_forks",
                ));
            }
            let Some(base) = self.bases.get(fork.base_slot).and_then(Option::as_ref) else {
                return Err(cold_conservation_pair(
                    "fork ",
                    fork.fork_id.0,
                    " references missing base slot ",
                    fork.base_slot as u64,
                ));
            };
            if base.descriptor.base_id != fork.base_id {
                return Err(cold_conservation_u64(
                    "fork ",
                    fork.fork_id.0,
                    " base mismatch",
                ));
            }
            fork_counts_per_base[fork.base_slot] += 1;
        }
        let mut base_shared_sum = 0usize;
        for (base_slot, maybe_base) in self.bases.iter().enumerate() {
            let Some(base) = maybe_base else {
                continue;
            };
            if base.active_fork_count != fork_counts_per_base[base_slot] {
                return Err(cold_conservation_triple(
                    "base ",
                    base.descriptor.base_id.0,
                    " active_fork_count ",
                    base.active_fork_count as u64,
                    " != actual ",
                    fork_counts_per_base[base_slot] as u64,
                    "",
                ));
            }
            let mut cur = base.shared_head;
            let mut prev = NONE_U32;
            let mut count = 0usize;
            while cur != NONE_U32 {
                let idx = cur as usize;
                if idx >= self.slots.len() || count >= base.shared_resident_count {
                    return Err(cold_conservation_str("corrupt per-base shared chain"));
                }
                let SlotState::SharedBase {
                    base_slot: bslot,
                    base_prev,
                    base_next,
                    ..
                } = self.slots[idx].state
                else {
                    return Err(cold_conservation_str(
                        "non-shared slot in base shared chain",
                    ));
                };
                if bslot as usize != base_slot || base_prev != prev {
                    return Err(cold_conservation_str("base shared chain link mismatch"));
                }
                count += 1;
                prev = cur;
                cur = base_next;
            }
            if count != base.shared_resident_count {
                return Err(cold_conservation_triple(
                    "base ",
                    base.descriptor.base_id.0,
                    " shared_resident_count ",
                    base.shared_resident_count as u64,
                    " != walked ",
                    count as u64,
                    "",
                ));
            }
            base_shared_sum += count;
        }
        if base_shared_sum != counted_shared {
            return Err(cold_conservation_str(
                "per-base shared frame sum disagrees with shared_resident_frames",
            ));
        }

        // Verify shared_buckets exact cardinality.
        let active_buckets = self
            .shared_buckets
            .iter()
            .filter(|&&b| b != NONE_U32)
            .count();
        if active_buckets != counted_shared {
            return Err(cold_conservation_str(
                "shared_buckets occupancy disagrees with shared_resident_frames",
            ));
        }
        Ok(())
    }

    fn lookup_fork_gfn(
        &self,
        fork_id: ContainerForkId,
        gfn: Gfn,
    ) -> Result<ForkGfnLookup, CowPoolError> {
        let fork_slot = self
            .fork_slot_of(fork_id)
            .ok_or(CowPoolError::ForkNotFound(fork_id))?;
        let fork = &self.fork_slots[fork_slot];
        let base = self.bases[fork.base_slot]
            .as_ref()
            .ok_or(CowPoolError::BaseNotFound(fork.base_id))?;
        let total_gfns = base.descriptor.total_gfns;
        if gfn.0 >= total_gfns {
            return Err(CowPoolError::GfnOutOfRange { gfn, total_gfns });
        }
        let existing_priv = fork.private_pages.get(gfn.0);
        let region_split = if existing_priv.is_some() {
            false
        } else {
            fork.split_huge_regions.contains_key(gfn.huge_2m_index())
        };
        Ok(ForkGfnLookup {
            fork_slot,
            base_slot: fork.base_slot,
            base_id: fork.base_id,
            total_gfns,
            existing_priv,
            region_split,
        })
    }

    fn lookup_shared_slot(&self, base_id: SnapshotBaseId, gfn: Gfn) -> Option<u32> {
        let mask = self.shared_buckets.len() - 1;
        let mut pos = Self::shared_hash(base_id, gfn) & mask;
        loop {
            let slot = self.shared_buckets[pos];
            if slot == NONE_U32 {
                return None;
            }
            if let SlotState::SharedBase {
                base_id: b, gfn: g, ..
            } = self.slots[slot as usize].state
                && b == base_id
                && g == gfn
            {
                return Some(slot);
            }
            pos = (pos + 1) & mask;
        }
    }

    fn insert_shared_slot(&mut self, base_id: SnapshotBaseId, gfn: Gfn, slot_idx: u32) {
        if (self.shared_resident_frames + 1) * 4 > self.shared_buckets.len() * 3 {
            let new_cap = (self.shared_buckets.len() * 2).max(64);
            let mut new_buckets = alloc::vec![NONE_U32; new_cap];
            let mask = new_cap - 1;
            let mut cur = self.lru_head;
            while cur != NONE_U32 {
                if let SlotState::SharedBase {
                    base_id: b, gfn: g, ..
                } = self.slots[cur as usize].state
                {
                    let mut pos = Self::shared_hash(b, g) & mask;
                    while new_buckets[pos] != NONE_U32 {
                        pos = (pos + 1) & mask;
                    }
                    new_buckets[pos] = cur;
                }
                cur = self.slots[cur as usize].lru_next;
            }
            self.shared_buckets = new_buckets;
        }
        let mask = self.shared_buckets.len() - 1;
        let mut pos = Self::shared_hash(base_id, gfn) & mask;
        while self.shared_buckets[pos] != NONE_U32 {
            pos = (pos + 1) & mask;
        }
        self.shared_buckets[pos] = slot_idx;
    }

    fn remove_shared_slot(&mut self, base_id: SnapshotBaseId, gfn: Gfn) {
        let mask = self.shared_buckets.len() - 1;
        let mut hole = Self::shared_hash(base_id, gfn) & mask;
        loop {
            let slot = self.shared_buckets[hole];
            if slot == NONE_U32 {
                return;
            }
            if let SlotState::SharedBase {
                base_id: b, gfn: g, ..
            } = self.slots[slot as usize].state
                && b == base_id
                && g == gfn
            {
                break;
            }
            hole = (hole + 1) & mask;
        }
        let mut cur = (hole + 1) & mask;
        loop {
            let slot = self.shared_buckets[cur];
            if slot == NONE_U32 {
                self.shared_buckets[hole] = NONE_U32;
                break;
            }
            let SlotState::SharedBase {
                base_id: b, gfn: g, ..
            } = self.slots[slot as usize].state
            else {
                self.shared_buckets[hole] = NONE_U32;
                break;
            };
            let home = Self::shared_hash(b, g) & mask;
            if (hole.wrapping_sub(home) & mask) < (cur.wrapping_sub(home) & mask) {
                self.shared_buckets[hole] = slot;
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
    }

    #[inline]
    fn push_free_slot(&mut self, slot_idx: u32) {
        let prev_head = self.free_head;
        self.slots[slot_idx as usize].state = SlotState::Free {
            next_free: prev_head,
        };
        self.free_head = slot_idx;
    }

    #[inline]
    fn lru_push_back(&mut self, slot_idx: u32) {
        let old_tail = self.lru_tail;
        let s = &mut self.slots[slot_idx as usize];
        s.lru_prev = old_tail;
        s.lru_next = NONE_U32;
        if old_tail != NONE_U32 {
            self.slots[old_tail as usize].lru_next = slot_idx;
        } else {
            self.lru_head = slot_idx;
        }
        self.lru_tail = slot_idx;
    }

    #[inline]
    fn lru_remove(&mut self, slot_idx: u32) {
        let prev = self.slots[slot_idx as usize].lru_prev;
        let next = self.slots[slot_idx as usize].lru_next;
        if prev != NONE_U32 {
            self.slots[prev as usize].lru_next = next;
        } else {
            self.lru_head = next;
        }
        if next != NONE_U32 {
            self.slots[next as usize].lru_prev = prev;
        } else {
            self.lru_tail = prev;
        }
        self.slots[slot_idx as usize].lru_prev = NONE_U32;
        self.slots[slot_idx as usize].lru_next = NONE_U32;
    }

    #[inline]
    fn lru_touch(&mut self, slot_idx: u32) {
        if self.lru_tail != slot_idx {
            self.lru_remove(slot_idx);
            self.lru_push_back(slot_idx);
        }
    }

    #[inline]
    fn base_shared_push_front(&mut self, base_slot: usize, slot_idx: u32) {
        let base = self.bases[base_slot].as_mut().unwrap();
        let old_head = base.shared_head;
        base.shared_head = slot_idx;
        base.shared_resident_count += 1;
        if let SlotState::SharedBase {
            base_prev,
            base_next,
            ..
        } = &mut self.slots[slot_idx as usize].state
        {
            *base_prev = NONE_U32;
            *base_next = old_head;
        }
        if old_head != NONE_U32
            && let SlotState::SharedBase { base_prev, .. } =
                &mut self.slots[old_head as usize].state
        {
            *base_prev = slot_idx;
        }
    }

    #[inline]
    fn base_shared_remove(&mut self, base_slot: usize, slot_idx: u32) {
        let SlotState::SharedBase {
            base_prev,
            base_next,
            ..
        } = self.slots[slot_idx as usize].state
        else {
            return;
        };
        if base_prev != NONE_U32 {
            if let SlotState::SharedBase { base_next: pn, .. } =
                &mut self.slots[base_prev as usize].state
            {
                *pn = base_next;
            }
        } else if let Some(base) = self.bases[base_slot].as_mut() {
            base.shared_head = base_next;
        }
        if base_next != NONE_U32
            && let SlotState::SharedBase { base_prev: np, .. } =
                &mut self.slots[base_next as usize].state
        {
            *np = base_prev;
        }
        if let Some(base) = self.bases[base_slot].as_mut() {
            base.shared_resident_count = base.shared_resident_count.saturating_sub(1);
        }
    }

    fn copy_slot_bytes(&mut self, dst: u32, src: u32) {
        let d = dst as usize;
        let s = src as usize;
        let ds = d >> SLAB_SHIFT;
        let di = d & SLAB_MASK;
        let ss = s >> SLAB_SHIFT;
        let si = s & SLAB_MASK;
        if ds == ss {
            let slab = &mut self.frame_slabs[ds];
            if di < si {
                let (left, right) = slab.split_at_mut(si);
                left[di].copy_from_slice(&right[0]);
            } else {
                let (left, right) = slab.split_at_mut(di);
                right[0].copy_from_slice(&left[si]);
            }
        } else if ds < ss {
            let (left, right) = self.frame_slabs.split_at_mut(ss);
            left[ds][di].copy_from_slice(&right[0][si]);
        } else {
            let (left, right) = self.frame_slabs.split_at_mut(ds);
            right[0][di].copy_from_slice(&left[ss][si]);
        }
    }

    fn allocate_slot_with_lru_eviction(
        &mut self,
        prefer_keep: Option<u32>,
    ) -> Result<u32, CowPoolError> {
        if self.free_head != NONE_U32 {
            let idx = self.free_head;
            let SlotState::Free { next_free } = self.slots[idx as usize].state else {
                return Err(cold_conservation_str("corrupt free slot state"));
            };
            self.free_head = next_free;
            return Ok(idx);
        }
        if self.slots.len() < self.capacity_frames {
            let idx = self.slots.len();
            if (idx & SLAB_MASK) == 0 {
                let slab_len = (self.capacity_frames - idx).min(SLAB_LEN);
                self.frame_slabs
                    .push(alloc::vec![[0u8; PAGE_SIZE_4K]; slab_len]);
            }
            self.slots.push(FrameSlot {
                state: SlotState::Free {
                    next_free: NONE_U32,
                },
                lru_prev: NONE_U32,
                lru_next: NONE_U32,
            });
            return Ok(idx as u32);
        }
        if self.shared_resident_frames == 0 || self.lru_head == NONE_U32 {
            return Err(CowPoolError::PoolExhausted {
                needed: 1,
                free: 0,
                evictable: 0,
            });
        }
        // Choose the least-recently-used clean shared base frame (preferring one other than
        // `prefer_keep`, falling back to `prefer_keep` only if it is the sole evictable frame).
        let victim_idx = if Some(self.lru_head) == prefer_keep {
            let next = self.slots[self.lru_head as usize].lru_next;
            if next != NONE_U32 {
                next
            } else {
                self.lru_head
            }
        } else {
            self.lru_head
        };
        let SlotState::SharedBase {
            base_slot,
            base_id,
            gfn,
            ..
        } = self.slots[victim_idx as usize].state
        else {
            return Err(cold_conservation_str("non-shared slot found in LRU list"));
        };
        self.lru_remove(victim_idx);
        self.remove_shared_slot(base_id, gfn);
        self.base_shared_remove(base_slot as usize, victim_idx);
        self.shared_resident_frames = self.shared_resident_frames.saturating_sub(1);
        self.clean_base_evictions += 1;
        Ok(victim_idx)
    }

    fn demand_load_shared_base_page(
        &mut self,
        base_slot: usize,
        base_id: SnapshotBaseId,
        gfn: Gfn,
        store: &dyn SnapshotBackingStore,
        allow_evict: bool,
    ) -> Result<u32, CowPoolError> {
        let free = self.free_frames_count();
        if free == 0 && (!allow_evict || self.shared_resident_frames == 0) {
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
        let slot_idx = self.allocate_slot_with_lru_eviction(None)?;
        self.page_slice_mut(slot_idx as usize).copy_from_slice(&buf);
        self.slots[slot_idx as usize].state = SlotState::SharedBase {
            base_slot: base_slot as u16,
            base_id,
            gfn,
            base_prev: NONE_U32,
            base_next: NONE_U32,
        };
        self.insert_shared_slot(base_id, gfn, slot_idx);
        self.lru_push_back(slot_idx);
        self.base_shared_push_front(base_slot, slot_idx);
        self.shared_resident_frames += 1;
        self.nvme_demand_loads += 1;
        Ok(slot_idx)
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
    let mut linux_hot = Vec::with_capacity(32);
    for g in 0..32 {
        linux_hot.push(Gfn(g));
    }
    let mut win_hot = Vec::with_capacity(16);
    for g in 0..16 {
        win_hot.push(Gfn(g));
    }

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
