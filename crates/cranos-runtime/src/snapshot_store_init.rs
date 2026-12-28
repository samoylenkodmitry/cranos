#![forbid(unsafe_code)]
//! Sizing, validation, and chunked zero-write planning for creating `/cranos/snapshots.img`.
//!
//! CranOS writes saved program memory directly to the file's physical NVMe extents past the
//! filesystem. The file must therefore be created with real written zero blocks (never sparse
//! holes or `fallocate` unwritten extents), sized safely for the disk's free space, and published
//! atomically from a sibling temporary file so a power cut never leaves a torn store behind.

use alloc::string::String;
use alloc::vec::Vec;

use crate::vm_snapshot::SnapshotStoreIndex;

/// Minimum usable size of `/cranos/snapshots.img` (64 MiB).
pub const MIN_STORE_BYTES: u64 = 64 << 20;
/// Slot alignment enforced on store capacity (2 MiB).
pub const SLOT_ALIGN: u64 = SnapshotStoreIndex::SLOT_ALIGN;
/// Minimum free space always left untouched on the target partition (256 MiB).
pub const MIN_FREE_RESERVE_BYTES: u64 = 256 << 20;
/// Upper bound on the percentage free-space reserve so large disks do not demand excessive slack (2 GiB).
pub const MAX_FREE_RESERVE_BYTES: u64 = 2 << 30;
/// Estimated stored size of the common Linux base container (`base:@linux`, ~390 MiB).
pub const ESTIMATED_LINUX_BASE_BYTES: u64 = 400 << 20;
/// Estimated stored size of the stored Windows base container (`base:@windows`, ~2.4 GiB).
pub const ESTIMATED_WINDOWS_BASE_BYTES: u64 = 2_458 << 20;
/// Estimated stored size of auxiliary base slots (`base:@shaders`, `base:@windows-pages`).
pub const ESTIMATED_AUX_BASE_BYTES: u64 = 256 << 20;
/// Upper-end stored size of one kept user program (600–900 MiB).
pub const ESTIMATED_KEPT_PROGRAM_BYTES: u64 = 900 << 20;
/// Baseline number of installed/kept programs sized alongside stored base containers.
pub const TARGET_KEPT_PROGRAMS: u64 = 10;
/// Minimum automatic upper cap on created store size when host RAM is small (1 GiB).
pub const MIN_AUTO_CAP_BYTES: u64 = 1 << 30;
/// Maximum automatic upper cap for initial store creation (16 GiB): holds stored Linux/Windows
/// containers (~3.1 GiB) plus ten 600–900 MiB kept programs (~6–9 GiB) with update headroom.
pub const MAX_AUTO_CAP_BYTES: u64 = 16 << 30;
/// Maximum automatic upper cap when an existing store expands on demand under capacity pressure (32 GiB).
pub const MAX_GROWTH_CAP_BYTES: u64 = 32 << 30;
/// Default automatic cap when host RAM is unknown (16 GiB).
pub const DEFAULT_AUTO_CAP_BYTES: u64 = 16 << 30;
/// Increment by which a pressured store expands on demand (4 GiB).
pub const DEMAND_GROWTH_STEP_BYTES: u64 = 4 << 30;
/// Real zero-fill write size per non-blocking `storage-service` RPC when idle (512 KiB).
pub const WRITE_CHUNK_BYTES: usize = 512 << 10;
/// Periodic `fsync` cadence when idle so a sudden program launch never inherits a large dirty backlog (8 MiB).
pub const SYNC_INTERVAL_BYTES: u64 = 8 << 20;
/// Smaller zero-fill piece size while another program is running (128 KiB).
pub const PACED_WRITE_CHUNK_BYTES: usize = 128 << 10;
/// Tighter `fsync` cadence while another program is running so ext4 journal commits stay tiny (2 MiB).
pub const PACED_SYNC_INTERVAL_BYTES: u64 = 2 << 20;
/// Cooperative pause between write/sync steps while another program is running (100 ms).
pub const PACED_STEP_PAUSE_NS: u64 = 100_000_000;
/// Pause poll interval while creation defers completely to a starting program or file transfer (250 ms).
pub const START_PAUSE_NS: u64 = 250_000_000;
/// Window after a guest's first window appears during which it still counts as starting (15 s).
pub const STARTUP_QUIET_NS: u64 = 15_000_000_000;
/// Target ext4 volume name in `storage-service`.
pub const STORE_VOL: &str = "vol0";
/// Relative path of the snapshot store inside `vol0`.
pub const STORE_REL_PATH: &str = "/cranos/snapshots.img";
/// Parent directory path inside `storage-service`.
pub const STORE_DIR: &str = "/vol0/cranos";
/// Final file path inside `storage-service`.
pub const STORE_PATH: &str = "/vol0/cranos/snapshots.img";
/// Atomic staging temporary file path inside `storage-service`.
pub const STORE_TMP_PATH: &str = "/vol0/cranos/.snapshots.img.tmp";
/// Linux `renameat2(2)` `RENAME_NOREPLACE` flag so an existing file is never overwritten.
pub const RENAME_NOREPLACE: u32 = 1;
/// Linux `O_TRUNC` flag passed in `OP_CREATE` `aux0`.
pub const LINUX_O_TRUNC: u32 = 0o1000;

/// Plain-language reason why `/cranos/snapshots.img` could not be created or opened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoreInitError {
    /// Free disk space after preserving the safety reserve is below [`MIN_STORE_BYTES`].
    InsufficientSpace {
        free_bytes: u64,
        needed_free_bytes: u64,
    },
    /// Disk ran out of space while writing the temporary store file.
    DiskFull,
    /// Target volume is read-only (including when a hibernated Linux system owns the disk).
    ReadOnly { reason: String },
    /// An existing `/cranos/snapshots.img` entry is too small or not a regular file; left untouched.
    UnsupportedExisting { reason: String },
    /// No writable NVMe ext4 partition is available to hold the store.
    NoWritableDisk,
    /// `storage-service` could not start or is too old to protect claimed files.
    ServiceUnavailable { reason: String },
    /// Underlying storage RPC or filesystem error.
    IoFailed { status: i16 },
}

impl StoreInitError {
    /// Writes a plain-language explanation into `out` without extra intermediate allocations.
    pub fn write_user_message_into(&self, out: &mut String) {
        out.clear();
        match self {
            Self::InsufficientSpace { free_bytes, needed_free_bytes } => {
                out.reserve(160);
                out.push_str("Not enough free space to save program memory (");
                append_size_human(*free_bytes, out);
                out.push_str(" free; need at least ");
                append_size_human(*needed_free_bytes, out);
                out.push_str(" free). Programs will start fresh after a restart.");
            }
            Self::DiskFull => out.push_str(
                "The disk ran out of space while preparing saved program memory. Free some space and try again.",
            ),
            Self::ReadOnly { reason }
            | Self::UnsupportedExisting { reason }
            | Self::ServiceUnavailable { reason } => out.push_str(reason),
            Self::NoWritableDisk => out.push_str(
                "No writable NVMe Linux disk was found to save program memory. Programs will start fresh after a restart.",
            ),
            Self::IoFailed { .. } => out.push_str(
                "CranOS could not prepare the saved-memory file on disk. Programs will start fresh after a restart.",
            ),
        }
    }

    /// Returns a clear, plain-language explanation suitable for desktop notices and Settings.
    pub fn user_message(&self) -> String {
        let mut out = String::new();
        self.write_user_message_into(&mut out);
        out
    }
}

/// Lifecycle state of `/cranos/snapshots.img` creation for telemetry, Storage, and Diagnostics UI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoreInitPhase {
    /// Not yet needed on this boot; created automatically on the first saved program.
    Idle,
    /// Actively writing real zero blocks into the staging file in non-blocking chunks.
    Creating {
        done_bytes: u64,
        total_bytes: u64,
        paused: bool,
    },
    /// Store file is present and ready to be opened or already mounted.
    Ready { capacity_bytes: u64 },
    /// Creation or validation could not proceed; holds a plain-language explanation.
    Unavailable { message: String },
}

impl StoreInitPhase {
    /// Whole-percent completion `[0, 100]` while creating.
    pub fn percent(&self) -> Option<u64> {
        match *self {
            Self::Creating {
                done_bytes,
                total_bytes,
                ..
            } => Some(if total_bytes == 0 {
                0
            } else {
                done_bytes
                    .saturating_mul(100)
                    .checked_div(total_bytes)
                    .unwrap_or(0)
                    .min(100)
            }),
            _ => None,
        }
    }

    /// Writes plain-language progress or status text into `out`, reusing existing capacity.
    pub fn write_detail_into(&self, out: &mut String) {
        out.clear();
        match self {
            Self::Idle => out.push_str("Created automatically when you close a program"),
            Self::Creating {
                done_bytes,
                total_bytes,
                paused,
            } => {
                let pct = self.percent().unwrap_or(0);
                let verb = if *paused {
                    "Paused while a program starts"
                } else {
                    "Preparing file"
                };
                out.reserve(64);
                out.push_str(verb);
                out.push_str(" (");
                if *done_bytes == 0 {
                    out.push_str("0 MB");
                } else {
                    append_size_human(*done_bytes, out);
                }
                out.push_str(" of ");
                append_size_human(*total_bytes, out);
                out.push_str(", ");
                crate::notices::push_u64_dec(out, pct);
                out.push_str("%)");
            }
            Self::Ready { capacity_bytes } => {
                out.reserve(24);
                append_size_human(*capacity_bytes, out);
                out.push_str(" on disk");
            }
            Self::Unavailable { message } => out.push_str(message),
        }
    }

    /// Plain-language progress or status text shared by Settings and Diagnostics.
    pub fn detail(&self) -> String {
        let mut out = String::new();
        self.write_detail_into(&mut out);
        out
    }
}

/// Activity of other programs that share the disk with `/cranos/snapshots.img` creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CreateActivity {
    /// No guest program is running, or CranOS is shutting down / restarting and needs the save.
    IdleOrEnding,
    /// At least one guest program is running past its startup window.
    ProgramRunning,
    /// A guest program is starting (or a file copy/move is active) and should get the disk first.
    ProgramStarting,
}

impl CreateActivity {
    /// Short telemetry label for `/vm/snapshots`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IdleOrEnding => "idle",
            Self::ProgramRunning => "running",
            Self::ProgramStarting => "starting",
        }
    }
}

/// One step of the unpaced chunked zero-write creation loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkStep {
    /// Write `len` real zero bytes at `offset`.
    Write { offset: u64, len: usize },
    /// Flush written blocks to disk before continuing or renaming.
    Sync,
    /// All bytes have been written and flushed.
    Done,
}

/// One step of the paced zero-write creation loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CreateStep {
    /// Yield without issuing disk I/O until `wait_ns` elapses (or activity becomes idle/ending).
    Pause { wait_ns: u64 },
    /// Write `len` real zero bytes at `offset`.
    Write { offset: u64, len: usize },
    /// Flush written blocks to disk before continuing or renaming.
    Sync,
    /// All bytes have been written and flushed.
    Done,
}

/// Guest identity and window-open flag sampled from the running desktop sessions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestSample {
    pub id: (u64, u64),
    pub open: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TrackedGuest {
    id: (u64, u64),
    first_open_ns: Option<u64>,
}

/// Tracks which guest programs are currently in their startup burst vs steady running state.
#[derive(Clone, Debug, Default)]
pub struct CreatePacer {
    guests: Vec<TrackedGuest>,
    last_io_ns: Option<u64>,
}

impl CreatePacer {
    /// Seeds guests that were already running when creation began so already-open programs start
    /// in steady `ProgramRunning` mode rather than triggering a fresh startup deferral.
    pub fn with_initial_guests(initial: &[GuestSample], now_ns: u64) -> Self {
        let settled = now_ns.saturating_sub(STARTUP_QUIET_NS);
        let mut guests = Vec::with_capacity(initial.len());
        for g in initial {
            guests.push(TrackedGuest {
                id: g.id,
                first_open_ns: g.open.then_some(settled),
            });
        }
        Self {
            guests,
            last_io_ns: None,
        }
    }

    /// Classifies current foreground activity from running guests and shutdown/transfer flags.
    pub fn classify(
        &mut self,
        guests: &[GuestSample],
        other_running: bool,
        file_transfer_busy: bool,
        session_ending: bool,
        now_ns: u64,
    ) -> CreateActivity {
        if guests.is_empty() {
            if !self.guests.is_empty() {
                self.guests.clear();
            }
        } else {
            self.guests.retain(|t| guests.iter().any(|g| g.id == t.id));
        }
        let mut any_starting = false;
        for g in guests {
            if let Some(tracked) = self.guests.iter_mut().find(|t| t.id == g.id) {
                if g.open && tracked.first_open_ns.is_none() {
                    tracked.first_open_ns = Some(now_ns);
                }
                if tracked
                    .first_open_ns
                    .is_none_or(|t0| now_ns.saturating_sub(t0) < STARTUP_QUIET_NS)
                {
                    any_starting = true;
                }
            } else {
                let first_open_ns = g.open.then_some(now_ns);
                self.guests.push(TrackedGuest {
                    id: g.id,
                    first_open_ns,
                });
                any_starting = true;
            }
        }
        if session_ending {
            return CreateActivity::IdleOrEnding;
        }
        if any_starting || file_transfer_busy {
            return CreateActivity::ProgramStarting;
        }
        if !guests.is_empty() || other_running {
            return CreateActivity::ProgramRunning;
        }
        CreateActivity::IdleOrEnding
    }

    /// Records completion of one write or sync RPC so paced steps pause cleanly after I/O.
    pub fn note_io_done(&mut self, now_ns: u64) {
        self.last_io_ns = Some(now_ns);
    }

    /// Chooses the next action for the creation loop under `activity` at timestamp `now_ns`.
    pub fn next_step(
        &self,
        written: u64,
        total: u64,
        since_sync: u64,
        activity: CreateActivity,
        now_ns: u64,
    ) -> CreateStep {
        if written >= total {
            if since_sync == 0 {
                return CreateStep::Done;
            }
            if activity == CreateActivity::ProgramStarting {
                return CreateStep::Pause {
                    wait_ns: START_PAUSE_NS,
                };
            }
            if activity == CreateActivity::ProgramRunning
                && let Some(last) = self.last_io_ns
            {
                let elapsed = now_ns.saturating_sub(last);
                if elapsed < PACED_STEP_PAUSE_NS {
                    return CreateStep::Pause {
                        wait_ns: PACED_STEP_PAUSE_NS - elapsed,
                    };
                }
            }
            return CreateStep::Sync;
        }
        match activity {
            CreateActivity::ProgramStarting => CreateStep::Pause {
                wait_ns: START_PAUSE_NS,
            },
            CreateActivity::ProgramRunning => {
                if let Some(last) = self.last_io_ns {
                    let elapsed = now_ns.saturating_sub(last);
                    if elapsed < PACED_STEP_PAUSE_NS {
                        return CreateStep::Pause {
                            wait_ns: PACED_STEP_PAUSE_NS - elapsed,
                        };
                    }
                }
                if since_sync >= PACED_SYNC_INTERVAL_BYTES {
                    CreateStep::Sync
                } else {
                    let len = (total - written).min(PACED_WRITE_CHUNK_BYTES as u64) as usize;
                    CreateStep::Write {
                        offset: written,
                        len,
                    }
                }
            }
            CreateActivity::IdleOrEnding => match next_chunk_step(written, total, since_sync) {
                ChunkStep::Write { offset, len } => CreateStep::Write { offset, len },
                ChunkStep::Sync => CreateStep::Sync,
                ChunkStep::Done => CreateStep::Done,
            },
        }
    }
}

fn append_size_human(bytes: u64, out: &mut String) {
    use crate::notices::push_u64_dec;
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    if bytes >= GIB {
        let tenths = bytes.saturating_mul(10).div_ceil(GIB);
        let whole = tenths / 10;
        let frac = tenths % 10;
        push_u64_dec(out, whole);
        if frac != 0 {
            out.push('.');
            push_u64_dec(out, frac);
        }
        out.push_str(" GB");
    } else {
        let mib = bytes.div_ceil(MIB).max(1);
        push_u64_dec(out, mib);
        out.push_str(" MB");
    }
}

/// Formats a byte count into `out` without extra heap allocations when reusing `out`.
pub fn format_size_human_into(bytes: u64, out: &mut String) {
    out.clear();
    append_size_human(bytes, out);
}

/// Formats a byte count for plain-language user messages (`"64 MB"`, `"1.5 GB"`, etc.).
pub fn format_size_human(bytes: u64) -> String {
    let mut out = String::with_capacity(16);
    append_size_human(bytes, &mut out);
    out
}

/// Computes the safety free-space reserve to leave untouched on a partition of `total_bytes`.
pub fn free_space_reserve(total_bytes: u64) -> u64 {
    (total_bytes / 10).clamp(MIN_FREE_RESERVE_BYTES, MAX_FREE_RESERVE_BYTES)
}

/// Estimates the 2 MiB-aligned store capacity needed to keep stored base containers alongside
/// `kept_programs` user programs (at 900 MiB upper bound plus 1/16 in-place update reserve).
pub const fn recommended_store_bytes(include_windows: bool, kept_programs: u64) -> u64 {
    let bases = ESTIMATED_LINUX_BASE_BYTES.saturating_add(if include_windows {
        ESTIMATED_WINDOWS_BASE_BYTES.saturating_add(ESTIMATED_AUX_BASE_BYTES)
    } else {
        ESTIMATED_AUX_BASE_BYTES
    });
    let kept = kept_programs.saturating_mul(ESTIMATED_KEPT_PROGRAM_BYTES);
    let kept_with_reserve = kept.saturating_add(kept / 16);
    let raw = SnapshotStoreIndex::DATA_BASE_OFFSET
        .saturating_add(bases)
        .saturating_add(kept_with_reserve);
    let mask = SLOT_ALIGN - 1;
    raw.saturating_add(mask) & !mask
}

const fn auto_cap_bytes(host_ram_bytes: u64) -> u64 {
    if host_ram_bytes == 0 {
        DEFAULT_AUTO_CAP_BYTES
    } else if host_ram_bytes <= 4 << 30 {
        MIN_AUTO_CAP_BYTES
    } else {
        let half = host_ram_bytes / 2;
        if half < MIN_AUTO_CAP_BYTES {
            MIN_AUTO_CAP_BYTES
        } else if half > MAX_AUTO_CAP_BYTES {
            MAX_AUTO_CAP_BYTES
        } else {
            half
        }
    }
}

/// Computes the target size in bytes for a newly created `/cranos/snapshots.img`.
///
/// The result is always a multiple of [`SLOT_ALIGN`] (`2 MiB`), at least [`MIN_STORE_BYTES`]
/// (`64 MiB`), leaves at least [`free_space_reserve`] untouched on the partition, uses at most
/// half of the remaining usable space (unless clamping up to `64 MiB` still fits within usable
/// space), and caps automatically based on physical RAM (`[1 GiB, 16 GiB]`).
pub fn plan_store_size(
    free_bytes: u64,
    total_bytes: u64,
    host_ram_bytes: u64,
) -> Result<u64, StoreInitError> {
    let reserve = free_space_reserve(total_bytes);
    let needed_free_bytes = reserve.saturating_add(MIN_STORE_BYTES);
    let usable = free_bytes.saturating_sub(reserve);
    if usable < MIN_STORE_BYTES {
        return Err(StoreInitError::InsufficientSpace {
            free_bytes,
            needed_free_bytes,
        });
    }
    let auto_cap = auto_cap_bytes(host_ram_bytes);
    let desired = (usable / 2).max(MIN_STORE_BYTES).min(usable).min(auto_cap);
    let aligned = desired & !(SLOT_ALIGN - 1);
    if aligned < MIN_STORE_BYTES {
        return Err(StoreInitError::InsufficientSpace {
            free_bytes,
            needed_free_bytes,
        });
    }
    Ok(aligned)
}

/// An existing store grows only when it gets at least this much.
pub const MIN_GROWTH_BYTES: u64 = 512 << 20;

/// The size for an existing store of `size_bytes`, or `None` when it stays as it is.
///
/// An older CranOS (for example an 8 GiB or 4 GiB store) or a previously tight disk can leave a
/// file smaller than what stored containers plus ten kept programs need. The file grows to the
/// baseline size of a new store while taking at most half of the remaining usable free space.
pub fn plan_growth(
    size_bytes: u64,
    free_bytes: u64,
    total_bytes: u64,
    host_ram_bytes: u64,
) -> Option<u64> {
    let usable = free_bytes.saturating_sub(free_space_reserve(total_bytes));
    let wanted = plan_store_size(
        free_bytes.saturating_add(size_bytes),
        total_bytes,
        host_ram_bytes,
    )
    .ok()?;
    let target = wanted.min(size_bytes.saturating_add(usable / 2)) & !(SLOT_ALIGN - 1);
    (target >= size_bytes.saturating_add(MIN_GROWTH_BYTES)).then_some(target)
}

/// Computes an expanded target size when an existing store experiences eviction or cannot fit
/// `needed_bytes` alongside `used_bytes`, growing smoothly beyond [`MAX_AUTO_CAP_BYTES`] up to
/// [`MAX_GROWTH_CAP_BYTES`] while leaving [`free_space_reserve`] untouched and taking at most
/// half of remaining usable free space.
pub fn plan_demand_growth(
    size_bytes: u64,
    used_bytes: u64,
    needed_bytes: u64,
    free_bytes: u64,
    total_bytes: u64,
    host_ram_bytes: u64,
) -> Option<u64> {
    if let Some(baseline) = plan_growth(size_bytes, free_bytes, total_bytes, host_ram_bytes) {
        return Some(baseline);
    }
    let growth_cap = if host_ram_bytes != 0 && host_ram_bytes <= 4 << 30 {
        (4 << 30).min(MAX_GROWTH_CAP_BYTES)
    } else {
        MAX_GROWTH_CAP_BYTES
    };
    if size_bytes >= growth_cap {
        return None;
    }
    let usable = free_bytes.saturating_sub(free_space_reserve(total_bytes));
    let max_add = usable / 2;
    if max_add < MIN_GROWTH_BYTES {
        return None;
    }
    let need_with_headroom = needed_bytes
        .saturating_add(needed_bytes / 8)
        .max(MIN_GROWTH_BYTES);
    let desired_total = used_bytes
        .saturating_add(SnapshotStoreIndex::DATA_BASE_OFFSET)
        .saturating_add(need_with_headroom)
        .max(size_bytes.saturating_add(DEMAND_GROWTH_STEP_BYTES));
    let target = desired_total
        .min(growth_cap)
        .min(size_bytes.saturating_add(max_add))
        & !(SLOT_ALIGN - 1);
    (target >= size_bytes.saturating_add(MIN_GROWTH_BYTES)).then_some(target)
}

/// Validates an already-existing `/cranos/snapshots.img` entry without ever modifying it.
///
/// Returns the usable 2 MiB-aligned capacity or a clear explanation when the existing file cannot
/// be used as a snapshot store.
pub fn validate_existing_store(
    is_dir: bool,
    is_symlink: bool,
    size_bytes: u64,
) -> Result<u64, StoreInitError> {
    if is_dir || is_symlink {
        return Err(StoreInitError::UnsupportedExisting {
            reason: String::from(
                "An existing /cranos/snapshots.img is not a regular file, so CranOS left it untouched.",
            ),
        });
    }
    let aligned = size_bytes & !(SLOT_ALIGN - 1);
    if aligned < MIN_STORE_BYTES {
        let mut reason = String::with_capacity(96);
        reason.push_str("The existing /cranos/snapshots.img (");
        append_size_human(size_bytes, &mut reason);
        reason.push_str(") is smaller than 64 MB, so CranOS left it untouched.");
        return Err(StoreInitError::UnsupportedExisting { reason });
    }
    Ok(aligned)
}

/// Returns the next operation for the non-blocking chunked zero-write loop.
pub fn next_chunk_step(written: u64, total: u64, since_sync: u64) -> ChunkStep {
    if written >= total {
        if since_sync > 0 {
            ChunkStep::Sync
        } else {
            ChunkStep::Done
        }
    } else if since_sync >= SYNC_INTERVAL_BYTES {
        ChunkStep::Sync
    } else {
        let rem = total - written;
        let len = rem.min(WRITE_CHUNK_BYTES as u64) as usize;
        ChunkStep::Write {
            offset: written,
            len,
        }
    }
}
