//! The Linux kernel can be shared before it has seen a single application disk.
//! An image template is a later checkpoint. It still needs the exact ext4 image.
use crate::guest_memory::MAX_GUEST_RAM_MIB;
use crate::openai_sse::push_u64_dec;
use crate::vm_snapshot::{SNAPSHOT_COOKIE_VERSION_V2, SnapshotImage, SnapshotManifest};
use alloc::string::String;
use sha2::{Digest, Sha256};

/// The catalog accepts no '@' in image names. Only a diskless host job owns this slot.
pub const KEY: &str = "base:@linux";

/// Minimum enforced container memory limit (MiB), matching [`crate::frame_pool::auto_guest_resources`].
pub const MIN_MEMORY_LIMIT_MIB: usize = 64;

/// How a container's configured `memory_mib` applies when starting from `base:@linux`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CloneMemoryLimit {
    /// Automatic (`memory_mib == 0`): no per-container cgroup cap; the clone shares the
    /// common Linux's sparse demand-paged ceiling (`common_mem_mib`).
    Automatic { common_mem_mib: usize },
    /// Explicit cap (`limit_mib <= common_mem_mib`): enforced inside the clone via cgroup v2
    /// `memory.max = limit_mib MiB`.
    Capped {
        limit_mib: usize,
        common_mem_mib: usize,
    },
    /// Explicit size above the common Linux ceiling (`requested_mib > common_mem_mib`):
    /// the clone stays on `base:@linux` without booting a second Linux kernel, so it can
    /// use at most `common_mem_mib` MiB with no smaller cgroup cap applied.
    ClampedToCommon {
        requested_mib: usize,
        common_mem_mib: usize,
    },
}

impl CloneMemoryLimit {
    /// Returns the cgroup v2 `memory.max` limit in MiB to enforce inside the clone, or `None`
    /// when the container should leave `memory.max` unlimited (`max`).
    #[inline]
    pub const fn cgroup_limit_mib(self) -> Option<usize> {
        match self {
            Self::Capped { limit_mib, .. } => Some(limit_mib),
            Self::Automatic { .. } | Self::ClampedToCommon { .. } => None,
        }
    }

    /// Returns the effective memory ceiling in MiB available to the container.
    #[inline]
    pub const fn effective_mib(self) -> usize {
        match self {
            Self::Capped { limit_mib, .. } => limit_mib,
            Self::Automatic { common_mem_mib } | Self::ClampedToCommon { common_mem_mib, .. } => {
                common_mem_mib
            }
        }
    }

    /// Returns `true` when the container asked for more memory than `base:@linux` exposes.
    #[inline]
    pub const fn is_clamped(self) -> bool {
        matches!(self, Self::ClampedToCommon { .. })
    }
}

/// Resolves how a container's configured `memory_mib` (`0` = automatic) takes effect on a
/// `base:@linux` clone whose E820 RAM ceiling is `common_mem_mib` MiB.
#[inline]
pub const fn resolve_clone_memory_limit(
    configured_mib: usize,
    common_mem_mib: usize,
) -> CloneMemoryLimit {
    if configured_mib == 0 {
        return CloneMemoryLimit::Automatic { common_mem_mib };
    }
    let requested = if configured_mib < MIN_MEMORY_LIMIT_MIB {
        MIN_MEMORY_LIMIT_MIB
    } else if configured_mib > MAX_GUEST_RAM_MIB {
        MAX_GUEST_RAM_MIB
    } else {
        configured_mib
    };
    if requested <= common_mem_mib {
        CloneMemoryLimit::Capped {
            limit_mib: requested,
            common_mem_mib,
        }
    } else {
        CloneMemoryLimit::ClampedToCommon {
            requested_mib: requested,
            common_mem_mib,
        }
    }
}

/// Appends the `mem=<N>` or `mem=max` live-session wake cookie flag onto `out`
/// (comma-separated if `out` is already non-empty).
pub fn write_memory_limit_flag_into(limit: CloneMemoryLimit, out: &mut String) {
    if !out.is_empty() {
        out.push(',');
    }
    out.push_str("mem=");
    match limit.cgroup_limit_mib() {
        Some(mib) => push_u64_dec(out, mib as u64),
        None => out.push_str("max"),
    }
}

/// Parses a `mem=<N>` or `mem=max` token from comma-separated `SnapshotCookie.launch_flags`.
///
/// Returns `Some(Some(mib))` for a valid MiB cap (`64..=8192`), `Some(None)` for `mem=max`,
/// or `None` when absent or invalid.
pub fn parse_memory_limit_flag(flags: &str) -> Option<Option<usize>> {
    for token in flags.split(',') {
        let Some(val) = token.strip_prefix("mem=") else {
            continue;
        };
        if val == "max" {
            return Some(None);
        }
        if val.is_empty() || !val.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let mib = val.parse::<usize>().ok()?;
        if (MIN_MEMORY_LIMIT_MIB..=MAX_GUEST_RAM_MIB).contains(&mib) {
            return Some(Some(mib));
        }
        return None;
    }
    None
}

/// Injects `export CRANOS_MEMORY_MIB=<N>\n` into a guest launch script (after a leading shebang
/// line when present) if `limit` imposes a cgroup memory cap. Leaves the script untouched when
/// uncapped.
pub fn prepend_memory_limit_script(raw_script: String, limit: CloneMemoryLimit) -> String {
    let Some(mib) = limit.cgroup_limit_mib() else {
        return raw_script;
    };
    let mut out = String::with_capacity(raw_script.len() + 32);
    if raw_script.starts_with("#!")
        && let Some(nl) = raw_script.find('\n')
    {
        out.push_str(&raw_script[..=nl]);
        out.push_str("export CRANOS_MEMORY_MIB=");
        push_u64_dec(&mut out, mib as u64);
        out.push('\n');
        out.push_str(&raw_script[nl + 1..]);
    } else {
        out.push_str("export CRANOS_MEMORY_MIB=");
        push_u64_dec(&mut out, mib as u64);
        out.push('\n');
        out.push_str(&raw_script);
    }
    out
}

/// Writes the plain-language detail text for the container editor's `Memory` row into `out`.
///
/// `common_mem_mib` is `Some(mib)` when the container launches from `base:@linux` with an
/// E820 RAM ceiling of `mib` MiB, or `None` when the container boots its own VM with the
/// configured RAM size directly.
pub fn write_memory_setting_detail_into(
    configured_mib: usize,
    common_mem_mib: Option<usize>,
    out: &mut String,
) {
    out.clear();
    let Some(common_mib) = common_mem_mib.filter(|&m| m > 0) else {
        if configured_mib == 0 {
            out.push_str("Uses an automatic size for this computer.");
        }
        return;
    };
    match resolve_clone_memory_limit(configured_mib, common_mib) {
        CloneMemoryLimit::Automatic { common_mem_mib } => {
            out.push_str("Uses up to ");
            push_u64_dec(out, common_mem_mib as u64);
            out.push_str(" MB as needed.");
        }
        CloneMemoryLimit::Capped { limit_mib, .. } => {
            out.push_str("Limits this container to ");
            push_u64_dec(out, limit_mib as u64);
            out.push_str(" MB.");
        }
        CloneMemoryLimit::ClampedToCommon { common_mem_mib, .. } => {
            out.push_str("This computer gives Linux containers at most ");
            push_u64_dec(out, common_mem_mib as u64);
            out.push_str(" MB.");
        }
    }
}

/// Only the diskless PID 1 interprets the flags word as a CPU mask.
/// The requested count includes the boot processor of the guest.
pub fn affinity(vcpus: u8, allowed: u8) -> Option<u32> {
    (vcpus >= 2
        && vcpus as usize <= crate::mp_table::MAX_VM_VCPUS
        && (1..=vcpus).contains(&allowed))
    .then(|| (1u32 << allowed) - 1)
}

/// Hash the three immutable inputs in order. A caller can yield between chunks.
/// The domain also identifies the point at which PID 1 and the host stop the guest.
pub struct BootIdentity {
    hash: Sha256,
    bytes: u64,
}

impl BootIdentity {
    pub fn start(kernel_len: usize, initrd_len: usize, tools_len: usize) -> Self {
        let mut hash = Sha256::new();
        hash.update(b"cranos/linux-before-disks/1");
        for length in [kernel_len, initrd_len, tools_len] {
            hash.update((length as u64).to_le_bytes());
        }
        Self { hash, bytes: 0 }
    }

    pub fn add(&mut self, data: &[u8]) {
        self.hash.update(data);
        self.bytes += data.len() as u64;
    }

    pub fn finish(self) -> SnapshotImage {
        SnapshotImage {
            size: self.bytes,
            superblock_sha256: self.hash.finalize().into(),
        }
    }
}

/// A stale or incomplete capture cannot be used as a diskless guest. The ordinary
/// loader also checks the RAM size, processor count and contents of the boot files.
pub fn ready(manifest: &SnapshotManifest, cookie: u32) -> bool {
    cookie == SNAPSHOT_COOKIE_VERSION_V2
        && manifest.platform.as_ref().is_some_and(|p| {
            p.app_key == KEY
                && p.home_write_seq == 0
                && p.cookie_gpa != 0
                && manifest.vcpus.len() >= 2
                && p.smp_vcpus.len() == manifest.vcpus.len()
                && !p.virtio_devs.iter().any(|dev| dev.device_id == 2)
        })
}
