//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 23 runtime:
//! - **VMCALL Storage & File-Claim Portal** ([`VtxStorageClaimPortal`]): container-scoped mounts,
//!   exclusive file-claim lock acquisition & revocation, atomic rename + CRC32 fsync receipts, and
//!   zero-copy page-grant read/write with strict path-traversal rejection and 0 steady-state allocs.
//! - **VMCALL Clipboard & Intent Mediation** ([`VtxClipboardIntentBroker`]): immediate container->host
//!   copy reusing [`crate::clipboard::is_valid_mime`], fail-closed host->container policy gating
//!   reusing [`crate::clipboard::ClipboardPolicy`], and typed intent/URL handoff across isolated
//!   containers reusing [`crate::intent::MediaType`] with 0 steady-state allocs.
//! - **VMCALL CranVR Dual-Eye + Audio Sync Surface** ([`VtxCranVrSyncSurface`]): zero-copy dual-eye
//!   surface descriptor validated via [`crate::vr_bus::is_valid_nvenc_eye_size`], monotonic Venus 3D
//!   fence binding, and 48 kHz VirtIO-Sound PCM stream timestamp verification (`<= 8 ms` A/V skew)
//!   with 0 steady-state allocs.
//! - Unified [`VtxHostServicesHub`], IEEE CRC32-authenticated `CRNVTXH2` snapshot/restore with
//!   zero-alloc [`verify_crnvtxh2_noalloc`], embedded static 64-bit Ring-3 Linux `/init` ELF
//!   (`build_vtx_host_services_initramfs`), 4 MiB fallback guest
//!   (`populate_vtx_host_services_fallback_ram`), and fail-closed [`VtxHostServicesDualOsSummary`].

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::clipboard::{ClipboardPolicy, is_valid_mime};
use crate::intent::MediaType;
use crate::npt_plan::{PAGE_2M, PAGE_4K};
use crate::vr_bus::is_valid_nvenc_eye_size;
use crate::vtx_ept::{VmcsGuestState, VmcsValidationError, VmxCapabilities};
use crate::vtx_linux_zygote::{
    LINUX_BOOT_FLAG, LINUX_HDRS_MAGIC, VTX_LZ2_FALLBACK_CHUNKS, VtxLinuxBootError,
};
use crate::vtx_pci_smp_linux::{VTX_PCIE_ECAM_BASE, VtxAcpiTables};
use crate::vtx_smp::build_vtx_initramfs_with_init;
use crate::vtx_venus_v2_nested::{
    HC_ZYGOTE_HELLO, VTX_P22_WIN1_H, VTX_P22_WIN1_LOCAL_ID, VTX_P22_WIN1_W, VTX_P22_WIN2_H,
    VTX_P22_WIN2_LOCAL_ID, VTX_P22_WIN2_W, build_p22_present_template, build_p22_window_meta,
};
use crate::vtx_virtio_dual_os::{VtxVirtioModernError, gpa_range_valid};
use crate::win_snapshot::bin::{BinReader, BinWriter};
use crate::window_protocol_v2::{
    HC_WINDOW_META_V2, HC_WINDOW_PRESENT_V2, META_FLAG_HAS_FRAME, META_FLAG_RESIZABLE, PresentV2,
    WM_V2_MAGIC, WM_V2_PROBE_RBX, WM_V2_PROBE_RCX, WindowMetaV2,
};
use crate::zygote::{CAP_CGROUP2, CAP_NET, CAP_VENUS, CAP_VFS, CAP_WAYLAND, ZYGOTE_MAGIC};

// ============================================================================
// Phase 23 VMCALL Hypercall Numbers & Architectural Constants
// ============================================================================

/// VMCALL: acquire exclusive container-scoped file-claim lock (`0xC4A0_0030`).
pub const HC_VTX_STOR_CLAIM: u64 = 0xC4A0_0030;
/// VMCALL: zero-copy read through an owned file-claim token (`0xC4A0_0031`).
pub const HC_VTX_STOR_READ: u64 = 0xC4A0_0031;
/// VMCALL: zero-copy write through an owned writable file-claim token (`0xC4A0_0032`).
pub const HC_VTX_STOR_WRITE: u64 = 0xC4A0_0032;
/// VMCALL: atomic rename + deterministic CRC32 fsync receipt (`0xC4A0_0033`).
pub const HC_VTX_STOR_RENAME_FSYNC: u64 = 0xC4A0_0033;
/// VMCALL: explicitly release an owned file-claim lock (`0xC4A0_0034`).
pub const HC_VTX_STOR_RELEASE: u64 = 0xC4A0_0034;

/// VMCALL: immediate container -> host multi-MIME clipboard copy (`0xC4A0_0038`).
pub const HC_VTX_CLIP_COPY: u64 = 0xC4A0_0038;
/// VMCALL: policy-gated host -> container clipboard paste (`0xC4A0_0039`).
pub const HC_VTX_CLIP_PASTE: u64 = 0xC4A0_0039;
/// VMCALL: send typed intent / URL handoff to target container (`0xC4A0_003A`).
pub const HC_VTX_INTENT_SEND: u64 = 0xC4A0_003A;
/// VMCALL: receive next pending typed intent for calling container (`0xC4A0_003B`).
pub const HC_VTX_INTENT_RECV: u64 = 0xC4A0_003B;

/// VMCALL: submit zero-copy CranVR dual-eye + Venus 3D fence + 48 kHz audio sync frame (`0xC4A0_003E`).
pub const HC_VTX_VR_SUBMIT_FRAME: u64 = 0xC4A0_003E;

/// Phase 23 lifecycle VMCALL: checkpoint booted Linux 6.18.65 base (`0x5633_0001`).
pub const VTX_P23_VMCALL_CHECKPOINT: u64 = 0x5633_0001;
/// Phase 23 lifecycle VMCALL: run Venus 3D fenced submit for VR frame binding (`0x5633_0002`).
pub const VTX_P23_VMCALL_VENUS_3D: u64 = 0x5633_0002;
/// Phase 23 lifecycle VMCALL: host grants explicit Manual clipboard approval (`0x5633_0003`).
pub const VTX_P23_VMCALL_APPROVE_CLIP: u64 = 0x5633_0003;
/// Phase 23 lifecycle VMCALL: Linux production container completion report (`0x5633_0004`).
pub const VTX_P23_VMCALL_DONE: u64 = 0x5633_0004;

/// Fixed container IDs used in Phase 23 Dual-OS + Rogue Fault-Isolation coexistence.
pub const VTX_P23_LINUX_CONTAINER_ID: u32 = 1;
/// Container ID for the 2-vCPU OVMF Windows-ready sibling container.
pub const VTX_P23_OVMF_CONTAINER_ID: u32 = 2;
/// Container ID for the adversarial fault/crash container.
pub const VTX_P23_ROGUE_CONTAINER_ID: u32 = 3;

/// Maximum registered container mount scopes (`8`, inline zero-alloc).
pub const VTX_STOR_MAX_MOUNTS: usize = 8;
/// Maximum hosted files in [`VtxStorageClaimPortal`] (`16`, inline zero-alloc).
pub const VTX_STOR_MAX_FILES: usize = 16;
/// Maximum active exclusive file-claim locks (`16`, inline zero-alloc).
pub const VTX_STOR_MAX_CLAIMS: usize = 16;
/// Maximum UTF-8 path bytes for storage portal paths (`128 B`).
pub const VTX_STOR_MAX_PATH: usize = 128;
/// Maximum inline zero-copy file buffer bytes (`1024 B`).
pub const VTX_STOR_MAX_FILE_BYTES: usize = 1024;

/// Maximum container slots tracked by [`VtxClipboardIntentBroker`] (`8`).
pub const VTX_CLIP_MAX_CONTAINERS: usize = 8;
/// Maximum inline MIME type string length (`64 B`).
pub const VTX_CLIP_MAX_MIME: usize = 64;
/// Maximum inline clipboard payload bytes (`1024 B`).
pub const VTX_CLIP_MAX_BYTES: usize = 1024;
/// Maximum pending typed intents queued inline (`16`).
pub const VTX_INTENT_MAX_PENDING: usize = 16;
/// Maximum UTF-8 intent URI/path bytes (`192 B`).
pub const VTX_INTENT_MAX_URI: usize = 192;

/// Wire magic for [`VtxVrEyeAudioDescriptor`] (`"VR23"`).
pub const VTX_VR_DESC_MAGIC: u32 = 0x5652_3233;
/// Wire version for [`VtxVrEyeAudioDescriptor`].
pub const VTX_VR_DESC_VERSION: u32 = 1;
/// Exact wire byte length of [`VtxVrEyeAudioDescriptor`] (`64 B`).
pub const VTX_VR_DESC_WIRE_BYTES: usize = 64;
/// Maximum permitted VR video/audio presentation timestamp skew (`8,000 µs` = 8 ms).
pub const VTX_VR_MAX_AV_SKEW_US: u64 = 8_000;
/// Maximum zero-copy per-eye sample grant read during VR verification (`4096 B`).
pub const VTX_VR_MAX_EYE_SAMPLE_BYTES: usize = 4096;
/// Default CranVR unfoveated per-eye width (`1680 px`, valid Turing NVENC even size).
pub const VTX_VR_DEFAULT_EYE_W: u32 = 1680;
/// Default CranVR unfoveated per-eye height (`1680 px`).
pub const VTX_VR_DEFAULT_EYE_H: u32 = 1680;

/// Magic header for IEEE CRC32-authenticated Phase 23 host-services snapshot (`"CRNVTXH2"`).
pub const CRNVTXH2_MAGIC: [u8; 8] = *b"CRNVTXH2";
/// Format version for `CRNVTXH2`.
pub const CRNVTXH2_VERSION: u32 = 1;

/// Ring-3 `/init` private RW scratch virtual address (`8 KiB`, 2 resident pages).
pub const VTX_P23_RW_BASE_VA: u64 = 0x0040_2000;
/// Fallback 4 MiB guest private work buffer GPA (`1 MiB`).
pub const VTX_P23_FALLBACK_WORK_GPA: u64 = 0x0010_0000;
/// Base private sentinel written before checkpoint (`"HS23"`).
pub const VTX_P23_BASE_SENTINEL: u64 = 0x4853_3233_0000_BA5E;
/// Mutated sentinel written by live Linux Container 1 after sub-ms CoW fork.
pub const VTX_P23_LINUX_DONE_SENTINEL: u64 = 0x4853_3233_1111_D04E;

/// Expected guest assertion bitmask at `VTX_P23_VMCALL_DONE` (bits `0..=11` = `0x0FFF`).
pub const VTX_P23_VERDICT_MASK: u64 = 0x0FFF;

/// Storage claim path used by Linux Container 1.
pub const VTX_P23_STOR_SRC_PATH: &str = "/work/draft.txt";
/// Atomic rename destination path used by Linux Container 1.
pub const VTX_P23_STOR_DST_PATH: &str = "/work/final.txt";
/// Path traversal attack string that must always be rejected fail-closed.
pub const VTX_P23_STOR_TRAVERSAL_PATH: &str = "/work/../etc/shadow";
/// Payload written by Linux Container 1 into `/work/draft.txt` -> `/work/final.txt`.
pub const VTX_P23_STOR_PAYLOAD: &[u8] = b"CRANOS_VTX_STOR_ATOMIC_V23";
/// Clipboard MIME type copied by Linux Container 1.
pub const VTX_P23_CLIP_MIME: &str = "text/plain;charset=utf-8";
/// Clipboard payload copied by Linux Container 1 to host.
pub const VTX_P23_CLIP_COPY_DATA: &[u8] = b"FROM_LINUX_CONTAINER_V23";
/// Host clipboard secret delivered to Container 1 ONLY after explicit Manual approval.
pub const VTX_P23_HOST_CLIP_DATA: &[u8] = b"HOST_APPROVED_SECRET_V23";
/// Typed intent URL sent from Linux Container 1 to OVMF Container 2.
pub const VTX_P23_INTENT_URI: &str = "https://cranos.dev/docs/vtx-phase23";

/// Balloon transfer size in Stage 1 (`4 MiB` = 2 × 2 MiB chunks = 1,024 × 4 KiB pages).
pub const VTX_P23_BALLOON_TRANSFER_CHUNKS: usize = 2;
/// Balloon transfer page count (`1,024` × 4 KiB pages = 4 MiB).
pub const VTX_P23_BALLOON_TRANSFER_PAGES: u32 = 1024;

// ============================================================================
// Fast Table-Driven IEEE 802.3 CRC32 (Bit-Exact Parity with `vtx_mmio::crc32_ieee`)
// ============================================================================

const CRC32_IEEE_TABLES: [[u32; 256]; 4] = {
    let mut tables = [[0u32; 256]; 4];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut b = 0;
        while b < 8 {
            c = if (c & 1) != 0 {
                (c >> 1) ^ 0xEDB8_8320
            } else {
                c >> 1
            };
            b += 1;
        }
        tables[0][i] = c;
        i += 1;
    }
    let mut t = 1usize;
    while t < 4 {
        let mut j = 0usize;
        while j < 256 {
            let prev = tables[t - 1][j];
            tables[t][j] = (prev >> 8) ^ tables[0][(prev & 0xFF) as usize];
            j += 1;
        }
        t += 1;
    }
    tables
};

#[inline]
fn crc32_ieee_update(mut crc: u32, data: &[u8]) -> u32 {
    let (chunks, tail) = data.as_chunks::<4>();
    for &c in chunks {
        crc ^= u32::from_le_bytes(c);
        crc = CRC32_IEEE_TABLES[3][(crc & 0xFF) as usize]
            ^ CRC32_IEEE_TABLES[2][((crc >> 8) & 0xFF) as usize]
            ^ CRC32_IEEE_TABLES[1][((crc >> 16) & 0xFF) as usize]
            ^ CRC32_IEEE_TABLES[0][(crc >> 24) as usize];
    }
    for &b in tail {
        crc = (crc >> 8) ^ CRC32_IEEE_TABLES[0][((crc ^ u32::from(b)) & 0xFF) as usize];
    }
    crc
}

/// Slice-by-4 IEEE 802.3 CRC32 (`0xEDB8_8320`), bit-exact with [`crate::vtx_mmio::crc32_ieee`].
#[inline]
pub fn crc32_ieee_fast(data: &[u8]) -> u32 {
    !crc32_ieee_update(0xFFFF_FFFF, data)
}

// ============================================================================
// Path & URI Validation Helpers (Pure-Safe, Zero-Alloc, Fail-Closed)
// ============================================================================

/// Strictly validates a container-scoped storage path (absolute `/...`, ASCII printable,
/// no `..`, no `.`, no `//`, no `\`, no NUL, length `<= VTX_STOR_MAX_PATH`).
pub fn is_safe_storage_path(path: &[u8]) -> bool {
    if path.len() < 2 || path.len() > VTX_STOR_MAX_PATH || path[0] != b'/' {
        return false;
    }
    if path.ends_with(b"/") {
        return false;
    }
    if path
        .iter()
        .any(|&b| b == 0 || b == b'\\' || !(0x21..=0x7E).contains(&b))
    {
        return false;
    }
    for seg in path[1..].split(|&b| b == b'/') {
        if seg.is_empty() || seg == b"." || seg == b".." {
            return false;
        }
    }
    true
}

fn path_matches_prefix(path: &[u8], prefix: &[u8]) -> bool {
    if prefix.is_empty() || path.len() <= prefix.len() {
        return false;
    }
    &path[..prefix.len()] == prefix && path[prefix.len()] == b'/'
}

/// Validates and classifies a typed cross-container intent URI or document filename.
/// Rejects control chars, `javascript:`, `file:`, `data:`, and `..` path traversal.
pub fn validate_and_classify_intent(uri: &[u8]) -> Option<MediaType> {
    if uri.len() < 3 || uri.len() > VTX_INTENT_MAX_URI {
        return None;
    }
    if uri
        .iter()
        .any(|&b| b == 0 || b == b'\r' || b == b'\n' || b == b'\\' || !(0x20..=0x7E).contains(&b))
    {
        return None;
    }
    let s = core::str::from_utf8(uri).ok()?;
    if s.contains("..") {
        return None;
    }
    let mut lower_prefix = [0u8; 12];
    let plen = uri.len().min(lower_prefix.len());
    for (dst, &src) in lower_prefix[..plen].iter_mut().zip(&uri[..plen]) {
        *dst = src.to_ascii_lowercase();
    }
    let lp = &lower_prefix[..plen];
    if lp.starts_with(b"javascript:")
        || lp.starts_with(b"file:")
        || lp.starts_with(b"data:")
        || lp.starts_with(b"vbscript:")
    {
        return None;
    }
    if lp.starts_with(b"https://") || lp.starts_with(b"http://") || lp.starts_with(b"cranos://") {
        return Some(MediaType::WebLink);
    }
    if lp.starts_with(b"mailto:") {
        return Some(MediaType::MailLink);
    }
    // Otherwise allow only clean single-segment filename without leading '/'!
    if uri[0] == b'/' || s.contains('/') || s.contains(':') {
        return None;
    }
    Some(MediaType::detect(s, None))
}

fn media_type_code(mt: MediaType) -> u32 {
    match mt {
        MediaType::WebLink => 1,
        MediaType::MailLink => 2,
        MediaType::PlainText => 3,
        MediaType::SourceCode => 4,
        MediaType::Markdown => 5,
        MediaType::ImagePng => 6,
        MediaType::Pdf => 7,
        _ => 99,
    }
}

// ============================================================================
// Part 1: VMCALL Storage & File-Claim Portal (`VtxStorageClaimPortal`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StorageMount {
    active: bool,
    container_id: u32,
    writable: bool,
    prefix_len: u8,
    prefix: [u8; 64],
}

impl Default for StorageMount {
    fn default() -> Self {
        Self {
            active: false,
            container_id: 0,
            writable: false,
            prefix_len: 0,
            prefix: [0u8; 64],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StorageFile {
    active: bool,
    is_symlink: bool,
    path_len: u8,
    path: [u8; VTX_STOR_MAX_PATH],
    data_len: u16,
    data: [u8; VTX_STOR_MAX_FILE_BYTES],
}

impl Default for StorageFile {
    fn default() -> Self {
        Self {
            active: false,
            is_symlink: false,
            path_len: 0,
            path: [0u8; VTX_STOR_MAX_PATH],
            data_len: 0,
            data: [0u8; VTX_STOR_MAX_FILE_BYTES],
        }
    }
}

/// Active exclusive file-claim lock record stored inline in [`VtxStorageClaimPortal`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxFileClaim {
    pub active: bool,
    pub token: u64,
    pub container_id: u32,
    pub file_idx: u8,
    pub writable: bool,
}

/// Zero-allocation VMCALL Storage & File-Claim Portal enforcing per-container mount allowlists,
/// exclusive claim locks, atomic rename + CRC32 fsync receipts, and instant crash revocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxStorageClaimPortal {
    mounts: [StorageMount; VTX_STOR_MAX_MOUNTS],
    files: [StorageFile; VTX_STOR_MAX_FILES],
    claims: [VtxFileClaim; VTX_STOR_MAX_CLAIMS],
    next_token: u64,
    fsync_epoch: u32,
    pub claims_acquired: u64,
    pub claims_released: u64,
    pub claims_revoked: u64,
    pub reads_ok: u64,
    pub writes_ok: u64,
    pub renames_fsynced: u64,
    pub ops_denied: u64,
    pub last_fsync_receipt: u64,
}

impl VtxStorageClaimPortal {
    /// Creates an empty zero-allocation storage claim portal.
    pub fn new() -> Self {
        Self {
            mounts: [StorageMount::default(); VTX_STOR_MAX_MOUNTS],
            files: [StorageFile::default(); VTX_STOR_MAX_FILES],
            claims: [VtxFileClaim::default(); VTX_STOR_MAX_CLAIMS],
            next_token: 1,
            fsync_epoch: 1,
            claims_acquired: 0,
            claims_released: 0,
            claims_revoked: 0,
            reads_ok: 0,
            writes_ok: 0,
            renames_fsynced: 0,
            ops_denied: 0,
            last_fsync_receipt: 0,
        }
    }

    /// Configures the default Phase 23 isolated mounts & seed files for Linux Container 1,
    /// OVMF Container 2, and Rogue Container 3.
    pub fn new_phase23_default() -> Self {
        let mut p = Self::new();
        let _ = p.add_mount(VTX_P23_LINUX_CONTAINER_ID, "/work", true);
        let _ = p.add_mount(VTX_P23_LINUX_CONTAINER_ID, "/shared", false);
        let _ = p.add_mount(VTX_P23_OVMF_CONTAINER_ID, "/win_work", true);
        let _ = p.add_mount(VTX_P23_ROGUE_CONTAINER_ID, "/rogue", true);
        let _ = p.seed_file(VTX_P23_STOR_SRC_PATH, b"INITIAL_DRAFT_V23", false);
        let _ = p.seed_file("/shared/readme.txt", b"READ_ONLY_SHARED_V23", false);
        let _ = p.seed_file("/shared/escape_link", b"/etc/shadow", true);
        let _ = p.seed_file("/win_work/state.dat", b"OVMF_PRIVATE_STATE_V23", false);
        let _ = p.seed_file("/rogue/scratch.bin", b"ROGUE_TMP", false);
        p
    }

    /// Registers a per-container directory mount scope (`prefix` e.g. `"/work"`).
    pub fn add_mount(&mut self, container_id: u32, prefix: &str, writable: bool) -> bool {
        let pb = prefix.as_bytes();
        if container_id == 0 || pb.len() < 2 || pb.len() > 64 || !is_safe_storage_path(pb) {
            return false;
        }
        if let Some(slot) = self.mounts.iter_mut().find(|m| !m.active) {
            let mut buf = [0u8; 64];
            buf[..pb.len()].copy_from_slice(pb);
            *slot = StorageMount {
                active: true,
                container_id,
                writable,
                prefix_len: pb.len() as u8,
                prefix: buf,
            };
            true
        } else {
            false
        }
    }

    /// Seeds a hosted file (or symlink trap when `is_symlink == true`).
    pub fn seed_file(&mut self, path: &str, data: &[u8], is_symlink: bool) -> bool {
        let pb = path.as_bytes();
        if !is_safe_storage_path(pb) || data.len() > VTX_STOR_MAX_FILE_BYTES {
            return false;
        }
        if self.find_file_idx(pb).is_some() {
            return false;
        }
        if let Some(slot) = self.files.iter_mut().find(|f| !f.active) {
            let mut pbuf = [0u8; VTX_STOR_MAX_PATH];
            pbuf[..pb.len()].copy_from_slice(pb);
            let mut dbuf = [0u8; VTX_STOR_MAX_FILE_BYTES];
            dbuf[..data.len()].copy_from_slice(data);
            *slot = StorageFile {
                active: true,
                is_symlink,
                path_len: pb.len() as u8,
                path: pbuf,
                data_len: data.len() as u16,
                data: dbuf,
            };
            true
        } else {
            false
        }
    }

    /// Returns the number of currently active exclusive file claims.
    #[inline]
    pub fn active_claim_count(&self) -> usize {
        self.claims.iter().filter(|c| c.active).count()
    }

    /// Returns the number of currently active claims held by `container_id`.
    #[inline]
    pub fn container_claim_count(&self, container_id: u32) -> usize {
        self.claims
            .iter()
            .filter(|c| c.active && c.container_id == container_id)
            .count()
    }

    /// Reads hosted file bytes directly by path for host verification.
    pub fn file_bytes(&self, path: &str) -> Option<&[u8]> {
        let idx = self.find_file_idx(path.as_bytes())?;
        let f = &self.files[idx];
        Some(&f.data[..usize::from(f.data_len)])
    }

    fn find_file_idx(&self, path: &[u8]) -> Option<usize> {
        self.files
            .iter()
            .position(|f| f.active && &f.path[..usize::from(f.path_len)] == path)
    }

    fn check_mount(&self, container_id: u32, path: &[u8], need_write: bool) -> bool {
        if container_id == 0 || !is_safe_storage_path(path) {
            return false;
        }
        self.mounts.iter().any(|m| {
            m.active
                && m.container_id == container_id
                && (!need_write || m.writable)
                && path_matches_prefix(path, &m.prefix[..usize::from(m.prefix_len)])
        })
    }

    /// Acquires an exclusive file-claim lock for `container_id` on `path` with zero allocations.
    pub fn claim(&mut self, container_id: u32, path: &[u8], want_write: bool) -> Option<u64> {
        if !self.check_mount(container_id, path, want_write) {
            self.ops_denied = self.ops_denied.saturating_add(1);
            return None;
        }
        let Some(fidx) = self.find_file_idx(path) else {
            self.ops_denied = self.ops_denied.saturating_add(1);
            return None;
        };
        if self.files[fidx].is_symlink {
            self.ops_denied = self.ops_denied.saturating_add(1);
            return None;
        }
        // Exclusive lock: reject if already claimed by ANY active lock!
        if self
            .claims
            .iter()
            .any(|c| c.active && usize::from(c.file_idx) == fidx)
        {
            self.ops_denied = self.ops_denied.saturating_add(1);
            return None;
        }
        let Some(slot) = self.claims.iter_mut().find(|c| !c.active) else {
            self.ops_denied = self.ops_denied.saturating_add(1);
            return None;
        };
        let token = self.next_token;
        self.next_token = self.next_token.wrapping_add(1).max(1);
        *slot = VtxFileClaim {
            active: true,
            token,
            container_id,
            file_idx: fidx as u8,
            writable: want_write,
        };
        self.claims_acquired = self.claims_acquired.saturating_add(1);
        Some(token)
    }

    /// Zero-copy read via an owned claim token directly into `write_guest` closure.
    pub fn read_claimed<W>(
        &mut self,
        container_id: u32,
        token: u64,
        offset: usize,
        max_len: usize,
        dst_gva: u64,
        write_guest: &mut W,
    ) -> Option<usize>
    where
        W: FnMut(u64, &[u8]) -> bool,
    {
        if token == 0 || dst_gva == 0 || max_len == 0 {
            self.ops_denied = self.ops_denied.saturating_add(1);
            return None;
        }
        let Some(claim) = self
            .claims
            .iter()
            .find(|c| c.active && c.token == token && c.container_id == container_id)
        else {
            self.ops_denied = self.ops_denied.saturating_add(1);
            return None;
        };
        let f = &self.files[usize::from(claim.file_idx)];
        let flen = usize::from(f.data_len);
        if offset > flen {
            self.ops_denied = self.ops_denied.saturating_add(1);
            return None;
        }
        let take = (flen - offset).min(max_len);
        if take > 0 && !write_guest(dst_gva, &f.data[offset..offset + take]) {
            self.ops_denied = self.ops_denied.saturating_add(1);
            return None;
        }
        self.reads_ok = self.reads_ok.saturating_add(1);
        Some(take)
    }

    /// Zero-copy write via an owned writable claim token from `read_guest` closure.
    pub fn write_claimed<R>(
        &mut self,
        container_id: u32,
        token: u64,
        offset: usize,
        len: usize,
        src_gva: u64,
        read_guest: &mut R,
    ) -> Option<usize>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
    {
        if token == 0
            || src_gva == 0
            || len == 0
            || offset
                .checked_add(len)
                .is_none_or(|e| e > VTX_STOR_MAX_FILE_BYTES)
        {
            self.ops_denied = self.ops_denied.saturating_add(1);
            return None;
        }
        let Some(claim) = self
            .claims
            .iter()
            .find(|c| c.active && c.token == token && c.container_id == container_id && c.writable)
        else {
            self.ops_denied = self.ops_denied.saturating_add(1);
            return None;
        };
        let fidx = usize::from(claim.file_idx);
        let old_len = usize::from(self.files[fidx].data_len);
        if len <= 256 {
            let mut stage = [0u8; 256];
            if !read_guest(src_gva, &mut stage[..len]) {
                self.ops_denied = self.ops_denied.saturating_add(1);
                return None;
            }
            let f = &mut self.files[fidx];
            if offset > old_len {
                f.data[old_len..offset].fill(0);
            }
            f.data[offset..offset + len].copy_from_slice(&stage[..len]);
            f.data_len = if offset == 0 {
                if old_len > len {
                    f.data[len..old_len].fill(0);
                }
                len as u16
            } else {
                f.data_len.max((offset + len) as u16)
            };
        } else {
            let mut stage = [0u8; VTX_STOR_MAX_FILE_BYTES];
            if !read_guest(src_gva, &mut stage[..len]) {
                self.ops_denied = self.ops_denied.saturating_add(1);
                return None;
            }
            let f = &mut self.files[fidx];
            if offset > old_len {
                f.data[old_len..offset].fill(0);
            }
            f.data[offset..offset + len].copy_from_slice(&stage[..len]);
            f.data_len = if offset == 0 {
                if old_len > len {
                    f.data[len..old_len].fill(0);
                }
                len as u16
            } else {
                f.data_len.max((offset + len) as u16)
            };
        }
        self.writes_ok = self.writes_ok.saturating_add(1);
        Some(len)
    }

    /// Atomically renames a claimed writable file within the caller's writable mount scope and
    /// emits a deterministic `(fsync_epoch << 32) | crc32(path || data)` receipt.
    pub fn rename_and_fsync(
        &mut self,
        container_id: u32,
        token: u64,
        new_path: &[u8],
    ) -> Option<u64> {
        if token == 0 || !self.check_mount(container_id, new_path, true) {
            self.ops_denied = self.ops_denied.saturating_add(1);
            return None;
        }
        let Some(claim) = self
            .claims
            .iter()
            .find(|c| c.active && c.token == token && c.container_id == container_id && c.writable)
        else {
            self.ops_denied = self.ops_denied.saturating_add(1);
            return None;
        };
        let fidx = usize::from(claim.file_idx);
        if let Some(existing) = self.find_file_idx(new_path)
            && existing != fidx
        {
            self.ops_denied = self.ops_denied.saturating_add(1);
            return None;
        }
        let f = &mut self.files[fidx];
        let old_plen = usize::from(f.path_len);
        if old_plen > new_path.len() {
            f.path[new_path.len()..old_plen].fill(0);
        }
        f.path[..new_path.len()].copy_from_slice(new_path);
        f.path_len = new_path.len() as u8;
        let dlen = usize::from(f.data_len);
        let crc = !crc32_ieee_update(crc32_ieee_update(0xFFFF_FFFF, new_path), &f.data[..dlen]);
        let epoch = self.fsync_epoch;
        self.fsync_epoch = self.fsync_epoch.wrapping_add(1).max(1);
        let receipt = (u64::from(epoch) << 32) | u64::from(crc);
        self.renames_fsynced = self.renames_fsynced.saturating_add(1);
        self.last_fsync_receipt = receipt;
        Some(receipt)
    }

    /// Explicitly releases an owned file-claim lock.
    pub fn release(&mut self, container_id: u32, token: u64) -> bool {
        if token == 0 {
            self.ops_denied = self.ops_denied.saturating_add(1);
            return false;
        }
        if let Some(slot) = self
            .claims
            .iter_mut()
            .find(|c| c.active && c.token == token && c.container_id == container_id)
        {
            *slot = VtxFileClaim::default();
            self.claims_released = self.claims_released.saturating_add(1);
            true
        } else {
            self.ops_denied = self.ops_denied.saturating_add(1);
            false
        }
    }

    /// Force-revokes 100% of exclusive claims held by a crashed or terminated container without
    /// disturbing any sibling container's locks.
    pub fn revoke_all_for_container(&mut self, container_id: u32) -> u32 {
        let mut revoked = 0u32;
        for c in &mut self.claims {
            if c.active && c.container_id == container_id {
                *c = VtxFileClaim::default();
                revoked += 1;
            }
        }
        self.claims_revoked = self.claims_revoked.saturating_add(u64::from(revoked));
        revoked
    }

    fn encode(&self, w: &mut BinWriter) {
        w.put_u64(self.next_token);
        w.put_u32(self.fsync_epoch);
        w.put_u64(self.claims_acquired);
        w.put_u64(self.claims_released);
        w.put_u64(self.claims_revoked);
        w.put_u64(self.reads_ok);
        w.put_u64(self.writes_ok);
        w.put_u64(self.renames_fsynced);
        w.put_u64(self.ops_denied);
        w.put_u64(self.last_fsync_receipt);
        let nm = self.mounts.iter().filter(|m| m.active).count() as u8;
        w.put_u8(nm);
        for m in &self.mounts {
            if m.active {
                w.put_u32(m.container_id);
                w.put_u8(u8::from(m.writable));
                w.put_u8(m.prefix_len);
                w.put_raw(&m.prefix[..usize::from(m.prefix_len)]);
            }
        }
        let nf = self.files.iter().filter(|f| f.active).count() as u8;
        w.put_u8(nf);
        for f in &self.files {
            if f.active {
                w.put_u8(u8::from(f.is_symlink));
                w.put_u8(f.path_len);
                w.put_raw(&f.path[..usize::from(f.path_len)]);
                w.put_u16(f.data_len);
                w.put_raw(&f.data[..usize::from(f.data_len)]);
            }
        }
        let nc = self.active_claim_count() as u8;
        w.put_u8(nc);
        for c in &self.claims {
            if c.active {
                w.put_u64(c.token);
                w.put_u32(c.container_id);
                w.put_u8(c.file_idx);
                w.put_u8(u8::from(c.writable));
            }
        }
    }

    fn decode(r: &mut BinReader<'_>) -> Result<Self, VtxVirtioModernError> {
        let mut p = Self::new();
        p.next_token = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("st tok"))?;
        p.fsync_epoch = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("st ep"))?;
        p.claims_acquired = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("st acq"))?;
        p.claims_released = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("st rel"))?;
        p.claims_revoked = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("st rev"))?;
        p.reads_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("st rd"))?;
        p.writes_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("st wr"))?;
        p.renames_fsynced = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("st ren"))?;
        p.ops_denied = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("st den"))?;
        p.last_fsync_receipt = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("st rec"))?;

        let nm = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("st nm"))? as usize;
        if nm > VTX_STOR_MAX_MOUNTS {
            return Err(VtxVirtioModernError::InvalidPayload("st nm cap"));
        }
        for slot in p.mounts.iter_mut().take(nm) {
            let cid = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("st mcid"))?;
            let wr = r
                .take_u8()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("st mwr"))?;
            let plen = r
                .take_u8()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("st mpl"))?;
            if wr > 1 || usize::from(plen) > 64 {
                return Err(VtxVirtioModernError::InvalidPayload("st m inv"));
            }
            let raw = r
                .take_slice(usize::from(plen))
                .map_err(|_| VtxVirtioModernError::InvalidPayload("st mp"))?;
            if cid == 0 || !is_safe_storage_path(raw) {
                return Err(VtxVirtioModernError::InvalidPayload("st mp bad"));
            }
            let mut buf = [0u8; 64];
            buf[..raw.len()].copy_from_slice(raw);
            *slot = StorageMount {
                active: true,
                container_id: cid,
                writable: wr == 1,
                prefix_len: plen,
                prefix: buf,
            };
        }

        let nf = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("st nf"))? as usize;
        if nf > VTX_STOR_MAX_FILES {
            return Err(VtxVirtioModernError::InvalidPayload("st nf cap"));
        }
        for slot in p.files.iter_mut().take(nf) {
            let sym = r
                .take_u8()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("st fsym"))?;
            let plen = r
                .take_u8()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("st fpl"))?;
            if sym > 1 || usize::from(plen) > VTX_STOR_MAX_PATH {
                return Err(VtxVirtioModernError::InvalidPayload("st f inv"));
            }
            let pslice = r
                .take_slice(usize::from(plen))
                .map_err(|_| VtxVirtioModernError::InvalidPayload("st fp"))?;
            if !is_safe_storage_path(pslice) {
                return Err(VtxVirtioModernError::InvalidPayload("st fp bad"));
            }
            let dlen = r
                .take_u16()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("st fdl"))?;
            if usize::from(dlen) > VTX_STOR_MAX_FILE_BYTES {
                return Err(VtxVirtioModernError::InvalidPayload("st fdl cap"));
            }
            let dslice = r
                .take_slice(usize::from(dlen))
                .map_err(|_| VtxVirtioModernError::InvalidPayload("st fd"))?;
            let mut pbuf = [0u8; VTX_STOR_MAX_PATH];
            pbuf[..pslice.len()].copy_from_slice(pslice);
            let mut dbuf = [0u8; VTX_STOR_MAX_FILE_BYTES];
            dbuf[..dslice.len()].copy_from_slice(dslice);
            *slot = StorageFile {
                active: true,
                is_symlink: sym == 1,
                path_len: plen,
                path: pbuf,
                data_len: dlen,
                data: dbuf,
            };
        }

        let nc = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("st nc"))? as usize;
        if nc > VTX_STOR_MAX_CLAIMS {
            return Err(VtxVirtioModernError::InvalidPayload("st nc cap"));
        }
        for slot in p.claims.iter_mut().take(nc) {
            let token = r
                .take_u64()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("st ctok"))?;
            let cid = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("st ccid"))?;
            let fidx = r
                .take_u8()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("st cfidx"))?;
            let wr = r
                .take_u8()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("st cwr"))?;
            if token == 0 || cid == 0 || usize::from(fidx) >= nf || wr > 1 {
                return Err(VtxVirtioModernError::InvalidPayload("st c inv"));
            }
            *slot = VtxFileClaim {
                active: true,
                token,
                container_id: cid,
                file_idx: fidx,
                writable: wr == 1,
            };
        }
        Ok(p)
    }
}

impl Default for VtxStorageClaimPortal {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Part 2: VMCALL Clipboard & Typed Intent Broker (`VtxClipboardIntentBroker`)
// ============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ClipContainerSlot {
    active: bool,
    container_id: u32,
    policy: ClipboardPolicy,
    approved_generation: u64,
    allow_intent_send: bool,
}

/// One inline queued cross-container typed intent record (`0` heap allocations).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxPendingIntent {
    pub active: bool,
    pub intent_id: u64,
    pub from_container: u32,
    pub to_container: u32,
    pub media_code: u32,
    pub uri_len: u8,
    pub uri: [u8; VTX_INTENT_MAX_URI],
}

impl Default for VtxPendingIntent {
    fn default() -> Self {
        Self {
            active: false,
            intent_id: 0,
            from_container: 0,
            to_container: 0,
            media_code: 0,
            uri_len: 0,
            uri: [0u8; VTX_INTENT_MAX_URI],
        }
    }
}

/// Zero-allocation VMCALL Clipboard & Typed Intent mediator enforcing CranOS's immediate
/// container->host copy, fail-closed `Manual`/`Auto` host->container policy, and typed intent
/// isolation across containers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxClipboardIntentBroker {
    containers: [ClipContainerSlot; VTX_CLIP_MAX_CONTAINERS],
    pub generation: u64,
    pub source_container_id: u32,
    mime_len: u8,
    mime: [u8; VTX_CLIP_MAX_MIME],
    data_len: u16,
    data: [u8; VTX_CLIP_MAX_BYTES],
    pub data_crc32: u32,
    intents: [VtxPendingIntent; VTX_INTENT_MAX_PENDING],
    next_intent_id: u64,
    pub copies_ok: u64,
    pub pastes_ok: u64,
    pub pastes_denied: u64,
    pub intents_sent: u64,
    pub intents_received: u64,
    pub intents_denied: u64,
}

impl VtxClipboardIntentBroker {
    /// Creates an empty zero-allocation clipboard & intent broker.
    pub fn new() -> Self {
        Self {
            containers: [ClipContainerSlot::default(); VTX_CLIP_MAX_CONTAINERS],
            generation: 0,
            source_container_id: 0,
            mime_len: 0,
            mime: [0u8; VTX_CLIP_MAX_MIME],
            data_len: 0,
            data: [0u8; VTX_CLIP_MAX_BYTES],
            data_crc32: 0,
            intents: [VtxPendingIntent::default(); VTX_INTENT_MAX_PENDING],
            next_intent_id: 1,
            copies_ok: 0,
            pastes_ok: 0,
            pastes_denied: 0,
            intents_sent: 0,
            intents_received: 0,
            intents_denied: 0,
        }
    }

    /// Configures default Phase 23 policies (`Manual` default fail-closed on Linux/OVMF/Rogue).
    pub fn new_phase23_default() -> Self {
        let mut b = Self::new();
        let _ = b.register_container(VTX_P23_LINUX_CONTAINER_ID, ClipboardPolicy::Manual, true);
        let _ = b.register_container(VTX_P23_OVMF_CONTAINER_ID, ClipboardPolicy::Manual, true);
        let _ = b.register_container(VTX_P23_ROGUE_CONTAINER_ID, ClipboardPolicy::Manual, false);
        b
    }

    /// Registers a container with its host->container [`ClipboardPolicy`] and intent-send grant.
    pub fn register_container(
        &mut self,
        container_id: u32,
        policy: ClipboardPolicy,
        allow_intent_send: bool,
    ) -> bool {
        if container_id == 0 {
            return false;
        }
        if let Some(slot) = self
            .containers
            .iter_mut()
            .find(|c| c.active && c.container_id == container_id)
        {
            slot.policy = policy;
            slot.allow_intent_send = allow_intent_send;
            return true;
        }
        if let Some(slot) = self.containers.iter_mut().find(|c| !c.active) {
            *slot = ClipContainerSlot {
                active: true,
                container_id,
                policy,
                approved_generation: 0,
                allow_intent_send,
            };
            true
        } else {
            false
        }
    }

    /// Updates a container's [`ClipboardPolicy`] (`Manual` vs `Auto`).
    pub fn set_policy(&mut self, container_id: u32, policy: ClipboardPolicy) -> bool {
        if let Some(slot) = self
            .containers
            .iter_mut()
            .find(|c| c.active && c.container_id == container_id)
        {
            slot.policy = policy;
            true
        } else {
            false
        }
    }

    /// Sets host-owned clipboard content (`source_container_id = 0`) with zero allocations.
    pub fn set_host_clipboard(&mut self, mime: &str, payload: &[u8]) -> Option<u64> {
        self.store_clipboard(0, mime.as_bytes(), payload)
    }

    /// Explicitly approves pasting the current clipboard generation into `container_id`
    /// (required when the container's policy is [`ClipboardPolicy::Manual`]).
    pub fn approve_paste(&mut self, container_id: u32, generation: u64) -> bool {
        if generation == 0 || generation != self.generation {
            return false;
        }
        if let Some(slot) = self
            .containers
            .iter_mut()
            .find(|c| c.active && c.container_id == container_id)
        {
            slot.approved_generation = generation;
            true
        } else {
            false
        }
    }

    /// Returns the currently stored clipboard payload bytes.
    pub fn current_data(&self) -> &[u8] {
        &self.data[..usize::from(self.data_len)]
    }

    /// Returns the currently stored clipboard MIME type string.
    pub fn current_mime(&self) -> &str {
        core::str::from_utf8(&self.mime[..usize::from(self.mime_len)]).unwrap_or("")
    }

    /// Immediate container -> host copy (validated MIME & bounded size, 0 allocs).
    pub fn copy_from_container(
        &mut self,
        container_id: u32,
        mime: &[u8],
        payload: &[u8],
    ) -> Option<u64> {
        if !self
            .containers
            .iter()
            .any(|c| c.active && c.container_id == container_id)
        {
            return None;
        }
        let clip_gen = self.store_clipboard(container_id, mime, payload)?;
        self.copies_ok = self.copies_ok.saturating_add(1);
        Some(clip_gen)
    }

    fn store_clipboard(&mut self, source_id: u32, mime: &[u8], payload: &[u8]) -> Option<u64> {
        if mime.is_empty()
            || mime.len() > VTX_CLIP_MAX_MIME
            || payload.is_empty()
            || payload.len() > VTX_CLIP_MAX_BYTES
        {
            return None;
        }
        let mime_str = core::str::from_utf8(mime).ok()?;
        if !is_valid_mime(mime_str) {
            return None;
        }
        self.generation = self.generation.wrapping_add(1).max(1);
        self.source_container_id = source_id;
        let old_mlen = usize::from(self.mime_len);
        if old_mlen > mime.len() {
            self.mime[mime.len()..old_mlen].fill(0);
        }
        self.mime[..mime.len()].copy_from_slice(mime);
        self.mime_len = mime.len() as u8;
        let old_dlen = usize::from(self.data_len);
        if old_dlen > payload.len() {
            self.data[payload.len()..old_dlen].fill(0);
        }
        self.data[..payload.len()].copy_from_slice(payload);
        self.data_len = payload.len() as u16;
        self.data_crc32 = crc32_ieee_fast(payload);
        Some(self.generation)
    }

    /// Policy-gated host -> container paste (`Manual` requires exact generation approval;
    /// `Auto` exposes only non-self generations; 0 heap allocs).
    pub fn paste_to_container<W>(
        &mut self,
        container_id: u32,
        dst_gva: u64,
        dst_cap: usize,
        write_guest: &mut W,
    ) -> Option<(u64, usize)>
    where
        W: FnMut(u64, &[u8]) -> bool,
    {
        let clip_gen = self.generation;
        let dlen = usize::from(self.data_len);
        if clip_gen == 0 || dlen == 0 || dst_gva == 0 || dst_cap < dlen {
            self.pastes_denied = self.pastes_denied.saturating_add(1);
            return None;
        }
        let Some(slot) = self
            .containers
            .iter()
            .find(|c| c.active && c.container_id == container_id)
        else {
            self.pastes_denied = self.pastes_denied.saturating_add(1);
            return None;
        };
        let allowed = match slot.policy {
            ClipboardPolicy::Manual => slot.approved_generation == clip_gen,
            ClipboardPolicy::Auto => self.source_container_id != container_id,
        };
        if !allowed {
            self.pastes_denied = self.pastes_denied.saturating_add(1);
            return None;
        }
        if !write_guest(dst_gva, &self.data[..dlen]) {
            self.pastes_denied = self.pastes_denied.saturating_add(1);
            return None;
        }
        self.pastes_ok = self.pastes_ok.saturating_add(1);
        Some((clip_gen, dlen))
    }

    /// Validates and enqueues a typed intent / URL handoff from `from_container` to `to_container`.
    pub fn send_intent(
        &mut self,
        from_container: u32,
        to_container: u32,
        uri: &[u8],
    ) -> Option<u64> {
        if from_container == 0 || to_container == 0 || from_container == to_container {
            self.intents_denied = self.intents_denied.saturating_add(1);
            return None;
        }
        let sender_ok = self
            .containers
            .iter()
            .any(|c| c.active && c.container_id == from_container && c.allow_intent_send);
        let target_ok = self
            .containers
            .iter()
            .any(|c| c.active && c.container_id == to_container);
        if !sender_ok || !target_ok {
            self.intents_denied = self.intents_denied.saturating_add(1);
            return None;
        }
        let Some(media) = validate_and_classify_intent(uri) else {
            self.intents_denied = self.intents_denied.saturating_add(1);
            return None;
        };
        let Some(slot) = self.intents.iter_mut().find(|i| !i.active) else {
            self.intents_denied = self.intents_denied.saturating_add(1);
            return None;
        };
        let id = self.next_intent_id;
        self.next_intent_id = self.next_intent_id.wrapping_add(1).max(1);
        slot.active = true;
        slot.intent_id = id;
        slot.from_container = from_container;
        slot.to_container = to_container;
        slot.media_code = media_type_code(media);
        let old_ulen = usize::from(slot.uri_len);
        if old_ulen > uri.len() {
            slot.uri[uri.len()..old_ulen].fill(0);
        }
        slot.uri[..uri.len()].copy_from_slice(uri);
        slot.uri_len = uri.len() as u8;
        self.intents_sent = self.intents_sent.saturating_add(1);
        Some(id)
    }

    /// Pops the oldest pending typed intent addressed strictly to `container_id` (0 allocs).
    pub fn recv_intent<W>(
        &mut self,
        container_id: u32,
        dst_gva: u64,
        dst_cap: usize,
        write_guest: &mut W,
    ) -> Option<(u32, usize)>
    where
        W: FnMut(u64, &[u8]) -> bool,
    {
        if dst_gva == 0 {
            return None;
        }
        let pos = self
            .intents
            .iter()
            .position(|i| i.active && i.to_container == container_id)?;
        let item = &mut self.intents[pos];
        let ulen = usize::from(item.uri_len);
        if dst_cap < ulen || !write_guest(dst_gva, &item.uri[..ulen]) {
            return None;
        }
        let mc = item.media_code;
        item.active = false;
        item.intent_id = 0;
        item.from_container = 0;
        item.to_container = 0;
        item.media_code = 0;
        item.uri[..ulen].fill(0);
        item.uri_len = 0;
        self.intents_received = self.intents_received.saturating_add(1);
        Some((mc, ulen))
    }

    /// Pops the oldest pending typed intent addressed to `container_id` into a caller buffer.
    pub fn pop_intent_for_host(
        &mut self,
        container_id: u32,
        dst: &mut [u8],
    ) -> Option<(u32, usize)> {
        let pos = self
            .intents
            .iter()
            .position(|i| i.active && i.to_container == container_id)?;
        let item = self.intents[pos];
        let ulen = usize::from(item.uri_len);
        if dst.len() < ulen {
            return None;
        }
        dst[..ulen].copy_from_slice(&item.uri[..ulen]);
        self.intents[pos] = VtxPendingIntent::default();
        self.intents_received = self.intents_received.saturating_add(1);
        Some((item.media_code, ulen))
    }

    /// Revokes clipboard paste approvals and purges any queued intents belonging to a crashed container.
    pub fn revoke_container(&mut self, container_id: u32) -> u32 {
        let mut revoked = 0u32;
        for c in &mut self.containers {
            if c.active && c.container_id == container_id {
                if c.approved_generation != 0 {
                    c.approved_generation = 0;
                    revoked += 1;
                }
                c.policy = ClipboardPolicy::Manual;
            }
        }
        for it in &mut self.intents {
            if it.active && (it.from_container == container_id || it.to_container == container_id) {
                *it = VtxPendingIntent::default();
                revoked += 1;
            }
        }
        revoked
    }

    fn encode(&self, w: &mut BinWriter) {
        w.put_u64(self.generation);
        w.put_u32(self.source_container_id);
        w.put_u8(self.mime_len);
        w.put_raw(&self.mime[..usize::from(self.mime_len)]);
        w.put_u16(self.data_len);
        w.put_raw(&self.data[..usize::from(self.data_len)]);
        w.put_u32(self.data_crc32);
        w.put_u64(self.next_intent_id);
        w.put_u64(self.copies_ok);
        w.put_u64(self.pastes_ok);
        w.put_u64(self.pastes_denied);
        w.put_u64(self.intents_sent);
        w.put_u64(self.intents_received);
        w.put_u64(self.intents_denied);
        let nc = self.containers.iter().filter(|c| c.active).count() as u8;
        w.put_u8(nc);
        for c in &self.containers {
            if c.active {
                w.put_u32(c.container_id);
                w.put_u8(u8::from(c.policy == ClipboardPolicy::Auto));
                w.put_u64(c.approved_generation);
                w.put_u8(u8::from(c.allow_intent_send));
            }
        }
        let ni = self.intents.iter().filter(|i| i.active).count() as u8;
        w.put_u8(ni);
        for i in &self.intents {
            if i.active {
                w.put_u64(i.intent_id);
                w.put_u32(i.from_container);
                w.put_u32(i.to_container);
                w.put_u32(i.media_code);
                w.put_u8(i.uri_len);
                w.put_raw(&i.uri[..usize::from(i.uri_len)]);
            }
        }
    }

    fn decode(r: &mut BinReader<'_>) -> Result<Self, VtxVirtioModernError> {
        let mut b = Self::new();
        b.generation = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("cl gen"))?;
        b.source_container_id = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("cl src"))?;
        let mlen = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("cl ml"))?;
        if usize::from(mlen) > VTX_CLIP_MAX_MIME {
            return Err(VtxVirtioModernError::InvalidPayload("cl ml cap"));
        }
        let mslice = r
            .take_slice(usize::from(mlen))
            .map_err(|_| VtxVirtioModernError::InvalidPayload("cl m"))?;
        b.mime[..mslice.len()].copy_from_slice(mslice);
        b.mime_len = mlen;
        let dlen = r
            .take_u16()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("cl dl"))?;
        if usize::from(dlen) > VTX_CLIP_MAX_BYTES {
            return Err(VtxVirtioModernError::InvalidPayload("cl dl cap"));
        }
        let dslice = r
            .take_slice(usize::from(dlen))
            .map_err(|_| VtxVirtioModernError::InvalidPayload("cl d"))?;
        b.data[..dslice.len()].copy_from_slice(dslice);
        b.data_len = dlen;
        b.data_crc32 = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("cl crc"))?;
        b.next_intent_id = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("cl nid"))?;
        b.copies_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("cl cok"))?;
        b.pastes_ok = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("cl pok"))?;
        b.pastes_denied = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("cl pden"))?;
        b.intents_sent = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("cl is"))?;
        b.intents_received = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("cl ir"))?;
        b.intents_denied = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("cl iden"))?;

        let nc = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("cl nc"))? as usize;
        if nc > VTX_CLIP_MAX_CONTAINERS {
            return Err(VtxVirtioModernError::InvalidPayload("cl nc cap"));
        }
        for slot in b.containers.iter_mut().take(nc) {
            let cid = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("cl ccid"))?;
            let pol = r
                .take_u8()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("cl cpol"))?;
            let app_gen = r
                .take_u64()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("cl cgen"))?;
            let allow_is = r
                .take_u8()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("cl cis"))?;
            if cid == 0 || pol > 1 || allow_is > 1 {
                return Err(VtxVirtioModernError::InvalidPayload("cl c inv"));
            }
            *slot = ClipContainerSlot {
                active: true,
                container_id: cid,
                policy: if pol == 1 {
                    ClipboardPolicy::Auto
                } else {
                    ClipboardPolicy::Manual
                },
                approved_generation: app_gen,
                allow_intent_send: allow_is == 1,
            };
        }

        let ni = r
            .take_u8()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("cl ni"))? as usize;
        if ni > VTX_INTENT_MAX_PENDING {
            return Err(VtxVirtioModernError::InvalidPayload("cl ni cap"));
        }
        for slot in b.intents.iter_mut().take(ni) {
            let iid = r
                .take_u64()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("cl iid"))?;
            let fc = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("cl ifc"))?;
            let tc = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("cl itc"))?;
            let mc = r
                .take_u32()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("cl imc"))?;
            let ulen = r
                .take_u8()
                .map_err(|_| VtxVirtioModernError::InvalidPayload("cl iul"))?;
            if iid == 0 || fc == 0 || tc == 0 || usize::from(ulen) > VTX_INTENT_MAX_URI {
                return Err(VtxVirtioModernError::InvalidPayload("cl i inv"));
            }
            let uslice = r
                .take_slice(usize::from(ulen))
                .map_err(|_| VtxVirtioModernError::InvalidPayload("cl iu"))?;
            let mut ubuf = [0u8; VTX_INTENT_MAX_URI];
            ubuf[..uslice.len()].copy_from_slice(uslice);
            *slot = VtxPendingIntent {
                active: true,
                intent_id: iid,
                from_container: fc,
                to_container: tc,
                media_code: mc,
                uri_len: ulen,
                uri: ubuf,
            };
        }
        Ok(b)
    }
}

impl Default for VtxClipboardIntentBroker {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Part 3: VMCALL CranVR Dual-Eye + Venus 3D Fence + 48 kHz Audio Sync Surface
// ============================================================================

/// Exact 64-byte C-ABI descriptor passed to `HC_VTX_VR_SUBMIT_FRAME (0xC4A0_003E)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct VtxVrEyeAudioDescriptor {
    pub magic: u32,
    pub version: u32,
    pub eye_w: u32,
    pub eye_h: u32,
    pub left_eye_gpa: u64,
    pub right_eye_gpa: u64,
    pub eye_bytes: u32,
    pub audio_rate_hz: u32,
    pub venus_fence_id: u64,
    pub frame_pts_us: u64,
    pub audio_pts_us: u64,
    pub frame_seq: u64,
}

impl VtxVrEyeAudioDescriptor {
    /// Encodes all 12 fields losslessly into the exact 64-byte little-endian wire layout.
    pub fn encode_wire(&self) -> [u8; VTX_VR_DESC_WIRE_BYTES] {
        let mut b = [0u8; VTX_VR_DESC_WIRE_BYTES];
        b[0..4].copy_from_slice(&self.magic.to_le_bytes());
        b[4..6].copy_from_slice(&(self.version as u16).to_le_bytes());
        b[6..8].copy_from_slice(&(self.eye_w as u16).to_le_bytes());
        b[8..10].copy_from_slice(&(self.eye_h as u16).to_le_bytes());
        b[10..12].copy_from_slice(&(self.eye_bytes as u16).to_le_bytes());
        b[12..16].copy_from_slice(&self.audio_rate_hz.to_le_bytes());
        b[16..24].copy_from_slice(&self.left_eye_gpa.to_le_bytes());
        b[24..32].copy_from_slice(&self.right_eye_gpa.to_le_bytes());
        b[32..40].copy_from_slice(&self.venus_fence_id.to_le_bytes());
        b[40..48].copy_from_slice(&self.frame_pts_us.to_le_bytes());
        b[48..56].copy_from_slice(&self.audio_pts_us.to_le_bytes());
        b[56..64].copy_from_slice(&self.frame_seq.to_le_bytes());
        b
    }

    /// Decodes a 64-byte wire descriptor fail-closed.
    pub fn decode_wire(raw: &[u8]) -> Option<Self> {
        let b: &[u8; VTX_VR_DESC_WIRE_BYTES] = raw.try_into().ok()?;
        let magic = u32::from_le_bytes(b[0..4].try_into().unwrap());
        let version = u32::from(u16::from_le_bytes(b[4..6].try_into().unwrap()));
        let eye_w = u32::from(u16::from_le_bytes(b[6..8].try_into().unwrap()));
        let eye_h = u32::from(u16::from_le_bytes(b[8..10].try_into().unwrap()));
        let eye_bytes = u32::from(u16::from_le_bytes(b[10..12].try_into().unwrap()));
        let audio_rate_hz = u32::from_le_bytes(b[12..16].try_into().unwrap());
        let left_eye_gpa = u64::from_le_bytes(b[16..24].try_into().unwrap());
        let right_eye_gpa = u64::from_le_bytes(b[24..32].try_into().unwrap());
        let venus_fence_id = u64::from_le_bytes(b[32..40].try_into().unwrap());
        let frame_pts_us = u64::from_le_bytes(b[40..48].try_into().unwrap());
        let audio_pts_us = u64::from_le_bytes(b[48..56].try_into().unwrap());
        let frame_seq = u64::from_le_bytes(b[56..64].try_into().unwrap());
        if magic != VTX_VR_DESC_MAGIC || version != VTX_VR_DESC_VERSION {
            return None;
        }
        Some(Self {
            magic,
            version,
            eye_w,
            eye_h,
            left_eye_gpa,
            right_eye_gpa,
            eye_bytes,
            audio_rate_hz,
            venus_fence_id,
            frame_pts_us,
            audio_pts_us,
            frame_seq,
        })
    }
}

/// Zero-allocation CranVR Dual-Eye + Venus 3D Fence + 48 kHz Audio Sync surface state machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxCranVrSyncSurface {
    pub owner_container_id: u32,
    pub last_frame_seq: u64,
    pub last_venus_fence_id: u64,
    pub last_frame_pts_us: u64,
    pub last_audio_pts_us: u64,
    pub last_av_skew_us: u64,
    pub last_left_crc32: u32,
    pub last_right_crc32: u32,
    pub last_eye_w: u32,
    pub last_eye_h: u32,
    pub frames_submitted: u64,
    pub frames_rejected: u64,
}

impl VtxCranVrSyncSurface {
    /// Creates a fresh zero-allocation CranVR sync surface owned by `owner_container_id`.
    pub const fn new(owner_container_id: u32) -> Self {
        Self {
            owner_container_id,
            last_frame_seq: 0,
            last_venus_fence_id: 0,
            last_frame_pts_us: 0,
            last_audio_pts_us: 0,
            last_av_skew_us: 0,
            last_left_crc32: 0,
            last_right_crc32: 0,
            last_eye_w: 0,
            last_eye_h: 0,
            frames_submitted: 0,
            frames_rejected: 0,
        }
    }

    /// Validates and latches a zero-copy dual-eye VR frame bound to a retired Venus 3D fence and
    /// 48 kHz VirtIO-Sound PCM stream timestamp (`<= 8 ms` A/V skew), performing 0 heap allocs.
    pub fn submit_frame<R>(
        &mut self,
        container_id: u32,
        desc: &VtxVrEyeAudioDescriptor,
        retired_venus_fence: u64,
        guest_ram_bytes: u64,
        read_eye: &mut R,
    ) -> Option<(u64, u64)>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
    {
        if container_id == 0
            || (self.owner_container_id != 0 && container_id != self.owner_container_id)
            || desc.magic != VTX_VR_DESC_MAGIC
            || desc.version != VTX_VR_DESC_VERSION
            || !is_valid_nvenc_eye_size([desc.eye_w, desc.eye_h])
            || desc.audio_rate_hz != 48_000
            || desc.eye_bytes == 0
            || (desc.eye_bytes as usize) > VTX_VR_MAX_EYE_SAMPLE_BYTES
            || desc.left_eye_gpa == 0
            || desc.right_eye_gpa == 0
            || desc.left_eye_gpa == desc.right_eye_gpa
            || desc.frame_seq <= self.last_frame_seq
            || desc.venus_fence_id == 0
            || desc.venus_fence_id <= self.last_venus_fence_id
            || desc.venus_fence_id > retired_venus_fence
            || desc.frame_pts_us <= self.last_frame_pts_us
            || desc.audio_pts_us < self.last_audio_pts_us
        {
            self.frames_rejected = self.frames_rejected.saturating_add(1);
            return None;
        }
        // Check non-overlapping eye buffers (and GPA bounds when guest_ram_bytes > 0).
        let eb = u64::from(desc.eye_bytes);
        let l_end = desc.left_eye_gpa.checked_add(eb)?;
        let r_end = desc.right_eye_gpa.checked_add(eb)?;
        if desc.left_eye_gpa < r_end && desc.right_eye_gpa < l_end {
            self.frames_rejected = self.frames_rejected.saturating_add(1);
            return None;
        }
        if guest_ram_bytes > 0
            && (!gpa_range_valid(desc.left_eye_gpa, eb, guest_ram_bytes)
                || !gpa_range_valid(desc.right_eye_gpa, eb, guest_ram_bytes))
        {
            self.frames_rejected = self.frames_rejected.saturating_add(1);
            return None;
        }
        let skew_us = desc.frame_pts_us.abs_diff(desc.audio_pts_us);
        if skew_us > VTX_VR_MAX_AV_SKEW_US {
            self.frames_rejected = self.frames_rejected.saturating_add(1);
            return None;
        }

        // Stream left & right eyes through one tiny 256-byte stack chunk (zero 8 KiB memset!).
        let len = desc.eye_bytes as usize;
        let mut chunk = [0u8; 256];
        let mut lcrc_state = 0xFFFF_FFFFu32;
        let mut off = 0usize;
        while off < len {
            let take = (len - off).min(chunk.len());
            if !read_eye(desc.left_eye_gpa + off as u64, &mut chunk[..take]) {
                self.frames_rejected = self.frames_rejected.saturating_add(1);
                return None;
            }
            lcrc_state = crc32_ieee_update(lcrc_state, &chunk[..take]);
            off += take;
        }
        let mut rcrc_state = 0xFFFF_FFFFu32;
        off = 0;
        while off < len {
            let take = (len - off).min(chunk.len());
            if !read_eye(desc.right_eye_gpa + off as u64, &mut chunk[..take]) {
                self.frames_rejected = self.frames_rejected.saturating_add(1);
                return None;
            }
            rcrc_state = crc32_ieee_update(rcrc_state, &chunk[..take]);
            off += take;
        }
        let lcrc = !lcrc_state;
        let rcrc = !rcrc_state;
        if lcrc == 0 || rcrc == 0 || lcrc == rcrc {
            self.frames_rejected = self.frames_rejected.saturating_add(1);
            return None;
        }

        self.last_frame_seq = desc.frame_seq;
        self.last_venus_fence_id = desc.venus_fence_id;
        self.last_frame_pts_us = desc.frame_pts_us;
        self.last_audio_pts_us = desc.audio_pts_us;
        self.last_av_skew_us = skew_us;
        self.last_left_crc32 = lcrc;
        self.last_right_crc32 = rcrc;
        self.last_eye_w = desc.eye_w;
        self.last_eye_h = desc.eye_h;
        self.frames_submitted = self.frames_submitted.saturating_add(1);
        Some((desc.frame_seq, skew_us))
    }

    fn encode(&self, w: &mut BinWriter) {
        w.put_u32(self.owner_container_id);
        w.put_u64(self.last_frame_seq);
        w.put_u64(self.last_venus_fence_id);
        w.put_u64(self.last_frame_pts_us);
        w.put_u64(self.last_audio_pts_us);
        w.put_u64(self.last_av_skew_us);
        w.put_u32(self.last_left_crc32);
        w.put_u32(self.last_right_crc32);
        w.put_u32(self.last_eye_w);
        w.put_u32(self.last_eye_h);
        w.put_u64(self.frames_submitted);
        w.put_u64(self.frames_rejected);
    }

    fn decode(r: &mut BinReader<'_>) -> Result<Self, VtxVirtioModernError> {
        let owner_container_id = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("vr cid"))?;
        let mut s = Self::new(owner_container_id);
        s.last_frame_seq = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("vr seq"))?;
        s.last_venus_fence_id = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("vr fen"))?;
        s.last_frame_pts_us = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("vr fpts"))?;
        s.last_audio_pts_us = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("vr apts"))?;
        s.last_av_skew_us = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("vr skew"))?;
        s.last_left_crc32 = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("vr lcrc"))?;
        s.last_right_crc32 = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("vr rcrc"))?;
        s.last_eye_w = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("vr ew"))?;
        s.last_eye_h = r
            .take_u32()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("vr eh"))?;
        s.frames_submitted = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("vr ok"))?;
        s.frames_rejected = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("vr rej"))?;
        Ok(s)
    }
}

// ============================================================================
// Part 4: Unified Zero-Alloc Host-Services Hub & `CRNVTXH2` Snapshot Codec
// ============================================================================

/// Receipt returned when a crashed or exited container is revoked by [`VtxHostServicesHub`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxContainerRevokeReceipt {
    pub storage_claims_revoked: u32,
    pub clipboard_and_intents_revoked: u32,
}

/// Unified Intel VT-x Host-Services VMCALL dispatcher combining Storage/File-Claims,
/// Clipboard/Intent mediation, and CranVR Dual-Eye + Audio Sync with 0 steady-state allocs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxHostServicesHub {
    pub storage: VtxStorageClaimPortal,
    pub clip_intent: VtxClipboardIntentBroker,
    pub vr_sync: VtxCranVrSyncSurface,
    pub unknown_vmcalls_rejected: u64,
}

impl VtxHostServicesHub {
    /// Creates a Phase 23 default hub configured for Linux Container 1, OVMF Container 2,
    /// and Rogue Container 3.
    pub fn new_phase23_default() -> Self {
        Self {
            storage: VtxStorageClaimPortal::new_phase23_default(),
            clip_intent: VtxClipboardIntentBroker::new_phase23_default(),
            vr_sync: VtxCranVrSyncSurface::new(VTX_P23_LINUX_CONTAINER_ID),
            unknown_vmcalls_rejected: 0,
        }
    }

    /// Dispatches one host-services Intel `VMCALL` (`HC_VTX_STOR_*`, `HC_VTX_CLIP_*`,
    /// `HC_VTX_INTENT_*`, `HC_VTX_VR_SUBMIT_FRAME`) with strictly zero heap allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_vmcall<R, W>(
        &mut self,
        container_id: u32,
        nr: u64,
        arg0: u64,
        arg1: u64,
        arg2: u64,
        arg3: u64,
        retired_venus_fence: u64,
        guest_ram_bytes: u64,
        read_gva: &mut R,
        write_gva: &mut W,
    ) -> Option<u64>
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        match nr {
            HC_VTX_STOR_CLAIM => {
                let plen = usize::try_from(arg1).unwrap_or(usize::MAX);
                if arg0 == 0 || plen == 0 || plen > VTX_STOR_MAX_PATH || arg2 > 1 {
                    self.storage.ops_denied = self.storage.ops_denied.saturating_add(1);
                    return Some(0);
                }
                let mut pbuf = [0u8; VTX_STOR_MAX_PATH];
                if !read_gva(arg0, &mut pbuf[..plen]) {
                    self.storage.ops_denied = self.storage.ops_denied.saturating_add(1);
                    return Some(0);
                }
                Some(
                    self.storage
                        .claim(container_id, &pbuf[..plen], arg2 == 1)
                        .unwrap_or(0),
                )
            }
            HC_VTX_STOR_READ => {
                let len = usize::try_from(arg2).unwrap_or(usize::MAX);
                let off = usize::try_from(arg3).unwrap_or(usize::MAX);
                Some(
                    self.storage
                        .read_claimed(container_id, arg0, off, len, arg1, write_gva)
                        .map_or(0, |n| n as u64),
                )
            }
            HC_VTX_STOR_WRITE => {
                let len = usize::try_from(arg2).unwrap_or(usize::MAX);
                let off = usize::try_from(arg3).unwrap_or(usize::MAX);
                Some(
                    self.storage
                        .write_claimed(container_id, arg0, off, len, arg1, read_gva)
                        .map_or(0, |n| n as u64),
                )
            }
            HC_VTX_STOR_RENAME_FSYNC => {
                let plen = usize::try_from(arg2).unwrap_or(usize::MAX);
                if arg1 == 0 || plen == 0 || plen > VTX_STOR_MAX_PATH {
                    self.storage.ops_denied = self.storage.ops_denied.saturating_add(1);
                    return Some(0);
                }
                let mut pbuf = [0u8; VTX_STOR_MAX_PATH];
                if !read_gva(arg1, &mut pbuf[..plen]) {
                    self.storage.ops_denied = self.storage.ops_denied.saturating_add(1);
                    return Some(0);
                }
                Some(
                    self.storage
                        .rename_and_fsync(container_id, arg0, &pbuf[..plen])
                        .unwrap_or(0),
                )
            }
            HC_VTX_STOR_RELEASE => Some(u64::from(self.storage.release(container_id, arg0))),
            HC_VTX_CLIP_COPY => {
                let mlen = usize::try_from(arg1).unwrap_or(usize::MAX);
                let dlen = usize::try_from(arg3).unwrap_or(usize::MAX);
                if arg0 == 0
                    || arg2 == 0
                    || mlen == 0
                    || mlen > VTX_CLIP_MAX_MIME
                    || dlen == 0
                    || dlen > VTX_CLIP_MAX_BYTES
                {
                    return Some(0);
                }
                let mut mbuf = [0u8; VTX_CLIP_MAX_MIME];
                if !read_gva(arg0, &mut mbuf[..mlen]) {
                    return Some(0);
                }
                if dlen <= 256 {
                    let mut dbuf = [0u8; 256];
                    if !read_gva(arg2, &mut dbuf[..dlen]) {
                        return Some(0);
                    }
                    Some(
                        self.clip_intent
                            .copy_from_container(container_id, &mbuf[..mlen], &dbuf[..dlen])
                            .unwrap_or(0),
                    )
                } else {
                    let mut dbuf = [0u8; VTX_CLIP_MAX_BYTES];
                    if !read_gva(arg2, &mut dbuf[..dlen]) {
                        return Some(0);
                    }
                    Some(
                        self.clip_intent
                            .copy_from_container(container_id, &mbuf[..mlen], &dbuf[..dlen])
                            .unwrap_or(0),
                    )
                }
            }
            HC_VTX_CLIP_PASTE => {
                let cap = usize::try_from(arg1).unwrap_or(0);
                Some(
                    self.clip_intent
                        .paste_to_container(container_id, arg0, cap, write_gva)
                        .map_or(0, |(clip_gen, n)| (clip_gen << 32) | (n as u64)),
                )
            }
            HC_VTX_INTENT_SEND => {
                let target = arg0 as u32;
                let ulen = usize::try_from(arg2).unwrap_or(usize::MAX);
                if arg1 == 0 || ulen == 0 || ulen > VTX_INTENT_MAX_URI {
                    self.clip_intent.intents_denied =
                        self.clip_intent.intents_denied.saturating_add(1);
                    return Some(0);
                }
                let mut ubuf = [0u8; VTX_INTENT_MAX_URI];
                if !read_gva(arg1, &mut ubuf[..ulen]) {
                    self.clip_intent.intents_denied =
                        self.clip_intent.intents_denied.saturating_add(1);
                    return Some(0);
                }
                Some(
                    self.clip_intent
                        .send_intent(container_id, target, &ubuf[..ulen])
                        .unwrap_or(0),
                )
            }
            HC_VTX_INTENT_RECV => {
                let cap = usize::try_from(arg1).unwrap_or(0);
                Some(
                    self.clip_intent
                        .recv_intent(container_id, arg0, cap, write_gva)
                        .map_or(0, |(mc, n)| (u64::from(mc) << 32) | (n as u64)),
                )
            }
            HC_VTX_VR_SUBMIT_FRAME => {
                if arg0 == 0 || arg1 != VTX_VR_DESC_WIRE_BYTES as u64 {
                    self.vr_sync.frames_rejected = self.vr_sync.frames_rejected.saturating_add(1);
                    return Some(0);
                }
                let mut raw = [0u8; VTX_VR_DESC_WIRE_BYTES];
                if !read_gva(arg0, &mut raw) {
                    self.vr_sync.frames_rejected = self.vr_sync.frames_rejected.saturating_add(1);
                    return Some(0);
                }
                let Some(desc) = VtxVrEyeAudioDescriptor::decode_wire(&raw) else {
                    self.vr_sync.frames_rejected = self.vr_sync.frames_rejected.saturating_add(1);
                    return Some(0);
                };
                Some(
                    self.vr_sync
                        .submit_frame(
                            container_id,
                            &desc,
                            retired_venus_fence,
                            guest_ram_bytes,
                            read_gva,
                        )
                        .map_or(0, |(seq, skew)| (seq << 32) | (skew & 0xFFFF_FFFF)),
                )
            }
            _ => {
                self.unknown_vmcalls_rejected = self.unknown_vmcalls_rejected.saturating_add(1);
                None
            }
        }
    }

    /// Revokes 100% of storage claims, clipboard approvals, and pending intents belonging to
    /// `container_id` without affecting any sibling container.
    pub fn revoke_container(&mut self, container_id: u32) -> VtxContainerRevokeReceipt {
        VtxContainerRevokeReceipt {
            storage_claims_revoked: self.storage.revoke_all_for_container(container_id),
            clipboard_and_intents_revoked: self.clip_intent.revoke_container(container_id),
        }
    }

    /// Serializes `self` into an IEEE CRC32-authenticated `CRNVTXH2` byte blob.
    pub fn encode_crnvtxh2(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(2048);
        w.put_raw(&CRNVTXH2_MAGIC);
        w.put_u32(CRNVTXH2_VERSION);
        w.put_u64(self.unknown_vmcalls_rejected);
        self.storage.encode(&mut w);
        self.clip_intent.encode(&mut w);
        self.vr_sync.encode(&mut w);
        let mut out = w.into_vec();
        let crc = crc32_ieee_fast(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Authenticates and decodes a `CRNVTXH2` byte blob fail-closed.
    pub fn decode_crnvtxh2(bytes: &[u8]) -> Result<Self, VtxVirtioModernError> {
        verify_crnvtxh2_noalloc(bytes)?;
        let mut r = BinReader::new(&bytes[12..bytes.len() - 4]);
        let unknown_vmcalls_rejected = r
            .take_u64()
            .map_err(|_| VtxVirtioModernError::InvalidPayload("h2 unk"))?;
        let storage = VtxStorageClaimPortal::decode(&mut r)?;
        let clip_intent = VtxClipboardIntentBroker::decode(&mut r)?;
        let vr_sync = VtxCranVrSyncSurface::decode(&mut r)?;
        if r.remaining() != 0 {
            return Err(VtxVirtioModernError::InvalidPayload("h2 trailing"));
        }
        Ok(Self {
            storage,
            clip_intent,
            vr_sync,
            unknown_vmcalls_rejected,
        })
    }
}

/// Zero-allocation header, version, and IEEE CRC32 verifier for `CRNVTXH2` snapshots.
pub fn verify_crnvtxh2_noalloc(bytes: &[u8]) -> Result<(), VtxVirtioModernError> {
    if bytes.len() < 48 {
        return Err(VtxVirtioModernError::BufferTooShort);
    }
    if bytes[0..8] != CRNVTXH2_MAGIC {
        return Err(VtxVirtioModernError::BadMagic);
    }
    let ver = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if ver != CRNVTXH2_VERSION {
        return Err(VtxVirtioModernError::UnsupportedVersion(ver));
    }
    let body_len = bytes.len() - 4;
    let expected = u32::from_le_bytes(bytes[body_len..].try_into().unwrap());
    let actual = crc32_ieee_fast(&bytes[..body_len]);
    if expected != actual {
        return Err(VtxVirtioModernError::CrcMismatch { expected, actual });
    }
    Ok(())
}

// ============================================================================
// Part 5: Embedded 64-bit Guest Code (Real Linux 6.18.65 `/init` + Fallback)
// ============================================================================

struct P23RodataBlobs {
    win1_meta: [u8; 200],
    win2_meta: [u8; 200],
    win1_pres: [u8; 80],
    win2_pres: [u8; 80],
    vr_desc: [u8; VTX_VR_DESC_WIRE_BYTES],
}

fn build_p23_rodata_blobs() -> P23RodataBlobs {
    let win1_meta = build_p22_window_meta(
        VTX_P22_WIN1_LOCAL_ID,
        0,
        0,
        META_FLAG_RESIZABLE,
        "CranVR Studio",
        "cranos.vrstudio",
    )
    .to_bytes();
    let win2_meta = build_p22_window_meta(
        VTX_P22_WIN2_LOCAL_ID,
        VTX_P22_WIN1_LOCAL_ID,
        1,
        META_FLAG_HAS_FRAME,
        "Audio Sync",
        "cranos.audiosync",
    )
    .to_bytes();
    let win1_pres =
        build_p22_present_template(VTX_P22_WIN1_LOCAL_ID, 1, 1, 0x1000, true).to_bytes();
    let win2_pres =
        build_p22_present_template(VTX_P22_WIN2_LOCAL_ID, 2, 1, 0x1800, false).to_bytes();
    let vr_desc = VtxVrEyeAudioDescriptor {
        magic: VTX_VR_DESC_MAGIC,
        version: VTX_VR_DESC_VERSION,
        eye_w: VTX_VR_DEFAULT_EYE_W,
        eye_h: VTX_VR_DEFAULT_EYE_H,
        left_eye_gpa: 0x1000,
        right_eye_gpa: 0x1800,
        eye_bytes: 512,
        audio_rate_hz: 48_000,
        venus_fence_id: 1,
        frame_pts_us: 100_000,
        audio_pts_us: 96_500, // 3.5 ms A/V skew (< 8 ms budget!)
        frame_seq: 1,
    }
    .encode_wire();
    P23RodataBlobs {
        win1_meta,
        win2_meta,
        win1_pres,
        win2_pres,
        vr_desc,
    }
}

// Shared x86-64 guest machine-code exercising:
// - Gen-0 boot: HC_ZYGOTE_HELLO + HC_WINDOW_META_V2 probe -> VTX_P23_VMCALL_CHECKPOINT
// - Post-fork Container 1 (simultaneous with OVMF Container 2 & Rogue Container 3):
//   * Bit 0: Zygote HELLO ok
//   * Bit 1: Window V2 probe ok
//   * Bit 2: Storage CLAIM(/work/draft.txt, rw=1) ok + traversal(/work/../etc/shadow) denied!
//   * Bit 3: Storage WRITE + READ roundtrip byte-exact!
//   * Bit 4: Storage RENAME_FSYNC(/work/final.txt) receipt != 0 + RELEASE ok!
//   * Bit 5: Clipboard COPY(text/plain, FROM_LINUX_CONTAINER_V23) ok!
//   * Bit 6: Clipboard PASTE denied under Manual policy BEFORE host approval!
//   * Bit 7: Clipboard PASTE succeeds AFTER VTX_P23_VMCALL_APPROVE_CLIP!
//   * Bit 8: Typed Intent SEND(to=Container 2, https://cranos.dev/docs/vtx-phase23) ok!
//   * Bit 9: Multi-Window V2 MAP(win1, win2) + PRESENT_V2(win1, win2) ok!
//   * Bit 10: VirtIO-GPU Venus 3D fenced submit(ctx=1, fence=1) ok!
//   * Bit 11: CranVR Dual-Eye + Venus fence + 48 kHz Audio Sync VMCALL ok (skew <= 8 ms)!
fn emit_p23_common_guest_body(
    c: &mut Vec<u8>,
    patches: &mut Vec<(usize, usize, usize)>,
    base_label: usize,
) {
    let emit_lea = |c: &mut Vec<u8>,
                    patches: &mut Vec<(usize, usize, usize)>,
                    reg_op: [u8; 3],
                    label: usize| {
        c.extend_from_slice(&reg_op);
        let disp_off = c.len();
        c.extend_from_slice(&0i32.to_le_bytes());
        patches.push((disp_off, c.len(), label));
    };
    const LEA_RDI: [u8; 3] = [0x48, 0x8D, 0x3D];
    const LEA_RSI: [u8; 3] = [0x48, 0x8D, 0x35];
    const LEA_RDX: [u8; 3] = [0x48, 0x8D, 0x15];

    // Label map from base_label:
    // +0: win1_meta (200 B)
    // +1: win2_meta (200 B)
    // +2: win1_pres (80 B)
    // +3: win2_pres (80 B)
    // +4: vr_desc (64 B)
    // +5: VTX_P23_STOR_SRC_PATH
    // +6: VTX_P23_STOR_DST_PATH
    // +7: VTX_P23_STOR_TRAVERSAL_PATH
    // +8: VTX_P23_STOR_PAYLOAD
    // +9: VTX_P23_CLIP_MIME
    // +10: VTX_P23_CLIP_COPY_DATA
    // +11: VTX_P23_INTENT_URI
    let l_w1m = base_label;
    let l_w2m = base_label + 1;
    let l_w1p = base_label + 2;
    let l_w2p = base_label + 3;
    let l_vrd = base_label + 4;
    let l_src = base_label + 5;
    let l_dst = base_label + 6;
    let l_trv = base_label + 7;
    let l_pay = base_label + 8;
    let l_mim = base_label + 9;
    let l_cpy = base_label + 10;
    let l_uri = base_label + 11;

    // Helper: or qword ptr [rbx + 0x38], bitmask
    let emit_set_bit = |c: &mut Vec<u8>, bit: u32| {
        c.extend_from_slice(&[0x48, 0x81, 0x4B, 0x38]);
        c.extend_from_slice(&bit.to_le_bytes());
    };

    // Zero [rbx + 0x38] (verdict bitmask).
    c.extend_from_slice(&[0x48, 0xC7, 0x43, 0x38, 0, 0, 0, 0]);

    // Bit 0: HC_ZYGOTE_HELLO
    let caps = CAP_WAYLAND | CAP_VENUS | CAP_VFS | CAP_NET | CAP_CGROUP2;
    c.push(0xBF);
    c.extend_from_slice(&caps.to_le_bytes());
    c.extend_from_slice(&[0xBE, 1, 0, 0, 0, 0x31, 0xD2, 0x48, 0xB8]);
    c.extend_from_slice(&HC_ZYGOTE_HELLO.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1, 0x3D]);
    c.extend_from_slice(&ZYGOTE_MAGIC.to_le_bytes());
    c.extend_from_slice(&[0x75, 8]);
    emit_set_bit(c, 1 << 0);

    // Bit 1: HC_WINDOW_META_V2 feature probe
    c.extend_from_slice(&[0x48, 0xBF]);
    c.extend_from_slice(&WM_V2_PROBE_RBX.to_le_bytes());
    c.push(0xBE);
    c.extend_from_slice(&(WM_V2_PROBE_RCX as u32).to_le_bytes());
    c.extend_from_slice(&[0x31, 0xD2, 0x48, 0xB8]);
    c.extend_from_slice(&HC_WINDOW_META_V2.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1, 0x3D]);
    c.extend_from_slice(&(WM_V2_MAGIC as u32).to_le_bytes());
    c.extend_from_slice(&[0x75, 8]);
    emit_set_bit(c, 1 << 1);

    // Gen-0 Checkpoint: VTX_P23_VMCALL_CHECKPOINT(rbx, BASE_SENTINEL, (r13<<32)|r12)
    c.extend_from_slice(&[0x48, 0x89, 0xDF, 0x48, 0xBE]);
    c.extend_from_slice(&VTX_P23_BASE_SENTINEL.to_le_bytes());
    c.extend_from_slice(&[
        0x4C, 0x89, 0xEA, 0x48, 0xC1, 0xE2, 32, 0x44, 0x89, 0xE0, 0x48, 0x09, 0xC2,
    ]);
    c.push(0xB8);
    c.extend_from_slice(&(VTX_P23_VMCALL_CHECKPOINT as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);

    // === POST-FORK PRODUCTION LINUX CONTAINER 1 ===
    // Mutate [rbx] = VTX_P23_LINUX_DONE_SENTINEL.
    c.extend_from_slice(&[0x48, 0xB8]);
    c.extend_from_slice(&VTX_P23_LINUX_DONE_SENTINEL.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x89, 0x03]);

    // Bit 2: Storage CLAIM(/work/draft.txt, rw=1) -> r15 = claim_tok; traversal MUST return 0!
    emit_lea(c, patches, LEA_RDI, l_src);
    c.push(0xBE);
    c.extend_from_slice(&(VTX_P23_STOR_SRC_PATH.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0xBA, 1, 0, 0, 0, 0x31, 0xC9, 0x48, 0xB8]);
    c.extend_from_slice(&HC_VTX_STOR_CLAIM.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1, 0x49, 0x89, 0xC7]); // mov r15, rax (claim_tok)

    emit_lea(c, patches, LEA_RDI, l_trv);
    c.push(0xBE);
    c.extend_from_slice(&(VTX_P23_STOR_TRAVERSAL_PATH.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x31, 0xD2, 0x31, 0xC9, 0x48, 0xB8]);
    c.extend_from_slice(&HC_VTX_STOR_CLAIM.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    // Set bit 2 iff r15 != 0 && rax == 0.
    let mut skip_b2 = Vec::new();
    c.extend_from_slice(&[0x4D, 0x85, 0xFF, 0x0F, 0x84]); // test r15,r15; je
    skip_b2.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x85]); // test rax,rax; jne
    skip_b2.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    emit_set_bit(c, 1 << 2);
    let after_b2 = c.len();
    for j in skip_b2 {
        c[j..j + 4]
            .copy_from_slice(&(((after_b2 as isize) - ((j + 4) as isize)) as i32).to_le_bytes());
    }

    // Bit 3: Storage WRITE(r15, payload, len, 0) + READ(r15, rbx+0x600, 64, 0) -> len matches!
    c.extend_from_slice(&[0x4C, 0x89, 0xFF]); // mov rdi, r15
    emit_lea(c, patches, LEA_RSI, l_pay);
    c.push(0xBA);
    c.extend_from_slice(&(VTX_P23_STOR_PAYLOAD.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x31, 0xC9, 0x48, 0xB8]);
    c.extend_from_slice(&HC_VTX_STOR_WRITE.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1, 0x49, 0x89, 0xC6]); // mov r14, rax (written)

    c.extend_from_slice(&[0x4C, 0x89, 0xFF]); // mov rdi, r15
    c.extend_from_slice(&[0x48, 0x8D, 0xB3, 0x00, 0x06, 0x00, 0x00]); // lea rsi,[rbx+0x600]
    c.extend_from_slice(&[0xBA, 64, 0, 0, 0, 0x31, 0xC9, 0x48, 0xB8]);
    c.extend_from_slice(&HC_VTX_STOR_READ.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    let mut skip_b3 = Vec::new();
    c.extend_from_slice(&[
        0x49,
        0x83,
        0xFE,
        VTX_P23_STOR_PAYLOAD.len() as u8,
        0x0F,
        0x85,
    ]);
    skip_b3.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    c.extend_from_slice(&[
        0x48,
        0x83,
        0xF8,
        VTX_P23_STOR_PAYLOAD.len() as u8,
        0x0F,
        0x85,
    ]);
    skip_b3.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    emit_set_bit(c, 1 << 3);
    let after_b3 = c.len();
    for j in skip_b3 {
        c[j..j + 4]
            .copy_from_slice(&(((after_b3 as isize) - ((j + 4) as isize)) as i32).to_le_bytes());
    }

    // Bit 4: Storage RENAME_FSYNC(r15, /work/final.txt, len) -> [rbx+0x40] + RELEASE(r15) == 1
    c.extend_from_slice(&[0x4C, 0x89, 0xFF]);
    emit_lea(c, patches, LEA_RSI, l_dst);
    c.push(0xBA);
    c.extend_from_slice(&(VTX_P23_STOR_DST_PATH.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x31, 0xC9, 0x48, 0xB8]);
    c.extend_from_slice(&HC_VTX_STOR_RENAME_FSYNC.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1, 0x48, 0x89, 0x43, 0x40]); // [rbx+0x40] = receipt

    c.extend_from_slice(&[
        0x4C, 0x89, 0xFF, 0x31, 0xF6, 0x31, 0xD2, 0x31, 0xC9, 0x48, 0xB8,
    ]);
    c.extend_from_slice(&HC_VTX_STOR_RELEASE.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    let mut skip_b4 = Vec::new();
    c.extend_from_slice(&[0x48, 0x83, 0x7B, 0x40, 0, 0x0F, 0x84]);
    skip_b4.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x83, 0xF8, 1, 0x0F, 0x85]);
    skip_b4.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    emit_set_bit(c, 1 << 4);
    let after_b4 = c.len();
    for j in skip_b4 {
        c[j..j + 4]
            .copy_from_slice(&(((after_b4 as isize) - ((j + 4) as isize)) as i32).to_le_bytes());
    }

    // Bit 5: Clipboard immediate COPY(mime, mlen, copy_data, clen) -> gen != 0
    emit_lea(c, patches, LEA_RDI, l_mim);
    c.push(0xBE);
    c.extend_from_slice(&(VTX_P23_CLIP_MIME.len() as u32).to_le_bytes());
    emit_lea(c, patches, LEA_RDX, l_cpy);
    c.push(0xB9);
    c.extend_from_slice(&(VTX_P23_CLIP_COPY_DATA.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0xB8]);
    c.extend_from_slice(&HC_VTX_CLIP_COPY.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1, 0x48, 0x85, 0xC0, 0x74, 8]);
    emit_set_bit(c, 1 << 5);

    // Bit 6: Clipboard PASTE under Manual policy BEFORE host approval MUST return 0!
    c.extend_from_slice(&[0x48, 0x8D, 0xBB, 0x80, 0x06, 0x00, 0x00]); // lea rdi,[rbx+0x680]
    c.extend_from_slice(&[0xBE, 64, 0, 0, 0, 0x31, 0xD2, 0x31, 0xC9, 0x48, 0xB8]);
    c.extend_from_slice(&HC_VTX_CLIP_PASTE.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1, 0x48, 0x85, 0xC0, 0x75, 8]);
    emit_set_bit(c, 1 << 6);

    // Bit 7: Ask host to set host clipboard + explicitly approve Manual paste -> PASTE succeeds!
    c.extend_from_slice(&[0x31, 0xFF, 0x31, 0xF6, 0x31, 0xD2, 0x31, 0xC9]);
    c.push(0xB8);
    c.extend_from_slice(&(VTX_P23_VMCALL_APPROVE_CLIP as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);

    c.extend_from_slice(&[0x48, 0x8D, 0xBB, 0x80, 0x06, 0x00, 0x00]);
    c.extend_from_slice(&[0xBE, 64, 0, 0, 0, 0x31, 0xD2, 0x31, 0xC9, 0x48, 0xB8]);
    c.extend_from_slice(&HC_VTX_CLIP_PASTE.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1, 0x48, 0x89, 0x43, 0x48]); // [rbx+0x48] = paste ret
    c.extend_from_slice(&[0x3D]);
    c.extend_from_slice(&(VTX_P23_HOST_CLIP_DATA.len() as u32).to_le_bytes()); // cmp eax, len
    c.extend_from_slice(&[0x75, 8]);
    emit_set_bit(c, 1 << 7);

    // Bit 8: Typed Intent SEND(target=OVMF Container 2, uri, ulen) -> intent_id != 0
    c.push(0xBF);
    c.extend_from_slice(&VTX_P23_OVMF_CONTAINER_ID.to_le_bytes());
    emit_lea(c, patches, LEA_RSI, l_uri);
    c.push(0xBA);
    c.extend_from_slice(&(VTX_P23_INTENT_URI.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x31, 0xC9, 0x48, 0xB8]);
    c.extend_from_slice(&HC_VTX_INTENT_SEND.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1, 0x48, 0x85, 0xC0, 0x74, 8]);
    emit_set_bit(c, 1 << 8);

    // Bit 9: Multi-Window V2 MAP(win1, win2) + fill distinct left/right eye pixels + PRESENT_V2!
    emit_lea(c, patches, LEA_RDI, l_w1m);
    c.push(0xBE);
    c.extend_from_slice(&(WindowMetaV2::WIRE_BYTES as u32).to_le_bytes());
    c.extend_from_slice(&[0x31, 0xD2, 0x48, 0xB8]);
    c.extend_from_slice(&HC_WINDOW_META_V2.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1, 0x48, 0x89, 0x43, 0x10]); // [rbx+0x10]=tok1

    emit_lea(c, patches, LEA_RDI, l_w2m);
    c.push(0xBE);
    c.extend_from_slice(&(WindowMetaV2::WIRE_BYTES as u32).to_le_bytes());
    c.extend_from_slice(&[0x31, 0xD2, 0x48, 0xB8]);
    c.extend_from_slice(&HC_WINDOW_META_V2.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1, 0x48, 0x89, 0x43, 0x18]); // [rbx+0x18]=tok2

    // Fill [rbx+0x1000] (win1 + VR left eye) and [rbx+0x1800] (win2 + VR right eye) with distinct colors.
    c.push(0xFC);
    c.extend_from_slice(&[0x48, 0x8D, 0xBB, 0x00, 0x10, 0x00, 0x00, 0xB8]);
    c.extend_from_slice(&0xFF20_90F0u32.to_le_bytes());
    c.push(0xB9);
    c.extend_from_slice(&(VTX_P22_WIN1_W * VTX_P22_WIN1_H).to_le_bytes());
    c.extend_from_slice(&[0xF3, 0xAB]);

    c.extend_from_slice(&[0x48, 0x8D, 0xBB, 0x00, 0x18, 0x00, 0x00, 0xB8]);
    c.extend_from_slice(&0xFFF0_5030u32.to_le_bytes());
    c.push(0xB9);
    c.extend_from_slice(&(VTX_P22_WIN2_W * VTX_P22_WIN2_H).to_le_bytes());
    c.extend_from_slice(&[0xF3, 0xAB]);

    // Present win1 & win2 via HC_WINDOW_PRESENT_V2
    emit_lea(c, patches, LEA_RSI, l_w1p);
    c.extend_from_slice(&[
        0x48, 0x8D, 0xBB, 0x00, 0x04, 0x00, 0x00, 0xB9, 10, 0, 0, 0, 0xF3, 0x48, 0xA5,
    ]);
    c.extend_from_slice(&[
        0x48, 0x8B, 0x43, 0x10, 0x48, 0x89, 0x83, 0x08, 0x04, 0x00, 0x00,
    ]);
    c.extend_from_slice(&[
        0x48, 0x8D, 0x83, 0x00, 0x10, 0x00, 0x00, 0x48, 0x89, 0x83, 0x18, 0x04, 0x00, 0x00,
    ]);
    c.extend_from_slice(&[0x48, 0x8D, 0xBB, 0x00, 0x04, 0x00, 0x00]);
    c.push(0xBE);
    c.extend_from_slice(&(PresentV2::WIRE_BYTES as u32).to_le_bytes());
    c.extend_from_slice(&[0x31, 0xD2, 0x48, 0xB8]);
    c.extend_from_slice(&HC_WINDOW_PRESENT_V2.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1, 0x49, 0x89, 0xC6]); // r14 = pres1

    emit_lea(c, patches, LEA_RSI, l_w2p);
    c.extend_from_slice(&[
        0x48, 0x8D, 0xBB, 0x00, 0x04, 0x00, 0x00, 0xB9, 10, 0, 0, 0, 0xF3, 0x48, 0xA5,
    ]);
    c.extend_from_slice(&[
        0x48, 0x8B, 0x43, 0x18, 0x48, 0x89, 0x83, 0x08, 0x04, 0x00, 0x00,
    ]);
    c.extend_from_slice(&[
        0x48, 0x8D, 0x83, 0x00, 0x18, 0x00, 0x00, 0x48, 0x89, 0x83, 0x18, 0x04, 0x00, 0x00,
    ]);
    c.extend_from_slice(&[0x48, 0x8D, 0xBB, 0x00, 0x04, 0x00, 0x00]);
    c.push(0xBE);
    c.extend_from_slice(&(PresentV2::WIRE_BYTES as u32).to_le_bytes());
    c.extend_from_slice(&[0x31, 0xD2, 0x48, 0xB8]);
    c.extend_from_slice(&HC_WINDOW_PRESENT_V2.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]);
    let mut skip_b9 = Vec::new();
    c.extend_from_slice(&[0x49, 0x83, 0xFE, 1, 0x0F, 0x85]);
    skip_b9.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x83, 0xF8, 1, 0x0F, 0x85]);
    skip_b9.push(c.len());
    c.extend_from_slice(&0i32.to_le_bytes());
    emit_set_bit(c, 1 << 9);
    let after_b9 = c.len();
    for j in skip_b9 {
        c[j..j + 4]
            .copy_from_slice(&(((after_b9 as isize) - ((j + 4) as isize)) as i32).to_le_bytes());
    }

    // Bit 10: VirtIO-GPU Venus 3D submit(ctx=1, fence=1, tag=0x2300_0001) -> rax == 1
    c.extend_from_slice(&[0xBF, 1, 0, 0, 0, 0xBE, 1, 0, 0, 0, 0xBA]);
    c.extend_from_slice(&0x2300_0001u32.to_le_bytes());
    c.push(0xB8);
    c.extend_from_slice(&(VTX_P23_VMCALL_VENUS_3D as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1, 0x48, 0x83, 0xF8, 1, 0x75, 8]);
    emit_set_bit(c, 1 << 10);

    // Bit 11: Copy 64-byte VR desc template to [rbx+0x500], patch left_eye=rbx+0x1000 &
    // right_eye=rbx+0x1800, submit HC_VTX_VR_SUBMIT_FRAME -> rax != 0!
    emit_lea(c, patches, LEA_RSI, l_vrd);
    c.extend_from_slice(&[
        0x48, 0x8D, 0xBB, 0x00, 0x05, 0x00, 0x00, 0xB9, 8, 0, 0, 0, 0xF3, 0x48, 0xA5,
    ]);
    c.extend_from_slice(&[
        0x48, 0x8D, 0x83, 0x00, 0x10, 0x00, 0x00, 0x48, 0x89, 0x83, 0x10, 0x05, 0x00, 0x00,
    ]);
    c.extend_from_slice(&[
        0x48, 0x8D, 0x83, 0x00, 0x18, 0x00, 0x00, 0x48, 0x89, 0x83, 0x18, 0x05, 0x00, 0x00,
    ]);
    c.extend_from_slice(&[0x48, 0x8D, 0xBB, 0x00, 0x05, 0x00, 0x00]);
    c.push(0xBE);
    c.extend_from_slice(&(VTX_VR_DESC_WIRE_BYTES as u32).to_le_bytes());
    c.extend_from_slice(&[0x31, 0xD2, 0x31, 0xC9, 0x48, 0xB8]);
    c.extend_from_slice(&HC_VTX_VR_SUBMIT_FRAME.to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1, 0x48, 0x85, 0xC0, 0x74, 8]);
    emit_set_bit(c, 1 << 11);

    // Done: VTX_P23_VMCALL_DONE(rdi=VTX_P23_LINUX_CONTAINER_ID, rsi=[rbx], rdx=[rbx+0x38])
    c.push(0xBF);
    c.extend_from_slice(&VTX_P23_LINUX_CONTAINER_ID.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8B, 0x33, 0x48, 0x8B, 0x53, 0x38]);
    c.push(0xB8);
    c.extend_from_slice(&(VTX_P23_VMCALL_DONE as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x01, 0xC1, 0xEB, 0xFE]);
}

/// Builds the static 64-bit Ring-3 Linux `/init` ELF for Phase 23 (2-vCPU Linux 6.18.65 +
/// full Host-Services VMCALL suite + V2 multi-window + Venus 3D + CranVR Dual-Eye/Audio Sync).
pub fn build_vtx_host_services_init_elf() -> Vec<u8> {
    const BASE_VADDR: u64 = 0x0040_0000;
    const ELF_HDR_LEN: usize = 64;
    const PHDR_LEN: usize = 56;
    const PHDR_COUNT: usize = 2;
    const CODE_OFF: usize = ELF_HDR_LEN + PHDR_COUNT * PHDR_LEN;

    let sys_blobs: [&[u8]; 6] = [
        b"/proc\0",
        b"proc\0",
        b"/proc/version\0",
        b"/sys\0",
        b"sysfs\0",
        b"/sys/devices/system/cpu/online\0",
    ];
    let ro = build_p23_rodata_blobs();

    let mut c: Vec<u8> = Vec::with_capacity(2560);
    let mut patches: Vec<(usize, usize, usize)> = Vec::new();
    let mut emit_lea = |c: &mut Vec<u8>, reg_op: [u8; 3], label: usize| {
        c.extend_from_slice(&reg_op);
        let disp_off = c.len();
        c.extend_from_slice(&0i32.to_le_bytes());
        patches.push((disp_off, c.len(), label));
    };
    const LEA_RDI: [u8; 3] = [0x48, 0x8D, 0x3D];
    const LEA_RSI: [u8; 3] = [0x48, 0x8D, 0x35];
    const LEA_RDX: [u8; 3] = [0x48, 0x8D, 0x15];

    // mov rbx, VTX_P23_RW_BASE_VA; pre-fault stack, Page 0, and Page 1!
    c.extend_from_slice(&[0x48, 0xBB]);
    c.extend_from_slice(&VTX_P23_RW_BASE_VA.to_le_bytes());
    c.extend_from_slice(&[0x50, 0x58, 0x48, 0xB8]);
    c.extend_from_slice(&VTX_P23_BASE_SENTINEL.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x89, 0x03]);
    c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x00, 0x10, 0x00, 0x00, 0, 0, 0, 0]);

    // Mount /proc + read /proc/version -> r12
    c.extend_from_slice(&[0xB8, 83, 0, 0, 0]);
    emit_lea(&mut c, LEA_RDI, 0);
    c.extend_from_slice(&[0xBE, 0xED, 0x01, 0x00, 0x00, 0x0F, 0x05, 0xB8, 165, 0, 0, 0]);
    emit_lea(&mut c, LEA_RDI, 1);
    emit_lea(&mut c, LEA_RSI, 0);
    emit_lea(&mut c, LEA_RDX, 1);
    c.extend_from_slice(&[0x45, 0x31, 0xD2, 0x45, 0x31, 0xC0, 0x0F, 0x05]);

    c.extend_from_slice(&[
        0xB8, 0x01, 0x01, 0x00, 0x00, 0x48, 0xC7, 0xC7, 0x9C, 0xFF, 0xFF, 0xFF,
    ]);
    emit_lea(&mut c, LEA_RSI, 2);
    c.extend_from_slice(&[0x31, 0xD2, 0x45, 0x31, 0xD2, 0x0F, 0x05, 0x49, 0x89, 0xC7]);
    c.extend_from_slice(&[
        0x31, 0xC0, 0x4C, 0x89, 0xFF, 0x48, 0x8D, 0xB3, 0x00, 0x01, 0x00, 0x00,
    ]);
    c.extend_from_slice(&[0xBA, 96, 0, 0, 0, 0x0F, 0x05, 0x49, 0x89, 0xC4]);
    c.extend_from_slice(&[0xB8, 3, 0, 0, 0, 0x4C, 0x89, 0xFF, 0x0F, 0x05]);

    // Mount /sys + read /sys/devices/system/cpu/online -> r13
    c.extend_from_slice(&[0xB8, 83, 0, 0, 0]);
    emit_lea(&mut c, LEA_RDI, 3);
    c.extend_from_slice(&[0xBE, 0xED, 0x01, 0x00, 0x00, 0x0F, 0x05, 0xB8, 165, 0, 0, 0]);
    emit_lea(&mut c, LEA_RDI, 4);
    emit_lea(&mut c, LEA_RSI, 3);
    emit_lea(&mut c, LEA_RDX, 4);
    c.extend_from_slice(&[0x45, 0x31, 0xD2, 0x45, 0x31, 0xC0, 0x0F, 0x05]);

    c.extend_from_slice(&[
        0xB8, 0x01, 0x01, 0x00, 0x00, 0x48, 0xC7, 0xC7, 0x9C, 0xFF, 0xFF, 0xFF,
    ]);
    emit_lea(&mut c, LEA_RSI, 5);
    c.extend_from_slice(&[0x31, 0xD2, 0x45, 0x31, 0xD2, 0x0F, 0x05, 0x49, 0x89, 0xC7]);
    c.extend_from_slice(&[
        0x31, 0xC0, 0x4C, 0x89, 0xFF, 0x48, 0x8D, 0xB3, 0x80, 0x01, 0x00, 0x00,
    ]);
    c.extend_from_slice(&[0xBA, 16, 0, 0, 0, 0x0F, 0x05, 0x49, 0x89, 0xC5]);
    c.extend_from_slice(&[0xB8, 3, 0, 0, 0, 0x4C, 0x89, 0xFF, 0x0F, 0x05]);

    // Pin CPU 0 -> CPU 1 -> CPU 0
    let emit_pin = |c: &mut Vec<u8>, mask: u32, dst_off: u32| {
        c.extend_from_slice(&[0x48, 0xC7, 0x83, 0x00, 0x02, 0x00, 0x00]);
        c.extend_from_slice(&mask.to_le_bytes());
        c.extend_from_slice(&[0xB8, 203, 0, 0, 0, 0x31, 0xFF, 0xBE, 8, 0, 0, 0]);
        c.extend_from_slice(&[0x48, 0x8D, 0x93, 0x00, 0x02, 0x00, 0x00, 0x0F, 0x05]);
        c.extend_from_slice(&[0xC7, 0x83, 0x10, 0x02, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF]);
        c.extend_from_slice(&[
            0xB8, 0x35, 0x01, 0x00, 0x00, 0x48, 0x8D, 0xBB, 0x10, 0x02, 0x00, 0x00,
        ]);
        c.extend_from_slice(&[
            0x31, 0xF6, 0x31, 0xD2, 0x0F, 0x05, 0x8B, 0x83, 0x10, 0x02, 0x00, 0x00,
        ]);
        c.extend_from_slice(&[0x66, 0x89, 0x83]);
        c.extend_from_slice(&dst_off.to_le_bytes());
    };
    emit_pin(&mut c, 0x1, 0x220);
    emit_pin(&mut c, 0x2, 0x222);
    emit_pin(&mut c, 0x1, 0x224);

    emit_p23_common_guest_body(&mut c, &mut patches, 6);

    let mut label_offs = [0usize; 18];
    for (i, b) in sys_blobs.iter().enumerate() {
        label_offs[i] = c.len();
        c.extend_from_slice(b);
    }
    let tail_blobs: [&[u8]; 12] = [
        &ro.win1_meta,
        &ro.win2_meta,
        &ro.win1_pres,
        &ro.win2_pres,
        &ro.vr_desc,
        VTX_P23_STOR_SRC_PATH.as_bytes(),
        VTX_P23_STOR_DST_PATH.as_bytes(),
        VTX_P23_STOR_TRAVERSAL_PATH.as_bytes(),
        VTX_P23_STOR_PAYLOAD,
        VTX_P23_CLIP_MIME.as_bytes(),
        VTX_P23_CLIP_COPY_DATA,
        VTX_P23_INTENT_URI.as_bytes(),
    ];
    for (i, b) in tail_blobs.iter().enumerate() {
        label_offs[6 + i] = c.len();
        c.extend_from_slice(b);
    }
    for (disp_off, next_ip, label) in patches {
        let rel = ((label_offs[label] as isize) - (next_ip as isize)) as i32;
        c[disp_off..disp_off + 4].copy_from_slice(&rel.to_le_bytes());
    }

    let total_len = (CODE_OFF + c.len()) as u64;
    let mut elf = Vec::with_capacity(total_len as usize);
    elf.extend_from_slice(&[0x7F, b'E', b'L', b'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    elf.extend_from_slice(&2u16.to_le_bytes());
    elf.extend_from_slice(&62u16.to_le_bytes());
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&(BASE_VADDR + CODE_OFF as u64).to_le_bytes());
    elf.extend_from_slice(&(ELF_HDR_LEN as u64).to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&0u32.to_le_bytes());
    elf.extend_from_slice(&(ELF_HDR_LEN as u16).to_le_bytes());
    elf.extend_from_slice(&(PHDR_LEN as u16).to_le_bytes());
    elf.extend_from_slice(&(PHDR_COUNT as u16).to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());

    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&5u32.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes());
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes());
    elf.extend_from_slice(&total_len.to_le_bytes());
    elf.extend_from_slice(&total_len.to_le_bytes());
    elf.extend_from_slice(&PAGE_4K.to_le_bytes());

    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&6u32.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&VTX_P23_RW_BASE_VA.to_le_bytes());
    elf.extend_from_slice(&VTX_P23_RW_BASE_VA.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&(PAGE_4K * 2).to_le_bytes());
    elf.extend_from_slice(&PAGE_4K.to_le_bytes());

    elf.extend_from_slice(&c);
    elf
}

/// Builds the SVR4 `070701` newc CPIO initramfs containing the Phase 23 `/init` ELF.
pub fn build_vtx_host_services_initramfs() -> Vec<u8> {
    let elf = build_vtx_host_services_init_elf();
    build_vtx_initramfs_with_init(&elf)
}

const FB_PML4_GPA: u64 = 0x0001_0000;
const FB_PDPT_GPA: u64 = 0x0001_1000;
const FB_PD0_GPA: u64 = 0x0001_2000;
const FB_GDT_GPA: u64 = 0x0001_6000;
const FB_TSS_GPA: u64 = 0x0001_7000;
const FB_BOOT_PARAMS_GPA: u64 = 0x0002_0000;
const FB_CODE_GPA: u64 = 0x0003_0000;
const FB_STACK_GPA: u64 = 0x0004_0000;

/// Populates a 4 MiB fallback guest RAM executing the exact Phase 23 Host-Services VMCALL
/// protocol when built without an embedded Linux `bzImage`.
pub fn populate_vtx_host_services_fallback_ram(
    ram: &mut [u8],
    vcpu_count: u8,
) -> Result<(), VtxLinuxBootError> {
    if ram.len() < (VTX_LZ2_FALLBACK_CHUNKS * PAGE_2M as usize) {
        return Err(VtxLinuxBootError::RamTooSmall);
    }
    ram.fill(0);
    let wr_u64 = |buf: &mut [u8], gpa: u64, v: u64| {
        let off = gpa as usize;
        buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };
    let wr_u16 = |buf: &mut [u8], gpa: u64, v: u16| {
        let off = gpa as usize;
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    };

    wr_u64(ram, FB_PML4_GPA, FB_PDPT_GPA | 0x3);
    wr_u64(ram, FB_PDPT_GPA, FB_PD0_GPA | 0x3);
    for pde in 0..512u64 {
        wr_u64(ram, FB_PD0_GPA + pde * 8, (pde << 21) | 0x83);
    }
    let tss_lim = 0x67u64;
    let tss_lo = (tss_lim & 0xFFFF)
        | ((FB_TSS_GPA & 0x00FF_FFFF) << 16)
        | (0x8Bu64 << 40)
        | (((tss_lim >> 16) & 0xF) << 48)
        | (((FB_TSS_GPA >> 24) & 0xFF) << 56);
    wr_u64(ram, FB_GDT_GPA, 0);
    wr_u64(ram, FB_GDT_GPA + 8, 0x00AF_9B00_0000_FFFF);
    wr_u64(ram, FB_GDT_GPA + 16, 0x00CF_9300_0000_FFFF);
    wr_u64(ram, FB_GDT_GPA + 24, tss_lo);
    wr_u64(ram, FB_GDT_GPA + 32, FB_TSS_GPA >> 32);
    wr_u16(ram, FB_TSS_GPA + 102, 0x0068);

    wr_u16(ram, FB_BOOT_PARAMS_GPA + 0x1FE, LINUX_BOOT_FLAG);
    ram[(FB_BOOT_PARAMS_GPA + 0x202) as usize..(FB_BOOT_PARAMS_GPA + 0x206) as usize]
        .copy_from_slice(&LINUX_HDRS_MAGIC.to_le_bytes());
    let acpi = VtxAcpiTables::build(vcpu_count.max(1), VTX_PCIE_ECAM_BASE)
        .ok_or(VtxLinuxBootError::UnderlyingPlanFailed)?;
    if !acpi.write_to_guest(|gpa, src| {
        let start = gpa as usize;
        if start + src.len() > ram.len() {
            return false;
        }
        ram[start..start + src.len()].copy_from_slice(src);
        true
    }) {
        return Err(VtxLinuxBootError::RamTooSmall);
    }

    let fb_ver = b"CranOS-Fallback-Linux-Protocol 0.0\n";
    let fb_onl = b"0\n";
    let wb = VTX_P23_FALLBACK_WORK_GPA as usize;
    ram[wb + 0x100..wb + 0x100 + fb_ver.len()].copy_from_slice(fb_ver);
    ram[wb + 0x180..wb + 0x180 + fb_onl.len()].copy_from_slice(fb_onl);

    let ro = build_p23_rodata_blobs();
    let mut c: Vec<u8> = Vec::with_capacity(2048);
    let mut patches: Vec<(usize, usize, usize)> = Vec::new();

    c.extend_from_slice(&[0x48, 0xBB]);
    c.extend_from_slice(&VTX_P23_FALLBACK_WORK_GPA.to_le_bytes());
    c.extend_from_slice(&[0x48, 0xB8]);
    c.extend_from_slice(&VTX_P23_BASE_SENTINEL.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x89, 0x03, 0x41, 0xBC]);
    c.extend_from_slice(&(fb_ver.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x41, 0xBD]);
    c.extend_from_slice(&(fb_onl.len() as u32).to_le_bytes());

    emit_p23_common_guest_body(&mut c, &mut patches, 0);

    let tail_blobs: [&[u8]; 12] = [
        &ro.win1_meta,
        &ro.win2_meta,
        &ro.win1_pres,
        &ro.win2_pres,
        &ro.vr_desc,
        VTX_P23_STOR_SRC_PATH.as_bytes(),
        VTX_P23_STOR_DST_PATH.as_bytes(),
        VTX_P23_STOR_TRAVERSAL_PATH.as_bytes(),
        VTX_P23_STOR_PAYLOAD,
        VTX_P23_CLIP_MIME.as_bytes(),
        VTX_P23_CLIP_COPY_DATA,
        VTX_P23_INTENT_URI.as_bytes(),
    ];
    let mut label_offs = [0usize; 12];
    for (i, b) in tail_blobs.iter().enumerate() {
        label_offs[i] = c.len();
        c.extend_from_slice(b);
    }
    for (disp_off, next_ip, label) in patches {
        let rel = ((label_offs[label] as isize) - (next_ip as isize)) as i32;
        c[disp_off..disp_off + 4].copy_from_slice(&rel.to_le_bytes());
    }

    let start = FB_CODE_GPA as usize;
    if start + c.len() > FB_STACK_GPA as usize {
        return Err(VtxLinuxBootError::RamTooSmall);
    }
    ram[start..start + c.len()].copy_from_slice(&c);
    Ok(())
}

/// Builds the validated 64-bit VMCS guest state for the Phase 23 fallback guest.
pub fn vtx_host_services_fallback_guest_state(
    caps: &VmxCapabilities,
) -> Result<VmcsGuestState, VmcsValidationError> {
    VmcsGuestState::identity_long_mode_64(
        caps,
        FB_PML4_GPA,
        FB_GDT_GPA,
        FB_TSS_GPA,
        FB_CODE_GPA,
        FB_STACK_GPA - 16,
    )
}

// ============================================================================
// Part 6: Fail-Closed Phase 23 Dual-OS + Host-Services Verdict Summary
// ============================================================================

/// Complete fail-closed verdict summary for Intel VT-x Phase 23
/// (`POST /vm/vtx_host_services_dualos_probe`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxHostServicesDualOsSummary {
    pub real_linux_present: bool,
    pub ovmf_present: bool,
    pub balloon_transfer_bytes: u64,
    pub balloon_transfer_conserved_ok: bool,
    pub sound_pcm_crc32: u32,
    pub input_events_delivered: u64,
    pub storage_claim_write_read_ok: bool,
    pub storage_rename_fsync_receipt: u64,
    pub storage_traversal_denied: bool,
    pub clipboard_copy_ok: bool,
    pub clipboard_manual_denied_ok: bool,
    pub clipboard_approved_paste_ok: bool,
    pub intent_delivered_to_ovmf_ok: bool,
    pub vr_frame_seq: u64,
    pub vr_venus_fence: u64,
    pub vr_av_skew_us: u64,
    pub vr_left_crc: u32,
    pub vr_right_crc: u32,
    pub crnvtxh2_noalloc_ok: bool,
    pub arena_bytes_mid: u64,
    pub dual_os_simultaneous: bool,
    pub linux_host_apic: u32,
    pub ovmf_host_apic: u32,
    pub linux_vpid: u16,
    pub ovmf_vpid: u16,
    pub linux_eptp: u64,
    pub ovmf_eptp: u64,
    pub linux_win_count: u32,
    pub linux_ok: bool,
    pub ovmf_ok: bool,
    pub ovmf_pid: u32,
    pub rogue_malformed_vmcalls_rejected: u32,
    pub rogue_triple_fault_trapped: bool,
    pub rogue_ept_violation_trapped: bool,
    pub rogue_locks_revoked: u32,
    pub rogue_arena_peak_delta: u64,
    pub rogue_arena_reclaimed_bytes: u64,
    pub linux_base_preserved: bool,
    pub ovmf_base_preserved: bool,
    pub arena_bytes_after: u64,
}

impl VtxHostServicesDualOsSummary {
    /// Returns `true` ONLY when every Host-Services VMCALL, Balloon transfer, Dual-OS
    /// simultaneous execution, CranVR sync, fault-isolation & grant revocation, and zero-leak
    /// invariant passes.
    pub fn passed(&self) -> bool {
        self.balloon_transfer_bytes >= (VTX_P23_BALLOON_TRANSFER_CHUNKS as u64) * PAGE_2M
            && self.balloon_transfer_conserved_ok
            && self.sound_pcm_crc32 != 0
            && self.input_events_delivered >= 4
            && self.storage_claim_write_read_ok
            && self.storage_rename_fsync_receipt != 0
            && self.storage_traversal_denied
            && self.clipboard_copy_ok
            && self.clipboard_manual_denied_ok
            && self.clipboard_approved_paste_ok
            && self.intent_delivered_to_ovmf_ok
            && self.vr_frame_seq >= 1
            && self.vr_venus_fence >= 1
            && self.vr_av_skew_us <= VTX_VR_MAX_AV_SKEW_US
            && self.vr_left_crc != 0
            && self.vr_right_crc != 0
            && self.vr_left_crc != self.vr_right_crc
            && self.crnvtxh2_noalloc_ok
            && self.arena_bytes_mid == 0
            && self.dual_os_simultaneous
            && self.linux_host_apic != self.ovmf_host_apic
            && self.linux_vpid != 0
            && self.ovmf_vpid != 0
            && self.linux_vpid != self.ovmf_vpid
            && self.linux_eptp != 0
            && self.ovmf_eptp != 0
            && self.linux_eptp != self.ovmf_eptp
            && self.linux_win_count >= 2
            && self.linux_ok
            && self.ovmf_ok
            && self.ovmf_pid == 4001
            && self.rogue_malformed_vmcalls_rejected >= 4
            && self.rogue_triple_fault_trapped
            && self.rogue_ept_violation_trapped
            && self.rogue_locks_revoked >= 1
            && self.rogue_arena_peak_delta >= PAGE_2M
            && self.rogue_arena_reclaimed_bytes == self.rogue_arena_peak_delta
            && self.linux_base_preserved
            && self.ovmf_base_preserved
            && self.arena_bytes_after == 0
    }
}
