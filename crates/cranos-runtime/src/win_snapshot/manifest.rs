//! `CRANWIN1` Windows/UEFI base-snapshot manifest, provenance, compatibility checks, and clock
//! rebasing.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use sha2::{Digest, Sha256};

use super::bin::{BinReader, BinWriter};
use crate::vlapic::VlapicState;

/// Magic identifying a `CRANWIN1` Windows/UEFI base-snapshot manifest.
pub const WIN_SNAPSHOT_MAGIC: &[u8; 8] = b"CRANWIN1";
/// Current wire format version for `CRANWIN1`.
pub const WIN_SNAPSHOT_VERSION: u32 = 1;
/// Guest virtual hardware ABI layout version (Q35 + Bochs VBE + NVMe + xHCI + e1000 + Hyper-V).
pub const WIN_GUEST_LAYOUT_VERSION: u32 = 1;
/// Magic identifying an on-disk Windows snapshot stream header (`CRANWDSK`).
pub const WIN_DISK_SNAPSHOT_MAGIC: &[u8; 8] = b"CRANWDSK";
/// Magic identifying a 4 KiB dual-bank NVMe index bank (`CRANWIDX`).
pub const WIN_STORE_INDEX_MAGIC: &[u8; 8] = b"CRANWIDX";
/// Size of one dual-bank atomic index bank in bytes.
pub const WIN_STORE_INDEX_BYTES: usize = 4096;
/// Start offset of 2 MiB-aligned payload regions after the two 4 KiB index banks.
pub const WIN_STORE_DATA_OFFSET: u64 = 2 * 1024 * 1024;
/// Maximum number of sparse 2 MiB guest RAM chunks (16 GiB).
pub const MAX_WIN_RAM_CHUNKS: usize = 8192;
/// Maximum byte length of one sparse guest RAM or Bochs VBE framebuffer chunk (2 MiB).
pub const WIN_CHUNK_MAX_BYTES: u32 = 2 * 1024 * 1024;
/// Maximum encoded `CRANWIN1` manifest size accepted on restore (16 MiB).
pub const MAX_WIN_MANIFEST_BYTES: usize = 16 * 1024 * 1024;
/// Fixed count of 2 MiB frames in the 16 MiB Bochs VBE linear framebuffer.
pub const WIN_FB_CHUNK_COUNT: usize = 8;
/// Maximum number of frozen 4 KiB `CowOverlay` dirty pages in one Windows base snapshot (1 GiB).
pub const MAX_WIN_COW_PAGES: usize = 262_144;
/// Maximum OVMF variable store size accepted in a manifest (4 MiB).
pub const MAX_WIN_FW_VARSTORE_BYTES: usize = 4 * 1024 * 1024;
/// Maximum XSAVE area size accepted in a manifest.
pub const MAX_WIN_XSAVE_BYTES: usize = 4096;
/// Exact byte length of the AMD SVM VMCB save area (`0x400..0x1000`).
pub const WIN_VMCB_SAVE_BYTES: usize = 0xC00;

const MAX_DEVICE_BLOB_BYTES: usize = 256 * 1024;
const MAX_REV_TAG_BYTES: usize = 256;

/// Computes SHA-256 over `bytes`.
pub fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(bytes);
    let digest = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Errors returned while encoding, validating, storing, or restoring a Windows base snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WinSnapshotError {
    Codec(&'static str),
    FirmwareMismatch,
    DiskRevisionMismatch,
    DiskSizeMismatch,
    MemorySizeMismatch,
    LayoutVersionMismatch,
    OriginPolicyRejected,
    NotShareableTemplate,
    EncryptionRequired,
    ChecksumMismatch(&'static str),
    NoValidSnapshot,
    InsufficientStoreSpace,
    BlockIo(&'static str),
    Cancelled,
}

impl fmt::Display for WinSnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Codec(msg) => write!(f, "Windows snapshot codec error: {msg}"),
            Self::FirmwareMismatch => {
                write!(f, "Windows snapshot firmware hash does not match OVMF.fd")
            }
            Self::DiskRevisionMismatch => write!(
                f,
                "Windows snapshot disk revision does not match source image"
            ),
            Self::DiskSizeMismatch => write!(
                f,
                "Windows snapshot sector count does not match source image"
            ),
            Self::MemorySizeMismatch => {
                write!(f, "Windows snapshot RAM size does not match requested VM")
            }
            Self::LayoutVersionMismatch => write!(
                f,
                "Windows snapshot virtual hardware layout version mismatch"
            ),
            Self::OriginPolicyRejected => write!(
                f,
                "Windows snapshot provenance does not match requested origin"
            ),
            Self::NotShareableTemplate => {
                write!(
                    f,
                    "personal Windows session snapshot cannot be used as a shared public template"
                )
            }
            Self::EncryptionRequired => {
                write!(
                    f,
                    "personal Windows snapshot requires an encrypted store at rest"
                )
            }
            Self::ChecksumMismatch(part) => {
                write!(f, "Windows snapshot SHA-256 mismatch in {part}")
            }
            Self::NoValidSnapshot => write!(f, "no valid Windows base snapshot found in store"),
            Self::InsufficientStoreSpace => {
                write!(f, "Windows snapshot store lacks space for staging")
            }
            Self::BlockIo(msg) => write!(f, "Windows snapshot store I/O error: {msg}"),
            Self::Cancelled => write!(f, "Windows snapshot write cancelled"),
        }
    }
}

/// Provenance of the Windows disk image from which a base snapshot was captured.
///
/// A `DesktopReadyUnlocked` signal alone never proves that an installed Windows system holds no
/// personal accounts or private files. Provenance stays explicit so owner-private snapshots can
/// never be treated as public/shareable templates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemplateOrigin {
    /// Clean managed/test Windows image verified free of personal accounts and open user files.
    CleanManagedImage = 1,
    /// Snapshot captured from the owner's personal installed Windows environment (owner-private
    /// only; never exported or shared as a public template).
    OwnerPersonalWindows = 2,
}

impl TemplateOrigin {
    /// Returns `true` only for a verified clean managed image eligible as a common public template.
    pub const fn may_share_as_common_base(self) -> bool {
        matches!(self, Self::CleanManagedImage)
    }

    /// Returns `true` when persisting this snapshot to disk requires encryption at rest (point 110).
    pub const fn requires_encryption_at_rest(self) -> bool {
        matches!(self, Self::OwnerPersonalWindows)
    }

    fn from_u8(v: u8) -> Result<Self, &'static str> {
        match v {
            1 => Ok(Self::CleanManagedImage),
            2 => Ok(Self::OwnerPersonalWindows),
            _ => Err("unknown Windows template origin"),
        }
    }
}

/// Exact source-image and virtual-hardware fingerprint pinned to a Windows base snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WinSourceFingerprint {
    pub firmware_sha256: [u8; 32],
    pub disk_rev_tag: String,
    pub total_sectors: u64,
    pub mem_mib: u32,
    pub guest_layout_version: u32,
    pub origin: TemplateOrigin,
}

impl WinSourceFingerprint {
    /// Verifies that `self` (the snapshot's recorded source) matches `expected` (the live source
    /// being launched). When `require_shareable_template` is `true`, rejects `OwnerPersonalWindows`.
    pub fn validate_for_restore(
        &self,
        expected: &Self,
        require_shareable_template: bool,
    ) -> Result<(), WinSnapshotError> {
        if require_shareable_template && !self.origin.may_share_as_common_base() {
            return Err(WinSnapshotError::NotShareableTemplate);
        }
        if self.guest_layout_version != expected.guest_layout_version {
            return Err(WinSnapshotError::LayoutVersionMismatch);
        }
        if self.firmware_sha256 != expected.firmware_sha256 {
            return Err(WinSnapshotError::FirmwareMismatch);
        }
        if self.total_sectors != expected.total_sectors {
            return Err(WinSnapshotError::DiskSizeMismatch);
        }
        if self.disk_rev_tag != expected.disk_rev_tag {
            return Err(WinSnapshotError::DiskRevisionMismatch);
        }
        if self.mem_mib != expected.mem_mib {
            return Err(WinSnapshotError::MemorySizeMismatch);
        }
        if self.origin != expected.origin {
            return Err(WinSnapshotError::OriginPolicyRejected);
        }
        Ok(())
    }
}

/// Distinct per-clone runtime identity assigned on every restore from a common Windows base.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WinCloneIdentity {
    pub session_id: u64,
    pub clone_seq: u64,
    pub overlay_id: u64,
    pub guest_mac: [u8; 6],
}

/// Allocates strictly monotonic, non-repeating [`WinCloneIdentity`] values for live clones.
///
/// One host-wide allocator guarantees distinct locally-administered guest MACs (`52:54:XX:XX:XX:XX`)
/// across any `2^32` contiguous sessions; callers managing long-lived concurrent guests can pass
/// an active-MAC check to [`Self::try_allocate_avoiding`]. Once any counter reaches `u64::MAX`,
/// further allocations return `None` instead of saturating and reusing `u64::MAX`.
#[derive(Clone, Debug)]
pub struct WinCloneAllocator {
    next_session_id: Option<u64>,
    next_clone_seq: Option<u64>,
    next_overlay_id: Option<u64>,
}

impl Default for WinCloneAllocator {
    fn default() -> Self {
        Self::new(1, 1)
    }
}

impl WinCloneAllocator {
    pub const fn new(first_session_id: u64, first_overlay_id: u64) -> Self {
        Self {
            next_session_id: Some(if first_session_id == 0 {
                1
            } else {
                first_session_id
            }),
            next_clone_seq: Some(1),
            next_overlay_id: Some(if first_overlay_id == 0 {
                1
            } else {
                first_overlay_id
            }),
        }
    }

    /// Allocates the next unique identity, returning `None` if any monotonic counter has exhausted
    /// `u64::MAX` (never reuses a saturated ID).
    pub fn try_allocate(&mut self) -> Option<WinCloneIdentity> {
        let session_id = self.next_session_id?;
        let clone_seq = self.next_clone_seq?;
        let overlay_id = self.next_overlay_id?;
        self.next_session_id = session_id.checked_add(1);
        self.next_clone_seq = clone_seq.checked_add(1);
        self.next_overlay_id = overlay_id.checked_add(1);
        let mac_tail = (session_id as u32).to_be_bytes();
        // Locally administered unicast MAC (`52:54:...`), distinct over any 2^32 sequential IDs.
        let guest_mac = [
            0x52,
            0x54,
            mac_tail[0],
            mac_tail[1],
            mac_tail[2],
            mac_tail[3],
        ];
        Some(WinCloneIdentity {
            session_id,
            clone_seq,
            overlay_id,
            guest_mac,
        })
    }

    /// Allocates the next unique identity whose `guest_mac` is not currently held by any live
    /// concurrent guest (`mac_in_use(mac) == false`), bounded to at most 1024 skip attempts.
    pub fn try_allocate_avoiding<F>(&mut self, mut mac_in_use: F) -> Option<WinCloneIdentity>
    where
        F: FnMut([u8; 6]) -> bool,
    {
        for _ in 0..1024 {
            let id = self.try_allocate()?;
            if !mac_in_use(id.guest_mac) {
                return Some(id);
            }
        }
        None
    }

    /// Convenience wrapper over [`Self::try_allocate`] for non-saturated allocators.
    pub fn allocate(&mut self) -> WinCloneIdentity {
        self.try_allocate()
            .expect("WinCloneAllocator counter exhausted")
    }
}

/// Monotonic guest clock anchor captured at snapshot time so restored Windows QPC, Hyper-V
/// `TimeRefCount`, HPET, ACPI PM timer, and TSC resume smoothly without backward jumps or stale
/// watchdog expirations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WinClockAnchor {
    /// Guest-visible TSC value (`host_tsc + vmcb_tsc_offset`) at capture.
    pub guest_tsc: u64,
    /// Guest elapsed monotonic nanoseconds since VM boot (`capture_now_ns - boot_start_ns`).
    pub guest_elapsed_ns: u64,
    /// Calibrated TSC frequency in Hz at capture.
    pub tsc_hz: u64,
}

impl WinClockAnchor {
    /// Computes the VMCB `TSC_OFFSET` for a restore occurring at `restore_host_tsc` so the guest
    /// observes `RDTSC == self.guest_tsc` immediately on resume.
    pub const fn rebased_tsc_offset(&self, restore_host_tsc: u64) -> u64 {
        self.guest_tsc.wrapping_sub(restore_host_tsc)
    }

    /// Computes the synthetic `boot_start_ns` for a restore occurring at `restore_now_ns` so
    /// `restore_now_ns.saturating_sub(boot_start_ns) == self.guest_elapsed_ns` (when
    /// `restore_now_ns >= guest_elapsed_ns`, or `0` with explicit elapsed bias otherwise).
    pub const fn rebased_boot_start_ns(&self, restore_now_ns: u64) -> u64 {
        restore_now_ns.saturating_sub(self.guest_elapsed_ns)
    }
}

/// Complete architectural state of the UEFI/Windows vCPU at capture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WinVcpuState {
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rbp: u64,
    pub rsp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    /// Raw `0xC00`-byte AMD SVM VMCB save area (`0x400..0x1000`), preserving all architectural
    /// control registers, segment descriptors, `EFER`, `G_PAT`, `STAR`/`LSTAR`/`CSTAR`/`SFMASK`,
    /// `KERNEL_GS_BASE`, `SYSENTER_CS`/`ESP`/`EIP`, `DR6`/`DR7`, `RIP`, `RFLAGS`, and `CPL`.
    pub vmcb_save: Vec<u8>,
    pub xcr0: u64,
    pub xsave: Vec<u8>,
    pub tsc_aux: u64,
    pub spec_ctrl: u64,
    pub apic_base_msr: u64,
    pub lapic_irr: [u64; 4],
    pub halted: bool,
}

impl Default for WinVcpuState {
    fn default() -> Self {
        Self {
            rax: 0,
            rbx: 0,
            rcx: 0,
            rdx: 0,
            rsi: 0,
            rdi: 0,
            rbp: 0,
            rsp: 0,
            r8: 0,
            r9: 0,
            r10: 0,
            r11: 0,
            r12: 0,
            r13: 0,
            r14: 0,
            r15: 0,
            vmcb_save: vec![0u8; WIN_VMCB_SAVE_BYTES],
            xcr0: 0,
            xsave: Vec::new(),
            tsc_aux: 0,
            spec_ctrl: 0,
            apic_base_msr: 0,
            lapic_irr: [0; 4],
            halted: false,
        }
    }
}

/// Descriptor for one 2 MiB sparse guest RAM or Bochs VBE framebuffer chunk.
///
/// `sha256` holds the 32-byte SHA-256 digest in an unencrypted store, or the 16-byte AES-256-GCM
/// tag in `[0..16]` followed by 16 zero bytes in an encrypted point-110 store (`sealed.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WinChunkDesc {
    pub chunk_idx: u32,
    pub gpa: u64,
    pub byte_len: u32,
    pub sha256: [u8; 32],
}

/// Descriptor for one frozen 4 KiB dirty disk page from the base boot's `CowOverlay`.
///
/// `sha256` holds the 32-byte SHA-256 digest in an unencrypted store, or the 16-byte AES-256-GCM
/// tag in `[0..16]` followed by 16 zero bytes in an encrypted point-110 store (`sealed.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WinCowPageDesc {
    pub nsid: u32,
    pub page_idx: u64,
    pub sha256: [u8; 32],
}

/// Complete self-describing manifest for one `CRANWIN1` Windows/UEFI base snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WinSnapshotManifest {
    pub source: WinSourceFingerprint,
    pub clock: WinClockAnchor,
    pub vcpu: WinVcpuState,
    pub lapic: VlapicState,
    pub bochs_fb_gpa: u64,
    pub fw_varstore: Vec<u8>,
    pub pci_blob: Vec<u8>,
    pub vbe_blob: Vec<u8>,
    pub nvme_blob: Vec<u8>,
    pub xhci_blob: Vec<u8>,
    pub e1000_blob: Vec<u8>,
    pub eth_bridge_blob: Vec<u8>,
    pub ioapic_blob: Vec<u8>,
    pub hpet_blob: Vec<u8>,
    pub acpi_pm_blob: Vec<u8>,
    pub cmos_blob: Vec<u8>,
    pub hyperv_blob: Vec<u8>,
    pub ps2_blob: Vec<u8>,
    pub fw_cfg_blob: Vec<u8>,
    pub legacy_misc_blob: Vec<u8>,
    pub ram_chunks: Vec<WinChunkDesc>,
    pub fb_chunks: Vec<WinChunkDesc>,
    pub cow_pages: Vec<WinCowPageDesc>,
}

fn put_chunk(w: &mut BinWriter, c: WinChunkDesc) {
    w.put_u32(c.chunk_idx);
    w.put_u64(c.gpa);
    w.put_u32(c.byte_len);
    w.put_raw(&c.sha256);
}

fn validate_chunk_desc(c: &WinChunkDesc) -> Result<u64, &'static str> {
    if c.byte_len == 0 || c.byte_len > WIN_CHUNK_MAX_BYTES || !c.byte_len.is_multiple_of(4096) {
        return Err("invalid Windows chunk byte_len (must be 4 KiB-aligned and <= 2 MiB)");
    }
    c.gpa
        .checked_add(u64::from(c.byte_len))
        .ok_or("Windows chunk GPA range overflow")
}

fn validate_chunk_table(chunks: &[WinChunkDesc]) -> Result<(), &'static str> {
    let mut prev_idx: Option<u32> = None;
    let mut idx_strictly_asc = true;
    let mut prev_end: Option<u64> = None;
    let mut spans_non_overlapping_asc = true;
    for c in chunks {
        let end = validate_chunk_desc(c)?;
        if let Some(pi) = prev_idx {
            if c.chunk_idx == pi {
                return Err("duplicate chunk_idx in Windows snapshot manifest");
            }
            if c.chunk_idx < pi {
                idx_strictly_asc = false;
            }
        }
        prev_idx = Some(c.chunk_idx);
        if let Some(pe) = prev_end
            && c.gpa < pe
        {
            spans_non_overlapping_asc = false;
        }
        prev_end = Some(end);
    }
    if !idx_strictly_asc {
        let mut idxs = Vec::with_capacity(chunks.len());
        for c in chunks {
            idxs.push(c.chunk_idx);
        }
        idxs.sort_unstable();
        if idxs.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err("duplicate chunk_idx in Windows snapshot manifest");
        }
    }
    if !spans_non_overlapping_asc {
        let mut spans = Vec::with_capacity(chunks.len());
        for c in chunks {
            spans.push((c.gpa, c.gpa + u64::from(c.byte_len)));
        }
        spans.sort_unstable_by_key(|&(start, _)| start);
        for pair in spans.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err("overlapping GPA range in Windows snapshot manifest");
            }
        }
    }
    Ok(())
}

fn validate_cow_table(pages: &[WinCowPageDesc]) -> Result<(), &'static str> {
    let mut prev: Option<(u32, u64)> = None;
    let mut strictly_asc = true;
    for p in pages {
        if p.nsid == 0 {
            return Err("invalid NVMe NSID 0 in CoW page");
        }
        let key = (p.nsid, p.page_idx);
        if let Some(pk) = prev {
            if key == pk {
                return Err("duplicate (nsid, page_idx) in Windows CoW layer");
            }
            if key < pk {
                strictly_asc = false;
            }
        }
        prev = Some(key);
    }
    if !strictly_asc {
        let mut keys = Vec::with_capacity(pages.len());
        for p in pages {
            keys.push((p.nsid, p.page_idx));
        }
        keys.sort_unstable();
        if keys.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err("duplicate (nsid, page_idx) in Windows CoW layer");
        }
    }
    Ok(())
}

fn take_chunk(r: &mut BinReader<'_>) -> Result<WinChunkDesc, &'static str> {
    let chunk = WinChunkDesc {
        chunk_idx: r.take_u32()?,
        gpa: r.take_u64()?,
        byte_len: r.take_u32()?,
        sha256: r.take_array::<32>()?,
    };
    let _ = validate_chunk_desc(&chunk)?;
    Ok(chunk)
}

pub(super) fn put_vcpu(w: &mut BinWriter, v: &WinVcpuState) {
    for reg in [
        v.rax, v.rbx, v.rcx, v.rdx, v.rsi, v.rdi, v.rbp, v.rsp, v.r8, v.r9, v.r10, v.r11, v.r12,
        v.r13, v.r14, v.r15,
    ] {
        w.put_u64(reg);
    }
    w.put_bytes(&v.vmcb_save);
    w.put_u64(v.xcr0);
    w.put_bytes(&v.xsave);
    w.put_u64(v.tsc_aux);
    w.put_u64(v.spec_ctrl);
    w.put_u64(v.apic_base_msr);
    for word in v.lapic_irr {
        w.put_u64(word);
    }
    w.put_bool(v.halted);
}

pub(super) fn put_lapic(w: &mut BinWriter, l: &VlapicState) {
    w.put_bool(l.x2apic);
    w.put_u32(l.tpr);
    w.put_u32(l.ldr);
    w.put_u32(l.dfr);
    w.put_u32(l.svr);
    w.put_u32(l.icr_lo);
    w.put_u32(l.icr_hi);
    for lvt in l.lvt {
        w.put_u32(lvt);
    }
    w.put_u32(l.timer_init);
    w.put_u32(l.timer_dcr);
    w.put_u64(l.timer_remaining_tsc);
    w.put_u64(l.timer_period_tsc);
    for word in l.isr {
        w.put_u64(word);
    }
}

/// Encodes a [`WinSnapshotManifest`] into `CRANWIN1` binary bytes.
pub fn encode_manifest(m: &WinSnapshotManifest) -> Result<Vec<u8>, WinSnapshotError> {
    if m.source.mem_mib == 0 || m.source.total_sectors == 0 {
        return Err(WinSnapshotError::Codec(
            "invalid zero mem_mib or total_sectors",
        ));
    }
    if m.ram_chunks.len() > MAX_WIN_RAM_CHUNKS {
        return Err(WinSnapshotError::Codec("too many Windows RAM chunks"));
    }
    if m.fb_chunks.len() > WIN_FB_CHUNK_COUNT {
        return Err(WinSnapshotError::Codec(
            "too many Windows framebuffer chunks",
        ));
    }
    if m.cow_pages.len() > MAX_WIN_COW_PAGES {
        return Err(WinSnapshotError::Codec("too many frozen Windows CoW pages"));
    }
    validate_chunk_table(&m.ram_chunks).map_err(WinSnapshotError::Codec)?;
    validate_chunk_table(&m.fb_chunks).map_err(WinSnapshotError::Codec)?;
    validate_cow_table(&m.cow_pages).map_err(WinSnapshotError::Codec)?;
    if m.fw_varstore.len() > MAX_WIN_FW_VARSTORE_BYTES {
        return Err(WinSnapshotError::Codec("OVMF varstore exceeds limit"));
    }
    if m.vcpu.vmcb_save.len() != WIN_VMCB_SAVE_BYTES {
        return Err(WinSnapshotError::Codec(
            "VMCB save area must be exactly 0xC00 bytes",
        ));
    }
    if m.vcpu.xsave.len() > MAX_WIN_XSAVE_BYTES {
        return Err(WinSnapshotError::Codec("XSAVE area exceeds limit"));
    }
    if m.source.disk_rev_tag.len() > MAX_REV_TAG_BYTES {
        return Err(WinSnapshotError::Codec("disk_rev_tag exceeds limit"));
    }

    let mut w = BinWriter::with_capacity(4096 + m.fw_varstore.len());
    w.put_raw(WIN_SNAPSHOT_MAGIC);
    w.put_u32(WIN_SNAPSHOT_VERSION);

    // Source fingerprint
    w.put_raw(&m.source.firmware_sha256);
    w.put_str(&m.source.disk_rev_tag);
    w.put_u64(m.source.total_sectors);
    w.put_u32(m.source.mem_mib);
    w.put_u32(m.source.guest_layout_version);
    w.put_u8(m.source.origin as u8);

    // Clock anchor
    w.put_u64(m.clock.guest_tsc);
    w.put_u64(m.clock.guest_elapsed_ns);
    w.put_u64(m.clock.tsc_hz);

    put_vcpu(&mut w, &m.vcpu);
    put_lapic(&mut w, &m.lapic);

    // Platform blobs
    w.put_u64(m.bochs_fb_gpa);
    w.put_bytes(&m.fw_varstore);
    for blob in [
        &m.pci_blob,
        &m.vbe_blob,
        &m.nvme_blob,
        &m.xhci_blob,
        &m.e1000_blob,
        &m.eth_bridge_blob,
        &m.ioapic_blob,
        &m.hpet_blob,
        &m.acpi_pm_blob,
        &m.cmos_blob,
        &m.hyperv_blob,
        &m.ps2_blob,
        &m.fw_cfg_blob,
        &m.legacy_misc_blob,
    ] {
        if blob.len() > MAX_DEVICE_BLOB_BYTES {
            return Err(WinSnapshotError::Codec("Windows device blob exceeds limit"));
        }
        w.put_bytes(blob);
    }

    // Chunk & CoW tables
    w.put_u32(m.ram_chunks.len() as u32);
    for &c in &m.ram_chunks {
        put_chunk(&mut w, c);
    }
    w.put_u32(m.fb_chunks.len() as u32);
    for &c in &m.fb_chunks {
        put_chunk(&mut w, c);
    }
    w.put_u32(m.cow_pages.len() as u32);
    for &p in &m.cow_pages {
        w.put_u32(p.nsid);
        w.put_u64(p.page_idx);
        w.put_raw(&p.sha256);
    }

    Ok(w.into_vec())
}

pub(super) fn take_vcpu(r: &mut BinReader<'_>) -> Result<WinVcpuState, &'static str> {
    let rax = r.take_u64()?;
    let rbx = r.take_u64()?;
    let rcx = r.take_u64()?;
    let rdx = r.take_u64()?;
    let rsi = r.take_u64()?;
    let rdi = r.take_u64()?;
    let rbp = r.take_u64()?;
    let rsp = r.take_u64()?;
    let r8 = r.take_u64()?;
    let r9 = r.take_u64()?;
    let r10 = r.take_u64()?;
    let r11 = r.take_u64()?;
    let r12 = r.take_u64()?;
    let r13 = r.take_u64()?;
    let r14 = r.take_u64()?;
    let r15 = r.take_u64()?;
    let vmcb_save = r.take_bytes(WIN_VMCB_SAVE_BYTES)?;
    if vmcb_save.len() != WIN_VMCB_SAVE_BYTES {
        return Err("VMCB save area must be exactly 0xC00 bytes");
    }
    Ok(WinVcpuState {
        rax,
        rbx,
        rcx,
        rdx,
        rsi,
        rdi,
        rbp,
        rsp,
        r8,
        r9,
        r10,
        r11,
        r12,
        r13,
        r14,
        r15,
        vmcb_save,
        xcr0: r.take_u64()?,
        xsave: r.take_bytes(MAX_WIN_XSAVE_BYTES)?,
        tsc_aux: r.take_u64()?,
        spec_ctrl: r.take_u64()?,
        apic_base_msr: r.take_u64()?,
        lapic_irr: [r.take_u64()?, r.take_u64()?, r.take_u64()?, r.take_u64()?],
        halted: r.take_bool()?,
    })
}

pub(super) fn take_lapic(r: &mut BinReader<'_>) -> Result<VlapicState, &'static str> {
    Ok(VlapicState {
        x2apic: r.take_bool()?,
        tpr: r.take_u32()?,
        ldr: r.take_u32()?,
        dfr: r.take_u32()?,
        svr: r.take_u32()?,
        icr_lo: r.take_u32()?,
        icr_hi: r.take_u32()?,
        lvt: [
            r.take_u32()?,
            r.take_u32()?,
            r.take_u32()?,
            r.take_u32()?,
            r.take_u32()?,
            r.take_u32()?,
        ],
        timer_init: r.take_u32()?,
        timer_dcr: r.take_u32()?,
        timer_remaining_tsc: r.take_u64()?,
        timer_period_tsc: r.take_u64()?,
        isr: [r.take_u64()?, r.take_u64()?, r.take_u64()?, r.take_u64()?],
    })
}

/// Decodes and validates a `CRANWIN1` binary manifest.
pub fn decode_manifest(bytes: &[u8]) -> Result<WinSnapshotManifest, WinSnapshotError> {
    let mut r = BinReader::new(bytes);
    let magic = r.take_array::<8>().map_err(WinSnapshotError::Codec)?;
    if &magic != WIN_SNAPSHOT_MAGIC {
        return Err(WinSnapshotError::Codec("invalid CRANWIN1 magic"));
    }
    let version = r.take_u32().map_err(WinSnapshotError::Codec)?;
    if version != WIN_SNAPSHOT_VERSION {
        return Err(WinSnapshotError::Codec("unsupported CRANWIN1 version"));
    }

    let source = WinSourceFingerprint {
        firmware_sha256: r.take_array::<32>().map_err(WinSnapshotError::Codec)?,
        disk_rev_tag: r
            .take_str(MAX_REV_TAG_BYTES)
            .map_err(WinSnapshotError::Codec)?,
        total_sectors: r.take_u64().map_err(WinSnapshotError::Codec)?,
        mem_mib: r.take_u32().map_err(WinSnapshotError::Codec)?,
        guest_layout_version: r.take_u32().map_err(WinSnapshotError::Codec)?,
        origin: TemplateOrigin::from_u8(r.take_u8().map_err(WinSnapshotError::Codec)?)
            .map_err(WinSnapshotError::Codec)?,
    };
    if source.mem_mib == 0 || source.total_sectors == 0 {
        return Err(WinSnapshotError::Codec(
            "invalid zero mem_mib or total_sectors",
        ));
    }

    let clock = WinClockAnchor {
        guest_tsc: r.take_u64().map_err(WinSnapshotError::Codec)?,
        guest_elapsed_ns: r.take_u64().map_err(WinSnapshotError::Codec)?,
        tsc_hz: r.take_u64().map_err(WinSnapshotError::Codec)?,
    };

    let vcpu = take_vcpu(&mut r).map_err(WinSnapshotError::Codec)?;
    let lapic = take_lapic(&mut r).map_err(WinSnapshotError::Codec)?;

    let bochs_fb_gpa = r.take_u64().map_err(WinSnapshotError::Codec)?;
    let fw_varstore = r
        .take_bytes(MAX_WIN_FW_VARSTORE_BYTES)
        .map_err(WinSnapshotError::Codec)?;
    let pci_blob = r
        .take_bytes(MAX_DEVICE_BLOB_BYTES)
        .map_err(WinSnapshotError::Codec)?;
    let vbe_blob = r
        .take_bytes(MAX_DEVICE_BLOB_BYTES)
        .map_err(WinSnapshotError::Codec)?;
    let nvme_blob = r
        .take_bytes(MAX_DEVICE_BLOB_BYTES)
        .map_err(WinSnapshotError::Codec)?;
    let xhci_blob = r
        .take_bytes(MAX_DEVICE_BLOB_BYTES)
        .map_err(WinSnapshotError::Codec)?;
    let e1000_blob = r
        .take_bytes(MAX_DEVICE_BLOB_BYTES)
        .map_err(WinSnapshotError::Codec)?;
    let eth_bridge_blob = r
        .take_bytes(MAX_DEVICE_BLOB_BYTES)
        .map_err(WinSnapshotError::Codec)?;
    let ioapic_blob = r
        .take_bytes(MAX_DEVICE_BLOB_BYTES)
        .map_err(WinSnapshotError::Codec)?;
    let hpet_blob = r
        .take_bytes(MAX_DEVICE_BLOB_BYTES)
        .map_err(WinSnapshotError::Codec)?;
    let acpi_pm_blob = r
        .take_bytes(MAX_DEVICE_BLOB_BYTES)
        .map_err(WinSnapshotError::Codec)?;
    let cmos_blob = r
        .take_bytes(MAX_DEVICE_BLOB_BYTES)
        .map_err(WinSnapshotError::Codec)?;
    let hyperv_blob = r
        .take_bytes(MAX_DEVICE_BLOB_BYTES)
        .map_err(WinSnapshotError::Codec)?;
    let ps2_blob = r
        .take_bytes(MAX_DEVICE_BLOB_BYTES)
        .map_err(WinSnapshotError::Codec)?;
    let fw_cfg_blob = r
        .take_bytes(MAX_DEVICE_BLOB_BYTES)
        .map_err(WinSnapshotError::Codec)?;
    let legacy_misc_blob = r
        .take_bytes(MAX_DEVICE_BLOB_BYTES)
        .map_err(WinSnapshotError::Codec)?;

    let ram_count = r.take_u32().map_err(WinSnapshotError::Codec)? as usize;
    if ram_count > MAX_WIN_RAM_CHUNKS {
        return Err(WinSnapshotError::Codec("RAM chunk count exceeds limit"));
    }
    let mut ram_chunks = Vec::with_capacity(ram_count);
    for _ in 0..ram_count {
        ram_chunks.push(take_chunk(&mut r).map_err(WinSnapshotError::Codec)?);
    }

    let fb_count = r.take_u32().map_err(WinSnapshotError::Codec)? as usize;
    if fb_count > WIN_FB_CHUNK_COUNT {
        return Err(WinSnapshotError::Codec("FB chunk count exceeds limit"));
    }
    let mut fb_chunks = Vec::with_capacity(fb_count);
    for _ in 0..fb_count {
        fb_chunks.push(take_chunk(&mut r).map_err(WinSnapshotError::Codec)?);
    }

    let cow_count = r.take_u32().map_err(WinSnapshotError::Codec)? as usize;
    if cow_count > MAX_WIN_COW_PAGES {
        return Err(WinSnapshotError::Codec("CoW page count exceeds limit"));
    }
    let mut cow_pages = Vec::with_capacity(cow_count);
    for _ in 0..cow_count {
        cow_pages.push(WinCowPageDesc {
            nsid: r.take_u32().map_err(WinSnapshotError::Codec)?,
            page_idx: r.take_u64().map_err(WinSnapshotError::Codec)?,
            sha256: r.take_array::<32>().map_err(WinSnapshotError::Codec)?,
        });
    }

    r.finish().map_err(WinSnapshotError::Codec)?;
    validate_chunk_table(&ram_chunks).map_err(WinSnapshotError::Codec)?;
    validate_chunk_table(&fb_chunks).map_err(WinSnapshotError::Codec)?;
    validate_cow_table(&cow_pages).map_err(WinSnapshotError::Codec)?;

    Ok(WinSnapshotManifest {
        source,
        clock,
        vcpu,
        lapic,
        bochs_fb_gpa,
        fw_varstore,
        pci_blob,
        vbe_blob,
        nvme_blob,
        xhci_blob,
        e1000_blob,
        eth_bridge_blob,
        ioapic_blob,
        hpet_blob,
        acpi_pm_blob,
        cmos_blob,
        hyperv_blob,
        ps2_blob,
        fw_cfg_blob,
        legacy_misc_blob,
        ram_chunks,
        fb_chunks,
        cow_pages,
    })
}
