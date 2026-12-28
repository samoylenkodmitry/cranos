#![forbid(unsafe_code)]

//! Portable, SHA-256-verified `CRANSNP1` hypervisor VM snapshot format for sub-100 ms
//! CoW-fork isolated VM restores over AMD SVM NPT + 2 MiB `FramePool` sparse frames.

use alloc::string::String;
use alloc::vec::Vec;
use sha2::{Digest, Sha256};

use crate::kept_memory::Rules;
use crate::program_note::{self, ProgramNote};
use crate::time_zone::Zone;
use crate::venus_bridge::CardToken;
use crate::zygote::{MAX_ZYGOTE_APPS_PER_GROUP, SavedApp, SavedGroup};

pub const SNAPSHOT_MAGIC: &[u8; 8] = b"CRANSNP1";
pub const SNAPSHOT_VERSION: u32 = 1;
pub const SNAPSHOT_VERSION_V2: u32 = 2;
pub const SNAPSHOT_VERSION_V3: u32 = 3;
pub const SNAPSHOT_VERSION_V4: u32 = 4;
/// The memory of a shared guest. Its programs are a part of the manifest.
pub const SNAPSHOT_VERSION_V5: u32 = 5;
pub const DISK_SNAPSHOT_MAGIC: &[u8; 8] = b"CRANDSK2";
/// The chunks are packed, see [`crate::packed_chunk`]. The hash of a chunk is the hash of its packed form.
pub const PACKED_SNAPSHOT_MAGIC: &[u8; 8] = b"CRANDSK3";
pub const SNAPSHOT_STORE_INDEX_MAGIC: &[u8; 8] = b"CRANIDX1";
pub const SNAPSHOT_STORE_INDEX_BYTES: usize = 4096;
pub const MAX_SNAPSHOT_STORE_SLOTS: usize = 32;
// An older CranOS knows only so many entries. It ignores the other ones and drops them with its next write.
const OLD_STORE_SLOTS: usize = 16;
const CLEAN_MAGIC: &[u8; 8] = b"CRANCLN1";
// Each program of the catalog has a name of its own and one with the other programs of its home.
const MAX_CLEAN_MARKS: usize = 2 * crate::linux_app::MAX_ENTRIES;
pub const SNAPSHOT_COOKIE_MAGIC: &[u8; 8] = b"CRNSCKY1";
pub const SNAPSHOT_COOKIE_VERSION: u32 = 1;
pub const SNAPSHOT_COOKIE_VERSION_V2: u32 = 2;
pub const SNAPSHOT_COOKIE_BYTES: usize = 1024;
pub const SNAPSHOT_COOKIE_BYTES_V2: usize = 2048;
pub const SNAPSHOT_COOKIE_SHORT_BYTES: usize = 64;
pub const SNAPSHOT_COOKIE_STR_BYTES: usize = 384;
pub const SNAPSHOT_COOKIE_MOUNTS_BYTES: usize = 512;
/// Offset of the time zone in the v2 layout. Old pages have zeros there.
pub const SNAPSHOT_COOKIE_ZONE: usize = 1600;
pub const HC_SNAPSHOT_READY: u64 = 0xC4A0_001B;
/// Hypercall invoked by a live app supervisor to poll whether the host requested a
/// clean suspend-to-snapshot (e.g. hibernate-on-close or periodic checkpoint).
/// Returns `0` (none), `1` (capture & continue), or `2` (capture & exit).
///
/// `rbx` is 0 for this question. The guest also reports here that it cannot save. `rbx` then has the
/// reason, 1 for a process that holds the graphics card, and `rcx` the first letters of its name. The answer
/// [`SNAPSHOT_GOES_ON`] tells the guest to go on without a copy. An older CranOS ignores the report and
/// answers with the order again.
pub const HC_SNAPSHOT_POLL: u64 = 0xC4A0_001F;
/// The answer to a guest that cannot save. Its programs run on, and the desktop asks them to close.
pub const SNAPSHOT_GOES_ON: u64 = 3;
/// The reason in `rbx` of [`HC_SNAPSHOT_POLL`] of a guest with a process that holds the graphics card. The
/// guest asks whether its card can stay as it is. The answer is [`SNAPSHOT_KEEPS_CARD`] or another number.
pub const SNAP_ASKS_FOR_CARD: u64 = 2;
/// CranOS keeps the card for the next start. The guest stops its programs and leaves the card alone.
pub const SNAPSHOT_KEEPS_CARD: u64 = 4;
/// The answer to [`HC_SNAPSHOT_READY`] with [`SNAP_FLAG_CARD`] while the card still works for the
/// guest. The guest asks again.
pub const SNAPSHOT_CARD_BUSY: u64 = 2;
/// Flag passed in `rcx` to `HC_SNAPSHOT_READY` asking the host to shut down the
/// template VM immediately after capturing the snapshot.
pub const SNAP_FLAG_EXIT_AFTER_CAPTURE: u64 = 1 << 0;
/// Flag passed in `rcx` to `HC_SNAPSHOT_READY` marking a live GUI/Venus app session
/// snapshot (so the host persists it to the extent-mapped snapshot store and skips saving
/// detached `virtio-gpu` state).
pub const SNAP_FLAG_LIVE_SESSION: u64 = 1 << 1;
/// Flag passed in `rcx` to `HC_SNAPSHOT_READY` marking a reusable app-agnostic empty container
/// base template (`base:{image}`) captured with `virtio-gpu` unbound and no app or home mounted.
pub const SNAP_FLAG_BASE_TEMPLATE: u64 = 1 << 2;
/// Flag passed in `rcx` to `HC_SNAPSHOT_READY` of a guest that did not give its graphics card back. CranOS
/// must answer [`SNAPSHOT_KEEPS_CARD`] before. The copy then needs the same card again.
pub const SNAP_FLAG_CARD: u64 = 1 << 3;
pub const MAX_SNAPSHOT_VCPUS: usize = 16;
pub const MAX_SNAPSHOT_CHUNKS: usize = 8192; // up to 16 GiB sparse RAM
pub const MAX_SNAPSHOT_VIRTIO_DEVS: usize = 16;
pub const MAX_XSAVE_BYTES: usize = 4096;
pub const DISK_SNAPSHOT_ALIGN: usize = 4096;

/// Computes the SHA-256 digest of a guest memory chunk for `CRANSNP1` integrity verification.
pub fn sha256_chunk(bytes: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(bytes);
    let digest = h.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// The check of one chunk in several parts. The parts come in their order.
pub struct ChunkCheck(Sha256);

impl Default for ChunkCheck {
    fn default() -> Self {
        Self::new()
    }
}

impl ChunkCheck {
    pub fn new() -> Self {
        Self(Sha256::new())
    }

    pub fn add(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    pub fn ends_with(self, hash: &[u8; 32]) -> bool {
        self.0.finalize().as_slice() == hash
    }
}

/// Architectural x86-64 segment descriptor captured from AMD SVM VMCB save area.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SegmentSnapshot {
    pub selector: u16,
    pub attrib: u16,
    pub limit: u32,
    pub base: u64,
}

/// Complete architectural state of one AMD SVM vCPU at a `CRANSNP1` checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VcpuSnapshot {
    pub vcpu_id: u8,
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
    pub rip: u64,
    pub rflags: u64,
    pub cr0: u64,
    pub cr2: u64,
    pub cr3: u64,
    pub cr4: u64,
    pub efer: u64,
    pub g_pat: u64,
    pub star: u64,
    pub lstar: u64,
    pub cstar: u64,
    pub sfmask: u64,
    pub kernel_gs_base: u64,
    pub dr6: u64,
    pub dr7: u64,
    pub es: SegmentSnapshot,
    pub cs: SegmentSnapshot,
    pub ss: SegmentSnapshot,
    pub ds: SegmentSnapshot,
    pub fs: SegmentSnapshot,
    pub gs: SegmentSnapshot,
    pub gdtr: SegmentSnapshot,
    pub idtr: SegmentSnapshot,
    pub ldtr: SegmentSnapshot,
    pub tr: SegmentSnapshot,
    pub xcr0: u64,
    pub xsave: Vec<u8>,
}

impl Default for VcpuSnapshot {
    fn default() -> Self {
        Self {
            vcpu_id: 0,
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
            rip: 0,
            rflags: 0x2,
            cr0: 0,
            cr2: 0,
            cr3: 0,
            cr4: 0,
            efer: 0,
            g_pat: 0,
            star: 0,
            lstar: 0,
            cstar: 0,
            sfmask: 0,
            kernel_gs_base: 0,
            dr6: 0,
            dr7: 0,
            es: SegmentSnapshot::default(),
            cs: SegmentSnapshot::default(),
            ss: SegmentSnapshot::default(),
            ds: SegmentSnapshot::default(),
            fs: SegmentSnapshot::default(),
            gs: SegmentSnapshot::default(),
            gdtr: SegmentSnapshot::default(),
            idtr: SegmentSnapshot::default(),
            ldtr: SegmentSnapshot::default(),
            tr: SegmentSnapshot::default(),
            xcr0: 1,
            xsave: Vec::new(),
        }
    }
}

/// Virtual platform device state captured alongside vCPU registers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceSnapshot {
    pub pic_master_imr: u8,
    pub pic_slave_imr: u8,
    pub pic_master_vec: u8,
    pub pic_slave_vec: u8,
    pub uart_ier: u8,
    pub uart_lcr: u8,
}

/// Emulated xAPIC / LAPIC register state for full 64-bit Linux snapshot restore.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LapicSnapshot {
    pub apic_base: u64,
    pub tpr: u32,
    pub ldr: u32,
    pub dfr: u32,
    pub svr: u32,
    pub icr_lo: u32,
    pub icr_hi: u32,
    pub lvt: [u32; 6],
    pub timer_init: u32,
    pub timer_dcr: u32,
}

impl Default for LapicSnapshot {
    fn default() -> Self {
        Self {
            apic_base: 0xFEE0_0900,
            tpr: 0,
            ldr: 0,
            dfr: 0xFFFF_FFFF,
            svr: 0x0000_01FF,
            icr_lo: 0,
            icr_hi: 0,
            lvt: [0x0001_0000; 6],
            timer_init: 0,
            timer_dcr: 0,
        }
    }
}

/// Split-virtqueue ring pointers and indices for one VirtIO 1.2 MMIO queue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VirtioQueueSnapshot {
    pub num: u16,
    pub ready: bool,
    pub desc: u64,
    pub driver: u64,
    pub device: u64,
    pub last_avail: u16,
    pub used_idx: u16,
}

/// Register and virtqueue state for one `virtio-mmio` v2 device at `base_gpa`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VirtioDevSnapshot {
    pub base_gpa: u64,
    pub device_id: u32,
    pub feat_lo: u32,
    pub queue_count: u8,
    pub dev_feat_sel: u32,
    pub drv_feat_sel: u32,
    pub drv_feat: [u32; 2],
    pub queue_sel: u32,
    pub status: u32,
    pub irq_status: u32,
    pub queues: [VirtioQueueSnapshot; 3],
}

/// Per-vCPU SMP execution and virtual LAPIC state for multi-vCPU (`v3`) snapshots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmpVcpuSnapshot {
    pub apic_base: u64,
    pub x2apic: bool,
    pub lapic: LapicSnapshot,
    pub timer_remaining_tsc: u64,
    pub timer_period_tsc: u64,
    pub isr: [u64; 4],
    pub irr: [u64; 4],
    pub initialized: bool,
    pub halted: bool,
    pub capturing: bool,
}

impl Default for SmpVcpuSnapshot {
    fn default() -> Self {
        Self {
            apic_base: 0xFEE0_0900,
            x2apic: false,
            lapic: LapicSnapshot::default(),
            timer_remaining_tsc: 0,
            timer_period_tsc: 0,
            isr: [0; 4],
            irr: [0; 4],
            initialized: false,
            halted: false,
            capturing: false,
        }
    }
}

/// Writes the cache slot name into caller-owned `out` after clearing it (0 allocations when capacity suffices).
pub fn cache_name_into(slot: &str, out: &mut String) {
    out.clear();
    if !slot.starts_with("base:") {
        out.push_str("app:");
    }
    out.push_str(slot);
}

/// Base slots already carry their prefix. Application slots use the container key.
pub fn cache_name(slot: &str) -> String {
    if slot.starts_with("base:") {
        String::from(slot)
    } else {
        let mut out = String::with_capacity(4 + slot.len());
        out.push_str("app:");
        out.push_str(slot);
        out
    }
}

/// The name of the prepared memory for the next Temporary start of a program. No home has this name.
pub fn temporary_slot(container_key: &str) -> String {
    app_slot(container_key, Some("temporary"))
}

/// The name of the saved memory of a program. A folder home is a part of the name, because two entries
/// can start the same program with different homes.
pub fn app_slot(container_key: &str, home: Option<&str>) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let Some(home) = home else {
        return String::from(container_key);
    };
    let mut h = Sha256::new();
    h.update((container_key.len() as u64).to_le_bytes());
    h.update(container_key);
    h.update(home);
    // The store takes names of 128 bytes.
    let prefix_len = container_key
        .chars()
        .filter(char::is_ascii)
        .take(100)
        .count();
    let mut slot = String::with_capacity(prefix_len + 1 + 16);
    for ch in container_key.chars().filter(char::is_ascii).take(100) {
        slot.push(ch);
    }
    slot.push('~');
    for &byte in &h.finalize()[..8] {
        slot.push(HEX[(byte >> 4) as usize] as char);
        slot.push(HEX[(byte & 0x0F) as usize] as char);
    }
    slot
}

/// Identity of an immutable guest image. Each ext4 build creates a new filesystem
/// UUID. Reading its superblock also detects changes to the filesystem metadata
/// without scanning the entire image on every launch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SnapshotImage {
    pub size: u64,
    pub superblock_sha256: [u8; 32],
}

impl SnapshotImage {
    pub fn has_identity(self) -> bool {
        self.size != 0 && self.superblock_sha256 != [0; 32]
    }

    /// A short name for this version of an image. It is never 0.
    pub fn version(self) -> u64 {
        let [a, b, c, d, e, f, g, h, ..] = self.superblock_sha256;
        (u64::from_le_bytes([a, b, c, d, e, f, g, h]) ^ self.size).max(1)
    }

    /// The disk is reopened after loading the boot assets. A normal app can
    /// still start without snapshot support. A template job exists only to capture.
    pub fn capture_after_open(
        self,
        current: Option<Self>,
        base_template: bool,
    ) -> Result<bool, &'static str> {
        if self.has_identity() && current == Some(self) {
            Ok(true)
        } else if base_template {
            Err("guest image changed before template capture")
        } else {
            Ok(false)
        }
    }

    pub fn from_ext4(size: u64, superblock: &[u8]) -> Option<Self> {
        if size < 2048
            || superblock.len() != 1024
            || superblock[0x38..0x3a] != 0xef53u16.to_le_bytes()
            || superblock[0x68..0x78] == [0; 16]
        {
            return None;
        }
        Some(Self {
            size,
            superblock_sha256: sha256_chunk(superblock),
        })
    }
}

/// Extended platform state required to resume a live 64-bit Linux kernel cleanly.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlatformSnapshot {
    pub pic_icw_step: u8,
    pub pic_has_icw4: bool,
    pub uart_mcr: u8,
    pub uart_scr: u8,
    pub pit_access: u8,
    pub pit_periodic: bool,
    pub pit_period: u64,
    pub capture_tsc: u64,
    pub lapic: LapicSnapshot,
    pub cookie_gpa: u64,
    pub cookie_gva: u64,
    pub virtio_devs: Vec<VirtioDevSnapshot>,
    pub smp_vcpus: Vec<SmpVcpuSnapshot>,
    pub app_key: String,
    pub image: SnapshotImage,
    pub home_write_seq: u64,
    /// The programs of a shared guest.
    pub group: Option<SavedGroup>,
}

/// Per-clone metadata injected by the hypervisor into the guest's `HC_SNAPSHOT_READY`
/// cookie page right before `VMRUN` so each restored clone receives fresh wall-clock time,
/// unique cryptographic entropy, and its own target URL / file path.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SnapshotCookie {
    pub flags: u32,
    pub restore_gen: u64,
    pub epoch_secs: u64,
    pub rng64: [u64; 4],
    /// Optional app program name injected on restore from a generic `base:{image}` warm template.
    pub launch_program: String,
    /// Optional home mode (`"dir"`, `"vol"`, or `""`) injected on restore from a base template.
    pub launch_home: String,
    /// Optional comma-separated launch flags (`"web,audio,venus,keep_alive"`) for base templates.
    pub launch_flags: String,
    pub open_url: String,
    pub open_file: String,
    /// Optional comma-separated host mount specs (`"alias:ro,other:rw"`) matching `CRANOS_MOUNTS` (v2).
    pub launch_mounts: String,
    /// Optional shared container group name matching `CRANOS_SHARE_GROUP` (v2).
    pub launch_share_group: String,
    /// Time zone of the desktop. A guest helper that does not know the field ignores it (v2).
    pub zone: Option<Zone>,
}

/// Reads the `CRNSCKY1` cookie protocol version from a 12-byte guest header slice.
pub fn cookie_version_from_header(header: &[u8]) -> Option<u32> {
    if header.len() < 12 || &header[0..8] != SNAPSHOT_COOKIE_MAGIC {
        return None;
    }
    Some(u32::from_le_bytes([
        header[8], header[9], header[10], header[11],
    ]))
}

/// Returns `true` when a captured `base:{image}` snapshot whose guest helper advertised
/// `guest_cookie_version` can safely carry `mounts`, `share_group`, and `open_file`.
///
/// Matches exact supported cookie protocol versions (`1` or `2`) and fails closed (returns
/// `false`) for unsupported versions (`0`, `>= 3`) or when mounts/share_group are requested on v1.
pub fn can_restore_base_cookie(
    guest_cookie_version: u32,
    mounts: &str,
    share_group: Option<&str>,
    open_file: &str,
) -> bool {
    let group = share_group.unwrap_or("");
    if open_file.len() >= SNAPSHOT_COOKIE_STR_BYTES || open_file.as_bytes().contains(&0) {
        return false;
    }
    if mounts.len() >= SNAPSHOT_COOKIE_MOUNTS_BYTES || mounts.as_bytes().contains(&0) {
        return false;
    }
    if group.len() >= SNAPSHOT_COOKIE_SHORT_BYTES || group.as_bytes().contains(&0) {
        return false;
    }
    let needs_v2 = !mounts.is_empty() || !group.is_empty();
    match guest_cookie_version {
        SNAPSHOT_COOKIE_VERSION_V2 => true,
        SNAPSHOT_COOKIE_VERSION => !needs_v2,
        _ => false,
    }
}

/// Returns `true` when a captured `app:` snapshot whose guest helper advertised
/// `guest_cookie_version` supports injecting a fresh restore cookie carrying `open_file`.
///
/// Fails closed for unsupported or uninitialized cookie versions (`0`, `>= 3`).
pub fn can_restore_app_cookie(guest_cookie_version: u32, open_file: &str) -> bool {
    if open_file.len() >= SNAPSHOT_COOKIE_STR_BYTES || open_file.as_bytes().contains(&0) {
        return false;
    }
    matches!(
        guest_cookie_version,
        SNAPSHOT_COOKIE_VERSION | SNAPSHOT_COOKIE_VERSION_V2
    )
}

fn write_cookie_str(dst: &mut [u8], value: &str, err: &'static str) -> Result<(), &'static str> {
    let bytes = value.as_bytes();
    if bytes.len() >= dst.len() || bytes.contains(&0) {
        return Err(err);
    }
    dst[..bytes.len()].copy_from_slice(bytes);
    Ok(())
}

impl SnapshotCookie {
    fn encode_v1_prefix(&self, version: u32, out: &mut [u8]) -> Result<(), &'static str> {
        out[0..8].copy_from_slice(SNAPSHOT_COOKIE_MAGIC);
        out[8..12].copy_from_slice(&version.to_le_bytes());
        out[12..16].copy_from_slice(&self.flags.to_le_bytes());
        out[16..24].copy_from_slice(&self.restore_gen.to_le_bytes());
        out[24..32].copy_from_slice(&self.epoch_secs.to_le_bytes());
        for (i, w) in self.rng64.iter().enumerate() {
            let off = 32 + i * 8;
            out[off..off + 8].copy_from_slice(&w.to_le_bytes());
        }
        write_cookie_str(
            &mut out[64..128],
            &self.launch_program,
            "snapshot cookie launch_program exceeds 63 bytes",
        )?;
        write_cookie_str(
            &mut out[128..192],
            &self.launch_home,
            "snapshot cookie launch_home exceeds 63 bytes",
        )?;
        write_cookie_str(
            &mut out[192..256],
            &self.launch_flags,
            "snapshot cookie launch_flags exceeds 63 bytes",
        )?;
        write_cookie_str(
            &mut out[256..256 + SNAPSHOT_COOKIE_STR_BYTES],
            &self.open_url,
            "snapshot cookie open_url exceeds 383 bytes",
        )?;
        write_cookie_str(
            &mut out[640..640 + SNAPSHOT_COOKIE_STR_BYTES],
            &self.open_file,
            "snapshot cookie open_file exceeds 383 bytes",
        )?;
        Ok(())
    }

    /// Serializes this cookie into the fixed 1024-byte v1 wire layout shared with `cranos_snap_wait.c`.
    /// Fails closed if v2-only fields (`launch_mounts`, `launch_share_group`) are populated.
    pub fn encode(&self) -> Result<[u8; SNAPSHOT_COOKIE_BYTES], &'static str> {
        if !self.launch_mounts.is_empty() || !self.launch_share_group.is_empty() {
            return Err("snapshot cookie v2 fields require cookie version 2");
        }
        let mut out = [0u8; SNAPSHOT_COOKIE_BYTES];
        self.encode_v1_prefix(SNAPSHOT_COOKIE_VERSION, &mut out)?;
        Ok(out)
    }

    /// Serializes this cookie into the extended 2048-byte v2 wire layout carrying `launch_mounts`
    /// and `launch_share_group` inside the guest's 4 KiB cookie page.
    pub fn encode_v2(&self) -> Result<[u8; SNAPSHOT_COOKIE_BYTES_V2], &'static str> {
        let mut out = [0u8; SNAPSHOT_COOKIE_BYTES_V2];
        self.encode_v1_prefix(SNAPSHOT_COOKIE_VERSION_V2, &mut out)?;
        write_cookie_str(
            &mut out[1024..1024 + SNAPSHOT_COOKIE_MOUNTS_BYTES],
            &self.launch_mounts,
            "snapshot cookie launch_mounts exceeds 511 bytes",
        )?;
        write_cookie_str(
            &mut out[1536..1536 + SNAPSHOT_COOKIE_SHORT_BYTES],
            &self.launch_share_group,
            "snapshot cookie launch_share_group exceeds 63 bytes",
        )?;
        if let Some(zone) = self.zone {
            let block = zone.guest_block();
            out[SNAPSHOT_COOKIE_ZONE..]
                .get_mut(..block.len())
                .ok_or("snapshot cookie zone is too long")?
                .copy_from_slice(&block);
        }
        Ok(out)
    }

    /// Encodes the cookie matching the exact `guest_version` (`1` or `2`) advertised in the
    /// captured snapshot page. Fails closed on unsupported versions (`0`, `>= 3`).
    pub fn encode_for_version(&self, guest_version: u32) -> Result<Vec<u8>, &'static str> {
        match guest_version {
            SNAPSHOT_COOKIE_VERSION_V2 => Ok(self.encode_v2()?.to_vec()),
            SNAPSHOT_COOKIE_VERSION => Ok(self.encode()?.to_vec()),
            _ => Err("unsupported snapshot cookie version"),
        }
    }

    /// Validates and decodes a v1 (1024-byte) or v2 (2048-byte) `CRNSCKY1` cookie buffer.
    pub fn decode(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() < SNAPSHOT_COOKIE_BYTES {
            return Err("snapshot cookie buffer too short");
        }
        let version = cookie_version_from_header(bytes).ok_or("bad snapshot cookie magic")?;
        if version != SNAPSHOT_COOKIE_VERSION && version != SNAPSHOT_COOKIE_VERSION_V2 {
            return Err("unsupported snapshot cookie version");
        }
        if version == SNAPSHOT_COOKIE_VERSION_V2 && bytes.len() < SNAPSHOT_COOKIE_BYTES_V2 {
            return Err("snapshot cookie v2 buffer too short");
        }
        let mut pos = 12usize;
        let flags = rd_u32(bytes, &mut pos)?;
        let restore_gen = rd_u64(bytes, &mut pos)?;
        let epoch_secs = rd_u64(bytes, &mut pos)?;
        let mut rng64 = [0u64; 4];
        for slot in &mut rng64 {
            *slot = rd_u64(bytes, &mut pos)?;
        }
        let launch_program = read_nul_utf8(&bytes[64..128])?;
        let launch_home = read_nul_utf8(&bytes[128..192])?;
        let launch_flags = read_nul_utf8(&bytes[192..256])?;
        let open_url = read_nul_utf8(&bytes[256..256 + SNAPSHOT_COOKIE_STR_BYTES])?;
        let open_file = read_nul_utf8(&bytes[640..640 + SNAPSHOT_COOKIE_STR_BYTES])?;
        let (launch_mounts, launch_share_group) = if version == SNAPSHOT_COOKIE_VERSION_V2 {
            (
                read_nul_utf8(&bytes[1024..1024 + SNAPSHOT_COOKIE_MOUNTS_BYTES])?,
                read_nul_utf8(&bytes[1536..1536 + SNAPSHOT_COOKIE_SHORT_BYTES])?,
            )
        } else {
            (String::new(), String::new())
        };
        let zone = bytes
            .get(SNAPSHOT_COOKIE_ZONE..)
            .filter(|_| version == SNAPSHOT_COOKIE_VERSION_V2);
        Ok(Self {
            zone: zone.and_then(Zone::from_guest_block),
            flags,
            restore_gen,
            epoch_secs,
            rng64,
            launch_program,
            launch_home,
            launch_flags,
            open_url,
            open_file,
            launch_mounts,
            launch_share_group,
        })
    }
}

fn read_nul_utf8(field: &[u8]) -> Result<String, &'static str> {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    core::str::from_utf8(&field[..end])
        .map(String::from)
        .map_err(|_| "non-utf8 snapshot cookie string")
}

/// Descriptor for one populated 2 MiB sparse RAM chunk in a `CRANSNP1` snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotChunkDesc {
    pub chunk_idx: u32,
    pub gpa: u64,
    pub byte_len: u32,
    pub sha256: [u8; 32],
}

/// Portable, integrity-checked `CRANSNP1` VM snapshot manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotManifest {
    pub name: String,
    pub mem_mib: u32,
    pub tsc_hz: u64,
    pub vcpus: Vec<VcpuSnapshot>,
    pub device: DeviceSnapshot,
    pub chunks: Vec<SnapshotChunkDesc>,
    pub platform: Option<PlatformSnapshot>,
}

impl SnapshotManifest {
    /// The card that this copy needs. `render_base` is the address of the virtual card.
    pub fn card(&self, render_base: u64) -> Option<CardToken> {
        let platform = self.platform.as_ref()?;
        let has_card = platform
            .virtio_devs
            .iter()
            .any(|device| device.base_gpa == render_base);
        has_card.then(|| CardToken {
            program: platform.app_key.clone(),
            copy: platform.capture_tsc,
        })
    }

    /// Apply the same checks to RAM, persistent slots and legacy per-program files.
    /// Old manifests lack an image fingerprint. They can decode but cannot resume
    /// an installed guest without proof that it still uses the captured image.
    /// `home` is `None` for a program without a home. 0 stands for a home without proof.
    /// 0 for `mem_mib` fits every size. A guest continues with the size in its manifest.
    pub fn matches_guest(
        &self,
        key: &str,
        image: SnapshotImage,
        home: Option<u64>,
        mem_mib: usize,
        vcpus: u8,
    ) -> bool {
        self.platform.as_ref().is_some_and(|p| {
            p.app_key == key
                && image.has_identity()
                && p.image == image
                && home != Some(0)
                && p.home_write_seq == home.unwrap_or(0)
                && kept_size_fits(self.mem_mib as usize, mem_mib)
                && self.vcpus.len() == vcpus as usize
        })
    }
}

/// The size that a start expects from kept memory. 0 stands for every size. The automatic size of a
/// guest follows the size of CranOS and the memory map of the computer, so each start can change it.
/// A clone of the common system has the automatic size, also when the person chose a size.
pub fn kept_size(configured_mib: usize, today_mib: usize, is_common: bool) -> usize {
    if configured_mib == 0 || is_common {
        0
    } else {
        today_mib
    }
}

fn kept_size_fits(kept_mib: usize, expected_mib: usize) -> bool {
    kept_mib == expected_mib
        || expected_mib == 0 && (64..=crate::guest_memory::MAX_GUEST_RAM_MIB).contains(&kept_mib)
}

fn rd_u16(b: &[u8], pos: &mut usize) -> Result<u16, &'static str> {
    if *pos + 2 > b.len() {
        return Err("truncated snapshot u16");
    }
    let v = u16::from_le_bytes([b[*pos], b[*pos + 1]]);
    *pos += 2;
    Ok(v)
}
fn rd_u32(b: &[u8], pos: &mut usize) -> Result<u32, &'static str> {
    if *pos + 4 > b.len() {
        return Err("truncated snapshot u32");
    }
    let v = u32::from_le_bytes([b[*pos], b[*pos + 1], b[*pos + 2], b[*pos + 3]]);
    *pos += 4;
    Ok(v)
}
fn rd_u64(b: &[u8], pos: &mut usize) -> Result<u64, &'static str> {
    if *pos + 8 > b.len() {
        return Err("truncated snapshot u64");
    }
    let mut arr = [0u8; 8];
    arr.copy_from_slice(&b[*pos..*pos + 8]);
    *pos += 8;
    Ok(u64::from_le_bytes(arr))
}
fn rd_seg(b: &[u8], pos: &mut usize) -> Result<SegmentSnapshot, &'static str> {
    Ok(SegmentSnapshot {
        selector: rd_u16(b, pos)?,
        attrib: rd_u16(b, pos)?,
        limit: rd_u32(b, pos)?,
        base: rd_u64(b, pos)?,
    })
}

const VCPU_FIXED_BYTES: usize = 1 + 32 * 8 + 10 * 16 + 2; // 419
const CHUNK_WIRE_BYTES: usize = 4 + 8 + 4 + 32; // 48
const VIRTIO_DEV_WIRE_BYTES: usize = 45 + 3 * 31; // 138
const SMP_VCPU_WIRE_BYTES: usize = 8 + 1 + 14 * 4 + 2 * 8 + 8 * 8; // 145
const PLATFORM_V2_FIXED_BYTES: usize = 104;

fn le_u16(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}
fn le_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}
fn le_u64(b: &[u8]) -> u64 {
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}
fn le_seg(b: &[u8]) -> SegmentSnapshot {
    SegmentSnapshot {
        selector: le_u16(&b[0..2]),
        attrib: le_u16(&b[2..4]),
        limit: le_u32(&b[4..8]),
        base: le_u64(&b[8..16]),
    }
}

fn manifest_body_len(m: &SnapshotManifest) -> Result<(u32, usize, bool), &'static str> {
    if m.name.is_empty() || m.name.len() > 64 {
        return Err("invalid snapshot name length");
    }
    if m.vcpus.is_empty() || m.vcpus.len() > MAX_SNAPSHOT_VCPUS {
        return Err("invalid snapshot vcpu count");
    }
    if m.chunks.len() > MAX_SNAPSHOT_CHUNKS {
        return Err("too many snapshot chunks");
    }
    if let Some(ref p) = m.platform
        && p.virtio_devs.len() > MAX_SNAPSHOT_VIRTIO_DEVS
    {
        return Err("too many snapshot virtio devices");
    }
    let has_image_id = m.platform.as_ref().is_some_and(|p| p.image.has_identity());
    let has_smp_state = m.platform.as_ref().is_some_and(|p| {
        !p.smp_vcpus.is_empty()
            || !p.app_key.is_empty()
            || p.image.size != 0
            || p.home_write_seq != 0
    });
    let group = m.platform.as_ref().and_then(|p| p.group.as_ref());
    if group.is_some() && !has_image_id {
        return Err("the copy of a shared guest needs its image");
    }
    let version = if group.is_some() {
        SNAPSHOT_VERSION_V5
    } else if has_image_id {
        SNAPSHOT_VERSION_V4
    } else if has_smp_state {
        SNAPSHOT_VERSION_V3
    } else if m.platform.is_some() {
        SNAPSHOT_VERSION_V2
    } else {
        SNAPSHOT_VERSION
    };

    let mut body_len = 8 + 4 + 4 + 8 + 2 + m.name.len() + 6 + 2;
    for vc in &m.vcpus {
        if vc.xsave.len() > MAX_XSAVE_BYTES {
            return Err("snapshot xsave payload too large");
        }
        body_len += VCPU_FIXED_BYTES + vc.xsave.len();
    }
    body_len += 4 + m.chunks.len() * CHUNK_WIRE_BYTES;
    if let Some(ref p) = m.platform {
        body_len += PLATFORM_V2_FIXED_BYTES + p.virtio_devs.len() * VIRTIO_DEV_WIRE_BYTES;
        if version >= SNAPSHOT_VERSION_V3 {
            if p.smp_vcpus.len() > MAX_SNAPSHOT_VCPUS {
                return Err("too many smp vcpu snapshots");
            }
            if p.app_key.len() > 128 {
                return Err("snapshot app_key too long");
            }
            body_len += 2
                + p.app_key.len()
                + 8
                + if has_image_id { 32 } else { 0 }
                + 8
                + 2
                + p.smp_vcpus.len() * SMP_VCPU_WIRE_BYTES;
        }
    }
    if let Some(group) = group {
        if group.apps.len() > MAX_ZYGOTE_APPS_PER_GROUP {
            return Err("too many programs in the copy of a shared guest");
        }
        body_len += 4 + 4 + 1;
        for app in &group.apps {
            let plen =
                u8::try_from(app.program.len()).map_err(|_| "the name of a program is too long")?;
            let llen =
                u8::try_from(app.label.len()).map_err(|_| "the name of a program is too long")?;
            body_len += 4 + 4 + 1 + usize::from(plen) + 1 + usize::from(llen);
        }
    }
    Ok((version, body_len, has_image_id))
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_seg(out: &mut Vec<u8>, s: SegmentSnapshot) {
    push_u16(out, s.selector);
    push_u16(out, s.attrib);
    push_u32(out, s.limit);
    push_u64(out, s.base);
}

fn append_manifest_with_hash(
    m: &SnapshotManifest,
    version: u32,
    has_image_id: bool,
    body_len: usize,
    out: &mut Vec<u8>,
) {
    let start = out.len();
    out.extend_from_slice(SNAPSHOT_MAGIC);
    push_u32(out, version);
    push_u32(out, m.mem_mib);
    push_u64(out, m.tsc_hz);
    push_u16(out, m.name.len() as u16);
    out.extend_from_slice(m.name.as_bytes());
    out.push(m.device.pic_master_imr);
    out.push(m.device.pic_slave_imr);
    out.push(m.device.pic_master_vec);
    out.push(m.device.pic_slave_vec);
    out.push(m.device.uart_ier);
    out.push(m.device.uart_lcr);
    push_u16(out, m.vcpus.len() as u16);
    for vc in &m.vcpus {
        out.push(vc.vcpu_id);
        for reg in [
            vc.rax,
            vc.rbx,
            vc.rcx,
            vc.rdx,
            vc.rsi,
            vc.rdi,
            vc.rbp,
            vc.rsp,
            vc.r8,
            vc.r9,
            vc.r10,
            vc.r11,
            vc.r12,
            vc.r13,
            vc.r14,
            vc.r15,
            vc.rip,
            vc.rflags,
            vc.cr0,
            vc.cr2,
            vc.cr3,
            vc.cr4,
            vc.efer,
            vc.g_pat,
            vc.star,
            vc.lstar,
            vc.cstar,
            vc.sfmask,
            vc.kernel_gs_base,
            vc.dr6,
            vc.dr7,
            vc.xcr0,
        ] {
            push_u64(out, reg);
        }
        for seg in [
            vc.es, vc.cs, vc.ss, vc.ds, vc.fs, vc.gs, vc.gdtr, vc.idtr, vc.ldtr, vc.tr,
        ] {
            push_seg(out, seg);
        }
        push_u16(out, vc.xsave.len() as u16);
        out.extend_from_slice(&vc.xsave);
    }
    push_u32(out, m.chunks.len() as u32);
    for c in &m.chunks {
        push_u32(out, c.chunk_idx);
        push_u64(out, c.gpa);
        push_u32(out, c.byte_len);
        out.extend_from_slice(&c.sha256);
    }
    if let Some(ref p) = m.platform {
        out.push(p.pic_icw_step);
        out.push(u8::from(p.pic_has_icw4));
        out.push(p.uart_mcr);
        out.push(p.uart_scr);
        out.push(p.pit_access);
        out.push(u8::from(p.pit_periodic));
        push_u64(out, p.pit_period);
        push_u64(out, p.capture_tsc);
        push_u64(out, p.lapic.apic_base);
        push_u32(out, p.lapic.tpr);
        push_u32(out, p.lapic.ldr);
        push_u32(out, p.lapic.dfr);
        push_u32(out, p.lapic.svr);
        push_u32(out, p.lapic.icr_lo);
        push_u32(out, p.lapic.icr_hi);
        for v in p.lapic.lvt {
            push_u32(out, v);
        }
        push_u32(out, p.lapic.timer_init);
        push_u32(out, p.lapic.timer_dcr);
        push_u64(out, p.cookie_gpa);
        push_u64(out, p.cookie_gva);
        push_u16(out, p.virtio_devs.len() as u16);
        for d in &p.virtio_devs {
            push_u64(out, d.base_gpa);
            push_u32(out, d.device_id);
            push_u32(out, d.feat_lo);
            out.push(d.queue_count);
            push_u32(out, d.dev_feat_sel);
            push_u32(out, d.drv_feat_sel);
            push_u32(out, d.drv_feat[0]);
            push_u32(out, d.drv_feat[1]);
            push_u32(out, d.queue_sel);
            push_u32(out, d.status);
            push_u32(out, d.irq_status);
            for q in d.queues {
                push_u16(out, q.num);
                out.push(u8::from(q.ready));
                push_u64(out, q.desc);
                push_u64(out, q.driver);
                push_u64(out, q.device);
                push_u16(out, q.last_avail);
                push_u16(out, q.used_idx);
            }
        }
        if version >= SNAPSHOT_VERSION_V3 {
            push_u16(out, p.app_key.len() as u16);
            out.extend_from_slice(p.app_key.as_bytes());
            push_u64(out, p.image.size);
            if has_image_id {
                out.extend_from_slice(&p.image.superblock_sha256);
            }
            push_u64(out, p.home_write_seq);
            push_u16(out, p.smp_vcpus.len() as u16);
            for sv in &p.smp_vcpus {
                push_u64(out, sv.apic_base);
                let flags = u8::from(sv.x2apic)
                    | (u8::from(sv.initialized) << 1)
                    | (u8::from(sv.halted) << 2)
                    | (u8::from(sv.capturing) << 3);
                out.push(flags);
                push_u32(out, sv.lapic.tpr);
                push_u32(out, sv.lapic.ldr);
                push_u32(out, sv.lapic.dfr);
                push_u32(out, sv.lapic.svr);
                push_u32(out, sv.lapic.icr_lo);
                push_u32(out, sv.lapic.icr_hi);
                for v in sv.lapic.lvt {
                    push_u32(out, v);
                }
                push_u32(out, sv.lapic.timer_init);
                push_u32(out, sv.lapic.timer_dcr);
                push_u64(out, sv.timer_remaining_tsc);
                push_u64(out, sv.timer_period_tsc);
                for w in sv.isr {
                    push_u64(out, w);
                }
                for w in sv.irr {
                    push_u64(out, w);
                }
            }
        }
        if let Some(ref group) = p.group {
            push_group(out, group);
        }
    }
    debug_assert_eq!(out.len() - start, body_len);
    let digest = Sha256::digest(&out[start..start + body_len]);
    out.extend_from_slice(&digest);
}

/// Validates and serializes a [`SnapshotManifest`] into `out`, reusing `out`'s existing heap
/// capacity with zero intermediate allocations.
pub fn encode_manifest_into(m: &SnapshotManifest, out: &mut Vec<u8>) -> Result<(), &'static str> {
    let (version, body_len, has_image_id) = manifest_body_len(m)?;
    out.clear();
    out.reserve(body_len + 32);
    append_manifest_with_hash(m, version, has_image_id, body_len, out);
    Ok(())
}

/// Validates and serializes a [`SnapshotManifest`] into `CRANSNP1` wire format (v1 when
/// `platform` is `None`, v2+ when `platform` is `Some`) with a trailing SHA-256 digest.
pub fn encode_manifest(m: &SnapshotManifest) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::new();
    encode_manifest_into(m, &mut out)?;
    Ok(out)
}

fn push_group(out: &mut Vec<u8>, group: &SavedGroup) {
    push_u32(out, group.capabilities);
    push_u32(out, group.next_app_id);
    out.push(group.apps.len() as u8);
    for app in &group.apps {
        push_u32(out, app.app_id);
        push_u32(out, app.guest_pid);
        for text in [&app.program, &app.label] {
            out.push(text.len() as u8);
            out.extend_from_slice(text.as_bytes());
        }
    }
}

fn read_group(body: &[u8], pos: &mut usize) -> Result<SavedGroup, &'static str> {
    const SHORT: &str = "truncated programs of a shared guest";
    fn take<'a>(body: &'a [u8], pos: &mut usize, len: usize) -> Result<&'a [u8], &'static str> {
        let bytes = body.get(*pos..*pos + len).ok_or(SHORT)?;
        *pos += len;
        Ok(bytes)
    }
    let mut group = SavedGroup {
        capabilities: rd_u32(body, pos)?,
        next_app_id: rd_u32(body, pos)?,
        ..SavedGroup::default()
    };
    let count = take(body, pos, 1)?[0] as usize;
    if count > MAX_ZYGOTE_APPS_PER_GROUP {
        return Err("too many programs in the copy of a shared guest");
    }
    group.apps.reserve_exact(count);
    for _ in 0..count {
        let (app_id, guest_pid) = (rd_u32(body, pos)?, rd_u32(body, pos)?);
        let mut text = || {
            let len = take(body, pos, 1)?[0] as usize;
            let text =
                core::str::from_utf8(take(body, pos, len)?).map_err(|_| "a name is no text")?;
            Ok::<_, &'static str>(String::from(text))
        };
        group.apps.push(SavedApp {
            app_id,
            guest_pid,
            program: text()?,
            label: text()?,
        });
    }
    Ok(group)
}

fn decode_vcpu(body: &[u8], pos: &mut usize) -> Result<VcpuSnapshot, &'static str> {
    if let Some(rec) = body.get(*pos..*pos + VCPU_FIXED_BYTES) {
        *pos += VCPU_FIXED_BYTES;
        let xlen = le_u16(&rec[417..419]) as usize;
        if xlen > MAX_XSAVE_BYTES || *pos + xlen > body.len() {
            return Err("invalid snapshot xsave length");
        }
        let xsave = body[*pos..*pos + xlen].to_vec();
        *pos += xlen;
        return Ok(VcpuSnapshot {
            vcpu_id: rec[0],
            rax: le_u64(&rec[1..9]),
            rbx: le_u64(&rec[9..17]),
            rcx: le_u64(&rec[17..25]),
            rdx: le_u64(&rec[25..33]),
            rsi: le_u64(&rec[33..41]),
            rdi: le_u64(&rec[41..49]),
            rbp: le_u64(&rec[49..57]),
            rsp: le_u64(&rec[57..65]),
            r8: le_u64(&rec[65..73]),
            r9: le_u64(&rec[73..81]),
            r10: le_u64(&rec[81..89]),
            r11: le_u64(&rec[89..97]),
            r12: le_u64(&rec[97..105]),
            r13: le_u64(&rec[105..113]),
            r14: le_u64(&rec[113..121]),
            r15: le_u64(&rec[121..129]),
            rip: le_u64(&rec[129..137]),
            rflags: le_u64(&rec[137..145]),
            cr0: le_u64(&rec[145..153]),
            cr2: le_u64(&rec[153..161]),
            cr3: le_u64(&rec[161..169]),
            cr4: le_u64(&rec[169..177]),
            efer: le_u64(&rec[177..185]),
            g_pat: le_u64(&rec[185..193]),
            star: le_u64(&rec[193..201]),
            lstar: le_u64(&rec[201..209]),
            cstar: le_u64(&rec[209..217]),
            sfmask: le_u64(&rec[217..225]),
            kernel_gs_base: le_u64(&rec[225..233]),
            dr6: le_u64(&rec[233..241]),
            dr7: le_u64(&rec[241..249]),
            xcr0: le_u64(&rec[249..257]),
            es: le_seg(&rec[257..273]),
            cs: le_seg(&rec[273..289]),
            ss: le_seg(&rec[289..305]),
            ds: le_seg(&rec[305..321]),
            fs: le_seg(&rec[321..337]),
            gs: le_seg(&rec[337..353]),
            gdtr: le_seg(&rec[353..369]),
            idtr: le_seg(&rec[369..385]),
            ldtr: le_seg(&rec[385..401]),
            tr: le_seg(&rec[401..417]),
            xsave,
        });
    }
    if *pos >= body.len() {
        return Err("truncated vcpu snapshot");
    }
    *pos += 1;
    for _ in 0..32 {
        let _ = rd_u64(body, pos)?;
    }
    for _ in 0..10 {
        let _ = rd_seg(body, pos)?;
    }
    let _ = rd_u16(body, pos)?;
    unreachable!("*pos + VCPU_FIXED_BYTES would have succeeded above")
}

/// Verifies the `CRANSNP1` magic, version (`1` or `2`), and trailing SHA-256 checksum,
/// returning the decoded manifest.
pub fn decode_manifest(bytes: &[u8]) -> Result<SnapshotManifest, &'static str> {
    if bytes.len() < 8 + 4 + 32 {
        return Err("snapshot manifest too short");
    }
    let (body, stored_hash) = bytes.split_at(bytes.len() - 32);
    let computed = Sha256::digest(body);
    if computed.as_slice() != stored_hash {
        return Err("snapshot manifest SHA-256 mismatch");
    }
    if &body[0..8] != SNAPSHOT_MAGIC {
        return Err("bad snapshot magic");
    }
    let mut pos = 8usize;
    let ver = rd_u32(body, &mut pos)?;
    if !(SNAPSHOT_VERSION..=SNAPSHOT_VERSION_V5).contains(&ver) {
        return Err("unsupported snapshot version");
    }
    let mem_mib = rd_u32(body, &mut pos)?;
    let tsc_hz = rd_u64(body, &mut pos)?;
    let nlen = rd_u16(body, &mut pos)? as usize;
    if nlen == 0 || nlen > 64 || pos + nlen + 6 > body.len() {
        return Err("invalid snapshot name");
    }
    let name = String::from(
        core::str::from_utf8(&body[pos..pos + nlen]).map_err(|_| "non-utf8 snapshot name")?,
    );
    pos += nlen;
    let device = DeviceSnapshot {
        pic_master_imr: body[pos],
        pic_slave_imr: body[pos + 1],
        pic_master_vec: body[pos + 2],
        pic_slave_vec: body[pos + 3],
        uart_ier: body[pos + 4],
        uart_lcr: body[pos + 5],
    };
    pos += 6;
    let vc_count = rd_u16(body, &mut pos)? as usize;
    if vc_count == 0 || vc_count > MAX_SNAPSHOT_VCPUS {
        return Err("invalid snapshot vcpu count");
    }
    let mut vcpus = Vec::with_capacity(vc_count);
    for _ in 0..vc_count {
        vcpus.push(decode_vcpu(body, &mut pos)?);
    }
    let chunk_count = rd_u32(body, &mut pos)? as usize;
    if chunk_count > MAX_SNAPSHOT_CHUNKS {
        return Err("too many snapshot chunks");
    }
    let chunks = if let Some(chunk_bytes) = chunk_count
        .checked_mul(CHUNK_WIRE_BYTES)
        .and_then(|n| body.get(pos..pos + n))
    {
        pos += chunk_bytes.len();
        let mut out = Vec::with_capacity(chunk_count);
        for rec in chunk_bytes.as_chunks::<CHUNK_WIRE_BYTES>().0 {
            let mut sha256 = [0u8; 32];
            sha256.copy_from_slice(&rec[16..48]);
            out.push(SnapshotChunkDesc {
                chunk_idx: le_u32(&rec[0..4]),
                gpa: le_u64(&rec[4..12]),
                byte_len: le_u32(&rec[12..16]),
                sha256,
            });
        }
        out
    } else {
        for _ in 0..chunk_count {
            let _ = rd_u32(body, &mut pos)?;
            let _ = rd_u64(body, &mut pos)?;
            let _ = rd_u32(body, &mut pos)?;
            if pos + 32 > body.len() {
                return Err("truncated snapshot chunk sha256");
            }
            pos += 32;
        }
        unreachable!("chunk_count * CHUNK_WIRE_BYTES would have succeeded above");
    };
    let platform = if ver >= SNAPSHOT_VERSION_V2 {
        let Some(plat) = body.get(pos..pos + PLATFORM_V2_FIXED_BYTES) else {
            return Err("truncated v2 platform header");
        };
        pos += PLATFORM_V2_FIXED_BYTES;
        let pic_icw_step = plat[0];
        let pic_has_icw4 = plat[1] != 0;
        let uart_mcr = plat[2];
        let uart_scr = plat[3];
        let pit_access = plat[4];
        let pit_periodic = plat[5] != 0;
        let pit_period = le_u64(&plat[6..14]);
        let capture_tsc = le_u64(&plat[14..22]);
        let apic_base = le_u64(&plat[22..30]);
        let tpr = le_u32(&plat[30..34]);
        let ldr = le_u32(&plat[34..38]);
        let dfr = le_u32(&plat[38..42]);
        let svr = le_u32(&plat[42..46]);
        let icr_lo = le_u32(&plat[46..50]);
        let icr_hi = le_u32(&plat[50..54]);
        let lvt = [
            le_u32(&plat[54..58]),
            le_u32(&plat[58..62]),
            le_u32(&plat[62..66]),
            le_u32(&plat[66..70]),
            le_u32(&plat[70..74]),
            le_u32(&plat[74..78]),
        ];
        let timer_init = le_u32(&plat[78..82]);
        let timer_dcr = le_u32(&plat[82..86]);
        let cookie_gpa = le_u64(&plat[86..94]);
        let cookie_gva = le_u64(&plat[94..102]);
        let vdev_count = le_u16(&plat[102..104]) as usize;
        if vdev_count > MAX_SNAPSHOT_VIRTIO_DEVS {
            return Err("too many snapshot virtio devices");
        }
        let mut virtio_devs = Vec::with_capacity(vdev_count);
        if let Some(vdev_bytes) = vdev_count
            .checked_mul(VIRTIO_DEV_WIRE_BYTES)
            .and_then(|n| body.get(pos..pos + n))
        {
            pos += vdev_bytes.len();
            for rec in vdev_bytes.as_chunks::<VIRTIO_DEV_WIRE_BYTES>().0 {
                let mut queues = [VirtioQueueSnapshot::default(); 3];
                for (qi, qrec) in rec[45..138].as_chunks::<31>().0.iter().enumerate() {
                    queues[qi] = VirtioQueueSnapshot {
                        num: le_u16(&qrec[0..2]),
                        ready: qrec[2] != 0,
                        desc: le_u64(&qrec[3..11]),
                        driver: le_u64(&qrec[11..19]),
                        device: le_u64(&qrec[19..27]),
                        last_avail: le_u16(&qrec[27..29]),
                        used_idx: le_u16(&qrec[29..31]),
                    };
                }
                virtio_devs.push(VirtioDevSnapshot {
                    base_gpa: le_u64(&rec[0..8]),
                    device_id: le_u32(&rec[8..12]),
                    feat_lo: le_u32(&rec[12..16]),
                    queue_count: rec[16],
                    dev_feat_sel: le_u32(&rec[17..21]),
                    drv_feat_sel: le_u32(&rec[21..25]),
                    drv_feat: [le_u32(&rec[25..29]), le_u32(&rec[29..33])],
                    queue_sel: le_u32(&rec[33..37]),
                    status: le_u32(&rec[37..41]),
                    irq_status: le_u32(&rec[41..45]),
                    queues,
                });
            }
        } else {
            for _ in 0..vdev_count {
                let _ = rd_u64(body, &mut pos)?;
                let _ = rd_u32(body, &mut pos)?;
                let _ = rd_u32(body, &mut pos)?;
                if pos >= body.len() {
                    return Err("truncated virtio device snapshot");
                }
                pos += 1;
                for _ in 0..7 {
                    let _ = rd_u32(body, &mut pos)?;
                }
                for _ in 0..3 {
                    let _ = rd_u16(body, &mut pos)?;
                    if pos >= body.len() {
                        return Err("truncated virtio queue snapshot");
                    }
                    pos += 1;
                    let _ = rd_u64(body, &mut pos)?;
                    let _ = rd_u64(body, &mut pos)?;
                    let _ = rd_u64(body, &mut pos)?;
                    let _ = rd_u16(body, &mut pos)?;
                    let _ = rd_u16(body, &mut pos)?;
                }
            }
            unreachable!("vdev_count * VIRTIO_DEV_WIRE_BYTES would have succeeded above");
        }
        let (app_key, image, home_write_seq, smp_vcpus) = if ver >= SNAPSHOT_VERSION_V3 {
            let klen = rd_u16(body, &mut pos)? as usize;
            if klen > 128 || pos + klen > body.len() {
                return Err("invalid snapshot app_key");
            }
            let app_key = String::from(
                core::str::from_utf8(&body[pos..pos + klen])
                    .map_err(|_| "non-utf8 snapshot app_key")?,
            );
            pos += klen;
            let mut image = SnapshotImage {
                size: rd_u64(body, &mut pos)?,
                ..SnapshotImage::default()
            };
            if ver >= SNAPSHOT_VERSION_V4 {
                let digest = body
                    .get(pos..pos + 32)
                    .ok_or("truncated snapshot image ID")?;
                image.superblock_sha256.copy_from_slice(digest);
                pos += 32;
            }
            let home_write_seq = rd_u64(body, &mut pos)?;
            let sv_count = rd_u16(body, &mut pos)? as usize;
            if sv_count > MAX_SNAPSHOT_VCPUS {
                return Err("too many smp vcpu snapshots");
            }
            let mut smp_vcpus = Vec::with_capacity(sv_count);
            if let Some(sv_bytes) = sv_count
                .checked_mul(SMP_VCPU_WIRE_BYTES)
                .and_then(|n| body.get(pos..pos + n))
            {
                pos += sv_bytes.len();
                for rec in sv_bytes.as_chunks::<SMP_VCPU_WIRE_BYTES>().0 {
                    let sv_apic_base = le_u64(&rec[0..8]);
                    let flags = rec[8];
                    smp_vcpus.push(SmpVcpuSnapshot {
                        apic_base: sv_apic_base,
                        x2apic: (flags & 1) != 0,
                        lapic: LapicSnapshot {
                            apic_base: sv_apic_base,
                            tpr: le_u32(&rec[9..13]),
                            ldr: le_u32(&rec[13..17]),
                            dfr: le_u32(&rec[17..21]),
                            svr: le_u32(&rec[21..25]),
                            icr_lo: le_u32(&rec[25..29]),
                            icr_hi: le_u32(&rec[29..33]),
                            lvt: [
                                le_u32(&rec[33..37]),
                                le_u32(&rec[37..41]),
                                le_u32(&rec[41..45]),
                                le_u32(&rec[45..49]),
                                le_u32(&rec[49..53]),
                                le_u32(&rec[53..57]),
                            ],
                            timer_init: le_u32(&rec[57..61]),
                            timer_dcr: le_u32(&rec[61..65]),
                        },
                        timer_remaining_tsc: le_u64(&rec[65..73]),
                        timer_period_tsc: le_u64(&rec[73..81]),
                        isr: [
                            le_u64(&rec[81..89]),
                            le_u64(&rec[89..97]),
                            le_u64(&rec[97..105]),
                            le_u64(&rec[105..113]),
                        ],
                        irr: [
                            le_u64(&rec[113..121]),
                            le_u64(&rec[121..129]),
                            le_u64(&rec[129..137]),
                            le_u64(&rec[137..145]),
                        ],
                        initialized: (flags & (1 << 1)) != 0,
                        halted: (flags & (1 << 2)) != 0,
                        capturing: (flags & (1 << 3)) != 0,
                    });
                }
            } else {
                for _ in 0..sv_count {
                    let _ = rd_u64(body, &mut pos)?;
                    if pos >= body.len() {
                        return Err("truncated smp vcpu flags");
                    }
                    pos += 1;
                    for _ in 0..14 {
                        let _ = rd_u32(body, &mut pos)?;
                    }
                    for _ in 0..10 {
                        let _ = rd_u64(body, &mut pos)?;
                    }
                }
                unreachable!("sv_count * SMP_VCPU_WIRE_BYTES would have succeeded above");
            }
            (app_key, image, home_write_seq, smp_vcpus)
        } else {
            (String::new(), SnapshotImage::default(), 0, Vec::new())
        };
        let group = if ver >= SNAPSHOT_VERSION_V5 {
            Some(read_group(body, &mut pos)?)
        } else {
            None
        };
        Some(PlatformSnapshot {
            pic_icw_step,
            pic_has_icw4,
            uart_mcr,
            uart_scr,
            pit_access,
            pit_periodic,
            pit_period,
            capture_tsc,
            lapic: LapicSnapshot {
                apic_base,
                tpr,
                ldr,
                dfr,
                svr,
                icr_lo,
                icr_hi,
                lvt,
                timer_init,
                timer_dcr,
            },
            cookie_gpa,
            cookie_gva,
            virtio_devs,
            smp_vcpus,
            app_key,
            image,
            home_write_seq,
            group,
        })
    } else {
        None
    };
    if pos != body.len() {
        return Err("trailing bytes in snapshot manifest");
    }
    Ok(SnapshotManifest {
        name,
        mem_mib,
        tsc_hz,
        vcpus,
        device,
        chunks,
        platform,
    })
}

/// Decoded header of a `CRANDSK2` or `CRANDSK3` persistent NVMe/disk VM snapshot container.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskSnapshotHeader {
    pub header_bytes: usize,
    pub manifest: SnapshotManifest,
    pub chunk_offsets: Vec<u64>,
    /// The length of each chunk on the disk.
    pub stored: Vec<u32>,
}

/// Encodes the 4 KiB-aligned `CRANDSK2` disk snapshot header directly into reusable `out` and
/// `offsets_out` buffers with zero intermediate `manifest_bytes` allocations.
pub fn encode_disk_header_into(
    m: &SnapshotManifest,
    out: &mut Vec<u8>,
    offsets_out: &mut Vec<u64>,
) -> Result<(), &'static str> {
    encode_header_into(m, None, out, offsets_out)
}

/// Encodes the 4 KiB-aligned `CRANDSK3` packed disk snapshot header directly into reusable `out`
/// and `offsets_out` buffers.
pub fn encode_packed_header_into(
    m: &SnapshotManifest,
    stored: &[u32],
    out: &mut Vec<u8>,
    offsets_out: &mut Vec<u64>,
) -> Result<(), &'static str> {
    if stored.len() != m.chunks.len() {
        return Err("disk snapshot payload count mismatch");
    }
    encode_header_into(m, Some(stored), out, offsets_out)
}

/// Encodes the 4 KiB-aligned `CRANDSK2` disk snapshot header (magic, lengths, SHA-256-verified
/// `CRANSNP1` manifest, per-chunk 4 KiB-aligned file offsets, and header SHA-256) and returns
/// `(header_bytes, chunk_offsets)` so the caller can stream raw 2 MiB chunks sequentially to disk.
pub fn encode_disk_header(m: &SnapshotManifest) -> Result<(Vec<u8>, Vec<u64>), &'static str> {
    let mut out = Vec::new();
    let mut offsets = Vec::with_capacity(m.chunks.len());
    encode_header_into(m, None, &mut out, &mut offsets)?;
    Ok((out, offsets))
}

/// The header of an entry with packed chunks. `stored` has the length of each chunk on the disk.
pub fn encode_packed_header(
    m: &SnapshotManifest,
    stored: &[u32],
) -> Result<(Vec<u8>, Vec<u64>), &'static str> {
    if stored.len() != m.chunks.len() {
        return Err("disk snapshot payload count mismatch");
    }
    let mut out = Vec::new();
    let mut offsets = Vec::with_capacity(m.chunks.len());
    encode_header_into(m, Some(stored), &mut out, &mut offsets)?;
    Ok((out, offsets))
}

fn encode_header_into(
    m: &SnapshotManifest,
    stored: Option<&[u32]>,
    out: &mut Vec<u8>,
    offsets_out: &mut Vec<u64>,
) -> Result<(), &'static str> {
    let (version, body_len, has_image_id) = manifest_body_len(m)?;
    let manifest_len = body_len + 32;
    let chunk_count = m.chunks.len();
    // Fixed prefix (24 B) + manifest + offset table (chunk_count * 8) + trailing SHA-256 (32 B).
    let raw_len = 24usize
        .checked_add(manifest_len)
        .and_then(|v| v.checked_add(chunk_count.checked_mul(8)?))
        .and_then(|v| v.checked_add(stored.map_or(0, |stored| stored.len() * 4)))
        .and_then(|v| v.checked_add(32))
        .ok_or("disk snapshot header overflow")?;
    let aligned_header_len = raw_len.div_ceil(DISK_SNAPSHOT_ALIGN) * DISK_SNAPSHOT_ALIGN;

    offsets_out.clear();
    offsets_out.reserve(chunk_count);
    let mut cur_off = aligned_header_len as u64;
    for (i, c) in m.chunks.iter().enumerate() {
        offsets_out.push(cur_off);
        let padded = (stored.map_or(c.byte_len, |stored| stored[i]) as u64)
            .div_ceil(DISK_SNAPSHOT_ALIGN as u64)
            .checked_mul(DISK_SNAPSHOT_ALIGN as u64)
            .ok_or("disk snapshot chunk offset overflow")?;
        cur_off = cur_off
            .checked_add(padded)
            .ok_or("disk snapshot total size overflow")?;
    }

    out.clear();
    out.reserve(aligned_header_len);
    out.extend_from_slice(if stored.is_some() {
        PACKED_SNAPSHOT_MAGIC
    } else {
        DISK_SNAPSHOT_MAGIC
    });
    push_u32(out, aligned_header_len as u32);
    push_u32(out, manifest_len as u32);
    push_u32(out, chunk_count as u32);
    push_u32(out, 0);
    append_manifest_with_hash(m, version, has_image_id, body_len, out);
    for &off in offsets_out.iter() {
        push_u64(out, off);
    }
    for &len in stored.unwrap_or_default() {
        push_u32(out, len);
    }
    let digest = Sha256::digest(out.as_slice());
    out.extend_from_slice(&digest);
    out.resize(aligned_header_len, 0);
    Ok(())
}

/// The start of an entry in the store. The length of the header stands behind it.
pub fn has_disk_magic(bytes: &[u8]) -> bool {
    bytes.starts_with(DISK_SNAPSHOT_MAGIC) || bytes.starts_with(PACKED_SNAPSHOT_MAGIC)
}

/// Validates and decodes the `CRANDSK2` or `CRANDSK3` header prefix of a persistent disk snapshot image.
pub fn decode_disk_header(bytes: &[u8]) -> Result<DiskSnapshotHeader, &'static str> {
    if bytes.len() < 24 + 32 {
        return Err("disk snapshot header too short");
    }
    if !has_disk_magic(bytes) {
        return Err("bad disk snapshot magic");
    }
    let packed = bytes.starts_with(PACKED_SNAPSHOT_MAGIC);
    let mut pos = 8usize;
    let header_len = rd_u32(bytes, &mut pos)? as usize;
    let manifest_len = rd_u32(bytes, &mut pos)? as usize;
    let chunk_count = rd_u32(bytes, &mut pos)? as usize;
    let reserved = rd_u32(bytes, &mut pos)?;
    if reserved != 0 {
        return Err("unsupported disk snapshot flags");
    }
    if chunk_count > MAX_SNAPSHOT_CHUNKS {
        return Err("too many disk snapshot chunks");
    }
    let hash_pos = 24usize
        .checked_add(manifest_len)
        .and_then(|v| v.checked_add(chunk_count.checked_mul(if packed { 12 } else { 8 })?))
        .ok_or("disk snapshot length overflow")?;
    if header_len < hash_pos + 32 || !header_len.is_multiple_of(DISK_SNAPSHOT_ALIGN) {
        return Err("invalid disk snapshot header alignment");
    }
    if bytes.len() < hash_pos + 32 {
        return Err("truncated disk snapshot header");
    }
    let computed = Sha256::digest(&bytes[..hash_pos]);
    if computed.as_slice() != &bytes[hash_pos..hash_pos + 32] {
        return Err("disk snapshot header SHA-256 mismatch");
    }
    let manifest = decode_manifest(&bytes[24..24 + manifest_len])?;
    if manifest.chunks.len() != chunk_count {
        return Err("disk snapshot chunk count mismatch");
    }
    pos = 24 + manifest_len;
    let mut chunk_offsets = Vec::with_capacity(chunk_count);
    for (i, rec) in bytes[pos..pos + chunk_count * 8]
        .as_chunks::<8>()
        .0
        .iter()
        .enumerate()
    {
        let off = le_u64(rec);
        if off < header_len as u64 || !off.is_multiple_of(DISK_SNAPSHOT_ALIGN as u64) {
            return Err("invalid disk snapshot chunk offset");
        }
        if i > 0 && off <= chunk_offsets[i - 1] {
            return Err("non-monotonic disk snapshot chunk offset");
        }
        chunk_offsets.push(off);
    }
    pos += chunk_count * 8;
    let mut stored = Vec::with_capacity(chunk_count);
    if packed {
        for (c, rec) in manifest
            .chunks
            .iter()
            .zip(bytes[pos..pos + chunk_count * 4].as_chunks::<4>().0)
        {
            let len = le_u32(rec);
            if len == 0 || len > c.byte_len || !(len as usize).is_multiple_of(DISK_SNAPSHOT_ALIGN) {
                return Err("invalid length of a disk snapshot chunk");
            }
            stored.push(len);
        }
    } else {
        for c in &manifest.chunks {
            let len = c.byte_len;
            if len == 0 || !(len as usize).is_multiple_of(DISK_SNAPSHOT_ALIGN) {
                return Err("invalid length of a disk snapshot chunk");
            }
            stored.push(len);
        }
    }
    Ok(DiskSnapshotHeader {
        header_bytes: header_len,
        manifest,
        chunk_offsets,
        stored,
    })
}

/// Verifies a chunk read from a `CRANDSK2` disk image against its manifest descriptor.
pub fn verify_disk_chunk(desc: &SnapshotChunkDesc, bytes: &[u8]) -> Result<(), &'static str> {
    if bytes.len() != desc.byte_len as usize {
        return Err("disk snapshot chunk length mismatch");
    }
    if sha256_chunk(bytes) != desc.sha256 {
        return Err("disk snapshot chunk SHA-256 mismatch");
    }
    Ok(())
}

/// Packages a complete `CRANDSK2` container image directly into `out`, reusing both `out` and
/// `offsets_scratch` for zero steady-state allocations across repeated snapshots.
pub fn encode_disk_snapshot_into(
    m: &SnapshotManifest,
    chunk_payloads: &[&[u8]],
    out: &mut Vec<u8>,
    offsets_scratch: &mut Vec<u64>,
) -> Result<(), &'static str> {
    if chunk_payloads.len() != m.chunks.len() {
        return Err("disk snapshot payload count mismatch");
    }
    encode_disk_header_into(m, out, offsets_scratch)?;
    if let Some((&last_off, last_desc)) = offsets_scratch.last().zip(m.chunks.last()) {
        let last_padded =
            (last_desc.byte_len as usize).div_ceil(DISK_SNAPSHOT_ALIGN) * DISK_SNAPSHOT_ALIGN;
        if let Some(total) = (last_off as usize).checked_add(last_padded) {
            out.reserve(total.saturating_sub(out.len()));
        }
    }
    for (idx, (desc, payload)) in m.chunks.iter().zip(chunk_payloads.iter()).enumerate() {
        verify_disk_chunk(desc, payload)?;
        let expected_off = offsets_scratch[idx] as usize;
        if out.len() < expected_off {
            out.resize(expected_off, 0);
        }
        out.extend_from_slice(payload);
        let pad = out.len().div_ceil(DISK_SNAPSHOT_ALIGN) * DISK_SNAPSHOT_ALIGN;
        out.resize(pad, 0);
    }
    Ok(())
}

/// Packages a complete `CRANDSK2` container image in memory from a manifest and raw chunk slices.
pub fn encode_disk_snapshot(
    m: &SnapshotManifest,
    chunk_payloads: &[&[u8]],
) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::new();
    let mut offsets = Vec::with_capacity(chunk_payloads.len());
    encode_disk_snapshot_into(m, chunk_payloads, &mut out, &mut offsets)?;
    Ok(out)
}

/// One persisted `CRANDSK2` snapshot slot inside an extent-mapped `vol0:/cranos/snapshots.img`
/// container volume (allocated in 2 MiB-aligned spans after the 8 KiB A/B `CRANIDX1` header).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SnapshotStoreSlot {
    pub app_key: String,
    pub offset: u64,
    pub byte_len: u64,
    pub image_size: u64,
    pub home_write_seq: u64,
    pub generation: u64,
    pub mem_mib: u32,
    pub chunk_count: u32,
    pub vcpu_count: u8,
}

/// Retention tier for a slot in [`SnapshotStoreIndex`].
///
/// Eviction order strictly prefers [`Self::Prepared`] first, then oldest unheld
/// [`Self::KeptApp`] slots, and never evicts a [`Self::Base`] stored container
/// to make room for a kept or prepared program.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SnapshotTier {
    /// Pre-warmed program before first user use (lowest priority; reproducible).
    Prepared = 0,
    /// Kept program memory saved on close (evicted deterministically by oldest generation / LRU).
    KeptApp = 1,
    /// Stored container / base system (`base:*`, e.g. `base:@linux`, `base:@windows`,
    /// `base:@shaders`). Never evicted to make room for a kept or prepared program.
    Base = 2,
}

impl SnapshotTier {
    /// Classifies a snapshot store slot by its key and prepared flag.
    #[inline]
    pub fn classify(app_key: &str, is_prepared: bool) -> Self {
        if app_key.starts_with("base:") {
            Self::Base
        } else if is_prepared {
            Self::Prepared
        } else {
            Self::KeptApp
        }
    }

    /// Returns `true` when this tier represents a stored base container (`base:*`).
    #[inline]
    pub const fn is_base(self) -> bool {
        matches!(self, Self::Base)
    }

    /// Stable wire/telemetry label for JSON status reporting.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prepared => "prepared",
            Self::KeptApp => "kept",
            Self::Base => "base",
        }
    }
}

/// Aggregated byte usage and slot counts per [`SnapshotTier`] in a [`SnapshotStoreIndex`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SnapshotStoreUsage {
    /// Total bytes across all persisted slots.
    pub total_bytes: u64,
    /// Bytes occupied by [`SnapshotTier::Base`] stored containers.
    pub base_bytes: u64,
    /// Bytes occupied by [`SnapshotTier::KeptApp`] kept user programs.
    pub kept_bytes: u64,
    /// Bytes occupied by [`SnapshotTier::Prepared`] pre-warmed programs.
    pub prepared_bytes: u64,
    /// Slot count in [`SnapshotTier::Base`].
    pub base_slots: usize,
    /// Slot count in [`SnapshotTier::KeptApp`].
    pub kept_slots: usize,
    /// Slot count in [`SnapshotTier::Prepared`].
    pub prepared_slots: usize,
}

/// Power-loss-safe A/B directory header (`CRANIDX1`, 4 KiB) for `vol0:/cranos/snapshots.img`.
/// Bank A lives at byte offset `0`, Bank B at byte offset `4096`; the valid bank with the
/// higher monotonic `seq` wins on mount.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SnapshotStoreIndex {
    pub seq: u64,
    pub slots: Vec<SnapshotStoreSlot>,
    /// The programs without copies, see [`crate::kept_memory::mark`]. No block of the store has old
    /// memory of such a program after the end of the wipe. A new copy takes the mark away. The marks of the
    /// systems on the disk also stand here, see [`Self::make_room_for_system`].
    pub clean: Vec<u64>,
    /// A wipe began and did not end. It overwrites all free blocks.
    pub wiping: bool,
    pub notes: Vec<ProgramNote>,
    /// The computer has no key for these copies of a person. They stay, because the key can come back with its
    /// file. Only the RAM has this list.
    pub held: Vec<String>,
}

/// One pass over the slots present at mount. A failed launch or cache eviction
/// cannot put a rejected snapshot back into the background queue.
#[derive(Default)]
pub struct SnapshotPrefetch {
    remaining: Vec<SnapshotStoreSlot>,
}

impl SnapshotPrefetch {
    pub fn new(index: &SnapshotStoreIndex) -> Self {
        let n = index.slots.len();
        if n <= MAX_SNAPSHOT_STORE_SLOTS {
            let mut ranked = [((0u8, 0u32, 0u64), 0usize); MAX_SNAPSHOT_STORE_SLOTS];
            for (i, slot) in index.slots.iter().enumerate() {
                ranked[i] = (index.rank(slot), i);
            }
            ranked[..n].sort_unstable_by_key(|&(rank, idx)| (rank, idx));
            let mut remaining = Vec::with_capacity(n);
            for &(_, idx) in &ranked[..n] {
                remaining.push(index.slots[idx].clone());
            }
            return Self { remaining };
        }
        let mut remaining = index.slots.clone();
        remaining.sort_by_key(|slot| index.rank(slot));
        Self { remaining }
    }

    pub fn skip(&mut self, key: &str) {
        self.remaining.retain(|s| s.app_key != key);
    }

    pub fn next_slot(&mut self, current: &SnapshotStoreIndex) -> Option<SnapshotStoreSlot> {
        while let Some(slot) = self.remaining.pop() {
            if current.slots.contains(&slot) {
                return Some(slot);
            }
        }
        None
    }
}

// An older CranOS kept one started Linux for each image.
fn is_image_base(slot: &SnapshotStoreSlot) -> bool {
    slot.app_key.starts_with("base:") && !slot.app_key.starts_with("base:@")
}

const PLANNER_STACK_LIMIT: usize = 64;

#[derive(Clone, Copy, Default)]
struct SlotPlanMeta {
    offset: u64,
    end_no_reserve: u64,
    end_with_reserve: u64,
    entry_bytes: usize,
    rank: (u8, u32, u64),
    used: u32,
    has_note: bool,
    is_prepared: bool,
    is_held: bool,
    is_base: bool,
    is_old_image_base: bool,
    same_key_mask: u64,
}

const fn aligned_slot_size(bytes: u64, reserve: u64) -> u64 {
    bytes
        .saturating_add(bytes / 16 * reserve)
        .div_ceil(SnapshotStoreIndex::SLOT_ALIGN)
        * SnapshotStoreIndex::SLOT_ALIGN
}

fn iter_mask_bits(mut mask: u64) -> impl Iterator<Item = usize> {
    core::iter::from_fn(move || {
        if mask == 0 {
            None
        } else {
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            Some(bit)
        }
    })
}

fn has_entry_masked(metas: &[SlotPlanMeta], alive: u64, clean_len: usize) -> bool {
    let count = alive.count_ones() as usize;
    if count < OLD_STORE_SLOTS {
        return true;
    }
    if count >= MAX_SNAPSHOT_STORE_SLOTS {
        return false;
    }
    let marks = CLEAN_MAGIC.len() + 2 + clean_len * 8;
    let slots_bytes: usize = iter_mask_bits(alive).map(|i| metas[i].entry_bytes).sum();
    let max_entry = slot_bytes(MAX_KEY) + program_note::bytes(MAX_KEY);
    marks + slots_bytes + max_entry <= SNAPSHOT_STORE_INDEX_BYTES - INDEX_HEAD - INDEX_TAIL
}

fn find_place_masked(
    metas: &[SlotPlanMeta],
    alive: u64,
    capacity_bytes: u64,
    need_bytes: u64,
    reserve: u64,
) -> Option<u64> {
    let aligned_need = aligned_slot_size(need_bytes, reserve);
    if aligned_need == 0
        || capacity_bytes < SnapshotStoreIndex::DATA_BASE_OFFSET.saturating_add(aligned_need)
    {
        return None;
    }
    let mut occupied = [(0u64, 0u64); PLANNER_STACK_LIMIT];
    let mut len = 0usize;
    for i in iter_mask_bits(alive) {
        let end = if reserve == 0 {
            metas[i].end_no_reserve
        } else {
            metas[i].end_with_reserve
        };
        occupied[len] = (metas[i].offset, end);
        len += 1;
    }
    occupied[..len].sort_unstable_by_key(|&(start, _)| start);
    let mut cursor = SnapshotStoreIndex::DATA_BASE_OFFSET;
    for &(start, end) in &occupied[..len] {
        if cursor.saturating_add(aligned_need) <= start {
            return Some(cursor);
        }
        if end > cursor {
            cursor = end;
        }
    }
    (cursor.saturating_add(aligned_need) <= capacity_bytes).then_some(cursor)
}

fn plan_take_place_masked(
    metas: &[SlotPlanMeta],
    mut alive: u64,
    clean_len: usize,
    capacity_bytes: u64,
    need_bytes: u64,
    reserve: u64,
    may_go: impl Fn(&SlotPlanMeta) -> bool,
) -> Option<(u64, [usize; PLANNER_STACK_LIMIT], usize)> {
    let aligned_need_0 = aligned_slot_size(need_bytes, 0);
    if aligned_need_0 == 0
        || capacity_bytes < SnapshotStoreIndex::DATA_BASE_OFFSET.saturating_add(aligned_need_0)
    {
        return None;
    }
    let mut evicted = [0usize; PLANNER_STACK_LIMIT];
    let mut evicted_len = 0usize;
    loop {
        if has_entry_masked(metas, alive, clean_len) {
            let place = find_place_masked(metas, alive, capacity_bytes, need_bytes, reserve)
                .or_else(|| {
                    (reserve != 0)
                        .then(|| find_place_masked(metas, alive, capacity_bytes, need_bytes, 0))
                        .flatten()
                });
            if let Some(place) = place {
                return Some((place, evicted, evicted_len));
            }
        }
        let mut best: Option<(usize, (u8, u32, u64))> = None;
        for i in iter_mask_bits(alive) {
            if !may_go(&metas[i]) {
                continue;
            }
            let r = metas[i].rank;
            if best.is_none_or(|(_, best_r)| r < best_r) {
                best = Some((i, r));
            }
        }
        let (winner, _) = best?;
        evicted[evicted_len] = winner;
        evicted_len += 1;
        alive &= !metas[winner].same_key_mask;
    }
}

impl SnapshotStoreIndex {
    /// First byte offset after the A/B index headers (2 MiB aligned for clean NVMe alignment).
    pub const DATA_BASE_OFFSET: u64 = 2 * 1024 * 1024;
    pub const SLOT_ALIGN: u64 = 2 * 1024 * 1024;

    /// Finds a contiguous 2 MiB-aligned byte range of length `need_bytes` inside `capacity_bytes`
    /// that does not overlap any existing slot (ignoring an existing slot for `replace_key` so
    /// updates allocate fresh space before atomically flipping the A/B header when capacity allows).
    pub fn find_free_region(
        &self,
        capacity_bytes: u64,
        need_bytes: u64,
        allow_reuse_key: Option<&str>,
    ) -> Option<u64> {
        self.find_place(capacity_bytes, need_bytes, allow_reuse_key, 0)
    }

    // Leaves `reserve` sixteenths of its size free behind each copy.
    fn find_place(
        &self,
        capacity_bytes: u64,
        need_bytes: u64,
        allow_reuse_key: Option<&str>,
        reserve: u64,
    ) -> Option<u64> {
        let aligned_need = aligned_slot_size(need_bytes, reserve);
        if aligned_need == 0 || capacity_bytes < Self::DATA_BASE_OFFSET.saturating_add(aligned_need)
        {
            return None;
        }
        if self.slots.len() <= PLANNER_STACK_LIMIT {
            let mut occupied = [(0u64, 0u64); PLANNER_STACK_LIMIT];
            let mut len = 0usize;
            for s in &self.slots {
                if allow_reuse_key != Some(s.app_key.as_str()) {
                    occupied[len] = (
                        s.offset,
                        s.offset
                            .saturating_add(aligned_slot_size(s.byte_len, reserve)),
                    );
                    len += 1;
                }
            }
            occupied[..len].sort_unstable_by_key(|&(start, _)| start);
            let mut cursor = Self::DATA_BASE_OFFSET;
            for &(start, end) in &occupied[..len] {
                if cursor.saturating_add(aligned_need) <= start {
                    return Some(cursor);
                }
                if end > cursor {
                    cursor = end;
                }
            }
            return (cursor.saturating_add(aligned_need) <= capacity_bytes).then_some(cursor);
        }
        let mut occupied = Vec::with_capacity(self.slots.len());
        for s in &self.slots {
            if allow_reuse_key != Some(s.app_key.as_str()) {
                occupied.push((
                    s.offset,
                    s.offset
                        .saturating_add(aligned_slot_size(s.byte_len, reserve)),
                ));
            }
        }
        occupied.sort_unstable_by_key(|&(start, _)| start);
        let mut cursor = Self::DATA_BASE_OFFSET;
        for (start, end) in occupied {
            if cursor.saturating_add(aligned_need) <= start {
                return Some(cursor);
            }
            if end > cursor {
                cursor = end;
            }
        }
        (cursor.saturating_add(aligned_need) <= capacity_bytes).then_some(cursor)
    }

    fn build_plan_metas(&self) -> ([SlotPlanMeta; PLANNER_STACK_LIMIT], usize, u64) {
        let n = self.slots.len();
        debug_assert!(n <= PLANNER_STACK_LIMIT);
        let mut metas = [SlotPlanMeta::default(); PLANNER_STACK_LIMIT];
        let mut key_hashes = [0u64; PLANNER_STACK_LIMIT];
        let notes_len = self.notes.len();
        let held_len = self.held.len();
        let mut note_hashes = [0u64; PLANNER_STACK_LIMIT];
        let use_note_hashes = notes_len > 0 && notes_len <= PLANNER_STACK_LIMIT;
        if use_note_hashes {
            for (h, note) in note_hashes[..notes_len].iter_mut().zip(&self.notes) {
                *h = fnv1a_64(note.key.as_bytes());
            }
        }
        let mut held_hashes = [0u64; PLANNER_STACK_LIMIT];
        let use_held_hashes = held_len > 0 && held_len <= PLANNER_STACK_LIMIT;
        if use_held_hashes {
            for (h, key) in held_hashes[..held_len].iter_mut().zip(&self.held) {
                *h = fnv1a_64(key.as_bytes());
            }
        }
        for (i, slot) in self.slots.iter().enumerate() {
            let kh = fnv1a_64(slot.app_key.as_bytes());
            key_hashes[i] = kh;
            let note = if use_note_hashes {
                let mut found = None;
                for (ni, &nh) in note_hashes[..notes_len].iter().enumerate() {
                    if nh == kh && self.notes[ni].key == slot.app_key {
                        found = Some(&self.notes[ni]);
                        break;
                    }
                }
                found
            } else if notes_len > 0 {
                self.note(&slot.app_key)
            } else {
                None
            };
            let is_held = if use_held_hashes {
                let mut found = false;
                for (hi, &hh) in held_hashes[..held_len].iter().enumerate() {
                    if hh == kh && self.held[hi] == slot.app_key {
                        found = true;
                        break;
                    }
                }
                found
            } else if held_len > 0 {
                self.is_held(&slot.app_key)
            } else {
                false
            };
            let is_base = slot.app_key.starts_with("base:");
            let is_prepared = !is_base && note.is_some_and(|n| n.prepared);
            let used = note.map_or(0, |n| n.used);
            let tier = SnapshotTier::classify(&slot.app_key, is_prepared);
            let rank = match tier {
                SnapshotTier::Prepared => (0, used, slot.generation),
                SnapshotTier::KeptApp => (1, 0, slot.generation),
                SnapshotTier::Base => (2, 0, slot.generation),
            };
            metas[i] = SlotPlanMeta {
                offset: slot.offset,
                end_no_reserve: slot
                    .offset
                    .saturating_add(aligned_slot_size(slot.byte_len, 0)),
                end_with_reserve: slot
                    .offset
                    .saturating_add(aligned_slot_size(slot.byte_len, 1)),
                entry_bytes: slot_bytes(slot.app_key.len())
                    + program_note::bytes(slot.app_key.len()),
                rank,
                used,
                has_note: note.is_some(),
                is_prepared,
                is_held,
                is_base,
                is_old_image_base: is_image_base(slot),
                same_key_mask: 1u64 << i,
            };
        }
        for i in 0..n {
            let hi = key_hashes[i];
            let li = self.slots[i].app_key.len();
            for j in (i + 1)..n {
                if key_hashes[j] == hi
                    && self.slots[j].app_key.len() == li
                    && self.slots[i].app_key == self.slots[j].app_key
                {
                    metas[i].same_key_mask |= 1u64 << j;
                    metas[j].same_key_mask |= 1u64 << i;
                }
            }
        }
        let all = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        (metas, n, all)
    }

    fn clean_len_after_replace(&self, key: &str) -> usize {
        if self.clean.is_empty() {
            return 0;
        }
        let mark = crate::kept_memory::mark(key);
        let removed_mark = usize::from(self.clean.contains(&mark));
        self.clean.len() - removed_mark
    }

    fn alive_after_remove(&self, all_mask: u64, key: &str) -> (u64, u64) {
        let mut alive = all_mask;
        let mut key_mask = 0u64;
        for (i, slot) in self.slots.iter().enumerate() {
            if slot.app_key == key {
                let bit = 1u64 << i;
                alive &= !bit;
                key_mask |= bit;
            }
        }
        (alive, key_mask)
    }

    fn commit_evictions_opt(
        &mut self,
        metas: &[SlotPlanMeta],
        replace_key: Option<&str>,
        replace_mask: u64,
        evicted: &[usize],
        removed_out: Option<&mut Vec<String>>,
    ) {
        let mut remove_mask = replace_mask;
        for &idx in evicted {
            remove_mask |= metas[idx].same_key_mask;
        }
        // Update `held` and `notes` directly from `self.slots` before mutating or moving keys out,
        // so callers that do not need `removed_out` (`place_beside`) perform zero heap allocations.
        if replace_key.is_some() || !evicted.is_empty() {
            if !self.held.is_empty() {
                let slots = &self.slots;
                self.held.retain(|held| {
                    replace_key != Some(held.as_str())
                        && !evicted.iter().any(|&idx| slots[idx].app_key == *held)
                });
            }
            for note in &mut self.notes {
                if note.prepared
                    && (replace_key == Some(note.key.as_str())
                        || evicted
                            .iter()
                            .any(|&idx| self.slots[idx].app_key == note.key))
                {
                    note.prepared = false;
                }
            }
        }
        if let Some(out) = removed_out {
            out.clear();
            out.reserve(evicted.len());
            for &idx in evicted {
                out.push(core::mem::take(&mut self.slots[idx].app_key));
            }
        }
        if remove_mask != 0 {
            let mut slot_idx = 0usize;
            self.slots.retain(|_| {
                let keep = (remove_mask & (1u64 << slot_idx)) == 0;
                slot_idx += 1;
                keep
            });
        }
        if let Some(key) = replace_key
            && !self.clean.is_empty()
        {
            let mark = crate::kept_memory::mark(key);
            self.clean.retain(|&clean| clean != mark);
        }
    }

    /// Variant of [`Self::make_room`] that writes evicted slot keys into caller-owned `removed_out`
    /// after clearing it, avoiding vector/string heap churn across evictions.
    pub fn make_room_into(
        &mut self,
        capacity_bytes: u64,
        need_bytes: u64,
        key: &str,
        removed_out: &mut Vec<String>,
    ) -> Option<u64> {
        removed_out.clear();
        if self.slots.len() > PLANNER_STACK_LIMIT {
            let (at, removed) = self.make_room_fallback(capacity_bytes, need_bytes, key)?;
            *removed_out = removed;
            return Some(at);
        }
        let (metas, n, all_mask) = self.build_plan_metas();
        let clean_len = self.clean_len_after_replace(key);
        let (alive_replaced, replace_mask) = self.alive_after_remove(all_mask, key);

        if key.starts_with("base:") {
            let retire_legacy_image_bases = key == crate::linux_base::KEY;
            let mut alive = alive_replaced;
            let mut old_mask = 0u64;
            let mut old_count = 0usize;
            if retire_legacy_image_bases {
                for (i, meta) in metas[..n].iter().enumerate() {
                    if (alive & (1u64 << i)) != 0 && meta.is_old_image_base {
                        let bit = 1u64 << i;
                        alive &= !bit;
                        old_mask |= bit;
                        old_count += 1;
                    }
                }
            }
            // Stored containers retire legacy per-image bases (when saving `base:@linux`) and
            // evict prepared programs first, then oldest unheld kept programs (LRU). Sibling
            // active stored containers (`base:*`) and held slots are never evicted.
            let (at, evicted, evicted_len) = plan_take_place_masked(
                &metas[..n],
                alive,
                clean_len,
                capacity_bytes,
                need_bytes,
                0,
                |m| !m.is_held && !m.is_base,
            )?;
            removed_out.reserve(old_count + evicted_len);
            if retire_legacy_image_bases {
                for (i, meta) in metas[..n].iter().enumerate() {
                    if (alive_replaced & (1u64 << i)) != 0 && meta.is_old_image_base {
                        removed_out.push(core::mem::take(&mut self.slots[i].app_key));
                    }
                }
            }
            let mut ev_mask = 0u64;
            for &idx in &evicted[..evicted_len] {
                ev_mask |= metas[idx].same_key_mask;
                removed_out.push(core::mem::take(&mut self.slots[idx].app_key));
            }
            let drop_mask = replace_mask | old_mask | ev_mask;
            if drop_mask != 0 {
                let mut slot_idx = 0usize;
                self.slots.retain(|_| {
                    let keep = (drop_mask & (1u64 << slot_idx)) == 0;
                    slot_idx += 1;
                    keep
                });
            }
            let ev_keys = &removed_out[old_count..];
            if !self.held.is_empty() {
                self.held
                    .retain(|held| held != key && !ev_keys.iter().any(|ev| ev == held));
            }
            for note in &mut self.notes {
                if note.prepared && (note.key == key || ev_keys.iter().any(|ev| ev == &note.key)) {
                    note.prepared = false;
                }
            }
            if !self.clean.is_empty() {
                let mark = crate::kept_memory::mark(key);
                self.clean.retain(|&clean| clean != mark);
            }
            return Some(at);
        }

        // Kept programs evict prepared programs first (tier 0) and then oldest unheld kept
        // programs in deterministic LRU order (tier 1). A stored container (`base:*`, tier 2)
        // never leaves the store for a kept program.
        if let Some((at, evicted, evicted_len)) = plan_take_place_masked(
            &metas[..n],
            alive_replaced,
            clean_len,
            capacity_bytes,
            need_bytes,
            1,
            |m| !m.is_held && !m.is_base,
        ) {
            self.commit_evictions_opt(
                &metas[..n],
                Some(key),
                replace_mask,
                &evicted[..evicted_len],
                Some(removed_out),
            );
            return Some(at);
        }
        self.remove(key);
        None
    }

    /// Removes the entry of `key` and evicts lower-priority entries until `need_bytes` are free.
    /// Returns the free offset and the keys of the evicted entries.
    ///
    /// Eviction strictly prefers [`SnapshotTier::Prepared`] first and then oldest unheld
    /// [`SnapshotTier::KeptApp`] entries (deterministic LRU by generation). Stored containers
    /// ([`SnapshotTier::Base`], `base:*`) are never evicted to make room for a kept program.
    /// When `key` cannot fit without evicting protected entries, returns `None` (for kept
    /// programs, only the stale entry of `key` itself is dropped; for stored containers, the
    /// index stays unchanged).
    ///
    /// Kept programs request a 1/16 reserve so subsequent saves fit in place without moving.
    pub fn make_room(
        &mut self,
        capacity_bytes: u64,
        need_bytes: u64,
        key: &str,
    ) -> Option<(u64, Vec<String>)> {
        let mut removed = Vec::new();
        let at = self.make_room_into(capacity_bytes, need_bytes, key, &mut removed)?;
        Some((at, removed))
    }

    fn make_room_fallback(
        &mut self,
        capacity_bytes: u64,
        need_bytes: u64,
        key: &str,
    ) -> Option<(u64, Vec<String>)> {
        let mut next = self.clone();
        next.replace(key);
        if key.starts_with("base:") {
            let mut removed = Vec::new();
            if key == crate::linux_base::KEY {
                next.slots.retain(|s| {
                    let old = is_image_base(s);
                    if old {
                        removed.push(s.app_key.clone());
                    }
                    !old
                });
            }
            let (at, others) = next.take_place(capacity_bytes, need_bytes, 0, |index, slot| {
                !index.is_held(&slot.app_key) && !slot.app_key.starts_with("base:")
            })?;
            *self = next;
            removed.extend(others);
            return Some((at, removed));
        }
        let place = next.take_place(capacity_bytes, need_bytes, 1, |index, slot| {
            !index.is_held(&slot.app_key) && !slot.app_key.starts_with("base:")
        });
        if place.is_some() {
            *self = next;
            return place;
        }
        self.remove(key);
        None
    }

    /// Variant of [`Self::make_room_for_prepared`] writing evicted keys into caller-owned
    /// `removed_out` after clearing it.
    pub fn make_room_for_prepared_into(
        &mut self,
        capacity_bytes: u64,
        need_bytes: u64,
        key: &str,
        version: u64,
        removed_out: &mut Vec<String>,
    ) -> Option<u64> {
        removed_out.clear();
        if self.has_version(key, version) && !self.is_prepared(key) {
            return None;
        }
        if self.slots.len() <= PLANNER_STACK_LIMIT {
            let used = self.note(key).map_or(0, |note| note.used);
            let (metas, n, all_mask) = self.build_plan_metas();
            let clean_len = self.clean_len_after_replace(key);
            let (alive, replace_mask) = self.alive_after_remove(all_mask, key);
            let (at, evicted, evicted_len) = plan_take_place_masked(
                &metas[..n],
                alive,
                clean_len,
                capacity_bytes,
                need_bytes,
                0,
                |m| m.is_prepared && m.has_note && m.used < used,
            )?;
            self.commit_evictions_opt(
                &metas[..n],
                Some(key),
                replace_mask,
                &evicted[..evicted_len],
                Some(removed_out),
            );
            return Some(at);
        }
        let used = self.note(key).map_or(0, |note| note.used);
        let mut next = self.clone();
        next.replace(key);
        let (at, removed) = next.take_place(capacity_bytes, need_bytes, 0, |index, slot| {
            index.is_prepared(&slot.app_key)
                && index
                    .note(&slot.app_key)
                    .is_some_and(|note| note.used < used)
        })?;
        *self = next;
        *removed_out = removed;
        Some(at)
    }

    /// Like [`Self::make_room`] for a prepared program. It gets free space or the place of prepared
    /// programs with an earlier use. Everything else stays, also the copy of a person of this `version`.
    /// Without a place the index does not change.
    pub fn make_room_for_prepared(
        &mut self,
        capacity_bytes: u64,
        need_bytes: u64,
        key: &str,
        version: u64,
    ) -> Option<(u64, Vec<String>)> {
        let mut removed = Vec::new();
        let at = self.make_room_for_prepared_into(
            capacity_bytes,
            need_bytes,
            key,
            version,
            &mut removed,
        )?;
        Some((at, removed))
    }

    /// Variant of [`Self::make_room_for_system`] writing evicted keys into caller-owned
    /// `removed_out` after clearing it.
    pub fn make_room_for_system_into(
        &mut self,
        capacity_bytes: u64,
        need_bytes: u64,
        key: &str,
        keeps_old: bool,
        removed_out: &mut Vec<String>,
    ) -> Option<u64> {
        removed_out.clear();
        if self.slots.len() <= PLANNER_STACK_LIMIT {
            let (metas, n, all_mask) = self.build_plan_metas();
            let (alive_after_key, key_mask) = self.alive_after_remove(all_mask, key);
            // When keeping an existing copy beside the new one (`keeps_old && key_mask != 0`),
            // only evict reproducible prepared programs so updating a base container never wipes
            // user kept apps just to hold two copies simultaneously; if that fails, the caller
            // falls back to `keeps_old = false`, which replaces the old copy in place first and
            // evicts oldest kept apps only if the single new copy genuinely needs more space.
            let allow_kept_eviction = !keeps_old || key_mask == 0;
            let (alive, replace_mask, clean_len) = match keeps_old {
                true => (all_mask, 0, self.clean_len_with_system(key)),
                false => (alive_after_key, key_mask, self.clean_len_after_replace(key)),
            };
            let (at, evicted, evicted_len) = plan_take_place_masked(
                &metas[..n],
                alive,
                clean_len,
                capacity_bytes,
                need_bytes,
                0,
                |m| {
                    if allow_kept_eviction {
                        !m.is_held
                            && !m.is_base
                            && (!keeps_old || (m.same_key_mask & key_mask) == 0)
                    } else {
                        m.is_prepared
                    }
                },
            )?;
            self.commit_evictions_opt(
                &metas[..n],
                (!keeps_old).then_some(key),
                replace_mask,
                &evicted[..evicted_len],
                Some(removed_out),
            );
            self.note_system(key);
            return Some(at);
        }
        let has_old = self.slots.iter().any(|s| s.app_key == key);
        let allow_kept_eviction = !keeps_old || !has_old;
        let mut next = self.clone();
        if !keeps_old {
            next.replace(key);
        }
        let (at, removed) = next.take_place(capacity_bytes, need_bytes, 0, |index, slot| {
            if allow_kept_eviction {
                !index.is_held(&slot.app_key)
                    && !slot.app_key.starts_with("base:")
                    && (!keeps_old || slot.app_key != key)
            } else {
                index.is_prepared(&slot.app_key)
            }
        })?;
        next.note_system(key);
        *self = next;
        *removed_out = removed;
        Some(at)
    }

    /// Like [`Self::make_room`] for a stored container / system (`base:*`). Evicts prepared
    /// programs first and then oldest unheld kept programs (LRU) while protecting sibling stored
    /// containers. `keeps_old`: keeps the older copy of `key` until [`Self::add_copy`]. Without a
    /// place the index does not change.
    pub fn make_room_for_system(
        &mut self,
        capacity_bytes: u64,
        need_bytes: u64,
        key: &str,
        keeps_old: bool,
    ) -> Option<(u64, Vec<String>)> {
        let mut removed = Vec::new();
        let at = self.make_room_for_system_into(
            capacity_bytes,
            need_bytes,
            key,
            keeps_old,
            &mut removed,
        )?;
        Some((at, removed))
    }

    // The number of marks after `Self::note_system`.
    fn clean_len_with_system(&self, key: &str) -> usize {
        let used = system_mark(key);
        self.clean
            .iter()
            .filter(|&&mark| mark != used)
            .count()
            .min(MAX_CLEAN_MARKS - 1)
            + 1
    }

    // The disk has blocks of this system from now on, also without an entry for it.
    fn note_system(&mut self, key: &str) {
        let used = system_mark(key);
        self.clean.retain(|mark| *mark != used);
        self.clean.truncate(MAX_CLEAN_MARKS - 1);
        self.clean.push(used);
    }

    /// Read-only, zero-allocation probe (for `<= 64` slots) matching
    /// [`Self::single_pass_place_into`] bit-for-bit without mutating the index.
    pub fn can_single_pass_place(
        &self,
        capacity_bytes: u64,
        most_bytes: u64,
        key: &str,
        system: bool,
        evict_prepared: bool,
    ) -> bool {
        if key == crate::linux_base::KEY && self.slots.iter().any(is_image_base) {
            return false;
        }
        if self.slots.len() <= PLANNER_STACK_LIMIT {
            let (metas, n, all_mask) = self.build_plan_metas();
            let (alive_after_key, key_mask) = self.alive_after_remove(all_mask, key);
            let (alive, clean_len) = if system {
                (all_mask, self.clean_len_with_system(key))
            } else {
                (alive_after_key, self.clean_len_after_replace(key))
            };
            if has_entry_masked(&metas[..n], alive, clean_len)
                && find_place_masked(&metas[..n], alive, capacity_bytes, most_bytes, 0).is_some()
            {
                return true;
            }
            if !evict_prepared {
                return false;
            }
            return plan_take_place_masked(
                &metas[..n],
                alive,
                clean_len,
                capacity_bytes,
                most_bytes,
                0,
                |m| m.is_prepared && !m.is_held && (!system || (m.same_key_mask & key_mask) == 0),
            )
            .is_some();
        }
        let mut copy = self.clone();
        let mut removed = Vec::new();
        copy.single_pass_place_into(
            capacity_bytes,
            most_bytes,
            key,
            system,
            evict_prepared,
            &mut removed,
        )
        .is_some()
    }

    /// Reserves a contiguous region of at least `most_bytes` (conservative uncompressed upper
    /// bound) for a single-pass pack-and-write save without evicting any kept user program,
    /// stored base container, or held slot.
    ///
    /// First tries pure free space (zero evictions, matching [`Self::free_place`]). When
    /// `evict_prepared` is `true` and free space alone is insufficient, evicts reproducible
    /// [`SnapshotTier::Prepared`] slots (lowest `used`, oldest `generation`) while keeping
    /// existing `system` copies intact (`keeps_old = true`) for power-cut atomicity. On failure,
    /// leaves the index unchanged and returns `None` so the caller can fall back to the exact-size
    /// path without needless evictions.
    pub fn single_pass_place_into(
        &mut self,
        capacity_bytes: u64,
        most_bytes: u64,
        key: &str,
        system: bool,
        evict_prepared: bool,
        removed_out: &mut Vec<String>,
    ) -> Option<u64> {
        removed_out.clear();
        if let Some(place) = self.free_place(capacity_bytes, most_bytes, key, system) {
            return Some(place);
        }
        if !evict_prepared
            || (key == crate::linux_base::KEY && self.slots.iter().any(is_image_base))
        {
            return None;
        }
        if self.slots.len() <= PLANNER_STACK_LIMIT {
            let (metas, n, all_mask) = self.build_plan_metas();
            let (alive_after_key, key_mask) = self.alive_after_remove(all_mask, key);
            let (alive, replace_mask, clean_len) = if system {
                (all_mask, 0, self.clean_len_with_system(key))
            } else {
                (alive_after_key, key_mask, self.clean_len_after_replace(key))
            };
            let (at, evicted, evicted_len) = plan_take_place_masked(
                &metas[..n],
                alive,
                clean_len,
                capacity_bytes,
                most_bytes,
                0,
                |m| m.is_prepared && !m.is_held && (!system || (m.same_key_mask & key_mask) == 0),
            )?;
            self.commit_evictions_opt(
                &metas[..n],
                (!system).then_some(key),
                replace_mask,
                &evicted[..evicted_len],
                Some(removed_out),
            );
            if system {
                self.note_system(key);
            }
            return Some(at);
        }
        let mut next = self.clone();
        match system {
            true => next.note_system(key),
            false => next.replace(key),
        }
        let (at, removed) = next.take_place(capacity_bytes, most_bytes, 0, |index, slot| {
            index.is_prepared(&slot.app_key)
                && !index.is_held(&slot.app_key)
                && (!system || slot.app_key != key)
        })?;
        *self = next;
        *removed_out = removed;
        Some(at)
    }

    /// Convenience wrapper around [`Self::single_pass_place_into`] returning the reserved offset
    /// and any evicted [`SnapshotTier::Prepared`] keys.
    pub fn single_pass_place(
        &mut self,
        capacity_bytes: u64,
        most_bytes: u64,
        key: &str,
        system: bool,
        evict_prepared: bool,
    ) -> Option<(u64, Vec<String>)> {
        let mut removed = Vec::new();
        let at = self.single_pass_place_into(
            capacity_bytes,
            most_bytes,
            key,
            system,
            evict_prepared,
            &mut removed,
        )?;
        Some((at, removed))
    }

    /// Finds free space for a new copy of `key` with at most `most_bytes`. No other entry leaves for it. The
    /// caller must not write there before this index is on the disk. Without free space the index does not
    /// change.
    ///
    /// The older copy of a started system stays until [`Self::add_copy`], so a power cut before that leaves it.
    /// The older copy of a program does not fit its home any more, so it leaves now.
    pub fn free_place(
        &mut self,
        capacity_bytes: u64,
        most_bytes: u64,
        key: &str,
        system: bool,
    ) -> Option<u64> {
        // `make_room` retires the old copies.
        if key == crate::linux_base::KEY && self.slots.iter().any(is_image_base) {
            return None;
        }
        if self.slots.len() <= PLANNER_STACK_LIMIT {
            let (metas, n, all_mask) = self.build_plan_metas();
            let (alive, clean_len) = if system {
                (all_mask, self.clean_len_with_system(key))
            } else {
                (
                    self.alive_after_remove(all_mask, key).0,
                    self.clean_len_after_replace(key),
                )
            };
            if !has_entry_masked(&metas[..n], alive, clean_len) {
                return None;
            }
            let place = find_place_masked(&metas[..n], alive, capacity_bytes, most_bytes, 0)?;
            if system {
                self.note_system(key);
            } else {
                self.replace(key);
            }
            return Some(place);
        }
        let mut next = self.clone();
        match system {
            true => next.note_system(key),
            false => next.replace(key),
        }
        let has_old = key == crate::linux_base::KEY && next.slots.iter().any(is_image_base);
        let place = next.find_free_region(capacity_bytes, most_bytes, None);
        let place = place.filter(|_| next.has_entry() && !has_old)?;
        *self = next;
        Some(place)
    }

    /// Finds a place for a second copy of `key`. The first one stays until [`Self::move_copy`]. Only prepared
    /// programs leave for it, because CranOS can make them again.
    pub fn place_beside(&mut self, capacity_bytes: u64, need_bytes: u64, key: &str) -> Option<u64> {
        if let Some(place) = self.find_free_region(capacity_bytes, need_bytes, None) {
            return Some(place);
        }
        if self.slots.len() <= PLANNER_STACK_LIMIT {
            let (metas, n, all_mask) = self.build_plan_metas();
            let clean_len = self.clean.len();
            let mut key_mask = 0u64;
            for (i, slot) in self.slots.iter().enumerate() {
                if slot.app_key == key {
                    key_mask |= 1u64 << i;
                }
            }
            let (place, evicted, evicted_len) = plan_take_place_masked(
                &metas[..n],
                all_mask,
                clean_len,
                capacity_bytes,
                need_bytes,
                0,
                |m| (m.same_key_mask & key_mask) == 0 && m.is_prepared,
            )?;
            self.commit_evictions_opt(&metas[..n], None, 0, &evicted[..evicted_len], None);
            return Some(place);
        }
        let mut next = self.clone();
        let may_go = |index: &Self, slot: &SnapshotStoreSlot| {
            slot.app_key != key && index.is_prepared(&slot.app_key)
        };
        let (place, _) = next.take_place(capacity_bytes, need_bytes, 0, may_go)?;
        *self = next;
        Some(place)
    }

    /// The same copy lies at another place now. Returns false when the entry changed since then.
    pub fn move_copy(&mut self, copy: &SnapshotStoreSlot, offset: u64, byte_len: u64) -> bool {
        let slot = self.slots.iter_mut().find(|slot| *slot == copy);
        slot.map(|slot| (slot.offset, slot.byte_len) = (offset, byte_len))
            .is_some()
    }

    /// Returns false when a copy of this version had no place before and would get none now.
    pub fn can_prepare(&self, capacity_bytes: u64, key: &str, version: u64) -> bool {
        if self.is_held(key) {
            return false;
        }
        let known = self
            .note(key)
            .filter(|note| note.version == version && note.mib != 0);
        known.is_none_or(|note| {
            let need_bytes = u64::from(note.mib) << 20;
            if self.has_version(key, version) && !self.is_prepared(key) {
                return false;
            }
            if self.slots.len() <= PLANNER_STACK_LIMIT {
                let (metas, n, all_mask) = self.build_plan_metas();
                let clean_len = self.clean_len_after_replace(key);
                let (alive, _) = self.alive_after_remove(all_mask, key);
                return plan_take_place_masked(
                    &metas[..n],
                    alive,
                    clean_len,
                    capacity_bytes,
                    need_bytes,
                    0,
                    |m| m.is_prepared && m.has_note && m.used < note.used,
                )
                .is_some();
            }
            self.clone()
                .make_room_for_prepared(capacity_bytes, need_bytes, key, version)
                .is_some()
        })
    }

    // Removes entries until `need_bytes` are free. Only entries that `may_go` can leave.
    fn take_place(
        &mut self,
        capacity_bytes: u64,
        need_bytes: u64,
        reserve: u64,
        may_go: impl Fn(&Self, &SnapshotStoreSlot) -> bool,
    ) -> Option<(u64, Vec<String>)> {
        Self::default().find_free_region(capacity_bytes, need_bytes, None)?;
        let mut removed = Vec::new();
        loop {
            let place = self
                .find_place(capacity_bytes, need_bytes, None, reserve)
                .or_else(|| self.find_free_region(capacity_bytes, need_bytes, None));
            if let Some(place) = place
                && self.has_entry()
            {
                return Some((place, removed));
            }
            let first = self
                .slots
                .iter()
                .filter(|slot| may_go(self, slot))
                .min_by_key(|slot| self.rank(slot))?;
            let key = first.app_key.clone();
            self.remove(&key);
            removed.push(key);
        }
    }

    // The index has a place for one more entry with a long name, for the marks and for the note of each entry.
    fn has_entry(&self) -> bool {
        let bytes = |key: usize| slot_bytes(key) + program_note::bytes(key);
        let marks = CLEAN_MAGIC.len() + 2 + self.clean.len() * 8;
        let all = marks
            + self
                .slots
                .iter()
                .map(|slot| bytes(slot.app_key.len()))
                .sum::<usize>();
        self.slots.len() < OLD_STORE_SLOTS
            || (self.slots.len() < MAX_SNAPSHOT_STORE_SLOTS
                && all + bytes(MAX_KEY) <= SNAPSHOT_STORE_INDEX_BYTES - INDEX_HEAD - INDEX_TAIL)
    }

    /// Returns the retention [`SnapshotTier`] of `slot`.
    pub fn slot_tier(&self, slot: &SnapshotStoreSlot) -> SnapshotTier {
        SnapshotTier::classify(&slot.app_key, self.is_prepared(&slot.app_key))
    }

    /// Aggregates byte usage and slot counts across [`SnapshotTier::Base`],
    /// [`SnapshotTier::KeptApp`], and [`SnapshotTier::Prepared`] with zero heap allocation.
    pub fn usage_summary(&self) -> SnapshotStoreUsage {
        let mut summary = SnapshotStoreUsage::default();
        for slot in &self.slots {
            summary.total_bytes = summary.total_bytes.saturating_add(slot.byte_len);
            match self.slot_tier(slot) {
                SnapshotTier::Base => {
                    summary.base_bytes = summary.base_bytes.saturating_add(slot.byte_len);
                    summary.base_slots += 1;
                }
                SnapshotTier::KeptApp => {
                    summary.kept_bytes = summary.kept_bytes.saturating_add(slot.byte_len);
                    summary.kept_slots += 1;
                }
                SnapshotTier::Prepared => {
                    summary.prepared_bytes = summary.prepared_bytes.saturating_add(slot.byte_len);
                    summary.prepared_slots += 1;
                }
            }
        }
        summary
    }

    // The entry with the lowest rank leaves first (`Prepared` < `KeptApp` < `Base`); prefetch
    // pops from the back so stored containers (`Base`) warm first, then newest kept programs.
    fn rank(&self, slot: &SnapshotStoreSlot) -> (u8, u32, u64) {
        match self.slot_tier(slot) {
            SnapshotTier::Prepared => (
                0,
                self.note(&slot.app_key).map_or(0, |note| note.used),
                slot.generation,
            ),
            SnapshotTier::KeptApp => (1, 0, slot.generation),
            SnapshotTier::Base => (2, 0, slot.generation),
        }
    }

    /// See [`Self::held`].
    pub fn is_held(&self, key: &str) -> bool {
        self.held.iter().any(|held| held == key)
    }

    pub fn note(&self, key: &str) -> Option<&ProgramNote> {
        self.notes.iter().find(|note| note.key == key)
    }

    /// The entry of `key` has the program before its first use.
    pub fn is_prepared(&self, key: &str) -> bool {
        self.note(key).is_some_and(|note| note.prepared)
    }

    /// Removes the entry of `key`. Returns false when it has none.
    pub fn remove(&mut self, key: &str) -> bool {
        let before = self.slots.len();
        self.slots.retain(|slot| slot.app_key != key);
        self.held.retain(|held| held != key);
        if let Some(note) = self.notes.iter_mut().find(|note| note.key == key) {
            note.prepared = false;
        }
        self.slots.len() < before
    }

    // Like [`Self::remove`] before a new copy of `key`. The chunks of a copy reach the disk before its
    // entry. A copy that never ends leaves them there, so the program is not clean from now on.
    fn replace(&mut self, key: &str) {
        self.remove(key);
        let mark = crate::kept_memory::mark(key);
        self.clean.retain(|clean| *clean != mark);
    }

    /// Adds the entry of a finished copy as the newest one.
    pub fn add(&mut self, slot: SnapshotStoreSlot) {
        self.add_copy(slot, 0, false);
    }

    /// `version`: see [`SnapshotImage::version`]. `prepared`: nobody used the program yet. The older copy of the
    /// same program leaves in the same step.
    pub fn add_copy(&mut self, mut slot: SnapshotStoreSlot, version: u64, prepared: bool) {
        slot.generation = self.slots.iter().map(|s| s.generation).max().unwrap_or(0) + 1;
        self.slots.retain(|s| s.app_key != slot.app_key);
        if version != 0 || self.note(&slot.app_key).is_some() {
            program_note::change(&mut self.notes, &slot.app_key, |note| {
                (note.version, note.prepared, note.refused) = (version, prepared, 0);
                note.mib = slot.byte_len.div_ceil(1 << 20) as u32;
            });
        }
        self.slots.push(slot);
    }

    /// The store has a copy of this version. An older CranOS wrote no version, and the start decides then.
    pub fn has_version(&self, key: &str, version: u64) -> bool {
        self.slots.iter().any(|slot| slot.app_key == key)
            && self
                .note(key)
                .is_none_or(|note| note.version == version || note.version == 0)
    }

    /// Returns true when the disk can have old memory of a program without copies.
    pub fn needs_wipe(&self, rules: &Rules) -> bool {
        self.wiping
            || rules.off().iter().any(|mark| !self.clean.contains(mark))
            || rules
                .refused_systems()
                .iter()
                .any(|key| self.clean.contains(&system_mark(key)))
            || self.slots.iter().any(|slot| !rules.allows(&slot.app_key))
    }

    /// Removes the entries of the programs without copies. All free blocks can have old memory of these
    /// programs, because a removed or replaced copy leaves its blocks as they are. Returns the names of
    /// the removed entries, `None` when a wipe with these rules runs already.
    pub fn begin_wipe(&mut self, rules: &Rules) -> Option<Vec<String>> {
        let mut names = Vec::new();
        let mut any_refused = false;
        if self.slots.len() <= PLANNER_STACK_LIMIT {
            for slot in &mut self.slots {
                if !rules.allows(&slot.app_key) {
                    any_refused = true;
                }
            }
            let mut off = rules.off();
            off.truncate(MAX_CLEAN_MARKS);
            let is_refused_mark = |mark: &u64| {
                rules
                    .refused_systems()
                    .iter()
                    .any(|key| *mark == system_mark(key))
            };
            if self.wiping
                && !any_refused
                && off.iter().all(|mark| self.clean.contains(mark))
                && !self.clean.iter().any(is_refused_mark)
            {
                return None;
            }
            if any_refused {
                self.slots.retain_mut(|slot| {
                    if !rules.allows(&slot.app_key) {
                        names.push(core::mem::take(&mut slot.app_key));
                        false
                    } else {
                        true
                    }
                });
                if !self.held.is_empty() {
                    self.held.retain(|held| !names.iter().any(|n| n == held));
                }
                for note in &mut self.notes {
                    if note.prepared && names.iter().any(|n| n == &note.key) {
                        note.prepared = false;
                    }
                }
            }
            let mut sys_marks = [0u64; MAX_SNAPSHOT_STORE_SLOTS];
            let mut sys_len = 0usize;
            if !self.clean.is_empty() {
                for slot in &self.slots {
                    if slot.app_key.starts_with("base:") {
                        let mark = system_mark(&slot.app_key);
                        if self.clean.contains(&mark) && sys_len < sys_marks.len() {
                            sys_marks[sys_len] = mark;
                            sys_len += 1;
                        }
                    }
                }
            }
            off.truncate(MAX_CLEAN_MARKS - sys_len);
            self.clean = off;
            self.clean.extend_from_slice(&sys_marks[..sys_len]);
            self.wiping = true;
            return Some(names);
        }
        for slot in &self.slots {
            if !rules.allows(&slot.app_key) {
                names.push(slot.app_key.clone());
            }
        }
        let mut off = rules.off();
        off.truncate(MAX_CLEAN_MARKS);
        let is_refused_mark = |mark: &u64| {
            rules
                .refused_systems()
                .iter()
                .any(|key| *mark == system_mark(key))
        };
        if self.wiping
            && names.is_empty()
            && off.iter().all(|mark| self.clean.contains(mark))
            && !self.clean.iter().any(is_refused_mark)
        {
            return None;
        }
        for name in &names {
            self.remove(name);
        }
        // The wipe reaches the old blocks of an allowed system too, but its entry stays.
        let mut sys_marks = [0u64; MAX_SNAPSHOT_STORE_SLOTS];
        let mut sys_len = 0usize;
        if !self.clean.is_empty() {
            for slot in &self.slots {
                if slot.app_key.starts_with("base:") {
                    let mark = system_mark(&slot.app_key);
                    if self.clean.contains(&mark) && sys_len < sys_marks.len() {
                        sys_marks[sys_len] = mark;
                        sys_len += 1;
                    }
                }
            }
        }
        off.truncate(MAX_CLEAN_MARKS - sys_len);
        self.clean = off;
        self.clean.extend_from_slice(&sys_marks[..sys_len]);
        self.wiping = true;
        Some(names)
    }

    /// Returns the place and the length of the next free blocks at `from` or behind it.
    pub fn next_free(&self, capacity_bytes: u64, from: u64, most: u64) -> Option<(u64, u64)> {
        const BLOCK: u64 = DISK_SNAPSHOT_ALIGN as u64;
        let end = |slot: &SnapshotStoreSlot| {
            slot.offset
                .saturating_add(slot.byte_len)
                .div_ceil(BLOCK)
                .saturating_mul(BLOCK)
        };
        let mut at = from.max(Self::DATA_BASE_OFFSET);
        if self.slots.len() <= PLANNER_STACK_LIMIT {
            let n = self.slots.len();
            let mut spans = [(0u64, 0u64); PLANNER_STACK_LIMIT];
            for (i, slot) in self.slots.iter().enumerate() {
                spans[i] = (slot.offset, end(slot));
            }
            spans[..n].sort_unstable_by_key(|&(start, _)| start);
            let mut next = None;
            for &(start, slot_end) in &spans[..n] {
                if start <= at {
                    if slot_end > at {
                        at = slot_end;
                    }
                } else {
                    next = Some(start);
                    break;
                }
            }
            let len = next
                .unwrap_or(capacity_bytes)
                .min(capacity_bytes)
                .saturating_sub(at)
                .min(most);
            return (len > 0).then_some((at, len));
        }
        while let Some(slot) = self
            .slots
            .iter()
            .find(|slot| slot.offset <= at && at < end(slot))
        {
            at = end(slot);
        }
        let next = self
            .slots
            .iter()
            .map(|slot| slot.offset)
            .filter(|&offset| offset > at)
            .min();
        let len = next
            .unwrap_or(capacity_bytes)
            .min(capacity_bytes)
            .saturating_sub(at)
            .min(most);
        (len > 0).then_some((at, len))
    }
}

/// A guest needs the memory of a closed program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryNeed {
    /// The copy with this number leaves the RAM.
    Take(usize),
    /// A copy is on the disk soon.
    Wait,
    /// No copy can leave the RAM.
    Nothing,
}

/// `copies` has the time until each copy is on the disk, the oldest copy first. A copy on the disk has
/// zero. A copy without a place on a disk has none, and it stays for a new guest. Its program would
/// start new. Without `patience_ns` a running guest needs the memory at once, or it ends.
pub fn memory_of_closed_programs(copies: &[Option<u64>], patience_ns: Option<u64>) -> MemoryNeed {
    if let Some(saved) = copies.iter().position(|left| *left == Some(0)) {
        return MemoryNeed::Take(saved);
    }
    match patience_ns {
        Some(patience) if copies.iter().flatten().any(|left| *left <= patience) => MemoryNeed::Wait,
        None if !copies.is_empty() => MemoryNeed::Take(0),
        _ => MemoryNeed::Nothing,
    }
}

// The index has this mark while its blocks can hold the system `key`. It stands beside the marks of
// [`crate::kept_memory::mark`], which say the opposite about a program.
fn system_mark(key: &str) -> u64 {
    let mut h = Sha256::new();
    h.update(b"used ");
    h.update(key.as_bytes());
    h.finalize()
        .first_chunk()
        .map_or(0, |bytes| u64::from_le_bytes(*bytes))
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

const MAX_KEY: usize = 128;
// The start of the index before the entries.
const INDEX_HEAD: usize = 24;
// The start of the notes, the length of the later entries and the hash.
const INDEX_TAIL: usize = 5 + 2 + 32;

const fn slot_bytes(key_len: usize) -> usize {
    2 + key_len + 5 * 8 + 2 * 4 + 1
}

fn write_slot_slice(
    dst: &mut [u8],
    pos: &mut usize,
    slot: &SnapshotStoreSlot,
) -> Result<(), &'static str> {
    if slot.app_key.is_empty() || slot.app_key.len() > MAX_KEY {
        return Err("invalid snapshot store slot key");
    }
    let key = slot.app_key.as_bytes();
    let total = slot_bytes(key.len());
    let slice = dst
        .get_mut(*pos..*pos + total)
        .ok_or("snapshot store index exceeds 4 KiB")?;
    slice[0..2].copy_from_slice(&(key.len() as u16).to_le_bytes());
    slice[2..2 + key.len()].copy_from_slice(key);
    let mut off = 2 + key.len();
    for number in [
        slot.offset,
        slot.byte_len,
        slot.image_size,
        slot.home_write_seq,
        slot.generation,
    ] {
        slice[off..off + 8].copy_from_slice(&number.to_le_bytes());
        off += 8;
    }
    slice[off..off + 4].copy_from_slice(&slot.mem_mib.to_le_bytes());
    slice[off + 4..off + 8].copy_from_slice(&slot.chunk_count.to_le_bytes());
    slice[off + 8] = slot.vcpu_count;
    *pos += total;
    Ok(())
}

fn rd_slot_into(
    bytes: &[u8],
    pos: &mut usize,
    dst: &mut SnapshotStoreSlot,
) -> Result<(), &'static str> {
    let len = rd_u16(bytes, pos)? as usize;
    if len == 0 || len > MAX_KEY || bytes.len() < *pos + slot_bytes(len) - 2 {
        return Err("invalid snapshot store slot");
    }
    let key = core::str::from_utf8(&bytes[*pos..*pos + len]).map_err(|_| "non-utf8 slot key")?;
    *pos += len;
    let rec = &bytes[*pos..*pos + 49];
    *pos += 49;
    dst.app_key.clear();
    dst.app_key.push_str(key);
    dst.offset = le_u64(&rec[0..8]);
    dst.byte_len = le_u64(&rec[8..16]);
    dst.image_size = le_u64(&rec[16..24]);
    dst.home_write_seq = le_u64(&rec[24..32]);
    dst.generation = le_u64(&rec[32..40]);
    dst.mem_mib = le_u32(&rec[40..44]);
    dst.chunk_count = le_u32(&rec[44..48]);
    dst.vcpu_count = rec[48];
    Ok(())
}

// Validates and appends later entries stored before the index notes into `slots` starting at
// `*slot_len` (reusing existing slot `app_key` capacities), returning the note slice.
fn append_later_slots_reusing<'a>(
    rest: &'a [u8],
    slots: &mut Vec<SnapshotStoreSlot>,
    slot_len: &mut usize,
) -> Option<&'a [u8]> {
    let (rest, len) = rest.split_last_chunk()?;
    let (notes, later) =
        rest.split_at_checked(rest.len().checked_sub(u16::from_le_bytes(*len).into())?)?;
    if later.is_empty() {
        return None;
    }
    let (mut count, mut pos) = (0usize, 0usize);
    while pos < later.len() {
        let len = rd_u16(later, &mut pos).ok()? as usize;
        if len == 0 || len > MAX_KEY || later.len() < pos + slot_bytes(len) - 2 {
            return None;
        }
        core::str::from_utf8(&later[pos..pos + len]).ok()?;
        pos += slot_bytes(len) - 2;
        count += 1;
    }
    let target_total = (*slot_len + count).min(MAX_SNAPSHOT_STORE_SLOTS);
    if slots.capacity() < target_total {
        slots.reserve(target_total - slots.len());
    }
    let mut pos = 0usize;
    while pos < later.len() && *slot_len < MAX_SNAPSHOT_STORE_SLOTS {
        if let Some(dst) = slots.get_mut(*slot_len) {
            rd_slot_into(later, &mut pos, dst).ok()?;
        } else {
            let mut slot = SnapshotStoreSlot::default();
            rd_slot_into(later, &mut pos, &mut slot).ok()?;
            slots.push(slot);
        }
        *slot_len += 1;
    }
    Some(notes)
}

/// Encodes one 4096-byte `CRANIDX1` bank directly into `page` reusing `notes_scratch` with zero
/// steady-state heap allocations and without returning a 4 KiB array by value.
pub fn encode_store_index_into(
    idx: &SnapshotStoreIndex,
    page: &mut [u8; SNAPSHOT_STORE_INDEX_BYTES],
    notes_scratch: &mut Vec<u8>,
) -> Result<(), &'static str> {
    if idx.slots.len() > MAX_SNAPSHOT_STORE_SLOTS {
        return Err("too many snapshot store slots");
    }
    let (first, later) = idx.slots.split_at(idx.slots.len().min(OLD_STORE_SLOTS));
    let body_end = SNAPSHOT_STORE_INDEX_BYTES - 32;

    let mut head_end = 24usize;
    for slot in first {
        if slot.app_key.is_empty() || slot.app_key.len() > MAX_KEY {
            return Err("invalid snapshot store slot key");
        }
        head_end = head_end
            .checked_add(slot_bytes(slot.app_key.len()))
            .filter(|&n| n <= body_end)
            .ok_or("snapshot store index exceeds 4 KiB")?;
    }
    let clean_count = if idx.wiping || !idx.clean.is_empty() {
        let c = idx.clean.len().min(MAX_CLEAN_MARKS);
        let clean_bytes = CLEAN_MAGIC.len() + 2 + c * 8;
        head_end = head_end
            .checked_add(clean_bytes)
            .filter(|&n| n <= body_end)
            .ok_or("snapshot store index exceeds 4 KiB")?;
        Some(c)
    } else {
        None
    };

    let mut tail_payload_len = 0usize;
    for slot in later {
        if slot.app_key.is_empty() || slot.app_key.len() > MAX_KEY {
            return Err("invalid snapshot store slot key");
        }
        tail_payload_len = tail_payload_len
            .checked_add(slot_bytes(slot.app_key.len()))
            .ok_or("snapshot store index exceeds 4 KiB")?;
    }
    let tail_total = tail_payload_len + 2;
    let at = body_end
        .checked_sub(tail_total)
        .filter(|&at| at >= head_end)
        .ok_or("snapshot store index exceeds 4 KiB")?;

    let mut pos = 0usize;
    page[pos..pos + 8].copy_from_slice(SNAPSHOT_STORE_INDEX_MAGIC);
    page[pos + 8..pos + 12].copy_from_slice(&1u32.to_le_bytes());
    page[pos + 12..pos + 16].copy_from_slice(&(first.len() as u32).to_le_bytes());
    page[pos + 16..pos + 24].copy_from_slice(&idx.seq.to_le_bytes());
    pos += 24;

    for slot in first {
        write_slot_slice(&mut page[..body_end], &mut pos, slot)?;
    }

    // An older CranOS ignores the bytes behind the entries and does not write them again. The wipe then
    // begins anew.
    if let Some(count) = clean_count {
        let clean_bytes = CLEAN_MAGIC.len() + 2 + count * 8;
        let dst = &mut page[pos..pos + clean_bytes];
        dst[..CLEAN_MAGIC.len()].copy_from_slice(CLEAN_MAGIC);
        dst[CLEAN_MAGIC.len()] = u8::from(idx.wiping);
        dst[CLEAN_MAGIC.len() + 1] = count as u8;
        for (slot_out, &mark) in dst[CLEAN_MAGIC.len() + 2..]
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(idx.clean.iter().take(MAX_CLEAN_MARKS))
        {
            *slot_out = mark.to_le_bytes();
        }
        pos += clean_bytes;
    }

    let gap_start = if !idx.notes.is_empty() {
        program_note::encode_into(&idx.notes, at - pos, notes_scratch);
        page[pos..pos + notes_scratch.len()].copy_from_slice(notes_scratch);
        pos + notes_scratch.len()
    } else {
        pos
    };
    if gap_start < at {
        page[gap_start..at].fill(0);
    }

    let mut tail_pos = at;
    for slot in later {
        write_slot_slice(&mut page[..body_end - 2], &mut tail_pos, slot)?;
    }
    page[body_end - 2..body_end].copy_from_slice(&(tail_payload_len as u16).to_le_bytes());

    let digest = Sha256::digest(&page[..body_end]);
    page[body_end..].copy_from_slice(&digest);
    Ok(())
}

/// Encodes one bank reusing caller-provided `notes_scratch` for zero steady-state allocations.
pub fn encode_store_index_with_scratch(
    idx: &SnapshotStoreIndex,
    notes_scratch: &mut Vec<u8>,
) -> Result<[u8; SNAPSHOT_STORE_INDEX_BYTES], &'static str> {
    let mut page = [0u8; SNAPSHOT_STORE_INDEX_BYTES];
    encode_store_index_into(idx, &mut page, notes_scratch)?;
    Ok(page)
}

/// Encodes one bank: the first entries, the notes, then the later entries at the end before the hash.
pub fn encode_store_index(
    idx: &SnapshotStoreIndex,
) -> Result<[u8; SNAPSHOT_STORE_INDEX_BYTES], &'static str> {
    let mut notes_scratch = Vec::new();
    encode_store_index_with_scratch(idx, &mut notes_scratch)
}

/// Verifies and decodes one 4096-byte `CRANIDX1` bank directly into `out`, reusing existing slot,
/// clean-mark, and note capacities for zero steady-state heap allocations.
pub fn decode_store_index_into(
    bytes: &[u8],
    out: &mut SnapshotStoreIndex,
) -> Result<(), &'static str> {
    if bytes.len() < SNAPSHOT_STORE_INDEX_BYTES {
        return Err("snapshot store index too short");
    }
    let (page, hash) =
        bytes[..SNAPSHOT_STORE_INDEX_BYTES].split_at(SNAPSHOT_STORE_INDEX_BYTES - 32);
    if Sha256::digest(page).as_slice() != hash {
        return Err("snapshot store index SHA-256 mismatch");
    }
    if &page[0..8] != SNAPSHOT_STORE_INDEX_MAGIC {
        return Err("bad snapshot store index magic");
    }
    let mut pos = 8usize;
    if rd_u32(page, &mut pos)? != 1 {
        return Err("unsupported snapshot store index version");
    }
    let count = rd_u32(page, &mut pos)? as usize;
    if count > OLD_STORE_SLOTS {
        return Err("too many snapshot store slots");
    }
    let seq = rd_u64(page, &mut pos)?;
    if out.slots.capacity() < count {
        out.slots.reserve(count - out.slots.len());
    }
    let mut slot_len = 0usize;
    for _ in 0..count {
        if let Some(dst) = out.slots.get_mut(slot_len) {
            rd_slot_into(page, &mut pos, dst)?;
        } else {
            let mut slot = SnapshotStoreSlot::default();
            rd_slot_into(page, &mut pos, &mut slot)?;
            out.slots.push(slot);
        }
        slot_len += 1;
    }
    // The notes of an older CranOS can reach the end of the page. Then no later entries stand there.
    let rest = &page[pos..];
    let rest = append_later_slots_reusing(rest, &mut out.slots, &mut slot_len).unwrap_or(rest);
    out.slots.truncate(slot_len.min(MAX_SNAPSHOT_STORE_SLOTS));
    let (wiping, notes) = clean_marks_into(rest, &mut out.clean).unwrap_or_else(|| {
        out.clean.clear();
        (false, rest)
    });
    out.seq = seq;
    out.wiping = wiping;
    program_note::decode_into(notes, &mut out.notes);
    out.held.clear();
    Ok(())
}

/// Verifies and decodes one 4096-byte `CRANIDX1` bank.
pub fn decode_store_index(bytes: &[u8]) -> Result<SnapshotStoreIndex, &'static str> {
    let mut out = SnapshotStoreIndex::default();
    decode_store_index_into(bytes, &mut out)?;
    Ok(out)
}

// Reads the marks at the start of `rest` into `marks_out` and returns `(wiping, remaining)`.
fn clean_marks_into<'a>(rest: &'a [u8], marks_out: &mut Vec<u64>) -> Option<(bool, &'a [u8])> {
    let (head, rest) = rest.strip_prefix(CLEAN_MAGIC)?.split_first_chunk::<2>()?;
    let count = head[1] as usize;
    let (marks_raw, rest) = rest.split_at_checked(count * 8)?;
    marks_out.clear();
    marks_out.reserve(count);
    for chunk in marks_raw.as_chunks::<8>().0 {
        marks_out.push(le_u64(chunk));
    }
    Some((head[0] != 0, rest))
}

/// Selects the valid bank with the higher `seq`. A new store has no valid bank. The caller must
/// have read both banks from the disk: a bank without an answer can hold the newest index.
pub fn newest_store_index(banks: &[[u8; SNAPSHOT_STORE_INDEX_BYTES]; 2]) -> SnapshotStoreIndex {
    banks
        .iter()
        .filter_map(|bank| decode_store_index(bank).ok())
        .max_by_key(|index| index.seq)
        .unwrap_or_default()
}
