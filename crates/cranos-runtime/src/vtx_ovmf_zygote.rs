//! Pure-safe (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`) Intel VT-x Phase 18 persistent
//! multi-vCPU EDK2 `OVMF.4m.fd` Zygote snapshot (`CRNVTXW2`), zero-allocation header/page-stream
//! verification, `win_agent_proto` authenticated wire exchange, and dual-clone CoW UEFI guest
//! image (`\EFI\BOOT\BOOTX64.EFI`).
//!
//! Completes the Intel VT-x Windows/UEFI container Zygote lifecycle:
//! 1. Boot unmodified 2-vCPU EDK2 `OVMF.4m.fd` (BSP + AP via `INIT-SIPI-SIPI` on simultaneous
//!    physical Intel cores) through `SEC -> PEI -> DXE -> BDS -> NvmExpressDxe -> FatDxe ->
//!    \EFI\BOOT\BOOTX64.EFI`.
//! 2. Authenticate over `win_agent_proto` (`Hello` / `HelloAck` / `SessionState`) and paint the
//!    Base Bochs VBE GOP banner.
//! 3. Persist the full 2-vCPU + Q35 devices + sparse LZ4-compressed RAM & LFB state into
//!    `CRNVTXW2` (SHA-256 + IEEE CRC32 authenticated), destroy the live VM to `0 B`, and
//!    cold-reload the template directly from `CRNVTXW2` with zero firmware reboot.
//! 4. Fork two isolated sub-millisecond CoW clones (`Clone A` & `Clone B`) from the reloaded
//!    template, driving distinct `win_agent_proto` `LaunchApp` / `LaunchResult` / `WinFrame`
//!    (`RleBgra`), xHCI HID pointer coordinates, E1000 Ethernet frames, isolated NVMe sector
//!    writes, and distinct GOP framebuffers while proving strict Base/Clone A/Clone B isolation.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use lz4_flex::block::{
    CompressTable, compress_into_with_table, decompress_into, get_maximum_output_size,
};
use sha2::{Digest, Sha256};

use crate::npt_plan::PAGE_4K;
use crate::virtual_e1000::VirtualE1000;
use crate::virtual_nvme::VirtualNvme;
use crate::virtual_pci::VirtualPciBus;
use crate::virtual_xhci::VirtualXhci;
use crate::vlapic::VlapicState;
use crate::vtx_mmio::{VtxGuestSnapshot, crc32_ieee};
use crate::vtx_ovmf_platform::{
    EFI_SYSTEM_TABLE_SIGNATURE, VTX_OVMF_DEBUGCON_PORT, VTX_PLAT_PE_ENTRY_GPA,
    VTX_PLAT_PE_ENTRY_RVA, VTX_PLAT_PE_IMAGE_BASE, VTX_UEFI_BOOTX64_BYTES, VTX_UEFI_BOOTX64_LBA,
    VtxShadowMtrrs, VtxUefiBootDisk,
};
use crate::vtx_pci_smp_linux::{VTX_PCI_MSI_CAP_OFF, VTX_PCIE_ECAM_BASE, VtxPciEcam};
use crate::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use crate::vtx_uefi_ovmf::{
    VTX_UEFI_NVME_ACQ_GPA, VTX_UEFI_NVME_ASQ_GPA, VTX_UEFI_NVME_BAR0_GPA, VTX_UEFI_NVME_BDF,
    VTX_UEFI_NVME_IOCQ1_GPA, VTX_UEFI_NVME_IOSQ1_GPA, VTX_UEFI_NVME_MSI_VECTOR, VTX_UEFI_ROM_GPA,
    VTX_UEFI_ROM_SIZE, VTX_UEFI_STAGE32_MARKER, VTX_UEFI_STAGE64_MARKER,
};
use crate::win_agent_proto::{
    AGENT_PROTO_VERSION, AGENT_STREAM_MAGIC, AgentFrame, AgentStreamDecoder, CAP_HOST_FILE_GRANTS,
    CAP_LAUNCH_APP, CAP_MULTIWINDOW_V2, CAP_TRUSTED_GUEST_SESSION, FIRST_PROOF_HOST_CAPS,
    FrameEncoding, GuestSessionState, LaunchOutcome, MSG_HELLO_ACK, MSG_LAUNCH_APP, StreamError,
    decode_frame_to_rgba8_into,
};
use crate::win_platform::{BochsVbe, Ps2Controller, VirtualCmos};
use crate::win_snapshot::{BinReader, BinWriter};

// ============================================================================
// Constants & Hypercall ABI
// ============================================================================

/// Magic header for persistent multi-vCPU Intel VT-x OVMF/UEFI Zygote bundles (`"CRNVTXW2"`).
pub const CRNVTXW2_MAGIC: [u8; 8] = *b"CRNVTXW2";
/// Format version for `CRNVTXW2`.
pub const CRNVTXW2_VERSION: u32 = 1;
/// Fixed header length in bytes (`64` bytes, ending with 4-byte header CRC32).
pub const CRNVTXW2_HEADER_BYTES: usize = 64;
/// Fixed trailer length in bytes (`32` B SHA-256 + `4` B IEEE CRC32).
pub const CRNVTXW2_TRAILER_BYTES: usize = 36;
/// Bundle flag bit 0: LZ4 per-page compression enabled.
pub const CRNVTXW2_FLAG_LZ4: u32 = 1 << 0;
/// Bundle flag bit 1: captured from real unmodified EDK2 `OVMF.4m.fd` boot.
pub const CRNVTXW2_FLAG_REAL_OVMF: u32 = 1 << 1;
/// Maximum vCPUs supported inside one `CRNVTXW2` bundle.
pub const CRNVTXW2_MAX_VCPUS: u32 = 8;
/// Maximum total metadata blob size accepted fail-closed (`4 MiB`).
pub const CRNVTXW2_MAX_META_BYTES: usize = 4 * 1024 * 1024;

/// EFI Boot Services header signature (`"BOOT SERV"`).
pub const EFI_BOOT_SERVICES_SIGNATURE: u64 = 0x5652_4553_544F_4F42;

/// Hypercall `RAX`: Base `BOOTX64.EFI` sends `win_agent_proto` `Hello` (`RDI = wire_gpa`,
/// `RSI = wire_len`); host validates & writes `HelloAck` + `SessionState`, returning
/// `RAX = reply_len`, `RDX = active_bochs_fb_gpa`, `RSI = active_vbe_width`.
pub const VTX_ZYG2_VMCALL_AGENT_HANDSHAKE: u64 = 0x5545_0020;
/// Hypercall `RAX`: Base `BOOTX64.EFI` ready for persistent `CRNVTXW2` checkpoint
/// (`RDI = work_buf_gpa`, `RSI = bochs_fb_gpa`).
pub const VTX_ZYG2_VMCALL_CHECKPOINT: u64 = 0x5545_0021;
/// Hypercall `RAX`: Forked clone requests `win_agent_proto` `LaunchApp` + device activity
/// (`RDI = wire_gpa`, `RSI = clone_id`); host writes `LaunchApp` frame into `wire_gpa` and
/// returns `RAX = launch_len`, `RDI = req_id`, `RSI = run_id`.
pub const VTX_ZYG2_VMCALL_CLONE_LAUNCH: u64 = 0x5545_0022;
/// Hypercall `RAX`: Forked clone completed `LaunchResult` + `WinFrame` + GOP paint
/// (`RDI = wire_gpa`, `RSI = reply_len`).
pub const VTX_ZYG2_VMCALL_CLONE_DONE: u64 = 0x5545_0023;

/// Base guest RAM sentinel written at `[work_buf + 0x00]` before `CRNVTXW2` checkpoint.
pub const VTX_ZYG2_BASE_SENTINEL: u64 = 0x5A59_5732_0000_0001;
/// Fallback work buffer GPA used when booted by the self-hosted PE32+ ROM (`RDX == 0`).
pub const VTX_ZYG2_FALLBACK_WORK_GPA: u64 = 0x0010_0000;
/// Clone A identifier (`1`).
pub const VTX_ZYG2_CLONE_A_ID: u64 = 1;
/// Clone B identifier (`2`).
pub const VTX_ZYG2_CLONE_B_ID: u64 = 2;
/// Shared virtual NVMe LBA written independently by Clone A and Clone B to prove disk isolation.
pub const VTX_ZYG2_CLONE_NVME_LBA: u64 = 2100;
/// Clone A NVMe sector magic written to LBA `2100`.
pub const VTX_ZYG2_CLONE_A_NVME_MAGIC: u64 = 0x434C_4F4E_4541_0001;
/// Clone B NVMe sector magic written to LBA `2100`.
pub const VTX_ZYG2_CLONE_B_NVME_MAGIC: u64 = 0x434C_4F4E_4542_0002;
/// Clone A authenticated E1000 Ethernet tag.
pub const VTX_ZYG2_CLONE_A_ETH_TAG: u32 = 0xA11A_0001;
/// Clone B authenticated E1000 Ethernet tag.
pub const VTX_ZYG2_CLONE_B_ETH_TAG: u32 = 0xB22B_0002;
/// Authenticated `win_agent_proto` Base `Hello` session ID.
pub const VTX_ZYG2_AGENT_SESSION_ID: u32 = 1;
/// Authenticated `win_agent_proto` Base `Hello` user SID hash.
pub const VTX_ZYG2_AGENT_SID_HASH: u64 = 0x51D0_2026_0018_0001;
/// Authenticated `win_agent_proto` Base `Hello` boot nonce.
pub const VTX_ZYG2_AGENT_BOOT_NONCE: u64 = 0xB007_0018_CAFE_0001;
/// Authenticated `win_agent_proto` host `HelloAck` generation number.
pub const VTX_ZYG2_AGENT_GEN: u64 = 0x0018_0001;

/// Base GOP banner pixel color (midnight blue, XRGB8888).
pub const VTX_ZYG2_BASE_GOP_COLOR: u32 = 0x001E_3A8A;
/// Clone A GOP banner pixel color (emerald, XRGB8888).
pub const VTX_ZYG2_CLONE_A_GOP_COLOR: u32 = 0x0010_B981;
/// Clone B GOP banner pixel color (violet, XRGB8888).
pub const VTX_ZYG2_CLONE_B_GOP_COLOR: u32 = 0x008B_5CF6;

/// Expected `WinFrame` width & height emitted by each clone in `RleBgra`.
pub const VTX_ZYG2_WIN_FRAME_DIM: u32 = 16;

// ============================================================================
// Persistent `CRNVTXW2` Bundle Header, Zero-Alloc Verifier & Sparse Page Stream
// ============================================================================

/// Error returned when validating or decoding a `CRNVTXW2` bundle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Crnvtxw2Error {
    TooShort,
    BadMagic,
    UnsupportedVersion(u32),
    InvalidFlags(u32),
    InvalidVcpuCount(u32),
    HeaderCrcMismatch { expected: u32, actual: u32 },
    PayloadCrcMismatch { expected: u32, actual: u32 },
    Sha256Mismatch,
    MisalignedRegion,
    MetaTooLarge,
    CorruptMeta(&'static str),
    CorruptPageStream,
    RegionSizeMismatch { expected: u64, actual: u64 },
}

/// Validated 64-byte header parsed from a `CRNVTXW2` bundle with zero heap allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crnvtxw2Header {
    pub version: u32,
    pub flags: u32,
    pub vcpu_count: u32,
    pub stored_ram_pages: u32,
    pub stored_fb_pages: u32,
    pub meta_blob_len: u32,
    pub ram_bytes: u64,
    pub fb_bytes: u64,
    pub total_ram_pages: u32,
    pub total_fb_pages: u32,
    pub header_crc32: u32,
}

impl Crnvtxw2Header {
    /// Returns `true` when this bundle was captured from a real unmodified EDK2 `OVMF.4m.fd` boot.
    pub const fn is_real_ovmf(&self) -> bool {
        (self.flags & CRNVTXW2_FLAG_REAL_OVMF) != 0
    }
}

/// Validates a `CRNVTXW2` bundle's magic, 64-byte header CRC32, full-bundle IEEE CRC32,
/// alignment, and metadata framing bounds with **strictly zero heap allocations**.
pub fn verify_crnvtxw2_header_noalloc(blob: &[u8]) -> Result<Crnvtxw2Header, Crnvtxw2Error> {
    if blob.len() < CRNVTXW2_HEADER_BYTES + CRNVTXW2_TRAILER_BYTES {
        return Err(Crnvtxw2Error::TooShort);
    }
    if blob[0..8] != CRNVTXW2_MAGIC {
        return Err(Crnvtxw2Error::BadMagic);
    }
    let u32_at = |o: usize| u32::from_le_bytes([blob[o], blob[o + 1], blob[o + 2], blob[o + 3]]);
    let u64_at = |o: usize| {
        u64::from_le_bytes([
            blob[o],
            blob[o + 1],
            blob[o + 2],
            blob[o + 3],
            blob[o + 4],
            blob[o + 5],
            blob[o + 6],
            blob[o + 7],
        ])
    };

    let expected_hcrc = u32_at(60);
    let actual_hcrc = crc32_ieee(&blob[0..60]);
    if expected_hcrc != actual_hcrc {
        return Err(Crnvtxw2Error::HeaderCrcMismatch {
            expected: expected_hcrc,
            actual: actual_hcrc,
        });
    }

    let crc_off = blob.len() - 4;
    let expected_crc = u32_at(crc_off);
    let actual_crc = crc32_ieee(&blob[..crc_off]);
    if expected_crc != actual_crc {
        return Err(Crnvtxw2Error::PayloadCrcMismatch {
            expected: expected_crc,
            actual: actual_crc,
        });
    }

    let version = u32_at(8);
    if version != CRNVTXW2_VERSION {
        return Err(Crnvtxw2Error::UnsupportedVersion(version));
    }
    let flags = u32_at(12);
    let allowed_flags = CRNVTXW2_FLAG_LZ4 | CRNVTXW2_FLAG_REAL_OVMF;
    if (flags & !allowed_flags) != 0 || (flags & CRNVTXW2_FLAG_LZ4) == 0 {
        return Err(Crnvtxw2Error::InvalidFlags(flags));
    }
    let vcpu_count = u32_at(16);
    if vcpu_count == 0 || vcpu_count > CRNVTXW2_MAX_VCPUS {
        return Err(Crnvtxw2Error::InvalidVcpuCount(vcpu_count));
    }
    let stored_ram_pages = u32_at(20);
    let stored_fb_pages = u32_at(24);
    let meta_blob_len = u32_at(28);
    let ram_bytes = u64_at(32);
    let fb_bytes = u64_at(40);
    let total_ram_pages = u32_at(48);
    let total_fb_pages = u32_at(52);
    let reserved = u32_at(56);
    if reserved != 0 {
        return Err(Crnvtxw2Error::CorruptPageStream);
    }

    if ram_bytes == 0
        || !ram_bytes.is_multiple_of(PAGE_4K)
        || !fb_bytes.is_multiple_of(PAGE_4K)
        || (ram_bytes / PAGE_4K) != u64::from(total_ram_pages)
        || (fb_bytes / PAGE_4K) != u64::from(total_fb_pages)
        || stored_ram_pages > total_ram_pages
        || stored_fb_pages > total_fb_pages
    {
        return Err(Crnvtxw2Error::MisalignedRegion);
    }
    if (meta_blob_len as usize) > CRNVTXW2_MAX_META_BYTES {
        return Err(Crnvtxw2Error::MetaTooLarge);
    }
    let body_len = blob.len() - CRNVTXW2_HEADER_BYTES - CRNVTXW2_TRAILER_BYTES;
    if (meta_blob_len as usize) > body_len {
        return Err(Crnvtxw2Error::TooShort);
    }

    Ok(Crnvtxw2Header {
        version,
        flags,
        vcpu_count,
        stored_ram_pages,
        stored_fb_pages,
        meta_blob_len,
        ram_bytes,
        fb_bytes,
        total_ram_pages,
        total_fb_pages,
        header_crc32: expected_hcrc,
    })
}

/// One validated sparse 4 KiB page record yielded by [`Crnvtxw2SparsePageIter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crnvtxw2PageRecord<'a> {
    pub page_idx: u32,
    pub is_lz4: bool,
    pub payload: &'a [u8],
}

/// Zero-allocation iterator over a validated `CRNVTXW2` sparse page stream.
#[derive(Clone, Copy, Debug)]
pub struct Crnvtxw2SparsePageIter<'a> {
    rem_slice: &'a [u8],
    remaining_records: u32,
    total_pages: u32,
    prev_page_idx: Option<u32>,
}

impl<'a> Crnvtxw2SparsePageIter<'a> {
    /// Creates a sparse page iterator over `slice` expecting `count` strictly ascending records
    /// with `page_idx < total_pages`.
    pub const fn new(slice: &'a [u8], count: u32, total_pages: u32) -> Self {
        Self {
            rem_slice: slice,
            remaining_records: count,
            total_pages,
            prev_page_idx: None,
        }
    }

    /// Returns the unconsumed tail slice after finishing iteration.
    pub const fn remainder(&self) -> &'a [u8] {
        self.rem_slice
    }

    /// Advances by one sparse page record with zero heap allocations, failing closed on any
    /// truncation, non-monotonic index, invalid compression mode, or oversized payload.
    #[inline]
    pub fn next_record(&mut self) -> Result<Option<Crnvtxw2PageRecord<'a>>, Crnvtxw2Error> {
        if self.remaining_records == 0 {
            return Ok(None);
        }
        if self.rem_slice.len() < 7 {
            return Err(Crnvtxw2Error::CorruptPageStream);
        }
        let page_idx = u32::from_le_bytes([
            self.rem_slice[0],
            self.rem_slice[1],
            self.rem_slice[2],
            self.rem_slice[3],
        ]);
        let mode = self.rem_slice[4];
        let plen = u16::from_le_bytes([self.rem_slice[5], self.rem_slice[6]]) as usize;
        let page_sz = PAGE_4K as usize;
        if page_idx >= self.total_pages
            || self.prev_page_idx.is_some_and(|p| page_idx <= p)
            || (mode != 0 && mode != 1)
            || plen == 0
            || plen > page_sz
            || (mode == 0 && plen != page_sz)
            || self.rem_slice.len() < 7 + plen
        {
            return Err(Crnvtxw2Error::CorruptPageStream);
        }
        let payload = &self.rem_slice[7..7 + plen];
        self.rem_slice = &self.rem_slice[7 + plen..];
        self.prev_page_idx = Some(page_idx);
        self.remaining_records -= 1;
        Ok(Some(Crnvtxw2PageRecord {
            page_idx,
            is_lz4: mode == 1,
            payload,
        }))
    }
}

/// Serializable per-vCPU LAPIC + `IA32_APIC_BASE` + IRR snapshot for `CRNVTXW2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxLapicSavedState {
    pub apic_id: u8,
    pub apic_base: u64,
    pub irr: [u64; 4],
    pub lapic: VlapicState,
}

impl VtxLapicSavedState {
    pub(crate) fn encode_into(&self, w: &mut BinWriter) {
        w.put_u8(self.apic_id);
        w.put_u64(self.apic_base);
        for &word in &self.irr {
            w.put_u64(word);
        }
        w.put_bool(self.lapic.x2apic);
        w.put_u32(self.lapic.tpr);
        w.put_u32(self.lapic.ldr);
        w.put_u32(self.lapic.dfr);
        w.put_u32(self.lapic.svr);
        w.put_u32(self.lapic.icr_lo);
        w.put_u32(self.lapic.icr_hi);
        for &v in &self.lapic.lvt {
            w.put_u32(v);
        }
        w.put_u32(self.lapic.timer_init);
        w.put_u32(self.lapic.timer_dcr);
        w.put_u64(self.lapic.timer_remaining_tsc);
        w.put_u64(self.lapic.timer_period_tsc);
        for &word in &self.lapic.isr {
            w.put_u64(word);
        }
    }

    pub(crate) fn decode_from(r: &mut BinReader<'_>) -> Result<Self, &'static str> {
        let apic_id = r.take_u8()?;
        let apic_base = r.take_u64()?;
        let mut irr = [0u64; 4];
        for slot in &mut irr {
            *slot = r.take_u64()?;
        }
        let x2apic = r.take_bool()?;
        let tpr = r.take_u32()?;
        let ldr = r.take_u32()?;
        let dfr = r.take_u32()?;
        let svr = r.take_u32()?;
        let icr_lo = r.take_u32()?;
        let icr_hi = r.take_u32()?;
        let mut lvt = [0u32; 6];
        for slot in &mut lvt {
            *slot = r.take_u32()?;
        }
        let timer_init = r.take_u32()?;
        let timer_dcr = r.take_u32()?;
        let timer_remaining_tsc = r.take_u64()?;
        let timer_period_tsc = r.take_u64()?;
        let mut isr = [0u64; 4];
        for slot in &mut isr {
            *slot = r.take_u64()?;
        }
        Ok(Self {
            apic_id,
            apic_base,
            irr,
            lapic: VlapicState {
                x2apic,
                tpr,
                ldr,
                dfr,
                svr,
                icr_lo,
                icr_hi,
                lvt,
                timer_init,
                timer_dcr,
                timer_remaining_tsc,
                timer_period_tsc,
                isr,
            },
        })
    }
}

/// Complete multi-vCPU + Q35 platform metadata embedded inside a `CRNVTXW2` bundle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxOvmfZygoteMeta {
    pub vcpu_blobs: Vec<Vec<u8>>,
    pub lapic_states: Vec<VtxLapicSavedState>,
    pub pci_blob: Vec<u8>,
    pub nvme_blob: Vec<u8>,
    pub xhci_blob: Vec<u8>,
    pub e1000_blob: Vec<u8>,
    pub vbe_blob: Vec<u8>,
    pub ioapic_blob: Vec<u8>,
    pub hpet_blob: Vec<u8>,
    pub acpi_pm_blob: Vec<u8>,
    pub cmos_blob: Vec<u8>,
    pub fw_cfg_blob: Vec<u8>,
    pub ps2_blob: Vec<u8>,
    pub mtrrs_bytes: [u8; 224],
    pub bochs_fb_gpa: u64,
    pub work_buf_gpa: u64,
    pub agent_gen: u64,
    pub gop_frame_base_crc: u32,
    pub ovmf_real_boot: bool,
}

impl VtxOvmfZygoteMeta {
    /// Serializes every vCPU and device snapshot into a compact deterministic byte stream.
    pub fn encode(&self) -> Vec<u8> {
        let mut w = BinWriter::with_capacity(8192);
        w.put_u32(self.vcpu_blobs.len() as u32);
        for blob in &self.vcpu_blobs {
            w.put_bytes(blob);
        }
        w.put_u32(self.lapic_states.len() as u32);
        for st in &self.lapic_states {
            st.encode_into(&mut w);
        }
        w.put_bytes(&self.pci_blob);
        w.put_bytes(&self.nvme_blob);
        w.put_bytes(&self.xhci_blob);
        w.put_bytes(&self.e1000_blob);
        w.put_bytes(&self.vbe_blob);
        w.put_bytes(&self.ioapic_blob);
        w.put_bytes(&self.hpet_blob);
        w.put_bytes(&self.acpi_pm_blob);
        w.put_bytes(&self.cmos_blob);
        w.put_bytes(&self.fw_cfg_blob);
        w.put_bytes(&self.ps2_blob);
        w.put_raw(&self.mtrrs_bytes);
        w.put_u64(self.bochs_fb_gpa);
        w.put_u64(self.work_buf_gpa);
        w.put_u64(self.agent_gen);
        w.put_u32(self.gop_frame_base_crc);
        w.put_bool(self.ovmf_real_boot);
        w.into_vec()
    }

    /// Decodes and validates every nested `CRNVTXS1` and device snapshot fail-closed.
    pub fn decode(bytes: &[u8]) -> Result<Self, Crnvtxw2Error> {
        let mut r = BinReader::new(bytes);
        let vcpu_n = r.take_u32().map_err(Crnvtxw2Error::CorruptMeta)?;
        if vcpu_n == 0 || vcpu_n > CRNVTXW2_MAX_VCPUS {
            return Err(Crnvtxw2Error::InvalidVcpuCount(vcpu_n));
        }
        let mut vcpu_blobs = Vec::with_capacity(vcpu_n as usize);
        for _ in 0..vcpu_n {
            let b = r
                .take_bytes(CRNVTXW2_MAX_META_BYTES)
                .map_err(Crnvtxw2Error::CorruptMeta)?;
            VtxGuestSnapshot::decode(&b)
                .map_err(|_| Crnvtxw2Error::CorruptMeta("invalid CRNVTXS1 vCPU snapshot"))?;
            vcpu_blobs.push(b);
        }
        let lapic_n = r.take_u32().map_err(Crnvtxw2Error::CorruptMeta)?;
        if lapic_n != vcpu_n {
            return Err(Crnvtxw2Error::CorruptMeta(
                "lapic_states count != vcpu_blobs count",
            ));
        }
        let mut lapic_states = Vec::with_capacity(lapic_n as usize);
        for _ in 0..lapic_n {
            lapic_states
                .push(VtxLapicSavedState::decode_from(&mut r).map_err(Crnvtxw2Error::CorruptMeta)?);
        }
        let take = |rd: &mut BinReader<'_>| -> Result<Vec<u8>, Crnvtxw2Error> {
            rd.take_bytes(CRNVTXW2_MAX_META_BYTES)
                .map_err(Crnvtxw2Error::CorruptMeta)
        };
        let pci_blob = take(&mut r)?;
        let nvme_blob = take(&mut r)?;
        let xhci_blob = take(&mut r)?;
        let e1000_blob = take(&mut r)?;
        let vbe_blob = take(&mut r)?;
        let ioapic_blob = take(&mut r)?;
        let hpet_blob = take(&mut r)?;
        let acpi_pm_blob = take(&mut r)?;
        let cmos_blob = take(&mut r)?;
        let fw_cfg_blob = take(&mut r)?;
        let ps2_blob = take(&mut r)?;
        let mtrrs_bytes = r.take_array::<224>().map_err(Crnvtxw2Error::CorruptMeta)?;
        let bochs_fb_gpa = r.take_u64().map_err(Crnvtxw2Error::CorruptMeta)?;
        let work_buf_gpa = r.take_u64().map_err(Crnvtxw2Error::CorruptMeta)?;
        let agent_gen = r.take_u64().map_err(Crnvtxw2Error::CorruptMeta)?;
        let gop_frame_base_crc = r.take_u32().map_err(Crnvtxw2Error::CorruptMeta)?;
        let ovmf_real_boot = r.take_bool().map_err(Crnvtxw2Error::CorruptMeta)?;
        r.finish().map_err(Crnvtxw2Error::CorruptMeta)?;

        // Fail-closed structural validation of all key device snapshots.
        VirtualPciBus::decode_snapshot(&pci_blob).map_err(Crnvtxw2Error::CorruptMeta)?;
        VirtualNvme::decode_snapshot(&nvme_blob).map_err(Crnvtxw2Error::CorruptMeta)?;
        VirtualXhci::decode_snapshot(&xhci_blob).map_err(Crnvtxw2Error::CorruptMeta)?;
        VirtualE1000::decode_snapshot(&e1000_blob).map_err(Crnvtxw2Error::CorruptMeta)?;
        BochsVbe::decode_snapshot(&vbe_blob).map_err(Crnvtxw2Error::CorruptMeta)?;
        VirtualCmos::decode_snapshot(&cmos_blob).map_err(Crnvtxw2Error::CorruptMeta)?;
        Ps2Controller::decode_snapshot(&ps2_blob).map_err(Crnvtxw2Error::CorruptMeta)?;
        VtxShadowMtrrs::decode_snapshot(&mtrrs_bytes).map_err(Crnvtxw2Error::CorruptMeta)?;

        Ok(Self {
            vcpu_blobs,
            lapic_states,
            pci_blob,
            nvme_blob,
            xhci_blob,
            e1000_blob,
            vbe_blob,
            ioapic_blob,
            hpet_blob,
            acpi_pm_blob,
            cmos_blob,
            fw_cfg_blob,
            ps2_blob,
            mtrrs_bytes,
            bochs_fb_gpa,
            work_buf_gpa,
            agent_gen,
            gop_frame_base_crc,
            ovmf_real_boot,
        })
    }

    /// Decodes the `CRNVTXS1` guest CPU/VMCS snapshot for `vcpu_idx`.
    pub fn decode_vcpu(&self, vcpu_idx: usize) -> Result<VtxGuestSnapshot, Crnvtxw2Error> {
        let blob = self
            .vcpu_blobs
            .get(vcpu_idx)
            .ok_or(Crnvtxw2Error::InvalidVcpuCount(vcpu_idx as u32))?;
        VtxGuestSnapshot::decode(blob)
            .map_err(|_| Crnvtxw2Error::CorruptMeta("invalid CRNVTXS1 vCPU snapshot"))
    }
}

/// Telemetry returned by encoding or cold-reloading a `CRNVTXW2` bundle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crnvtxw2PersistStats {
    pub ram_bytes: u64,
    pub fb_bytes: u64,
    pub total_ram_pages: u32,
    pub total_fb_pages: u32,
    pub nonzero_ram_pages: u32,
    pub nonzero_fb_pages: u32,
    pub zero_pages_elided: u32,
    pub lz4_pages: u32,
    pub raw_pages: u32,
    pub encoded_bytes: usize,
    pub compression_ratio_x100: u32,
    pub sha256: [u8; 32],
}

/// Decoded result from [`VtxPersistedOvmfZygote::decode_and_restore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Crnvtxw2Restored {
    pub header: Crnvtxw2Header,
    pub meta: VtxOvmfZygoteMeta,
    pub stats: Crnvtxw2PersistStats,
}

#[inline]
fn is_zero_page(page: &[u8; 4096]) -> bool {
    let (chunks, _) = page.as_chunks::<64>();
    for chunk in chunks {
        let (words, _) = chunk.as_chunks::<8>();
        let a = u64::from_ne_bytes(words[0]) | u64::from_ne_bytes(words[1]);
        let b = u64::from_ne_bytes(words[2]) | u64::from_ne_bytes(words[3]);
        let c = u64::from_ne_bytes(words[4]) | u64::from_ne_bytes(words[5]);
        let d = u64::from_ne_bytes(words[6]) | u64::from_ne_bytes(words[7]);
        if (a | b | c | d) != 0 {
            return false;
        }
    }
    true
}

/// Persistent multi-vCPU Intel VT-x OVMF/UEFI Zygote codec (`CRNVTXW2`).
pub struct VtxPersistedOvmfZygote;

impl VtxPersistedOvmfZygote {
    /// Encodes a live multi-vCPU OVMF/UEFI VM into a SHA-256 + IEEE CRC32 authenticated
    /// `CRNVTXW2` bundle by streaming directly from caller-supplied 4 KiB RAM and Bochs LFB page
    /// readers (zero contiguous full-RAM copy!).
    pub fn encode_from_readers<RR, RF>(
        meta: &VtxOvmfZygoteMeta,
        ram_bytes: u64,
        fb_bytes: u64,
        mut read_ram_page: RR,
        mut read_fb_page: RF,
    ) -> Result<(Vec<u8>, Crnvtxw2PersistStats), Crnvtxw2Error>
    where
        RR: FnMut(u32, &mut [u8; 4096]) -> bool,
        RF: FnMut(u32, &mut [u8; 4096]) -> bool,
    {
        let page_sz = PAGE_4K as usize;
        if ram_bytes == 0 || !ram_bytes.is_multiple_of(PAGE_4K) || !fb_bytes.is_multiple_of(PAGE_4K)
        {
            return Err(Crnvtxw2Error::MisalignedRegion);
        }
        let vcpu_count = meta.vcpu_blobs.len() as u32;
        if vcpu_count == 0 || vcpu_count > CRNVTXW2_MAX_VCPUS {
            return Err(Crnvtxw2Error::InvalidVcpuCount(vcpu_count));
        }
        let meta_bytes = meta.encode();
        if meta_bytes.len() > CRNVTXW2_MAX_META_BYTES {
            return Err(Crnvtxw2Error::MetaTooLarge);
        }
        let total_ram_pages = (ram_bytes / PAGE_4K) as u32;
        let total_fb_pages = (fb_bytes / PAGE_4K) as u32;
        let flags = CRNVTXW2_FLAG_LZ4
            | if meta.ovmf_real_boot {
                CRNVTXW2_FLAG_REAL_OVMF
            } else {
                0
            };

        let mut out = Vec::with_capacity(
            CRNVTXW2_HEADER_BYTES + meta_bytes.len() + 256 * 1024 + CRNVTXW2_TRAILER_BYTES,
        );
        // Reserve 64-byte header (patched once sparse page counts are known).
        out.resize(CRNVTXW2_HEADER_BYTES, 0);
        out.extend_from_slice(&meta_bytes);

        let mut table = CompressTable::small();
        let mut lz4_scratch = [0u8; get_maximum_output_size(PAGE_4K as usize)];
        let mut page_buf = [0u8; 4096];
        let mut nonzero_ram_pages = 0u32;
        let mut nonzero_fb_pages = 0u32;
        let mut lz4_pages = 0u32;
        let mut raw_pages = 0u32;

        let mut push_page = |page_idx: u32, page: &[u8; 4096]| {
            out.extend_from_slice(&page_idx.to_le_bytes());
            match compress_into_with_table(page, &mut lz4_scratch, &mut table) {
                Ok(n) if n > 0 && n < page_sz => {
                    out.push(1);
                    out.extend_from_slice(&(n as u16).to_le_bytes());
                    out.extend_from_slice(&lz4_scratch[..n]);
                    lz4_pages += 1;
                }
                _ => {
                    out.push(0);
                    out.extend_from_slice(&(page_sz as u16).to_le_bytes());
                    out.extend_from_slice(page);
                    raw_pages += 1;
                }
            }
        };

        for idx in 0..total_ram_pages {
            if !read_ram_page(idx, &mut page_buf) {
                return Err(Crnvtxw2Error::CorruptPageStream);
            }
            if !is_zero_page(&page_buf) {
                nonzero_ram_pages += 1;
                push_page(idx, &page_buf);
            }
        }
        for idx in 0..total_fb_pages {
            if !read_fb_page(idx, &mut page_buf) {
                return Err(Crnvtxw2Error::CorruptPageStream);
            }
            if !is_zero_page(&page_buf) {
                nonzero_fb_pages += 1;
                push_page(idx, &page_buf);
            }
        }

        // Write final 64-byte header + header CRC32.
        out[0..8].copy_from_slice(&CRNVTXW2_MAGIC);
        out[8..12].copy_from_slice(&CRNVTXW2_VERSION.to_le_bytes());
        out[12..16].copy_from_slice(&flags.to_le_bytes());
        out[16..20].copy_from_slice(&vcpu_count.to_le_bytes());
        out[20..24].copy_from_slice(&nonzero_ram_pages.to_le_bytes());
        out[24..28].copy_from_slice(&nonzero_fb_pages.to_le_bytes());
        out[28..32].copy_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
        out[32..40].copy_from_slice(&ram_bytes.to_le_bytes());
        out[40..48].copy_from_slice(&fb_bytes.to_le_bytes());
        out[48..52].copy_from_slice(&total_ram_pages.to_le_bytes());
        out[52..56].copy_from_slice(&total_fb_pages.to_le_bytes());
        out[56..60].copy_from_slice(&0u32.to_le_bytes());
        let hcrc = crc32_ieee(&out[0..60]);
        out[60..64].copy_from_slice(&hcrc.to_le_bytes());

        // Trailer: SHA-256 over [0..len], then IEEE CRC32 over [0..len+32].
        let mut hasher = Sha256::new();
        hasher.update(&out);
        let sha256: [u8; 32] = hasher.finalize().into();
        out.extend_from_slice(&sha256);
        let full_crc = crc32_ieee(&out);
        out.extend_from_slice(&full_crc.to_le_bytes());

        let raw_total = ram_bytes.saturating_add(fb_bytes);
        let ratio_x100 = ((u128::from(raw_total) * 100) / (out.len().max(1) as u128))
            .min(u128::from(u32::MAX)) as u32;
        let zero_pages_elided =
            (total_ram_pages - nonzero_ram_pages) + (total_fb_pages - nonzero_fb_pages);

        Ok((
            out,
            Crnvtxw2PersistStats {
                ram_bytes,
                fb_bytes,
                total_ram_pages,
                total_fb_pages,
                nonzero_ram_pages,
                nonzero_fb_pages,
                zero_pages_elided,
                lz4_pages,
                raw_pages,
                encoded_bytes: 0, // filled below
                compression_ratio_x100: ratio_x100,
                sha256,
            },
        ))
        .map(|(buf, mut st)| {
            st.encoded_bytes = buf.len();
            (buf, st)
        })
    }

    /// Authenticates `blob` (header CRC32 + full CRC32 + SHA-256 + every sparse page header),
    /// decodes `VtxOvmfZygoteMeta`, and restores every stored non-zero RAM and LFB page via
    /// caller-supplied page writers (assuming fresh zeroed destination frames or zeroing elided
    /// pages when `zero_elided` is `true`).
    pub fn decode_and_restore<WR, WF>(
        blob: &[u8],
        expected_ram_bytes: u64,
        expected_fb_bytes: u64,
        zero_elided: bool,
        mut write_ram_page: WR,
        mut write_fb_page: WF,
    ) -> Result<Crnvtxw2Restored, Crnvtxw2Error>
    where
        WR: FnMut(u32, &[u8; 4096]) -> bool,
        WF: FnMut(u32, &[u8; 4096]) -> bool,
    {
        let header = verify_crnvtxw2_header_noalloc(blob)?;
        if header.ram_bytes != expected_ram_bytes {
            return Err(Crnvtxw2Error::RegionSizeMismatch {
                expected: header.ram_bytes,
                actual: expected_ram_bytes,
            });
        }
        if header.fb_bytes != expected_fb_bytes {
            return Err(Crnvtxw2Error::RegionSizeMismatch {
                expected: header.fb_bytes,
                actual: expected_fb_bytes,
            });
        }

        let sha_off = blob.len() - CRNVTXW2_TRAILER_BYTES;
        let expected_sha: [u8; 32] = blob[sha_off..sha_off + 32].try_into().unwrap();
        let mut hasher = Sha256::new();
        hasher.update(&blob[..sha_off]);
        let actual_sha: [u8; 32] = hasher.finalize().into();
        if actual_sha != expected_sha {
            return Err(Crnvtxw2Error::Sha256Mismatch);
        }

        let meta_end = CRNVTXW2_HEADER_BYTES + (header.meta_blob_len as usize);
        let meta = VtxOvmfZygoteMeta::decode(&blob[CRNVTXW2_HEADER_BYTES..meta_end])?;
        if meta.vcpu_blobs.len() as u32 != header.vcpu_count {
            return Err(Crnvtxw2Error::InvalidVcpuCount(meta.vcpu_blobs.len() as u32));
        }

        let page_streams = &blob[meta_end..sha_off];

        // Pass 1: fail-closed structural validation of both RAM & LFB sparse streams before any writes.
        let mut ram_check = Crnvtxw2SparsePageIter::new(
            page_streams,
            header.stored_ram_pages,
            header.total_ram_pages,
        );
        while ram_check.next_record()?.is_some() {}
        let fb_slice = ram_check.remainder();
        let mut fb_check =
            Crnvtxw2SparsePageIter::new(fb_slice, header.stored_fb_pages, header.total_fb_pages);
        while fb_check.next_record()?.is_some() {}
        if !fb_check.remainder().is_empty() {
            return Err(Crnvtxw2Error::CorruptPageStream);
        }

        // Pass 2: decompress and write pages into destination buffers.
        let zero_page = [0u8; 4096];
        let mut page_buf = [0u8; 4096];
        let mut lz4_pages = 0u32;
        let mut raw_pages = 0u32;

        let mut restore_stream = |slice: &[u8],
                                  count: u32,
                                  total: u32,
                                  writer: &mut dyn FnMut(u32, &[u8; 4096]) -> bool|
         -> Result<(), Crnvtxw2Error> {
            let mut iter = Crnvtxw2SparsePageIter::new(slice, count, total);
            let mut next_zero = 0u32;
            while let Some(rec) = iter.next_record()? {
                if zero_elided {
                    while next_zero < rec.page_idx {
                        if !writer(next_zero, &zero_page) {
                            return Err(Crnvtxw2Error::CorruptPageStream);
                        }
                        next_zero += 1;
                    }
                }
                if rec.is_lz4 {
                    match decompress_into(rec.payload, &mut page_buf) {
                        Ok(4096) => lz4_pages += 1,
                        _ => return Err(Crnvtxw2Error::CorruptPageStream),
                    }
                } else {
                    page_buf.copy_from_slice(rec.payload);
                    raw_pages += 1;
                }
                if !writer(rec.page_idx, &page_buf) {
                    return Err(Crnvtxw2Error::CorruptPageStream);
                }
                next_zero = rec.page_idx + 1;
            }
            if zero_elided {
                while next_zero < total {
                    if !writer(next_zero, &zero_page) {
                        return Err(Crnvtxw2Error::CorruptPageStream);
                    }
                    next_zero += 1;
                }
            }
            Ok(())
        };

        restore_stream(
            page_streams,
            header.stored_ram_pages,
            header.total_ram_pages,
            &mut write_ram_page,
        )?;
        restore_stream(
            fb_slice,
            header.stored_fb_pages,
            header.total_fb_pages,
            &mut write_fb_page,
        )?;

        let raw_total = header.ram_bytes.saturating_add(header.fb_bytes);
        let ratio_x100 = ((u128::from(raw_total) * 100) / (blob.len().max(1) as u128))
            .min(u128::from(u32::MAX)) as u32;
        let zero_pages_elided = (header.total_ram_pages - header.stored_ram_pages)
            + (header.total_fb_pages - header.stored_fb_pages);

        Ok(Crnvtxw2Restored {
            header,
            meta,
            stats: Crnvtxw2PersistStats {
                ram_bytes: header.ram_bytes,
                fb_bytes: header.fb_bytes,
                total_ram_pages: header.total_ram_pages,
                total_fb_pages: header.total_fb_pages,
                nonzero_ram_pages: header.stored_ram_pages,
                nonzero_fb_pages: header.stored_fb_pages,
                zero_pages_elided,
                lz4_pages,
                raw_pages,
                encoded_bytes: blob.len(),
                compression_ratio_x100: ratio_x100,
                sha256: expected_sha,
            },
        })
    }
}

// ============================================================================
// Authenticated `win_agent_proto` Bridge (Zero Steady-State Allocations)
// ============================================================================

/// Verified handshake metadata returned by [`VtxAgentBridge::handle_guest_hello_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxAgentHandshakeInfo {
    pub proto_ver: u16,
    pub caps: u32,
    pub win_session_id: u32,
    pub user_sid_hash: u64,
    pub agent_boot_nonce: u64,
    pub agent_gen: u64,
}

/// Clone launch expectation built by [`VtxAgentBridge::encode_clone_launch_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxCloneLaunchSpec {
    pub clone_id: u64,
    pub req_id: u64,
    pub run_id: u64,
    pub expected_pid: u32,
}

/// Verified per-clone `win_agent_proto` launch & pixel-frame round-trip verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxCloneAgentVerdict {
    pub req_id: u64,
    pub run_id: u64,
    pub pid: u32,
    pub frame_width: u32,
    pub frame_height: u32,
    pub frame_rgba_crc32: u32,
    pub frame_nonzero_pixels: u32,
}

/// Reusable, steady-state zero-allocation `win_agent_proto` host verifier for Intel VT-x UEFI
/// Zygote guests and their forked CoW clones.
#[derive(Clone, Debug)]
pub struct VtxAgentBridge {
    host_dec: AgentStreamDecoder,
    client_dec: AgentStreamDecoder,
    ctrl_frame_scratch: AgentFrame,
    win_frame_scratch: AgentFrame,
    wire_scratch: Vec<u8>,
    rgba_scratch: Vec<u8>,
}

impl Default for VtxAgentBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl VtxAgentBridge {
    /// Creates a pre-sized `win_agent_proto` bridge ready for zero-allocation steady-state exchanges.
    pub fn new() -> Self {
        Self {
            host_dec: AgentStreamDecoder::new_host(),
            client_dec: AgentStreamDecoder::new_client(),
            ctrl_frame_scratch: AgentFrame::Heartbeat { millis: 0 },
            win_frame_scratch: AgentFrame::WinFrame {
                local_win_id: 1,
                host_token: 1,
                commit_seq: 1,
                width: VTX_ZYG2_WIN_FRAME_DIM,
                height: VTX_ZYG2_WIN_FRAME_DIM,
                encoding: FrameEncoding::RleBgra,
                request: 0,
                data: Vec::with_capacity(64),
            },
            wire_scratch: Vec::with_capacity(512),
            rgba_scratch: Vec::with_capacity(
                (VTX_ZYG2_WIN_FRAME_DIM * VTX_ZYG2_WIN_FRAME_DIM * 4) as usize,
            ),
        }
    }

    /// Validates a guest `AGENT_STREAM_MAGIC` + `Hello` buffer and encodes `HelloAck` +
    /// `SessionState(DesktopReadyUnlocked)` directly into `out_reply` with zero steady-state
    /// heap allocations.
    pub fn handle_guest_hello_into(
        &mut self,
        guest_wire: &[u8],
        out_reply: &mut Vec<u8>,
    ) -> Result<VtxAgentHandshakeInfo, StreamError> {
        self.host_dec.reset();
        self.host_dec.push_bytes(guest_wire)?;
        if !self.host_dec.pop_frame_into(&mut self.ctrl_frame_scratch)? {
            return Err(StreamError::MalformedPayload);
        }
        let info = match &self.ctrl_frame_scratch {
            AgentFrame::Hello {
                proto_ver,
                caps,
                win_session_id,
                user_sid_hash,
                agent_boot_nonce,
                ..
            } => {
                let required = CAP_TRUSTED_GUEST_SESSION | CAP_MULTIWINDOW_V2 | CAP_LAUNCH_APP;
                if *proto_ver != AGENT_PROTO_VERSION
                    || (*caps & CAP_HOST_FILE_GRANTS) != 0
                    || (*caps & required) != required
                {
                    return Err(StreamError::MalformedPayload);
                }
                VtxAgentHandshakeInfo {
                    proto_ver: *proto_ver,
                    caps: *caps,
                    win_session_id: *win_session_id,
                    user_sid_hash: *user_sid_hash,
                    agent_boot_nonce: *agent_boot_nonce,
                    agent_gen: VTX_ZYG2_AGENT_GEN,
                }
            }
            _ => return Err(StreamError::MalformedPayload),
        };

        out_reply.clear();
        let ack = AgentFrame::HelloAck {
            agent_gen: info.agent_gen,
            caps: FIRST_PROOF_HOST_CAPS,
        };
        ack.encode_into(&mut self.wire_scratch);
        out_reply.extend_from_slice(&self.wire_scratch);

        let st = AgentFrame::SessionState {
            state: GuestSessionState::DesktopReadyUnlocked,
            win_session_id: info.win_session_id,
            user_sid_hash: info.user_sid_hash,
        };
        st.encode_into(&mut self.wire_scratch);
        out_reply.extend_from_slice(&self.wire_scratch);
        Ok(info)
    }

    /// Encodes a clone-specific `AgentFrame::LaunchApp` directly into `out_wire` with zero
    /// steady-state heap allocations (pre-sized `out_wire`).
    pub fn encode_clone_launch_into(
        &mut self,
        clone_id: u64,
        out_wire: &mut Vec<u8>,
    ) -> VtxCloneLaunchSpec {
        let (req_id, run_id, exe_path, working_dir, expected_pid) =
            if clone_id == VTX_ZYG2_CLONE_A_ID {
                (101u64, 1001u64, "C:\\Apps\\Alpha.exe", "C:\\Apps", 4001u32)
            } else {
                (202u64, 2002u64, "C:\\Apps\\Beta.exe", "C:\\Apps", 4002u32)
            };
        // Write exact `MSG_LAUNCH_APP` wire layout directly to avoid allocating Strings in steady state!
        let exe_b = exe_path.as_bytes();
        let dir_b = working_dir.as_bytes();
        let payload_len = 8 + 8 + 2 + exe_b.len() + 2 + dir_b.len() + 2;
        out_wire.clear();
        out_wire.extend_from_slice(&MSG_LAUNCH_APP.to_le_bytes());
        out_wire.extend_from_slice(&0u16.to_le_bytes());
        out_wire.extend_from_slice(&(payload_len as u32).to_le_bytes());
        out_wire.extend_from_slice(&req_id.to_le_bytes());
        out_wire.extend_from_slice(&run_id.to_le_bytes());
        out_wire.extend_from_slice(&(exe_b.len() as u16).to_le_bytes());
        out_wire.extend_from_slice(exe_b);
        out_wire.extend_from_slice(&(dir_b.len() as u16).to_le_bytes());
        out_wire.extend_from_slice(dir_b);
        out_wire.extend_from_slice(&0u16.to_le_bytes()); // argc = 0
        VtxCloneLaunchSpec {
            clone_id,
            req_id,
            run_id,
            expected_pid,
        }
    }

    /// Validates a clone's `LaunchResult(Started { pid })` + `WinFrame(RleBgra)` wire response
    /// using `win_agent_proto` decoders with zero steady-state heap allocations.
    pub fn verify_clone_reply(
        &mut self,
        spec: VtxCloneLaunchSpec,
        guest_wire: &[u8],
    ) -> Result<VtxCloneAgentVerdict, StreamError> {
        self.client_dec.reset();
        self.client_dec.push_bytes(guest_wire)?;

        // Frame 1: `LaunchResult(Started { pid })`
        if !self
            .client_dec
            .pop_frame_into(&mut self.ctrl_frame_scratch)?
        {
            return Err(StreamError::MalformedPayload);
        }
        let pid = match &self.ctrl_frame_scratch {
            AgentFrame::LaunchResult {
                req_id,
                run_id,
                outcome: LaunchOutcome::Started { pid },
            } if *req_id == spec.req_id && *run_id == spec.run_id && *pid == spec.expected_pid => {
                *pid
            }
            _ => return Err(StreamError::MalformedPayload),
        };

        // Frame 2: `WinFrame(16x16 RleBgra)` — reuse dedicated `win_frame_scratch` so `data` Vec
        // never reallocates across steady-state frames!
        if !self
            .client_dec
            .pop_frame_into(&mut self.win_frame_scratch)?
        {
            return Err(StreamError::MalformedPayload);
        }
        let (width, height, encoding) = match &self.win_frame_scratch {
            AgentFrame::WinFrame {
                width,
                height,
                encoding,
                data,
                ..
            } => {
                decode_frame_to_rgba8_into(
                    *width,
                    *height,
                    *encoding,
                    data,
                    &mut self.rgba_scratch,
                )
                .ok_or(StreamError::MalformedPayload)?;
                (*width, *height, *encoding)
            }
            _ => return Err(StreamError::MalformedPayload),
        };
        if encoding != FrameEncoding::RleBgra
            || width != VTX_ZYG2_WIN_FRAME_DIM
            || height != VTX_ZYG2_WIN_FRAME_DIM
        {
            return Err(StreamError::MalformedPayload);
        }
        let crc = crc32_ieee(&self.rgba_scratch);
        let mut nonzero = 0u32;
        for px in self.rgba_scratch.as_chunks::<4>().0 {
            if (px[0] | px[1] | px[2]) != 0 {
                nonzero += 1;
            }
        }
        Ok(VtxCloneAgentVerdict {
            req_id: spec.req_id,
            run_id: spec.run_id,
            pid,
            frame_width: width,
            frame_height: height,
            frame_rgba_crc32: crc,
            frame_nonzero_pixels: nonzero,
        })
    }
}

/// Builds the exact 48-byte `AGENT_STREAM_MAGIC` + `MSG_HELLO` wire buffer emitted by
/// `build_vtx_zygote_bootx64_efi()` before checkpointing.
pub fn expected_zygote_hello_wire() -> [u8; 48] {
    let mut out = [0u8; 48];
    out[0..8].copy_from_slice(&AGENT_STREAM_MAGIC);
    let hello = AgentFrame::Hello {
        proto_ver: AGENT_PROTO_VERSION,
        caps: FIRST_PROOF_HOST_CAPS,
        win_session_id: VTX_ZYG2_AGENT_SESSION_ID,
        user_sid_hash: VTX_ZYG2_AGENT_SID_HASH,
        agent_boot_nonce: VTX_ZYG2_AGENT_BOOT_NONCE,
        live_windows: Vec::new(),
        completed_receipts: Vec::new(),
    };
    let encoded = hello.encode();
    assert_eq!(encoded.len(), 40);
    out[8..48].copy_from_slice(&encoded);
    out
}

/// Builds the exact 77-byte `MSG_LAUNCH_RESULT` + `MSG_WIN_FRAME(16x16 RleBgra)` wire buffer
/// emitted by a forked clone (`clone_id = 1 | 2`).
pub fn expected_zygote_clone_reply_wire(clone_id: u64) -> [u8; 77] {
    let (req_id, run_id, pid, bgra) = if clone_id == VTX_ZYG2_CLONE_A_ID {
        (101u64, 1001u64, 4001u32, [0x81u8, 0xB9, 0x10, 0xFF])
    } else {
        (202u64, 2002u64, 4002u32, [0xF6u8, 0x5C, 0x8B, 0xFF])
    };
    let lr = AgentFrame::LaunchResult {
        req_id,
        run_id,
        outcome: LaunchOutcome::Started { pid },
    }
    .encode();
    assert_eq!(lr.len(), 32); // 8 hdr + 24 payload
    let wf = AgentFrame::WinFrame {
        local_win_id: clone_id as u32,
        host_token: 0x1800_0000 | clone_id,
        commit_seq: 1,
        width: VTX_ZYG2_WIN_FRAME_DIM,
        height: VTX_ZYG2_WIN_FRAME_DIM,
        encoding: FrameEncoding::RleBgra,
        request: 0,
        data: vec![255, bgra[0], bgra[1], bgra[2], bgra[3]],
    }
    .encode();
    assert_eq!(wf.len(), 45); // 8 hdr + 32 fields + 5 RLE bytes
    let mut out = [0u8; 77];
    out[0..32].copy_from_slice(&lr);
    out[32..77].copy_from_slice(&wf);
    out
}

// ============================================================================
// Phase 18 Pass/Fail Summary
// ============================================================================

/// Complete verification summary for `POST /vm/vtx_ovmf_zygote_probe`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxOvmfZygoteSummary {
    pub ovmf_present: bool,
    pub ovmf_smp_2vcpu_verified: bool,
    pub ap_sipi_wakeups: u32,
    pub ap_exits: u32,
    pub vcpu0_host_apic: u32,
    pub vcpu1_host_apic: u32,
    pub both_in_vmx_simultaneously: bool,
    pub agent_handshake_ok: bool,
    pub persist_bundle_bytes: usize,
    pub persist_compression_ratio_x100: u32,
    pub header_verify_noalloc_ok: bool,
    pub arena_bytes_mid: usize,
    pub cold_reload_us: u64,
    pub cow_fork_a_us: u64,
    pub cow_fork_b_us: u64,
    pub clone_a_agent_ok: bool,
    pub clone_b_agent_ok: bool,
    pub clone_agent_frames_distinct: bool,
    pub clone_xhci_coords_distinct: bool,
    pub clone_e1000_frames_distinct: bool,
    pub clone_nvme_isolated: bool,
    pub gop_crc_base: u32,
    pub gop_crc_a: u32,
    pub gop_crc_b: u32,
    pub base_preserved: bool,
    pub clones_isolated: bool,
    pub arena_bytes_after: usize,
}

impl VtxOvmfZygoteSummary {
    /// Returns `true` iff every Intel VT-x Phase 18 persistent OVMF Zygote, 2-vCPU SMP,
    /// `win_agent_proto`, dual CoW clone, and leak-free memory invariant passed.
    pub const fn all_passed(&self) -> bool {
        let smp_ok = !self.ovmf_present
            || (self.ovmf_smp_2vcpu_verified
                && self.ap_sipi_wakeups >= 1
                && self.ap_exits >= 1
                && self.vcpu0_host_apic != self.vcpu1_host_apic
                && self.both_in_vmx_simultaneously);
        smp_ok
            && self.agent_handshake_ok
            && self.persist_bundle_bytes > 0
            && self.persist_compression_ratio_x100 >= 200
            && self.header_verify_noalloc_ok
            && self.arena_bytes_mid == 0
            && self.cow_fork_a_us < 1000
            && self.cow_fork_b_us < 1000
            && self.clone_a_agent_ok
            && self.clone_b_agent_ok
            && self.clone_agent_frames_distinct
            && self.clone_xhci_coords_distinct
            && self.clone_e1000_frames_distinct
            && self.clone_nvme_isolated
            && self.gop_crc_base != 0
            && self.gop_crc_a != 0
            && self.gop_crc_b != 0
            && self.gop_crc_base != self.gop_crc_a
            && self.gop_crc_base != self.gop_crc_b
            && self.gop_crc_a != self.gop_crc_b
            && self.base_preserved
            && self.clones_isolated
            && self.arena_bytes_after == 0
    }
}

// ============================================================================
// Position-Independent W^X PE32+ `\EFI\BOOT\BOOTX64.EFI` & Fallback Loader ROM
// ============================================================================

#[derive(Default)]
struct Asm64 {
    code: Vec<u8>,
}

impl Asm64 {
    fn emit(&mut self, b: &[u8]) {
        self.code.extend_from_slice(b);
    }

    fn mov_rax_imm64(&mut self, v: u64) {
        self.emit(&[0x48, 0xB8]);
        self.emit(&v.to_le_bytes());
    }

    fn mov_rdi_imm64(&mut self, v: u64) {
        self.emit(&[0x48, 0xBF]);
        self.emit(&v.to_le_bytes());
    }

    fn mov_rsi_imm64(&mut self, v: u64) {
        self.emit(&[0x48, 0xBE]);
        self.emit(&v.to_le_bytes());
    }

    fn mov_rsp_imm64(&mut self, v: u64) {
        self.emit(&[0x48, 0xBC]);
        self.emit(&v.to_le_bytes());
    }

    fn mov_r12_imm64(&mut self, v: u64) {
        self.emit(&[0x49, 0xBC]);
        self.emit(&v.to_le_bytes());
    }

    fn mov_eax_imm32(&mut self, v: u32) {
        self.emit(&[0xB8]);
        self.emit(&v.to_le_bytes());
    }

    fn mov_ecx_imm32(&mut self, v: u32) {
        self.emit(&[0xB9]);
        self.emit(&v.to_le_bytes());
    }

    fn mov_dx_imm16(&mut self, port: u16) {
        self.emit(&[0x66, 0xBA]);
        self.emit(&port.to_le_bytes());
    }

    fn debugcon_str(&mut self, s: &[u8]) {
        self.mov_dx_imm16(VTX_OVMF_DEBUGCON_PORT);
        for &ch in s {
            self.emit(&[0xB0, ch, 0xEE]); // mov al, ch; out dx, al
        }
    }

    fn store_bytes_r12(&mut self, base_off: u32, bytes: &[u8]) {
        let mut off = 0usize;
        while off + 8 <= bytes.len() {
            let val = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());
            self.mov_rax_imm64(val);
            let disp = base_off + off as u32;
            self.emit(&[0x49, 0x89, 0x84, 0x24]); // mov [r12 + disp32], rax
            self.emit(&disp.to_le_bytes());
            off += 8;
        }
        while off < bytes.len() {
            let disp = base_off + off as u32;
            self.emit(&[0x41, 0xC6, 0x84, 0x24]); // mov byte ptr [r12 + disp32], imm8
            self.emit(&disp.to_le_bytes());
            self.emit(&[bytes[off]]);
            off += 1;
        }
    }

    fn store_u32_mem(&mut self, addr: u64, val: u32) {
        self.mov_rdi_imm64(addr);
        self.mov_eax_imm32(val);
        self.emit(&[0x89, 0x07]);
    }

    fn store_u64_mem(&mut self, addr: u64, val: u64) {
        self.mov_rdi_imm64(addr);
        self.mov_rax_imm64(val);
        self.emit(&[0x48, 0x89, 0x07]);
    }

    fn mmio_write_u32(&mut self, addr: u64, val: u32) {
        self.mov_rax_imm64(addr);
        self.emit(&[0xBA]);
        self.emit(&val.to_le_bytes());
        self.emit(&[0x89, 0x10]); // mov [rax], edx
    }

    fn wait_msi(&mut self) {
        self.emit(&[0xFB, 0x90, 0xF4, 0xFA]); // sti; nop; hlt; cli
    }
}

/// Builds the position-independent W^X PE32+ `\EFI\BOOT\BOOTX64.EFI` (`8192` bytes) used by
/// Phase 18 (`POST /vm/vtx_ovmf_zygote_probe`) under BOTH unmodified 2-vCPU EDK2 `OVMF.4m.fd`
/// and the fallback PE32+ loader ROM.
pub fn build_vtx_zygote_bootx64_efi() -> Vec<u8> {
    let text = build_zygote_bootx64_text();
    let max_text = VTX_UEFI_BOOTX64_BYTES - 0x200;
    assert!(
        text.len() <= max_text,
        "Phase 18 BOOTX64.EFI .text ({} B) exceeded {} B",
        text.len(),
        max_text
    );

    let mut pe = vec![0u8; VTX_UEFI_BOOTX64_BYTES];
    pe[0..2].copy_from_slice(b"MZ");
    pe[0x3C..0x40].copy_from_slice(&0x40u32.to_le_bytes());

    pe[0x40..0x44].copy_from_slice(b"PE\0\0");
    pe[0x44..0x46].copy_from_slice(&0x8664u16.to_le_bytes());
    pe[0x46..0x48].copy_from_slice(&1u16.to_le_bytes());
    pe[0x54..0x56].copy_from_slice(&240u16.to_le_bytes());
    pe[0x56..0x58].copy_from_slice(&0x0022u16.to_le_bytes());

    let opt = 0x58usize;
    pe[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
    pe[opt + 4..opt + 8].copy_from_slice(&(max_text as u32).to_le_bytes());
    pe[opt + 16..opt + 20].copy_from_slice(&VTX_PLAT_PE_ENTRY_RVA.to_le_bytes());
    pe[opt + 20..opt + 24].copy_from_slice(&VTX_PLAT_PE_ENTRY_RVA.to_le_bytes());
    pe[opt + 24..opt + 32].copy_from_slice(&VTX_PLAT_PE_IMAGE_BASE.to_le_bytes());
    pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
    pe[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes());
    pe[opt + 56..opt + 60].copy_from_slice(&0x3000u32.to_le_bytes());
    pe[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes());
    pe[opt + 68..opt + 70].copy_from_slice(&10u16.to_le_bytes());
    pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());

    let sec = opt + 240;
    pe[sec..sec + 8].copy_from_slice(b".text\0\0\0");
    pe[sec + 8..sec + 12].copy_from_slice(&(max_text as u32).to_le_bytes());
    pe[sec + 12..sec + 16].copy_from_slice(&VTX_PLAT_PE_ENTRY_RVA.to_le_bytes());
    pe[sec + 16..sec + 20].copy_from_slice(&(max_text as u32).to_le_bytes());
    pe[sec + 20..sec + 24].copy_from_slice(&0x200u32.to_le_bytes());
    pe[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes()); // CODE|EXEC|READ (strict W^X)

    pe[0x200..0x200 + text.len()].copy_from_slice(&text);
    pe
}

/// Builds the sparse 34.2 MiB GPT + FAT32 virtual NVMe boot disk populated with Phase 18's
/// `win_agent_proto` + dual-clone `BOOTX64.EFI`.
pub fn build_vtx_zygote_boot_disk() -> VtxUefiBootDisk {
    VtxUefiBootDisk::build_with_bootx64(build_vtx_zygote_bootx64_efi())
}

fn build_zygote_bootx64_text() -> Vec<u8> {
    let mut a = Asm64::default();

    // MS x64 ABI entry: RCX = ImageHandle, RDX = EFI_SYSTEM_TABLE* (0 if fallback ROM).
    // Preserve callee-saved regs & align stack (sub rsp, 0x38 => 16-byte aligned + shadow space).
    a.emit(&[
        0x53, 0x55, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57,
    ]);
    a.emit(&[0x48, 0x83, 0xEC, 0x38]); // sub rsp, 0x38

    // Check RDX != 0 (real OVMF.4m.fd) vs RDX == 0 (fallback ROM).
    a.emit(&[0x48, 0x85, 0xD2]); // test rdx, rdx
    let jz_fallback_pos = a.code.len();
    a.emit(&[0x0F, 0x84, 0, 0, 0, 0]); // jz fallback

    // --- Real OVMF.4m.fd branch ---
    // Verify SystemTable->Hdr.Signature == "IBI SYST" and BootServices->Hdr.Signature == "BOOT SERV".
    a.emit(&[0x48, 0x8B, 0x32]); // mov rsi, [rdx]
    a.mov_rax_imm64(EFI_SYSTEM_TABLE_SIGNATURE);
    a.emit(&[0x48, 0x39, 0xC6]); // cmp rsi, rax
    let jne_bad_st = a.code.len();
    a.emit(&[0x0F, 0x85, 0, 0, 0, 0]);
    a.emit(&[0x48, 0x8B, 0x5A, 0x60]); // mov rbx, [rdx + 0x60] (BootServices*)
    a.emit(&[0x48, 0x8B, 0x33]); // mov rsi, [rbx]
    a.mov_rax_imm64(EFI_BOOT_SERVICES_SIGNATURE);
    a.emit(&[0x48, 0x39, 0xC6]); // cmp rsi, rax
    let jne_bad_bs = a.code.len();
    a.emit(&[0x0F, 0x85, 0, 0, 0, 0]);

    // Call BootServices->AllocatePages(AllocateAnyPages=0, EfiLoaderData=2, Pages=8, &addr)
    // Stack layout: [rsp+0x00..0x20] = MS shadow space, [rsp+0x28] = u64 work_buf out-param.
    a.emit(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0, 0, 0, 0]); // mov qword ptr [rsp+0x28], 0
    a.emit(&[0x31, 0xC9]); // xor ecx, ecx (AllocateAnyPages = 0)
    a.emit(&[0xBA, 0x02, 0x00, 0x00, 0x00]); // mov edx, 2 (EfiLoaderData)
    a.emit(&[0x41, 0xB8, 0x08, 0x00, 0x00, 0x00]); // mov r8d, 8 (8 pages = 32 KiB)
    a.emit(&[0x4C, 0x8D, 0x4C, 0x24, 0x28]); // lea r9, [rsp+0x28]
    a.emit(&[0xFF, 0x53, 0x28]); // call qword ptr [rbx + 0x28] (AllocatePages)
    a.emit(&[0x48, 0x85, 0xC0]); // test rax, rax
    let jnz_alloc_err = a.code.len();
    a.emit(&[0x0F, 0x85, 0, 0, 0, 0]);
    a.emit(&[0x4C, 0x8B, 0x64, 0x24, 0x28]); // mov r12, [rsp+0x28] (work_buf_gpa!)
    a.debugcon_str(b"CRANOS_VTX_OVMF_ZYGOTE_BOOT\n");
    let jmp_common_pos = a.code.len();
    a.emit(&[0xE9, 0, 0, 0, 0]); // jmp common

    // --- Fallback ROM branch ---
    let fallback_target = a.code.len();
    let rel = (fallback_target as i32) - ((jz_fallback_pos + 6) as i32);
    a.code[jz_fallback_pos + 2..jz_fallback_pos + 6].copy_from_slice(&rel.to_le_bytes());
    a.mov_r12_imm64(VTX_ZYG2_FALLBACK_WORK_GPA);
    a.debugcon_str(b"CRANOS_VTX_FALLBACK_ZYGOTE_BOOT\n");

    // --- Common Base Path (R12 = 32 KiB work_buf_gpa) ---
    let common_target = a.code.len();
    let rel_c = (common_target as i32) - ((jmp_common_pos + 5) as i32);
    a.code[jmp_common_pos + 1..jmp_common_pos + 5].copy_from_slice(&rel_c.to_le_bytes());

    // 1. Write Base sentinel into [r12 + 0x00].
    a.mov_rax_imm64(VTX_ZYG2_BASE_SENTINEL);
    a.emit(&[0x49, 0x89, 0x04, 0x24]); // mov [r12], rax

    // 2. Write genuine `win_agent_proto` `AGENT_STREAM_MAGIC` + `MSG_HELLO` into [r12 + 0x1000]
    //    and perform `VTX_ZYG2_VMCALL_AGENT_HANDSHAKE`!
    let hello_wire = expected_zygote_hello_wire();
    a.store_bytes_r12(0x1000, &hello_wire);
    a.emit(&[0x49, 0x8D, 0xBC, 0x24]); // lea rdi, [r12 + 0x1000]
    a.emit(&0x1000u32.to_le_bytes());
    a.mov_rsi_imm64(hello_wire.len() as u64);
    a.mov_rax_imm64(VTX_ZYG2_VMCALL_AGENT_HANDSHAKE);
    a.emit(&[0x0F, 0x01, 0xC1]); // vmcall -> RAX=reply_len, RDX=bochs_fb_gpa, RSI=vbe_width

    // Preserve RDX (bochs_fb_gpa) -> R14, RSI (vbe_width) -> R15!
    a.emit(&[0x49, 0x89, 0xD6]); // mov r14, rdx
    a.emit(&[0x49, 0x89, 0xF7]); // mov r15, rsi

    // Verify `HelloAck` msg_type == 2 at [r12 + 0x1000] and record `agent_gen` ([r12+0x1008]) at [r12+0x08].
    a.emit(&[0x41, 0x0F, 0xB7, 0x84, 0x24]); // movzx eax, word ptr [r12 + 0x1000]
    a.emit(&0x1000u32.to_le_bytes());
    a.emit(&[0x3D]);
    a.emit(&u32::from(MSG_HELLO_ACK).to_le_bytes());
    let jne_bad_ack = a.code.len();
    a.emit(&[0x0F, 0x85, 0, 0, 0, 0]);
    a.emit(&[0x49, 0x8B, 0x84, 0x24]); // mov rax, [r12 + 0x1008] (agent_gen)
    a.emit(&0x1008u32.to_le_bytes());
    a.emit(&[0x49, 0x89, 0x44, 0x24, 0x08]); // mov [r12 + 0x08], rax

    // 3. Paint Base Bochs VBE GOP banner (top 8 rows = r15 * 8 dwords of VTX_ZYG2_BASE_GOP_COLOR).
    a.emit(&[0x4C, 0x89, 0xF7]); // mov rdi, r14 (bochs_fb_gpa)
    a.emit(&[0x4C, 0x89, 0xF9]); // mov rcx, r15 (width)
    a.emit(&[0x48, 0xC1, 0xE1, 0x03]); // shl rcx, 3 (* 8 rows)
    a.mov_eax_imm32(VTX_ZYG2_BASE_GOP_COLOR);
    a.emit(&[0xFC, 0xF3, 0xAB]); // cld; rep stosd

    // 4. Signal Base Zygote Checkpoint (`CRNVTXW2` persist + destroy to 0 B + cold reload + dual fork!).
    a.emit(&[0x4C, 0x89, 0xE7]); // mov rdi, r12 (work_buf_gpa)
    a.emit(&[0x4C, 0x89, 0xF6]); // mov rsi, r14 (bochs_fb_gpa)
    a.mov_rax_imm64(VTX_ZYG2_VMCALL_CHECKPOINT);
    a.emit(&[0x0F, 0x01, 0xC1]); // vmcall

    // --- 5. Post-Cold-Reload Dual CoW Clone Path (RAX = clone_id: 1=Clone A, 2=Clone B) ---
    a.emit(&[0x49, 0x89, 0xC5]); // mov r13, rax (clone_id)
    a.emit(&[0x4D, 0x89, 0x6C, 0x24, 0x10]); // mov [r12 + 0x10], r13

    // Mutate private RAM sentinel `[r12 + 0x00]` (triggers lazy 2M->4K EPT CoW split!).
    a.emit(&[0x4C, 0x89, 0xE8]); // mov rax, r13
    a.emit(&[0x48, 0xC1, 0xE0, 0x20]); // shl rax, 32
    a.emit(&[0x48, 0x0D, 0x00, 0x00, 0xA5, 0xA5]); // or rax, 0xA5A50000 (sign-ext? wait: bit31=1 -> use mov rdx!)
    // Replace that with clean 64-bit imm mask so zero sign-extension ambiguity!
    a.code.truncate(a.code.len() - 6);
    a.emit(&[0x48, 0xBA]); // mov rdx, 0x0000_0000_A5A5_0000
    a.emit(&0x0000_0000_A5A5_0000u64.to_le_bytes());
    a.emit(&[0x48, 0x09, 0xD0]); // or rax, rdx
    a.emit(&[0x49, 0x31, 0x04, 0x24]); // xor [r12], rax

    // Request clone-specific `win_agent_proto` `LaunchApp` + device interactions via VMCALL.
    a.emit(&[0x49, 0x8D, 0xBC, 0x24]); // lea rdi, [r12 + 0x1000]
    a.emit(&0x1000u32.to_le_bytes());
    a.emit(&[0x4C, 0x89, 0xEE]); // mov rsi, r13 (clone_id)
    a.mov_rax_imm64(VTX_ZYG2_VMCALL_CLONE_LAUNCH);
    a.emit(&[0x0F, 0x01, 0xC1]); // vmcall

    // Verify `MSG_LAUNCH_APP` (8) at [r12 + 0x1000], record `req_id` ([+0x1008]) & `run_id` ([+0x1010]).
    a.emit(&[0x41, 0x0F, 0xB7, 0x84, 0x24]);
    a.emit(&0x1000u32.to_le_bytes());
    a.emit(&[0x3D]);
    a.emit(&u32::from(MSG_LAUNCH_APP).to_le_bytes());
    let jne_bad_launch = a.code.len();
    a.emit(&[0x0F, 0x85, 0, 0, 0, 0]);
    a.emit(&[0x49, 0x8B, 0x84, 0x24]);
    a.emit(&0x1008u32.to_le_bytes());
    a.emit(&[0x49, 0x89, 0x44, 0x24, 0x18]); // [r12+0x18] = req_id
    a.emit(&[0x49, 0x8B, 0x84, 0x24]);
    a.emit(&0x1010u32.to_le_bytes());
    a.emit(&[0x49, 0x89, 0x44, 0x24, 0x20]); // [r12+0x20] = run_id

    // Branch on clone_id == 1 (Clone A) vs else (Clone B) to write distinct wire replies + GOP strip!
    a.emit(&[0x49, 0x83, 0xFD, 0x01]); // cmp r13, 1
    let jne_clone_b_pos = a.code.len();
    a.emit(&[0x0F, 0x85, 0, 0, 0, 0]); // jne clone_b

    // --- Clone A reply + emerald GOP banner ---
    let reply_a = expected_zygote_clone_reply_wire(VTX_ZYG2_CLONE_A_ID);
    a.store_bytes_r12(0x1000, &reply_a);
    a.emit(&[0x4C, 0x89, 0xF7]); // mov rdi, r14
    a.emit(&[0x4C, 0x89, 0xF9]); // mov rcx, r15
    a.emit(&[0x48, 0xC1, 0xE1, 0x02]); // shl rcx, 2 (* 4 rows)
    a.mov_eax_imm32(VTX_ZYG2_CLONE_A_GOP_COLOR);
    a.emit(&[0xFC, 0xF3, 0xAB]);
    a.debugcon_str(b"CRANOS_VTX_OVMF_CLONE_A_OK\n");
    let jmp_done_pos = a.code.len();
    a.emit(&[0xE9, 0, 0, 0, 0]);

    // --- Clone B reply + violet GOP banner ---
    let clone_b_target = a.code.len();
    let rel_b = (clone_b_target as i32) - ((jne_clone_b_pos + 6) as i32);
    a.code[jne_clone_b_pos + 2..jne_clone_b_pos + 6].copy_from_slice(&rel_b.to_le_bytes());
    let reply_b = expected_zygote_clone_reply_wire(VTX_ZYG2_CLONE_B_ID);
    a.store_bytes_r12(0x1000, &reply_b);
    a.emit(&[0x4C, 0x89, 0xF7]); // mov rdi, r14
    a.emit(&[0x4C, 0x89, 0xF9]); // mov rcx, r15
    a.emit(&[0x48, 0xC1, 0xE1, 0x02]); // shl rcx, 2 (* 4 rows)
    a.mov_eax_imm32(VTX_ZYG2_CLONE_B_GOP_COLOR);
    a.emit(&[0xFC, 0xF3, 0xAB]);
    a.debugcon_str(b"CRANOS_VTX_OVMF_CLONE_B_OK\n");

    // --- Clone Done VMCALL ---
    let done_target = a.code.len();
    let rel_d = (done_target as i32) - ((jmp_done_pos + 5) as i32);
    a.code[jmp_done_pos + 1..jmp_done_pos + 5].copy_from_slice(&rel_d.to_le_bytes());
    a.emit(&[0x49, 0x8D, 0xBC, 0x24]); // lea rdi, [r12 + 0x1000]
    a.emit(&0x1000u32.to_le_bytes());
    a.mov_rsi_imm64(reply_a.len() as u64);
    a.mov_rax_imm64(VTX_ZYG2_VMCALL_CLONE_DONE);
    a.emit(&[0x0F, 0x01, 0xC1]); // vmcall

    // Clean UEFI return path (also target of error branches).
    let err_ret_target = a.code.len();
    for pos in [
        jne_bad_st,
        jne_bad_bs,
        jnz_alloc_err,
        jne_bad_ack,
        jne_bad_launch,
    ] {
        let rel_e = (err_ret_target as i32) - ((pos + 6) as i32);
        a.code[pos + 2..pos + 6].copy_from_slice(&rel_e.to_le_bytes());
    }
    a.emit(&[0x48, 0x83, 0xC4, 0x38]);
    a.emit(&[
        0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5D, 0x5B,
    ]);
    a.emit(&[0x31, 0xC0, 0xC3]); // xor eax, eax; ret
    a.code
}

/// Builds the 64 KiB fallback 16->32->64-bit PE32+ disk-loader ROM (`0xFFFF_0000`) used ONLY
/// when `/esp/EFI/cranos/OVMF.fd` is not staged (loads `\EFI\BOOT\BOOTX64.EFI` from
/// [`build_vtx_zygote_boot_disk`] and jumps to `AddressOfEntryPoint` with `RDX = 0`).
pub fn build_vtx_zygote_pe_loader_rom() -> Vec<u8> {
    const OFF_STAGE64: u16 = 0xE000;
    const OFF_STAGE16: u16 = 0xF000;
    const OFF_STAGE32: u16 = 0xF100;
    const OFF_NVME_ISR: u16 = 0xFD00;
    const OFF_GDTR: u16 = 0xFE00;
    const OFF_GDT: u16 = 0xFE10;
    const OFF_RESET: u16 = 0xFFF0;

    let mut rom = vec![0x90u8; VTX_UEFI_ROM_SIZE];

    let r = usize::from(OFF_RESET);
    rom[r] = 0xFA;
    rom[r + 1] = 0xFC;
    rom[r + 2] = 0xE9;
    let rel16 = OFF_STAGE16.wrapping_sub(OFF_RESET.wrapping_add(5));
    rom[r + 3..r + 5].copy_from_slice(&rel16.to_le_bytes());

    let gdtr_off = usize::from(OFF_GDTR);
    let gdt_linear = (VTX_UEFI_ROM_GPA as u32) + u32::from(OFF_GDT);
    rom[gdtr_off..gdtr_off + 2].copy_from_slice(&0x001Fu16.to_le_bytes());
    rom[gdtr_off + 2..gdtr_off + 6].copy_from_slice(&gdt_linear.to_le_bytes());
    let gdt_entries: [u64; 4] = [
        0,
        0x00CF_9B00_0000_FFFF,
        0x00CF_9300_0000_FFFF,
        0x00AF_9B00_0000_FFFF,
    ];
    let gdt_off = usize::from(OFF_GDT);
    for (idx, desc) in gdt_entries.iter().enumerate() {
        rom[gdt_off + idx * 8..gdt_off + (idx + 1) * 8].copy_from_slice(&desc.to_le_bytes());
    }

    let mut s1 = Vec::new();
    s1.extend_from_slice(&[0x66, 0x2E, 0x0F, 0x01, 0x16]);
    s1.extend_from_slice(&OFF_GDTR.to_le_bytes());
    s1.extend_from_slice(&[0x0F, 0x20, 0xC0, 0x66, 0x83, 0xC8, 0x01, 0x0F, 0x22, 0xC0]);
    s1.extend_from_slice(&[0x66, 0xEA]);
    s1.extend_from_slice(&((VTX_UEFI_ROM_GPA as u32) + u32::from(OFF_STAGE32)).to_le_bytes());
    s1.extend_from_slice(&0x0008u16.to_le_bytes());
    rom[usize::from(OFF_STAGE16)..usize::from(OFF_STAGE16) + s1.len()].copy_from_slice(&s1);

    let mut s2 = Vec::new();
    s2.extend_from_slice(&[0x66, 0xB8, 0x10, 0x00]);
    s2.extend_from_slice(&[0x8E, 0xD8, 0x8E, 0xC0, 0x8E, 0xD0, 0x8E, 0xE0, 0x8E, 0xE8]);
    s2.push(0xBC);
    s2.extend_from_slice(&0x0008_0000u32.to_le_bytes());
    s2.extend_from_slice(&[0xC7, 0x05]);
    s2.extend_from_slice(&0x0009_0000u32.to_le_bytes());
    s2.extend_from_slice(&VTX_UEFI_STAGE32_MARKER.to_le_bytes());
    s2.push(0xBF);
    s2.extend_from_slice(&0x0002_0000u32.to_le_bytes());
    s2.extend_from_slice(&[0x31, 0xC0]);
    s2.push(0xB9);
    s2.extend_from_slice(&0x0000_1800u32.to_le_bytes());
    s2.extend_from_slice(&[0xF3, 0xAB]);
    for (addr, val) in [
        (0x0002_0000u32, 0x0002_1023u32),
        (0x0002_1000u32, 0x0002_2023u32),
        (0x0002_1008u32, 0x0002_3023u32),
        (0x0002_1010u32, 0x0002_4023u32),
        (0x0002_1018u32, 0x0002_5023u32),
    ] {
        s2.extend_from_slice(&[0xC7, 0x05]);
        s2.extend_from_slice(&addr.to_le_bytes());
        s2.extend_from_slice(&val.to_le_bytes());
    }
    s2.push(0xBF);
    s2.extend_from_slice(&0x0002_2000u32.to_le_bytes());
    s2.push(0xB8);
    s2.extend_from_slice(&0x0000_00E3u32.to_le_bytes());
    s2.push(0xB9);
    s2.extend_from_slice(&2048u32.to_le_bytes());
    let pd_loop = s2.len();
    s2.extend_from_slice(&[0x89, 0x07, 0xC7, 0x47, 0x04, 0x00, 0x00, 0x00, 0x00]);
    s2.push(0x05);
    s2.extend_from_slice(&0x0020_0000u32.to_le_bytes());
    s2.extend_from_slice(&[0x83, 0xC7, 0x08, 0x49]);
    let rel8 = (pd_loop as isize) - ((s2.len() + 2) as isize);
    s2.extend_from_slice(&[0x75, rel8 as i8 as u8]);
    s2.extend_from_slice(&[0x0F, 0x20, 0xE0, 0x83, 0xC8, 0x20, 0x0F, 0x22, 0xE0]);
    s2.push(0xB8);
    s2.extend_from_slice(&0x0002_0000u32.to_le_bytes());
    s2.extend_from_slice(&[0x0F, 0x22, 0xD8]);
    s2.push(0xB9);
    s2.extend_from_slice(&0xC000_0080u32.to_le_bytes());
    s2.extend_from_slice(&[0x0F, 0x32, 0x0D, 0x00, 0x01, 0x00, 0x00, 0x0F, 0x30]);
    s2.extend_from_slice(&[
        0x0F, 0x20, 0xC0, 0x0D, 0x00, 0x00, 0x00, 0x80, 0x0F, 0x22, 0xC0,
    ]);
    s2.push(0xEA);
    s2.extend_from_slice(&((VTX_UEFI_ROM_GPA as u32) + u32::from(OFF_STAGE64)).to_le_bytes());
    s2.extend_from_slice(&0x0018u16.to_le_bytes());
    rom[usize::from(OFF_STAGE32)..usize::from(OFF_STAGE32) + s2.len()].copy_from_slice(&s2);

    // Simple EOI-only ISR for NVMe MSI.
    let mut isr = Asm64::default();
    isr.emit(&[0x50, 0x52]); // push rax; push rdx
    isr.mmio_write_u32(VTX_LAPIC_MMIO_BASE + 0xB0, 0);
    isr.emit(&[0x5A, 0x58, 0x48, 0xCF]); // pop rdx; pop rax; iretq
    rom[usize::from(OFF_NVME_ISR)..usize::from(OFF_NVME_ISR) + isr.code.len()]
        .copy_from_slice(&isr.code);

    let mut a = Asm64::default();
    a.mov_rsp_imm64(0x0008_0000);
    a.store_u32_mem(0x0009_0004, VTX_UEFI_STAGE64_MARKER);

    let rom_isr = VTX_UEFI_ROM_GPA + u64::from(OFF_NVME_ISR);
    let gate_lo = (rom_isr & 0xFFFF)
        | (0x0018u64 << 16)
        | (0x8E00u64 << 32)
        | (((rom_isr >> 16) & 0xFFFF) << 48);
    let idt_nvme = 0x0003_0000u64 + u64::from(VTX_UEFI_NVME_MSI_VECTOR) * 16;
    a.store_u64_mem(idt_nvme, gate_lo);
    a.store_u64_mem(idt_nvme + 8, rom_isr >> 32);
    a.store_u64_mem(0x0009_0100, 0x0FFF | (0x0003_0000u64 << 16));
    a.store_u32_mem(0x0009_0108, 0);
    a.mov_rax_imm64(0x0009_0100);
    a.emit(&[0x0F, 0x01, 0x18]);
    a.mmio_write_u32(VTX_LAPIC_MMIO_BASE + 0xF0, 0x0000_01FF);

    let nvme_ecam = VTX_PCIE_ECAM_BASE
        + VtxPciEcam::ecam_offset(
            VTX_UEFI_NVME_BDF.0,
            VTX_UEFI_NVME_BDF.1,
            VTX_UEFI_NVME_BDF.2,
            0,
        );
    let msi_off = VTX_PCI_MSI_CAP_OFF as u64;
    a.mmio_write_u32(nvme_ecam + msi_off + 4, VTX_LAPIC_MMIO_BASE as u32);
    a.mmio_write_u32(nvme_ecam + msi_off + 8, 0);
    a.mmio_write_u32(
        nvme_ecam + msi_off + 12,
        u32::from(VTX_UEFI_NVME_MSI_VECTOR),
    );
    a.mmio_write_u32(nvme_ecam + msi_off, 0x0081_0005);

    let nv = VTX_UEFI_NVME_BAR0_GPA;
    a.mmio_write_u32(nv + 0x24, 0x000F_000F);
    a.mmio_write_u32(nv + 0x28, VTX_UEFI_NVME_ASQ_GPA as u32);
    a.mmio_write_u32(nv + 0x2C, 0);
    a.mmio_write_u32(nv + 0x30, VTX_UEFI_NVME_ACQ_GPA as u32);
    a.mmio_write_u32(nv + 0x34, 0);
    a.mmio_write_u32(nv + 0x14, 0x0046_0001);

    a.store_u32_mem(VTX_UEFI_NVME_ASQ_GPA, (1 << 16) | 0x05);
    a.store_u64_mem(VTX_UEFI_NVME_ASQ_GPA + 24, VTX_UEFI_NVME_IOCQ1_GPA);
    a.store_u32_mem(VTX_UEFI_NVME_ASQ_GPA + 40, (15 << 16) | 1);
    a.store_u32_mem(VTX_UEFI_NVME_ASQ_GPA + 44, 0x3);
    a.mmio_write_u32(nv + 0x1000, 1);
    a.wait_msi();
    a.mmio_write_u32(nv + 0x1004, 1);

    let asq1 = VTX_UEFI_NVME_ASQ_GPA + 64;
    a.store_u32_mem(asq1, (2 << 16) | 0x01);
    a.store_u64_mem(asq1 + 24, VTX_UEFI_NVME_IOSQ1_GPA);
    a.store_u32_mem(asq1 + 40, (15 << 16) | 1);
    a.store_u32_mem(asq1 + 44, (1 << 16) | 1);
    a.mmio_write_u32(nv + 0x1000, 2);
    a.wait_msi();
    a.mmio_write_u32(nv + 0x1004, 2);

    let sq0 = VTX_UEFI_NVME_IOSQ1_GPA;
    a.store_u32_mem(sq0, (10 << 16) | 0x02);
    a.store_u32_mem(sq0 + 4, 1);
    a.store_u64_mem(sq0 + 24, VTX_PLAT_PE_IMAGE_BASE);
    a.store_u32_mem(sq0 + 40, VTX_UEFI_BOOTX64_LBA as u32);
    a.store_u32_mem(sq0 + 48, 7);
    a.mmio_write_u32(nv + 0x1008, 1);
    a.wait_msi();
    a.mmio_write_u32(nv + 0x100C, 1);

    let sq1 = VTX_UEFI_NVME_IOSQ1_GPA + 64;
    a.store_u32_mem(sq1, (11 << 16) | 0x02);
    a.store_u32_mem(sq1 + 4, 1);
    a.store_u64_mem(sq1 + 24, VTX_PLAT_PE_IMAGE_BASE + 0x1000);
    a.store_u32_mem(sq1 + 40, (VTX_UEFI_BOOTX64_LBA + 8) as u32);
    a.store_u32_mem(sq1 + 48, 7);
    a.mmio_write_u32(nv + 0x1008, 2);
    a.wait_msi();
    a.mmio_write_u32(nv + 0x100C, 2);

    let text_bytes = (VTX_UEFI_BOOTX64_BYTES - 0x200) as u64;
    a.mov_rsi_imm64(VTX_PLAT_PE_IMAGE_BASE + 0x200 + text_bytes - 1);
    a.mov_rdi_imm64(VTX_PLAT_PE_ENTRY_GPA + text_bytes - 1);
    a.mov_ecx_imm32(text_bytes as u32);
    a.emit(&[0xFD, 0xF3, 0xA4, 0xFC]);

    a.emit(&[0x31, 0xC9, 0x31, 0xD2]); // RCX=0, RDX=0
    a.mov_rax_imm64(VTX_PLAT_PE_ENTRY_GPA);
    a.emit(&[0xFF, 0xE0]); // jmp rax

    assert!(a.code.len() <= usize::from(OFF_STAGE16 - OFF_STAGE64));
    rom[usize::from(OFF_STAGE64)..usize::from(OFF_STAGE64) + a.code.len()].copy_from_slice(&a.code);
    rom
}
