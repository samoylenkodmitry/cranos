use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::vtx_mmio::VtxGuestSnapshot;
use cranos_runtime::vtx_ovmf_zygote::VtxLapicSavedState;

use super::super::ap_worker::ApOut;
use super::super::bsp_worker::BspOut;

pub(in crate::vtx) struct ZygoteBaseBootResult {
    pub(in crate::vtx) ovmf_present: bool,
    pub(in crate::vtx) ovmf_boot_us: u64,
    pub(in crate::vtx) ovmf_exits: u32,
    pub(in crate::vtx) ovmf_nvme_reads: u64,
    pub(in crate::vtx) ovmf_vbe_width: u16,
    pub(in crate::vtx) ovmf_vbe_height: u16,
    pub(in crate::vtx) vcpu0_host_apic: u32,
    pub(in crate::vtx) vcpu1_host_apic: u32,
    pub(in crate::vtx) both_in_vmx_simultaneously: bool,
    pub(in crate::vtx) ap_sipi_wakeups: u32,
    pub(in crate::vtx) ap_exits: u32,
    pub(in crate::vtx) agent_handshake_ok: bool,
    pub(in crate::vtx) bundle: Vec<u8>,
    pub(in crate::vtx) persist_us: u64,
    pub(in crate::vtx) persist_compression_ratio_x100: u32,
    pub(in crate::vtx) persist_zero_pages_elided: u32,
    pub(in crate::vtx) persist_nonzero_ram_pages: u32,
    pub(in crate::vtx) persist_nonzero_fb_pages: u32,
    pub(in crate::vtx) ram_chunks: usize,
    pub(in crate::vtx) fb_chunks: usize,
    pub(in crate::vtx) fw_chunks: usize,
    pub(in crate::vtx) flash_gpa: u64,
    pub(in crate::vtx) fw_start_off: usize,
    pub(in crate::vtx) fw_bytes: Vec<u8>,
    pub(in crate::vtx) gop_crc_base: u32,
    pub(in crate::vtx) debugcon_tail: String,
}

pub(super) struct BootLayout {
    pub(super) ovmf_present: bool,
    pub(super) fw_bytes: Vec<u8>,
    pub(super) fw_chunks: usize,
    pub(super) flash_gpa: u64,
    pub(super) fw_start_off: usize,
    pub(super) ram_chunks: usize,
    pub(super) fb_chunks: usize,
    pub(super) ram_bytes: u64,
    pub(super) fb_bytes: u64,
    pub(super) fb_start: usize,
    pub(super) fw_start: usize,
    pub(super) total_chunks: usize,
}

pub(super) struct WorkersOutcome {
    pub(super) bsp: BspOut,
    pub(super) bsp_snap: VtxGuestSnapshot,
    pub(super) bsp_lapic: VtxLapicSavedState,
    pub(super) ap: Option<ApOut>,
}
