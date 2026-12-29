use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::vtx_ept::VmxCapabilities;
use cranos_runtime::vtx_mmio::VtxGuestSnapshot;
use cranos_runtime::vtx_ovmf_zygote::{VtxAgentBridge, VtxLapicSavedState};

use crate::sync::SpinMutex;

use super::super::super::ept::{EptTable, SparseVmFramesGuard};
use super::super::super::ovmf_platform::VtxOvmfDevices;
use super::super::ap_worker::ApOut;
use super::super::smp_mem::{FrameBackedGuestMem, OvmfSmpCoord};

pub(in crate::vtx::ovmf_zygote) struct BspOut {
    pub(in crate::vtx::ovmf_zygote) host_apic: u32,
    pub(in crate::vtx::ovmf_zygote) exits: u32,
    pub(in crate::vtx::ovmf_zygote) boot_us: u64,
    pub(in crate::vtx::ovmf_zygote) agent_handshake_ok: bool,
    pub(in crate::vtx::ovmf_zygote) agent_gen: u64,
    pub(in crate::vtx::ovmf_zygote) work_buf_gpa: u64,
    pub(in crate::vtx::ovmf_zygote) vcpu_snap: Option<VtxGuestSnapshot>,
    pub(in crate::vtx::ovmf_zygote) lapic_saved: Option<VtxLapicSavedState>,
    pub(in crate::vtx::ovmf_zygote) err: Option<String>,
}

pub(in crate::vtx::ovmf_zygote) struct BaseBootCtx<'a> {
    pub(in crate::vtx::ovmf_zygote) caps: VmxCapabilities,
    pub(in crate::vtx::ovmf_zygote) fw_chunks: usize,
    pub(in crate::vtx::ovmf_zygote) flash_gpa: u64,
    pub(in crate::vtx::ovmf_zygote) ram_chunks: usize,
    pub(in crate::vtx::ovmf_zygote) fb_chunks: usize,
    pub(in crate::vtx::ovmf_zygote) ram_bytes: u64,
    pub(in crate::vtx::ovmf_zygote) fb_bytes: u64,
    pub(in crate::vtx::ovmf_zygote) fb_start: usize,
    pub(in crate::vtx::ovmf_zygote) fw_start: usize,
    pub(in crate::vtx::ovmf_zygote) frames: &'a SparseVmFramesGuard,
    pub(in crate::vtx::ovmf_zygote) shared_ept: &'a SpinMutex<EptTable>,
    pub(in crate::vtx::ovmf_zygote) shared_eptp: u64,
    pub(in crate::vtx::ovmf_zygote) vcpu_count: u8,
    pub(in crate::vtx::ovmf_zygote) tsc_hz: u64,
    pub(in crate::vtx::ovmf_zygote) dev_box: &'a SpinMutex<VtxOvmfDevices>,
    pub(in crate::vtx::ovmf_zygote) coord: &'a OvmfSmpCoord,
    pub(in crate::vtx::ovmf_zygote) bsp_res: &'a SpinMutex<Option<BspOut>>,
    pub(in crate::vtx::ovmf_zygote) ap_res: &'a SpinMutex<Option<ApOut>>,
    pub(in crate::vtx::ovmf_zygote) agent_mutex: &'a SpinMutex<&'a mut VtxAgentBridge>,
}

impl<'a> BaseBootCtx<'a> {
    pub(super) fn guest_mem(&self, bochs_fb_gpa: u64) -> FrameBackedGuestMem<'a> {
        FrameBackedGuestMem {
            frames: self.frames,
            ram_chunks: self.ram_chunks,
            fb_start: self.fb_start,
            fb_chunks: self.fb_chunks,
            bochs_fb_gpa,
            flash_start: self.fw_start,
            flash_chunks: self.fw_chunks,
            flash_gpa: self.flash_gpa,
        }
    }
}

pub(super) struct VmcallState {
    pub(super) agent_handshake_ok: bool,
    pub(super) agent_gen: u64,
    pub(super) work_buf_gpa: u64,
    pub(super) reply_buf: Vec<u8>,
}

pub(super) enum VmcallOutcome {
    Continue,
    Checkpoint,
    Error(String),
}
