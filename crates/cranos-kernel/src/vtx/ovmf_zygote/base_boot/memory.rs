use crate::sync::SpinMutex;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vtx_ept::{
    EptMemoryType, EptPermissions, EptPlan, EptRangeRequest, VmxCapabilities,
};
use cranos_runtime::vtx_ovmf_zygote::build_vtx_zygote_pe_loader_rom;
use cranos_runtime::win_platform::BOCHS_FB_GPA;

use super::super::super::ept::{EptTable, SparseVmFramesGuard};
use super::super::super::ovmf_platform::{
    VTX_OVMF_FB_CHUNKS, VTX_OVMF_RAM_CHUNKS, VTX_UEFI_LFB_CHUNKS, VTX_UEFI_RAM_CHUNKS,
    read_ovmf_firmware_from_esp,
};
use super::types::BootLayout;

pub(super) struct GuestMemory {
    pub(super) frames: SparseVmFramesGuard,
    pub(super) shared_ept: SpinMutex<EptTable>,
    pub(super) shared_eptp: u64,
    pub(super) fb_frames: Vec<u64>,
}

pub(super) fn plan_boot_layout() -> BootLayout {
    let ovmf_fw = read_ovmf_firmware_from_esp();
    let ovmf_present = ovmf_fw.is_some();
    let fw_bytes = ovmf_fw.unwrap_or_else(build_vtx_zygote_pe_loader_rom);
    let fw_len = fw_bytes.len();
    let fw_aligned = (fw_len as u64).div_ceil(PAGE_2M) * PAGE_2M;
    let fw_chunks = (fw_aligned / PAGE_2M) as usize;
    let flash_gpa = 0x1_0000_0000u64 - fw_aligned;
    let fw_start_off = (fw_aligned as usize) - fw_len;
    let ram_chunks = if ovmf_present {
        VTX_OVMF_RAM_CHUNKS
    } else {
        VTX_UEFI_RAM_CHUNKS
    };
    let fb_chunks = if ovmf_present {
        VTX_OVMF_FB_CHUNKS
    } else {
        VTX_UEFI_LFB_CHUNKS
    };
    let ram_bytes = (ram_chunks as u64) * PAGE_2M;
    let fb_bytes = (fb_chunks as u64) * PAGE_2M;
    let fb_start = ram_chunks;
    let fw_start = fb_start + fb_chunks;
    let total_chunks = fw_start + fw_chunks;
    BootLayout {
        ovmf_present,
        fw_bytes,
        fw_chunks,
        flash_gpa,
        fw_start_off,
        ram_chunks,
        fb_chunks,
        ram_bytes,
        fb_bytes,
        fb_start,
        fw_start,
        total_chunks,
    }
}

pub(super) fn prepare_guest_memory(
    caps: &VmxCapabilities,
    layout: &BootLayout,
) -> Result<GuestMemory, String> {
    let frames = SparseVmFramesGuard::acquire(layout.total_chunks)?;
    let fw_len = layout.fw_bytes.len();
    let mut copied = 0usize;
    while copied < fw_len {
        let off_in_window = layout.fw_start_off + copied;
        let chunk_i = off_in_window / (PAGE_2M as usize);
        let off_in_chunk = off_in_window % (PAGE_2M as usize);
        let take = (fw_len - copied).min((PAGE_2M as usize) - off_in_chunk);
        let hpa = frames.frames[layout.fw_start + chunk_i]
            .ok_or_else(|| format!("missing Phase 18 flash chunk {chunk_i}"))?;
        unsafe {
            core::ptr::copy_nonoverlapping(
                layout.fw_bytes.as_ptr().add(copied),
                (hpa as *mut u8).add(off_in_chunk),
                take,
            );
        }
        copied += take;
    }

    let mut ranges = Vec::with_capacity(layout.total_chunks);
    for (idx, slot) in frames.frames.iter().enumerate().take(layout.ram_chunks) {
        let hpa = slot.ok_or_else(|| format!("missing Phase 18 RAM chunk {idx}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: (idx as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        });
    }
    let mut fb_frames = Vec::with_capacity(layout.fb_chunks);
    for i in 0..layout.fb_chunks {
        let hpa = frames.frames[layout.fb_start + i]
            .ok_or_else(|| format!("missing Phase 18 FB chunk {i}"))?;
        fb_frames.push(hpa);
        ranges.push(EptRangeRequest {
            guest_gpa: BOCHS_FB_GPA + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        });
    }
    for i in 0..layout.fw_chunks {
        let hpa = frames.frames[layout.fw_start + i]
            .ok_or_else(|| format!("missing Phase 18 flash chunk {i}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: layout.flash_gpa + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        });
    }
    let plan = EptPlan::from_ranges(&ranges, caps.ept_2m_pages, caps.ept_execute_only)
        .map_err(|err| format!("Phase 18 EPT plan failed: {err:?}"))?;
    let shared_ept = SpinMutex::new(EptTable::from_plan(caps, &plan)?);
    let shared_eptp = shared_ept.lock().eptp();
    Ok(GuestMemory {
        frames,
        shared_ept,
        shared_eptp,
        fb_frames,
    })
}
