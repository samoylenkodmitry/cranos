use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vtx_ept::{
    EptMemoryType, EptPermissions, EptPlan, EptRangeRequest, VmxCapabilities,
};
use cranos_runtime::vtx_uefi_ovmf::{
    VTX_UEFI_BOCHS_LFB_GPA, VTX_UEFI_BOCHS_LFB_SIZE, VTX_UEFI_GUEST_RAM_BYTES, VTX_UEFI_ROM_GPA,
    VTX_UEFI_ROM_SIZE,
};

use crate::vtx::ept::{EptTable, SparseVmFramesGuard};

pub(in crate::vtx) const VTX_UEFI_RAM_CHUNKS: usize = VTX_UEFI_GUEST_RAM_BYTES / (PAGE_2M as usize); // 16 x 2 MiB
pub(in crate::vtx) const VTX_UEFI_LFB_CHUNKS: usize = VTX_UEFI_BOCHS_LFB_SIZE / (PAGE_2M as usize); // 2 x 2 MiB
pub(in crate::vtx::ovmf_platform) const VTX_UEFI_ROM_CHUNK_IDX: usize =
    VTX_UEFI_RAM_CHUNKS + VTX_UEFI_LFB_CHUNKS; // chunk 18
pub(in crate::vtx::ovmf_platform) const VTX_UEFI_TOTAL_CHUNKS: usize = VTX_UEFI_ROM_CHUNK_IDX + 1; // 19 x 2 MiB = 38 MiB

pub(in crate::vtx::ovmf_platform) fn build_uefi_ept(
    caps: &VmxCapabilities,
    frames: &SparseVmFramesGuard,
    read_only_cow: bool,
) -> Result<EptTable, String> {
    let rw_perms = if read_only_cow {
        EptPermissions::RX
    } else {
        EptPermissions::RWX
    };
    let mut ranges = Vec::with_capacity(VTX_UEFI_TOTAL_CHUNKS);
    // 1. 32 MiB Guest RAM (`0x0000_0000..0x0200_0000`, 16 x 2 MiB EPT hugepages).
    for idx in 0..VTX_UEFI_RAM_CHUNKS {
        let hpa = frames
            .frames
            .get(idx)
            .and_then(|x| *x)
            .ok_or_else(|| format!("missing UEFI RAM frame {idx}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: (idx as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: rw_perms,
            ignore_pat: false,
        });
    }
    // 2. 4 MiB Bochs VBE GOP LFB (`0xC000_0000..0xC040_0000`, 2 x 2 MiB EPT hugepages).
    for i in 0..VTX_UEFI_LFB_CHUNKS {
        let idx = VTX_UEFI_RAM_CHUNKS + i;
        let hpa = frames
            .frames
            .get(idx)
            .and_then(|x| *x)
            .ok_or_else(|| format!("missing UEFI LFB frame {i}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: VTX_UEFI_BOCHS_LFB_GPA + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: rw_perms,
            ignore_pat: false,
        });
    }
    // 3. 64 KiB UEFI Reset-Vector Flash ROM (`0xFFFF_0000..0x1_0000_0000`, 16 x 4 KiB RX leaves).
    let rom_hpa = frames
        .frames
        .get(VTX_UEFI_ROM_CHUNK_IDX)
        .and_then(|x| *x)
        .ok_or_else(|| String::from("missing UEFI ROM frame"))?;
    ranges.push(EptRangeRequest {
        guest_gpa: VTX_UEFI_ROM_GPA,
        host_hpa: rom_hpa,
        size: VTX_UEFI_ROM_SIZE as u64,
        memory_type: EptMemoryType::WriteBack,
        permissions: EptPermissions::RX,
        ignore_pat: false,
    });

    let plan = EptPlan::from_ranges(&ranges, caps.ept_2m_pages, caps.ept_execute_only)
        .map_err(|err| format!("failed to build UEFI EPT plan: {err:?}"))?;
    let mut ept = EptTable::from_plan(caps, &plan)?;
    let _ = ept.enable_ad_bits()?;
    Ok(ept)
}

pub(in crate::vtx::ovmf_platform) fn read_lfb_from_sparse_frames(
    frames: &SparseVmFramesGuard,
    gpa: u64,
    dst: &mut [u8],
) -> bool {
    let Some(off_in_lfb) = gpa.checked_sub(VTX_UEFI_BOCHS_LFB_GPA) else {
        return false;
    };
    let mut done = 0usize;
    while done < dst.len() {
        let cur = off_in_lfb + (done as u64);
        let lfb_chunk = (cur / PAGE_2M) as usize;
        if lfb_chunk >= VTX_UEFI_LFB_CHUNKS {
            return false;
        }
        let Some(Some(hpa)) = frames.frames.get(VTX_UEFI_RAM_CHUNKS + lfb_chunk) else {
            return false;
        };
        let off = (cur & (PAGE_2M - 1)) as usize;
        let take = (dst.len() - done).min((PAGE_2M as usize) - off);
        unsafe {
            core::ptr::copy_nonoverlapping(
                (*hpa as *const u8).add(off),
                dst.as_mut_ptr().add(done),
                take,
            );
        }
        done += take;
    }
    true
}
