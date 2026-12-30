use crate::cpu;
use alloc::format;
use alloc::string::String;
use core::sync::atomic::Ordering;
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_ovmf_zygote::{VtxOvmfZygoteMeta, VtxPersistedOvmfZygote};

use super::super::super::ept::SparseVmFramesGuard;
use super::super::super::ovmf_platform::VtxOvmfDevices;
use super::super::smp_mem::OvmfSmpCoord;
use super::super::vcpu_snap::scan_fb_banner_crc_frames;
use super::types::{BootLayout, WorkersOutcome, ZygoteBaseBootResult};

pub(super) fn encode_and_assemble_result(
    layout: BootLayout,
    dev: &VtxOvmfDevices,
    frames: &SparseVmFramesGuard,
    coord: &OvmfSmpCoord,
    outcome: WorkersOutcome,
) -> Result<ZygoteBaseBootResult, String> {
    let WorkersOutcome {
        bsp,
        bsp_snap,
        bsp_lapic,
        ap,
    } = outcome;
    let now_ns = cpu::now_nanos();
    let gop_crc_base = scan_fb_banner_crc_frames(frames, layout.fb_start, dev.vbe.xres);

    let mut vcpu_blobs = alloc::vec![bsp_snap.encode()];
    let mut lapic_states = alloc::vec![bsp_lapic];
    if let Some(ref a) = ap
        && let (Some(asnap), Some(alap)) = (&a.vcpu_snap, a.lapic_saved)
    {
        vcpu_blobs.push(asnap.encode());
        lapic_states.push(alap);
    }

    let meta = VtxOvmfZygoteMeta {
        vcpu_blobs,
        lapic_states,
        pci_blob: dev.pci.encode_snapshot(),
        nvme_blob: dev.nvme.encode_snapshot(),
        xhci_blob: dev.xhci.encode_snapshot(),
        e1000_blob: dev.e1000.encode_snapshot(),
        vbe_blob: dev.vbe.encode_snapshot(),
        ioapic_blob: dev.ioapic.encode_snapshot(),
        hpet_blob: dev.hpet.encode_snapshot(now_ns),
        acpi_pm_blob: dev.acpi_pm.encode_snapshot(now_ns),
        cmos_blob: dev.cmos.encode_snapshot(),
        fw_cfg_blob: dev.fw_cfg.encode_snapshot(),
        ps2_blob: dev.ps2.encode_snapshot(),
        mtrrs_bytes: dev.mtrrs.encode_snapshot(),
        bochs_fb_gpa: dev.bochs_fb_gpa,
        work_buf_gpa: bsp.work_buf_gpa,
        agent_gen: bsp.agent_gen,
        gop_frame_base_crc: gop_crc_base,
        ovmf_real_boot: layout.ovmf_present,
    };

    let persist_t0 = cpu::now_nanos();
    let (bundle, pstats) = VtxPersistedOvmfZygote::encode_from_readers(
        &meta,
        layout.ram_bytes,
        layout.fb_bytes,
        |page_idx, dst| {
            let gpa = u64::from(page_idx) * PAGE_4K;
            frames.read_gpa(gpa, dst)
        },
        |page_idx, dst| {
            let off = (page_idx as usize) * 4096;
            let chunk = off / (PAGE_2M as usize);
            let in_chunk = off % (PAGE_2M as usize);
            let Some(hpa) = frames
                .frames
                .get(layout.fb_start + chunk)
                .copied()
                .flatten()
            else {
                return false;
            };
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (hpa as *const u8).add(in_chunk),
                    dst.as_mut_ptr(),
                    4096,
                );
            }
            true
        },
    )
    .map_err(|err| format!("CRNVTXW2 persist encode failed: {err:?}"))?;
    let persist_us = cpu::now_nanos().saturating_sub(persist_t0) / 1_000;

    let debug_str = String::from_utf8_lossy(&dev.debug_log);
    let tail_start = debug_str.len().saturating_sub(600);
    let mut s = tail_start;
    while s < debug_str.len() && !debug_str.is_char_boundary(s) {
        s += 1;
    }
    let debugcon_tail = String::from(&debug_str[s..]);

    Ok(ZygoteBaseBootResult {
        ovmf_present: layout.ovmf_present,
        ovmf_boot_us: bsp.boot_us,
        ovmf_exits: bsp.exits,
        ovmf_nvme_reads: dev.disk.reads(),
        ovmf_vbe_width: dev.vbe.xres,
        ovmf_vbe_height: dev.vbe.yres,
        vcpu0_host_apic: bsp.host_apic,
        vcpu1_host_apic: ap.as_ref().map_or(bsp.host_apic, |a| a.host_apic),
        both_in_vmx_simultaneously: coord.both_in_vmx.load(Ordering::Acquire),
        ap_sipi_wakeups: coord.ap_sipi_wakeups.load(Ordering::Acquire),
        ap_exits: ap.as_ref().map_or(0, |a| a.exits),
        agent_handshake_ok: bsp.agent_handshake_ok,
        bundle,
        persist_us,
        persist_compression_ratio_x100: pstats.compression_ratio_x100,
        persist_zero_pages_elided: pstats.zero_pages_elided,
        persist_nonzero_ram_pages: pstats.nonzero_ram_pages,
        persist_nonzero_fb_pages: pstats.nonzero_fb_pages,
        ram_chunks: layout.ram_chunks,
        fb_chunks: layout.fb_chunks,
        fw_chunks: layout.fw_chunks,
        flash_gpa: layout.flash_gpa,
        fw_start_off: layout.fw_start_off,
        fw_bytes: layout.fw_bytes,
        gop_crc_base,
        debugcon_tail,
    })
}
