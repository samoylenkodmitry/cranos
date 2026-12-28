use crate::cpu;
use crate::sync::SpinMutex;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;
use cranos_runtime::guest_acpi::GuestAcpiConfig;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::ioapic::VirtualIoapic;
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::virtual_e1000::VirtualE1000;
use cranos_runtime::virtual_nvme::VirtualNvme;
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::virtual_xhci::VirtualXhci;
use cranos_runtime::vlapic::{APIC_BASE_EN, VirtualLapic};
use cranos_runtime::vtx_ept::{
    EptMemoryType, EptPermissions, EptPlan, EptRangeRequest, VmxCapabilities,
};
use cranos_runtime::vtx_ovmf_platform::{VtxLegacyPcPorts, VtxShadowMtrrs};
use cranos_runtime::vtx_ovmf_zygote::{
    VtxAgentBridge, VtxOvmfZygoteMeta, VtxPersistedOvmfZygote, build_vtx_zygote_boot_disk,
    build_vtx_zygote_pe_loader_rom,
};
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use cranos_runtime::vtx_snd_mp::VtxParallelPlan;
use cranos_runtime::win_platform::{
    AcpiPm, BOCHS_FB_GPA, BochsVbe, FwCfg, Ps2Controller, RtcUtc, VirtualCmos, VirtualHpet,
};

use super::super::ept::{EptTable, SparseVmFramesGuard};
use super::super::ovmf_platform::{
    VTX_OVMF_FB_CHUNKS, VTX_OVMF_RAM_CHUNKS, VTX_UEFI_LFB_CHUNKS, VTX_UEFI_RAM_CHUNKS,
    VtxOvmfDevices, read_ovmf_firmware_from_esp,
};

use super::ap_worker::{ApOut, run_ap_worker};
use super::bsp_worker::{BaseBootCtx, BspOut, run_bsp_worker};
use super::smp_mem::OvmfSmpCoord;
use super::vcpu_snap::scan_fb_banner_crc_frames;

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

pub(in crate::vtx) fn boot_and_persist_ovmf_zygote(
    caps: VmxCapabilities,
    utc: RtcUtc,
    agent_bridge: &mut VtxAgentBridge,
) -> Result<ZygoteBaseBootResult, String> {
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

    let frames = SparseVmFramesGuard::acquire(total_chunks)?;
    let mut copied = 0usize;
    while copied < fw_len {
        let off_in_window = fw_start_off + copied;
        let chunk_i = off_in_window / (PAGE_2M as usize);
        let off_in_chunk = off_in_window % (PAGE_2M as usize);
        let take = (fw_len - copied).min((PAGE_2M as usize) - off_in_chunk);
        let hpa = frames.frames[fw_start + chunk_i]
            .ok_or_else(|| format!("missing Phase 18 flash chunk {chunk_i}"))?;
        unsafe {
            core::ptr::copy_nonoverlapping(
                fw_bytes.as_ptr().add(copied),
                (hpa as *mut u8).add(off_in_chunk),
                take,
            );
        }
        copied += take;
    }

    let mut ranges = Vec::with_capacity(total_chunks);
    for (idx, slot) in frames.frames.iter().enumerate().take(ram_chunks) {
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
    let mut fb_frames = Vec::with_capacity(fb_chunks);
    for i in 0..fb_chunks {
        let hpa =
            frames.frames[fb_start + i].ok_or_else(|| format!("missing Phase 18 FB chunk {i}"))?;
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
    for i in 0..fw_chunks {
        let hpa = frames.frames[fw_start + i]
            .ok_or_else(|| format!("missing Phase 18 flash chunk {i}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: flash_gpa + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        });
    }
    let plan = EptPlan::from_ranges(&ranges, caps.ept_2m_pages, caps.ept_execute_only)
        .map_err(|err| format!("Phase 18 EPT plan failed: {err:?}"))?;
    let shared_ept = SpinMutex::new(EptTable::from_plan(&caps, &plan)?);
    let shared_eptp = shared_ept.lock().eptp();

    let vcpu_count: u8 = if ovmf_present { 2 } else { 1 };
    let ram_layout = GuestRamLayout::new(ram_bytes as usize);
    let acpi_cfg = GuestAcpiConfig::new(vcpu_count, ram_layout);
    let start_ns = cpu::now_nanos();
    let tsc_hz = cpu::tsc_hz().max(1_000_000_000);
    let disk = build_vtx_zygote_boot_disk();
    let nvme = VirtualNvme::new_namespace_specs(alloc::vec![disk.namespace_spec()]);
    let dev_box = SpinMutex::new(VtxOvmfDevices {
        pci: VirtualPciBus::new(),
        vbe: BochsVbe::new(),
        nvme,
        disk,
        xhci: VirtualXhci::new(),
        e1000: VirtualE1000::new(true),
        ioapic: VirtualIoapic::new(0),
        hpet: VirtualHpet::new(start_ns),
        acpi_pm: AcpiPm::new(start_ns),
        cmos: VirtualCmos::new(ram_layout, vcpu_count),
        fw_cfg: FwCfg::new(&acpi_cfg),
        lapic: VirtualLapic::for_pc_firmware(0, tsc_hz),
        irr: [0u64; 4],
        apic_base: VTX_LAPIC_MMIO_BASE | APIC_BASE_EN | (1 << 8),
        mtrrs: VtxShadowMtrrs::new(),
        legacy: VtxLegacyPcPorts::default(),
        ps2: Ps2Controller::new(),
        uart_ier: 0,
        uart_lcr: 0,
        uart_mcr: 0,
        uart_scr: 0,
        debug_log: Vec::with_capacity(4096),
        bochs_fb_gpa: BOCHS_FB_GPA,
        fb_frames,
        utc,
    });

    let coord = OvmfSmpCoord::new();
    let worker_snap = crate::smp::parallel_worker_snapshot();
    let mp_plan = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores);
    let run_dual_core = ovmf_present && mp_plan.is_some();

    let bsp_res: SpinMutex<Option<BspOut>> = SpinMutex::new(None);
    let ap_res: SpinMutex<Option<ApOut>> = SpinMutex::new(None);
    let agent_mutex = SpinMutex::new(agent_bridge);
    let ctx = BaseBootCtx {
        caps,
        fw_chunks,
        flash_gpa,
        ram_chunks,
        fb_chunks,
        ram_bytes,
        fb_bytes,
        fb_start,
        fw_start,
        frames: &frames,
        shared_ept: &shared_ept,
        shared_eptp,
        vcpu_count,
        tsc_hz,
        dev_box: &dev_box,
        coord: &coord,
        bsp_res: &bsp_res,
        ap_res: &ap_res,
        agent_mutex: &agent_mutex,
    };

    if run_dual_core && let Some(plan_mp) = mp_plan {
        crate::smp::parallel_run(plan_mp.parallel_workers, &|worker_id, _total| {
            if worker_id == plan_mp.worker_a {
                run_bsp_worker(&ctx, true);
            } else if worker_id == plan_mp.worker_b {
                run_ap_worker(&ctx);
            }
        });
    } else {
        run_bsp_worker(&ctx, false);
    }

    let bsp = bsp_res
        .lock()
        .take()
        .ok_or_else(|| String::from("Phase 18 BSP worker produced no outcome"))?;
    if let Some(err) = bsp.err {
        return Err(err);
    }
    let bsp_snap = bsp
        .vcpu_snap
        .ok_or_else(|| String::from("Phase 18 missing BSP CRNVTXS1 snapshot"))?;
    let bsp_lapic = bsp
        .lapic_saved
        .ok_or_else(|| String::from("Phase 18 missing BSP LAPIC state"))?;

    let ap = ap_res.lock().take();
    if let Some(ref a) = ap
        && let Some(ref e) = a.err
    {
        return Err(e.clone());
    }

    let dev = dev_box.into_inner();
    let now_ns = cpu::now_nanos();
    let gop_crc_base = scan_fb_banner_crc_frames(&frames, fb_start, dev.vbe.xres);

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
        ovmf_real_boot: ovmf_present,
    };

    let persist_t0 = cpu::now_nanos();
    let (bundle, pstats) = VtxPersistedOvmfZygote::encode_from_readers(
        &meta,
        ram_bytes,
        fb_bytes,
        |page_idx, dst| {
            let gpa = u64::from(page_idx) * PAGE_4K;
            frames.read_gpa(gpa, dst)
        },
        |page_idx, dst| {
            let off = (page_idx as usize) * 4096;
            let chunk = off / (PAGE_2M as usize);
            let in_chunk = off % (PAGE_2M as usize);
            let Some(hpa) = frames.frames.get(fb_start + chunk).copied().flatten() else {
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

    let out = ZygoteBaseBootResult {
        ovmf_present,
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
        ram_chunks,
        fb_chunks,
        fw_chunks,
        flash_gpa,
        fw_start_off,
        fw_bytes,
        gop_crc_base,
        debugcon_tail,
    };

    // Explicitly destroy EVERY resource from Step 1 so caller verifies `arena_bytes_mid == 0`!
    drop(dev);
    drop(shared_ept);
    drop(frames);
    Ok(out)
}
