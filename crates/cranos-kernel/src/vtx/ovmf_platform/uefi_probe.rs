use crate::{cpu, mem};
use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_ept::EFER_LMA;
use cranos_runtime::vtx_mmio::{VtxIrqInjector, crc32_ieee};
use cranos_runtime::vtx_uefi_ovmf::{
    VBE_DISPI_ID5, VTX_UEFI_BOCHS_DEVICE_ID, VTX_UEFI_BOCHS_LFB_GPA, VTX_UEFI_BOCHS_VENDOR_ID,
    VTX_UEFI_BOOT_LBA, VTX_UEFI_BOOT_SECTOR_MAGIC, VTX_UEFI_CLONE_LBA, VTX_UEFI_CLONE_SECTOR_MAGIC,
    VTX_UEFI_CLONE_TAG, VTX_UEFI_GUEST_RAM_BYTES, VTX_UEFI_MAILBOX_GPA, VTX_UEFI_NVME_BAR0_GPA,
    VTX_UEFI_NVME_CLASS_REV, VTX_UEFI_NVME_DEVICE_ID, VTX_UEFI_NVME_LBA2_GPA,
    VTX_UEFI_NVME_LBA4_GPA, VTX_UEFI_NVME_VENDOR_ID, VTX_UEFI_RESET_CS_BASE, VTX_UEFI_RESET_RIP,
    VTX_UEFI_STAGE32_MARKER, VTX_UEFI_STAGE64_MARKER, VtxUefiMailbox, VtxUefiPlatform,
    VtxUefiProbeSummary, VtxUefiSnapshot, build_vtx_uefi_rom, uefi_reset_vector_guest_state,
};
use cranos_runtime::win_platform::RtcUtc;

use super::super::ept::{GuestRamBacking, SparseVmFramesGuard};
use super::super::vcpu::VtxVcpu;
use super::super::vmx_ops::{
    VmxRootGuard, VtxGuestRegs, format_vtx_probe_err_fields, merge_json_object, probe,
};

use super::uefi_vcpu::{
    UefiLoopStop, VTX_UEFI_ROM_CHUNK_IDX, VTX_UEFI_TOTAL_CHUNKS, build_uefi_ept,
    read_lfb_from_sparse_frames,
};

/// Runs the Intel VT-x Phase 16 UEFI/OVMF reset-vector, `fw_cfg`, CMOS/RTC, ACPI PM Timer,
/// PCIe NVMe + MSI, Bochs VBE GOP, and sub-millisecond `CRNVTXU1` CoW fork probe
/// (`POST /vm/vtx_uefi_ovmf_probe`).
pub fn run_vtx_uefi_ovmf_probe() -> (&'static str, String) {
    let vtx_probe = probe();
    let Some(caps) = vtx_probe.caps else {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_uefi_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    };
    if !vtx_probe.is_ready() || !caps.unrestricted_guest {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("unrestricted guest unsupported");
        return (
            "501 Not Implemented",
            format_uefi_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }

    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 26,
        hour: 8,
        minute: 15,
        second: 42,
    };

    let run_res: Result<(VtxUefiProbeSummary, serde_json::Value), String> = (|| {
        let frames = SparseVmFramesGuard::acquire(VTX_UEFI_TOTAL_CHUNKS)?;
        // Copy 64 KiB UEFI flash ROM into chunk 18.
        let rom = build_vtx_uefi_rom();
        let rom_hpa = frames.frames[VTX_UEFI_ROM_CHUNK_IDX]
            .ok_or_else(|| String::from("missing UEFI ROM HPA"))?;
        unsafe {
            core::ptr::copy_nonoverlapping(rom.as_ptr(), rom_hpa as *mut u8, rom.len());
        }

        let vmx_root = VmxRootGuard::enter(caps)?;
        let start_ns = cpu::now_nanos();
        let mut base_plat = VtxUefiPlatform::new(VTX_UEFI_GUEST_RAM_BYTES, start_ns, utc);
        let reset_guest = uefi_reset_vector_guest_state(&caps)
            .map_err(|err| format!("reset vector VMCS build failed: {err:?}"))?;
        let base_ept = build_uefi_ept(&caps, &frames, false)?;
        let mut base_vcpu = VtxVcpu::new_configured_inner(
            caps,
            base_ept,
            GuestRamBacking::ExternalBorrowed,
            reset_guest,
            VtxGuestRegs::default(),
            VtxIrqInjector::new(),
            Some(&vmx_root),
        )?;
        let base_vpid = base_vcpu.vpid;

        let boot_t0 = cpu::now_nanos();
        let (base_exits, guest_efer, guest_cs_ar) =
            match base_vcpu.run_uefi_stage_loop(&mut base_plat, false, 4096)? {
                UefiLoopStop::Checkpoint {
                    exits,
                    guest_efer,
                    guest_cs_ar,
                } => (exits, guest_efer, guest_cs_ar),
                UefiLoopStop::Done { .. } => {
                    return Err(String::from("base UEFI VM hit DONE before CHECKPOINT"));
                }
            };
        let uefi_boot_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;

        let mut mb_bytes = [0u8; 128];
        if !base_vcpu.read_guest_gpa_slice(VTX_UEFI_MAILBOX_GPA, &mut mb_bytes) {
            return Err(String::from("failed reading base UEFI mailbox"));
        }
        let base_mb = VtxUefiMailbox::decode(&mb_bytes);

        let transitioned_16_to_32_to_64 = (guest_efer & EFER_LMA) != 0
            && (guest_cs_ar & (1 << 13)) != 0
            && base_mb.stage32_marker == VTX_UEFI_STAGE32_MARKER
            && base_mb.stage64_marker == VTX_UEFI_STAGE64_MARKER;

        let fw_cfg_verified = base_mb.fw_cfg_sig == u32::from_le_bytes(*b"QEMU")
            && base_mb.fw_cfg_dma_hi_sig == u32::from_le_bytes(*b"QEMU")
            && base_mb.fw_cfg_dma_lo_sig == u32::from_le_bytes(*b" CFG")
            && base_mb.fw_cfg_dma_status == 0
            && base_mb.fw_cfg_e820_len == (VTX_UEFI_GUEST_RAM_BYTES as u64)
            && base_plat.fw_cfg.dma_ops() >= 1;

        let cmos_rtc_verified = base_mb.cmos_packed == 0x2601_0080;
        let pm_timer_monotonic = base_mb.pm_timer_t1 > base_mb.pm_timer_t0;

        let expected_nvme_id =
            u32::from(VTX_UEFI_NVME_VENDOR_ID) | (u32::from(VTX_UEFI_NVME_DEVICE_ID) << 16);
        let expected_bochs_id =
            u32::from(VTX_UEFI_BOCHS_VENDOR_ID) | (u32::from(VTX_UEFI_BOCHS_DEVICE_ID) << 16);
        let pcie_nvme_probed = base_mb.nvme_pci_id == expected_nvme_id
            && base_mb.nvme_pci_class == VTX_UEFI_NVME_CLASS_REV
            && (base_mb.nvme_bar0 & !0xF) == (VTX_UEFI_NVME_BAR0_GPA as u32)
            && base_mb.bochs_pci_id == expected_bochs_id
            && (base_mb.bochs_bar0 & !0xF) == (VTX_UEFI_BOCHS_LFB_GPA as u32)
            && base_mb.nvme_vs == 0x0001_0400
            && (base_mb.nvme_csts & 1) == 1;

        let nvme_msi_count_base = base_mb.nvme_msi_count;
        let nvme_msi_delivered = nvme_msi_count_base >= 4 && base_plat.nvme.msi_deliveries() >= 4;

        let mut sec2 = [0u8; 512];
        if !base_vcpu.read_guest_gpa_slice(VTX_UEFI_NVME_LBA2_GPA, &mut sec2) {
            return Err(String::from("failed reading LBA 2 DMA buffer from base VM"));
        }
        let lba2_crc = crc32_ieee(&sec2);
        let expected_lba2_crc = base_plat
            .disk
            .sector_crc32(VTX_UEFI_BOOT_LBA)
            .ok_or_else(|| String::from("missing expected LBA 2 CRC"))?;
        let nvme_sector_crc_ok =
            lba2_crc == expected_lba2_crc && base_mb.nvme_lba2_magic == VTX_UEFI_BOOT_SECTOR_MAGIC;

        let bochs_gop_enabled =
            base_mb.vbe_id == u32::from(VBE_DISPI_ID5) && base_plat.gop.is_lfb_enabled();
        let frame1 = base_plat
            .gop
            .scan_lfb_digest(|g, d| base_vcpu.read_guest_gpa_slice(g, d))
            .ok_or_else(|| String::from("failed computing Bochs GOP Frame 1 digest"))?;

        // Capture, encode, verify, and decode `CRNVTXU1` authenticated UEFI snapshot!
        let vcpu_snap = base_vcpu.capture_snapshot(VTX_UEFI_GUEST_RAM_BYTES as u64)?;
        let uefi_snap = base_plat.capture_uefi_snapshot(vcpu_snap, frame1.crc32, lba2_crc);
        let encoded_snap = uefi_snap.encode();
        let snapshot_bytes = encoded_snap.len();
        let decoded_snap = VtxUefiSnapshot::decode(&encoded_snap)
            .map_err(|err| format!("CRNVTXU1 decode failed: {err:?}"))?;
        let snapshot_crc_ok = decoded_snap == uefi_snap;
        let decoded_vcpu = decoded_snap
            .decode_vcpu()
            .map_err(|err| format!("CRNVTXU1 vCPU decode failed: {err:?}"))?;

        // Release Base VMCS cleanly before launching CoW Clone directly in 64-bit Long Mode.
        drop(base_vcpu);

        // Pre-instantiate the static platform scaffold (disk + ACPI fw_cfg blobs) once, then
        // time the live sub-millisecond CoW fork: CoW EPT + snapshot restore + VMCS + clone run!
        let mut clone_plat = VtxUefiPlatform::new(VTX_UEFI_GUEST_RAM_BYTES, start_ns, utc);
        let fork_t0 = cpu::now_nanos();
        clone_plat
            .restore_uefi_snapshot(&decoded_snap)
            .map_err(|err| format!("restore_uefi_snapshot failed: {err}"))?;
        let clone_ept = build_uefi_ept(&caps, &frames, true)?;
        let mut clone_regs = VtxGuestRegs::from_arch_regs(decoded_vcpu.state.regs);
        clone_regs.rax = VTX_UEFI_CLONE_TAG;
        let clone_guest = decoded_vcpu.state.to_vmcs_guest_state();
        let clone_irq = VtxIrqInjector::from_raw(
            decoded_vcpu.state.pending_irqs,
            decoded_vcpu.state.pending_nmi,
        );
        let mut clone_vcpu = VtxVcpu::new_configured_inner(
            caps,
            clone_ept,
            GuestRamBacking::ExternalBorrowed,
            clone_guest,
            clone_regs,
            clone_irq,
            Some(&vmx_root),
        )?;
        let uefi_cow_fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;
        let clone_vpid = clone_vcpu.vpid;

        let exec_t0 = cpu::now_nanos();
        let (clone_exits, clone_tag_out, clone_lba4_out) =
            match clone_vcpu.run_uefi_stage_loop(&mut clone_plat, true, 4096)? {
                UefiLoopStop::Done {
                    exits,
                    clone_tag,
                    lba4_magic,
                } => (exits, clone_tag, lba4_magic),
                UefiLoopStop::Checkpoint { .. } => {
                    return Err(String::from("clone UEFI VM unexpectedly hit CHECKPOINT"));
                }
            };
        let clone_exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;

        let mut clone_mb_bytes = [0u8; 128];
        if !clone_vcpu.read_guest_gpa_slice(VTX_UEFI_MAILBOX_GPA, &mut clone_mb_bytes) {
            return Err(String::from("failed reading clone UEFI mailbox"));
        }
        let clone_mb = VtxUefiMailbox::decode(&clone_mb_bytes);

        let mut sec4 = [0u8; 512];
        if !clone_vcpu.read_guest_gpa_slice(VTX_UEFI_NVME_LBA4_GPA, &mut sec4) {
            return Err(String::from(
                "failed reading LBA 4 DMA buffer from clone VM",
            ));
        }
        let lba4_crc = crc32_ieee(&sec4);
        let expected_lba4_crc = clone_plat
            .disk
            .sector_crc32(VTX_UEFI_CLONE_LBA)
            .ok_or_else(|| String::from("missing expected LBA 4 CRC"))?;
        let nvme_clone_sector_crc_ok = lba4_crc == expected_lba4_crc
            && clone_mb.nvme_lba4_magic == VTX_UEFI_CLONE_SECTOR_MAGIC
            && clone_lba4_out == VTX_UEFI_CLONE_SECTOR_MAGIC;

        let frame2 = clone_plat
            .gop
            .scan_lfb_digest(|g, d| clone_vcpu.read_guest_gpa_slice(g, d))
            .ok_or_else(|| String::from("failed computing Bochs GOP Frame 2 digest"))?;

        // Verify strict physical CoW isolation directly on Base backing frames!
        let base_frame1_after = base_plat
            .gop
            .scan_lfb_digest(|g, d| read_lfb_from_sparse_frames(&frames, g, d))
            .ok_or_else(|| String::from("failed verifying base LFB preservation"))?;
        let base_frame1_preserved = base_frame1_after.crc32 == frame1.crc32;

        let mut base_tag_after = [0u8; 8];
        let mut base_lba4_after = [0u8; 8];
        let _ = frames.read_gpa(VTX_UEFI_MAILBOX_GPA + 0x50, &mut base_tag_after);
        let _ = frames.read_gpa(VTX_UEFI_NVME_LBA4_GPA, &mut base_lba4_after);
        let clone_isolated = base_frame1_preserved
            && clone_tag_out == VTX_UEFI_CLONE_TAG
            && clone_mb.clone_tag == VTX_UEFI_CLONE_TAG
            && u64::from_le_bytes(base_tag_after) == 0
            && u64::from_le_bytes(base_lba4_after) == 0;

        let clone_cow_4k_pages = clone_vcpu.cow_pages.len();
        let clone_ept_stats = clone_vcpu
            .ept
            .hugepage_stats(VTX_UEFI_GUEST_RAM_BYTES as u64, clone_cow_4k_pages);

        drop(clone_vcpu);
        drop(vmx_root);
        drop(frames);

        let summary = VtxUefiProbeSummary {
            reset_cs_base: VTX_UEFI_RESET_CS_BASE,
            reset_rip: VTX_UEFI_RESET_RIP,
            unrestricted_guest: caps.unrestricted_guest,
            transitioned_16_to_32_to_64,
            fw_cfg_verified,
            cmos_rtc_verified,
            pm_timer_monotonic,
            pcie_nvme_probed,
            nvme_msi_delivered,
            nvme_msi_count_base,
            nvme_msi_count_clone: clone_mb.nvme_msi_count,
            nvme_sector_crc_ok,
            nvme_clone_sector_crc_ok,
            bochs_gop_enabled,
            gop_frame1_crc: frame1.crc32,
            gop_frame2_crc: frame2.crc32,
            base_frame1_preserved,
            snapshot_bytes,
            snapshot_crc_ok,
            uefi_cow_fork_us,
            clone_cow_4k_pages,
            clone_isolated,
            arena_bytes_after: 0, // filled right after outer scope
        };
        let extra = serde_json::json!({
            "uefi_boot_us": uefi_boot_us,
            "clone_exec_us": clone_exec_us,
            "base_exits": base_exits,
            "clone_exits": clone_exits,
            "base_vpid": base_vpid,
            "clone_vpid": clone_vpid,
            "pm_timer_t0": base_mb.pm_timer_t0,
            "pm_timer_t1": base_mb.pm_timer_t1,
            "lba2_crc32": lba2_crc,
            "lba4_crc32": lba4_crc,
            "gop_width": frame1.width,
            "gop_height": frame1.height,
            "gop_frame1_nonzero_px": frame1.non_zero_pixels,
            "gop_frame2_nonzero_px": frame2.non_zero_pixels,
            "clone_lazy_splits_2m_to_4k": clone_ept_stats.lazy_splits_2m_to_4k,
            "clone_untouched_huge_2m": clone_ept_stats.huge_2m_leaves,
        });
        Ok((summary, extra))
    })();

    let (mut summary, extra) = match run_res {
        Ok(v) => v,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_uefi_probe_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes();
    let ok = summary.all_passed();
    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "reset_cs_base": summary.reset_cs_base,
        "reset_rip": summary.reset_rip,
        "unrestricted_guest": summary.unrestricted_guest,
        "transitioned_16_to_32_to_64": summary.transitioned_16_to_32_to_64,
        "fw_cfg_verified": summary.fw_cfg_verified,
        "cmos_rtc_verified": summary.cmos_rtc_verified,
        "pm_timer_monotonic": summary.pm_timer_monotonic,
        "pcie_nvme_probed": summary.pcie_nvme_probed,
        "nvme_msi_delivered": summary.nvme_msi_delivered,
        "nvme_msi_count_base": summary.nvme_msi_count_base,
        "nvme_msi_count_clone": summary.nvme_msi_count_clone,
        "nvme_sector_crc_ok": summary.nvme_sector_crc_ok,
        "nvme_clone_sector_crc_ok": summary.nvme_clone_sector_crc_ok,
        "bochs_gop_enabled": summary.bochs_gop_enabled,
        "gop_frame1_crc": summary.gop_frame1_crc,
        "gop_frame2_crc": summary.gop_frame2_crc,
        "base_frame1_preserved": summary.base_frame1_preserved,
        "snapshot_bytes": summary.snapshot_bytes,
        "snapshot_crc_ok": summary.snapshot_crc_ok,
        "uefi_cow_fork_us": summary.uefi_cow_fork_us,
        "clone_cow_4k_pages": summary.clone_cow_4k_pages,
        "clone_isolated": summary.clone_isolated,
        "arena_bytes_after": summary.arena_bytes_after,
        "error": if ok { serde_json::Value::Null } else { serde_json::Value::String(String::from("UEFI Phase 16 invariant failed")) },
    });
    merge_json_object(&mut payload, extra);
    let mut out = payload.to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_uefi_probe_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &[
            "unrestricted_guest",
            "transitioned_16_to_32_to_64",
            "fw_cfg_verified",
            "cmos_rtc_verified",
            "pm_timer_monotonic",
            "pcie_nvme_probed",
            "nvme_msi_delivered",
            "nvme_sector_crc_ok",
            "bochs_gop_enabled",
            "clone_isolated",
        ],
        &error,
    )
}
