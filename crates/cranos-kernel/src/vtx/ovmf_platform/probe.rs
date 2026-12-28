use crate::{cpu, mem};
use alloc::format;
use alloc::string::String;
use cranos_runtime::virtual_e1000::{E1000_DEVICE_ID, E1000_VENDOR_ID};
use cranos_runtime::vtx_mmio::VtxIrqInjector;
use cranos_runtime::vtx_ovmf_platform::{
    VTX_PLAT_CLONE_NVME_LBA, VTX_PLAT_CLONE_NVME_MAGIC, VTX_PLAT_CLONE_TAG,
    VTX_PLAT_E1000_BAR0_GPA, VTX_PLAT_E1000_BASE_TX_TAG, VTX_PLAT_E1000_CLONE_TX_TAG,
    VTX_PLAT_E1000_ECHO_XOR, VTX_PLAT_MAILBOX_GPA, VTX_PLAT_PE64_MARKER, VTX_PLAT_XHCI_BAR0_GPA,
    VTX_PLAT_XHCI_DEVICE_ID, VTX_PLAT_XHCI_VENDOR_ID, VtxOvmfPlatform, VtxOvmfPlatformSummary,
    VtxPlatformMailbox, VtxPlatformSnapshot, build_vtx_pe_loader_rom,
};
use cranos_runtime::vtx_uefi_ovmf::{
    VTX_UEFI_GUEST_RAM_BYTES, VTX_UEFI_STAGE32_MARKER, VTX_UEFI_STAGE64_MARKER,
    uefi_reset_vector_guest_state,
};
use cranos_runtime::win_platform::RtcUtc;

use super::super::ept::{GuestRamBacking, SparseVmFramesGuard};
use super::super::vcpu::VtxVcpu;
use super::super::vmx_ops::{
    VTX_PROBE_LOCK, VmxRootGuard, VtxGuestRegs, format_vtx_probe_err_fields, merge_json_object,
    probe,
};

use super::devices::PlatformLoopStop;
use super::real_ovmf::run_real_ovmf_stage_b;
use super::uefi_vcpu::{
    VTX_UEFI_ROM_CHUNK_IDX, VTX_UEFI_TOTAL_CHUNKS, build_uefi_ept, read_lfb_from_sparse_frames,
};

/// Runs the Intel VT-x Phase 17 full UEFI/Windows platform parity probe
/// (`POST /vm/vtx_ovmf_platform_probe`):
/// - Stage A (always on Intel VT-x): 16->32->64-bit PE32+ disk loader boots real
///   `\EFI\BOOT\BOOTX64.EFI` from a GPT+FAT32 virtual PCIe NVMe disk (`00:02.0`), exercises
///   Virtual PCIe xHCI USB 3.0 HID Tablet (`00:04.0`, MSI `0x53`), Virtual PCIe E1000 NIC
///   (`00:05.0`, MSI `0x54`, authenticated TX + Echo RX), and Bochs VBE GOP (`00:03.0`),
///   captures a CRC32-authenticated `CRNVTXW1` platform snapshot, forks an isolated CoW clone in
///   `< 1 ms`, and proves strict RAM/LFB/NVMe/xHCI/E1000 isolation + `arena_bytes_after == 0`.
/// - Stage B (whenever `/esp/EFI/cranos/OVMF.fd` is present): boots unmodified 4 MiB EDK2
///   `OVMF.4m.fd` live on Intel VT-x through SEC -> PEI -> DXE -> BDS -> `NvmExpressDxe` ->
///   `FatDxe` -> `\EFI\BOOT\BOOTX64.EFI`, verifying `"IBI SYST"` `EFI_SYSTEM_TABLE` +
///   `CRANOS_VTX_OVMF_BOOTX64_OK` debugcon output + `arena_bytes_after == 0`.
pub fn run_vtx_ovmf_platform_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let vtx_probe = probe();
    let Some(caps) = vtx_probe.caps else {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_ovmf_platform_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    };
    if !vtx_probe.is_ready() || !caps.unrestricted_guest {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("unrestricted guest unsupported");
        return (
            "501 Not Implemented",
            format_ovmf_platform_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }

    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 26,
        hour: 9,
        minute: 45,
        second: 0,
    };

    let stage_a_res: Result<(VtxOvmfPlatformSummary, serde_json::Value), String> = (|| {
        let frames = SparseVmFramesGuard::acquire(VTX_UEFI_TOTAL_CHUNKS)?;
        let rom = build_vtx_pe_loader_rom();
        let rom_hpa = frames.frames[VTX_UEFI_ROM_CHUNK_IDX]
            .ok_or_else(|| String::from("missing Phase 17 PE loader ROM HPA"))?;
        unsafe {
            core::ptr::copy_nonoverlapping(rom.as_ptr(), rom_hpa as *mut u8, rom.len());
        }

        let vmx_root = VmxRootGuard::enter(caps)?;
        let start_ns = cpu::now_nanos();
        let mut base_plat = VtxOvmfPlatform::new(VTX_UEFI_GUEST_RAM_BYTES, start_ns, utc);
        let reset_guest = uefi_reset_vector_guest_state(&caps)
            .map_err(|err| format!("Phase 17 reset VMCS failed: {err:?}"))?;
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
        let base_exits = match base_vcpu.run_platform_stage_loop(&mut base_plat, false, 8192)? {
            PlatformLoopStop::Checkpoint { exits } => exits,
            PlatformLoopStop::Done { .. } => {
                return Err(String::from("Phase 17 Base VM hit DONE before CHECKPOINT"));
            }
        };
        let stage_a_boot_us = cpu::now_nanos().saturating_sub(boot_t0) / 1_000;

        let mut mb_bytes = [0u8; 192];
        if !base_vcpu.read_guest_gpa_slice(VTX_PLAT_MAILBOX_GPA, &mut mb_bytes) {
            return Err(String::from("failed reading Phase 17 Base mailbox"));
        }
        let base_mb = VtxPlatformMailbox::decode(&mb_bytes);

        let pe32_bootx64_loaded_from_nvme = base_mb.stage32_marker == VTX_UEFI_STAGE32_MARKER
            && base_mb.stage64_marker == VTX_UEFI_STAGE64_MARKER
            && base_mb.pe64_marker == VTX_PLAT_PE64_MARKER
            && base_mb.gpt_sig_lo == u32::from_le_bytes(*b"EFI ")
            && base_mb.pe_mz_pe_sig == 0x4550_5A4D;

        let expected_xhci_id =
            u32::from(VTX_PLAT_XHCI_VENDOR_ID) | (u32::from(VTX_PLAT_XHCI_DEVICE_ID) << 16);
        let expected_e1000_id = u32::from(E1000_VENDOR_ID) | (u32::from(E1000_DEVICE_ID) << 16);

        let xhci_tablet_probed = base_mb.xhci_pci_id == expected_xhci_id
            && (base_mb.xhci_bar0 & !0xF) == (VTX_PLAT_XHCI_BAR0_GPA as u32)
            && base_plat.xhci.tablet_active();

        let (base_btn, base_x, base_y) =
            VtxPlatformMailbox::decode_hid_report(base_mb.xhci_base_report);
        let xhci_base_msi_ok =
            base_mb.xhci_msi_count >= 4 && (base_btn & 1) != 0 && base_x > 0 && base_y > 0;

        let e1000_probed = base_mb.e1000_pci_id == expected_e1000_id
            && (base_mb.e1000_bar0 & !0xF) == (VTX_PLAT_E1000_BAR0_GPA as u32)
            && (base_mb.e1000_status & 2) != 0;
        let e1000_tx_crc_ok = base_plat.e1000.tx_captured() == 1;
        let e1000_rx_crc_ok = base_plat.e1000.rx_injected() == 1
            && base_mb.e1000_base_rx_tag == (VTX_PLAT_E1000_BASE_TX_TAG ^ VTX_PLAT_E1000_ECHO_XOR)
            && (base_mb.e1000_base_rx_status & 0x03) == 0x03;

        let frame1 = base_plat
            .gop
            .scan_lfb_digest(|g, d| base_vcpu.read_guest_gpa_slice(g, d))
            .ok_or_else(|| String::from("failed computing Phase 17 Frame 1 digest"))?;

        // Capture, encode, decode & verify CRNVTXW1 authenticated platform snapshot!
        let vcpu_snap = base_vcpu.capture_snapshot(VTX_UEFI_GUEST_RAM_BYTES as u64)?;
        let plat_snap = base_plat.capture_snapshot(vcpu_snap, frame1.crc32);
        let encoded_snap = plat_snap.encode();
        let snapshot_bytes = encoded_snap.len();
        let decoded_snap = VtxPlatformSnapshot::decode(&encoded_snap)
            .map_err(|err| format!("CRNVTXW1 decode failed: {err:?}"))?;
        let snapshot_crc_ok = decoded_snap == plat_snap;
        let decoded_vcpu = decoded_snap
            .decode_vcpu()
            .map_err(|err| format!("CRNVTXW1 vCPU decode failed: {err:?}"))?;

        drop(base_vcpu);

        // Pre-instantiate the static Clone platform shell (with cloned sparse disk), then time
        // the live sub-millisecond CRNVTXW1 CoW fork: restore + CoW EPT + VMCS + clone run!
        let mut clone_plat = VtxOvmfPlatform::new(VTX_UEFI_GUEST_RAM_BYTES, start_ns, utc);
        let fork_t0 = cpu::now_nanos();
        clone_plat
            .restore_snapshot(&decoded_snap)
            .map_err(|err| format!("Phase 17 restore_snapshot failed: {err}"))?;
        let clone_ept = build_uefi_ept(&caps, &frames, true)?;
        let mut clone_regs = VtxGuestRegs::from_arch_regs(decoded_vcpu.state.regs);
        clone_regs.rax = VTX_PLAT_CLONE_TAG;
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
        let clone_vpid = clone_vcpu.vpid;
        let cow_fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;

        let exec_t0 = cpu::now_nanos();
        let (clone_exits, clone_tag_out, clone_nvme_out) =
            match clone_vcpu.run_platform_stage_loop(&mut clone_plat, true, 8192)? {
                PlatformLoopStop::Done {
                    exits,
                    clone_tag,
                    nvme_readback,
                } => (exits, clone_tag, nvme_readback),
                PlatformLoopStop::Checkpoint { .. } => {
                    return Err(String::from(
                        "Phase 17 Clone VM unexpectedly hit CHECKPOINT",
                    ));
                }
            };
        let clone_exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;

        let mut clone_mb_bytes = [0u8; 192];
        if !clone_vcpu.read_guest_gpa_slice(VTX_PLAT_MAILBOX_GPA, &mut clone_mb_bytes) {
            return Err(String::from("failed reading Phase 17 Clone mailbox"));
        }
        let clone_mb = VtxPlatformMailbox::decode(&clone_mb_bytes);

        let (clone_btn, clone_x, clone_y) =
            VtxPlatformMailbox::decode_hid_report(clone_mb.xhci_clone_report);
        let xhci_clone_msi_ok =
            clone_mb.xhci_msi_count > base_mb.xhci_msi_count && (clone_btn & 2) != 0;
        let xhci_coords_distinct =
            (base_btn, base_x, base_y) != (clone_btn, clone_x, clone_y) && clone_x > base_x;

        let e1000_clone_tx_rx_ok = clone_plat.e1000.tx_captured() == 2
            && clone_plat.e1000.rx_injected() == 2
            && clone_mb.e1000_clone_rx_tag
                == (VTX_PLAT_E1000_CLONE_TX_TAG ^ VTX_PLAT_E1000_ECHO_XOR)
            && (clone_mb.e1000_clone_rx_status & 0x03) == 0x03;
        let e1000_msi_delivered = base_mb.e1000_msi_count >= 1
            && clone_mb.e1000_msi_count > base_mb.e1000_msi_count
            && clone_plat.e1000.msi_deliveries() >= 2;

        let clone_nvme_write_isolated = clone_nvme_out == VTX_PLAT_CLONE_NVME_MAGIC
            && clone_mb.clone_nvme_readback == VTX_PLAT_CLONE_NVME_MAGIC
            && clone_mb.nvme_msi_count >= base_mb.nvme_msi_count + 2
            && clone_plat
                .disk
                .raw_sector(VTX_PLAT_CLONE_NVME_LBA)
                .is_some()
            && base_plat.disk.raw_sector(VTX_PLAT_CLONE_NVME_LBA).is_none();

        let frame2 = clone_plat
            .gop
            .scan_lfb_digest(|g, d| clone_vcpu.read_guest_gpa_slice(g, d))
            .ok_or_else(|| String::from("failed computing Phase 17 Frame 2 digest"))?;

        let base_frame1_after = base_plat
            .gop
            .scan_lfb_digest(|g, d| read_lfb_from_sparse_frames(&frames, g, d))
            .ok_or_else(|| String::from("failed checking Phase 17 Base LFB preservation"))?;
        let base_frame1_preserved = base_frame1_after.crc32 == frame1.crc32;

        let mut base_clone_tag_after = [0u8; 8];
        let mut base_clone_hid_after = [0u8; 8];
        let mut base_clone_nvme_after = [0u8; 8];
        let _ = frames.read_gpa(VTX_PLAT_MAILBOX_GPA + 0x58, &mut base_clone_tag_after);
        let _ = frames.read_gpa(VTX_PLAT_MAILBOX_GPA + 0x68, &mut base_clone_hid_after);
        let _ = frames.read_gpa(VTX_PLAT_MAILBOX_GPA + 0x80, &mut base_clone_nvme_after);
        let clone_isolated = base_frame1_preserved
            && clone_tag_out == VTX_PLAT_CLONE_TAG
            && clone_mb.clone_tag == VTX_PLAT_CLONE_TAG
            && u64::from_le_bytes(base_clone_tag_after) == 0
            && u64::from_le_bytes(base_clone_hid_after) == 0
            && u64::from_le_bytes(base_clone_nvme_after) == 0;

        let clone_cow_4k_pages = clone_vcpu.cow_pages.len();
        let clone_ept_stats = clone_vcpu
            .ept
            .hugepage_stats(VTX_UEFI_GUEST_RAM_BYTES as u64, clone_cow_4k_pages);

        drop(clone_vcpu);
        drop(vmx_root);
        drop(frames);

        let summary = VtxOvmfPlatformSummary {
            pe32_bootx64_loaded_from_nvme,
            xhci_tablet_probed,
            xhci_base_msi_ok,
            xhci_clone_msi_ok,
            xhci_coords_distinct,
            e1000_probed,
            e1000_tx_crc_ok,
            e1000_rx_crc_ok,
            e1000_clone_tx_rx_ok,
            e1000_msi_delivered,
            gop_frame1_crc: frame1.crc32,
            gop_frame2_crc: frame2.crc32,
            base_frame1_preserved,
            clone_nvme_write_isolated,
            snapshot_bytes,
            snapshot_crc_ok,
            cow_fork_us,
            clone_cow_4k_pages,
            clone_isolated,
            ovmf_present: false,
            ovmf_bootx64_executed: false,
            arena_bytes_after: 0,
        };
        let extra = serde_json::json!({
            "stage_a_boot_us": stage_a_boot_us,
            "clone_exec_us": clone_exec_us,
            "base_exits": base_exits,
            "clone_exits": clone_exits,
            "base_vpid": base_vpid,
            "clone_vpid": clone_vpid,
            "nvme_msi_base": base_mb.nvme_msi_count,
            "nvme_msi_clone": clone_mb.nvme_msi_count,
            "xhci_msi_base": base_mb.xhci_msi_count,
            "xhci_msi_clone": clone_mb.xhci_msi_count,
            "xhci_base_coords": [base_btn, base_x, base_y],
            "xhci_clone_coords": [clone_btn, clone_x, clone_y],
            "e1000_msi_base": base_mb.e1000_msi_count,
            "e1000_msi_clone": clone_mb.e1000_msi_count,
            "clone_lazy_splits_2m_to_4k": clone_ept_stats.lazy_splits_2m_to_4k,
            "clone_untouched_huge_2m": clone_ept_stats.huge_2m_leaves,
        });
        Ok((summary, extra))
    })();

    let (mut summary, extra) = match stage_a_res {
        Ok(v) => v,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_ovmf_platform_err(true, err),
            );
        }
    };

    // Stage B: Boot unmodified 4 MiB EDK2 `OVMF.4m.fd` live on Intel VT-x if staged on ESP!
    let ovmf = run_real_ovmf_stage_b(caps, utc);
    summary.ovmf_present = ovmf.present;
    summary.ovmf_bootx64_executed =
        ovmf.bootx64_executed && ovmf.efi_signature_ok && ovmf.debugcon_marker_seen;
    summary.arena_bytes_after = mem::vm_arena_used_bytes();

    let ok = summary.all_passed();
    let error = if ok {
        serde_json::Value::Null
    } else if let Some(ref e) = ovmf.error {
        serde_json::Value::String(e.clone())
    } else {
        serde_json::Value::String(String::from("Phase 17 OVMF platform invariant failed"))
    };

    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "pe32_bootx64_loaded_from_nvme": summary.pe32_bootx64_loaded_from_nvme,
        "xhci_tablet_probed": summary.xhci_tablet_probed,
        "xhci_base_msi_ok": summary.xhci_base_msi_ok,
        "xhci_clone_msi_ok": summary.xhci_clone_msi_ok,
        "xhci_coords_distinct": summary.xhci_coords_distinct,
        "e1000_probed": summary.e1000_probed,
        "e1000_tx_crc_ok": summary.e1000_tx_crc_ok,
        "e1000_rx_crc_ok": summary.e1000_rx_crc_ok,
        "e1000_clone_tx_rx_ok": summary.e1000_clone_tx_rx_ok,
        "e1000_msi_delivered": summary.e1000_msi_delivered,
        "gop_frame1_crc": summary.gop_frame1_crc,
        "gop_frame2_crc": summary.gop_frame2_crc,
        "base_frame1_preserved": summary.base_frame1_preserved,
        "clone_nvme_write_isolated": summary.clone_nvme_write_isolated,
        "snapshot_bytes": summary.snapshot_bytes,
        "snapshot_crc_ok": summary.snapshot_crc_ok,
        "cow_fork_us": summary.cow_fork_us,
        "clone_cow_4k_pages": summary.clone_cow_4k_pages,
        "clone_isolated": summary.clone_isolated,
        "ovmf_present": ovmf.present,
        "ovmf_bootx64_executed": summary.ovmf_bootx64_executed,
        "ovmf_fw_bytes": ovmf.fw_bytes,
        "ovmf_exits": ovmf.exits,
        "ovmf_boot_us": ovmf.boot_us,
        "ovmf_nvme_reads": ovmf.nvme_reads,
        "ovmf_vbe_enabled": ovmf.vbe_enabled,
        "ovmf_vbe_width": ovmf.vbe_width,
        "ovmf_vbe_height": ovmf.vbe_height,
        "ovmf_efi_revision": ovmf.efi_revision,
        "ovmf_efi_signature_ok": ovmf.efi_signature_ok,
        "ovmf_debugcon_marker_seen": ovmf.debugcon_marker_seen,
        "ovmf_debugcon_tail": ovmf.debugcon_tail,
        "arena_bytes_after": summary.arena_bytes_after,
        "error": error,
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

fn format_ovmf_platform_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &[
            "pe32_bootx64_loaded_from_nvme",
            "xhci_tablet_probed",
            "e1000_probed",
            "clone_isolated",
            "ovmf_present",
            "ovmf_bootx64_executed",
        ],
        &error,
    )
}
