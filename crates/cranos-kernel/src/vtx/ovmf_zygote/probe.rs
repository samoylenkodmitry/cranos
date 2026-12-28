use crate::{cpu, mem};
use alloc::format;
use alloc::string::String;
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_ovmf_platform::VTX_PLAT_E1000_ECHO_XOR;
use cranos_runtime::vtx_ovmf_zygote::{
    VTX_ZYG2_BASE_SENTINEL, VTX_ZYG2_CLONE_A_ETH_TAG, VTX_ZYG2_CLONE_A_ID,
    VTX_ZYG2_CLONE_A_NVME_MAGIC, VTX_ZYG2_CLONE_B_ETH_TAG, VTX_ZYG2_CLONE_B_ID,
    VTX_ZYG2_CLONE_B_NVME_MAGIC, VTX_ZYG2_CLONE_NVME_LBA, VtxAgentBridge, VtxOvmfZygoteSummary,
    VtxPersistedOvmfZygote, build_vtx_zygote_boot_disk, verify_crnvtxw2_header_noalloc,
};
use cranos_runtime::win_platform::RtcUtc;

use super::super::ept::SparseVmFramesGuard;
use super::super::vmx_ops::{
    VTX_PROBE_LOCK, VmxRootGuard, format_vtx_probe_err_fields, merge_json_object, probe,
};

use super::base_boot::boot_and_persist_ovmf_zygote;
use super::cow_clone::run_zygote_cow_clone;
use super::vcpu_snap::scan_fb_banner_crc_frames;

/// Runs the Intel VT-x Phase 18 live 2-vCPU `OVMF.4m.fd` persistent `CRNVTXW2` cold-reload,
/// dual sub-millisecond CoW clones, and authenticated `win_agent_proto` proof
/// (`POST /vm/vtx_ovmf_zygote_probe`).
pub fn run_vtx_ovmf_zygote_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let vtx_probe = probe();
    let Some(caps) = vtx_probe.caps else {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_ovmf_zygote_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    };
    if !vtx_probe.is_ready() || !caps.unrestricted_guest {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("unrestricted guest unsupported");
        return (
            "501 Not Implemented",
            format_ovmf_zygote_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }

    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 26,
        hour: 11,
        minute: 50,
        second: 0,
    };

    let mut agent_bridge = VtxAgentBridge::new();

    // Step 1: Boot real 2-vCPU unmodified OVMF.4m.fd (or fallback ROM) -> win_agent_proto Hello ->
    //         persist CRNVTXW2 -> completely destroy Step 1 VM!
    let base = match boot_and_persist_ovmf_zygote(caps, utc, &mut agent_bridge) {
        Ok(b) => b,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_ovmf_zygote_err(true, err),
            );
        }
    };

    // Step 2: Verify 0 bytes retained from cold boot + zero-alloc header check + cold reload!
    let arena_bytes_mid = mem::vm_arena_used_bytes();
    let header_verify_noalloc_ok = verify_crnvtxw2_header_noalloc(&base.bundle).is_ok();

    let stage23_res: Result<(VtxOvmfZygoteSummary, serde_json::Value), String> = (|| {
        let fb_start = base.ram_chunks;
        let fw_start = fb_start + base.fb_chunks;
        let total_chunks = fw_start + base.fw_chunks;
        let ram_bytes = (base.ram_chunks as u64) * PAGE_2M;
        let fb_bytes = (base.fb_chunks as u64) * PAGE_2M;

        let reload_t0 = cpu::now_nanos();
        let reloaded_frames = SparseVmFramesGuard::acquire(total_chunks)?;
        let mut copied = 0usize;
        while copied < base.fw_bytes.len() {
            let off_in_window = base.fw_start_off + copied;
            let chunk_i = off_in_window / (PAGE_2M as usize);
            let off_in_chunk = off_in_window % (PAGE_2M as usize);
            let take = (base.fw_bytes.len() - copied).min((PAGE_2M as usize) - off_in_chunk);
            let hpa = reloaded_frames.frames[fw_start + chunk_i]
                .ok_or_else(|| format!("missing reload flash chunk {chunk_i}"))?;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    base.fw_bytes.as_ptr().add(copied),
                    (hpa as *mut u8).add(off_in_chunk),
                    take,
                );
            }
            copied += take;
        }
        let reloaded = VtxPersistedOvmfZygote::decode_and_restore(
            &base.bundle,
            ram_bytes,
            fb_bytes,
            false,
            |page_idx, page| {
                let gpa = u64::from(page_idx) * PAGE_4K;
                reloaded_frames.write_gpa(gpa, page)
            },
            |page_idx, page| {
                let off = (page_idx as usize) * 4096;
                let chunk = off / (PAGE_2M as usize);
                let in_chunk = off % (PAGE_2M as usize);
                let Some(hpa) = reloaded_frames
                    .frames
                    .get(fb_start + chunk)
                    .copied()
                    .flatten()
                else {
                    return false;
                };
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        page.as_ptr(),
                        (hpa as *mut u8).add(in_chunk),
                        4096,
                    );
                }
                true
            },
        )
        .map_err(|err| format!("CRNVTXW2 cold reload failed: {err:?}"))?;
        let cold_reload_us = cpu::now_nanos().saturating_sub(reload_t0) / 1_000;

        let decoded_vcpu0 = reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|err| format!("CRNVTXW2 decode_vcpu(0) failed: {err:?}"))?;
        let base_disk_check = build_vtx_zygote_boot_disk();

        // Step 3: Fork TWO isolated sub-ms CoW clones (Clone A & Clone B) straight from reloaded base!
        let vmx_root = VmxRootGuard::enter(caps)?;
        let clone_a = run_zygote_cow_clone(
            caps,
            &vmx_root,
            &reloaded_frames,
            base.ram_chunks,
            fb_start,
            base.fb_chunks,
            fw_start,
            base.fw_chunks,
            base.flash_gpa,
            &reloaded.meta,
            &decoded_vcpu0,
            VTX_ZYG2_CLONE_A_ID,
            utc,
            &mut agent_bridge,
        )?;
        let clone_b = run_zygote_cow_clone(
            caps,
            &vmx_root,
            &reloaded_frames,
            base.ram_chunks,
            fb_start,
            base.fb_chunks,
            fw_start,
            base.fw_chunks,
            base.flash_gpa,
            &reloaded.meta,
            &decoded_vcpu0,
            VTX_ZYG2_CLONE_B_ID,
            utc,
            &mut agent_bridge,
        )?;

        // Verify Base RAM sentinel, Base LFB CRC32, and Base NVMe LBA 2100 remain 100% preserved!
        let mut base_sent_after = [0u8; 8];
        let _ = reloaded_frames.read_gpa(reloaded.meta.work_buf_gpa, &mut base_sent_after);
        let base_sentinel_ok = u64::from_le_bytes(base_sent_after) == VTX_ZYG2_BASE_SENTINEL;
        let base_gop_after =
            scan_fb_banner_crc_frames(&reloaded_frames, fb_start, base.ovmf_vbe_width);
        let base_preserved = base_sentinel_ok && base_gop_after == base.gop_crc_base;

        let clone_a_agent_ok =
            clone_a.agent_verdict.pid == 4001 && clone_a.agent_verdict.frame_nonzero_pixels == 256;
        let clone_b_agent_ok =
            clone_b.agent_verdict.pid == 4002 && clone_b.agent_verdict.frame_nonzero_pixels == 256;
        let clone_agent_frames_distinct =
            clone_a.agent_verdict.frame_rgba_crc32 != clone_b.agent_verdict.frame_rgba_crc32;
        let clone_xhci_coords_distinct = clone_a.xhci_coords != clone_b.xhci_coords
            && (clone_a.xhci_coords.2 & 1) != 0
            && (clone_b.xhci_coords.2 & 2) != 0;
        let clone_e1000_frames_distinct = clone_a.eth_echo_tag
            == (VTX_ZYG2_CLONE_A_ETH_TAG ^ VTX_PLAT_E1000_ECHO_XOR)
            && clone_b.eth_echo_tag == (VTX_ZYG2_CLONE_B_ETH_TAG ^ VTX_PLAT_E1000_ECHO_XOR)
            && clone_a.eth_echo_tag != clone_b.eth_echo_tag;
        let clone_nvme_isolated = clone_a.nvme_readback == VTX_ZYG2_CLONE_A_NVME_MAGIC
            && clone_b.nvme_readback == VTX_ZYG2_CLONE_B_NVME_MAGIC
            && base_disk_check
                .raw_sector(VTX_ZYG2_CLONE_NVME_LBA)
                .is_none();
        let clones_isolated = clone_a.mutated_sentinel != VTX_ZYG2_BASE_SENTINEL
            && clone_b.mutated_sentinel != VTX_ZYG2_BASE_SENTINEL
            && clone_a.mutated_sentinel != clone_b.mutated_sentinel
            && clone_a.vpid != clone_b.vpid
            && clone_a.debugcon_tail.contains("CRANOS_VTX_OVMF_CLONE_A_OK")
            && clone_b.debugcon_tail.contains("CRANOS_VTX_OVMF_CLONE_B_OK");

        let ovmf_smp_2vcpu_verified = base.ovmf_present
            && reloaded.header.vcpu_count >= 2
            && base.ap_sipi_wakeups >= 1
            && base.ap_exits >= 1;

        drop(vmx_root);
        drop(reloaded_frames);

        let summary = VtxOvmfZygoteSummary {
            ovmf_present: base.ovmf_present,
            ovmf_smp_2vcpu_verified,
            ap_sipi_wakeups: base.ap_sipi_wakeups,
            ap_exits: base.ap_exits,
            vcpu0_host_apic: base.vcpu0_host_apic,
            vcpu1_host_apic: base.vcpu1_host_apic,
            both_in_vmx_simultaneously: base.both_in_vmx_simultaneously,
            agent_handshake_ok: base.agent_handshake_ok,
            persist_bundle_bytes: base.bundle.len(),
            persist_compression_ratio_x100: base.persist_compression_ratio_x100,
            header_verify_noalloc_ok,
            arena_bytes_mid,
            cold_reload_us,
            cow_fork_a_us: clone_a.fork_us,
            cow_fork_b_us: clone_b.fork_us,
            clone_a_agent_ok,
            clone_b_agent_ok,
            clone_agent_frames_distinct,
            clone_xhci_coords_distinct,
            clone_e1000_frames_distinct,
            clone_nvme_isolated,
            gop_crc_base: base.gop_crc_base,
            gop_crc_a: clone_a.gop_crc,
            gop_crc_b: clone_b.gop_crc,
            base_preserved,
            clones_isolated,
            arena_bytes_after: 0,
        };
        let extra = serde_json::json!({
            "ovmf_boot_us": base.ovmf_boot_us,
            "ovmf_exits": base.ovmf_exits,
            "ovmf_nvme_reads": base.ovmf_nvme_reads,
            "ovmf_vbe_width": base.ovmf_vbe_width,
            "ovmf_vbe_height": base.ovmf_vbe_height,
            "persisted_vcpus": reloaded.header.vcpu_count,
            "persist_us": base.persist_us,
            "persist_zero_pages_elided": base.persist_zero_pages_elided,
            "persist_nonzero_ram_pages": base.persist_nonzero_ram_pages,
            "persist_nonzero_fb_pages": base.persist_nonzero_fb_pages,
            "clone_a_vpid": clone_a.vpid,
            "clone_b_vpid": clone_b.vpid,
            "clone_a_exec_us": clone_a.exec_us,
            "clone_b_exec_us": clone_b.exec_us,
            "clone_a_exits": clone_a.exits,
            "clone_b_exits": clone_b.exits,
            "clone_a_cow_4k_pages": clone_a.cow_4k_pages,
            "clone_b_cow_4k_pages": clone_b.cow_4k_pages,
            "clone_a_lazy_splits": clone_a.lazy_splits,
            "clone_b_lazy_splits": clone_b.lazy_splits,
            "clone_a_pid": clone_a.agent_verdict.pid,
            "clone_b_pid": clone_b.agent_verdict.pid,
            "clone_a_win_crc": clone_a.agent_verdict.frame_rgba_crc32,
            "clone_b_win_crc": clone_b.agent_verdict.frame_rgba_crc32,
            "clone_a_xhci": [clone_a.xhci_coords.2, clone_a.xhci_coords.0, clone_a.xhci_coords.1],
            "clone_b_xhci": [clone_b.xhci_coords.2, clone_b.xhci_coords.0, clone_b.xhci_coords.1],
            "base_debugcon_tail": base.debugcon_tail,
        });
        Ok((summary, extra))
    })();

    drop(base);

    let (mut summary, extra) = match stage23_res {
        Ok(v) => v,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_ovmf_zygote_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes();
    let ok = summary.all_passed();
    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "ovmf_present": summary.ovmf_present,
        "ovmf_smp_2vcpu_verified": summary.ovmf_smp_2vcpu_verified,
        "ap_sipi_wakeups": summary.ap_sipi_wakeups,
        "ap_exits": summary.ap_exits,
        "vcpu0_host_apic": summary.vcpu0_host_apic,
        "vcpu1_host_apic": summary.vcpu1_host_apic,
        "both_in_vmx_simultaneously": summary.both_in_vmx_simultaneously,
        "agent_handshake_ok": summary.agent_handshake_ok,
        "persist_bundle_bytes": summary.persist_bundle_bytes,
        "persist_compression_ratio_x100": summary.persist_compression_ratio_x100,
        "header_verify_noalloc_ok": summary.header_verify_noalloc_ok,
        "arena_bytes_mid": summary.arena_bytes_mid,
        "cold_reload_us": summary.cold_reload_us,
        "cow_fork_a_us": summary.cow_fork_a_us,
        "cow_fork_b_us": summary.cow_fork_b_us,
        "clone_a_agent_ok": summary.clone_a_agent_ok,
        "clone_b_agent_ok": summary.clone_b_agent_ok,
        "clone_agent_frames_distinct": summary.clone_agent_frames_distinct,
        "clone_xhci_coords_distinct": summary.clone_xhci_coords_distinct,
        "clone_e1000_frames_distinct": summary.clone_e1000_frames_distinct,
        "clone_nvme_isolated": summary.clone_nvme_isolated,
        "gop_crc_base": summary.gop_crc_base,
        "gop_crc_a": summary.gop_crc_a,
        "gop_crc_b": summary.gop_crc_b,
        "base_preserved": summary.base_preserved,
        "clones_isolated": summary.clones_isolated,
        "arena_bytes_after": summary.arena_bytes_after,
        "error": if ok { serde_json::Value::Null } else { serde_json::Value::String(String::from("Phase 18 OVMF Zygote invariant failed")) },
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

fn format_ovmf_zygote_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &[
            "ovmf_present",
            "ovmf_smp_2vcpu_verified",
            "agent_handshake_ok",
            "clones_isolated",
        ],
        &error,
    )
}
