use crate::sync::SpinMutex;
use crate::{cpu, mem};
use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use cranos_runtime::npt_plan::PAGE_4K;
use cranos_runtime::vtx_devices::VtxDeviceBusSnapshot;
use cranos_runtime::vtx_linux_zygote::{
    VTX_LZ2_BASE_BLK_MAGIC, VTX_LZ2_BASE_SENTINEL, VTX_LZ2_CLONE_A_BLK_MAGIC, VTX_LZ2_CLONE_A_ID,
    VTX_LZ2_CLONE_A_NET_TAG, VTX_LZ2_CLONE_B_BLK_MAGIC, VTX_LZ2_CLONE_B_ID,
    VTX_LZ2_CLONE_B_NET_TAG, VTX_LZ2_CLONE_BLK_LBA, VtxLinuxVirtioBus, VtxLinuxZygoteSummary,
    VtxPersistedLinuxZygote, verify_crnvtxl2_header_noalloc,
};
use cranos_runtime::vtx_snd_mp::VtxParallelPlan;
use cranos_runtime::vtx_virtio::VtxVirtioBlkSnapshot;
use cranos_runtime::vtx_virtio_dual_os::VTX_VMOD_NET_ECHO_XOR;

use super::super::ept::SparseVmFramesGuard;
use super::super::vmx_ops::{
    VTX_PROBE_LOCK, format_vtx_probe_err_fields, merge_json_object, probe,
};

use super::ap_clone::{Phase20CloneOutcome, run_phase20_clone_on_ap};
use super::base_boot::boot_and_persist_linux_zygote;

/// Runs Intel VT-x Phase 20 (`POST /vm/vtx_linux_zygote_probe`):
/// 1. Boots real Linux 6.18.65 `bzImage` with 2-vCPU SMP across simultaneous physical Intel APs
///    (or deterministic fallback guest when built without an embedded `bzImage`), reads real
///    `/proc/version` + `/sys/devices/system/cpu/online`, exercises Modern VirtIO-Console
///    (`1AF4:1043`) & VirtIO-FS Grant Portal (`1AF4:105A`), and reaches Ring-3 `CHECKPOINT`.
/// 2. Persists multi-vCPU + LAPIC + legacy/VirtIO-Modern devices + sparse LZ4 RAM into `CRNVTXL2`
///    (Header CRC32 + SHA-256 + Full CRC32), destroys ALL base RAM (`arena_bytes_mid == 0`), and
///    cold-reloads from `CRNVTXL2` with zero-alloc header verification.
/// 3. Forks TWO concurrent sub-ms CoW clones on separate physical Intel APs (`clone_a || clone_b`),
///    verifying distinct EPTs/VPIDs, isolated Console/Portal/Blk/Net/GPU outputs, preserved base
///    RAM, and `arena_bytes_after == 0`.
pub fn run_vtx_linux_zygote_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let vtx_probe = probe();
    if !vtx_probe.is_ready() {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_linux_zygote_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = vtx_probe.caps else {
        return (
            "501 Not Implemented",
            format_linux_zygote_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    let worker_snap = crate::smp::parallel_worker_snapshot();
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_linux_zygote_err(
                true,
                format!(
                    "Phase 20 requires >= 2 unreserved physical cores (have {})",
                    worker_snap.unreserved_cores
                ),
            ),
        );
    };

    // Step 1: Boot real Linux 6.18 2-vCPU SMP (or fallback) -> persist CRNVTXL2 -> destroy to 0 B!
    let base = match boot_and_persist_linux_zygote(caps, mp_plan) {
        Ok(b) => b,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_linux_zygote_err(true, err),
            );
        }
    };

    // Step 2: Verify 0 bytes retained + zero-alloc header verify + cold reload from CRNVTXL2!
    let arena_bytes_mid = mem::vm_arena_used_bytes();
    let header_verify_noalloc_ok = verify_crnvtxl2_header_noalloc(&base.bundle).is_ok();

    let stage23: Result<(VtxLinuxZygoteSummary, serde_json::Value), String> = (|| {
        let reload_t0 = cpu::now_nanos();
        let reloaded_frames = SparseVmFramesGuard::acquire(base.total_chunks)?;
        let reloaded = VtxPersistedLinuxZygote::decode_and_restore(
            &base.bundle,
            reloaded_frames.total_bytes(),
            false,
            |page_idx, page| reloaded_frames.write_gpa(u64::from(page_idx) * PAGE_4K, page),
        )
        .map_err(|e| format!("Phase 20 CRNVTXL2 cold reload failed: {e:?}"))?;
        let cold_reload_us = cpu::now_nanos().saturating_sub(reload_t0) / 1_000;

        let decoded_vcpu0 = reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|e| format!("Phase 20 decode_vcpu(0) failed: {e:?}"))?;
        let dev_bus_snap = VtxDeviceBusSnapshot::decode(&reloaded.meta.device_bus_blob)
            .map_err(|e| format!("Phase 20 dev_bus decode failed: {e:?}"))?;
        let blk_mmio_snap = VtxVirtioBlkSnapshot::decode(&reloaded.meta.virtio_blk_mmio_blob)
            .map_err(|e| format!("Phase 20 blk_mmio decode failed: {e:?}"))?;
        let base_vmod_check = VtxLinuxVirtioBus::decode_snapshot(&reloaded.meta.virtio_modern_blob)
            .map_err(|e| format!("Phase 20 base CRNVTXM2 decode failed: {e:?}"))?;

        // Step 3: Fork TWO concurrent sub-ms CoW clones on separate physical Intel APs!
        let in_vmx_barrier = AtomicU32::new(0);
        let clones_simultaneous = AtomicBool::new(false);
        let abort_clones = AtomicBool::new(false);
        let out_a: SpinMutex<Option<Phase20CloneOutcome>> = SpinMutex::new(None);
        let out_b: SpinMutex<Option<Phase20CloneOutcome>> = SpinMutex::new(None);

        crate::smp::parallel_run(mp_plan.parallel_workers, &|worker_id, _total| {
            if worker_id == mp_plan.worker_a {
                *out_a.lock() = Some(run_phase20_clone_on_ap(
                    caps,
                    &reloaded_frames,
                    &reloaded.meta,
                    &decoded_vcpu0,
                    &dev_bus_snap,
                    &blk_mmio_snap,
                    VTX_LZ2_CLONE_A_ID,
                    &in_vmx_barrier,
                    &clones_simultaneous,
                    &abort_clones,
                    None,
                ));
            } else if worker_id == mp_plan.worker_b {
                *out_b.lock() = Some(run_phase20_clone_on_ap(
                    caps,
                    &reloaded_frames,
                    &reloaded.meta,
                    &decoded_vcpu0,
                    &dev_bus_snap,
                    &blk_mmio_snap,
                    VTX_LZ2_CLONE_B_ID,
                    &in_vmx_barrier,
                    &clones_simultaneous,
                    &abort_clones,
                    None,
                ));
            }
        });

        let ca = out_a
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 20 Clone A produced no outcome"))?;
        if let Some(err) = ca.err {
            return Err(format!("Phase 20 Clone A failed: {err}"));
        }
        let cb = out_b
            .lock()
            .take()
            .ok_or_else(|| String::from("Phase 20 Clone B produced no outcome"))?;
        if let Some(err) = cb.err {
            return Err(format!("Phase 20 Clone B failed: {err}"));
        }

        // Verify base sentinel in reloaded_frames + base VirtIO-Blk sector remain untouched!
        let mut base_sent = [0u8; 8];
        let base_sent_ok = reloaded_frames
            .read_gpa(reloaded.meta.checkpoint_buf_gpa, &mut base_sent)
            && u64::from_le_bytes(base_sent) == VTX_LZ2_BASE_SENTINEL;
        let base_blk_ok = base_vmod_check
            .core
            .blk
            .read_sector_u64(VTX_LZ2_CLONE_BLK_LBA)
            == Some(VTX_LZ2_BASE_BLK_MAGIC);
        let base_preserved = base_sent_ok && base_blk_ok;

        let clone_console_distinct = !ca.console_out.is_empty()
            && !cb.console_out.is_empty()
            && ca.console_out != cb.console_out;
        let clone_portal_isolated = ca.portal_isolated && cb.portal_isolated;
        let clone_blk_isolated = ca.blk_magic == VTX_LZ2_CLONE_A_BLK_MAGIC
            && cb.blk_magic == VTX_LZ2_CLONE_B_BLK_MAGIC
            && ca.blk_magic != cb.blk_magic;
        let clone_net_isolated = ca.net_echo_tag
            == (VTX_LZ2_CLONE_A_NET_TAG ^ VTX_VMOD_NET_ECHO_XOR)
            && cb.net_echo_tag == (VTX_LZ2_CLONE_B_NET_TAG ^ VTX_VMOD_NET_ECHO_XOR)
            && ca.net_echo_tag != cb.net_echo_tag;
        let clone_gpu_distinct = ca.gpu_crc32 != 0
            && cb.gpu_crc32 != 0
            && ca.gpu_crc32 != base.gpu_crc_base
            && cb.gpu_crc32 != base.gpu_crc_base
            && ca.gpu_crc32 != cb.gpu_crc32;

        drop(reloaded_frames);

        let summary = VtxLinuxZygoteSummary {
            real_linux_present: base.real_linux_present,
            kernel_version: base.kernel_version.clone(),
            online_cpus: base.online_cpus.clone(),
            vcpu_count: base.vcpu_count,
            vcpu0_host_apic: base.vcpu0_host_apic,
            vcpu1_host_apic: base.vcpu1_host_apic,
            both_boot_vcpus_in_vmx: base.both_boot_vcpus_in_vmx,
            observed_cpu0: base.observed_cpu0,
            observed_cpu1: base.observed_cpu1,
            observed_cpu_back: base.observed_cpu_back,
            ready_banner_seen: base.ready_banner_seen,
            ecam_5dev_discovered: base.ecam_5dev_discovered,
            base_console_ok: base.base_console_ok,
            base_portal_ok: base.base_portal_ok,
            base_portal_traversal_blocked: base.base_portal_traversal_blocked,
            persist_bundle_bytes: base.bundle.len(),
            persist_compression_ratio_x100: base.persist_compression_ratio_x100,
            header_verify_noalloc_ok,
            arena_bytes_mid,
            cold_reload_us,
            clones_in_vmx_simultaneously: clones_simultaneous.load(Ordering::Acquire),
            clone_a_host_apic: ca.host_apic,
            clone_b_host_apic: cb.host_apic,
            clone_a_vpid: ca.vpid,
            clone_b_vpid: cb.vpid,
            clone_a_eptp: ca.eptp,
            clone_b_eptp: cb.eptp,
            cow_fork_a_us: ca.fork_us,
            cow_fork_b_us: cb.fork_us,
            clone_a_ok: ca.clone_ok,
            clone_b_ok: cb.clone_ok,
            clone_console_distinct,
            clone_portal_isolated,
            clone_blk_isolated,
            clone_net_isolated,
            clone_gpu_distinct,
            base_preserved,
            arena_bytes_after: 0,
        };
        let extra = serde_json::json!({
            "boot_us": base.boot_us,
            "vcpu0_exits": base.vcpu0_exits,
            "vcpu1_exits": base.vcpu1_exits,
            "dma_base_gpa": base.dma_base_gpa,
            "console_msix_base": base.console_msix_base,
            "portal_msix_base": base.portal_msix_base,
            "persist_us": base.persist_us,
            "persist_zero_pages_elided": base.persist_zero_pages_elided,
            "persist_nonzero_ram_pages": base.persist_nonzero_ram_pages,
            "persisted_vcpus": reloaded.header.vcpu_count,
            "clone_a_exec_us": ca.exec_us,
            "clone_b_exec_us": cb.exec_us,
            "clone_a_exits": ca.exits,
            "clone_b_exits": cb.exits,
            "clone_a_cow_4k_pages": ca.cow_4k_pages,
            "clone_b_cow_4k_pages": cb.cow_4k_pages,
            "clone_a_lazy_splits": ca.lazy_splits,
            "clone_b_lazy_splits": cb.lazy_splits,
            "gpu_crc_base": base.gpu_crc_base,
            "gpu_crc_a": ca.gpu_crc32,
            "gpu_crc_b": cb.gpu_crc32,
            "clone_a_blk_magic": ca.blk_magic,
            "clone_b_blk_magic": cb.blk_magic,
            "clone_a_net_echo": ca.net_echo_tag,
            "clone_b_net_echo": cb.net_echo_tag,
        });
        Ok((summary, extra))
    })();

    drop(base);

    let (mut summary, extra) = match stage23 {
        Ok(v) => v,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_linux_zygote_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes();
    let ok = summary.all_passed();
    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "real_linux_present": summary.real_linux_present,
        "kernel_version": summary.kernel_version,
        "online_cpus": summary.online_cpus,
        "vcpu_count": summary.vcpu_count,
        "vcpu0_host_apic": summary.vcpu0_host_apic,
        "vcpu1_host_apic": summary.vcpu1_host_apic,
        "both_boot_vcpus_in_vmx": summary.both_boot_vcpus_in_vmx,
        "observed_cpu0": summary.observed_cpu0,
        "observed_cpu1": summary.observed_cpu1,
        "observed_cpu_back": summary.observed_cpu_back,
        "ready_banner_seen": summary.ready_banner_seen,
        "ecam_5dev_discovered": summary.ecam_5dev_discovered,
        "base_console_ok": summary.base_console_ok,
        "base_portal_ok": summary.base_portal_ok,
        "base_portal_traversal_blocked": summary.base_portal_traversal_blocked,
        "persist_bundle_bytes": summary.persist_bundle_bytes,
        "persist_compression_ratio_x100": summary.persist_compression_ratio_x100,
        "header_verify_noalloc_ok": summary.header_verify_noalloc_ok,
        "arena_bytes_mid": summary.arena_bytes_mid,
        "cold_reload_us": summary.cold_reload_us,
        "clones_in_vmx_simultaneously": summary.clones_in_vmx_simultaneously,
        "clone_a_host_apic": summary.clone_a_host_apic,
        "clone_b_host_apic": summary.clone_b_host_apic,
        "clone_a_vpid": summary.clone_a_vpid,
        "clone_b_vpid": summary.clone_b_vpid,
        "clone_a_eptp": summary.clone_a_eptp,
        "clone_b_eptp": summary.clone_b_eptp,
        "cow_fork_a_us": summary.cow_fork_a_us,
        "cow_fork_b_us": summary.cow_fork_b_us,
        "clone_a_ok": summary.clone_a_ok,
        "clone_b_ok": summary.clone_b_ok,
        "clone_console_distinct": summary.clone_console_distinct,
        "clone_portal_isolated": summary.clone_portal_isolated,
        "clone_blk_isolated": summary.clone_blk_isolated,
        "clone_net_isolated": summary.clone_net_isolated,
        "clone_gpu_distinct": summary.clone_gpu_distinct,
        "base_preserved": summary.base_preserved,
        "arena_bytes_after": summary.arena_bytes_after,
        "error": if ok {
            serde_json::Value::Null
        } else {
            serde_json::Value::String(String::from("Phase 20 real Linux CRNVTXL2 Zygote invariant failed"))
        },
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

fn format_linux_zygote_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &[
            "real_linux_present",
            "clones_in_vmx_simultaneously",
            "base_preserved",
        ],
        &error,
    )
}
