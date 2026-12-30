use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::npt_plan::PAGE_4K;
use cranos_runtime::vtx_linux_zygote::{
    VTX_LZ2_BASE_SENTINEL, VTX_LZ2_READY_BANNER, VtxLinuxZygoteMeta, VtxPersistedLinuxZygote,
};

use crate::cpu;

use super::super::smp_vcpu::{save_smp_lapic_state, syscall_msrs_to_array};
use super::prepare::PreparedZygoteBase;
use super::workers::BootRunOutcomes;

pub(in crate::vtx) struct Phase20BaseResult {
    pub(in crate::vtx) real_linux_present: bool,
    pub(in crate::vtx) vcpu_count: u8,
    pub(in crate::vtx) total_chunks: usize,
    pub(in crate::vtx) dma_base_gpa: u64,
    pub(in crate::vtx) vcpu0_host_apic: u32,
    pub(in crate::vtx) vcpu1_host_apic: u32,
    pub(in crate::vtx) both_boot_vcpus_in_vmx: bool,
    pub(in crate::vtx) boot_us: u64,
    pub(in crate::vtx) vcpu0_exits: u32,
    pub(in crate::vtx) vcpu1_exits: u32,
    pub(in crate::vtx) kernel_version: String,
    pub(in crate::vtx) online_cpus: String,
    pub(in crate::vtx) observed_cpu0: u16,
    pub(in crate::vtx) observed_cpu1: u16,
    pub(in crate::vtx) observed_cpu_back: u16,
    pub(in crate::vtx) ready_banner_seen: bool,
    pub(in crate::vtx) ecam_5dev_discovered: bool,
    pub(in crate::vtx) base_console_ok: bool,
    pub(in crate::vtx) base_portal_ok: bool,
    pub(in crate::vtx) base_portal_traversal_blocked: bool,
    pub(in crate::vtx) gpu_crc_base: u32,
    pub(in crate::vtx) console_msix_base: u64,
    pub(in crate::vtx) portal_msix_base: u64,
    pub(in crate::vtx) bundle: Vec<u8>,
    pub(in crate::vtx) persist_us: u64,
    pub(in crate::vtx) persist_compression_ratio_x100: u32,
    pub(in crate::vtx) persist_zero_pages_elided: u32,
    pub(in crate::vtx) persist_nonzero_ram_pages: u32,
}

pub(super) fn persist_zygote_base(
    base: PreparedZygoteBase,
    run: BootRunOutcomes,
) -> Result<Phase20BaseResult, String> {
    let PreparedZygoteBase {
        real_linux_present,
        vcpu_count,
        total_chunks,
        dma_base_gpa,
        sparse,
        shared_ept,
        ecam_5dev_discovered,
        gpu_crc_base,
        shared_devs,
        ..
    } = base;
    let [out0, out1] = run.outcomes;

    let res0 = out0.ok_or_else(|| String::from("Phase 20 vCPU 0 produced no outcome"))?;
    if let Some(err) = res0.error {
        let tail = {
            let d = shared_devs.lock();
            let s = String::from_utf8_lossy(d.bus.serial_bytes());
            String::from(&s[s.len().saturating_sub(300)..])
        };
        return Err(format!(
            "Phase 20 vCPU 0 failed: {err}; serial_tail={tail:?}"
        ));
    }
    let ckpt = res0
        .ckpt
        .ok_or_else(|| String::from("Phase 20 vCPU 0 missed CHECKPOINT VMCALL"))?;

    let (vcpu1_host_apic, vcpu1_exits, vcpu1_snap_opt) = if real_linux_present {
        let res1 = out1.ok_or_else(|| String::from("Phase 20 vCPU 1 produced no outcome"))?;
        if let Some(err) = res1.error {
            return Err(format!("Phase 20 vCPU 1 failed: {err}"));
        }
        (res1.host_apic_id, res1.exits, res1.vcpu_snap)
    } else {
        (0, 0, None)
    };

    let (
        ready_banner_seen,
        base_console_ok,
        console_msix_base,
        portal_msix_base,
        device_bus_blob,
        pic_uart_ext,
        virtio_blk_mmio_blob,
        virtio_modern_blob,
    ) = {
        let d = shared_devs.lock();
        let serial_str = String::from_utf8_lossy(d.bus.serial_bytes());
        let con_str = String::from_utf8_lossy(d.vmod.console.tx_bytes());
        let ready_str = core::str::from_utf8(VTX_LZ2_READY_BANNER)
            .unwrap_or("")
            .trim();
        let ready_ok = if real_linux_present {
            serial_str.contains(ready_str) && con_str.contains(ready_str)
        } else {
            con_str.contains(ready_str)
        };
        (
            ready_ok,
            con_str.contains(ready_str) && d.vmod.console_msix_deliveries >= 1,
            d.vmod.console_msix_deliveries,
            d.vmod.portal_msix_deliveries,
            d.bus.capture_snapshot().encode(),
            d.bus.pic_uart_extended_state(),
            d.blk_mmio.capture_snapshot().encode(),
            d.vmod.encode_snapshot(),
        )
    };

    let mut vcpu_blobs = Vec::with_capacity(usize::from(vcpu_count));
    let mut lapic_states = Vec::with_capacity(usize::from(vcpu_count));
    vcpu_blobs.push(ckpt.vcpu_snap.encode());
    lapic_states.push(save_smp_lapic_state(0));
    if real_linux_present {
        let snap1 = vcpu1_snap_opt
            .ok_or_else(|| String::from("Phase 20 vCPU 1 missing CRNVTXS1 snapshot"))?;
        vcpu_blobs.push(snap1.encode());
        lapic_states.push(save_smp_lapic_state(1));
    }

    let meta = VtxLinuxZygoteMeta {
        real_linux: real_linux_present,
        kernel_version: ckpt.kernel_version.clone(),
        online_cpus: ckpt.online_cpus.clone(),
        vcpu_blobs,
        lapic_states,
        device_bus_blob,
        pic_uart_ext,
        virtio_blk_mmio_blob,
        virtio_modern_blob,
        syscall_msrs: syscall_msrs_to_array(ckpt.syscall_msrs),
        shadow_msrs: ckpt.shadow_msrs,
        checkpoint_buf_va: ckpt.buf_va,
        checkpoint_buf_gpa: ckpt.buf_gpa,
        checkpoint_sentinel: VTX_LZ2_BASE_SENTINEL,
        checkpoint_cpl: ckpt.checkpoint_cpl,
    };

    let persist_t0 = cpu::now_nanos();
    let (bundle, stats) = VtxPersistedLinuxZygote::encode_from_reader(
        &meta,
        sparse.total_bytes(),
        dma_base_gpa,
        |page_idx, dst| sparse.read_gpa(u64::from(page_idx) * PAGE_4K, dst),
    )
    .map_err(|e| format!("Phase 20 CRNVTXL2 encode failed: {e:?}"))?;
    let persist_us = cpu::now_nanos().saturating_sub(persist_t0) / 1_000;

    // Destroy ALL base guest frames and EPT tables before returning (caller checks arena_bytes_mid == 0).
    drop(shared_ept);
    drop(shared_devs);
    drop(sparse);

    Ok(Phase20BaseResult {
        real_linux_present,
        vcpu_count,
        total_chunks,
        dma_base_gpa,
        vcpu0_host_apic: res0.host_apic_id,
        vcpu1_host_apic,
        both_boot_vcpus_in_vmx: run.both_boot_vcpus_in_vmx,
        boot_us: run.boot_us,
        vcpu0_exits: res0.exits,
        vcpu1_exits,
        kernel_version: ckpt.kernel_version,
        online_cpus: ckpt.online_cpus,
        observed_cpu0: ckpt.observed_cpu0,
        observed_cpu1: ckpt.observed_cpu1,
        observed_cpu_back: ckpt.observed_cpu_back,
        ready_banner_seen,
        ecam_5dev_discovered,
        base_console_ok,
        base_portal_ok: ckpt.base_portal_ok,
        base_portal_traversal_blocked: ckpt.base_portal_traversal_blocked,
        gpu_crc_base,
        console_msix_base,
        portal_msix_base,
        bundle,
        persist_us,
        persist_compression_ratio_x100: stats.compression_ratio_x100,
        persist_zero_pages_elided: stats.zero_pages_elided,
        persist_nonzero_ram_pages: stats.nonzero_ram_pages,
    })
}
