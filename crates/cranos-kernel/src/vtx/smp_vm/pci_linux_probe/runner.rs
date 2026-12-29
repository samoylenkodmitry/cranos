use alloc::format;
use alloc::string::String;
use cranos_runtime::guest_kernel;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{EptPlan, VmcsGuestState, VtxLinuxBootPlan};
use cranos_runtime::vtx_pci_smp_linux::{
    VTX_BALLOON_GSI, VTX_BALLOON_MMIO_GPA, VtxPciEcam, VtxPciSmpBalloonSummary, VtxVirtioBalloon,
    VtxVirtualIoapic, build_vtx_pci_smp_initramfs,
};
use cranos_runtime::vtx_smp_huge::VtxSmpGuest;
use cranos_runtime::vtx_snd_mp::VtxParallelPlan;
use cranos_runtime::vtx_virtio::{VTX_VIRTIO_GSI, VtxVirtioBlk, build_vtx_virtio_probe_disk};

use crate::sync::SpinMutex;
use crate::vtx::ept::{EptTable, SparseVmFramesGuard, populate_linux_plan_into_sparse};
use crate::vtx::smp_vm::linux_vcpu::SmpLinuxSharedDevices;
use crate::vtx::vmx_ops::{
    EMBEDDED_LINUX_KERNEL, VTX_LINUX_VIRTIO_MMIO_GPA, VTX_PROBE_LOCK, format_vtx_probe_err_fields,
    merge_json_object, probe,
};
use crate::{cpu, mem};

use super::balloon::run_balloon_reclaim_stage;
use super::devices::verify_platform_devices;
use super::smp_boot::{SmpBootContext, run_linux_smp_stage};

pub(super) const VTX_PSB_LINUX_CHUNKS: usize = 64; // 128 MiB Linux E820 usable RAM
pub(super) const VTX_PSB_BALLOON_CHUNKS: usize = 8; // 16 MiB (4,096 x 4 KiB) full-2 MiB reclaim region
const VTX_PSB_SCRATCH_CHUNKS: usize = 1; // 2 MiB scratch + 1 partial 4 KiB lazy-split page
const VTX_PSB_TOTAL_CHUNKS: usize =
    VTX_PSB_LINUX_CHUNKS + VTX_PSB_BALLOON_CHUNKS + VTX_PSB_SCRATCH_CHUNKS; // 73 chunks = 146 MiB

/// Runs the live Phase 15 Intel VT-x end-to-end proof (`POST /vm/vtx_pci_smp_linux_probe`):
/// 1. Allocates `146 MiB` (`73` × 2 MiB sparse frames) backed by 2 MiB EPT hugepages, populates
///    Linux 6.18.65 + Intel MP 1.4 (`0x000F_0000`) + ACPI 2.0 (`0x000E_0000` RSDP/XSDT/FADT/MADT/MCFG)
///    and attaches `VtxVirtualLapic` (`0xFEE0_0000`), `VtxVirtualIoapic` (`0xFEC0_0000`),
///    `VtxPciEcam` (`0xB000_0000`), `VtxVirtioBlk` (`0xD000_1000`), and `VtxVirtioBalloon` (`0xD000_8000`).
/// 2. Boots REAL 2-vCPU Linux 6.18.65 SMP across two simultaneous physical Intel AP cores
///    (`vcpu0_host_apic != vcpu1_host_apic`) sharing ONE 2 MiB EPT root: verifies `/sys/devices/system/cpu/online == "0-1"`
///    and live Ring-3 `sched_setaffinity` + `getcpu()` migration `CPU 0 -> CPU 1 -> CPU 0` (`CRANOS_VTX_SMP_LINUX_2CPU_OK`).
/// 3. Verifies ACPI 2.0 tables in guest RAM, Virtual IOAPIC 24-pin routing & EOI, and Virtual PCIe ECAM
///    Host Bridge `00:00.0` + BAR sizing + MSI/MSI-X capabilities.
/// 4. Drives `VtxVirtioBalloon` split-virtqueue `inflateq` (`4,097` pages = 8 × 2 MiB full chunks +
///    1 partial 4 KiB lazy EPT split): unmaps GPAs in `EptTable`, returns 8 physical 2 MiB frames
///    directly to CranOS's `FramePool` (`arena_bytes_before_inflate - arena_bytes_after_inflate == 16 MiB`!),
///    verifies `CRNVTXB1` snapshot CRC32, deflates all `4,097` pages back into fresh zeroed frames,
///    verifies full writeback without corruption, and tears down cleanly to **`arena_bytes_after == 0`**.
///
/// Fails closed with HTTP `501 Not Implemented` on AMD or non-VMX hosts without `#GP`.
pub fn run_vtx_pci_smp_linux_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_pci_smp_probe_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }
    let Some(caps) = probe_info.caps else {
        return (
            "501 Not Implemented",
            format_pci_smp_probe_err(
                false,
                String::from("Intel VT-x unavailable: capability snapshot missing"),
            ),
        );
    };
    if EMBEDDED_LINUX_KERNEL.is_empty() {
        return (
            "422 Unprocessable Entity",
            format_pci_smp_probe_err(true, String::from(guest_kernel::MISSING)),
        );
    }
    let worker_snap = crate::smp::parallel_worker_snapshot();
    let Some(mp_plan) = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores) else {
        return (
            "503 Service Unavailable",
            format_pci_smp_probe_err(
                true,
                format!(
                    "need >= 2 unreserved physical cores for 2-vCPU Linux SMP (have {})",
                    worker_snap.unreserved_cores
                ),
            ),
        );
    };

    let initrd = build_vtx_pci_smp_initramfs();
    let tsc_khz = (cpu::tsc_hz() / 1_000).max(1_000_000);
    let cmdline_text = format!(
        "earlyprintk=serial,ttyS0,115200 console=ttyS0,115200 nokaslr acpi=off noapic pci=off io_delay=none reboot=t lpj=2000000 tsc=reliable no_timer_check panic=-1 tsc_early_khz={tsc_khz} virtio_mmio.device=4K@0xd0001000:5 virtio_mmio.device=4K@0xd0008000:3"
    );
    let linux_ram_bytes = VTX_PSB_LINUX_CHUNKS * (PAGE_2M as usize); // 128 MiB
    let plan = match VtxLinuxBootPlan::plan(
        EMBEDDED_LINUX_KERNEL,
        initrd.len(),
        &cmdline_text,
        linux_ram_bytes,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "422 Unprocessable Entity",
                format_pci_smp_probe_err(true, format!("invalid 2-vCPU Linux boot plan: {err:?}")),
            );
        }
    };

    let sparse = match SparseVmFramesGuard::acquire(VTX_PSB_TOTAL_CHUNKS) {
        Ok(s) => s,
        Err(err) => {
            return (
                "503 Service Unavailable",
                format_pci_smp_probe_err(true, err),
            );
        }
    };
    if let Err(err) = populate_linux_plan_into_sparse(
        &plan,
        EMBEDDED_LINUX_KERNEL,
        &initrd,
        &cmdline_text,
        &sparse,
        2,
    ) {
        drop(sparse);
        return (
            "500 Internal Server Error",
            format_pci_smp_probe_err(true, err),
        );
    }

    let ept_ranges = sparse.build_ept_ranges();
    let ept_plan = match EptPlan::from_ranges(&ept_ranges, caps.ept_2m_pages, caps.ept_execute_only)
    {
        Ok(p) => p,
        Err(err) => {
            drop(sparse);
            return (
                "500 Internal Server Error",
                format_pci_smp_probe_err(true, format!("build sparse 2M EPT plan failed: {err:?}")),
            );
        }
    };
    let mut shared_ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            drop(sparse);
            return (
                "500 Internal Server Error",
                format_pci_smp_probe_err(true, err),
            );
        }
    };
    let shared_eptp = shared_ept.eptp();

    let bsp_guest_state = match VmcsGuestState::identity_long_mode_64(
        &caps,
        plan.pml4_gpa,
        plan.gdt_gpa,
        plan.tss_gpa,
        plan.entry_gpa,
        plan.initial_rsp,
    ) {
        Ok(s) => s,
        Err(err) => {
            drop(shared_ept);
            drop(sparse);
            return (
                "500 Internal Server Error",
                format_pci_smp_probe_err(true, format!("invalid BSP Linux VMCS state: {err:?}")),
            );
        }
    };
    let smp_guest = match VtxSmpGuest::new(2) {
        Ok(g) => SpinMutex::new(g),
        Err(err) => {
            drop(shared_ept);
            drop(sparse);
            return (
                "500 Internal Server Error",
                format_pci_smp_probe_err(true, format!("VtxSmpGuest init failed: {err:?}")),
            );
        }
    };
    let shared_devs = SpinMutex::new(SmpLinuxSharedDevices {
        bus: VtxDeviceBus::new_with_apic_id(0, cpu::tsc_hz()),
        blk: VtxVirtioBlk::new(
            VTX_LINUX_VIRTIO_MMIO_GPA,
            VTX_VIRTIO_GSI,
            build_vtx_virtio_probe_disk(),
        ),
        balloon: VtxVirtioBalloon::new(
            VTX_BALLOON_MMIO_GPA,
            VTX_BALLOON_GSI,
            sparse.total_bytes(),
            linux_ram_bytes as u64,
        ),
        ioapic: VtxVirtualIoapic::new(0),
        ecam: VtxPciEcam::new_default(),
        balloon_mmio_accesses: 0,
    });

    // Stage 1: Boot REAL 2-vCPU Linux 6.18.65 SMP simultaneously on two physical Intel AP cores!
    let smp = match run_linux_smp_stage(&SmpBootContext {
        caps,
        mp_plan,
        shared_eptp,
        bsp_guest_state,
        boot_params_gpa: plan.boot_params_gpa,
        sparse: &sparse,
        smp_guest: &smp_guest,
        shared_devs: &shared_devs,
    }) {
        Ok(res) => res,
        Err(err) => {
            drop(shared_ept);
            drop(sparse);
            return (
                "500 Internal Server Error",
                format_pci_smp_probe_err(true, err),
            );
        }
    };

    // Stage 2: Verify ACPI 2.0 in guest RAM + Virtual IOAPIC + Virtual PCIe ECAM!
    let dev = verify_platform_devices(&sparse, &smp_guest, &shared_devs);

    // Stages 3-4: VirtIO-Balloon Dynamic EPT Reclaim + Deflate Writeback Verification!
    let (sparse, bal) = run_balloon_reclaim_stage(sparse, &mut shared_ept, linux_ram_bytes);

    drop(shared_ept);
    drop(sparse);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let summary = VtxPciSmpBalloonSummary {
        vcpu0_host_apic: smp.vcpu0_host_apic,
        vcpu1_host_apic: smp.vcpu1_host_apic,
        both_in_vmx_simultaneously: smp.both_in_vmx_simultaneously,
        online_cpus_text: smp.online_cpus_text.clone(),
        observed_cpu0: smp.observed_cpu0,
        observed_cpu1: smp.observed_cpu1,
        observed_cpu_back: smp.observed_cpu_back,
        smp_banner_seen: smp.smp_banner_seen,
        acpi_verified: dev.acpi_verified,
        ioapic_verified: dev.ioapic_verified,
        pcie_ecam_verified: dev.pcie_ecam_verified,
        balloon_mmio_probed: dev.balloon_mmio_probed,
        balloon_snapshot_crc_ok: bal.balloon_snapshot_crc_ok,
        reclaimed_pages: bal.reclaimed_pages,
        reclaimed_2m_chunks: bal.reclaimed_2m_chunks,
        lazy_unmap_splits: bal.lazy_unmap_splits,
        arena_bytes_before_inflate: bal.arena_bytes_before_inflate,
        arena_bytes_after_inflate: bal.arena_bytes_after_inflate,
        arena_bytes_after_deflate: bal.arena_bytes_after_deflate,
        deflate_writeback_ok: bal.deflate_writeback_ok,
        arena_bytes_after,
    };

    let ok = summary.all_passed();
    let error = if ok {
        None
    } else {
        Some(format!(
            "Phase 15 probe assertion failed: summary={summary:?} unmap_err={:?} remap_err={:?}",
            bal.ept_unmap_err, bal.ept_remap_err
        ))
    };

    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "dual_ap_mode": mp_plan.dual_ap_mode,
        "linux_smp_boot_us": smp.linux_smp_boot_us,
        "vcpu0_host_apic": smp.vcpu0_host_apic,
        "vcpu1_host_apic": smp.vcpu1_host_apic,
        "vcpu0_vpid": smp.vcpu0_vpid,
        "vcpu1_vpid": smp.vcpu1_vpid,
        "vcpu0_exits": smp.vcpu0_exits,
        "vcpu1_exits": smp.vcpu1_exits,
        "both_in_vmx_simultaneously": summary.both_in_vmx_simultaneously,
        "online_cpus_text": smp.online_cpus_text,
        "observed_cpu0": smp.observed_cpu0,
        "observed_cpu1": smp.observed_cpu1,
        "observed_cpu_back": smp.observed_cpu_back,
        "smp_banner_seen": smp.smp_banner_seen,
        "linux_brought_up_2cpus": smp.linux_brought_up_2cpus,
        "acpi_verified": dev.acpi_verified,
        "ioapic_verified": dev.ioapic_verified,
        "pcie_ecam_verified": dev.pcie_ecam_verified,
    });
    let extra = serde_json::json!({
        "balloon_mmio_probed": dev.balloon_mmio_probed,
        "linux_balloon_driver_ok": dev.linux_balloon_driver_ok,
        "balloon_snapshot_bytes": bal.balloon_snapshot_bytes,
        "balloon_snapshot_crc_ok": bal.balloon_snapshot_crc_ok,
        "inflate_us": bal.inflate_us,
        "deflate_us": bal.deflate_us,
        "reclaimed_pages": bal.reclaimed_pages,
        "reclaimed_2m_chunks": bal.reclaimed_2m_chunks,
        "restored_2m_chunks": bal.restored_2m_chunks,
        "lazy_unmap_splits": bal.lazy_unmap_splits,
        "arena_bytes_before_inflate": bal.arena_bytes_before_inflate,
        "arena_bytes_after_inflate": bal.arena_bytes_after_inflate,
        "arena_reclaimed_bytes": bal.arena_bytes_before_inflate.saturating_sub(bal.arena_bytes_after_inflate),
        "arena_bytes_after_deflate": bal.arena_bytes_after_deflate,
        "deflate_writeback_ok": bal.deflate_writeback_ok,
        "arena_bytes_after": arena_bytes_after,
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

fn format_pci_smp_probe_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &[
            "both_in_vmx_simultaneously",
            "acpi_verified",
            "ioapic_verified",
            "pcie_ecam_verified",
            "balloon_mmio_probed",
            "balloon_snapshot_crc_ok",
            "deflate_writeback_ok",
        ],
        &error,
    )
}
