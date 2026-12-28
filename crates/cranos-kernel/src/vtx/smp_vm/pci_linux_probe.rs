use crate::sync::SpinMutex;
use crate::{cpu, mem};
use alloc::format;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use cranos_runtime::guest_kernel;
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{
    EptMemoryType, EptPageSize, EptPermissions, EptPlan, EptSpan, VmcsGuestState, VtxLinuxBootPlan,
};
use cranos_runtime::vtx_pci_smp_linux::{
    IOAPIC_IDX_REDTBL_BASE, IOAPIC_REG_IOREGSEL, IOAPIC_REG_IOWIN, VTX_BALLOON_GSI,
    VTX_BALLOON_MMIO_GPA, VTX_BALLOON_QUEUE_DEFLATE, VTX_BALLOON_QUEUE_INFLATE,
    VTX_IOAPIC_MMIO_BASE, VTX_PCI_MSI_CAP_OFF, VTX_PCI_MSIX_CAP_OFF, VTX_PCIE_ECAM_BASE,
    VTX_PSB_BANNER, VtxPciEcam, VtxPciSmpBalloonSummary, VtxVirtioBalloon,
    VtxVirtioBalloonSnapshot, VtxVirtualIoapic, build_vtx_pci_smp_initramfs,
    verify_vtx_acpi_tables,
};
use cranos_runtime::vtx_smp::VtxSmpCoordinator;
use cranos_runtime::vtx_smp_huge::{VTX_LAPIC_MMIO_BASE, VtxSmpGuest};
use cranos_runtime::vtx_snd_mp::VtxParallelPlan;
use cranos_runtime::vtx_virtio::{VTX_VIRTIO_GSI, VtxVirtioBlk, build_vtx_virtio_probe_disk};

use super::super::ept::{EptTable, SparseVmFramesGuard, populate_linux_plan_into_sparse};
use super::super::vmx_ops::{
    EMBEDDED_LINUX_KERNEL, VTX_LINUX_VIRTIO_MMIO_GPA, VTX_PROBE_LOCK, current_lapic_id,
    ensure_ap_vmx_feature_control, ensure_current_core_tss_for_vmx, format_vtx_probe_err_fields,
    merge_json_object, probe,
};
use super::core_vcpu::ParallelSmpCoreVcpu;
use super::linux_vcpu::{LinuxSmpWorkerOutcome, SmpLinuxSharedDevices};

// ============================================================================
// Live 2-vCPU Linux 6.18.65 SMP + ACPI/IOAPIC/PCIe ECAM + VirtIO-Balloon Reclaim
// (`POST /vm/vtx_pci_smp_linux_probe`)
// ============================================================================

const VTX_PSB_LINUX_CHUNKS: usize = 64; // 128 MiB Linux E820 usable RAM
const VTX_PSB_BALLOON_CHUNKS: usize = 8; // 16 MiB (4,096 x 4 KiB) full-2 MiB reclaim region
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
    let in_vmx_barrier = AtomicU32::new(0);
    let both_in_vmx = AtomicBool::new(false);
    let smp_done = AtomicBool::new(false);
    let abort_smp = AtomicBool::new(false);
    let outcomes: [SpinMutex<Option<LinuxSmpWorkerOutcome>>; 2] =
        [SpinMutex::new(None), SpinMutex::new(None)];

    let smp_t0 = cpu::now_nanos();
    crate::smp::parallel_run(mp_plan.parallel_workers, &|worker_id, _total| {
        let vcpu_idx = if worker_id == mp_plan.worker_a {
            0usize
        } else if worker_id == mp_plan.worker_b {
            1usize
        } else {
            return;
        };
        let host_apic_id = current_lapic_id();
        let fail = |msg: String| {
            abort_smp.store(true, Ordering::Release);
            *outcomes[vcpu_idx].lock() = Some(LinuxSmpWorkerOutcome {
                host_apic_id,
                vpid: 0,
                exits: 0,
                done_args: None,
                online_cpus: String::new(),
                error: Some(msg),
            });
        };

        if let Err(err) = ensure_current_core_tss_for_vmx() {
            fail(err);
            return;
        }
        if let Err(err) = ensure_ap_vmx_feature_control() {
            fail(err);
            return;
        }

        let mut core_vcpu = match ParallelSmpCoreVcpu::enter_root(caps, shared_eptp, 0, 0) {
            Ok(v) => v,
            Err(err) => {
                fail(format!("Linux SMP vCPU {vcpu_idx} VMXON failed: {err}"));
                return;
            }
        };

        in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
        let b_t0 = cpu::now_nanos();
        while in_vmx_barrier.load(Ordering::Acquire) < 2 {
            if abort_smp.load(Ordering::Acquire)
                || cpu::now_nanos().saturating_sub(b_t0) > 3_000_000_000
            {
                drop(core_vcpu);
                fail(format!("Linux SMP vCPU {vcpu_idx} VMX barrier timed out"));
                return;
            }
            core::hint::spin_loop();
        }
        both_in_vmx.store(true, Ordering::Release);

        if vcpu_idx == 0 {
            if let Err(err) = core_vcpu.load_guest(bsp_guest_state) {
                drop(core_vcpu);
                fail(err);
                return;
            }
            core_vcpu.regs.rsi = plan.boot_params_gpa;
        } else {
            // Wait for Linux CPU 0 to wake CPU 1 via real INIT + SIPI!
            let sipi_t0 = cpu::now_nanos();
            let sipi_vec = loop {
                if let Some(vec) = smp_guest.lock().take_sipi_startup(1) {
                    break vec;
                }
                if smp_done.load(Ordering::Acquire) {
                    let vpid = core_vcpu.vpid;
                    drop(core_vcpu);
                    *outcomes[1].lock() = Some(LinuxSmpWorkerOutcome {
                        host_apic_id,
                        vpid,
                        exits: 0,
                        done_args: None,
                        online_cpus: String::new(),
                        error: Some(String::from("Linux finished without sending SIPI to CPU 1")),
                    });
                    return;
                }
                if abort_smp.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(sipi_t0) > 8_000_000_000
                {
                    drop(core_vcpu);
                    fail(String::from("Linux SMP vCPU 1 timed out waiting for SIPI"));
                    return;
                }
                core::hint::spin_loop();
            };
            let ap_state = match VtxSmpCoordinator::ap_startup_guest_state(&caps, sipi_vec) {
                Ok(s) => s,
                Err(err) => {
                    drop(core_vcpu);
                    fail(format!("Linux AP SIPI state failed: {err:?}"));
                    return;
                }
            };
            if let Err(err) = core_vcpu.load_guest(ap_state) {
                drop(core_vcpu);
                fail(err);
                return;
            }
        }

        let vpid = core_vcpu.vpid;
        let res = core_vcpu.run_linux_smp_vcpu(
            vcpu_idx as u8,
            2,
            &sparse,
            &smp_guest,
            &shared_devs,
            &smp_done,
            &abort_smp,
        );
        drop(core_vcpu);
        match res {
            Ok((exits, args, online_cpus)) => {
                *outcomes[vcpu_idx].lock() = Some(LinuxSmpWorkerOutcome {
                    host_apic_id,
                    vpid,
                    exits,
                    done_args: args,
                    online_cpus,
                    error: None,
                });
            }
            Err(err) => fail(err),
        }
    });
    let linux_smp_boot_us = cpu::now_nanos().saturating_sub(smp_t0) / 1_000;

    let serial_log = {
        let d = shared_devs.lock();
        String::from_utf8_lossy(d.bus.serial_bytes()).into_owned()
    };
    let Some(res0) = outcomes[0].lock().take() else {
        drop(shared_ept);
        drop(sparse);
        return (
            "500 Internal Server Error",
            format_pci_smp_probe_err(true, String::from("Linux SMP vCPU 0 produced no outcome")),
        );
    };
    let Some(res1) = outcomes[1].lock().take() else {
        drop(shared_ept);
        drop(sparse);
        return (
            "500 Internal Server Error",
            format_pci_smp_probe_err(true, String::from("Linux SMP vCPU 1 produced no outcome")),
        );
    };
    if let Some(err) = res0.error {
        drop(shared_ept);
        drop(sparse);
        return (
            "500 Internal Server Error",
            format_pci_smp_probe_err(
                true,
                format!(
                    "vCPU 0 failed: {err}; serial_tail={:?}",
                    &serial_log[serial_log.len().saturating_sub(400)..]
                ),
            ),
        );
    }
    if let Some(err) = res1.error {
        drop(shared_ept);
        drop(sparse);
        return (
            "500 Internal Server Error",
            format_pci_smp_probe_err(
                true,
                format!(
                    "vCPU 1 failed: {err}; serial_tail={:?}",
                    &serial_log[serial_log.len().saturating_sub(400)..]
                ),
            ),
        );
    }

    let (done_args, online_cpus_text) = if let Some(a) = res0.done_args {
        (a, res0.online_cpus)
    } else if let Some(a) = res1.done_args {
        (a, res1.online_cpus)
    } else {
        drop(shared_ept);
        drop(sparse);
        return (
            "500 Internal Server Error",
            format_pci_smp_probe_err(true, String::from("missing Linux SMP DONE VMCALL")),
        );
    };
    let observed_cpu0 = (done_args.arg1 & 0xFFFF) as u16;
    let observed_cpu1 = ((done_args.arg1 >> 16) & 0xFFFF) as u16;
    let observed_cpu_back = ((done_args.arg1 >> 32) & 0xFFFF) as u16;
    let smp_banner_seen = serial_log.contains(VTX_PSB_BANNER.trim_end());
    let linux_brought_up_2cpus = serial_log.contains("Brought up 1 node, 2 CPUs");

    // Stage 2: Verify ACPI 2.0 in guest RAM + Virtual IOAPIC + Virtual PCIe ECAM!
    let acpi_info = verify_vtx_acpi_tables(|gpa, dst| sparse.read_gpa(gpa, dst));
    let acpi_verified = acpi_info.is_some_and(|i| {
        i.vcpu_count == 2
            && i.lapic_addr == VTX_LAPIC_MMIO_BASE as u32
            && i.ioapic_addr == VTX_IOAPIC_MMIO_BASE as u32
            && i.ecam_base == VTX_PCIE_ECAM_BASE
            && i.fadt_hw_reduced
            && i.iso_count == 2
    });

    let (ioapic_verified, pcie_ecam_verified, balloon_mmio_probed, linux_balloon_driver_ok) = {
        let mut d = shared_devs.lock();
        let mut g = smp_guest.lock();
        // Verify Virtual IOAPIC routing + level-triggered EOI against live SMP guest.
        d.ioapic
            .mmio_write(IOAPIC_REG_IOREGSEL, IOAPIC_IDX_REDTBL_BASE + 12 * 2);
        d.ioapic.mmio_write(IOAPIC_REG_IOWIN, (1 << 15) | 0x5C);
        d.ioapic
            .mmio_write(IOAPIC_REG_IOREGSEL, IOAPIC_IDX_REDTBL_BASE + 12 * 2 + 1);
        d.ioapic.mmio_write(IOAPIC_REG_IOWIN, 1 << 24);
        let fired = d.ioapic.deliver_to_smp(12, true, &mut g);
        let blocked = !d.ioapic.deliver_to_smp(12, true, &mut g);
        let _ = d.ioapic.deliver_to_smp(12, false, &mut g);
        let _ = d.ioapic.eoi(0x5C);
        let ioapic_ok = fired && blocked;

        // Verify Virtual PCIe ECAM Host Bridge 00:00.0 + endpoint 00:01.0 BAR0 sizing + MSI/MSI-X!
        let hb_id = d.ecam.mmio_read(VtxPciEcam::ecam_offset(0, 0, 0, 0x00), 4);
        let bar0_off = VtxPciEcam::ecam_offset(0, 1, 0, 0x10);
        d.ecam.mmio_write(bar0_off, 4, 0xFFFF_FFFF);
        let bar0_mask = d.ecam.mmio_read(bar0_off, 4);
        d.ecam.mmio_write(bar0_off, 4, 0xC220_0000);
        let bar0_set = d.ecam.mmio_read(bar0_off, 4);
        d.ecam.mmio_write(
            VtxPciEcam::ecam_offset(0, 1, 0, (VTX_PCI_MSI_CAP_OFF + 4) as u16),
            4,
            (VTX_LAPIC_MMIO_BASE as u32) | (1 << 12),
        );
        d.ecam.mmio_write(
            VtxPciEcam::ecam_offset(0, 1, 0, (VTX_PCI_MSI_CAP_OFF + 12) as u16),
            2,
            0x006A,
        );
        d.ecam.mmio_write(
            VtxPciEcam::ecam_offset(0, 1, 0, (VTX_PCI_MSI_CAP_OFF + 2) as u16),
            2,
            0x0081,
        );
        d.ecam.mmio_write(
            VtxPciEcam::ecam_offset(0, 1, 0, (VTX_PCI_MSIX_CAP_OFF + 2) as u16),
            2,
            0x8003,
        );
        let msi_ok = d
            .ecam
            .find_func(0, 1, 0)
            .and_then(|f| f.msi_target())
            .is_some_and(|t| t.dest_apic_id == 1 && t.vector == 0x6A);
        let msix_ok = d
            .ecam
            .find_func(0, 1, 0)
            .and_then(|f| f.msix_state())
            .is_some_and(|s| s.enabled && s.table_entries == 4);
        let ecam_ok = hb_id == 0x29C0_8086
            && bar0_mask == 0xFFFF_0000
            && bar0_set == 0xC220_0000
            && msi_ok
            && msix_ok;

        (
            ioapic_ok,
            ecam_ok,
            d.balloon_mmio_accesses > 0,
            d.balloon.driver_ok(),
        )
    };

    // Stage 3: VirtIO-Balloon Dynamic EPT Reclaim (16 MiB = 4,096 pages + 1 lazy 2M->4K split)!
    let arena_bytes_before_inflate = mem::vm_arena_used_bytes();
    let scratch_base = ((VTX_PSB_LINUX_CHUNKS + VTX_PSB_BALLOON_CHUNKS) as u64) * PAGE_2M; // 0x0900_0000
    let partial_gpa = scratch_base + 0x0010_0000; // 0x0910_0000 (inside chunk #72 -> lazy 2M->4K split!)
    let partial_pfn = (partial_gpa / PAGE_4K) as u32;
    let first_balloon_pfn = ((VTX_PSB_LINUX_CHUNKS as u64) * PAGE_2M / PAGE_4K) as u32; // 32768
    let total_balloon_pfns = (VTX_PSB_BALLOON_CHUNKS * 512) as u32 + 1; // 4,097 PFNs!

    let mut balloon = VtxVirtioBalloon::new(
        VTX_BALLOON_MMIO_GPA,
        VTX_BALLOON_GSI,
        sparse.total_bytes(),
        linux_ram_bytes as u64,
    );
    balloon.mmio_write(0x70, 4, 0x04); // VIRTIO_STATUS_DRIVER_OK
    let setup_vq = |dev: &mut VtxVirtioBalloon, q: u32, desc: u64, avail: u64, used: u64| {
        dev.mmio_write(0x30, 4, q);
        dev.mmio_write(0x38, 4, 16);
        dev.mmio_write(0x80, 4, desc as u32);
        dev.mmio_write(0x84, 4, (desc >> 32) as u32);
        dev.mmio_write(0x90, 4, avail as u32);
        dev.mmio_write(0x94, 4, (avail >> 32) as u32);
        dev.mmio_write(0xA0, 4, used as u32);
        dev.mmio_write(0xA4, 4, (used >> 32) as u32);
        dev.mmio_write(0x44, 4, 1);
    };
    let desc_inf = scratch_base + 0x1000;
    let avail_inf = scratch_base + 0x2000;
    let used_inf = scratch_base + 0x3000;
    let desc_def = scratch_base + 0x4000;
    let avail_def = scratch_base + 0x5000;
    let used_def = scratch_base + 0x6000;
    let pfn_arr_gpa = scratch_base + 0x10000; // 4097 * 4 = 16,388 bytes cleanly inside scratch page!
    setup_vq(
        &mut balloon,
        VTX_BALLOON_QUEUE_INFLATE,
        desc_inf,
        avail_inf,
        used_inf,
    );
    setup_vq(
        &mut balloon,
        VTX_BALLOON_QUEUE_DEFLATE,
        desc_def,
        avail_def,
        used_def,
    );
    balloon.set_target_pages(total_balloon_pfns);

    // Populate guest PFN array (4,096 PFNs across chunks 64..72 + 1 partial PFN in chunk 72).
    for i in 0u32..(VTX_PSB_BALLOON_CHUNKS as u32 * 512) {
        let pfn = first_balloon_pfn + i;
        sparse.write_gpa(pfn_arr_gpa + u64::from(i) * 4, &pfn.to_le_bytes());
    }
    sparse.write_gpa(
        pfn_arr_gpa + u64::from(VTX_PSB_BALLOON_CHUNKS as u32 * 512) * 4,
        &partial_pfn.to_le_bytes(),
    );
    let write_vq_entry = |desc_base: u64, avail_base: u64| {
        let mut d = [0u8; 16];
        d[0..8].copy_from_slice(&pfn_arr_gpa.to_le_bytes());
        d[8..12].copy_from_slice(&(total_balloon_pfns * 4).to_le_bytes());
        sparse.write_gpa(desc_base, &d);
        sparse.write_gpa(avail_base + 2, &1u16.to_le_bytes());
        sparse.write_gpa(avail_base + 4, &0u16.to_le_bytes());
    };
    write_vq_entry(desc_inf, avail_inf);

    let sparse_cell = core::cell::RefCell::new(sparse);
    let splits_before = shared_ept
        .hugepage_stats(sparse_cell.borrow().total_bytes(), 0)
        .lazy_splits_2m_to_4k;
    let inf_t0 = cpu::now_nanos();
    let mut reclaimed_2m_chunks = 0u32;
    let mut ept_unmap_err: Option<String> = None;
    let inf_res = balloon.process_inflate_queue(
        |g, d| sparse_cell.borrow().read_gpa(g, d),
        |g, s| sparse_cell.borrow().write_gpa(g, s),
        |gpa_4k| {
            if ept_unmap_err.is_none()
                && let Err(err) = shared_ept.unmap_4k(gpa_4k)
            {
                ept_unmap_err = Some(err);
            }
        },
        |chunk_idx| {
            if sparse_cell.borrow_mut().free_chunk_2m(chunk_idx) {
                reclaimed_2m_chunks += 1;
            }
        },
    );
    let inflate_us = cpu::now_nanos().saturating_sub(inf_t0) / 1_000;
    let splits_after = shared_ept
        .hugepage_stats(sparse_cell.borrow().total_bytes(), 0)
        .lazy_splits_2m_to_4k;
    let lazy_unmap_splits = splits_after.saturating_sub(splits_before);
    let arena_bytes_after_inflate = mem::vm_arena_used_bytes();

    // Capture & verify CRNVTXB1 balloon snapshot while 16 MiB is actively reclaimed!
    let balloon_snap = balloon.capture_snapshot();
    let balloon_blob = balloon_snap.encode();
    let balloon_snapshot_crc_ok =
        VtxVirtioBalloonSnapshot::decode(&balloon_blob).is_ok_and(|dec| dec == balloon_snap);

    // Stage 4: Deflate all 4,097 pages -> re-allocate fresh zeroed 2 MiB frames + remap EPT + verify!
    {
        let s = sparse_cell.borrow();
        let mut d = [0u8; 16];
        d[0..8].copy_from_slice(&pfn_arr_gpa.to_le_bytes());
        d[8..12].copy_from_slice(&(total_balloon_pfns * 4).to_le_bytes());
        s.write_gpa(desc_def, &d);
        s.write_gpa(avail_def + 2, &1u16.to_le_bytes());
        s.write_gpa(avail_def + 4, &0u16.to_le_bytes());
    }
    let def_t0 = cpu::now_nanos();
    let mut ept_remap_err: Option<String> = None;
    let mut restored_2m_chunks = 0u32;
    let def_res = balloon.process_deflate_queue(
        |g, d| sparse_cell.borrow().read_gpa(g, d),
        |g, s| sparse_cell.borrow().write_gpa(g, s),
        |gpa_4k| {
            if ept_remap_err.is_some() {
                return;
            }
            let chunk = (gpa_4k / PAGE_2M) as usize;
            let off = gpa_4k & (PAGE_2M - 1);
            let hpa_opt = sparse_cell.borrow().frames.get(chunk).copied().flatten();
            if let Some(base_hpa) = hpa_opt
                && let Err(err) = shared_ept.map_span(EptSpan {
                    guest_gpa: gpa_4k,
                    host_hpa: base_hpa + off,
                    page_size: EptPageSize::Page4K,
                    page_count: 1,
                    memory_type: EptMemoryType::WriteBack,
                    permissions: EptPermissions::RWX,
                    ignore_pat: false,
                })
            {
                ept_remap_err = Some(err);
            }
        },
        |chunk_idx| {
            if sparse_cell
                .borrow_mut()
                .restore_chunk_2m(chunk_idx)
                .is_some()
            {
                restored_2m_chunks += 1;
            }
        },
    );
    let deflate_us = cpu::now_nanos().saturating_sub(def_t0) / 1_000;
    let arena_bytes_after_deflate = mem::vm_arena_used_bytes();
    let sparse = sparse_cell.into_inner();

    // Verify every restored chunk + split 4 KiB page is mapped RWX in EPT, zeroed, and writable!
    let mut deflate_writeback_ok = ept_unmap_err.is_none()
        && ept_remap_err.is_none()
        && inf_res.pages_changed == total_balloon_pfns
        && def_res.pages_changed == total_balloon_pfns
        && restored_2m_chunks == VTX_PSB_BALLOON_CHUNKS as u32;
    if deflate_writeback_ok {
        for c in 0..VTX_PSB_BALLOON_CHUNKS {
            let gpa = ((VTX_PSB_LINUX_CHUNKS + c) as u64) * PAGE_2M + 0x2000;
            let sentinel = 0xBA11_0000_0000_0000u64 | (c as u64);
            let mut before = [0u8; 8];
            let mut after = [0u8; 8];
            let mapped = shared_ept.lookup_leaf(gpa).is_some();
            let read_ok = sparse.read_gpa(gpa, &mut before);
            let write_ok = sparse.write_gpa(gpa, &sentinel.to_le_bytes());
            let back_ok = sparse.read_gpa(gpa, &mut after);
            if !mapped
                || !read_ok
                || !write_ok
                || !back_ok
                || u64::from_le_bytes(before) != 0
                || u64::from_le_bytes(after) != sentinel
            {
                deflate_writeback_ok = false;
                break;
            }
        }
        // Also verify the partial 4 KiB split page at `partial_gpa`!
        let mut p_after = [0u8; 8];
        let p_sentinel = 0x5171_4B00_C4A0_0015u64;
        if shared_ept.lookup_leaf(partial_gpa).is_none()
            || !sparse.write_gpa(partial_gpa, &p_sentinel.to_le_bytes())
            || !sparse.read_gpa(partial_gpa, &mut p_after)
            || u64::from_le_bytes(p_after) != p_sentinel
        {
            deflate_writeback_ok = false;
        }
    }

    drop(shared_ept);
    drop(sparse);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let summary = VtxPciSmpBalloonSummary {
        vcpu0_host_apic: res0.host_apic_id,
        vcpu1_host_apic: res1.host_apic_id,
        both_in_vmx_simultaneously: both_in_vmx.load(Ordering::Acquire),
        online_cpus_text: online_cpus_text.clone(),
        observed_cpu0,
        observed_cpu1,
        observed_cpu_back,
        smp_banner_seen,
        acpi_verified,
        ioapic_verified,
        pcie_ecam_verified,
        balloon_mmio_probed,
        balloon_snapshot_crc_ok,
        reclaimed_pages: inf_res.pages_changed,
        reclaimed_2m_chunks,
        lazy_unmap_splits,
        arena_bytes_before_inflate,
        arena_bytes_after_inflate,
        arena_bytes_after_deflate,
        deflate_writeback_ok,
        arena_bytes_after,
    };

    let ok = summary.all_passed();
    let error = if ok {
        None
    } else {
        Some(format!(
            "Phase 15 probe assertion failed: summary={summary:?} unmap_err={ept_unmap_err:?} remap_err={ept_remap_err:?}"
        ))
    };

    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "dual_ap_mode": mp_plan.dual_ap_mode,
        "linux_smp_boot_us": linux_smp_boot_us,
        "vcpu0_host_apic": res0.host_apic_id,
        "vcpu1_host_apic": res1.host_apic_id,
        "vcpu0_vpid": res0.vpid,
        "vcpu1_vpid": res1.vpid,
        "vcpu0_exits": res0.exits,
        "vcpu1_exits": res1.exits,
        "both_in_vmx_simultaneously": summary.both_in_vmx_simultaneously,
        "online_cpus_text": online_cpus_text,
        "observed_cpu0": observed_cpu0,
        "observed_cpu1": observed_cpu1,
        "observed_cpu_back": observed_cpu_back,
        "smp_banner_seen": smp_banner_seen,
        "linux_brought_up_2cpus": linux_brought_up_2cpus,
        "acpi_verified": acpi_verified,
        "ioapic_verified": ioapic_verified,
        "pcie_ecam_verified": pcie_ecam_verified,
    });
    let extra = serde_json::json!({
        "balloon_mmio_probed": balloon_mmio_probed,
        "linux_balloon_driver_ok": linux_balloon_driver_ok,
        "balloon_snapshot_bytes": balloon_blob.len(),
        "balloon_snapshot_crc_ok": balloon_snapshot_crc_ok,
        "inflate_us": inflate_us,
        "deflate_us": deflate_us,
        "reclaimed_pages": inf_res.pages_changed,
        "reclaimed_2m_chunks": reclaimed_2m_chunks,
        "restored_2m_chunks": restored_2m_chunks,
        "lazy_unmap_splits": lazy_unmap_splits,
        "arena_bytes_before_inflate": arena_bytes_before_inflate,
        "arena_bytes_after_inflate": arena_bytes_after_inflate,
        "arena_reclaimed_bytes": arena_bytes_before_inflate.saturating_sub(arena_bytes_after_inflate),
        "arena_bytes_after_deflate": arena_bytes_after_deflate,
        "deflate_writeback_ok": deflate_writeback_ok,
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
