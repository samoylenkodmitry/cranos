use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::guest_kernel;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::build_linux_workspace_cmdline;

use super::super::hw::{
    GPU_SERVICE_LINUX_CMDLINE, PROGRAM_LINUX_CMDLINE, PROGRAM_LINUX_CMDLINE_ONE_CPU,
};
use super::super::hypercalls::WORKSPACE_LINUX_CMDLINE;

pub(super) async fn acquire_workspace_smp_reservation(
    requested_vcpus: u8,
    direct_gpu: bool,
    restoring_linux: bool,
    diskless: bool,
) -> Option<(usize, crate::svm_smp::SmpVcpuReservation)> {
    // Non-IOMMU multi-vCPU containers run on the shared preemptive AP vCPU pool across all
    // `MAX_SMP_APP_SLOTS` concurrent containers; Direct-GPU containers reserve pinned APs for
    // physical RTX MSI routing (reclaiming from the pool if needed).
    let _dedicated_claim = if requested_vcpus >= 2 && direct_gpu {
        Some(crate::svm_smp::reclaim_pool_aps_for_dedicated(requested_vcpus as usize).await)
    } else {
        None
    };
    let reservation = if requested_vcpus >= 2
        && let Some(slot_idx) = crate::svm_smp::try_acquire_smp_app_slot()
    {
        if direct_gpu {
            let avail = crate::smp::available_dedicated_aps();
            let target_n =
                cranos_runtime::mp_table::clamp_vcpu_count(requested_vcpus as usize, avail);
            let mut handles = Vec::new();
            if target_n >= 2 {
                for _ in 0..target_n {
                    if let Some(h) = crate::smp::alloc_dedicated_ap() {
                        handles.push(h);
                    } else {
                        break;
                    }
                }
            }
            if handles.len() >= 2 {
                crate::kprintln!(
                    "[guest-smp] slot={} launching {}-vCPU Direct-GPU guest on dedicated APs (vcpu0_apic={})",
                    slot_idx,
                    handles.len(),
                    handles[0].apic_id,
                );
                Some((
                    slot_idx,
                    crate::svm_smp::SmpVcpuReservation::new_for_slot(
                        crate::svm_smp::SmpSlot::App(slot_idx),
                        handles,
                    ),
                ))
            } else {
                for h in handles {
                    crate::smp::cancel_unstarted_ap(h);
                }
                crate::svm_smp::release_smp_app_slot(slot_idx);
                None
            }
        } else {
            let pool_cap = crate::svm_smp::shared_pool_capacity_aps();
            // The stored Linux has a fixed number of processors. They can share the cores of the pool.
            let target_n = if (restoring_linux || diskless) && pool_cap > 0 {
                requested_vcpus as usize
            } else {
                cranos_runtime::mp_table::clamp_vcpu_count(requested_vcpus as usize, pool_cap)
            };
            if target_n >= 2 {
                crate::kprintln!(
                    "[guest-smp] slot={} {} {}-vCPU Linux guest on shared AP pool (pool_cap={})",
                    slot_idx,
                    if restoring_linux {
                        "restoring"
                    } else {
                        "launching"
                    },
                    target_n,
                    pool_cap,
                );
                Some((
                    slot_idx,
                    crate::svm_smp::SmpVcpuReservation::new_pooled(slot_idx, target_n),
                ))
            } else {
                crate::svm_smp::release_smp_app_slot(slot_idx);
                None
            }
        }
    } else {
        None
    };
    drop(_dedicated_claim);
    reservation
}

pub(super) fn build_workspace_cmdline(
    kernel_path: &str,
    direct_gpu: bool,
    use_smp: bool,
    is_app: bool,
    diskless: bool,
) -> Result<String, String> {
    let calibrated_lpj = (crate::cpu::tsc_hz() / 250).clamp(1_000_000, 100_000_000);
    let base_cmd = if direct_gpu {
        GPU_SERVICE_LINUX_CMDLINE
    } else if use_smp {
        if is_app {
            PROGRAM_LINUX_CMDLINE
        } else {
            "earlyprintk=serial,ttyS0,115200 console=ttyS0,115200 nokaslr acpi=off noapic pci=off io_delay=none reboot=t tsc=reliable no_timer_check panic=-1 printk.devkmsg=on"
        }
    } else if is_app {
        PROGRAM_LINUX_CMDLINE_ONE_CPU
    } else {
        WORKSPACE_LINUX_CMDLINE
    };
    let base_cmd = build_linux_workspace_cmdline(
        base_cmd,
        use_smp,
        calibrated_lpj,
        crate::cpu::tsc_hz() / 1000,
    );
    let mut command_line = guest_kernel::command_line(kernel_path, &base_cmd)?;
    if diskless {
        command_line.push_str(" rdinit=/tools/cranos_snap_wait -- --linux-base");
    }
    Ok(command_line)
}
