use core::arch::x86_64::__cpuid;
use core::sync::atomic::Ordering;

use crate::{acpi, cpu, kprintln, mem};
use cranos_runtime::kernel_core_npt_fat32_hotpath::SavedApRecord;
use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::{InlineCopyVec, filter_madt_ap_ids};

use super::super::bringup;
use super::super::dispatch::MAX_WORKERS;
use super::super::idle::{
    AMD_CC6_IO_PORT, AMD_CSTATE_CFG_MSR, AP_CSTATE_SYNCED, CORE_IDLE, NEXT_LOGICAL_SLOT,
    USE_MWAIT_IDLE, probe_amd_cc6_port,
};
use super::super::lapic::{
    ALL_AP_APIC_IDS, ALL_AP_COUNT, BSP_APIC_ID, LAPIC_MMIO, LAPIC_READY, LAPIC_TIMER_READY,
    LAPIC_X2APIC, Lapic, PRIMARY_APIC_IDS, PRIMARY_L3_IDS,
};
use super::super::trampoline;
use super::ap_loop::ap_entry;
use super::state::{
    AP_BOOT_LIST, ApMailbox, L3_SHARING_THREADS, MAILBOX_PHYS, ONLINE_CORES, PHYSICAL_CORES,
    TRAMPOLINE_PHYS, online_cores, physical_cores,
};
use super::topology::{detect_l3_sharing_threads, distinct_l3_domains};

/// State carried across pre-sandbox BSP initialization so the architectural 10 ms AP
/// `INIT` reset delay and 2 ms LAPIC calibration window overlap with device discovery.
pub struct PendingInit {
    lapic: Lapic,
    bsp_id: u32,
    cal_start_ns: Option<u64>,
    ap_ids: InlineCopyVec<u32, MAX_WORKERS>,
    init_sent_ns: Option<u64>,
}

/// Phase 1 of SMP startup: enables the BSP LAPIC, arms masked LAPIC timer calibration
/// when needed, sends `INIT` IPIs to all MADT APs, and returns immediately without
/// spinning on the 10 ms reset delay or 2 ms calibration window.
pub fn begin_init(rsdp_addr: u64, pml4_phys: u64) -> Option<PendingInit> {
    // Enable hardware MONITOR/MWAIT C1 and AMD Zen CC6 deep sleep on bare metal (skip in VMs).
    let leaf1 = __cpuid(1);
    let has_monitor = (leaf1.ecx & (1 << 3)) != 0;
    let is_hypervisor = (leaf1.ecx & (1 << 31)) != 0;
    USE_MWAIT_IDLE.store(has_monitor && !is_hypervisor, Ordering::Release);
    let cc6_port = probe_amd_cc6_port(is_hypervisor);
    AMD_CC6_IO_PORT.store(cc6_port, Ordering::Release);
    CORE_IDLE[0].apic_id.store(0, Ordering::Release);
    CORE_IDLE[0].mark_online(true);

    let Some(madt) = acpi::parse_madt(rsdp_addr) else {
        kprintln!("[smp] ACPI MADT not found; running single-core");
        return None;
    };

    let lapic = Lapic::new(madt.lapic_addr, pml4_phys);
    lapic.enable();
    LAPIC_MMIO.store(lapic.mmio, Ordering::Relaxed);
    LAPIC_X2APIC.store(lapic.x2apic, Ordering::Relaxed);
    LAPIC_READY.store(true, Ordering::Release);

    let cal_start_ns = lapic.begin_oneshot_calibration();

    let l3_sharing = detect_l3_sharing_threads();
    L3_SHARING_THREADS.store(l3_sharing, Ordering::Release);
    let bsp_id = lapic.current_id();
    BSP_APIC_ID.store(bsp_id, Ordering::Release);
    PRIMARY_APIC_IDS[0].store(bsp_id, Ordering::Release);
    PRIMARY_L3_IDS[0].store(
        cranos_runtime::ap_service::l3_domain_from_sharing_threads(bsp_id, l3_sharing),
        Ordering::Release,
    );
    CORE_IDLE[0].apic_id.store(bsp_id, Ordering::Release);

    // Exclude the broadcast ID and IDs that would truncate in xAPIC mode.
    let ap_ids = filter_madt_ap_ids::<MAX_WORKERS>(&madt.apic_ids, bsp_id, lapic.x2apic);

    for (idx, &id) in ap_ids.iter().enumerate() {
        ALL_AP_APIC_IDS[idx].store(id, Ordering::Release);
    }
    ALL_AP_COUNT.store(ap_ids.len(), Ordering::Release);

    let init_sent_ns = bringup::send_init(
        ap_ids.as_slice(),
        |id| lapic.send_ipi(id, 0x0000_4500),
        cpu::now_nanos,
    );

    Some(PendingInit {
        lapic,
        bsp_id,
        cal_start_ns,
        ap_ids,
        init_sent_ns,
    })
}

/// Phase 2 of SMP startup: allocates AP stacks, finishes LAPIC timer calibration and
/// starts the 250 Hz periodic timer (including on single-CPU boots), waits only any
/// remaining microseconds of the 10 ms `INIT` interval, and sends SIPIs to wake APs.
pub fn finish_init(pending: Option<PendingInit>, pml4_phys: u64) {
    let Some(PendingInit {
        lapic,
        bsp_id,
        cal_start_ns,
        ap_ids,
        init_sent_ns,
    }) = pending
    else {
        return;
    };

    const AP_STACK_SIZE: usize = 256 * 1024;
    let mut target_aps: InlineCopyVec<(u32, u64), MAX_WORKERS> = InlineCopyVec::new_with((0, 0));
    for &id in ap_ids.as_slice() {
        let Some(base) = mem::alloc_dma_zeroed(AP_STACK_SIZE, 4096) else {
            break;
        };
        let _ = target_aps.push((id, base + AP_STACK_SIZE as u64));
    }

    if !target_aps.is_empty() {
        // Copy 16-bit -> 64-bit trampoline to 0x8000 while INIT and LAPIC windows finish.
        unsafe {
            core::ptr::copy_nonoverlapping(
                trampoline::BYTES.as_ptr(),
                TRAMPOLINE_PHYS as *mut u8,
                trampoline::BYTES.len(),
            );
        }
    }

    let timer_ok = lapic.finish_periodic_timer_hz(250, cal_start_ns);
    LAPIC_TIMER_READY.store(timer_ok, Ordering::Release);

    if target_aps.is_empty() {
        kprintln!("[smp] 1 core detected (BSP apic_id={})", bsp_id);
        return;
    }

    let Some(init_sent_ns) = init_sent_ns else {
        return;
    };
    let failed = bringup::wake_after_init(
        &target_aps,
        init_sent_ns,
        cpu::now_nanos,
        cpu::busy_wait_us,
        |id, stack_top| {
            let slot = physical_cores();
            let logical_slot = online_cores().min(MAX_WORKERS - 1);
            NEXT_LOGICAL_SLOT.store(logical_slot, Ordering::Release);
            CORE_IDLE[logical_slot].apic_id.store(id, Ordering::Release);
            // Allocate a distinct TLS block per AP startup entry (including SMT
            // siblings and late APs) so parked siblings never alias a primary core's
            // `%fs:` TCB even though `slot` stays unchanged for siblings.
            let Some(tls_base) = crate::core_tls::alloc_ap_tcb() else {
                return false;
            };
            let mailbox = MAILBOX_PHYS as *mut ApMailbox;
            // Only one processor receives a startup vector at a time.
            // The previous reply ends that processor's access to the mailbox.
            unsafe {
                mailbox.write(ApMailbox {
                    pml4_phys,
                    entry_addr: ap_entry as *const () as u64,
                    stack_top,
                    worker_id: slot as u32,
                    reply: bringup::Reply::new(),
                    tls_base,
                });
            }
            core::sync::atomic::fence(Ordering::SeqCst);
            let reply = unsafe { &(*mailbox).reply };
            for _ in 0..2 {
                if !reply.pending() {
                    break;
                }
                lapic.send_ipi(id, 0x0000_4608);
                let deadline = cpu::now_nanos() + 20_000_000;
                while reply.pending() && cpu::now_nanos() < deadline {
                    core::hint::spin_loop();
                }
            }
            let Some(primary) = reply.finish() else {
                return false;
            };
            if primary {
                let l3_sharing = L3_SHARING_THREADS.load(Ordering::Acquire);
                PRIMARY_APIC_IDS[slot].store(id, Ordering::Release);
                PRIMARY_L3_IDS[slot].store(
                    cranos_runtime::ap_service::l3_domain_from_sharing_threads(id, l3_sharing),
                    Ordering::Release,
                );
                PHYSICAL_CORES.store(slot + 1, Ordering::Release);
            }
            let _ = AP_BOOT_LIST.lock().push(SavedApRecord {
                apic_id: id,
                stack_top,
                tls_base,
                worker_id: slot as u32,
            });
            ONLINE_CORES.fetch_add(1, Ordering::Release);
            true
        },
    );
    if let Some(id) = failed {
        kprintln!(
            "[smp] Startup timed out at APIC ID {}. Stopping further starts.",
            id
        );
    }

    // Keep the CC6 probe off the boot critical path (two 4 ms timer sleeps add up to 8 ms before
    // the first desktop frame).
    kprintln!(
        "[smp] Online: {} logical cores ({} physical cores, l3_domains={}), BSP apic_id={}, x2apic={}, mwait={}, cc6_port={:#x}, cc6_cfg={:#x}, cc6_sleep_us=skipped, ap_cstate_synced={}, bsp_hlt_timer={}",
        online_cores(),
        physical_cores(),
        distinct_l3_domains(physical_cores()),
        bsp_id,
        lapic.x2apic,
        USE_MWAIT_IDLE.load(Ordering::Relaxed),
        AMD_CC6_IO_PORT.load(Ordering::Relaxed),
        AMD_CSTATE_CFG_MSR.load(Ordering::Acquire),
        AP_CSTATE_SYNCED.load(Ordering::Acquire),
        LAPIC_TIMER_READY.load(Ordering::Relaxed)
    );
}
