use core::arch::asm;
use core::sync::atomic::Ordering;

use crate::{cpu, kprintln};

use super::super::bringup;
use super::super::dispatch::{DISPATCH, DONE, MAX_WORKERS, has_reserved_dedicated_aps};
use super::super::idle::{AP_IN_CC6, CORE_IDLE, NEXT_LOGICAL_SLOT};
use super::super::lapic::{
    ALL_AP_APIC_IDS, ALL_AP_COUNT, LAPIC_TICKS_PER_MS, LAPIC_TIMER_READY, LAPIC_TIMER_VECTOR,
    PRIMARY_APIC_IDS, PRIMARY_L3_IDS, current_lapic, wake_all_primary_aps,
};
use super::super::trampoline;
use super::ap_loop::ap_entry;
use super::state::{
    AP_BOOT_LIST, APS_PARKED, ApMailbox, L3_SHARING_THREADS, MAILBOX_PHYS, ONLINE_CORES,
    PHYSICAL_CORES, SUSPEND_APS, TRAMPOLINE_PHYS, WARM_PARK_REQUEST, WARM_PARKED_APS,
    physical_cores,
};

/// Flushes caches and parks all online pooled AP cores into `cli; hlt` before ACPI S3 sleep.
/// Fails closed if any dedicated AP slot is still reserved or an AP fails to park in time.
pub fn suspend_aps() -> Result<usize, &'static str> {
    if has_reserved_dedicated_aps() {
        return Err("dedicated AP cores are still reserved");
    }
    let expected = physical_cores().saturating_sub(1);
    if expected == 0 {
        return Ok(0);
    }
    APS_PARKED.store(0, Ordering::SeqCst);
    SUSPEND_APS.store(true, Ordering::SeqCst);
    DISPATCH.active_workers.store(0, Ordering::Relaxed);
    DISPATCH.epoch.fetch_add(1, Ordering::SeqCst);
    wake_all_primary_aps(physical_cores());
    let deadline = cpu::now_nanos().saturating_add(500_000_000);
    let mut last_nudge = cpu::now_nanos();
    while APS_PARKED.load(Ordering::Acquire) < expected {
        let now = cpu::now_nanos();
        if now >= deadline {
            SUSPEND_APS.store(false, Ordering::SeqCst);
            return Err("timed out waiting for AP cores to park before S3");
        }
        if now.saturating_sub(last_nudge) >= 5_000_000 {
            last_nudge = now;
            wake_all_primary_aps(physical_cores());
        }
        core::hint::spin_loop();
    }
    Ok(expected)
}

/// Restores BSP LAPIC + 250 Hz periodic timer and re-boots every saved AP core via INIT-SIPI-SIPI
/// after ACPI S3 resume, reusing existing AP stacks and `%fs:` TLS blocks.
pub fn resume_after_s3(pml4_phys: u64) -> usize {
    let Some(lapic) = current_lapic() else {
        return 1;
    };
    if !lapic.x2apic {
        cpu::set_identity_range_cache_attr(pml4_phys, lapic.mmio, 4096, cpu::PAT_UC_BITS);
    }
    lapic.enable();
    lapic.mask_non_timer_lvts();

    let ticks_per_ms = LAPIC_TICKS_PER_MS.load(Ordering::Acquire);
    let timer_ok = if ticks_per_ms > 0 {
        lapic.start_periodic_timer_ticks(LAPIC_TIMER_VECTOR, ticks_per_ms.saturating_mul(4));
        true
    } else {
        lapic.finish_periodic_timer_hz(250, None)
    };
    LAPIC_TIMER_READY.store(timer_ok, Ordering::Release);

    SUSPEND_APS.store(false, Ordering::SeqCst);
    APS_PARKED.store(0, Ordering::SeqCst);
    DONE.count.store(0, Ordering::Relaxed);
    for slot in &AP_IN_CC6 {
        slot.store(false, Ordering::Release);
    }

    let saved = *AP_BOOT_LIST.lock();
    if saved.is_empty() {
        return 1;
    }

    unsafe {
        core::ptr::copy_nonoverlapping(
            trampoline::BYTES.as_ptr(),
            TRAMPOLINE_PHYS as *mut u8,
            trampoline::BYTES.len(),
        );
    }

    for ap in saved.as_slice() {
        lapic.send_ipi(ap.apic_id, 0x0000_4500);
    }
    cpu::busy_wait_us(bringup::INIT_RESET_DELAY_US);

    let mut online = 1usize;
    let mut phys = 1usize;
    for ap in saved.as_slice() {
        let logical_slot = online.min(MAX_WORKERS - 1);
        NEXT_LOGICAL_SLOT.store(logical_slot, Ordering::Release);
        CORE_IDLE[logical_slot]
            .apic_id
            .store(ap.apic_id, Ordering::Release);
        let mailbox = MAILBOX_PHYS as *mut ApMailbox;
        unsafe {
            mailbox.write(ApMailbox {
                pml4_phys,
                entry_addr: ap_entry as *const () as u64,
                stack_top: ap.stack_top,
                worker_id: ap.worker_id,
                reply: bringup::Reply::new(),
                tls_base: ap.tls_base,
            });
        }
        core::sync::atomic::fence(Ordering::SeqCst);
        let reply = unsafe { &(*mailbox).reply };
        for _ in 0..2 {
            if !reply.pending() {
                break;
            }
            lapic.send_ipi(ap.apic_id, 0x0000_4608);
            let deadline = cpu::now_nanos() + 20_000_000;
            while reply.pending() && cpu::now_nanos() < deadline {
                core::hint::spin_loop();
            }
        }
        match reply.finish() {
            Some(primary) => {
                online += 1;
                if primary {
                    let slot = ap.worker_id as usize;
                    if slot < MAX_WORKERS {
                        let l3_sharing = L3_SHARING_THREADS.load(Ordering::Acquire);
                        PRIMARY_APIC_IDS[slot].store(ap.apic_id, Ordering::Release);
                        PRIMARY_L3_IDS[slot].store(
                            cranos_runtime::ap_service::l3_domain_from_sharing_threads(
                                ap.apic_id, l3_sharing,
                            ),
                            Ordering::Release,
                        );
                    }
                    phys += 1;
                }
            }
            None => {
                kprintln!(
                    "[smp] S3 resume: AP apic_id={} did not respond to SIPI",
                    ap.apic_id
                );
                break;
            }
        }
    }
    PHYSICAL_CORES.store(phys, Ordering::Release);
    ONLINE_CORES.store(online, Ordering::Release);
    kprintln!(
        "[smp] S3 resume: {} logical ({} physical) cores online",
        online,
        phys
    );
    online
}

pub(super) fn park_for_warm_handoff() -> ! {
    unsafe { asm!("cli", options(nomem, nostack)) };
    if let Some(lapic) = current_lapic() {
        lapic.mask_non_timer_lvts();
        lapic.stop_timer(crate::idt::AP_SVM_WAKE_VECTOR as u32);
    }
    crate::svm::quiesce_for_warm_handoff();
    WARM_PARKED_APS.fetch_add(1, Ordering::AcqRel);
    loop {
        unsafe { asm!("cli; hlt", options(nomem, nostack)) };
    }
}

/// Quiesces and parks every Application Processor before warm kernel handoff, then sends an
/// architectural `INIT` IPI to every MADT APIC ID (including parked SMT siblings) so all APs
/// sit in hardware Wait-for-SIPI state, completely decoupled from Boot 1 page tables and code.
pub fn park_aps_for_warm_handoff() -> usize {
    let phys = physical_cores().min(MAX_WORKERS);
    let expected = phys.saturating_sub(1) as u32;
    if expected > 0 {
        WARM_PARK_REQUEST.store(true, Ordering::SeqCst);
        DISPATCH.active_workers.store(0, Ordering::Relaxed);
        DISPATCH.epoch.fetch_add(1, Ordering::SeqCst);

        let deadline = cpu::now_nanos().saturating_add(100_000_000);
        let mut next_nudge = 0u64;
        while WARM_PARKED_APS.load(Ordering::Acquire) < expected {
            let now = cpu::now_nanos();
            if now >= next_nudge {
                DISPATCH.background.fetch_add(1, Ordering::SeqCst);
                wake_all_primary_aps(phys);
                next_nudge = now.saturating_add(2_000_000);
            }
            if now >= deadline {
                break;
            }
            core::hint::spin_loop();
        }
    }

    let mut init_sent = 0usize;
    if let Some(lapic) = current_lapic() {
        let total_aps = ALL_AP_COUNT.load(Ordering::Acquire).min(MAX_WORKERS);
        for apic in &ALL_AP_APIC_IDS[..total_aps] {
            let apic_id = apic.load(Ordering::Acquire);
            if apic_id != u32::MAX {
                // Edge-triggered INIT assert puts each AP into Wait-for-SIPI state cleanly.
                lapic.send_ipi(apic_id, 0x0000_4500);
                init_sent += 1;
            }
        }
        if init_sent > 0 {
            cpu::busy_wait_us(1_000);
        }
    }
    init_sent
}
