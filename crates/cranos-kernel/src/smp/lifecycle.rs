use core::arch::asm;
use core::arch::x86_64::{__cpuid, __cpuid_count};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::acpi;
use crate::cpu;
use crate::gdt;
use crate::idt;
use crate::kprintln;
use crate::mem;
use crate::spare_work;
use crate::sync::SpinMutex;
use cranos_runtime::kernel_core_npt_fat32_hotpath::{SavedApList, SavedApRecord};
use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::{InlineCopyVec, filter_madt_ap_ids};

use super::bringup;
use super::dispatch::{
    DEDICATED_SLOTS, DISPATCH, DONE, MAX_WORKERS, WorkFn, has_reserved_dedicated_aps,
};
use super::idle::{
    AMD_CC6_IO_PORT, AMD_CSTATE_CFG_MSR, AP_CSTATE_SYNCED, AP_IDLE_SPINS, AP_IN_CC6, CORE_IDLE,
    NEXT_LOGICAL_SLOT, USE_MWAIT_IDLE, between_pieces, cares_for_sound, clear_sleep_enter,
    enter_deep_idle_sti, park_forever_deep, probe_amd_cc6_port, record_sleep_enter,
    record_sleep_return, set_local_slots, sleeps_until_interrupt, sound_turn,
    sync_amd_cstate_msrs_on_ap, throttle_parked_ap_pstate,
};
use super::lapic::{
    ALL_AP_APIC_IDS, ALL_AP_COUNT, BSP_APIC_ID, LAPIC_MMIO, LAPIC_READY, LAPIC_TICKS_PER_MS,
    LAPIC_TIMER_READY, LAPIC_TIMER_VECTOR, LAPIC_X2APIC, Lapic, PRIMARY_APIC_IDS, PRIMARY_L3_IDS,
    current_lapic, wake_all_primary_aps,
};
use super::trampoline;

// Fixed physical addresses in conventional low memory (< 1 MiB) for real-mode SIPI startup.
const TRAMPOLINE_PHYS: u64 = trampoline::PHYS_BASE as u64; // SIPI vector 0x08
const MAILBOX_PHYS: u64 = 0x7000;

#[repr(C)]
struct ApMailbox {
    pml4_phys: u64,        // +0
    entry_addr: u64,       // +8
    stack_top: u64,        // +16
    worker_id: u32,        // +24
    reply: bringup::Reply, // +28
    tls_base: u64,         // +32
}

static ONLINE_CORES: AtomicUsize = AtomicUsize::new(1);
static PHYSICAL_CORES: AtomicUsize = AtomicUsize::new(1);
static SUSPEND_APS: AtomicBool = AtomicBool::new(false);
static APS_PARKED: AtomicUsize = AtomicUsize::new(0);
static WARM_PARK_REQUEST: AtomicBool = AtomicBool::new(false);
static WARM_PARKED_APS: AtomicU32 = AtomicU32::new(0);

static AP_BOOT_LIST: SpinMutex<SavedApList<MAX_WORKERS>> = SpinMutex::new(SavedApList::new());
static L3_SHARING_THREADS: AtomicU32 = AtomicU32::new(0);

fn detect_l3_sharing_threads() -> u32 {
    let probe_leaf = |leaf: u32| -> Option<u32> {
        for sub in 0u32..16 {
            let res = __cpuid_count(leaf, sub);
            let cache_type = res.eax & 0x1F;
            if cache_type == 0 {
                break;
            }
            let level = (res.eax >> 5) & 0x7;
            if level == 3 {
                return Some(((res.eax >> 14) & 0xFFF) + 1);
            }
        }
        None
    };
    let max_ext = __cpuid(0x8000_0000).eax;
    if max_ext >= 0x8000_001D
        && (__cpuid(0x8000_0001).ecx & (1 << 22)) != 0
        && let Some(sharing) = probe_leaf(0x8000_001D)
    {
        return sharing;
    }
    if __cpuid(0).eax >= 0x04
        && let Some(sharing) = probe_leaf(0x04)
    {
        return sharing;
    }
    0
}

fn distinct_l3_domains(phys: usize) -> usize {
    let mut seen = [0u32; MAX_WORKERS];
    let mut len = 0usize;
    for l3 in &PRIMARY_L3_IDS[..phys.min(MAX_WORKERS)] {
        let dom = l3.load(Ordering::Acquire);
        if !seen[..len].contains(&dom) {
            seen[len] = dom;
            len += 1;
        }
    }
    len.max(1)
}

fn is_smt_secondary_thread() -> bool {
    // 1. CPUID leaf 0xB subleaf 0: SMT level width in EAX[4:0], x2APIC ID in EDX
    //    (supported on Intel Core and AMD Zen 2 / Ryzen 3950X).
    let max_leaf = __cpuid(0).eax;
    if max_leaf >= 0xB {
        let smt = __cpuid_count(0xB, 0);
        let level_type = (smt.ecx >> 8) & 0xFF;
        let shift = smt.eax & 0x1F;
        if level_type == 1 && shift > 0 {
            let smt_mask = (1u32 << shift) - 1;
            return (smt.edx & smt_mask) != 0;
        }
    }
    // 2. Fallback: AMD Topology Extensions leaf 0x8000_001E (EBX[15:8] = threads_per_core - 1).
    let max_ext = __cpuid(0x8000_0000).eax;
    if max_ext >= 0x8000_001E {
        let ext1 = __cpuid(0x8000_0001);
        if (ext1.ecx & (1 << 22)) != 0 {
            let topo = __cpuid(0x8000_001E);
            let threads_per_core = ((topo.ebx >> 8) & 0xFF) + 1;
            if threads_per_core > 1 {
                return !topo.eax.is_multiple_of(threads_per_core);
            }
        }
    }
    false
}

extern "C" fn ap_entry(worker_id: u32) -> ! {
    gdt::load_ap();
    // gdt::load_ap() zeroes FS, which clears IA32_FS_BASE. Load this AP's unique
    // bootstrap TLS block immediately before any Rust code can touch `%fs:` TLS
    // and before `reply.report` hands the mailbox back to BSP.
    let tls_base = unsafe { (*(MAILBOX_PHYS as *const ApMailbox)).tls_base };
    unsafe { crate::core_tls::load_fs_base(tls_base) };
    idt::load();
    cpu::enable_simd_on_current_core();
    cpu::enable_nxe_on_current_core();
    cpu::configure_pat_wc();
    sync_amd_cstate_msrs_on_ap();

    let primary_slot = worker_id as usize;
    let logical_slot = NEXT_LOGICAL_SLOT
        .load(Ordering::Acquire)
        .min(MAX_WORKERS - 1);
    set_local_slots(primary_slot, logical_slot);
    let primary = !is_smt_secondary_thread();
    CORE_IDLE[logical_slot].mark_online(primary);
    let use_mwait = USE_MWAIT_IDLE.load(Ordering::Acquire);
    let until_interrupt = sleeps_until_interrupt();
    // Snapshot the epoch before reporting readiness. The bootstrap processor
    // may dispatch its first job as soon as it sees the last reply.
    let mut last_epoch = DISPATCH.epoch.load(Ordering::Acquire);
    let reply = unsafe { &(*(MAILBOX_PHYS as *const ApMailbox)).reply };
    if !reply.report(primary) || !primary {
        // Park both SMT siblings and processors that missed the deadline at idle P-state in CC6/HLT.
        throttle_parked_ap_pstate();
        park_forever_deep();
    }

    if let Some(ref l) = current_lapic() {
        l.enable();
        l.mask_non_timer_lvts();
    }

    let mut idle_spins: u32 = 0;
    loop {
        if SUSPEND_APS.load(Ordering::Acquire) {
            if let Some(lapic) = current_lapic() {
                lapic.mask_non_timer_lvts();
                lapic.stop_timer(crate::idt::AP_SVM_WAKE_VECTOR as u32);
            }
            if primary_slot < MAX_WORKERS {
                AP_IN_CC6[primary_slot].store(false, Ordering::Release);
            }
            unsafe { asm!("wbinvd", options(nomem, nostack)) };
            APS_PARKED.fetch_add(1, Ordering::SeqCst);
            loop {
                unsafe { asm!("cli; hlt", options(nomem, nostack)) };
            }
        }
        if WARM_PARK_REQUEST.load(Ordering::Acquire) {
            park_for_warm_handoff();
        }
        let cur = DISPATCH.epoch.load(Ordering::Acquire);
        if cur == last_epoch {
            // A core without work does a piece of the spare work or checks memory. It leaves both with the next
            // epoch or for the sound.
            let is_free = || {
                !SUSPEND_APS.load(Ordering::Acquire)
                    && !WARM_PARK_REQUEST.load(Ordering::Acquire)
                    && DISPATCH.epoch.load(Ordering::Acquire) == last_epoch
                    && !cares_for_sound(primary_slot)
            };
            if spare_work::run(is_free) {
                idle_spins = 0;
                continue;
            }
            crate::memory_check::run(primary_slot, || is_free() && !spare_work::waits());
            if WARM_PARK_REQUEST.load(Ordering::Acquire) {
                park_for_warm_handoff();
            }
            if idle_spins < AP_IDLE_SPINS {
                idle_spins += 1;
                core::hint::spin_loop();
            } else if cares_for_sound(primary_slot) {
                sound_turn(last_epoch);
            } else if until_interrupt && primary_slot < MAX_WORKERS {
                // Dekker SeqCst pair with `parallel_run` / `start_dedicated_aps`:
                // guarantees an IPI wakeup whenever this AP enters hardware CC6 or `hlt`.
                AP_IN_CC6[primary_slot].store(true, Ordering::SeqCst);
                if !SUSPEND_APS.load(Ordering::SeqCst)
                    && !WARM_PARK_REQUEST.load(Ordering::SeqCst)
                    && DISPATCH.epoch.load(Ordering::SeqCst) == last_epoch
                    && !crate::memory_check::waits_for(primary_slot)
                    && !spare_work::waits()
                    && !cares_for_sound(primary_slot)
                {
                    enter_deep_idle_sti();
                }
                AP_IN_CC6[primary_slot].store(false, Ordering::Release);
            } else if use_mwait {
                let t0 = unsafe { core::arch::x86_64::_rdtsc() };
                record_sleep_enter(t0);
                let addr = &DISPATCH.epoch as *const AtomicU64 as u64;
                unsafe {
                    asm!(
                        "monitor",
                        in("rax") addr,
                        in("ecx") 0u32,
                        in("edx") 0u32,
                        options(nostack, preserves_flags),
                    );
                }
                if !SUSPEND_APS.load(Ordering::Acquire)
                    && !WARM_PARK_REQUEST.load(Ordering::Acquire)
                    && DISPATCH.epoch.load(Ordering::Acquire) == last_epoch
                    && !crate::memory_check::waits_for(primary_slot)
                    && !spare_work::waits()
                    && !cares_for_sound(primary_slot)
                {
                    unsafe {
                        asm!(
                            "mwait",
                            in("eax") 0u32,
                            in("ecx") 0u32,
                            options(nostack, preserves_flags),
                        );
                    }
                    let dt = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t0);
                    record_sleep_return(dt);
                } else {
                    clear_sleep_enter();
                }
            } else {
                for _ in 0..64 {
                    core::hint::spin_loop();
                }
            }
            continue;
        }
        last_epoch = cur;
        if WARM_PARK_REQUEST.load(Ordering::Acquire) {
            park_for_warm_handoff();
        }
        if primary_slot < MAX_WORKERS && DEDICATED_SLOTS[primary_slot].gate.is_reserved() {
            let slot = &DEDICATED_SLOTS[primary_slot];
            let f_raw = slot.fn_ptr.swap(0, Ordering::AcqRel);
            if f_raw != 0 {
                let ctx = slot.ctx_ptr.load(Ordering::Acquire);
                let lapic = current_lapic();
                if let Some(ref l) = lapic {
                    l.enable();
                    l.start_periodic_timer_ticks(
                        crate::idt::AP_SVM_WAKE_VECTOR as u32,
                        LAPIC_TICKS_PER_MS.load(Ordering::Acquire),
                    );
                }
                let f: extern "C" fn(*mut ()) = unsafe { core::mem::transmute(f_raw) };
                f(ctx);
                if let Some(ref l) = lapic {
                    l.stop_timer(crate::idt::AP_SVM_WAKE_VECTOR as u32);
                }
                // Reconcile P-state/boost immediately before waiting for release so a
                // dedicated AP whose POLICY_EPOCH advanced while reserved enters sleep at idle P-state.
                crate::power::apply_current_core_policy();
                let _ = slot.gate.mark_ap_done();
                let mut release_spins = 0u32;
                while !slot.gate.is_releasing() {
                    if WARM_PARK_REQUEST.load(Ordering::Acquire) {
                        park_for_warm_handoff();
                    }
                    if release_spins < 64 {
                        release_spins += 1;
                        core::hint::spin_loop();
                    } else {
                        // Dekker SeqCst pair with `release_dedicated_ap_handle`: sleep in CC6/HLT
                        // instead of busy-spinning while waiting for BSP to reap this slot, and
                        // reconcile P-state/boost on any wakeup (e.g. `wake_reserved_dedicated_aps`).
                        AP_IN_CC6[primary_slot].store(true, Ordering::SeqCst);
                        core::sync::atomic::fence(Ordering::SeqCst);
                        if !slot.gate.is_releasing() && !WARM_PARK_REQUEST.load(Ordering::SeqCst) {
                            enter_deep_idle_sti();
                        }
                        AP_IN_CC6[primary_slot].store(false, Ordering::Release);
                        crate::power::apply_current_core_policy();
                    }
                }
                // Reconcile P-state/boost again AFTER observing release: BSP is single-threaded
                // and blocked inside `release_dedicated_ap_handle()` until `acknowledge_handback()`,
                // closing the race where `power::tick()` dropped P0 -> P2 while this AP was reserved.
                crate::power::apply_current_core_policy();
                // Snapshot DISPATCH.epoch BEFORE acknowledging handback so BSP cannot
                // include this AP in a new `parallel_run` or dedicated launch first.
                last_epoch = DISPATCH.epoch.load(Ordering::Acquire);
                let _ = slot.gate.acknowledge_handback();
                idle_spins = AP_IDLE_SPINS;
            }
            continue;
        }
        let total = DISPATCH.active_workers.load(Ordering::Relaxed);
        let packed = if primary_slot < MAX_WORKERS {
            DISPATCH.slot_assignments[primary_slot].load(Ordering::Acquire)
        } else {
            0
        };
        if let Some(rank) = cranos_runtime::ap_service::resolve_slot_assignment(cur, packed, total)
        {
            idle_spins = 0;
            let f_raw = DISPATCH.fn_ptr.load(Ordering::Relaxed);
            if f_raw != 0 {
                let f: WorkFn = unsafe { core::mem::transmute(f_raw) };
                let ctx = DISPATCH.ctx_ptr.load(Ordering::Relaxed) as *const ();
                f(rank, total, ctx);
            }
            DONE.count.fetch_add(1, Ordering::Release);
            // Many short jobs in a row leave no time for a sleep, so the timer does not come.
            between_pieces(primary_slot);
        } else {
            // Unused core for this dispatch (or non-work epoch):
            // return straight to its sleep so it burns ~0 W instead of spinning.
            idle_spins = AP_IDLE_SPINS;
        }
    }
}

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

pub fn online_cores() -> usize {
    ONLINE_CORES.load(Ordering::Acquire)
}

pub fn physical_cores() -> usize {
    PHYSICAL_CORES.load(Ordering::Acquire).max(1)
}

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

fn park_for_warm_handoff() -> ! {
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
