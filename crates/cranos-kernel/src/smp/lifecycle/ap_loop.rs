use core::arch::asm;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::{cpu, gdt, idt, spare_work};

use super::super::dispatch::{DEDICATED_SLOTS, DISPATCH, DONE, MAX_WORKERS, WorkFn};
use super::super::idle::{
    AP_IDLE_SPINS, AP_IN_CC6, CORE_IDLE, NEXT_LOGICAL_SLOT, USE_MWAIT_IDLE, between_pieces,
    cares_for_sound, clear_sleep_enter, enter_deep_idle_sti, park_forever_deep, record_sleep_enter,
    record_sleep_return, set_local_slots, sleeps_until_interrupt, sound_turn,
    sync_amd_cstate_msrs_on_ap, throttle_parked_ap_pstate,
};
use super::super::lapic::{LAPIC_TICKS_PER_MS, current_lapic};
use super::power::park_for_warm_handoff;
use super::state::{APS_PARKED, ApMailbox, MAILBOX_PHYS, SUSPEND_APS, WARM_PARK_REQUEST};
use super::topology::is_smt_secondary_thread;

pub(super) extern "C" fn ap_entry(worker_id: u32) -> ! {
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
            idle_wait_ap(
                primary_slot,
                last_epoch,
                until_interrupt,
                use_mwait,
                &mut idle_spins,
            );
            continue;
        }
        last_epoch = cur;
        if WARM_PARK_REQUEST.load(Ordering::Acquire) {
            park_for_warm_handoff();
        }
        if primary_slot < MAX_WORKERS && DEDICATED_SLOTS[primary_slot].gate.is_reserved() {
            run_dedicated_slot(primary_slot, &mut last_epoch, &mut idle_spins);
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

fn idle_wait_ap(
    primary_slot: usize,
    last_epoch: u64,
    until_interrupt: bool,
    use_mwait: bool,
    idle_spins: &mut u32,
) {
    // A core without work does a piece of the spare work or checks memory. It leaves both with the next
    // epoch or for the sound.
    let is_free = || {
        !SUSPEND_APS.load(Ordering::Acquire)
            && !WARM_PARK_REQUEST.load(Ordering::Acquire)
            && DISPATCH.epoch.load(Ordering::Acquire) == last_epoch
            && !cares_for_sound(primary_slot)
    };
    if spare_work::run(is_free) {
        *idle_spins = 0;
        return;
    }
    crate::memory_check::run(primary_slot, || is_free() && !spare_work::waits());
    if WARM_PARK_REQUEST.load(Ordering::Acquire) {
        park_for_warm_handoff();
    }
    if *idle_spins < AP_IDLE_SPINS {
        *idle_spins += 1;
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
}

fn run_dedicated_slot(primary_slot: usize, last_epoch: &mut u64, idle_spins: &mut u32) {
    let slot = &DEDICATED_SLOTS[primary_slot];
    let f_raw = slot.fn_ptr.swap(0, Ordering::AcqRel);
    if f_raw == 0 {
        return;
    }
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
    *last_epoch = DISPATCH.epoch.load(Ordering::Acquire);
    let _ = slot.gate.acknowledge_handback();
    *idle_spins = AP_IDLE_SPINS;
}
