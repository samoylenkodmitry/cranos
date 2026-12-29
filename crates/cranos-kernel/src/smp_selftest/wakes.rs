use alloc::sync::Arc;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::cpu;
use crate::idt;
use crate::smp;
use crate::spare_work::{self, Work};

#[derive(Default)]
pub(super) struct Wakes {
    pub(super) asleep: usize,
    pub(super) jobs: usize,
    pub(super) short: usize,
    pub(super) longest_ns: u64,
    pub(super) device: usize,
    pub(super) spare: usize,
    pub(super) timer_ns: u64,
}

impl Wakes {
    pub(super) fn ok(&self, cores: usize) -> bool {
        let others = cores - 1;
        (self.asleep, self.device, self.spare, self.short) == (others, others, others, 0)
            && (others == 0 || self.jobs > 0 && self.timer_ns >= 1_900_000)
    }
}

fn wait_until(limit_ms: u64, done: impl Fn() -> bool) -> bool {
    let end = cpu::now_nanos() + limit_ms * 1_000_000;
    while !done() {
        if cpu::now_nanos() > end {
            return false;
        }
        smp::cpu_relax();
    }
    true
}

static TIMER_SLEEP_NS: AtomicU64 = AtomicU64::new(0);

extern "C" fn sleep_with_timer(_: *mut ()) {
    let start = cpu::now_nanos();
    smp::arm_ap_oneshot_timer_ticks(smp::ap_lapic_ticks_per_ms().saturating_mul(2));
    // The wake for the start of this core can come late and end a sleep. Without the timer the last sleep never ends.
    while cpu::now_nanos() - start < 1_900_000 {
        smp::enter_deep_idle_sti();
    }
    TIMER_SLEEP_NS.store(cpu::now_nanos() - start, Ordering::SeqCst);
}

pub(super) fn wake_cores(cores: usize) -> Wakes {
    let all_sleep = || (1..cores).all(smp::sleeps);
    let mut wakes = Wakes::default();
    if cores < 2 {
        return wakes;
    }
    wait_until(2_000, all_sleep);
    wakes.asleep = (1..cores).filter(|&core| smp::sleeps(core)).count();
    if wakes.asleep < cores - 1 {
        return wakes;
    }

    let run_job = |wakes: &mut Wakes| {
        let (took_part, latest) = (AtomicUsize::new(0), AtomicU64::new(0));
        let start = cpu::now_nanos();
        smp::parallel_run(cores, &|_, _| {
            latest.fetch_max(cpu::now_nanos().saturating_sub(start), Ordering::Relaxed);
            took_part.fetch_add(1, Ordering::Relaxed);
        });
        wakes.jobs += 1;
        wakes.short += usize::from(took_part.into_inner() != cores);
        wakes.longest_ns = wakes.longest_ns.max(latest.into_inner());
    };
    let end = cpu::now_nanos() + 300_000_000;
    while wakes.jobs < 32 || wakes.jobs < 2_000 && cpu::now_nanos() < end {
        // One job comes while all cores sleep. The next one comes at the moment when one core falls asleep.
        let falls_asleep = 1 + wakes.jobs / 2 % (cores - 1);
        let is_even = wakes.jobs % 2 == 0;
        wait_until(100, || {
            if is_even {
                all_sleep()
            } else {
                smp::sleeps(falls_asleep)
            }
        });
        run_job(&mut wakes);
    }

    const SLOT: usize = idt::DRIVER_MSI_VECTOR_COUNT - 1;
    for core in 1..cores {
        wait_until(1_000, || smp::sleeps(core));
        let before = idt::peek_driver_msi_count(SLOT);
        smp::interrupt_core(core, idt::DRIVER_MSI_VECTOR_BASE + SLOT as u8);
        wakes.device += usize::from(wait_until(1_000, || {
            idt::peek_driver_msi_count(SLOT) != before
        }));
    }

    wait_until(1_000, all_sleep);
    let done = Arc::new(AtomicUsize::new(0));
    let mut pieces = alloc::vec::Vec::with_capacity(cores - 1);
    for _ in 1..cores {
        let done = Arc::clone(&done);
        pieces.push(Work::new(move || {
            done.fetch_add(1, Ordering::SeqCst);
            None
        }));
    }
    spare_work::give(pieces);
    wait_until(1_000, || done.load(Ordering::SeqCst) == cores - 1);
    wakes.spare = done.load(Ordering::SeqCst);

    wait_until(1_000, all_sleep);
    TIMER_SLEEP_NS.store(0, Ordering::SeqCst);
    if let Some(core) = smp::alloc_dedicated_ap() {
        unsafe { smp::start_dedicated_aps(&[(core, sleep_with_timer, core::ptr::null_mut())]) };
        if wait_until(1_000, || smp::is_ap_done(core)) {
            // Done dedicated AP must enter deep sleep instead of spinning while awaiting release.
            let slept_before_release = wait_until(1_000, || smp::sleeps(core.slot));
            smp::release_dedicated_ap_handle(core);
            if slept_before_release {
                wakes.timer_ns = TIMER_SLEEP_NS.load(Ordering::SeqCst);
                // The core takes part again. The others did not see the last start.
                wait_until(1_000, all_sleep);
                run_job(&mut wakes);
            }
        }
    }
    wakes
}
