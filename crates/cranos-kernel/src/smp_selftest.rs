//! Multi-core SMP synchronization, `hermit-abi` futex, and per-core `%fs:` TLS self-tests.
//!
//! Exposed via `POST /smp/selftest` and `GET /smp/tls_check` so both QEMU/KVM (`-smp 4`)
//! and bare-metal `samarch` (16 physical cores) can verify cross-core `std::sync`,
//! `SpinMutex`, `Arc`, per-core `%fs:` TLS isolation, Ring-0 nested fault TLS preservation,
//! and AMD SVM `VMSAVE`/`VMLOAD` TLS preservation end-to-end.

use alloc::string::String;
use alloc::sync::Arc;
use core::arch::asm;
use core::cell::Cell;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock, RwLock};
use std::time::Duration;

use cranos_runtime::futex::{FUTEX_RELATIVE_TIMEOUT, Timespec};
use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::{
    SmpSelftestView, SmpWakesView, TlsCheckView, write_smp_selftest_json_into,
    write_tls_check_json_into,
};

use crate::core_tls;
use crate::cpu;
use crate::idt;
use crate::pal;
use crate::smp;
use crate::spare_work::{self, Work};
use crate::sync::SpinMutex;

const TDATA_INIT_MAGIC: u64 = 0xCAFE_BABE_1234_5678;
const BSP_TLS_DEFAULT_TAG: u64 = 0xB5B5_1234_5678_9ABC;

thread_local! {
    static TLS_INIT_SENTINEL: Cell<u64> = const { Cell::new(TDATA_INIT_MAGIC) };
    static TLS_ZERO_SENTINEL: Cell<u64> = const { Cell::new(0) };
    static TLS_SCRATCH: Cell<u64> = const { Cell::new(BSP_TLS_DEFAULT_TAG) };
}

pub(crate) fn set_bsp_tls_sentinel(val: u64) -> u64 {
    TLS_SCRATCH.with(|c| {
        c.set(val);
        c.get()
    })
}

pub(crate) fn read_bsp_tls_sentinel() -> u64 {
    TLS_SCRATCH.with(Cell::get)
}

extern "sysv64" fn trigger_ud2(_a0: u64, _a1: u64, _a2: u64, _a3: u64) -> u64 {
    unsafe { asm!("ud2", options(noreturn)) }
}

/// Returns current BSP `%fs:` base and live TLS sentinel state (callable before/after Ring-3 apps).
pub fn tls_check_json() -> String {
    let fs_base = core_tls::current_fs_base();
    let self_ptr = if fs_base != 0 {
        unsafe { (fs_base as *const u64).read() }
    } else {
        0
    };
    let init_val = TLS_INIT_SENTINEL.with(Cell::get);
    let zero_val = TLS_ZERO_SENTINEL.with(Cell::get);
    let scratch_val = TLS_SCRATCH.with(Cell::get);
    let scratch_addr = TLS_SCRATCH.with(|c| c as *const Cell<u64> as u64);
    let layout = core_tls::layout();
    let ok = fs_base != 0
        && (fs_base & ((layout.align as u64) - 1)) == 0
        && self_ptr == fs_base
        && init_val == TDATA_INIT_MAGIC
        && zero_val == 0
        && scratch_addr < fs_base
        && fs_base - scratch_addr <= layout.tcb_offset as u64;
    let view = TlsCheckView {
        ok,
        fs_base,
        self_ptr,
        scratch_addr,
        scratch_val,
        tdata_ok: init_val == TDATA_INIT_MAGIC,
        tbss_ok: zero_val == 0,
        pt_tls_filesz: layout.filesz,
        pt_tls_memsz: layout.memsz,
        pt_tls_align: layout.align,
        tcb_offset: layout.tcb_offset,
        active_futex_waiters: pal::futex_active_waiters(),
    };
    let mut out = String::with_capacity(288);
    write_tls_check_json_into(&mut out, &view);
    out
}

/// The results of [`wake_cores`].
#[derive(Default)]
struct Wakes {
    /// The cores that slept at the same time.
    asleep: usize,
    jobs: usize,
    /// Jobs without one of the cores.
    short: usize,
    longest_ns: u64,
    device: usize,
    spare: usize,
    /// The sleep of a reserved core with a timer of 2 ms.
    timer_ns: u64,
}

impl Wakes {
    fn ok(&self, cores: usize) -> bool {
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

/// Gives each kind of work to cores that sleep until an interrupt. A lost wake holds `parallel_run` for
/// ever, so the caller of the test needs a time limit.
fn wake_cores(cores: usize) -> Wakes {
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
        wait_until(100, || if is_even { all_sleep() } else { smp::sleeps(falls_asleep) });
        run_job(&mut wakes);
    }

    const SLOT: usize = idt::DRIVER_MSI_VECTOR_COUNT - 1;
    for core in 1..cores {
        wait_until(1_000, || smp::sleeps(core));
        let before = idt::peek_driver_msi_count(SLOT);
        smp::interrupt_core(core, idt::DRIVER_MSI_VECTOR_BASE + SLOT as u8);
        wakes.device += usize::from(wait_until(1_000, || idt::peek_driver_msi_count(SLOT) != before));
    }

    wait_until(1_000, all_sleep);
    let done = Arc::new(AtomicUsize::new(0));
    let piece = |_| {
        let done = done.clone();
        Work::new(move || {
            done.fetch_add(1, Ordering::SeqCst);
            None
        })
    };
    spare_work::give((1..cores).map(piece).collect());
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

/// Runs the full SMP synchronization + `%fs:` TLS + nested trap + SVM `VMSAVE`/`VMLOAD` selftest.
pub fn run_selftest_json() -> String {
    const MAX_SELFTEST_CORES: usize = 16;
    let max_cores = smp::physical_cores().min(MAX_SELFTEST_CORES).max(1);
    let layout = core_tls::layout();

    // 1. Per-core TLS isolation + cross-core SpinMutex, std::sync::{Mutex, RwLock, OnceLock}, Arc.
    let fs_bases: [AtomicU64; MAX_SELFTEST_CORES] =
        [const { AtomicU64::new(0) }; MAX_SELFTEST_CORES];
    let tls_addrs: [AtomicU64; MAX_SELFTEST_CORES] =
        [const { AtomicU64::new(0) }; MAX_SELFTEST_CORES];
    let tls_errors = AtomicUsize::new(0);
    let std_mutex = Mutex::new(0u64);
    let spin_mutex = SpinMutex::new(0u64);
    let rw_lock = RwLock::new(0u64);
    let once_lock: OnceLock<u64> = OnceLock::new();
    let once_inits = AtomicUsize::new(0);
    let once_mismatches = AtomicUsize::new(0);
    let shared_arc = Arc::new(AtomicU64::new(0));
    let participating = AtomicUsize::new(0);

    // Cross-core Condvar timeout, explicit cancellation, publication, and unchanged-word futex wakeup.
    #[derive(Default)]
    struct CondState {
        cancelled: bool,
        published: Option<u64>,
    }
    let cond_pair = (Mutex::new(CondState::default()), Condvar::new());
    let cancel_ready = AtomicBool::new(false);
    let publish_ready = AtomicBool::new(false);
    let cond_timeout_ok = AtomicBool::new(false);
    let cond_cancel_ok = AtomicBool::new(false);
    let cond_publish_ok = AtomicBool::new(false);
    let futex_word = AtomicU32::new(7);
    let futex_unchanged_ok = AtomicBool::new(false);
    let futex_wake_ret = AtomicU32::new(0);
    let own_armed = AtomicBool::new(false);
    let own_ap_done = AtomicBool::new(false);
    let own_ap_ok = AtomicBool::new(false);
    let ap_msr_ok = AtomicBool::new(false);
    let recovery_ownership_ok = AtomicBool::new(false);

    const ITERS: u64 = 400;
    const RW_ITERS: u64 = 100;
    const ARC_ITERS: u64 = 200;

    smp::parallel_run(max_cores, &|worker_id, total| {
        participating.fetch_add(1, Ordering::AcqRel);

        let fs_base = core_tls::current_fs_base();
        let self_ptr = if fs_base != 0 {
            unsafe { (fs_base as *const u64).read() }
        } else {
            0
        };
        let init_val = TLS_INIT_SENTINEL.with(Cell::get);
        let zero_val = TLS_ZERO_SENTINEL.with(Cell::get);
        let scratch_addr = TLS_SCRATCH.with(|c| c as *const Cell<u64> as u64);

        fs_bases[worker_id].store(fs_base, Ordering::Release);
        tls_addrs[worker_id].store(scratch_addr, Ordering::Release);

        if fs_base == 0
            || self_ptr != fs_base
            || init_val != TDATA_INIT_MAGIC
            || zero_val != 0
            || scratch_addr >= fs_base
            || fs_base - scratch_addr > layout.tcb_offset as u64
        {
            tls_errors.fetch_add(1, Ordering::Relaxed);
        }

        let tag = 0x5A00_0000_0000_0000u64 | (worker_id as u64);
        TLS_SCRATCH.with(|c| c.set(tag));

        // Contend on std::sync::Mutex (real hermit-abi futex), SpinMutex, RwLock, OnceLock, Arc.
        for _ in 0..ITERS {
            {
                let mut g = std_mutex.lock().unwrap();
                *g += 1;
            }
            {
                let mut g = spin_mutex.lock();
                *g += 1;
            }
            if TLS_SCRATCH.with(Cell::get) != tag {
                tls_errors.fetch_add(1, Ordering::Relaxed);
            }
        }
        for _ in 0..RW_ITERS {
            {
                let _r = rw_lock.read().unwrap();
            }
            {
                let mut w = rw_lock.write().unwrap();
                *w += 1;
            }
        }
        let observed = *once_lock.get_or_init(|| {
            once_inits.fetch_add(1, Ordering::SeqCst);
            0x0ACE_10C4_u64
        });
        if observed != 0x0ACE_10C4_u64 {
            once_mismatches.fetch_add(1, Ordering::Relaxed);
        }
        for _ in 0..ARC_ITERS {
            let cloned = Arc::clone(&shared_arc);
            cloned.fetch_add(1, Ordering::Relaxed);
        }

        // Cross-core Condvar timeout, explicit cancellation, publication, and unchanged-word futex wakeup.
        if total >= 2 {
            if worker_id == 0 {
                let (lock, cvar) = &cond_pair;
                // Phase A: pure timed-out wait (no producer signal).
                let guard = lock.lock().unwrap();
                let (guard, timeout_res) = cvar
                    .wait_timeout(guard, Duration::from_millis(2))
                    .unwrap();
                cond_timeout_ok.store(
                    timeout_res.timed_out() && !guard.cancelled && guard.published.is_none(),
                    Ordering::Release,
                );

                // Phase B: explicit cross-core cancellation wakes waiter before timeout.
                cancel_ready.store(true, Ordering::Release);
                let (guard, cancel_res) = cvar
                    .wait_timeout_while(guard, Duration::from_millis(2000), |st| !st.cancelled)
                    .unwrap();
                cond_cancel_ok.store(
                    !cancel_res.timed_out() && guard.cancelled && guard.published.is_none(),
                    Ordering::Release,
                );

                // Phase C: explicit cross-core publication wakes waiter before timeout.
                publish_ready.store(true, Ordering::Release);
                let (guard, pub_res) = cvar
                    .wait_timeout_while(guard, Duration::from_millis(2000), |st| {
                        st.published.is_none()
                    })
                    .unwrap();
                let published = guard.published;
                drop(guard);
                cond_publish_ok.store(
                    !pub_res.timed_out() && published == Some(0xDEAD_C0DE),
                    Ordering::Release,
                );

                // Phase D: park on unchanged futex word 7; Core 1 wakes without mutating word.
                let ts = Timespec {
                    tv_sec: 2,
                    tv_nsec: 0,
                };
                let ret = unsafe {
                    pal::sys_futex_wait(
                        futex_word.as_ptr(),
                        7,
                        &ts as *const Timespec,
                        FUTEX_RELATIVE_TIMEOUT,
                    )
                };
                futex_unchanged_ok.store(
                    ret == 0 && futex_word.load(Ordering::Acquire) == 7,
                    Ordering::Release,
                );

                // Phase E: Cross-core recovery ownership isolation probe.
                // BSP arms both recovery slots; Core 1 tries non-owner claims and must
                // leave both BSP flags intact; BSP then checks Ring-0 vs transition-window
                // separation and claims its own slots cleanly.
                idt::arm_recovery_ownership_probe();
                own_armed.store(true, Ordering::Release);
                let own_deadline = crate::cpu::now_nanos() + 2_000_000_000;
                while !own_ap_done.load(Ordering::Acquire)
                    && crate::cpu::now_nanos() < own_deadline
                {
                    core::hint::spin_loop();
                }
                let bsp_own_ok = idt::finish_recovery_ownership_probe();
                recovery_ownership_ok.store(
                    own_ap_done.load(Ordering::Acquire)
                        && own_ap_ok.load(Ordering::Acquire)
                        && bsp_own_ok,
                    Ordering::Release,
                );
            } else if worker_id == 1 {
                let cancel_deadline = crate::cpu::now_nanos() + 2_000_000_000;
                while !cancel_ready.load(Ordering::Acquire)
                    && crate::cpu::now_nanos() < cancel_deadline
                {
                    core::hint::spin_loop();
                }
                if cancel_ready.load(Ordering::Acquire) {
                    crate::cpu::busy_wait_us(2_000);
                    let (lock, cvar) = &cond_pair;
                    let mut guard = lock.lock().unwrap();
                    guard.cancelled = true;
                    cvar.notify_one();
                }

                let pub_deadline = crate::cpu::now_nanos() + 2_000_000_000;
                while !publish_ready.load(Ordering::Acquire)
                    && crate::cpu::now_nanos() < pub_deadline
                {
                    core::hint::spin_loop();
                }
                if publish_ready.load(Ordering::Acquire) {
                    // Let Core 0 genuinely park in sys_futex_wait before publishing.
                    crate::cpu::busy_wait_us(2_000);
                    let (lock, cvar) = &cond_pair;
                    let mut guard = lock.lock().unwrap();
                    guard.published = Some(0xDEAD_C0DE);
                    cvar.notify_one();
                }

                // Wait for Core 0 to park specifically on `futex_word`, then wake on unchanged word 7.
                let deadline = crate::cpu::now_nanos() + 2_000_000_000;
                while pal::futex_waiting_on(futex_word.as_ptr()) == 0
                    && crate::cpu::now_nanos() < deadline
                {
                    core::hint::spin_loop();
                }
                let woken = pal::sys_futex_wake(futex_word.as_ptr(), 1);
                futex_wake_ret.store(woken.max(0) as u32, Ordering::Release);

                let own_deadline = crate::cpu::now_nanos() + 2_000_000_000;
                while !own_armed.load(Ordering::Acquire)
                    && crate::cpu::now_nanos() < own_deadline
                {
                    core::hint::spin_loop();
                }
                if own_armed.load(Ordering::Acquire) {
                    let (claims_ok, msr_ok) = idt::probe_non_owner_recovery_on_current_core();
                    let tls_ok = TLS_SCRATCH.with(Cell::get) == tag;
                    own_ap_ok.store(claims_ok && tls_ok, Ordering::Release);
                    ap_msr_ok.store(msr_ok && tls_ok, Ordering::Release);
                    own_ap_done.store(true, Ordering::Release);
                }
            }
        }

        // Restore BSP sentinel tag cleanly.
        if worker_id == 0 {
            TLS_SCRATCH.with(|c| c.set(BSP_TLS_DEFAULT_TAG));
        }
    });

    let ran_cores = participating.load(Ordering::Acquire);
    let mut distinct_fs = true;
    let mut distinct_tls = true;
    for i in 0..ran_cores {
        let fi = fs_bases[i].load(Ordering::Acquire);
        let ti = tls_addrs[i].load(Ordering::Acquire);
        if fi == 0 || ti == 0 {
            distinct_fs = false;
            distinct_tls = false;
        }
        for j in (i + 1)..ran_cores {
            if fi == fs_bases[j].load(Ordering::Acquire) {
                distinct_fs = false;
            }
            if ti == tls_addrs[j].load(Ordering::Acquire) {
                distinct_tls = false;
            }
        }
    }

    let std_mutex_sum = *std_mutex.lock().unwrap();
    let spin_mutex_sum = *spin_mutex.lock();
    let rw_sum = *rw_lock.read().unwrap();
    let arc_sum = shared_arc.load(Ordering::Acquire);
    let arc_strong = Arc::strong_count(&shared_arc);

    // 2. Ring-0 recoverable fault (`ud2`) + Ring-3 `iretq` `#GP` (non-canonical RIP while
    //    `IA32_FS_BASE == 0` and `CS == KERNEL_CS`) TLS preservation checks.
    let bsp_fs_before = core_tls::current_fs_base();
    set_bsp_tls_sentinel(0x7269_6E67_305F_746C);
    let fault_res = unsafe { idt::try_call_u64(trigger_ud2, 0, 0, 0, 0) };
    let ud2_ok = fault_res.is_err()
        && core_tls::current_fs_base() == bsp_fs_before
        && read_bsp_tls_sentinel() == 0x7269_6E67_305F_746C;
    let iretq_gp_res =
        unsafe { idt::try_call_ring3(0x0000_8000_0000_0000, 0x0000_7fff_0000_0000, 0, 0, 0, 0, 0, 0, 50) };
    let iretq_gp_ok = matches!(iretq_gp_res, Err(f) if f.vector == 13)
        && core_tls::current_fs_base() == bsp_fs_before
        && read_bsp_tls_sentinel() == 0x7269_6E67_305F_746C;
    let fault_tls_ok = ud2_ok && iretq_gp_ok;
    set_bsp_tls_sentinel(BSP_TLS_DEFAULT_TAG);

    // 3. AMD SVM `VMSAVE`/`VMLOAD` TLS preservation check when SVM is available.
    let (svm_tested, svm_tls_ok, svm_note): (bool, bool, String) = if crate::svm::is_supported() {
        match crate::svm::run_vmrun_probe() {
            Ok(_) => (true, true, String::from("ok")),
            Err(e) => (true, false, e),
        }
    } else {
        (false, true, String::from("svm_unavailable"))
    };
    set_bsp_tls_sentinel(BSP_TLS_DEFAULT_TAG);

    // 4. Work, a timer and a device wake each core out of its sleep.
    let by_interrupt = smp::sleeps_until_interrupt();
    let wakes = if by_interrupt { wake_cores(ran_cores) } else { Wakes::default() };
    let wakes_ok = !by_interrupt || wakes.ok(ran_cores);

    let active_waiters = pal::futex_active_waiters();
    let expected_mutex = (ran_cores as u64) * ITERS;
    let expected_rw = (ran_cores as u64) * RW_ITERS;
    let expected_arc = (ran_cores as u64) * ARC_ITERS;
    let multicore_cond_ok = if ran_cores >= 2 {
        cond_timeout_ok.load(Ordering::Acquire)
            && cond_cancel_ok.load(Ordering::Acquire)
            && cond_publish_ok.load(Ordering::Acquire)
            && futex_unchanged_ok.load(Ordering::Acquire)
            && futex_wake_ret.load(Ordering::Acquire) == 1
            && recovery_ownership_ok.load(Ordering::Acquire)
            && ap_msr_ok.load(Ordering::Acquire)
    } else {
        true
    };

    let ok = ran_cores >= 1
        && tls_errors.load(Ordering::Acquire) == 0
        && distinct_fs
        && distinct_tls
        && std_mutex_sum == expected_mutex
        && spin_mutex_sum == expected_mutex
        && rw_sum == expected_rw
        && once_inits.load(Ordering::Acquire) == 1
        && once_mismatches.load(Ordering::Acquire) == 0
        && arc_sum == expected_arc
        && arc_strong == 1
        && multicore_cond_ok
        && fault_tls_ok
        && svm_tls_ok
        && wakes_ok
        && active_waiters == 0;

    let view = SmpSelftestView {
        ok,
        physical_cores: smp::physical_cores(),
        ran_cores,
        distinct_fs,
        distinct_tls,
        tls_errors: tls_errors.load(Ordering::Acquire),
        std_mutex_sum,
        spin_mutex_sum,
        expected_mutex,
        rw_sum,
        expected_rw,
        once_inits: once_inits.load(Ordering::Acquire),
        arc_sum,
        arc_strong,
        cond_timeout_ok: cond_timeout_ok.load(Ordering::Acquire),
        cond_cancel_ok: cond_cancel_ok.load(Ordering::Acquire),
        cond_publish_ok: cond_publish_ok.load(Ordering::Acquire),
        futex_unchanged_ok: futex_unchanged_ok.load(Ordering::Acquire),
        futex_wake_ret: futex_wake_ret.load(Ordering::Acquire),
        recovery_ownership_ok: recovery_ownership_ok.load(Ordering::Acquire),
        ap_msr_ok: ap_msr_ok.load(Ordering::Acquire),
        fault_tls_ok,
        svm_tested,
        svm_tls_ok,
        svm_note: &svm_note,
        wakes: SmpWakesView {
            ok: wakes_ok,
            by_interrupt,
            asleep: wakes.asleep,
            jobs: wakes.jobs,
            short_jobs: wakes.short,
            longest_us: wakes.longest_ns / 1_000,
            device: wakes.device,
            spare: wakes.spare,
            timer_us: wakes.timer_ns / 1_000,
        },
        active_futex_waiters: active_waiters,
    };
    let mut out = String::with_capacity(768 + svm_note.len());
    write_smp_selftest_json_into(&mut out, &view);
    out
}
