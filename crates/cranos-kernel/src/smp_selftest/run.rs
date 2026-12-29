use alloc::string::String;
use alloc::sync::Arc;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

use cranos_runtime::kernel_wregs_gsp_nvbg_vrb_hotpath::{
    SmpSelftestView, SmpWakesView, write_smp_selftest_json_into,
};

use super::cond_futex::CrossCoreProbes;
use super::tls::{
    BSP_TLS_DEFAULT_TAG, check_fault_tls_preservation, check_worker_tls, read_bsp_tls_sentinel,
    set_bsp_tls_sentinel,
};
use super::wakes::{Wakes, wake_cores};
use crate::core_tls;
use crate::pal;
use crate::smp;
use crate::sync::SpinMutex;

/// Runs the full SMP synchronization + `%fs:` TLS + nested trap + SVM `VMSAVE`/`VMLOAD` selftest.
pub fn run_selftest_json() -> String {
    const MAX_SELFTEST_CORES: usize = 16;
    const ITERS: u64 = 400;
    const RW_ITERS: u64 = 100;
    const ARC_ITERS: u64 = 200;

    let max_cores = smp::physical_cores().clamp(1, MAX_SELFTEST_CORES);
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
    let probes = CrossCoreProbes::new();

    smp::parallel_run(max_cores, &|worker_id, total| {
        participating.fetch_add(1, Ordering::AcqRel);

        let (fs_base, scratch_addr, tls_ok) = check_worker_tls(layout.tcb_offset);
        fs_bases[worker_id].store(fs_base, Ordering::Release);
        tls_addrs[worker_id].store(scratch_addr, Ordering::Release);
        if !tls_ok {
            tls_errors.fetch_add(1, Ordering::Relaxed);
        }

        let tag = 0x5A00_0000_0000_0000u64 | (worker_id as u64);
        set_bsp_tls_sentinel(tag);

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
            if read_bsp_tls_sentinel() != tag {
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

        if total >= 2 {
            probes.run_worker(worker_id, tag);
        }

        // Restore BSP sentinel tag cleanly.
        if worker_id == 0 {
            set_bsp_tls_sentinel(BSP_TLS_DEFAULT_TAG);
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

    // 2. Ring-0 recoverable fault (`ud2`) + Ring-3 `iretq` `#GP` TLS preservation checks.
    let fault_tls_ok = check_fault_tls_preservation();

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
    let wakes = if by_interrupt {
        wake_cores(ran_cores)
    } else {
        Wakes::default()
    };
    let wakes_ok = !by_interrupt || wakes.ok(ran_cores);

    let active_waiters = pal::futex_active_waiters();
    let expected_mutex = (ran_cores as u64) * ITERS;
    let expected_rw = (ran_cores as u64) * RW_ITERS;
    let expected_arc = (ran_cores as u64) * ARC_ITERS;
    let multicore_cond_ok = probes.all_ok(ran_cores);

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
        cond_timeout_ok: probes.cond_timeout_ok.load(Ordering::Acquire),
        cond_cancel_ok: probes.cond_cancel_ok.load(Ordering::Acquire),
        cond_publish_ok: probes.cond_publish_ok.load(Ordering::Acquire),
        futex_unchanged_ok: probes.futex_unchanged_ok.load(Ordering::Acquire),
        futex_wake_ret: probes.futex_wake_ret.load(Ordering::Acquire),
        recovery_ownership_ok: probes.recovery_ownership_ok.load(Ordering::Acquire),
        ap_msr_ok: probes.ap_msr_ok.load(Ordering::Acquire),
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
