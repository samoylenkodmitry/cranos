use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use cranos_runtime::llm_worker::{CpuWorkerPlan, TeamBarrier, choose_cpu_worker_budget};

#[test]
fn budget_never_steals_when_zero_free_aps_and_reserves_audio_ap_when_possible() {
    // 0 free APs (single-core or fully occupied Linux pool): share Core 0 with 1-token slices.
    assert_eq!(
        choose_cpu_worker_budget(8, 0, false),
        CpuWorkerPlan::SharedWithDesktop { prefill_batch: 1 }
    );
    assert_eq!(
        choose_cpu_worker_budget(8, 0, true),
        CpuWorkerPlan::SharedWithDesktop { prefill_batch: 1 }
    );

    // 1 free AP (e.g. 2-core VM): still run off Core 0 on that AP even if audio is active.
    assert_eq!(
        choose_cpu_worker_budget(8, 1, false),
        CpuWorkerPlan::DedicatedAps { workers: 1 }
    );
    assert_eq!(
        choose_cpu_worker_budget(8, 1, true),
        CpuWorkerPlan::DedicatedAps { workers: 1 }
    );

    // >= 2 free APs with audio playing: leave 1 AP (lowest slot) free for audio.
    assert_eq!(
        choose_cpu_worker_budget(8, 4, true),
        CpuWorkerPlan::DedicatedAps { workers: 3 }
    );
    assert_eq!(
        choose_cpu_worker_budget(8, 4, false),
        CpuWorkerPlan::DedicatedAps { workers: 4 }
    );
    assert_eq!(
        choose_cpu_worker_budget(2, 6, true),
        CpuWorkerPlan::DedicatedAps { workers: 2 }
    );
}

#[test]
fn private_team_barrier_dispatches_many_rounds_across_1_2_4_threads_without_interference() {
    for team_size in [1usize, 2, 4] {
        let barrier = TeamBarrier::new();
        let rounds = 200usize;
        let seen = AtomicUsize::new(0);

        thread::scope(|s| {
            for wid in 1..team_size {
                let b = &barrier;
                s.spawn(move || b.helper_loop(wid));
            }
            for r in 0..rounds {
                let per_worker = [
                    AtomicUsize::new(0),
                    AtomicUsize::new(0),
                    AtomicUsize::new(0),
                    AtomicUsize::new(0),
                ];
                barrier.run_parallel(team_size, &|wid, total| {
                    assert_eq!(total, team_size);
                    per_worker[wid].fetch_add(r + 1, Ordering::Relaxed);
                    seen.fetch_add(1, Ordering::Relaxed);
                });
                for slot in per_worker.iter().take(team_size) {
                    assert_eq!(slot.load(Ordering::Relaxed), r + 1);
                }
            }
            barrier.finish();
        });

        assert_eq!(seen.load(Ordering::Relaxed), rounds * team_size);
    }
}

#[test]
fn two_independent_team_barriers_and_cancel_flag_never_interfere() {
    let a = TeamBarrier::new();
    let b = TeamBarrier::new();
    let sum_a = AtomicUsize::new(0);
    let sum_b = AtomicUsize::new(0);

    thread::scope(|s| {
        let a_ref = &a;
        let b_ref = &b;
        let sum_a_ref = &sum_a;
        let sum_b_ref = &sum_b;

        let ha = s.spawn(move || a_ref.helper_loop(1));
        let hb = s.spawn(move || b_ref.helper_loop(1));

        let la = s.spawn(move || {
            for i in 0..100 {
                if a_ref.is_cancelled() {
                    break;
                }
                a_ref.run_parallel(2, &|wid, _| {
                    sum_a_ref.fetch_add(wid + 1, Ordering::Relaxed);
                });
                if i == 10 {
                    a_ref.request_cancel();
                }
            }
            a_ref.finish();
        });
        let lb = s.spawn(move || {
            for _ in 0..100 {
                assert!(!b_ref.is_cancelled());
                b_ref.run_parallel(2, &|wid, _| {
                    sum_b_ref.fetch_add(wid + 1, Ordering::Relaxed);
                });
            }
            b_ref.finish();
        });

        la.join().unwrap();
        lb.join().unwrap();
        ha.join().unwrap();
        hb.join().unwrap();
    });

    assert!(a.is_cancelled());
    assert!(!b.is_cancelled());
    assert_eq!(sum_a.load(Ordering::Relaxed), 11 * 3);
    assert_eq!(sum_b.load(Ordering::Relaxed), 100 * 3);
}

#[test]
fn immediate_finish_without_dispatches_exits_helpers_cleanly() {
    let barrier = TeamBarrier::new();
    barrier.request_cancel();
    thread::scope(|s| {
        for wid in 1..4 {
            let b = &barrier;
            s.spawn(move || b.helper_loop(wid));
        }
        barrier.finish();
    });
    assert!(barrier.is_cancelled());
}
