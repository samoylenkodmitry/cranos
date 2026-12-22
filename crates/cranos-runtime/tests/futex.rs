use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use cranos_runtime::futex::{EINVAL, ETIMEDOUT, FUTEX_RELATIVE_TIMEOUT, FutexTable, Timespec};

fn monotonic_clock() -> impl Fn() -> u64 + Copy {
    static ORIGIN: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let origin = *ORIGIN.get_or_init(Instant::now);
    move || origin.elapsed().as_nanos().min(u64::MAX as u128) as u64
}

#[test]
fn invalid_arguments_return_einval_and_leak_no_slots() {
    let table: FutexTable<8> = FutexTable::new();
    let word = AtomicU32::new(7);
    let clock = monotonic_clock();

    unsafe {
        assert_eq!(table.wait(core::ptr::null(), 7, None, 0, clock), -EINVAL);
        // Unaligned pointer
        let unaligned = (word.as_ptr() as usize + 1) as *const u32;
        assert_eq!(table.wait(unaligned, 7, None, 0, clock), -EINVAL);
        // Unknown flags
        assert_eq!(table.wait(word.as_ptr(), 7, None, 2, clock), -EINVAL);
        // Negative sec / nsec / out-of-range nsec
        assert_eq!(
            table.wait(
                word.as_ptr(),
                7,
                Some(Timespec { tv_sec: -1, tv_nsec: 0 }),
                FUTEX_RELATIVE_TIMEOUT,
                clock,
            ),
            -EINVAL
        );
        assert_eq!(
            table.wait(
                word.as_ptr(),
                7,
                Some(Timespec { tv_sec: 0, tv_nsec: -1 }),
                FUTEX_RELATIVE_TIMEOUT,
                clock,
            ),
            -EINVAL
        );
        assert_eq!(
            table.wait(
                word.as_ptr(),
                7,
                Some(Timespec { tv_sec: 0, tv_nsec: 1_000_000_000 }),
                FUTEX_RELATIVE_TIMEOUT,
                clock,
            ),
            -EINVAL
        );
    }

    assert_eq!(table.wake(core::ptr::null(), 1), -EINVAL);
    let unaligned = (word.as_ptr() as usize + 1) as *const u32;
    assert_eq!(table.wake(unaligned, 1), -EINVAL);
    assert_eq!(table.wake(word.as_ptr(), -1), -EINVAL);
    assert_eq!(table.wake(word.as_ptr(), 0), 0);
    assert_eq!(table.active_waiters(), 0);
}

#[test]
fn zero_timeout_and_mismatch_return_immediately_with_immediate_reuse() {
    let table: FutexTable<2> = FutexTable::new();
    let word = AtomicU32::new(42);
    let clock = monotonic_clock();

    for _ in 0..32 {
        // Value mismatch returns 0 even with zero timeout.
        let r_mismatch = unsafe {
            table.wait(
                word.as_ptr(),
                99,
                Some(Timespec { tv_sec: 0, tv_nsec: 0 }),
                FUTEX_RELATIVE_TIMEOUT,
                clock,
            )
        };
        assert_eq!(r_mismatch, 0);
        assert_eq!(table.active_waiters(), 0);

        // Matching value with zero relative timeout returns -ETIMEDOUT and frees slot immediately.
        let r_zero = unsafe {
            table.wait(
                word.as_ptr(),
                42,
                Some(Timespec { tv_sec: 0, tv_nsec: 0 }),
                FUTEX_RELATIVE_TIMEOUT,
                clock,
            )
        };
        assert_eq!(r_zero, -ETIMEDOUT);
        assert_eq!(table.active_waiters(), 0);
    }
}

#[test]
fn wake_on_unchanged_word_and_aba_releases_waiter() {
    let table = Arc::new(FutexTable::<8>::new());
    let word = Arc::new(AtomicU32::new(123));
    let clock = monotonic_clock();

    let t = Arc::clone(&table);
    let w = Arc::clone(&word);
    let handle = thread::spawn(move || unsafe {
        t.wait(w.as_ptr(), 123, None, 0, clock)
    });

    while table.active_waiters() == 0 {
        thread::yield_now();
    }
    // Leave `*word == 123` completely unchanged and issue explicit wake.
    assert_eq!(table.wake(word.as_ptr(), 1), 1);
    assert_eq!(handle.join().unwrap(), 0);
    assert_eq!(table.active_waiters(), 0);

    // Also test ABA: change 123 -> 999 -> 123 before wake.
    let t2 = Arc::clone(&table);
    let w2 = Arc::clone(&word);
    let handle2 = thread::spawn(move || unsafe {
        t2.wait(w2.as_ptr(), 123, None, 0, clock)
    });
    while table.active_waiters() == 0 {
        thread::yield_now();
    }
    word.store(999, Ordering::SeqCst);
    word.store(123, Ordering::SeqCst);
    assert_eq!(table.wake(word.as_ptr(), 1), 1);
    assert_eq!(handle2.join().unwrap(), 0);
    assert_eq!(table.active_waiters(), 0);
}

#[test]
fn wake_one_among_two_waiters_wakes_exactly_one_then_second() {
    let table = Arc::new(FutexTable::<8>::new());
    let word = Arc::new(AtomicU32::new(5));
    let done = Arc::new(AtomicUsize::new(0));
    let clock = monotonic_clock();

    let mut handles = Vec::new();
    for _ in 0..2 {
        let t = Arc::clone(&table);
        let w = Arc::clone(&word);
        let d = Arc::clone(&done);
        handles.push(thread::spawn(move || {
            let r = unsafe { t.wait(w.as_ptr(), 5, None, 0, clock) };
            d.fetch_add(1, Ordering::SeqCst);
            r
        }));
    }

    while table.active_waiters() < 2 {
        thread::yield_now();
    }

    assert_eq!(table.wake(word.as_ptr(), 1), 1);
    let deadline = Instant::now() + Duration::from_secs(2);
    while done.load(Ordering::SeqCst) < 1 && Instant::now() < deadline {
        thread::yield_now();
    }
    assert_eq!(done.load(Ordering::SeqCst), 1);
    thread::sleep(Duration::from_millis(15));
    assert_eq!(done.load(Ordering::SeqCst), 1);
    assert_eq!(table.active_waiters(), 1);

    assert_eq!(table.wake(word.as_ptr(), 1), 1);
    for h in handles {
        assert_eq!(h.join().unwrap(), 0);
    }
    assert_eq!(done.load(Ordering::SeqCst), 2);
    assert_eq!(table.active_waiters(), 0);
}

#[test]
fn wake_all_releases_all_matching_waiters_and_leaves_other_address_parked() {
    let table = Arc::new(FutexTable::<16>::new());
    let word_a = Arc::new(AtomicU32::new(1));
    let word_b = Arc::new(AtomicU32::new(2));
    let clock = monotonic_clock();

    let mut a_handles = Vec::new();
    for _ in 0..4 {
        let t = Arc::clone(&table);
        let w = Arc::clone(&word_a);
        a_handles.push(thread::spawn(move || unsafe {
            t.wait(w.as_ptr(), 1, None, 0, clock)
        }));
    }
    let t_b = Arc::clone(&table);
    let w_b = Arc::clone(&word_b);
    let b_handle = thread::spawn(move || unsafe { t_b.wait(w_b.as_ptr(), 2, None, 0, clock) });

    while table.active_waiters() < 5 {
        thread::yield_now();
    }

    assert_eq!(table.wake(word_a.as_ptr(), i32::MAX), 4);
    for h in a_handles {
        assert_eq!(h.join().unwrap(), 0);
    }
    // Waiter on `word_b` must still be parked.
    assert_eq!(table.active_waiters(), 1);
    assert_eq!(table.wake(word_b.as_ptr(), 1), 1);
    assert_eq!(b_handle.join().unwrap(), 0);
    assert_eq!(table.active_waiters(), 0);
}

#[test]
fn timeout_vs_wake_race_resolves_once_and_reuses_tiny_table() {
    // Use a 1-slot table to prove immediate reuse after cancellation/timeout AND
    // verify wake count ALWAYS matches waiters that observed return == 0.
    let table = Arc::new(FutexTable::<1>::new());
    let word = Arc::new(AtomicU32::new(77));
    let fake_clock = Arc::new(AtomicU64::new(1_000_000));

    for round in 0..200u64 {
        let now = 1_000_000 + round * 10_000;
        fake_clock.store(now, Ordering::SeqCst);
        let target_deadline = now + 5_000;

        let t = Arc::clone(&table);
        let w = Arc::clone(&word);
        let clk = Arc::clone(&fake_clock);
        let waiter = thread::spawn(move || unsafe {
            // Absolute timeout at target_deadline
            let ts = Timespec {
                tv_sec: (target_deadline / 1_000_000_000) as i64,
                tv_nsec: (target_deadline % 1_000_000_000) as i32,
            };
            t.wait(w.as_ptr(), 77, Some(ts), 0, || clk.load(Ordering::Acquire))
        });

        while table.active_waiters() == 0 {
            thread::yield_now();
        }

        // Race advancing clock past deadline against waking the waiter on another thread.
        let t_wake = Arc::clone(&table);
        let w_wake = Arc::clone(&word);
        let waker = thread::spawn(move || t_wake.wake(w_wake.as_ptr(), 1));
        fake_clock.store(target_deadline + 1, Ordering::SeqCst);

        let woken = waker.join().unwrap();
        let ret = waiter.join().unwrap();
        if woken == 1 {
            assert_eq!(ret, 0, "round {round}: wake returned 1 so waiter MUST return 0, not timeout");
        } else {
            assert_eq!(woken, 0);
            assert_eq!(ret, -ETIMEDOUT, "round {round}: wake returned 0 so waiter MUST time out");
        }
        assert_eq!(table.active_waiters(), 0);
    }
}

#[test]
fn tight_poller_does_not_starve_wait_and_wake() {
    use core::sync::atomic::AtomicBool;

    // Reproduces the 16-core multi-CCD Zen 2 starvation scenario: a tight
    // `waiting_on()` poller continuously acquiring/releasing the table lock
    // must never starve a waiter parking on an unchanged word or its waker.
    let table = Arc::new(FutexTable::<16>::new());
    let word = Arc::new(AtomicU32::new(7));
    let done = Arc::new(AtomicBool::new(false));
    let t_poll = Arc::clone(&table);
    let w_poll = Arc::clone(&word);
    let d_poll = Arc::clone(&done);
    let poller = thread::spawn(move || {
        let mut polls = 0u64;
        while !d_poll.load(Ordering::Relaxed) {
            let _ = t_poll.waiting_on(w_poll.as_ptr());
            polls += 1;
        }
        polls
    });

    let start = Instant::now();
    let mut failure: Option<String> = None;
    for round in 0..200u32 {
        let t_w = Arc::clone(&table);
        let w_w = Arc::clone(&word);
        let waiter = thread::spawn(move || unsafe {
            let ts = Timespec {
                tv_sec: 2,
                tv_nsec: 0,
            };
            t_w.wait(w_w.as_ptr(), 7, Some(ts), FUTEX_RELATIVE_TIMEOUT, || {
                start.elapsed().as_nanos() as u64
            })
        });

        let wait_deadline = Instant::now() + Duration::from_secs(3);
        while table.waiting_on(word.as_ptr()) == 0
            && !waiter.is_finished()
            && Instant::now() < wait_deadline
        {
            core::hint::spin_loop();
        }
        if table.waiting_on(word.as_ptr()) == 0 {
            let _ = table.wake(word.as_ptr(), 1);
            let waiter_res = waiter.join();
            failure = Some(format!(
                "round {round}: waiter never observed in waiting_on (waiter_res={waiter_res:?})"
            ));
            break;
        }
        let woken = table.wake(word.as_ptr(), 1);
        let ret = waiter.join().unwrap();
        if woken != 1 || ret != 0 {
            failure = Some(format!(
                "round {round}: expected woken=1 ret=0, got woken={woken} ret={ret}"
            ));
            break;
        }
    }

    done.store(true, Ordering::Release);
    let polls = poller.join().unwrap();
    if let Some(err) = failure {
        panic!("{err}");
    }
    assert!(polls > 0);
    assert_eq!(table.active_waiters(), 0);
}
