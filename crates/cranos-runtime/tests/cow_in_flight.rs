use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;

use cranos_runtime::cow_in_flight::CowInFlight;

#[test]
fn sibling_vcpu_sees_in_flight_owner_and_wakes_on_release() {
    let table = Arc::new(CowInFlight::new());
    let stop = Arc::new(AtomicBool::new(false));
    let claimed = Arc::new(Barrier::new(2));

    let guard = table.try_claim(0, 42, 8).expect("vcpu 0 should claim");
    assert_eq!(table.try_claim(1, 42, 8).err(), Some(0));
    assert!(
        table.try_claim(2, 43, 8).is_ok(),
        "distinct chunks must copy in parallel"
    );

    let t_table = Arc::clone(&table);
    let t_stop = Arc::clone(&stop);
    let t_claimed = Arc::clone(&claimed);
    let waiter = thread::spawn(move || {
        t_claimed.wait();
        t_table.wait_until_clear(0, 42, &t_stop)
    });

    claimed.wait();
    drop(guard);

    assert!(
        waiter.join().expect("waiter thread must not panic"),
        "waiter should observe normal release"
    );
    assert!(
        table.try_claim(1, 42, 8).is_ok(),
        "chunk must be claimable again after release (e.g. after owner OOM)"
    );
}

#[test]
fn wait_until_clear_exits_promptly_on_stop() {
    let table = Arc::new(CowInFlight::new());
    let stop = Arc::new(AtomicBool::new(false));
    let _guard = table.try_claim(0, 7, 4).expect("claim chunk 7");

    let t_table = Arc::clone(&table);
    let t_stop = Arc::clone(&stop);
    let waiter = thread::spawn(move || t_table.wait_until_clear(0, 7, &t_stop));

    stop.store(true, Ordering::Release);
    assert!(
        !waiter.join().expect("waiter thread must not panic"),
        "waiter must abort when stop flag is raised"
    );
}

#[test]
fn out_of_range_and_sentinel_chunks_do_not_block() {
    let table = CowInFlight::new();
    let stop = AtomicBool::new(false);
    let _g = table
        .try_claim(0, u32::MAX, 4)
        .expect("sentinel chunk must return inert guard");
    assert!(
        table.try_claim(1, u32::MAX, 4).is_ok(),
        "sentinel chunk must never collide"
    );
    assert!(table.wait_until_clear(99, 1, &stop));
}
