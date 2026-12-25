use cranos_runtime::guest_bell::GuestBell;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::thread;
use std::time::{Duration, Instant};

#[test]
fn a_sleeping_program_gets_one_byte_for_its_work() {
    let bell = GuestBell::new();
    assert!(bell.sleep(|| false));
    assert!(!bell.must_ring(false) && !bell.ring(false, || panic!("no work is here")));
    assert!(bell.must_ring(true) && bell.keeps_awake(true));
    assert!(bell.ring(true, || true));
    // The byte is there. The processors can halt while the program comes for its work.
    assert!(!bell.must_ring(true) && !bell.keeps_awake(true));
    assert!(!bell.ring(true, || panic!("the program is awake")));
}

#[test]
fn work_that_comes_in_the_same_moment_keeps_the_program_awake() {
    let bell = GuestBell::new();
    assert!(!bell.sleep(|| true));
    assert!(!bell.must_ring(true));
}

#[test]
fn a_console_that_takes_no_byte_yet_gets_it_at_the_next_look() {
    let bell = GuestBell::new();
    assert!(bell.sleep(|| false));
    assert!(!bell.ring(true, || false));
    assert!(bell.keeps_awake(true));
    assert!(bell.ring(true, || true));
}

#[test]
fn a_program_without_the_bell_asks_by_itself() {
    let bell = GuestBell::new();
    assert!(!bell.must_ring(true) && !bell.ring(true, || panic!("nobody reads this console")));
    // A processor that halts would look only at the next alarm of the program.
    assert!(bell.keeps_awake(true) && !bell.keeps_awake(false));
}

#[test]
fn a_new_start_does_not_know_the_sleep_of_the_last_one() {
    let bell = GuestBell::new();
    assert!(bell.sleep(|| false));
    bell.reset();
    assert!(!bell.must_ring(true) && !bell.ring(true, || panic!("the new program is not ready")));
}

/// The program and CranOS run at the same time. No request may wait for a program that sleeps.
#[test]
fn no_request_is_lost_between_the_question_and_the_sleep() {
    const REQUESTS: u32 = 100_000;
    let bell = GuestBell::new();
    let (sent, done) = (AtomicU32::new(0), AtomicU32::new(0));
    let has_work = || sent.load(Ordering::SeqCst) > done.load(Ordering::SeqCst);
    let (console, bytes) = channel();
    thread::scope(|scope| {
        scope.spawn(|| {
            let bytes = bytes;
            while done.load(Ordering::SeqCst) < REQUESTS {
                if has_work() {
                    done.fetch_add(1, Ordering::SeqCst);
                } else if bell.sleep(has_work) {
                    match bytes.recv_timeout(Duration::from_secs(10)) {
                        Err(RecvTimeoutError::Timeout) => panic!("the program sleeps with a request"),
                        _ => {}
                    }
                }
            }
        });
        let end = Instant::now() + Duration::from_secs(60);
        for number in 1..=REQUESTS {
            sent.store(number, Ordering::SeqCst);
            // One look follows each request. Later looks come only for a reason of their own.
            bell.ring(has_work(), || console.send(()).is_ok());
            while done.load(Ordering::SeqCst) < number {
                assert!(Instant::now() < end, "request {number} got no answer");
                std::hint::spin_loop();
            }
        }
        drop(console);
    });
}
