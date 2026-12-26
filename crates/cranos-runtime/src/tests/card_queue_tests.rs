use super::*;
use alloc::boxed::Box;

#[repr(C, align(4096))]
struct Page([AtomicU32; 1024]);

fn test_memory() -> Arc<SharedMemory> {
    let pages: Vec<Page> = (0..QUEUE_BYTES / PAGE)
        .map(|_| Page([const { AtomicU32::new(0) }; 1024]))
        .collect();
    let start = Box::leak(pages.into_boxed_slice()).as_ptr() as u64;
    Arc::new(unsafe { SharedMemory::new(&[start..start + QUEUE_BYTES as u64]) }.unwrap())
}

#[test]
fn wrap_at_u32_max_refuses_drains_and_retries_same_number() {
    let mem = test_memory();
    let start = u32::MAX - SLOTS;
    assert!(mem.enter().unwrap().write(ENDED_AT, &[start]));
    let mut q = CardQueue {
        memory: mem.clone(),
        at: 0,
        address: 0x20_0000_0000,
        sent: start,
        ended: start,
        error: None,
    };
    // Fill all SLOTS entries up to sent == u32::MAX so next_number() wraps to 0.
    for expected in (start + 1)..=u32::MAX {
        assert_eq!(q.next_number(), expected);
        assert_eq!(q.has_ended(expected), Ok(false));
        assert_eq!(q.submit(&[expected], || ()), Ok(true));
    }
    assert_eq!(q.sent, u32::MAX);
    let wrapped = q.next_number();
    assert_eq!(wrapped, 0);
    // Refused because the queue is full: wrapped fence 0 must NOT report ended.
    assert_eq!(
        q.submit(&[0], || panic!("doorbell on full queue")),
        Ok(false)
    );
    assert_eq!(q.has_ended(wrapped), Ok(false));
    assert_eq!(q.next_number(), 0);
    // Drain up to u32::MAX; fence 0 is still unsubmitted so still false.
    assert!(mem.enter().unwrap().write(ENDED_AT, &[u32::MAX]));
    assert_eq!(q.in_flight(), Ok(0));
    assert_eq!(q.has_ended(u32::MAX), Ok(true));
    assert_eq!(q.has_ended(wrapped), Ok(false));
    // Also verify an invalid empty submit at the wrap point does not advance or complete 0.
    assert_eq!(q.submit(&[], || panic!("doorbell on empty")), Ok(false));
    assert_eq!(q.has_ended(wrapped), Ok(false));
    assert_eq!(q.next_number(), 0);
    // Retry with the exact same wrapped number 0.
    assert_eq!(q.submit(&[0xCAFE], || ()), Ok(true));
    assert_eq!(q.sent, 0);
    let mut put = [u32::MAX];
    assert!(mem.enter().unwrap().read(PUT_AT, &mut put));
    assert_eq!(put[0], 0);
    assert_eq!(q.has_ended(u32::MAX), Ok(true));
    assert_eq!(q.has_ended(0), Ok(false));
    assert_eq!(q.has_ended(1), Ok(false));
    // Card completes wrapped fence 0.
    assert!(mem.enter().unwrap().write(ENDED_AT, &[0]));
    assert_eq!(q.has_ended(0), Ok(true));
    assert_eq!(q.has_ended(u32::MAX), Ok(true));
    assert_eq!(q.has_ended(1), Ok(false));
    // Next submission 1 works cleanly after the wrap.
    assert_eq!(q.next_number(), 1);
    assert_eq!(q.submit(&[1], || ()), Ok(true));
    assert_eq!(q.has_ended(1), Ok(false));
    // A future fence 2 that was never submitted triggers QueueError::Wrong.
    assert!(mem.enter().unwrap().write(ENDED_AT, &[2]));
    assert_eq!(q.has_ended(1), Err(QueueError::Wrong));
}
