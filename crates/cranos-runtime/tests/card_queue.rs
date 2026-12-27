use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use cranos_runtime::card_queue::{
    CardQueue, QUEUE_BYTES, QueueError, SLOT_WORDS, SLOTS, SharedMemory, copy, head, is_token,
    launch,
};

const ADDRESS: u64 = 0x20_0000_0000;
const ENDED: usize = 0x2000;

#[repr(C, align(4096))]
struct Page([AtomicU32; 1024]);

fn memory(bytes: usize) -> Arc<SharedMemory> {
    let pages: Vec<Page> = (0..bytes / 4096)
        .map(|_| Page([const { AtomicU32::new(0) }; 1024]))
        .collect();
    let start = pages.leak().as_ptr() as u64;
    let ranges: Vec<_> = (0..bytes as u64 / 4096)
        .rev()
        .map(|i| start + i * 4096..start + (i + 1) * 4096)
        .collect();
    Arc::new(unsafe { SharedMemory::new(&ranges) }.unwrap())
}

struct Card {
    memory: Arc<SharedMemory>,
    at: usize,
    get: Cell<u32>,
}

impl Card {
    fn word(&self, at: usize) -> u32 {
        let mut word = [0];
        assert!(self.memory.enter().unwrap().read(self.at + at, &mut word));
        word[0]
    }

    fn read(&self) -> Option<Vec<u32>> {
        if self.get.get() == self.word(0x8C) {
            return None;
        }
        let at = 0x4000 + self.get.get() as usize * 8;
        let entry = u64::from(self.word(at)) | u64::from(self.word(at + 4)) << 32;
        let place = ((entry & 0xFF_FFFF_FFFC) - ADDRESS) as usize;
        self.get.set((self.get.get() + 1) % 1024);
        Some(
            (0..(entry >> 42) as usize)
                .map(|i| self.word(place + i * 4))
                .collect(),
        )
    }

    fn ends(&self, number: u32) {
        assert!(
            self.memory
                .enter()
                .unwrap()
                .write(self.at + ENDED, &[number])
        );
    }
}

fn pair() -> (CardQueue, Card) {
    let memory = memory(2 * QUEUE_BYTES);
    let queue = CardQueue::new(memory.clone(), QUEUE_BYTES, ADDRESS).unwrap();
    (
        queue,
        Card {
            memory,
            at: QUEUE_BYTES,
            get: Cell::new(0),
        },
    )
}

#[test]
fn the_card_reads_each_command_once_and_in_order() {
    let (mut queue, card) = pair();
    assert_eq!(queue.ended_address(), ADDRESS + ENDED as u64);
    // More entries than the ring has, with up to 40 of them ahead of the card.
    let (mut read, rings) = (0u32, Cell::new(0));
    for i in 1..=5000u32 {
        let number = queue.next_number();
        assert_eq!(number, i);
        let words = vec![number; 1 + i as usize % SLOT_WORDS];
        assert_eq!(
            queue.submit(&words, || rings.set(rings.get() + 1)),
            Ok(true)
        );
        assert_eq!((queue.has_ended(number), rings.get()), (Ok(false), i));
        if i % 40 == 0 || i == 5000 {
            while let Some(words) = card.read() {
                read += 1;
                assert_eq!(words, vec![read; 1 + read as usize % SLOT_WORDS]);
            }
            card.ends(number - 1);
            assert_eq!(
                [number - 1, number].map(|n| queue.has_ended(n)),
                [Ok(true), Ok(false)]
            );
            card.ends(number);
            assert_eq!(
                (queue.has_ended(number), queue.in_flight()),
                (Ok(true), Ok(0))
            );
        }
    }
    assert_eq!(read, 5000);
}

#[test]
fn a_full_queue_keeps_the_commands_that_the_card_still_reads() {
    let (mut queue, card) = pair();
    for i in 1..=SLOTS {
        assert_eq!(queue.submit(&[i], || ()), Ok(true));
    }
    assert_eq!(queue.submit(&[7], || panic!("a doorbell")), Ok(false));
    assert_eq!(card.read(), Some(vec![1]));
    // The end of the first work frees one place.
    card.ends(1);
    assert_eq!(queue.submit(&[SLOTS + 1], || ()), Ok(true));
    assert_eq!(queue.submit(&[7], || panic!("a doorbell")), Ok(false));
    assert_eq!(
        (2..=SLOTS + 1)
            .map(|_| card.read().unwrap()[0])
            .collect::<Vec<_>>(),
        (2..=SLOTS + 1).collect::<Vec<_>>()
    );
}

#[test]
fn a_number_that_no_work_has_ends_the_queue() {
    for (first, second) in [
        (4, None),
        (u32::MAX, None),
        (0x8000_0000, None),
        (2, Some(1)),
        (3, Some(0)),
        (3, Some(4)),
    ] {
        let (mut queue, card) = pair();
        for i in 1..=3 {
            assert_eq!(queue.submit(&[i], || ()), Ok(true));
        }
        card.ends(first);
        if let Some(second) = second {
            assert_eq!(queue.has_ended(first), Ok(true));
            card.ends(second);
        }
        assert_eq!(
            queue.has_ended(1),
            Err(QueueError::Wrong),
            "{first} {second:?}"
        );
        // A right number later does not bring it back.
        card.ends(3);
        assert_eq!(queue.in_flight(), Err(QueueError::Wrong));
        assert_eq!(
            queue.submit(&[7], || panic!("a doorbell")),
            Err(QueueError::Wrong)
        );
    }
}

#[test]
fn wrong_memory_and_wrong_commands_are_refused() {
    let shared = memory(QUEUE_BYTES);
    assert!(CardQueue::new(shared.clone(), 4096, ADDRESS).is_none());
    assert!(CardQueue::new(shared.clone(), usize::MAX, ADDRESS).is_none());
    assert!(CardQueue::new(shared.clone(), 0, ADDRESS + 8).is_none());
    assert!(CardQueue::new(shared.clone(), 0, 1 << 40).is_none());
    let mut queue = CardQueue::new(shared.clone(), 0, ADDRESS).unwrap();
    assert_eq!(queue.submit(&[], || panic!("a doorbell")), Ok(false));
    assert_eq!(
        queue.submit(&[0; SLOT_WORDS + 1], || panic!("a doorbell")),
        Ok(false)
    );

    let used = shared.enter().unwrap();
    assert!(used.write(QUEUE_BYTES - 4, &[1]) && !used.write(QUEUE_BYTES - 4, &[1, 2]));
    assert!(
        !used.write(2, &[1])
            && !used.write(QUEUE_BYTES, &[1])
            && !used.read(usize::MAX - 3, &mut [0, 0])
    );
    let page = 4096;
    for ranges in [
        &[][..],
        std::slice::from_ref(&(page..page)),
        std::slice::from_ref(&(page + 8..page + 4096)),
        std::slice::from_ref(&(page..page + 100)),
    ] {
        assert!(unsafe { SharedMemory::new(ranges) }.is_none());
    }
}

#[test]
fn no_write_and_no_doorbell_after_the_end_of_the_memory() {
    let (mut queue, card) = pair();
    assert_eq!(queue.submit(&[1], || ()), Ok(true));
    assert!(!card.memory.is_free(), "it has not ended");
    let used = card.memory.enter().unwrap();
    card.memory.end();
    assert!(!card.memory.is_free(), "one use is not over");
    assert!(card.memory.enter().is_none());
    assert_eq!(
        queue.submit(&[2], || panic!("a doorbell")),
        Err(QueueError::Gone)
    );
    assert_eq!(queue.has_ended(1), Err(QueueError::Gone));
    drop(used);
    assert!(card.memory.is_free());
}

#[test]
fn the_pages_go_back_only_after_the_last_use() {
    for _ in 0..300 {
        let shared = memory(QUEUE_BYTES);
        let gone = AtomicBool::new(false);
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    while let Some(used) = shared.enter() {
                        assert!(
                            !gone.load(Ordering::SeqCst),
                            "a use after the pages went back"
                        );
                        assert!(used.write(ENDED, &[1]));
                        assert!(
                            !gone.load(Ordering::SeqCst),
                            "the pages went back during a use"
                        );
                    }
                });
            }
            scope.spawn(|| {
                shared.end();
                while !shared.is_free() {
                    std::hint::spin_loop();
                }
                gone.store(true, Ordering::SeqCst);
            });
        });
    }
}

#[test]
fn commands_have_the_words_of_the_dry_run() {
    let first = 0x73_0002_0000;
    assert_eq!(launch(first, false)[..2], [head(1, 0x1698, 1), 0x1011]);
    assert_eq!(launch(first, true)[..2], [head(1, 0x0110, 1), 0]);
    for after_all in [false, true] {
        assert_eq!(
            launch(first, after_all)[4..],
            [0x2001_20AD, 0x7300_0200, 0x2001_20AF, 3]
        );
    }
    let words = copy(0x21_0000_1000, 0x22_0000_2000, 0x3000, 0x20_0000_2000, 9);
    assert_eq!(words[2..7], [head(4, 0x400, 4), 0x22, 0x2000, 0x21, 0x1000]);
    assert_eq!(
        words[7..13],
        [
            head(4, 0x418, 1),
            0x3000,
            head(4, 0x240, 3),
            0x20,
            0x2000,
            9
        ]
    );
    assert_eq!(words[13..], [head(4, 0x300, 1), 0x18E]);
    assert!(
        is_token(0x0003_0011)
            && !is_token(0x0003_1011)
            && !is_token(1 << 23)
            && !is_token(u32::MAX)
    );
}

#[test]
fn refused_submission_stays_unended_then_retries_same_number_after_drain() {
    let (mut queue, card) = pair();
    // Before any submit, next_number() is not ended.
    let first = queue.next_number();
    assert_eq!(first, 1);
    assert_eq!(queue.has_ended(first), Ok(false));
    assert_eq!(queue.submit(&[], || panic!("a doorbell")), Ok(false));
    assert_eq!(queue.has_ended(first), Ok(false));

    // Fill the queue completely.
    for i in 1..=SLOTS {
        let n = queue.next_number();
        assert_eq!(n, i);
        assert_eq!(queue.has_ended(n), Ok(false));
        assert_eq!(queue.submit(&[n], || ()), Ok(true));
    }
    let next = queue.next_number();
    assert_eq!(next, SLOTS + 1);
    // Refused because the queue is full: next must not report ended.
    assert_eq!(queue.submit(&[next], || panic!("a doorbell")), Ok(false));
    assert_eq!(queue.has_ended(next), Ok(false));
    assert_eq!(queue.next_number(), next);

    // Drain all in-flight entries; refused next is still not submitted and still false.
    for expected in 1..=SLOTS {
        assert_eq!(card.read(), Some(vec![expected]));
    }
    card.ends(SLOTS);
    assert_eq!(queue.in_flight(), Ok(0));
    assert_eq!(queue.has_ended(SLOTS), Ok(true));
    assert_eq!(queue.has_ended(next), Ok(false));
    assert_eq!(queue.next_number(), next);

    // Retry with the exact same number after draining.
    assert_eq!(queue.submit(&[next], || ()), Ok(true));
    assert_eq!(queue.has_ended(next), Ok(false));
    assert_eq!(card.read(), Some(vec![next]));
    card.ends(next);
    assert_eq!(queue.has_ended(next), Ok(true));
}

#[test]
fn pausing_same_queue_differs_from_recovery_after_lost_queue() {
    // 1. Pause and resume on the same queue: drain in-flight work, keep memory alive, resume with next_number().
    let (mut queue, card) = pair();
    for i in 1..=3 {
        assert_eq!(queue.submit(&[i], || ()), Ok(true));
    }
    // Pause stops new submissions and waits for the batch boundary to drain.
    while card.read().is_some() {}
    card.ends(3);
    assert_eq!(queue.in_flight(), Ok(0));
    assert!(
        !card.memory.is_free(),
        "pausing keeps the queue memory live"
    );
    let resumed = queue.next_number();
    assert_eq!(resumed, 4);
    assert_eq!(queue.has_ended(resumed), Ok(false));
    // Resume on the same queue continues without losing sequence or reopening.
    assert_eq!(queue.submit(&[resumed], || ()), Ok(true));
    assert_eq!(card.read(), Some(vec![resumed]));
    card.ends(resumed);
    assert_eq!(queue.has_ended(resumed), Ok(true));

    // 2. Lost queue: memory ends, in-flight and future operations fail with Gone, recovery needs a fresh queue.
    let lost_num = queue.next_number();
    assert_eq!(queue.submit(&[lost_num], || ()), Ok(true));
    card.memory.end();
    assert!(card.memory.is_free());
    assert_eq!(queue.has_ended(lost_num), Err(QueueError::Gone));
    assert_eq!(
        queue.submit(&[lost_num + 1], || panic!("doorbell after loss")),
        Err(QueueError::Gone)
    );

    let (mut fresh_queue, fresh_card) = pair();
    assert_eq!(fresh_queue.next_number(), 1);
    assert_eq!(fresh_queue.has_ended(1), Ok(false));
    assert_eq!(fresh_queue.submit(&[1], || ()), Ok(true));
    assert_eq!(fresh_card.read(), Some(vec![1]));
    fresh_card.ends(1);
    assert_eq!(fresh_queue.has_ended(1), Ok(true));
}

#[test]
fn shared_memory_byte_ops_cross_discontiguous_pages_and_check_bounds() {
    let shared = memory(2 * 4096);
    let used = shared.enter().unwrap();
    // Unaligned write crossing page 0 -> page 1 boundary (note: pages are reversed in memory()).
    let payload: Vec<u8> = (0..37u8)
        .map(|i| i.wrapping_mul(7).wrapping_add(3))
        .collect();
    assert!(used.write_bytes(4096 - 13, &payload));
    let mut readback = vec![0u8; payload.len()];
    assert!(used.read_bytes(4096 - 13, &mut readback));
    assert_eq!(readback, payload);
    assert!(used.zero_bytes(4096 - 5, 11));
    assert!(used.read_bytes(4096 - 13, &mut readback));
    assert_eq!(&readback[..8], &payload[..8]);
    assert!(readback[8..19].iter().all(|&b| b == 0));
    assert_eq!(&readback[19..], &payload[19..]);
    // Out-of-bounds checks.
    assert!(!used.write_bytes(2 * 4096 - 2, &[1, 2, 3]));
    assert!(!used.read_bytes(2 * 4096 - 2, &mut [0; 3]));
    assert!(!used.zero_bytes(usize::MAX - 1, 4));
}
