use std::sync::atomic::AtomicU32;

use cranos_runtime::card_link::{
    CardAnswer, CardError, CardLink, CardMemory, MOST_SHARED, MemoryKind, OPEN_BYTES, OpenCard,
    PageOp, WINDOW_CHUNK_BYTES, error_at, window_give_timeout_ms, window_timeout_ms,
};
use cranos_runtime::card_queue::{CardQueue, QUEUE_BYTES, QueueError};
use cranos_runtime::gpu_protocol::{Frame, FrameHeader, Opcode, ServiceBackingRegions, WireStatus};
use cranos_runtime::gpu_service::HOST_CARD_GEN;

const PAGES: u64 = 128;
const ADDRESS: u64 = 0x20_0000_0000;
const TOKENS: u64 = 0x0001_0008_0001_0007;
const OPEN_PAGES: u64 = OPEN_BYTES / 4096;

#[repr(C, align(4096))]
struct Page([AtomicU32; 1024]);

struct Service {
    link: CardLink,
    ram: u64,
    reserved: Vec<u32>,
}

impl Service {
    fn new() -> Self {
        let ram: Vec<Page> = (0..PAGES)
            .map(|_| Page([const { AtomicU32::new(0) }; 1024]))
            .collect();
        let ram = ram.leak().as_ptr() as u64;
        let mut link = CardLink::new();
        link.attach(ServiceBackingRegions {
            service_ram_hpa: ram,
            service_ram_bytes: PAGES * 4096,
            gpu_bar1: None,
        });
        Self {
            link,
            ram,
            reserved: Vec::new(),
        }
    }

    fn next(&mut self, opcode: Opcode) -> Frame {
        let frame = self
            .link
            .message()
            .unwrap_or_else(|| panic!("no {opcode:?}"));
        assert_eq!(
            (frame.header.opcode, frame.header.client_generation),
            (opcode, HOST_CARD_GEN)
        );
        frame
    }

    fn say(
        &mut self,
        opcode: Opcode,
        seq: u64,
        status: WireStatus,
        payload: Vec<u8>,
    ) -> Result<(), String> {
        let header = FrameHeader {
            opcode,
            status_or_flags: status as u32,
            payload_len: payload.len() as u32,
            client_generation: HOST_CARD_GEN,
            seq,
        };
        assert!(CardLink::is_card_frame(&header));
        let reserved = &mut self.reserved;
        self.link.handle(Frame { header, payload }, |op| match op {
            PageOp::Reserve(id, ranges) => {
                assert!(!ranges.is_empty() && !reserved.contains(&id));
                reserved.push(id);
                Ok(())
            }
            PageOp::Release(id) => {
                reserved.retain(|held| *held != id);
                Ok(())
            }
        })
    }

    fn reply(&mut self, opcode: Opcode, payload: Vec<u8>) -> Result<(), String> {
        let seq = self.next(opcode).header.seq;
        self.say(opcode, seq, WireStatus::Ok, payload)
    }

    fn lost(&mut self) {
        self.say(Opcode::CardLost, 0, WireStatus::Ok, Vec::new())
            .unwrap();
    }

    fn opened(&mut self) -> OpenCard {
        self.link.open().unwrap();
        self.reply(
            Opcode::CardOpen,
            open_answer(TOKENS, ADDRESS, 1, 0, OPEN_PAGES),
        )
        .unwrap();
        match self.link.answer() {
            Some(Ok(CardAnswer::Open(card))) => card,
            _ => panic!("no queues"),
        }
    }

    fn taken(&mut self, kind: MemoryKind, bytes: u64, payload: Vec<u8>) -> CardMemory {
        self.link.take(kind, bytes).unwrap();
        self.reply(Opcode::CardTake, payload).unwrap();
        match self.link.answer() {
            Some(Ok(CardAnswer::Taken(memory))) => memory,
            _ => panic!("no memory"),
        }
    }
}

fn words(numbers: &[u64]) -> Vec<u8> {
    numbers.iter().flat_map(|n| n.to_le_bytes()).collect()
}

fn pages(first: u64, count: u64) -> [u64; 4] {
    [count * 4096, 1 | 1 << 32, first, count]
}

fn open_answer(tokens: u64, address: u64, flags: u64, first: u64, count: u64) -> Vec<u8> {
    words(&[&[tokens, address, flags], pages(first, count).as_slice()].concat())
}

fn share_answer(id: u64, address: u64, first: u64, count: u64) -> Vec<u8> {
    words(&[&[id, address], pages(first, count).as_slice()].concat())
}

fn number(frame: &Frame, at: usize) -> u64 {
    u64::from_le_bytes(frame.payload[at..at + 8].try_into().unwrap())
}

#[test]
fn a_user_opens_takes_gives_and_leaves() {
    let mut service = Service::new();
    assert!(service.link.is_closed() && !service.link.has_message());
    let card = service.opened();
    assert_eq!(
        (card.address, card.tokens, card.software),
        (ADDRESS, [0x0001_0007, 0x0001_0008], true)
    );
    assert_eq!(card.memory.bytes(), OPEN_BYTES as usize);
    assert_eq!((error_at(0), error_at(1)), (0x20000, 0x21000));
    assert!(card.memory.enter().unwrap().write(error_at(1), &[5]));
    let place = (service.ram + error_at(1) as u64) as *const u32;
    assert_eq!(
        unsafe { place.read_volatile() },
        5,
        "the pages of the service"
    );

    let weights = service.taken(MemoryKind::Card, 5000, words(&[4, 0x21_0000_0000]));
    assert_eq!(
        (weights.id, weights.address, weights.bytes),
        (4, 0x21_0000_0000, 8192)
    );
    assert!(weights.shared.is_none());
    let copies = service.taken(
        MemoryKind::Shared,
        8192,
        share_answer(5, 0x22_0000_0000, 100, 2),
    );
    let copies = copies.shared.unwrap();
    assert_eq!(service.reserved, [0, 5]);

    // Memory in use stays.
    let used = copies.enter().unwrap();
    assert_eq!(service.link.give(5), Err(CardError::Busy));
    assert!(!service.link.has_message());
    drop(used);
    service.link.give(5).unwrap();
    assert!(copies.enter().is_none());
    let frame = service.next(Opcode::CardGive);
    assert_eq!(number(&frame, 0), 5);
    service
        .say(
            Opcode::CardGive,
            frame.header.seq,
            WireStatus::Ok,
            Vec::new(),
        )
        .unwrap();
    assert!(matches!(service.link.answer(), Some(Ok(CardAnswer::Given))));
    assert!(service.link.give(5).is_err());

    // The close waits for the last use.
    let used = card.memory.enter().unwrap();
    service.link.leave();
    assert!(!service.link.has_message() && card.memory.enter().is_none());
    assert_eq!(service.link.take(MemoryKind::Card, 1), Err(CardError::Busy));
    drop(used);
    assert!(service.link.has_message() && !service.link.is_closed());
    service.reply(Opcode::CardClose, Vec::new()).unwrap();
    assert!(service.link.is_closed() && service.reserved.is_empty());
    service.opened();
}

#[test]
fn a_lost_worker_ends_the_queue_before_the_pages_go_back() {
    let mut service = Service::new();
    let card = service.opened();
    let mut queue = CardQueue::new(card.memory.clone(), 0, card.address).unwrap();
    // A chain is in flight.
    assert_eq!(queue.submit(&[1], || ()), Ok(true));
    service.link.take(MemoryKind::Card, 4096).unwrap();
    let request = service.next(Opcode::CardTake).header.seq;
    service.lost();
    assert!(service.link.is_lost() && !service.link.has_message());
    assert_eq!(
        service.link.answer().and_then(Result::err),
        Some(CardError::Lost)
    );
    assert_eq!(queue.has_ended(1), Err(QueueError::Gone));
    assert_eq!(service.link.take(MemoryKind::Card, 1), Err(CardError::Lost));
    assert_eq!(service.reserved, [0], "the service holds the pages");
    service.link.leave();
    // The answer to the old request comes late.
    service
        .say(
            Opcode::CardTake,
            request,
            WireStatus::WorkerDead,
            Vec::new(),
        )
        .unwrap();
    service.reply(Opcode::CardClose, Vec::new()).unwrap();
    assert!(service.link.is_closed() && service.reserved.is_empty());
    service.opened();
}

#[test]
fn a_late_reply_before_leave_keeps_one_loss_and_holds_pages() {
    for give in [false, true] {
        let mut service = Service::new();
        let card = service.opened();
        let shared = service.taken(
            MemoryKind::Shared,
            4096,
            share_answer(7, 0x22_0000_0000, 100, 1),
        );
        let (op, wrong_op, request) = if give {
            service.link.give(shared.id).unwrap();
            (
                Opcode::CardGive,
                Opcode::CardTake,
                service.next(Opcode::CardGive).header.seq,
            )
        } else {
            service.link.take(MemoryKind::Card, 4096).unwrap();
            (
                Opcode::CardTake,
                Opcode::CardGive,
                service.next(Opcode::CardTake).header.seq,
            )
        };
        // Supervisor sends CardLost followed immediately by the failed reply before leave().
        service.lost();
        service
            .say(op, request, WireStatus::WorkerDead, Vec::new())
            .unwrap();
        assert!(service.link.is_lost() && !service.link.has_message());
        assert_eq!(
            service.link.answer().and_then(Result::err),
            Some(CardError::Lost)
        );
        assert!(service.link.answer().is_none(), "caller sees one loss");
        // The exception is consumed once: a duplicate reply is rejected.
        assert!(
            service
                .say(op, request, WireStatus::WorkerDead, Vec::new())
                .is_err()
        );
        assert!(card.memory.is_free());
        assert_eq!(
            service.reserved,
            [0, 7],
            "all pages stay held until CardClose"
        );
        service.link.leave();
        service.reply(Opcode::CardClose, Vec::new()).unwrap();
        assert!(service.link.is_closed() && service.reserved.is_empty());

        // An unrelated opcode with the interrupted sequence is also rejected.
        service.opened();
        let shared = service.taken(
            MemoryKind::Shared,
            4096,
            share_answer(8, 0x23_0000_0000, 101, 1),
        );
        let request = if give {
            service.link.give(shared.id).unwrap();
            service.next(Opcode::CardGive).header.seq
        } else {
            service.link.take(MemoryKind::Card, 4096).unwrap();
            service.next(Opcode::CardTake).header.seq
        };
        service.lost();
        assert!(
            service
                .say(wrong_op, request, WireStatus::WorkerDead, Vec::new())
                .is_err()
        );
        assert_eq!(service.reserved, [0, 8]);
        service.link.leave();
        service.reply(Opcode::CardClose, Vec::new()).unwrap();
        assert!(service.link.is_closed() && service.reserved.is_empty());
        service.opened();
    }
}

#[test]
fn a_dead_service_returns_all_shared_memory() {
    let mut service = Service::new();
    let card = service.opened();
    let mut queue = CardQueue::new(
        card.memory.clone(),
        QUEUE_BYTES,
        card.address + QUEUE_BYTES as u64,
    )
    .unwrap();
    service.taken(MemoryKind::Card, 1, words(&[1, 0x21_0000_0000]));
    service.taken(
        MemoryKind::Shared,
        1,
        share_answer(2, 0x22_0000_0000, 100, 1),
    );
    assert_eq!(queue.submit(&[1], || ()), Ok(true));
    service.link.take(MemoryKind::Card, 1).unwrap();
    let used = card.memory.enter().unwrap();
    let held = service.link.service_dead();
    assert_eq!((held.len(), held.iter().all(|m| m.is_free())), (2, false));
    drop(used);
    assert!(held.iter().all(|m| m.is_free()));
    assert_eq!(
        queue.submit(&[2], || panic!("a doorbell")),
        Err(QueueError::Gone)
    );
    assert_eq!(
        service.link.answer().and_then(Result::err),
        Some(CardError::Lost)
    );
    assert!(service.link.is_closed() && service.link.is_lost());
    service.link.leave();
    assert!(!service.link.has_message());
    assert_eq!(service.link.open(), Err(CardError::Lost));
}

#[test]
fn a_user_who_leaves_early_leaves_nothing_behind() {
    let mut service = Service::new();
    service.link.open().unwrap();
    service.link.leave();
    service
        .reply(
            Opcode::CardOpen,
            open_answer(TOKENS, ADDRESS, 0, 0, OPEN_PAGES),
        )
        .unwrap();
    service.reply(Opcode::CardClose, Vec::new()).unwrap();
    assert!(service.link.is_closed() && service.reserved.is_empty());

    for (status, error) in [
        (WireStatus::Unsupported, CardError::Unsupported),
        // A service from before this link.
        (WireStatus::UnknownClient, CardError::Unsupported),
        (WireStatus::Capacity, CardError::NoMemory),
        (WireStatus::Renderer, CardError::Lost),
    ] {
        service.link.open().unwrap();
        let seq = service.next(Opcode::CardOpen).header.seq;
        service
            .say(Opcode::CardOpen, seq, status, Vec::new())
            .unwrap();
        assert_eq!(service.link.answer().and_then(Result::err), Some(error));
        service.link.leave();
        assert!(service.link.is_closed() && !service.link.has_message());
    }
    service.opened();
}

#[test]
fn a_wrong_answer_ends_the_link() {
    let good = open_answer(TOKENS, ADDRESS, 0, 0, OPEN_PAGES);
    let mut long = good.clone();
    long.push(0);
    for (what, payload) in [
        (
            "one queue twice",
            open_answer(0x0001_0007_0001_0007, ADDRESS, 0, 0, OPEN_PAGES),
        ),
        (
            "no channel",
            open_answer(TOKENS | 1 << 31, ADDRESS, 0, 0, OPEN_PAGES),
        ),
        (
            "a flag of tomorrow",
            open_answer(TOKENS, ADDRESS, 2, 0, OPEN_PAGES),
        ),
        ("no address", open_answer(TOKENS, 0, 0, 0, OPEN_PAGES)),
        (
            "a half page",
            open_answer(TOKENS, ADDRESS + 8, 0, 0, OPEN_PAGES),
        ),
        (
            "an address outside",
            open_answer(TOKENS, (1 << 40) - 4096, 0, 0, OPEN_PAGES),
        ),
        (
            "pages outside of the service",
            open_answer(TOKENS, ADDRESS, 0, PAGES - 1, OPEN_PAGES),
        ),
        (
            "too few pages",
            open_answer(TOKENS, ADDRESS, 0, 0, OPEN_PAGES - 1),
        ),
        (
            "too many pages",
            open_answer(TOKENS, ADDRESS, 0, 0, OPEN_PAGES + 1),
        ),
        ("a short answer", good[..20].to_vec()),
        ("a long answer", long),
    ] {
        let mut service = Service::new();
        service.link.open().unwrap();
        assert!(service.reply(Opcode::CardOpen, payload).is_err(), "{what}");
        assert!(
            service.link.is_lost() && service.reserved.is_empty(),
            "{what}"
        );
        assert!(
            service.link.answer().is_none_or(|answer| answer.is_err()),
            "{what}"
        );
        service.link.leave();
        service.reply(Opcode::CardClose, Vec::new()).unwrap();
        assert!(service.link.is_closed(), "{what}");
    }

    let mut service = Service::new();
    service.opened();
    service.taken(MemoryKind::Card, 1, words(&[1, 0x21_0000_0000]));
    for payload in [
        words(&[1, 0x22_0000_0000]),
        words(&[0, 0x22_0000_0000]),
        words(&[1 << 32, 0x22_0000_0000]),
        words(&[2, 0x22_0000_0000, 0]),
        words(&[2]),
    ] {
        let mut service = Service::new();
        let card = service.opened();
        service.taken(MemoryKind::Card, 1, words(&[1, 0x21_0000_0000]));
        service.link.take(MemoryKind::Card, 4096).unwrap();
        assert!(service.reply(Opcode::CardTake, payload).is_err());
        assert!(service.link.is_lost() && card.memory.is_free());
    }
    assert!(
        service
            .say(Opcode::CardGive, 2, WireStatus::Ok, Vec::new())
            .is_err(),
        "no request"
    );
    assert_eq!(
        service.link.take(MemoryKind::Shared, 1),
        Err(CardError::Lost)
    );
}

#[test]
fn a_request_that_cannot_work_sends_nothing() {
    let mut service = Service::new();
    assert_eq!(
        service.link.take(MemoryKind::Card, 1),
        Err(CardError::Busy),
        "not open"
    );
    service.opened();
    assert_eq!(
        service.link.take(MemoryKind::Card, 0),
        Err(CardError::NoMemory)
    );
    assert_eq!(
        service.link.take(MemoryKind::Shared, MOST_SHARED + 1),
        Err(CardError::NoMemory)
    );
    assert_eq!(
        service.link.give(0),
        Err(CardError::Lost),
        "the queues go with the close"
    );
    assert_eq!(service.link.open(), Err(CardError::Busy));
    assert!(!service.link.has_message());
    service.link.take(MemoryKind::Card, 1).unwrap();
    assert_eq!(service.link.take(MemoryKind::Card, 1), Err(CardError::Busy));
    let seq = service.next(Opcode::CardTake).header.seq;
    service
        .say(Opcode::CardTake, seq, WireStatus::Capacity, Vec::new())
        .unwrap();
    assert_eq!(
        service.link.answer().and_then(Result::err),
        Some(CardError::NoMemory)
    );
    // A full card is no reason to lose the queues.
    service.taken(MemoryKind::Card, 1, words(&[1, 0x21_0000_0000]));
}

#[test]
fn is_open_is_positive_and_timed_out_unblocks_close() {
    let mut service = Service::new();
    assert!(!service.link.is_open(), "closed is not open");
    service.link.open().unwrap();
    let open_seq = service.next(Opcode::CardOpen).header.seq;
    assert!(!service.link.is_open(), "pending open is not open");

    // An unanswered Open timing out becomes Lost, consumes a late reply once, and closes cleanly.
    service.link.timed_out();
    assert!(!service.link.is_open());
    assert!(service.link.is_lost());
    assert_eq!(
        service.link.answer().and_then(Result::err),
        Some(CardError::Lost)
    );
    service
        .say(
            Opcode::CardOpen,
            open_seq,
            WireStatus::WorkerDead,
            Vec::new(),
        )
        .unwrap();
    service.link.leave();
    service.reply(Opcode::CardClose, Vec::new()).unwrap();
    assert!(service.link.is_closed());

    // Real open transitions is_open() to true, and leave() clears it immediately.
    let card = service.opened();
    assert!(service.link.is_open());
    let shared = service.taken(
        MemoryKind::Shared,
        4096,
        share_answer(1, 0x21_0000_0000, 100, 1),
    );
    service.link.take(MemoryKind::Card, 4096).unwrap();
    let take_seq = service.next(Opcode::CardTake).header.seq;
    let used = shared.shared.as_ref().unwrap().enter().unwrap();
    service.link.timed_out();
    assert!(!service.link.is_open());
    assert!(service.link.is_lost());
    assert_eq!(
        service.link.answer().and_then(Result::err),
        Some(CardError::Lost)
    );
    assert!(!shared.shared.as_ref().unwrap().is_free());
    service
        .say(
            Opcode::CardTake,
            take_seq,
            WireStatus::WorkerDead,
            Vec::new(),
        )
        .unwrap();
    service.link.leave();
    assert!(
        !service.link.has_message(),
        "waits for in-flight SharedUse before CardClose"
    );
    drop(used);
    assert!(card.memory.is_free() && shared.shared.as_ref().unwrap().is_free());
    service.reply(Opcode::CardClose, Vec::new()).unwrap();
    assert!(service.link.is_closed() && service.reserved.is_empty());
}

#[test]
fn queue_loss_during_pause_and_reclaim_holds_allocations_until_close_then_fresh_link_works() {
    let mut service = Service::new();
    let card = service.opened();
    let mut compute_q = CardQueue::new(card.memory.clone(), 0, card.address).unwrap();
    let slab = service.taken(MemoryKind::Card, 256 << 20, words(&[10, 0x24_0000_0000]));
    let shared = service.taken(
        MemoryKind::Shared,
        4096,
        share_answer(11, 0x25_0000_0000, 102, 1),
    );

    // Submit work and simulate worker loss before drain/pause completes.
    let target = compute_q.next_number();
    assert_eq!(compute_q.submit(&[1], || ()), Ok(true));
    assert_eq!(compute_q.has_ended(target), Ok(false));
    service.lost();
    // Drain sees QueueError::Gone (never idle!) and rejects CardGive while lost.
    assert_eq!(compute_q.in_flight(), Err(QueueError::Gone));
    assert_eq!(service.link.give(slab.id), Err(CardError::Lost));
    assert_eq!(service.link.give(shared.id), Err(CardError::Lost));
    assert_eq!(
        service.reserved,
        [0, 11],
        "allocations stay held until CardClose"
    );

    // Close finishes teardown cleanly, and a fresh link immediately accepts the next request.
    service.link.leave();
    service.reply(Opcode::CardClose, Vec::new()).unwrap();
    assert!(service.link.is_closed() && service.reserved.is_empty());

    let fresh = service.opened();
    assert!(service.link.is_open());
    let next_slab = service.taken(MemoryKind::Card, 64 << 20, words(&[1, 0x20_1000_0000]));
    assert_eq!(next_slab.id, 1);
    assert!(fresh.memory.enter().is_some());
    service.link.leave();
    service.reply(Opcode::CardClose, Vec::new()).unwrap();
    assert!(service.link.is_closed() && service.reserved.is_empty());
}

#[test]
fn window_memory_requires_2m_alignment_and_releases_cleanly() {
    let mut service = Service::new();
    let _card = service.opened();
    // Unaligned, zero, or >64 GiB windows are rejected locally before wire send.
    assert_eq!(
        service.link.take(MemoryKind::Window, 0),
        Err(CardError::NoMemory)
    );
    assert_eq!(
        service.link.take(MemoryKind::Window, 4096),
        Err(CardError::NoMemory)
    );
    assert_eq!(
        service.link.take(MemoryKind::Window, (2 << 20) + 4096),
        Err(CardError::NoMemory)
    );
    assert_eq!(
        service
            .link
            .take(MemoryKind::Window, (64 << 30) + (2 << 20)),
        Err(CardError::NoMemory)
    );

    // Valid 2 MiB-aligned weights window sends kind = 2 and receives a non-shared GPU VA.
    let bytes = 6 << 20;
    service.link.take(MemoryKind::Window, bytes).unwrap();
    let frame = service.next(Opcode::CardTake);
    assert_eq!(frame.payload, words(&[2, bytes]));
    service
        .say(
            Opcode::CardTake,
            frame.header.seq,
            WireStatus::Ok,
            words(&[42, 0x30_0000_0000]),
        )
        .unwrap();
    let Some(Ok(CardAnswer::Taken(win))) = service.link.answer() else {
        panic!("expected Window take answer");
    };
    assert_eq!(
        (win.id, win.address, win.bytes),
        (42, 0x30_0000_0000, bytes)
    );
    assert!(win.shared.is_none());

    // Giving back the window releases it cleanly without touching shared queue pins.
    service.link.give(win.id).unwrap();
    let give_frame = service.next(Opcode::CardGive);
    assert_eq!(give_frame.payload, words(&[42]));
    service
        .say(
            Opcode::CardGive,
            give_frame.header.seq,
            WireStatus::Ok,
            Vec::new(),
        )
        .unwrap();
    assert!(matches!(service.link.answer(), Some(Ok(CardAnswer::Given))));
    service.link.leave();
    service.reply(Opcode::CardClose, Vec::new()).unwrap();
    assert!(service.link.is_closed() && service.reserved.is_empty());
}

#[test]
fn window_timeouts_scale_with_chunk_count_and_clamp() {
    let mut prev_take = 0;
    let mut prev_give = 0;
    for bytes in [
        0u64,
        4 << 20,
        WINDOW_CHUNK_BYTES,
        (2560 << 20), // ~2.5 GiB (10 chunks)
        (25 << 30),   // 25 GiB (100 chunks, Qwen4 35B Q2_K)
        (35 << 30),   // 35 GiB (140 chunks, Qwen4 35B Q4_K_M)
        (64 << 30),   // max 64 GiB
    ] {
        let take_ms = window_timeout_ms(bytes);
        let give_ms = window_give_timeout_ms(bytes);
        assert!(
            take_ms >= prev_take,
            "take timeout must not decrease for {bytes}"
        );
        assert!(
            give_ms >= prev_give,
            "give timeout must not decrease for {bytes}"
        );
        assert!((6_000..=60_000).contains(&take_ms), "take_ms={take_ms}");
        assert!((3_000..=30_000).contains(&give_ms), "give_ms={give_ms}");
        prev_take = take_ms;
        prev_give = give_ms;
    }
    // 25 GiB (100 chunks) must comfortably clear observed 7.21 s map and multi-chunk unmap times.
    assert!(window_timeout_ms(25 << 30) >= 35_000);
    assert!(window_give_timeout_ms(25 << 30) >= 20_000);
    assert_eq!(window_timeout_ms(64 << 30), 60_000);
    assert_eq!(window_give_timeout_ms(64 << 30), 30_000);
}

#[test]
fn large_window_lost_worker_and_timeout_recover_to_fresh_open() {
    let big_win = 25u64 << 30;

    // 1. Mid-window worker crash delivers CardLost + late WorkerDead reply, holds pins until Close,
    //    then allows a fresh CardOpen and 25 GiB ReadWindow take.
    let mut service = Service::new();
    let card = service.opened();
    service.link.take(MemoryKind::Window, big_win).unwrap();
    let win_seq = service.next(Opcode::CardTake).header.seq;
    service.lost();
    assert!(service.link.is_lost());
    assert_eq!(
        service.link.answer().and_then(Result::err),
        Some(CardError::Lost)
    );
    assert_eq!(
        service.link.open(),
        Err(CardError::Busy),
        "cannot reopen before CardClose"
    );
    service
        .say(
            Opcode::CardTake,
            win_seq,
            WireStatus::WorkerDead,
            Vec::new(),
        )
        .unwrap();
    assert!(service.link.answer().is_none(), "single loss surfaced");
    assert!(card.memory.is_free());
    assert_eq!(service.reserved, [0]);
    service.link.leave();
    service.reply(Opcode::CardClose, Vec::new()).unwrap();
    assert!(service.link.is_closed() && service.reserved.is_empty());

    // 2. Host timeout mid-window transitions to Lost and closes cleanly even when no late reply
    //    arrives before CardClose, unblocking a fresh open.
    let _card2 = service.opened();
    service.link.take(MemoryKind::Window, big_win).unwrap();
    let _timed_seq = service.next(Opcode::CardTake).header.seq;
    service.link.timed_out();
    assert!(service.link.is_lost() && !service.link.is_open());
    assert_eq!(
        service.link.answer().and_then(Result::err),
        Some(CardError::Lost)
    );
    service.link.leave();
    service.reply(Opcode::CardClose, Vec::new()).unwrap();
    assert!(service.link.is_closed() && service.reserved.is_empty());

    let _card3 = service.opened();
    let win = service.taken(MemoryKind::Window, big_win, words(&[99, 0x30_0000_0000]));
    assert_eq!(
        (win.id, win.address, win.bytes),
        (99, 0x30_0000_0000, big_win)
    );
    service.link.give(win.id).unwrap();
    let gseq = service.next(Opcode::CardGive).header.seq;
    service
        .say(Opcode::CardGive, gseq, WireStatus::Ok, Vec::new())
        .unwrap();
    assert!(matches!(service.link.answer(), Some(Ok(CardAnswer::Given))));
    service.link.leave();
    service.reply(Opcode::CardClose, Vec::new()).unwrap();
    assert!(service.link.is_closed() && service.reserved.is_empty());
}
