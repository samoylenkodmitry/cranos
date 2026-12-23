//! Exercise the kernel's single VFS2 slot through the production spinlock.
extern crate alloc;

use cranos_runtime::guest_user::{self, CopyError, PageFault};
use cranos_runtime::vfs_bridge::{OP_READ, OP_WRITE, STATUS_EIO, STATUS_OK};
use std::convert::Infallible;
#[path = "../../cranos-kernel/src/storage_bridge/rpc.rs"]
mod rpc;
#[allow(dead_code)]
#[path = "../../cranos-kernel/src/sync.rs"]
mod sync;
use cranos_runtime::storage_rpc::{StorageRpcBroker, VfsMessage};
use rpc::RpcMailbox;
#[path = "support/guest_ram.rs"]
mod guest;

fn message(byte: u8) -> VfsMessage {
    VfsMessage {
        status: STATUS_OK,
        arg0: u64::from(byte) << 32,
        arg1: 1,
        aux0: 17,
        aux1: 21,
        payload: vec![byte],
    }
}

fn receives(mailbox: &RpcMailbox, check: impl FnOnce(u16, &VfsMessage)) -> bool {
    let received = mailbox.receive(|op, frame| Ok::<_, Infallible>(check(op, frame)));
    received.unwrap().is_some()
}

fn read(mailbox: &RpcMailbox, byte: u8) {
    assert!(mailbox.pending());
    assert!(receives(mailbox, |op, frame| {
        assert_eq!(op, OP_READ);
        assert_eq!(frame.status, STATUS_OK);
        assert_eq!((frame.arg0, frame.arg1), (u64::from(byte) << 32, 1));
        assert_eq!((frame.aux0, frame.aux1), (17, 21));
        assert_eq!(frame.payload, [byte]);
    }));
    assert!(!mailbox.pending());
    assert!(is_idle(mailbox));
}

fn is_idle(mailbox: &RpcMailbox) -> bool {
    !receives(mailbox, |_, _| panic!("no request is due"))
}

#[test]
fn timed_out_read_cannot_reply_to_the_next_read() {
    let mailbox = RpcMailbox::new();
    mailbox.start(1);
    mailbox.submit(1, OP_READ, message(11)).unwrap();
    read(&mailbox, 11);
    assert!(mailbox.poll(1, false).is_none());
    assert_eq!(mailbox.poll(1, true).unwrap().unwrap_err(), STATUS_EIO);

    mailbox.submit(1, OP_READ, message(22)).unwrap();
    assert!(is_idle(&mailbox));
    assert!(!mailbox.complete(Some((OP_READ, message(111)))));
    assert!(mailbox.poll(1, false).is_none());
    read(&mailbox, 22);
    assert!(mailbox.complete(Some((OP_READ, message(122)))));
    assert_eq!(mailbox.poll(1, false).unwrap().unwrap().payload, [122]);
}

#[test]
fn timeout_before_receive_needs_no_discard() {
    let mailbox = RpcMailbox::new();
    mailbox.start(1);
    mailbox.submit(1, OP_READ, message(11)).unwrap();
    assert_eq!(mailbox.poll(1, true).unwrap().unwrap_err(), STATUS_EIO);
    assert!(is_idle(&mailbox));

    mailbox.submit(1, OP_READ, message(22)).unwrap();
    read(&mailbox, 22);
    assert!(mailbox.complete(Some((OP_READ, message(122)))));
    assert!(!mailbox.complete(Some((OP_READ, message(123)))));
    // The service published its reply while the caller checked the deadline.
    assert_eq!(mailbox.poll(1, true).unwrap().unwrap().payload, [122]);
}

#[test]
fn a_second_timeout_keeps_the_first_reply_pending() {
    let mailbox = RpcMailbox::new();
    mailbox.start(1);
    mailbox.submit(1, OP_READ, message(11)).unwrap();
    read(&mailbox, 11);
    assert_eq!(mailbox.poll(1, true).unwrap().unwrap_err(), STATUS_EIO);
    mailbox.submit(1, OP_READ, message(22)).unwrap();
    assert_eq!(mailbox.poll(1, true).unwrap().unwrap_err(), STATUS_EIO);
    assert!(!mailbox.complete(Some((OP_READ, message(111)))));

    mailbox.submit(1, OP_READ, message(33)).unwrap();
    read(&mailbox, 33);
    assert!(mailbox.complete(Some((OP_READ, message(133)))));
    assert_eq!(mailbox.poll(1, false).unwrap().unwrap().payload, [133]);
}

#[test]
fn abort_survives_timeout_until_a_new_service_starts() {
    let mailbox = RpcMailbox::new();
    mailbox.start(1);
    mailbox.submit(1, OP_READ, message(11)).unwrap();
    read(&mailbox, 11);
    mailbox.abort(1);
    assert!(!mailbox.complete(Some((OP_READ, message(111)))));
    assert_eq!(mailbox.poll(1, true).unwrap().unwrap_err(), STATUS_EIO);
    assert_eq!(mailbox.submit(1, OP_READ, message(12)), Err(STATUS_EIO));

    mailbox.start(2);
    assert_eq!(mailbox.submit(1, OP_READ, message(13)), Err(STATUS_EIO));
    mailbox.submit(2, OP_READ, message(22)).unwrap();
    mailbox.abort(1);
    assert_eq!(mailbox.poll(1, true).unwrap().unwrap_err(), STATUS_EIO);
    read(&mailbox, 22);
    assert!(mailbox.complete(Some((OP_READ, message(122)))));
    assert_eq!(mailbox.poll(2, false).unwrap().unwrap().payload, [122]);
}

#[test]
fn failed_sends_do_not_block_the_next_request() {
    let mailbox = RpcMailbox::new();
    mailbox.start(1);
    for reply in [None, Some((OP_WRITE, message(111)))] {
        mailbox.submit(1, OP_READ, message(11)).unwrap();
        read(&mailbox, 11);
        assert!(!mailbox.complete(reply));
        assert_eq!(mailbox.poll(1, false).unwrap().unwrap_err(), STATUS_EIO);
    }
    mailbox.submit(1, OP_READ, message(22)).unwrap();
    read(&mailbox, 22);
    assert_eq!(mailbox.poll(1, true).unwrap().unwrap_err(), STATUS_EIO);
    mailbox.submit(1, OP_READ, message(33)).unwrap();
    assert!(!mailbox.complete(None));
    read(&mailbox, 33);
    assert!(mailbox.complete(Some((OP_READ, message(133)))));
    assert_eq!(mailbox.poll(1, false).unwrap().unwrap().payload, [133]);
}

/// The guest kernel removes a page of the buffer for a moment while it moves the page.
#[test]
fn a_page_fault_during_the_delivery_keeps_the_request() {
    const BUFFER: u64 = guest::RANGE;
    let ram = guest::Ram::new();
    for page in 0..2 {
        ram.map(BUFFER + page * 4096, 0x10_0000 + page * 4096, guest::WRITABLE_PAGE);
    }
    let mailbox = RpcMailbox::new();
    mailbox.start(1);
    let payload: Vec<u8> = (0..5000).map(|i| i as u8).collect();
    let request = VfsMessage { payload: payload.clone(), ..message(11) };
    mailbox.submit(1, OP_WRITE, request).unwrap();
    let receive = || {
        mailbox.receive(|_, frame| unsafe {
            guest_user::write(&ram.table(), guest::ROOT, BUFFER, &frame.payload)
        })
    };

    ram.map(BUFFER + 4096, 0x10_1000, 0);
    let fault = PageFault { address: BUFFER + 4096, error_code: 0b110 };
    assert_eq!(receive(), Err(CopyError::Page(fault)));
    assert!(mailbox.pending());
    assert!(mailbox.poll(1, false).is_none());

    ram.map(BUFFER + 4096, 0x20_0000, guest::WRITABLE_PAGE);
    assert_eq!(receive(), Ok(Some(())));
    assert!(!mailbox.pending());
    let mut copy = vec![0; payload.len()];
    unsafe { guest_user::read(&ram.table(), guest::ROOT, BUFFER, &mut copy) }.unwrap();
    assert_eq!(copy, payload);
    assert!(mailbox.complete(Some((OP_WRITE, message(111)))));
    assert_eq!(mailbox.poll(1, false).unwrap().unwrap().payload, [111]);
}

#[test]
fn broker_cancellation_and_late_reply_do_not_mix_with_the_next_request() {
    let mailbox = RpcMailbox::new();
    mailbox.start(1);
    let mut broker = StorageRpcBroker::new();
    let first = broker.enqueue(1, OP_READ, message(1), 12).unwrap();
    let second = broker.enqueue(1, OP_READ, message(2), 25).unwrap();
    assert!(broker.advance(1, &mailbox));
    read(&mailbox, 1);

    broker.cancel(first);
    assert!(broker.advance(12, &mailbox));
    assert!(broker.take_completed(first).is_none());
    assert!(is_idle(&mailbox));
    assert!(!mailbox.complete(Some((OP_READ, message(1)))));

    read(&mailbox, 2);
    assert!(mailbox.complete(Some((OP_READ, message(7)))));
    assert!(!broker.advance(25, &mailbox));
    assert_eq!(broker.take_completed(second).unwrap().unwrap().payload, [7]);
    assert!(!broker.has_pending());
    assert_eq!(broker.completed_len(), 0);
}

#[test]
fn broker_restarting_storage_finishes_old_tickets_and_admits_a_new_request() {
    let mailbox = RpcMailbox::new();
    mailbox.start(1);
    let mut broker = StorageRpcBroker::new();
    let active = broker.enqueue(1, OP_READ, message(3), 12).unwrap();
    let queued = broker.enqueue(1, OP_READ, message(4), 25).unwrap();
    assert!(broker.advance(1, &mailbox));
    read(&mailbox, 3);

    mailbox.abort(1);
    broker.abort_generation(1);
    mailbox.start(2);
    let next = broker.enqueue(2, OP_READ, message(5), 36).unwrap();
    assert!(broker.advance(7, &mailbox));
    for ticket in [active, queued] {
        assert_eq!(broker.take_completed(ticket), Some(Err(STATUS_EIO)));
    }

    read(&mailbox, 5);
    assert!(mailbox.complete(Some((OP_READ, message(8)))));
    assert!(!broker.advance(10, &mailbox));
    assert_eq!(broker.take_completed(next).unwrap().unwrap().payload, [8]);
    assert_eq!(broker.completed_len(), 0);
    assert!(!broker.has_pending());
}
