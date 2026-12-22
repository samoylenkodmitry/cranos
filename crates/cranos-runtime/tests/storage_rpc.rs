//! Exercise the kernel's single VFS2 slot through the production spinlock.
extern crate alloc;

use cranos_runtime::vfs_bridge::{OP_READ, OP_WRITE, STATUS_EIO, STATUS_OK};
#[path = "../../cranos-kernel/src/storage_bridge/rpc.rs"]
mod rpc;
#[allow(dead_code)]
#[path = "../../cranos-kernel/src/sync.rs"]
mod sync;
use rpc::{RpcMailbox, VfsMessage};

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

fn read(mailbox: &RpcMailbox, byte: u8) {
    assert!(mailbox.pending());
    let (op, frame) = mailbox.receive().unwrap();
    assert_eq!(op, OP_READ);
    assert_eq!(frame.status, STATUS_OK);
    assert_eq!((frame.arg0, frame.arg1), (u64::from(byte) << 32, 1));
    assert_eq!((frame.aux0, frame.aux1), (17, 21));
    assert_eq!(frame.payload, [byte]);
    assert!(!mailbox.pending());
    assert!(mailbox.receive().is_none());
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
    assert!(mailbox.receive().is_none());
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
    assert!(mailbox.receive().is_none());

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
