extern crate alloc;

use cranos_runtime::guest_user::{self, CopyError, PageFault};
use cranos_runtime::session_end::Disks;
use cranos_runtime::storage_rpc::{
    EJECT_STILL_SAVES, HungRequests, RpcTicket, STATUS_NOT_SENT, StorageRpcBroker, VfsMessage,
};
use cranos_runtime::storage_service::{FsKind, PartitionDesc, PartitionOwner, StorageLeaseTable};
use cranos_runtime::vfs_bridge::{
    OP_READ, OP_SYNC_UNMOUNT, OP_UNLINK, OP_WRITE, STATUS_EIO, STATUS_OK,
};
use std::convert::Infallible;
#[allow(dead_code)]
#[path = "../../cranos-kernel/src/storage_bridge/eject.rs"]
mod eject;
#[path = "../../cranos-kernel/src/storage_bridge/rpc.rs"]
mod rpc;
#[allow(dead_code)]
#[path = "../../cranos-kernel/src/sync.rs"]
mod sync;
use eject::{LastEject, LastStep, ServiceView};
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
    let received = mailbox.receive(|op, frame| {
        check(op, frame);
        Ok::<_, Infallible>(())
    });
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

/// A request for `path`. `data` follows the path.
fn on(path: &str, data: &str) -> VfsMessage {
    VfsMessage {
        aux0: path.len() as u32,
        payload: [path, data].concat().into_bytes(),
        ..message(0)
    }
}

fn hangs_in(mailbox: &RpcMailbox, op: u16, request: VfsMessage) -> bool {
    mailbox.submit(1, op, request).unwrap();
    assert!(receives(mailbox, |_, _| ()));
    let names_a_file = mailbox.hangs();
    mailbox.abort(1);
    assert_eq!(mailbox.poll(1, false).unwrap().unwrap_err(), STATUS_EIO);
    mailbox.start(1);
    names_a_file
}

/// Returns true when the service gets the request.
fn arrives(mailbox: &RpcMailbox, op: u16, request: VfsMessage) -> bool {
    mailbox.submit(1, op, request).unwrap();
    if !receives(mailbox, |_, _| ()) {
        let refused = mailbox.poll(1, false).unwrap().unwrap();
        assert_eq!((refused.status, refused.payload.len()), (STATUS_EIO, 0));
        return false;
    }
    assert!(mailbox.complete(Some((op, message(1)))));
    assert_eq!(mailbox.poll(1, false).unwrap().unwrap().payload, [1]);
    true
}

#[test]
fn the_next_service_never_gets_a_request_that_hung() {
    let mailbox = RpcMailbox::new();
    mailbox.start(1);
    assert!(arrives(&mailbox, OP_READ, on("/vol0/a", "")));
    assert!(hangs_in(&mailbox, OP_READ, on("/vol0/a", "")));
    assert!(!arrives(&mailbox, OP_READ, on("/vol0/a", "")));
    // Another part of the file hangs too. Other files and a delete of this one work.
    assert!(!arrives(&mailbox, OP_READ, VfsMessage { arg0: 9, ..on("/vol0/a", "") }));
    assert!(arrives(&mailbox, OP_READ, on("/vol0/ab", "")));
    assert!(arrives(&mailbox, OP_UNLINK, on("/vol0/a", "")));

    // Only the path of a write counts, and not its data.
    assert!(hangs_in(&mailbox, OP_WRITE, on("/vol0/b", "old")));
    assert!(!arrives(&mailbox, OP_WRITE, on("/vol0/b", "new text")));
    assert!(arrives(&mailbox, OP_WRITE, on("/vol0/bo", "ld")));
    assert!(!arrives(&mailbox, OP_READ, on("/vol0/a", "")));

    // The volumes were closed in order, so each file gets another try.
    mailbox.forget_hung();
    assert!(arrives(&mailbox, OP_READ, on("/vol0/a", "")));
    assert!(arrives(&mailbox, OP_WRITE, on("/vol0/b", "new")));

    // Nobody refuses the end of a service.
    assert!(!hangs_in(&mailbox, OP_SYNC_UNMOUNT, on("", "")));
    assert!(arrives(&mailbox, OP_SYNC_UNMOUNT, on("", "")));
}

#[test]
fn a_request_that_hangs_is_refused_also_after_its_time() {
    let mailbox = RpcMailbox::new();
    mailbox.start(1);
    mailbox.submit(1, OP_READ, on("/vol0/a", "")).unwrap();
    assert!(receives(&mailbox, |_, _| ()));
    assert_eq!(mailbox.poll(1, true).unwrap().unwrap_err(), STATUS_EIO);
    // This one waits behind it and did not hang.
    mailbox.submit(1, OP_READ, on("/vol0/b", "")).unwrap();
    assert!(mailbox.hangs());
    mailbox.abort(1);
    assert_eq!(mailbox.poll(1, false).unwrap().unwrap_err(), STATUS_EIO);
    mailbox.start(1);
    assert!(!arrives(&mailbox, OP_READ, on("/vol0/a", "")));
    assert!(arrives(&mailbox, OP_READ, on("/vol0/b", "")));
}

#[test]
fn the_oldest_request_that_hung_gets_another_try() {
    let mailbox = RpcMailbox::new();
    mailbox.start(1);
    let file = |n: usize| on(&format!("/vol0/{n}"), "");
    for n in 0..=HungRequests::MOST {
        assert!(hangs_in(&mailbox, OP_READ, file(n)));
    }
    assert!(arrives(&mailbox, OP_READ, file(0)));
    assert!((1..=HungRequests::MOST).all(|n| !arrives(&mailbox, OP_READ, file(n))));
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

#[test]
fn a_page_fault_during_the_delivery_keeps_the_request() {
    const BUFFER: u64 = guest::RANGE;
    let ram = guest::Ram::new();
    for page in 0..2 {
        ram.map(
            BUFFER + page * 4096,
            0x10_0000 + page * 4096,
            guest::WRITABLE_PAGE,
        );
    }
    let mailbox = RpcMailbox::new();
    mailbox.start(1);
    let payload: Vec<u8> = (0..5000).map(|i| i as u8).collect();
    let request = VfsMessage {
        payload: payload.clone(),
        ..message(11)
    };
    mailbox.submit(1, OP_WRITE, request).unwrap();
    let receive = || {
        mailbox.receive(|_, frame| unsafe {
            guest_user::write(&ram.table(), guest::ROOT, BUFFER, &frame.payload)
        })
    };

    ram.map(BUFFER + 4096, 0x10_1000, 0);
    let fault = PageFault {
        address: BUFFER + 4096,
        error_code: 0b110,
    };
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
    for (ticket, status) in [(active, STATUS_EIO), (queued, STATUS_NOT_SENT)] {
        assert_eq!(broker.take_completed(ticket), Some(Err(status)));
    }

    read(&mailbox, 5);
    assert!(mailbox.complete(Some((OP_READ, message(8)))));
    assert!(!broker.advance(10, &mailbox));
    assert_eq!(broker.take_completed(next).unwrap().unwrap().payload, [8]);
    assert_eq!(broker.completed_len(), 0);
    assert!(!broker.has_pending());
}

fn mounted_table() -> (StorageLeaseTable, u64) {
    let mut table = StorageLeaseTable::new();
    assert!(table.register_partition(PartitionDesc {
        vol_name: String::from("vol0"),
        disk_idx: 1,
        part_num: 1,
        byte_start: 1 << 20,
        byte_len: 64 << 20,
        sector_size: 512,
        fs_kind: FsKind::Ext4,
        is_esp: false,
        writable_backing: true,
        volume_id: vec![1, 2, 3, 4],
    }));
    let (generation, _) = table.claim_partitions_for_service(|_| true);
    assert!(table.confirm_mounted(generation, "vol0", true));
    (table, generation)
}

#[test]
fn queued_eject_behind_slow_write_keeps_disk_mounted_on_timeout_before_receipt() {
    let (mut leases, generation) = mounted_table();
    let mailbox = RpcMailbox::new();
    mailbox.start(generation);
    let mut broker = StorageRpcBroker::new();

    // A slow write is in flight in the storage service.
    let write = broker
        .enqueue(generation, OP_WRITE, message(1), 100)
        .unwrap();
    assert!(broker.advance(1, &mailbox));
    assert!(receives(&mailbox, |op, _| assert_eq!(op, OP_WRITE)));

    // User clicks Eject All while the write runs; partitions become Unmounting and duplicate clicks fail fast.
    let view = ServiceView {
        generation,
        ready: true,
        stopping: false,
        eject_received: false,
    };
    assert!(eject::may_eject(view, 0).is_ok());
    assert_eq!(leases.begin_unmount(generation), 1);
    let eject_ticket = broker
        .enqueue(generation, OP_SYNC_UNMOUNT, message(0), 150)
        .unwrap();
    assert!(eject::may_eject(view, generation).is_err());

    // The slow write times out at t=100; broker puts OP_SYNC_UNMOUNT into RequestReady, blocked behind
    // the unreturned reply of the hung write (`discard_reply == true`), so the guest never receives it.
    assert!(broker.advance(100, &mailbox));
    assert_eq!(broker.take_completed(write), Some(Err(STATUS_EIO)));
    assert!(is_idle(&mailbox));

    // At t=150 OP_SYNC_UNMOUNT times out without ever being received.
    assert!(!broker.advance(150, &mailbox));
    let reply = broker.take_completed(eject_ticket).unwrap();
    assert_eq!(reply, Err(STATUS_EIO));

    let done = eject::finish_eject(generation, view, reply, None);
    assert!(done.result.is_err());
    assert!(done.cancel_unmount);
    assert!(!done.stop_service);
    leases.cancel_unmount(generation);

    // Volume stays mounted RW for the storage service so subsequent writes/reads still work.
    assert_eq!(leases.active_service_vol("vol0"), Some((generation, true)));
    assert!(matches!(
        leases.snapshot()[0].1,
        PartitionOwner::StorageService { generation: g, rw: true, mounted: true } if g == generation
    ));
}

#[test]
fn queued_eject_after_slow_write_completes_cleanly_and_reports_flush_error() {
    let mailbox = RpcMailbox::new();
    mailbox.start(1);
    let mut broker = StorageRpcBroker::new();

    let write = broker.enqueue(1, OP_WRITE, message(9), 100).unwrap();
    let unmount = broker.enqueue(1, OP_SYNC_UNMOUNT, message(0), 150).unwrap();
    assert!(broker.advance(1, &mailbox));
    assert!(receives(&mailbox, |op, _| assert_eq!(op, OP_WRITE)));
    assert!(mailbox.complete(Some((OP_WRITE, message(9)))));
    assert!(broker.advance(50, &mailbox));
    assert!(broker.take_completed(write).unwrap().is_ok());

    // Service receives OP_SYNC_UNMOUNT and reports a flush error on vol0.
    assert!(receives(&mailbox, |op, _| assert_eq!(op, OP_SYNC_UNMOUNT)));
    let err_reply = VfsMessage {
        status: STATUS_EIO,
        arg0: 0,
        arg1: 0,
        aux0: 0,
        aux1: 0,
        payload: b"vol0".to_vec(),
    };
    assert!(mailbox.complete(Some((OP_SYNC_UNMOUNT, err_reply))));
    assert!(!broker.advance(60, &mailbox));

    let view = ServiceView {
        generation: 1,
        ready: true,
        stopping: false,
        eject_received: true,
    };
    let mut last = LastEject {
        generation: 1,
        ticket: None,
        fault: None,
    };
    let done = eject::finish_eject(
        1,
        view,
        broker.take_completed(unmount).unwrap(),
        Some(&mut last),
    );
    assert_eq!(
        done.result.as_ref().map_err(String::as_str),
        Err("Not every change is saved on: vol0")
    );
    assert!(!done.cancel_unmount);
    assert!(done.stop_service);
    assert_eq!(
        last.fault.as_deref(),
        Some("Not every change is saved on: vol0")
    );
}

#[test]
fn restart_waits_for_pending_manual_eject_and_keeps_failure_even_after_crash() {
    let running = ServiceView {
        generation: 1,
        ready: true,
        stopping: false,
        eject_received: false,
    };
    let mut last = LastEject {
        generation: 1,
        ticket: None,
        fault: None,
    };

    // While a manual eject is pending, LastEject pumps instead of submitting a second OP_SYNC_UNMOUNT.
    assert_eq!(
        eject::step_last_eject(&mut last, running, true, false),
        LastStep::Pump
    );

    // If the storage guest crashes (`generation == 0`) before the manual eject is reaped,
    // LastEject still reports Saving instead of prematurely declaring Clean.
    let stopped = ServiceView {
        generation: 0,
        ready: false,
        stopping: false,
        eject_received: false,
    };
    assert_eq!(
        eject::step_last_eject(&mut last, stopped, true, false),
        LastStep::Status(Disks::Saving)
    );

    // Reaping the aborted manual eject propagates its failure into LastEject for gen 1.
    let done = eject::finish_eject(1, stopped, Err(STATUS_EIO), Some(&mut last));
    assert!(!done.stop_service);
    assert!(!done.cancel_unmount);
    assert!(done.result.is_err());

    // Now LastEject exposes the failure instead of letting the restart lose data silently.
    assert_eq!(
        eject::step_last_eject(&mut last, stopped, false, false),
        LastStep::Status(Disks::Failed(String::from(
            "The storage service did not confirm that every change is saved."
        )))
    );

    // Conversely, if a manual eject timed out before receipt (guest still running),
    // clearing it lets LastEject submit its own unbounded OP_SYNC_UNMOUNT immediately.
    let mut retry_last = LastEject {
        generation: 2,
        ticket: None,
        fault: None,
    };
    let gen2 = ServiceView {
        generation: 2,
        ready: true,
        stopping: false,
        eject_received: false,
    };
    assert_eq!(
        eject::step_last_eject(&mut retry_last, gen2, false, false),
        LastStep::Submit(2)
    );
    retry_last.ticket = Some(RpcTicket(77));
    assert_eq!(
        eject::step_last_eject(&mut retry_last, gen2, false, false),
        LastStep::Poll {
            generation: 2,
            ticket: RpcTicket(77)
        }
    );
}

#[test]
fn delayed_completion_for_old_generation_leaves_new_service_untouched() {
    let gen2_ready = ServiceView {
        generation: 2,
        ready: true,
        stopping: false,
        eject_received: false,
    };
    let mut last_for_gen2 = LastEject {
        generation: 2,
        ticket: None,
        fault: None,
    };

    // A stale manual eject from generation 1 finishes after generation 2 has started.
    let stale_err = eject::finish_eject(1, gen2_ready, Err(STATUS_EIO), Some(&mut last_for_gen2));
    assert!(stale_err.result.is_err());
    assert!(!stale_err.cancel_unmount);
    assert!(!stale_err.stop_service);
    assert!(last_for_gen2.fault.is_none());

    // Even a stale Ok reply from generation 1 must not stop generation 2.
    let stale_ok = eject::finish_eject(1, gen2_ready, Ok(message(0)), Some(&mut last_for_gen2));
    assert!(stale_ok.result.is_ok());
    assert!(!stale_ok.stop_service);
    assert!(!stale_ok.cancel_unmount);

    // And a slow eject after receipt on generation 2 keeps generation 2 unmounting without stopping it.
    let gen2_received = ServiceView {
        generation: 2,
        ready: true,
        stopping: false,
        eject_received: true,
    };
    assert_eq!(
        eject::may_eject(gen2_received, 0)
            .as_ref()
            .map_err(String::as_str),
        Err(EJECT_STILL_SAVES)
    );
    let still_saving =
        eject::finish_eject(2, gen2_received, Err(STATUS_EIO), Some(&mut last_for_gen2));
    assert_eq!(
        still_saving.result.as_ref().map_err(String::as_str),
        Err(EJECT_STILL_SAVES)
    );
    assert!(!still_saving.cancel_unmount);
    assert!(!still_saving.stop_service);
    assert!(last_for_gen2.fault.is_none());
}

#[test]
fn begin_last_eject_after_guest_exit_before_manual_reap_preserves_failure() {
    // Manual eject is pending for generation 1, then the guest exits (`live_generation == 0`)
    // before `begin_last_eject()` runs later in the same tick.
    let stopped = ServiceView {
        generation: 0,
        ready: false,
        stopping: false,
        eject_received: false,
    };
    let tracked = eject::last_eject_generation(stopped.generation, 1);
    assert_eq!(tracked, 1);
    let mut last = LastEject {
        generation: tracked,
        ticket: None,
        fault: None,
    };

    assert_eq!(
        eject::step_last_eject(&mut last, stopped, true, false),
        LastStep::Status(Disks::Saving)
    );
    let done = eject::finish_eject(1, stopped, Err(STATUS_EIO), Some(&mut last));
    assert!(done.result.is_err());
    assert_eq!(
        eject::step_last_eject(&mut last, stopped, false, false),
        LastStep::Status(Disks::Failed(String::from(
            "The storage service did not confirm that every change is saved."
        )))
    );

    // If a new generation (2) is already live while an old manual eject (1) awaits reap,
    // `begin_last_eject` still tracks the live generation so stale gen-1 failures do not poison gen 2.
    assert_eq!(eject::last_eject_generation(2, 1), 2);
}
