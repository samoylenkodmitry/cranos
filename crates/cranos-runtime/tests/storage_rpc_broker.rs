use core::cell::RefCell;

use cranos_runtime::storage_rpc::{
    DIRECT_CORE_NS, DIRECT_WAIT_NS, DirectEnd, DirectWait, EJECT_STILL_SAVES, Eject,
    FreezeVfsAction, PooledVfsChannel, PooledVfsReq, PooledVfsResume, PooledVfsSubmit,
    STATUS_NOT_SENT, StorageMailboxOps, StorageRpcBroker, VfsMessage, eject_result,
};
use cranos_runtime::surface::Binding;
use cranos_runtime::vcpu_sched::{PickDecision, PoolScheduler, VcpuKey, YieldOutcome};
use cranos_runtime::vfs_bridge::{
    OP_HOME_MARK, OP_READ, OP_STAT, OP_SYNC_UNMOUNT, OP_WRITE, STATUS_EIO, STATUS_OK,
};

#[derive(Default)]
struct MockMailboxState {
    generation: u64,
    aborted: bool,
    in_flight: Option<(u64, u16, VfsMessage)>,
    reply: Option<Result<VfsMessage, i16>>,
    discard_reply: bool,
    submitted_ops: Vec<(u64, u16)>,
}

struct MockMailbox(RefCell<MockMailboxState>);

impl MockMailbox {
    fn new(generation: u64) -> Self {
        Self(RefCell::new(MockMailboxState {
            generation,
            ..Default::default()
        }))
    }

    fn deliver_reply(&self, op: u16, payload: &[u8]) -> bool {
        let mut st = self.0.borrow_mut();
        if st.discard_reply {
            st.discard_reply = false;
            return false;
        }
        let Some((_, active_op, _)) = st.in_flight.take() else {
            return false;
        };
        if active_op != op {
            st.reply = Some(Err(STATUS_EIO));
            return false;
        }
        st.reply = Some(Ok(VfsMessage {
            status: STATUS_OK,
            arg0: payload.len() as u64,
            arg1: 0,
            aux0: 0,
            aux1: 0,
            payload: payload.to_vec(),
        }));
        true
    }

    fn abort_generation(&self, generation: u64) {
        let mut st = self.0.borrow_mut();
        if st.generation == generation {
            st.aborted = true;
            st.in_flight = None;
            st.reply = None;
        }
    }

    fn restart(&self, new_generation: u64) {
        let mut st = self.0.borrow_mut();
        st.generation = new_generation;
        st.aborted = false;
        st.in_flight = None;
        st.reply = None;
        st.discard_reply = false;
    }
}

impl StorageMailboxOps for MockMailbox {
    fn submit(&self, generation: u64, op: u16, data: VfsMessage) -> Result<(), i16> {
        let mut st = self.0.borrow_mut();
        if st.aborted || st.generation != generation || st.in_flight.is_some() || st.reply.is_some()
        {
            return Err(STATUS_EIO);
        }
        st.submitted_ops.push((generation, op));
        st.in_flight = Some((generation, op, data));
        Ok(())
    }

    fn poll(&self, generation: u64, expired: bool) -> Option<Result<VfsMessage, i16>> {
        let mut st = self.0.borrow_mut();
        if st.aborted || st.generation != generation {
            return Some(Err(STATUS_EIO));
        }
        if let Some(res) = st.reply.take() {
            return Some(res);
        }
        if expired {
            if st.in_flight.take().is_some() {
                st.discard_reply = true;
            }
            return Some(Err(STATUS_EIO));
        }
        None
    }
}

fn msg(tag: &[u8]) -> VfsMessage {
    VfsMessage {
        status: STATUS_OK,
        arg0: 0,
        arg1: 0,
        aux0: 0,
        aux1: 0,
        payload: tag.to_vec(),
    }
}

fn req(vcpu_id: u8, gva: u64, next_rip: u64) -> PooledVfsReq {
    PooledVfsReq {
        vcpu_id,
        binding: Binding {
            surface: 3,
            instance: 2,
        },
        cr3: 0x2000,
        gva,
        len: 4096,
        next_rip,
    }
}

#[test]
fn sync_caller_progresses_while_pooled_request_is_in_flight() {
    let mailbox = MockMailbox::new(1);
    let mut broker = StorageRpcBroker::new();

    // Pooled guest submits write (ticket 1) and yields BSP without holding any spinlock.
    let t_pooled = broker.enqueue(1, OP_WRITE, msg(b"pooled"), 1_000).unwrap();
    assert!(broker.advance(10, &mailbox));
    assert_eq!(broker.take_completed(t_pooled), None);

    // Synchronous BSP caller arrives while ticket 1 is in flight on storage-service.
    let t_sync = broker.enqueue(1, OP_STAT, msg(b"sync"), 1_000).unwrap();
    assert!(!broker.advance(20, &mailbox));

    // storage-service finishes ticket 1; sync caller's pump stashes ticket 1's reply and dispatches ticket 2.
    assert!(mailbox.deliver_reply(OP_WRITE, b"ok-pooled"));
    assert!(broker.advance(30, &mailbox));
    assert_eq!(broker.take_completed(t_sync), None);

    // storage-service finishes ticket 2; sync caller collects its own exact reply.
    assert!(mailbox.deliver_reply(OP_STAT, b"ok-sync"));
    assert!(!broker.advance(40, &mailbox));
    let sync_res = broker.take_completed(t_sync).unwrap().unwrap();
    assert_eq!(sync_res.payload, b"ok-sync");

    // Later, pooled VM's BSP poll collects ticket 1's stashed reply cleanly.
    let pooled_res = broker.take_completed(t_pooled).unwrap().unwrap();
    assert_eq!(pooled_res.payload, b"ok-pooled");
    assert!(!broker.has_pending());
    assert_eq!(broker.completed_len(), 0);
}

#[test]
fn timeout_late_reply_discard_and_generation_abort_do_not_wedge_mailbox() {
    let mailbox = MockMailbox::new(1);
    let mut broker = StorageRpcBroker::new();

    let t1 = broker.enqueue(1, OP_READ, msg(b"slow"), 100).unwrap();
    let t2 = broker.enqueue(1, OP_STAT, msg(b"next"), 500).unwrap();
    assert!(broker.advance(10, &mailbox));

    // Ticket 1 times out at t=100; mailbox sets discard_reply=true and broker immediately advances t2.
    assert!(broker.advance(100, &mailbox));
    assert_eq!(broker.take_completed(t1), Some(Err(STATUS_EIO)));

    // Late reply from timed-out t1 is discarded without corrupting t2.
    assert!(!mailbox.deliver_reply(OP_READ, b"late"));
    assert!(!broker.advance(120, &mailbox));
    assert_eq!(broker.take_completed(t2), None);

    // Now service aborts generation 1 while t2 is in flight and t3 is queued for gen 1.
    let t3 = broker.enqueue(1, OP_WRITE, msg(b"queued"), 500).unwrap();
    mailbox.abort_generation(1);
    broker.abort_generation(1);
    assert_eq!(
        broker.take_completed(t3),
        Some(Err(STATUS_NOT_SENT)),
        "the next service can get it"
    );
    assert!(!broker.advance(130, &mailbox));
    assert_eq!(broker.take_completed(t2), Some(Err(STATUS_EIO)));

    // After storage-service restarts on generation 2, fresh tickets succeed cleanly.
    mailbox.restart(2);
    let t4 = broker.enqueue(2, OP_STAT, msg(b"gen2"), 900).unwrap();
    assert!(broker.advance(200, &mailbox));
    assert!(mailbox.deliver_reply(OP_STAT, b"fresh"));
    assert!(!broker.advance(210, &mailbox));
    assert_eq!(
        broker.take_completed(t4).unwrap().unwrap().payload,
        b"fresh"
    );
}

#[test]
fn cancel_queued_in_flight_and_completed_tickets_leaves_no_leaks() {
    let mailbox = MockMailbox::new(1);
    let mut broker = StorageRpcBroker::new();

    let t_in_flight = broker.enqueue(1, OP_WRITE, msg(b"a"), 1_000).unwrap();
    let t_queued = broker.enqueue(1, OP_READ, msg(b"b"), 1_000).unwrap();
    let t_survivor = broker.enqueue(1, OP_STAT, msg(b"c"), 1_000).unwrap();
    assert!(broker.advance(10, &mailbox));

    // Cancel queued ticket before dispatch and cancel active in-flight ticket.
    broker.cancel(t_queued);
    broker.cancel(t_in_flight);

    // When storage-service finishes the cancelled in-flight op, broker drops its reply and dispatches t_survivor.
    assert!(mailbox.deliver_reply(OP_WRITE, b"dropped"));
    assert!(broker.advance(20, &mailbox));
    assert_eq!(broker.completed_len(), 0);

    // Complete t_survivor, then cancel it after completion -> zero retained completed entries.
    assert!(mailbox.deliver_reply(OP_STAT, b"kept"));
    assert!(!broker.advance(30, &mailbox));
    assert_eq!(broker.completed_len(), 1);
    broker.cancel(t_survivor);
    assert_eq!(broker.completed_len(), 0);
    assert!(!broker.has_pending());
}

#[test]
fn second_vfs_caller_yields_without_spinning_and_wakes_when_first_completes() {
    let mut ch = PooledVfsChannel::new();

    assert_eq!(
        ch.submit(req(0, 0x1000, 0x4004)),
        PooledVfsSubmit::SubmittedYield
    );
    assert!(ch.needs_bsp_poll());

    // Sibling vCPU 1 arrives while vCPU 0 is still submitted -> BusyYield (no lock spin).
    assert_eq!(
        ch.submit(req(1, 0x2000, 0x5004)),
        PooledVfsSubmit::BusyYield
    );
    assert!(ch.has_waiters());

    // BSP picks up vCPU 0's request; unrelated wake on vCPU 0 stays halted without advancing RIP.
    let taken = ch.take_submitted().unwrap();
    assert_eq!(taken.vcpu_id, 0);
    assert_eq!(ch.poll_vcpu_resume(0), PooledVfsResume::StillWaiting);

    // Sibling vCPU 2 arrives while vCPU 0 is in flight.
    assert_eq!(
        ch.submit(req(2, 0x3000, 0x6004)),
        PooledVfsSubmit::BusyYield
    );

    // BSP completes vCPU 0; vCPU 0 resumes once and wakes both waiters (vCPU 1 and vCPU 2).
    assert!(ch.complete(0, 0));
    assert!(!ch.needs_bsp_poll());
    assert_eq!(
        ch.poll_vcpu_resume(0),
        PooledVfsResume::Ready {
            ret: 0,
            next_rip: 0x4004,
            wake_waiters_mask: (1 << 1) | (1 << 2),
        }
    );

    // Channel is now idle; vCPU 1 re-executes VMMCALL at unchanged RIP and submits immediately.
    assert_eq!(
        ch.submit(req(1, 0x2000, 0x5004)),
        PooledVfsSubmit::SubmittedYield
    );
}

#[test]
fn wake_before_yield_latches_in_pool_scheduler_and_resumes_vcpu_once() {
    let mut sched = PoolScheduler::new(64);
    let ap0 = sched.add_worker(1).unwrap();
    let _ = sched.register_vm(0, 1).unwrap(); // storage-service slot 0
    let _ = sched.register_vm(1, 1).unwrap(); // app slot 1

    // Pick app slot 1 vCPU 0 (after slot 0 vCPU 0 runs and halts).
    assert!(matches!(
        sched.pick_next(ap0, 100),
        PickDecision::Run {
            key: VcpuKey {
                slot: 0,
                vcpu_id: 0
            },
            ..
        }
    ));
    let _ = sched.yield_vcpu(
        ap0,
        VcpuKey::new(0, 0),
        YieldOutcome::Halted { deadline_tsc: None },
    );

    assert!(matches!(
        sched.pick_next(ap0, 200),
        PickDecision::Run {
            key: VcpuKey {
                slot: 1,
                vcpu_id: 0
            },
            ..
        }
    ));

    let mut ch = PooledVfsChannel::new();
    assert_eq!(
        ch.submit(req(0, 0x1000, 0x4004)),
        PooledVfsSubmit::SubmittedYield
    );
    let taken = ch.take_submitted().unwrap();
    assert_eq!(taken.vcpu_id, 0);

    // BSP completes fast and wakes (slot=1, vcpu=0) BEFORE the AP returns YieldOutcome::Halted!
    assert!(ch.complete(0, 0));
    let _ = sched.wake_vcpu(1, 0);

    // Now AP finishes returning Halted; PoolScheduler's wake_pending latch immediately keeps it Runnable!
    let _ = sched.yield_vcpu(
        ap0,
        VcpuKey::new(1, 0),
        YieldOutcome::Halted { deadline_tsc: None },
    );
    assert!(matches!(
        sched.pick_next(ap0, 300),
        PickDecision::Run {
            key: VcpuKey {
                slot: 1,
                vcpu_id: 0
            },
            ..
        }
    ));
    assert_eq!(
        ch.poll_vcpu_resume(0),
        PooledVfsResume::Ready {
            ret: 0,
            next_rip: 0x4004,
            wake_waiters_mask: 0,
        }
    );
    // Second check is NotOwner so RIP can never be advanced twice.
    assert_eq!(ch.poll_vcpu_resume(0), PooledVfsResume::NotOwner);
}

#[test]
fn freeze_while_waiting_drains_and_applies_reply_or_declines_on_abort() {
    let mut ch = PooledVfsChannel::new();
    assert_eq!(
        ch.submit(req(0, 0x1000, 0x4004)),
        PooledVfsSubmit::SubmittedYield
    );
    assert_eq!(
        ch.submit(req(1, 0x2000, 0x5004)),
        PooledVfsSubmit::BusyYield
    );

    // Freeze arrives while vCPU 0 is still submitted -> NeedDrain.
    assert_eq!(ch.finish_for_freeze(false), FreezeVfsAction::NeedDrain);
    let _ = ch.take_submitted().unwrap();
    assert_eq!(ch.finish_for_freeze(false), FreezeVfsAction::NeedDrain);

    // BSP drains storage-service reply during freeze -> ApplyReply applies once and exposes waiter mask.
    assert!(ch.complete(0, 0));
    assert_eq!(
        ch.finish_for_freeze(false),
        FreezeVfsAction::ApplyReply {
            vcpu_id: 0,
            next_rip: 0x4004,
            ret: 0,
            wake_waiters_mask: 1 << 1,
        }
    );
    assert_eq!(
        ch.finish_for_freeze(false),
        FreezeVfsAction::ReadyToSnapshot
    );

    // If channel was aborted during wait, snapshot is cleanly declined.
    let mut aborted = PooledVfsChannel::new();
    assert_eq!(
        aborted.submit(req(0, 0x1000, 0x4004)),
        PooledVfsSubmit::SubmittedYield
    );
    assert_eq!(
        aborted.submit(req(2, 0x2000, 0x5004)),
        PooledVfsSubmit::BusyYield
    );
    assert_eq!(aborted.abort(), (1 << 0) | (1 << 2));
    assert_eq!(
        aborted.finish_for_freeze(false),
        FreezeVfsAction::DeclineSnapshot
    );
    assert_eq!(aborted.poll_vcpu_resume(0), PooledVfsResume::Aborted);
}

#[test]
fn a_close_during_the_freeze_declines_the_snapshot_and_keeps_the_reply() {
    let mut ch = PooledVfsChannel::new();
    // The VM can also stop while no request waits.
    assert_eq!(ch.finish_for_freeze(true), FreezeVfsAction::DeclineSnapshot);

    assert_eq!(
        ch.submit(req(0, 0x1000, 0x4004)),
        PooledVfsSubmit::SubmittedYield
    );
    assert_eq!(
        ch.submit(req(1, 0x2000, 0x5004)),
        PooledVfsSubmit::BusyYield
    );
    let _ = ch.take_submitted().unwrap();
    assert_eq!(ch.finish_for_freeze(false), FreezeVfsAction::NeedDrain);
    // The reply comes in the same turn of the desktop core as the close.
    assert!(ch.complete(0, 7));
    assert_eq!(ch.finish_for_freeze(true), FreezeVfsAction::DeclineSnapshot);
    // The vCPU gets its reply once after the freeze and wakes the waiting one.
    let ready = PooledVfsResume::Ready {
        ret: 7,
        next_rip: 0x4004,
        wake_waiters_mask: 1 << 1,
    };
    assert_eq!(ch.poll_vcpu_resume(0), ready);
    assert_eq!(ch.poll_vcpu_resume(0), PooledVfsResume::NotOwner);
    assert_eq!(
        ch.finish_for_freeze(false),
        FreezeVfsAction::ReadyToSnapshot
    );
}

#[test]
fn cancel_and_slot_reuse_starts_clean() {
    let mut ch = PooledVfsChannel::new();
    assert_eq!(
        ch.submit(req(0, 0x1000, 0x4004)),
        PooledVfsSubmit::SubmittedYield
    );
    assert_eq!(
        ch.submit(req(1, 0x2000, 0x5004)),
        PooledVfsSubmit::BusyYield
    );
    assert_eq!(ch.abort(), (1 << 0) | (1 << 1));
    assert_eq!(ch.submit(req(0, 0x1000, 0x4004)), PooledVfsSubmit::Aborted);

    // Reused slot creates a fresh channel with zero stale waiter or state residue.
    let mut reused = PooledVfsChannel::new();
    assert_eq!(
        reused.finish_for_freeze(false),
        FreezeVfsAction::ReadyToSnapshot
    );
    assert_eq!(
        reused.submit(req(0, 0x3000, 0x7004)),
        PooledVfsSubmit::SubmittedYield
    );
    let _ = reused.take_submitted().unwrap();
    assert!(reused.complete(0, 0));
    assert_eq!(
        reused.poll_vcpu_resume(0),
        PooledVfsResume::Ready {
            ret: 0,
            next_rip: 0x7004,
            wake_waiters_mask: 0,
        }
    );
}

#[test]
fn drain_workers_prefers_lower_idle_worker_over_higher_busy_workers() {
    let mut sched = PoolScheduler::new(16);
    let w0 = sched.add_worker(1).unwrap();
    let w1 = sched.add_worker(2).unwrap();
    let w2 = sched.add_worker(3).unwrap();
    assert_eq!((w0, w1, w2), (0, 1, 2));

    // Register a 2-vCPU VM and run both vCPUs on the HIGHER-index workers (w1, w2), leaving ONLY
    // the lowest-index worker (w0) idle. A naive reverse scan would pick busy w2.
    let _ = sched.register_vm(0, 2).unwrap();
    let _ = sched.deliver_sipi(0, 1);
    assert!(matches!(sched.pick_next(w2, 100), PickDecision::Run { .. }));
    assert!(matches!(sched.pick_next(w1, 100), PickDecision::Run { .. }));

    // Draining 1 worker must pick the sole idle worker w0 instead of busy w2 or w1.
    assert_eq!(sched.request_drain_workers(1), vec![(w0, 1)]);
    assert_eq!(sched.active_worker_count(), 2);
    assert_eq!(sched.total_worker_count(), 3);
    assert_eq!(sched.total_worker_count() - sched.active_worker_count(), 1);

    // A second reclamation requesting 1 more worker sees 1 already draining (delta = 0 if target=1,
    // or picks the next busy worker w2 if 1 additional worker is actually needed).
    assert_eq!(sched.request_drain_workers(1), vec![(w2, 3)]);
    assert_eq!(sched.active_worker_count(), 1);
    assert_eq!(sched.total_worker_count(), 3);
}

#[test]
fn pending_dedicated_demand_prevents_pooled_tick_from_stealing_reclaimed_ap_and_restores_on_cancel()
{
    let mut sched = PoolScheduler::new(16);
    let w0 = sched.add_worker(1).unwrap();
    let w1 = sched.add_worker(2).unwrap();
    let w2 = sched.add_worker(3).unwrap();
    let _ = sched.register_vm(0, 3).unwrap();
    let _ = sched.deliver_sipi(0, 1);
    let _ = sched.deliver_sipi(0, 2);
    assert!(matches!(sched.pick_next(w0, 10), PickDecision::Run { .. }));
    assert!(matches!(sched.pick_next(w1, 10), PickDecision::Run { .. }));
    assert!(matches!(sched.pick_next(w2, 10), PickDecision::Run { .. }));

    // Dedicated launch requests 1 AP while all 3 workers are busy (avail = 0).
    sched.reserve_dedicated_demand(1);
    assert_eq!(sched.additional_drain_for_dedicated(0), 1);
    let drained = sched.request_drain_workers(1);
    assert_eq!(drained.len(), 1);
    let drained_idx = drained[0].0;

    // A second overlapping check for the same demand sees 1 already draining -> 0 extra drains.
    assert_eq!(sched.additional_drain_for_dedicated(0), 0);

    // Drained worker exits and an interleaved pooled tick reaps it (avail = 1, demand = 3, active = 2).
    sched.remove_worker(drained_idx);
    assert_eq!(sched.active_worker_count(), 2);
    assert_eq!(
        sched.pool_grow_count(3, 1),
        0,
        "interleaved pooled tick must not steal reserved AP"
    );

    // If the dedicated launch is cancelled while awaiting, releasing its demand restores pool growth.
    sched.release_dedicated_demand(1);
    assert_eq!(sched.pending_dedicated_demand(), 0);
    assert_eq!(
        sched.pool_grow_count(3, 1),
        1,
        "cancelled reclamation must restore AP to pool"
    );
}

fn eject_reply(status: i16, names: &str) -> Result<VfsMessage, i16> {
    Ok(VfsMessage {
        status,
        arg0: 0,
        arg1: 0,
        aux0: 0,
        aux1: 0,
        payload: names.into(),
    })
}

#[test]
fn an_eject_reports_the_volumes_that_did_not_save() {
    assert_eq!(
        eject_result(eject_reply(STATUS_OK, ""), true, true),
        Eject::Ended(Ok(()))
    );
    let error = |answer| match eject_result(answer, false, true) {
        Eject::Ended(Err(text)) => text,
        other => panic!("{other:?}"),
    };
    let named = error(eject_reply(STATUS_EIO, "vol0, ntfs1"));
    assert_eq!(named, "Not every change is saved on: vol0, ntfs1");
    assert_eq!(
        error(eject_reply(STATUS_EIO, "")),
        "A volume did not save every change."
    );
    assert!(error(Err(STATUS_EIO)).contains("did not confirm"));
    // The text reaches the screen and a JSON answer.
    let wild = error(eject_reply(STATUS_EIO, &"\"\n\u{202e}x".repeat(500)));
    assert!(wild.len() < 200 && !wild.contains(['"', '\n', '\u{202e}']));
}

#[test]
fn an_eject_that_waits_behind_a_slow_write_never_reaches_the_service() {
    let mailbox = MockMailbox::new(1);
    let mut broker = StorageRpcBroker::new();
    let request = || VfsMessage {
        status: 0,
        arg0: 0,
        arg1: 0,
        aux0: 0,
        aux1: 0,
        payload: Vec::new(),
    };
    broker.enqueue(1, OP_WRITE, request(), 1_000).unwrap();
    assert!(broker.advance(0, &mailbox));
    let eject = broker
        .enqueue(1, OP_SYNC_UNMOUNT, request(), 1_100)
        .unwrap();
    broker.advance(1_101, &mailbox);
    let reply = broker
        .take_completed(eject)
        .expect("the time of the eject is over");
    assert_eq!(mailbox.0.borrow().submitted_ops, [(1, OP_WRITE)]);
    // The person must not wait for an end that never comes.
    let Eject::Pending(text) = eject_result(reply.clone(), true, false) else {
        panic!()
    };
    assert!(text.contains("No disk is ejected"));
    assert_eq!(
        eject_result(reply, true, true),
        Eject::Pending(EJECT_STILL_SAVES)
    );
}

#[test]
fn a_question_waits_for_the_slow_change_before_it() {
    let mailbox = MockMailbox::new(1);
    let mut broker = StorageRpcBroker::new();
    let ops = || mailbox.0.borrow().submitted_ops.clone();
    let change = broker.enqueue(1, OP_WRITE, msg(b"x"), 100).unwrap();
    let question = broker.enqueue(1, OP_HOME_MARK, msg(b"?"), 100).unwrap();
    broker.advance(0, &mailbox);
    broker.advance(50, &mailbox);
    assert_eq!(ops(), [(1, OP_WRITE)]);
    assert!(mailbox.deliver_reply(OP_WRITE, b""));
    broker.advance(51, &mailbox);
    assert_eq!(ops(), [(1, OP_WRITE), (1, OP_HOME_MARK)]);
    assert!(
        broker
            .take_completed(change)
            .is_some_and(|reply| reply.is_ok())
    );
    assert!(broker.take_completed(question).is_none());
}

#[test]
fn an_unclaimed_request_runs_and_leaves_no_reply() {
    let mailbox = MockMailbox::new(1);
    let mut broker = StorageRpcBroker::new();
    let send = |broker: &mut StorageRpcBroker, generation, deadline| {
        broker
            .enqueue(generation, OP_WRITE, msg(b"x"), deadline)
            .unwrap()
    };
    let ahead = send(&mut broker, 1, 100);
    let queued = send(&mut broker, 1, 100);
    let late = send(&mut broker, 1, 5);
    let old = send(&mut broker, 9, 100);
    for ticket in [queued, late, old] {
        broker.leave(ticket);
    }
    // Both requests reach the service in their order. The late one does not.
    assert!(broker.advance(0, &mailbox) && mailbox.deliver_reply(OP_WRITE, b""));
    assert!(broker.advance(10, &mailbox));
    assert_eq!(mailbox.0.borrow().submitted_ops, [(1, OP_WRITE); 2]);
    assert!(mailbox.deliver_reply(OP_WRITE, b""));
    // The mailbox refuses the last one, because its service is gone.
    assert!(!broker.advance(10, &mailbox));
    assert!(broker.take_completed(ahead).is_some());
    assert_eq!((broker.completed_len(), broker.has_pending()), (0, false));

    // The service stops while one waits and one runs. One caller leaves after the end.
    let running = send(&mut broker, 1, 100);
    let waiting = send(&mut broker, 1, 100);
    assert!(broker.advance(20, &mailbox));
    broker.leave(running);
    broker.leave(waiting);
    broker.abort_generation(1);
    mailbox.abort_generation(1);
    assert!(!broker.advance(21, &mailbox));
    let ended = send(&mut broker, 1, 100);
    assert!(!broker.advance(22, &mailbox));
    assert_eq!(broker.completed_len(), 1);
    broker.leave(ended);
    assert_eq!((broker.completed_len(), broker.has_pending()), (0, false));
}

#[test]
fn a_ticket_names_its_broker() {
    let request = VfsMessage {
        status: STATUS_OK,
        arg0: 0,
        arg1: 0,
        aux0: 0,
        aux1: 0,
        payload: Vec::new(),
    };
    let mut tickets = Vec::new();
    for number in 0..5 {
        let mut broker = StorageRpcBroker::numbered(number);
        for _ in 0..3 {
            let ticket = broker.enqueue(1, OP_READ, request.clone(), 10).unwrap();
            assert_eq!(ticket.broker(), number);
            assert!(!tickets.contains(&ticket));
            tickets.push(ticket);
        }
    }
}

#[test]
fn guest_processor_answers_its_own_request() {
    let mut ch = PooledVfsChannel::new();
    assert_eq!(
        ch.submit_direct(req(0, 0x1000, 0x4004)),
        PooledVfsSubmit::SubmittedYield
    );
    // The desktop core has nothing to do.
    assert!(!ch.needs_bsp_poll());
    assert!(ch.take_submitted().is_none());
    // A second thread of the guest waits, so the order of the requests stays.
    assert_eq!(
        ch.submit_direct(req(1, 0x2000, 0x5004)),
        PooledVfsSubmit::BusyYield
    );
    assert_eq!(
        ch.submit(req(2, 0x3000, 0x6004)),
        PooledVfsSubmit::BusyYield
    );

    assert_eq!(ch.finish_direct(), Some(0b110));
    assert_eq!(ch.finish_direct(), None);
    assert_eq!(ch.poll_vcpu_resume(0), PooledVfsResume::NotOwner);
    assert_eq!(
        ch.submit_direct(req(1, 0x2000, 0x5004)),
        PooledVfsSubmit::SubmittedYield
    );
}

#[test]
fn request_for_a_disk_during_its_unmount_waits_in_the_channel() {
    let mut ch = PooledVfsChannel::new();
    let first = req(0, 0x1000, 0x4004);
    assert_eq!(ch.submit(first), PooledVfsSubmit::SubmittedYield);
    for _ in 0..3 {
        assert_eq!(ch.take_submitted(), Some(first));
        ch.put_back(first);
        assert!(ch.needs_bsp_poll());
        assert_eq!(ch.finish_for_freeze(false), FreezeVfsAction::NeedDrain);
    }
    assert_eq!(ch.take_submitted(), Some(first));
    assert!(ch.complete(0, 0));

    // The end of the guest also ends the wait.
    let mut ch = PooledVfsChannel::new();
    assert_eq!(ch.submit(first), PooledVfsSubmit::SubmittedYield);
    assert_eq!(ch.take_submitted(), Some(first));
    ch.abort();
    ch.put_back(first);
    assert_eq!(ch.take_submitted(), None);
}

#[test]
fn request_reaches_the_desktop_core_one_time() {
    // Without a request in the service the desktop core starts from the hypercall.
    let mut ch = PooledVfsChannel::new();
    let first = req(0, 0x1000, 0x4004);
    assert_eq!(ch.submit_direct(first), PooledVfsSubmit::SubmittedYield);
    assert!(ch.give_back());
    assert!(!ch.give_back());
    assert!(!ch.hand_over());
    assert_eq!(ch.finish_direct(), None);
    assert_eq!(ch.take_submitted(), Some(first));
    assert_eq!(ch.take_submitted(), None);
    assert!(ch.complete(0, 0));

    // With a request in the service the desktop core only waits for the answer.
    let mut ch = PooledVfsChannel::new();
    assert_eq!(ch.submit_direct(first), PooledVfsSubmit::SubmittedYield);
    assert!(ch.hand_over());
    assert!(!ch.hand_over());
    assert!(!ch.give_back());
    assert_eq!(ch.take_submitted(), None);
    assert!(ch.needs_bsp_poll());
    assert_eq!(ch.poll_vcpu_resume(0), PooledVfsResume::StillWaiting);
    assert!(ch.complete(0, 7));
    assert!(!ch.complete(0, 7));
    assert_eq!(
        ch.poll_vcpu_resume(0),
        PooledVfsResume::Ready {
            ret: 7,
            next_rip: 0x4004,
            wake_waiters_mask: 0
        }
    );
}

#[test]
fn close_and_freeze_wait_for_the_guest_processor() {
    let mut ch = PooledVfsChannel::new();
    assert_eq!(
        ch.submit_direct(req(0, 0x1000, 0x4004)),
        PooledVfsSubmit::SubmittedYield
    );
    assert_eq!(ch.finish_for_freeze(false), FreezeVfsAction::NeedDrain);
    assert!(ch.hand_over());
    assert_eq!(ch.finish_for_freeze(false), FreezeVfsAction::NeedDrain);
    assert!(ch.complete(0, 5));
    assert_eq!(
        ch.finish_for_freeze(false),
        FreezeVfsAction::ApplyReply {
            vcpu_id: 0,
            next_rip: 0x4004,
            ret: 5,
            wake_waiters_mask: 0
        }
    );

    // The guest ends while its processor waits. No way leads back to the desktop core.
    let mut ch = PooledVfsChannel::new();
    assert_eq!(
        ch.submit_direct(req(0, 0x1000, 0x4004)),
        PooledVfsSubmit::SubmittedYield
    );
    assert_eq!(
        ch.submit_direct(req(1, 0x2000, 0x5004)),
        PooledVfsSubmit::BusyYield
    );
    assert_eq!(ch.abort(), 0b11);
    assert_eq!(ch.finish_direct(), None);
    assert!(!ch.give_back() && !ch.hand_over());
    assert_eq!(
        ch.submit_direct(req(0, 0x1000, 0x4004)),
        PooledVfsSubmit::Aborted
    );
}

#[test]
fn a_left_request_keeps_no_answer() {
    let broker = &mut StorageRpcBroker::new();
    let mailbox = MockMailbox::new(1);
    // The guest ends while the service works on its request.
    let ticket = broker.enqueue(1, OP_WRITE, msg(b"direct"), 1_000).unwrap();
    assert!(broker.advance(0, &mailbox));
    broker.cancel(ticket);
    mailbox.deliver_reply(OP_WRITE, b"late");
    assert!(!broker.advance(10, &mailbox));
    assert_eq!(broker.completed_len(), 0);
    // The service ends while a processor waits. The next start of the service has its own requests.
    let ticket = broker.enqueue(1, OP_WRITE, msg(b"direct"), 1_000).unwrap();
    assert!(broker.advance(20, &mailbox));
    mailbox.abort_generation(1);
    broker.abort_generation(1);
    broker.advance(30, &mailbox);
    assert_eq!(broker.take_completed(ticket), Some(Err(STATUS_EIO)));
    mailbox.restart(2);
    let ticket = broker.enqueue(2, OP_STAT, msg(b"new"), 1_000).unwrap();
    assert!(broker.advance(40, &mailbox));
    mailbox.deliver_reply(OP_STAT, b"answer");
    broker.advance(50, &mailbox);
    assert_eq!(
        broker.take_completed(ticket).unwrap().unwrap().payload,
        b"answer"
    );
    assert_eq!(broker.completed_len(), 0);
}

#[test]
fn guest_processor_waits_for_a_short_time() {
    let mut wait = DirectWait::new(100);
    assert_eq!(
        wait.end(100 + DIRECT_WAIT_NS - 1, false, false, false),
        None
    );
    assert_eq!(
        wait.end(100 + DIRECT_WAIT_NS, false, false, false),
        Some(DirectEnd::Late)
    );
    assert_eq!(wait.end(101, true, false, false), Some(DirectEnd::Stopped));

    // The storage service waits for a core for a moment. A free core takes it.
    let mut wait = DirectWait::new(0);
    assert_eq!(wait.end(10, false, true, false), None);
    assert_eq!(wait.end(DIRECT_CORE_NS, false, false, false), None);
    assert_eq!(wait.end(DIRECT_CORE_NS + 10, false, true, false), None);
    assert_eq!(wait.end(2 * DIRECT_CORE_NS + 9, false, true, false), None);
    // No core is free, so the service needs this one.
    assert_eq!(
        wait.end(2 * DIRECT_CORE_NS + 10, false, true, false),
        Some(DirectEnd::CoreNeeded)
    );

    // The desktop core does the disk work of the service, so it gets a request that needs the disk.
    let mut wait = DirectWait::new(0);
    assert_eq!(wait.end(10, false, false, true), None);
    assert_eq!(wait.end(DIRECT_CORE_NS, false, false, false), None);
    assert_eq!(wait.end(DIRECT_CORE_NS + 10, false, false, true), None);
    assert_eq!(
        wait.end(2 * DIRECT_CORE_NS + 10, false, false, true),
        Some(DirectEnd::Disk)
    );
}
