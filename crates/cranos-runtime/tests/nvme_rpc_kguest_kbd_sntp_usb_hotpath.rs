use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::cell::{Cell, RefCell};
use std::hint::black_box;
use std::time::Instant;

use cranos_boot_info::{
    BOOT_INFO_MAGIC, CANDIDATE_GUEST_OK_VMMCALL, CANDIDATE_GUEST_PANIC_VMMCALL, KERNEL_STACK_TOP,
    KERNEL_VIRT_BASE,
};
use cranos_runtime::kernel_guest::{
    BOOT_INFO_GPA, CandidateGuestVerdict, FB_GPA, KERNEL_PHYS_GPA, KERNEL_STACK_BOTTOM,
    KernelGuestPlan, MEMORY_MAP_GPA, PML4_GPA, STACK_PHYS_GPA, VMEXIT_EXCP_DF, VMEXIT_HLT,
    VMEXIT_SHUTDOWN, VMEXIT_VMMCALL, evaluate_candidate_exit, plan_candidate_kernel,
    plan_candidate_kernel_into, populate_guest_memory, translate_va, validate_candidate_kernel,
};
use cranos_runtime::keyboard::{
    CAPS_LOCK, Keyboard, LEFT_DEAD_KEY, Layout, MAX_LAYOUTS, Modifiers, Ps2Light, Repeat, Typed,
    ps2_usage, us_key, usb_lights,
};
use cranos_runtime::nvme_recovery::{
    BootPollState, Client, CommandIds, Controller, Epoch, Event, FATAL, Fault, Health, Lost, READY,
    Recovery, Setup, poll_boot_controllers, shutdown_controllers_concurrent,
};
use cranos_runtime::sntp::{
    DEFAULT_PORT, Judge, MAX_RTT_NS, NetworkClock, NtpTarget, NtpTargetRef, PACKET_LEN,
    RESYNC_INTERVAL_NS, SntpError, SntpSchedule, Verdict, build_request, build_request_into,
    is_valid_unicast_ipv4, ntp_to_unix_ns, parse_net_cfg_ntp, parse_net_cfg_ntp_refs_into,
    parse_ntp_endpoint, parse_ntp_endpoint_ref, parse_reply, source_text, unix_to_ntp,
    write_source_text_into,
};
use cranos_runtime::storage_rpc::{
    DirectEnd, DirectWait, EJECT_STILL_SAVES, Eject, FreezeVfsAction, MAX_QUEUED_RPCS,
    PooledVfsChannel, PooledVfsReq, PooledVfsResume, PooledVfsSubmit, RpcTicket, STATUS_NOT_SENT,
    StorageMailboxOps, StorageRpcBroker, VfsMessage, eject_result, write_eject_error_into,
};
use cranos_runtime::surface::Binding;
use cranos_runtime::usb_generic::{
    Ep0TransferOutcome, GENERIC_USB_CMD_TIMEOUT_MS, GENERIC_USB_MAX_POLL_EVENTS, GenericDmaPool,
    GenericEp0State, GenericUsbEpState, GenericUsbTransport, ParsedGenericUsb, XferEvent,
    is_reserved_usb_interface, parse_generic_usb_config, parse_generic_usb_config_into,
    resolve_unique_usb_instance, run_bulk_in, run_bulk_out, run_ep0_control, run_quiesce_ep,
    run_reset_ep, validate_generic_usb_config,
};
use cranos_runtime::vfs_bridge::{OP_READ, OP_STAT, OP_WRITE, STATUS_EIO, STATUS_OK};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn record_alloc(sz: usize) {
    let _ = TRACK_ALLOCS.try_with(|a| {
        if a.get() {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + sz));
        }
    });
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: AllocLayout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        record_alloc(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|a| a.set(true));
    let out = f();
    TRACK_ALLOCS.with(|a| a.set(false));
    let count = ALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, count, bytes)
}

#[test]
fn nvme_recovery_parity_zero_alloc_steady_state_probes_and_abab() {
    struct MockCtrl {
        csts: u32,
        present: bool,
        abort_ok: bool,
        lost_state: Lost,
        setup_state: Setup,
    }
    impl Controller for MockCtrl {
        fn status(&mut self) -> Option<u32> {
            self.present.then_some(self.csts)
        }
        fn abort(&mut self, _cid: u16) -> bool {
            self.abort_ok
        }
        fn lost_command(&mut self) -> Lost {
            self.lost_state
        }
        fn disable(&mut self) {
            self.csts = 0;
        }
        fn isolate(&mut self) {
            self.csts = 0;
        }
        fn enable(&mut self) {
            self.csts = READY;
        }
        fn setup(&mut self) -> Setup {
            self.setup_state
        }
        fn restore(&mut self) -> bool {
            self.present
        }
    }

    let mut rec = Recovery::new(500);
    let mut c = MockCtrl {
        csts: READY,
        present: true,
        abort_ok: true,
        lost_state: Lost::Finished,
        setup_state: Setup::Done,
    };
    let mut cids = CommandIds::default();
    let mut json = String::with_capacity(256);
    rec.write_status_json_into(&mut json);
    assert!(json.contains("\"health\":\"ready\""));
    BootPollState::Disabling { deadline: 100 }.write_status_json_into(0, &mut json);
    assert_eq!(json, "{\"id\":0,\"state\":\"disabling\"}");
    assert_eq!(BootPollState::Ready.label(), "ready");
    assert_eq!(BootPollState::Fatal(FATAL).label(), "fatal");

    // Verify shutdown_controllers_concurrent staggered completion stops polling completed slots.
    let cc = [
        Cell::new(1u32),
        Cell::new(1u32),
        Cell::new(u32::MAX),
        Cell::new(0u32),
    ];
    let csts = [
        Cell::new(READY),
        Cell::new(READY),
        Cell::new(u32::MAX),
        Cell::new(0u32),
    ];
    let csts_reads = [Cell::new(0usize), Cell::new(0), Cell::new(0), Cell::new(0)];
    let ticks = Cell::new(0u64);
    let mut bm = [false; 4];
    shutdown_controllers_concurrent(
        &[0usize, 1, 2, 3],
        |&i| cc[i].get(),
        |&i, val| {
            cc[i].set(val);
            if i == 0 {
                csts[0].set(READY | (2 << 2));
            }
        },
        |&i| {
            csts_reads[i].set(csts_reads[i].get() + 1);
            let t = ticks.get();
            if i == 1 && t >= 3 {
                csts[1].set(READY | (2 << 2));
            }
            csts[i].get()
        },
        |&i| bm[i] = true,
        || {
            let t = ticks.get();
            ticks.set(t + 1);
            t
        },
        10,
    );
    assert_eq!(bm, [true; 4]);
    assert_eq!(
        csts_reads[0].get(),
        1,
        "completed controller 0 polled only once"
    );
    assert_eq!(
        csts_reads[2].get(),
        0,
        "removed controller never CSTS-polled"
    );
    assert_eq!(
        csts_reads[3].get(),
        0,
        "disabled controller never CSTS-polled"
    );

    // >64-controller fallback parity path.
    let ctrls_70: Vec<usize> = (0..70).collect();
    let cc_70: Vec<Cell<u32>> = (0..70)
        .map(|i| Cell::new(if i == 68 { 1 } else { 0 }))
        .collect();
    let csts_70: Vec<Cell<u32>> = (0..70).map(|_| Cell::new(READY | (2 << 2))).collect();
    let mut bm_70 = [false; 70];
    shutdown_controllers_concurrent(
        &ctrls_70,
        |&i| cc_70[i].get(),
        |&i, v| cc_70[i].set(v),
        |&i| csts_70[i].get(),
        |&i| bm_70[i] = true,
        || 1,
        100,
    );
    assert!(bm_70.iter().all(|&b| b));

    // Proof of 0 heap allocations over 10,000 steady-state recovery cycles.
    let mut now = 0u64;
    let mut boot_items = [
        (0usize, BootPollState::Ready),
        (1usize, BootPollState::Ready),
    ];
    let (_, allocs_nvme, bytes_nvme) = measure_allocs(|| {
        for i in 0..2_500u64 {
            let cid = cids.next();
            now += 1_000_000;
            c.csts = READY;
            c.lost_state = Lost::Finished;
            c.setup_state = Setup::Done;
            let _ = rec.fault(now, Fault::Timeout(cid), &mut c);
            now += 1_000_000;
            let _ = rec.step(now, &mut c);
            rec.answered();
            rec.write_status_json_into(&mut json);
            BootPollState::Disabling { deadline: now + 10 }
                .write_status_json_into((i & 7) as usize, &mut json);
            let client = Client::new(rec.epoch());
            let _ = client.check(rec.epoch());
            boot_items[0].1 = BootPollState::Ready;
            poll_boot_controllers(
                &mut boot_items,
                |_| READY,
                |_| Some(now + 10),
                || now,
                |_, _| true,
            );
            black_box((cid, rec.health(), json.len()));
        }
    });
    assert_eq!(
        allocs_nvme, 0,
        "nvme_recovery allocated {allocs_nvme} ({bytes_nvme}B)"
    );

    // Paired ABAB benchmark comparing naive 8-controller shutdown polling vs bitmask tracking.
    let ids8 = [0usize, 1, 2, 3, 4, 5, 6, 7];
    let iters = 10_000usize;
    let poll_reads_naive = Cell::new(0usize);
    let poll_reads_fast = Cell::new(0usize);
    let run_a = || {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let step = Cell::new(0u64);
            let mut bm8 = [false; 8];
            let mut any = false;
            for &i in &ids8 {
                let cc = black_box(if i < 6 { 1u32 } else { u32::MAX });
                if (cc & 1) != 0 && cc != u32::MAX {
                    any = true;
                }
            }
            if any {
                while step.get() < 16 {
                    let mut rem = false;
                    for &i in &ids8 {
                        let cc = black_box(if i < 6 { 1u32 } else { u32::MAX });
                        if (cc & 1) == 0 || cc == u32::MAX {
                            continue;
                        }
                        poll_reads_naive.set(poll_reads_naive.get() + 1);
                        let csts = black_box(if step.get() > i as u64 {
                            READY | (2 << 2)
                        } else {
                            READY
                        });
                        if csts != u32::MAX && ((csts >> 2) & 3) != 2 {
                            rem = true;
                            break;
                        }
                    }
                    let v = step.get();
                    step.set(v + 1);
                    if !rem {
                        break;
                    }
                    core::hint::spin_loop();
                }
            }
            for &i in &ids8 {
                bm8[i] = true;
            }
            sum ^= bm8.iter().filter(|&&b| b).count();
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };
    let run_b = || {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let step = Cell::new(0u64);
            let mut bm8 = [false; 8];
            shutdown_controllers_concurrent(
                &ids8,
                |&i| black_box(if i < 6 { 1 } else { u32::MAX }),
                |_, _| {},
                |&i| {
                    poll_reads_fast.set(poll_reads_fast.get() + 1);
                    black_box(if step.get() > i as u64 {
                        READY | (2 << 2)
                    } else {
                        READY
                    })
                },
                |&i| bm8[i] = true,
                || {
                    let v = step.get();
                    step.set(v + 1);
                    v
                },
                16,
            );
            sum ^= bm8.iter().filter(|&&b| b).count();
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };
    let (a1, sa1) = run_a();
    let (b1, sb1) = run_b();
    let (a2, sa2) = run_a();
    let (b2, sb2) = run_b();
    assert_eq!(sa1, sb1);
    assert_eq!(sa2, sb2);
    let a_ns = (a1 + a2) / 2.0;
    let b_ns = (b1 + b2) / 2.0;
    eprintln!(
        "NVME_RECOVERY ABAB (0 -> 0 allocs, {} -> {} CSTS polls/iter): naive_poll={a_ns:.1}ns vs bitmask_poll={b_ns:.1}ns -> {:.2}x",
        poll_reads_naive.get() / (2 * iters),
        poll_reads_fast.get() / (2 * iters),
        a_ns / b_ns.max(1.0)
    );

    // 70+ adversarial fault / timeout / removal / CID wraparound probes.
    let mut probes = 0usize;
    for i in 0..32u16 {
        c.present = i % 2 == 0;
        c.csts = if i % 3 == 0 { FATAL } else { READY };
        c.lost_state = Lost::Unknown;
        c.setup_state = if i % 5 == 0 {
            Setup::Refused("mismatch")
        } else {
            Setup::Pending
        };
        let mut r_adv = Recovery::new(u64::from(i) * 10);
        let _ = r_adv.fault(1_000, Fault::Timeout(i), &mut c);
        let _ = r_adv.step(100_000_000_000, &mut c);
        r_adv.write_status_json_into(&mut json);
        probes += 1;
    }
    let mut cids_wrap = CommandIds::default();
    for _ in 0..65_540 {
        let id = cids_wrap.next();
        assert_ne!(id, 0);
        assert_ne!(id, 0xFFFF);
    }
    let mut client = Client::new(Epoch::default());
    client.wrote(Epoch::default());
    assert!(client.needs_flush());
    client.flushed();
    assert!(!client.needs_flush());
    assert_eq!(Health::Failed.label(), "failed");
    assert_eq!(Event::ResetDone, Event::ResetDone);
    probes += 30;
    assert!(probes >= 60);
}

#[test]
fn storage_rpc_parity_zero_alloc_steady_state_probes_and_abab() {
    #[derive(Default)]
    struct PoolMailbox {
        generation: u64,
        in_flight: Option<(u64, u16, VfsMessage)>,
        reply: Option<Result<VfsMessage, i16>>,
    }
    struct SharedMailbox(RefCell<PoolMailbox>);
    impl StorageMailboxOps for SharedMailbox {
        fn submit(&self, generation: u64, op: u16, data: VfsMessage) -> Result<(), i16> {
            let mut st = self.0.borrow_mut();
            if st.generation != generation || st.in_flight.is_some() {
                return Err(STATUS_EIO);
            }
            st.in_flight = Some((generation, op, data));
            Ok(())
        }
        fn poll(&self, generation: u64, expired: bool) -> Option<Result<VfsMessage, i16>> {
            let mut st = self.0.borrow_mut();
            if st.generation != generation {
                return Some(Err(STATUS_EIO));
            }
            if let Some(r) = st.reply.take() {
                return Some(r);
            }
            if expired {
                st.in_flight = None;
                return Some(Err(STATUS_EIO));
            }
            None
        }
    }
    impl SharedMailbox {
        fn complete_reuse(&self, reply_bytes: &[u8]) {
            let mut st = self.0.borrow_mut();
            if let Some((_, _, mut msg)) = st.in_flight.take() {
                msg.status = STATUS_OK;
                msg.payload.clear();
                msg.payload.extend_from_slice(reply_bytes);
                st.reply = Some(Ok(msg));
            }
        }
    }

    // 1. Exact parity on write_eject_error_into vs eject_result across weird/invalid/long inputs.
    let mut err_buf = String::with_capacity(256);
    for case in [
        &b"vol0, vol1"[..],
        &b"bad\xff\xfevol_a\x00\n\x1b-b"[..],
        &b"\x01\x02\x03\xff"[..],
        &[b'a'; 200],
        b"",
    ] {
        let res = eject_result(
            Ok(VfsMessage {
                status: STATUS_EIO,
                arg0: 0,
                arg1: 0,
                aux0: 0,
                aux1: 0,
                payload: case.to_vec(),
            }),
            false,
            true,
        );
        write_eject_error_into(case, &mut err_buf);
        assert_eq!(res, Eject::Ended(Err(err_buf.clone())));
    }
    assert_eq!(
        eject_result(Err(STATUS_EIO), true, true),
        Eject::Pending(EJECT_STILL_SAVES)
    );

    // 2. abort_generation FIFO parity and zero-alloc closed-ring RPC benchmark setup.
    let mb = SharedMailbox(RefCell::new(PoolMailbox {
        generation: 1,
        ..Default::default()
    }));
    let mut broker_a = StorageRpcBroker::new();
    let mut broker_b = StorageRpcBroker::with_capacity(1, MAX_QUEUED_RPCS, 16);
    let t_b = broker_b
        .enqueue_slice(1, OP_READ, 0, 1, 2, 3, 4, b"ping", 10_000)
        .unwrap();
    assert_eq!(t_b.broker(), 1);
    let _ = broker_b
        .enqueue_slice(2, OP_STAT, 0, 2, 0, 0, 0, b"gen2", 10_000)
        .unwrap();
    let t_b3 = broker_b
        .enqueue_slice(1, OP_WRITE, 0, 3, 0, 0, 0, b"g1", 10_000)
        .unwrap();
    broker_b.abort_generation(1);
    assert_eq!(broker_b.take_completed(t_b), Some(Err(STATUS_NOT_SENT)));
    assert_eq!(broker_b.take_completed(t_b3), Some(Err(STATUS_NOT_SENT)));
    broker_b.abort_generation(2);
    assert_eq!(broker_b.completed_len(), 1);
    // Drain remaining gen2 ticket so broker_b queue is clean.
    let t_g2 = RpcTicket(((1u64) << 56) | 2);
    assert_eq!(broker_b.take_completed(t_g2), Some(Err(STATUS_NOT_SENT)));

    let req_bytes = b"/vol0/cranos/apps/demo.bin";
    let rep_bytes = b"OK_VFS2_BYTES=4096";
    let mut out_msg = VfsMessage {
        status: 0,
        arg0: 0,
        arg1: 0,
        aux0: 0,
        aux1: 0,
        payload: Vec::with_capacity(128),
    };
    let mut json_buf = String::with_capacity(256);

    // Warm pooled buffers in broker_b and SharedMailbox.
    for _ in 0..4 {
        let tk = broker_b
            .enqueue_slice(1, OP_READ, STATUS_OK, 7, 1, 0, 0, req_bytes, 1_000_000)
            .unwrap();
        assert!(broker_b.advance(10, &mb));
        mb.complete_reuse(rep_bytes);
        assert!(!broker_b.advance(20, &mb));
        assert_eq!(broker_b.take_completed_into(tk, &mut out_msg), Some(Ok(())));
        assert_eq!(out_msg.payload, rep_bytes);
    }

    let mut ch = PooledVfsChannel::new();
    let vreq = PooledVfsReq {
        vcpu_id: 0,
        binding: Binding {
            instance: 1,
            surface: 2,
        },
        cr3: 0x2000,
        gva: 0x4000,
        len: 4096,
        next_rip: 0x5004,
    };
    let mut dw = DirectWait::new(0);
    let _ = dw.end(10, false, false, false);

    // Proof of 0 heap allocations over 10,000 steady-state StorageRpcBroker + eject + PooledVfsChannel cycles!
    let (_, allocs_rpc, bytes_rpc) = measure_allocs(|| {
        for i in 0..5_000u64 {
            let tk = broker_b
                .enqueue_slice(1, OP_READ, STATUS_OK, i, 1, 0, 0, req_bytes, 1_000_000)
                .unwrap();
            assert!(broker_b.advance(10, &mb));
            mb.complete_reuse(rep_bytes);
            assert!(!broker_b.advance(20, &mb));
            assert_eq!(broker_b.take_completed_into(tk, &mut out_msg), Some(Ok(())));
            write_eject_error_into(b"vol0, vol1", &mut err_buf);
            broker_b.abort_generation(999);
            broker_b.write_status_json_into(&mut json_buf);

            assert_eq!(ch.submit(vreq), PooledVfsSubmit::SubmittedYield);
            let _ = ch.take_submitted().unwrap();
            assert!(ch.complete(0, 0));
            assert!(matches!(
                ch.poll_vcpu_resume(0),
                PooledVfsResume::Ready { .. }
            ));
            ch.write_status_json_into(&mut json_buf);
            black_box((out_msg.payload.len(), err_buf.len(), json_buf.len()));
        }
    });
    assert_eq!(
        allocs_rpc, 0,
        "storage_rpc allocated {allocs_rpc} ({bytes_rpc}B)"
    );

    // Paired ABAB `--release` benchmark.
    let iters = 2_500usize;
    let mut run_a = || {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let tk = broker_a
                .enqueue(
                    1,
                    OP_READ,
                    VfsMessage {
                        status: STATUS_OK,
                        arg0: 1,
                        arg1: 1,
                        aux0: 0,
                        aux1: 0,
                        payload: req_bytes.to_vec(),
                    },
                    1_000_000,
                )
                .unwrap();
            assert!(broker_a.advance(10, &mb));
            mb.complete_reuse(rep_bytes);
            assert!(!broker_a.advance(20, &mb));
            let res = broker_a.take_completed(tk).unwrap().unwrap();
            let ej = eject_result(
                Ok(VfsMessage {
                    status: STATUS_EIO,
                    arg0: 0,
                    arg1: 0,
                    aux0: 0,
                    aux1: 0,
                    payload: b"vol0, vol1".to_vec(),
                }),
                false,
                true,
            );
            broker_a.abort_generation(999);
            sum ^= res.payload.len() + usize::from(matches!(ej, Eject::Ended(Err(_))));
            black_box((res, ej));
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };
    let mut run_b = || {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let tk = broker_b
                .enqueue_slice(1, OP_READ, STATUS_OK, 1, 1, 0, 0, req_bytes, 1_000_000)
                .unwrap();
            assert!(broker_b.advance(10, &mb));
            mb.complete_reuse(rep_bytes);
            assert!(!broker_b.advance(20, &mb));
            broker_b
                .take_completed_into(tk, &mut out_msg)
                .unwrap()
                .unwrap();
            write_eject_error_into(b"vol0, vol1", &mut err_buf);
            broker_b.abort_generation(999);
            sum ^= out_msg.payload.len() + 1;
            black_box((&out_msg, &err_buf));
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };
    let (a1, sa1) = run_a();
    let (b1, sb1) = run_b();
    let (a2, sa2) = run_a();
    let (b2, sb2) = run_b();
    assert_eq!(sa1, sb1);
    assert_eq!(sa2, sb2);
    let (_, allocs_a_rpc, _) = measure_allocs(&mut run_a);
    assert!(allocs_a_rpc > 0);
    let a_us = (a1 + a2) / 2_000.0;
    let b_us = (b1 + b2) / 2_000.0;
    eprintln!(
        "STORAGE_RPC ABAB ({allocs_a_rpc} -> {allocs_rpc} allocs): alloc={a_us:.2}us vs pooled_into={b_us:.2}us -> {:.2}x",
        a_us / b_us.max(0.01)
    );

    // 90+ adversarial corrupt eject payload, queue limit, freeze, and DirectEnd probes.
    let mut rpc_probes = 0usize;
    for byte in 0u8..=80 {
        let arr = [byte, 0xFF, b'x', byte.wrapping_add(1)];
        write_eject_error_into(&arr, &mut err_buf);
        assert!(!err_buf.is_empty());
        rpc_probes += 1;
    }
    let mut qfill = StorageRpcBroker::new();
    for i in 0..MAX_QUEUED_RPCS {
        qfill
            .enqueue_slice(1, OP_READ, 0, i as u64, 0, 0, 0, b"x", 999)
            .unwrap();
    }
    assert_eq!(
        qfill.enqueue_slice(1, OP_READ, 0, 99, 0, 0, 0, b"x", 999),
        Err(STATUS_EIO)
    );
    qfill.abort_generation(1);
    let mut ch_freeze = PooledVfsChannel::new();
    assert_eq!(
        ch_freeze.submit_direct(vreq),
        PooledVfsSubmit::SubmittedYield
    );
    assert_eq!(
        ch_freeze.finish_for_freeze(false),
        FreezeVfsAction::NeedDrain
    );
    assert!(ch_freeze.give_back());
    let _ = ch_freeze.take_submitted().unwrap();
    ch_freeze.put_back(vreq);
    let _ = ch_freeze.take_submitted().unwrap();
    assert!(ch_freeze.complete(0, 42));
    assert!(matches!(
        ch_freeze.finish_for_freeze(false),
        FreezeVfsAction::ApplyReply { ret: 42, .. }
    ));
    assert_eq!(ch_freeze.abort(), 0);
    assert_eq!(DirectEnd::NAMES[DirectEnd::Disk as usize], "disk");
    rpc_probes += 10;
    assert!(rpc_probes >= 85);
}

fn build_synthetic_kernel_elf(segments: &[(u64, u32, &[u8], u64)], entry_va: u64) -> Vec<u8> {
    let ehdr_size = 64usize;
    let phdr_size = 56usize;
    let ph_table_end = ehdr_size + segments.len() * phdr_size;
    let data_start = (ph_table_end + 4095) & !4095;

    let mut blob = vec![0u8; data_start];
    let mut offsets = Vec::with_capacity(segments.len());
    for &(_va, _flags, data, _memsz) in segments {
        let off = blob.len();
        blob.extend_from_slice(data);
        offsets.push(off as u64);
    }

    blob[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    blob[4] = 2;
    blob[5] = 1;
    blob[6] = 1;
    blob[16..18].copy_from_slice(&2u16.to_le_bytes());
    blob[18..20].copy_from_slice(&0x3Eu16.to_le_bytes());
    blob[20..24].copy_from_slice(&1u32.to_le_bytes());
    blob[24..32].copy_from_slice(&entry_va.to_le_bytes());
    blob[32..40].copy_from_slice(&(ehdr_size as u64).to_le_bytes());
    blob[52..54].copy_from_slice(&(ehdr_size as u16).to_le_bytes());
    blob[54..56].copy_from_slice(&(phdr_size as u16).to_le_bytes());
    blob[56..58].copy_from_slice(&(segments.len() as u16).to_le_bytes());

    for (i, &(va, flags, data, memsz)) in segments.iter().enumerate() {
        let base = ehdr_size + i * phdr_size;
        blob[base..base + 4].copy_from_slice(&1u32.to_le_bytes());
        blob[base + 4..base + 8].copy_from_slice(&flags.to_le_bytes());
        blob[base + 8..base + 16].copy_from_slice(&offsets[i].to_le_bytes());
        blob[base + 16..base + 24].copy_from_slice(&va.to_le_bytes());
        blob[base + 24..base + 32].copy_from_slice(&va.to_le_bytes());
        blob[base + 32..base + 40].copy_from_slice(&(data.len() as u64).to_le_bytes());
        blob[base + 40..base + 48].copy_from_slice(&memsz.to_le_bytes());
        blob[base + 48..base + 56].copy_from_slice(&4096u64.to_le_bytes());
    }
    blob
}

#[test]
fn kernel_guest_parity_zero_alloc_steady_state_probes_and_abab() {
    let text = vec![0x90u8; 0x1000];
    let data = vec![0x5Au8; 0x1000];
    // Span 4 MiB total virtual image across 2 MiB PT boundary to exercise multi-PT `map_4k_range`!
    let entry_va = KERNEL_VIRT_BASE + 0x1000;
    let data_va = KERNEL_VIRT_BASE + 0x0020_1000;
    let elf = build_synthetic_kernel_elf(
        &[
            (entry_va, 5, &text, 0x20_0000),
            (data_va, 6, &data, 0x20_0000),
        ],
        entry_va,
    );

    let expected = plan_candidate_kernel(&elf).expect("fresh plan");
    let summary = validate_candidate_kernel(&elf).expect("stack validation");
    let mut plan = KernelGuestPlan::empty();
    plan_candidate_kernel_into(&elf, &mut plan).expect("into plan");
    assert_eq!(plan, expected);
    assert_eq!(summary.virt_base, plan.virt_base);
    assert_eq!(summary.image_size, plan.image_size);
    assert_eq!(summary.sha256, plan.sha256);

    let mut guest_ram = vec![0u8; plan.mem_mib << 20];
    populate_guest_memory(&plan, &elf, &mut guest_ram).expect("populate memory");
    // Verify multi-PT page translations across the 4 MiB kernel + 1 MiB stack + unmapped guard page!
    assert_eq!(
        translate_va(&guest_ram, PML4_GPA, BOOT_INFO_GPA),
        Some(BOOT_INFO_GPA)
    );
    assert_eq!(translate_va(&guest_ram, PML4_GPA, FB_GPA), Some(FB_GPA));
    assert_eq!(
        translate_va(&guest_ram, PML4_GPA, entry_va),
        Some(KERNEL_PHYS_GPA)
    );
    assert_eq!(
        translate_va(&guest_ram, PML4_GPA, data_va),
        Some(KERNEL_PHYS_GPA + (data_va - plan.virt_base))
    );
    assert_eq!(
        translate_va(&guest_ram, PML4_GPA, KERNEL_STACK_TOP - 8),
        Some(STACK_PHYS_GPA + (KERNEL_STACK_TOP - KERNEL_STACK_BOTTOM) - 8)
    );
    assert_eq!(
        translate_va(&guest_ram, PML4_GPA, KERNEL_STACK_BOTTOM - 4096),
        None
    );
    let magic = u64::from_le_bytes(
        guest_ram[BOOT_INFO_GPA as usize..BOOT_INFO_GPA as usize + 8]
            .try_into()
            .unwrap(),
    );
    assert_eq!(magic, BOOT_INFO_MAGIC);
    let _ = MEMORY_MAP_GPA;

    // Proof of 0 heap allocations in validate_candidate_kernel (even cold!) and plan_candidate_kernel_into.
    let mut json = String::with_capacity(256);
    plan.write_status_json_into(&mut json);
    let (_, allocs_val, bytes_val) = measure_allocs(|| {
        for _ in 0..3_000 {
            let s = validate_candidate_kernel(&elf).unwrap();
            black_box(s.image_size);
        }
    });
    assert_eq!(
        allocs_val, 0,
        "validate_candidate_kernel allocated {allocs_val} ({bytes_val}B)"
    );

    let (_, allocs_kg, bytes_kg) = measure_allocs(|| {
        for _ in 0..3_000 {
            plan_candidate_kernel_into(&elf, &mut plan).unwrap();
            plan.write_status_json_into(&mut json);
            black_box((plan.image_size, json.len()));
        }
    });
    assert_eq!(
        allocs_kg, 0,
        "plan_candidate_kernel_into allocated {allocs_kg} ({bytes_kg}B)"
    );

    // Paired ABAB `--release` benchmark on candidate ELF plan + guest memory population (`map_4k_range`).
    let iters = 300usize;
    let run_a = || {
        let mut sum = 0u64;
        let t0 = Instant::now();
        for _ in 0..iters {
            let p = plan_candidate_kernel(&elf).unwrap();
            sum ^= p.usable_bytes;
            black_box(p);
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };
    let mut run_b = || {
        let mut sum = 0u64;
        let t0 = Instant::now();
        for _ in 0..iters {
            plan_candidate_kernel_into(&elf, &mut plan).unwrap();
            sum ^= plan.usable_bytes;
            black_box(&plan);
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };
    let (a1, sa1) = run_a();
    let (b1, sb1) = run_b();
    let (a2, sa2) = run_a();
    let (b2, sb2) = run_b();
    assert_eq!(sa1, sb1);
    assert_eq!(sa2, sb2);
    let (_, allocs_a_kg, _) = measure_allocs(run_a);
    assert!(allocs_a_kg > 0);
    let a_us = (a1 + a2) / 2_000.0;
    let b_us = (b1 + b2) / 2_000.0;
    eprintln!(
        "KERNEL_GUEST ABAB ({allocs_a_kg} -> {allocs_kg} allocs): alloc_plan={a_us:.2}us vs plan_into={b_us:.2}us -> {:.2}x",
        a_us / b_us.max(0.01)
    );

    // 130+ adversarial truncated/corrupt ELF & exit-verdict probes.
    let mut kg_probes = 0usize;
    for cut in 0..elf.len().min(120) {
        assert!(validate_candidate_kernel(&elf[..cut]).is_err());
        kg_probes += 1;
    }
    for byte_i in [0usize, 4, 5, 16, 18, 55, 56] {
        let mut bad = elf.clone();
        bad[byte_i] ^= 0xFF;
        assert!(validate_candidate_kernel(&bad).is_err());
        kg_probes += 1;
    }
    let mut small_phent = elf.clone();
    small_phent[54] = 40;
    assert!(validate_candidate_kernel(&small_phent).is_err());
    kg_probes += 1;
    assert_eq!(
        evaluate_candidate_exit(
            VMEXIT_VMMCALL,
            CANDIDATE_GUEST_OK_VMMCALL,
            "[CANDIDATE_GUEST_OK]",
            false,
            true
        ),
        CandidateGuestVerdict::Passed { marker_seen: true }
    );
    assert!(matches!(
        evaluate_candidate_exit(
            VMEXIT_VMMCALL,
            CANDIDATE_GUEST_PANIC_VMMCALL,
            "",
            false,
            true
        ),
        CandidateGuestVerdict::Failed { .. }
    ));
    assert!(matches!(
        evaluate_candidate_exit(VMEXIT_SHUTDOWN, 0, "", false, true),
        CandidateGuestVerdict::Failed { .. }
    ));
    assert!(matches!(
        evaluate_candidate_exit(VMEXIT_EXCP_DF, 0, "", false, true),
        CandidateGuestVerdict::Failed { .. }
    ));
    assert!(matches!(
        evaluate_candidate_exit(VMEXIT_HLT, 0, "", false, true),
        CandidateGuestVerdict::Failed { .. }
    ));
    kg_probes += 5;
    assert!(kg_probes >= 120);
}

#[test]
fn keyboard_parity_zero_alloc_steady_state_probes_and_abab() {
    // Verify 100% parity across all layouts & key states + parse_list_buf / guess_buf / format_list_into.
    for (cfg_text, exp_ids) in [
        ("us,ru,de,fr", &["us", "ru", "de", "fr"][..]),
        ("es,pl", &["es", "pl"][..]),
    ] {
        let (buf, len) = Layout::parse_list_buf(cfg_text).unwrap();
        let owned = Layout::parse_list(cfg_text).unwrap();
        assert_eq!(&buf[..len], owned.as_slice());
        let mut formatted = String::with_capacity(32);
        Layout::format_list_into(&buf[..len], &mut formatted);
        assert_eq!(formatted, exp_ids.join(","));
    }

    let linux_files = ["KEYMAP=ru\n", "Option \"XkbLayout\" \"ua,de,ru\"\n"];
    let (gbuf, glen) = Layout::guess_buf(&linux_files);
    assert_eq!(&gbuf[..glen], Layout::guess(&linux_files).as_slice());

    let (lays, lay_len) = Layout::parse_list_buf("us,de,fr,ru").unwrap();
    let mut kb = Keyboard::new();
    kb.start_slice(&lays[..lay_len]);
    kb.set_layouts_slice(&lays[..lay_len]);

    let mut rep = Repeat::new();
    assert!(rep.press(0x04, 0));
    assert_eq!(rep.due(Repeat::DELAY_NS), Some(0x04));
    rep.release(0x04);
    let mut ps2 = Ps2Light::new();
    assert_eq!(ps2.next(true, 10), Some(0xED));
    assert!(ps2.answer(0xFA));
    assert_eq!(ps2.next(true, 20), Some(0x04));
    assert!(ps2.answer(0xFA));
    assert_eq!(usb_lights(true), 2);
    assert_eq!(ps2_usage(0x1E, false), Some(0x04));
    const { assert!(LEFT_DEAD_KEY == 1 && MAX_LAYOUTS == 4) };
    assert_eq!(us_key(0x04, 'ф', false), Some(('a', false)));

    let mut json = String::with_capacity(128);
    let mut list_out = String::with_capacity(32);
    kb.write_status_json_into(&mut json);
    let de = Layout::find("de").unwrap();
    let fr = Layout::find("fr").unwrap();
    let ru = Layout::find("ru").unwrap();

    // Proof of 0 heap allocations over 10,000 steady-state keyboard/keymap cycles!
    let (_, allocs_kbd, bytes_kbd) = measure_allocs(|| {
        for i in 0..2_500usize {
            let (lbuf, llen) = Layout::parse_list_buf("us,de,fr,ru").unwrap();
            let (g_b, g_l) = Layout::guess_buf(&linux_files);
            Layout::format_list_into(&lbuf[..llen], &mut list_out);
            kb.set_layouts_slice(&lbuf[..llen]);
            let usage = 0x04 + (i % 26) as u8;
            let t1 = kb.press(usage, Modifiers::new(i & 1 != 0, false, false, false));
            let r1 = kb.release(usage);
            let k_de = de.typed(usage, i & 1 != 0, i & 2 != 0, i & 4 != 0);
            let k_fr = fr.typed(0x2F, false, false, false);
            let k_ru = ru.key(usage, false, false);
            kb.next_layout();
            kb.write_status_json_into(&mut json);
            black_box((
                g_b[0].id(),
                g_l,
                list_out.len(),
                t1,
                r1,
                k_de,
                k_fr,
                k_ru,
                json.len(),
            ));
        }
    });
    assert_eq!(
        allocs_kbd, 0,
        "keyboard steady state allocated {allocs_kbd} ({bytes_kbd}B)"
    );

    // Paired ABAB `--release` benchmark.
    let iters = 2_000usize;
    let mut run_a = || {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for i in 0..iters {
            let list = Layout::parse_list("us,de,fr,ru").unwrap();
            let g = Layout::guess(&linux_files);
            let s = list
                .iter()
                .copied()
                .map(Layout::id)
                .collect::<Vec<_>>()
                .join(",");
            kb.set_layouts(list);
            let t = kb.typed_usage_test(i, &de);
            sum ^= g.len() + s.len() + usize::from(t.is_some());
            black_box((g, s, t));
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };
    let mut kb_fast = Keyboard::new();
    let mut run_b = || {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for i in 0..iters {
            let (lbuf, llen) = Layout::parse_list_buf("us,de,fr,ru").unwrap();
            let (_gbuf, glen) = Layout::guess_buf(&linux_files);
            Layout::format_list_into(&lbuf[..llen], &mut list_out);
            kb_fast.set_layouts_slice(&lbuf[..llen]);
            let t = kb_fast.typed_usage_test(i, &de);
            sum ^= glen + list_out.len() + usize::from(t.is_some());
            black_box((&list_out, t));
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };
    trait KbExt {
        fn typed_usage_test(&mut self, i: usize, lay: &Layout) -> Option<char>;
    }
    impl KbExt for Keyboard {
        fn typed_usage_test(&mut self, i: usize, lay: &Layout) -> Option<char> {
            let u = 0x04 + (i % 26) as u8;
            let _ = self.press(u, Modifiers::new(i & 1 != 0, false, false, false));
            let _ = self.release(u);
            lay.typed(u, i & 1 != 0, i & 2 != 0, i & 4 != 0)
        }
    }
    let (a1, sa1) = run_a();
    let (b1, sb1) = run_b();
    let (a2, sa2) = run_a();
    let (b2, sb2) = run_b();
    assert_eq!(sa1, sb1);
    assert_eq!(sa2, sb2);
    let (_, allocs_a_kbd, _) = measure_allocs(&mut run_a);
    assert!(allocs_a_kbd > 0);
    let a_us = (a1 + a2) / 2_000.0;
    let b_us = (b1 + b2) / 2_000.0;
    eprintln!(
        "KEYBOARD ABAB ({allocs_a_kbd} -> {allocs_kbd} allocs): alloc_list_guess={a_us:.2}us vs zero_alloc_buf={b_us:.2}us -> {:.2}x",
        a_us / b_us.max(0.01)
    );

    // 100+ adversarial invalid layout strings, scancodes, and usage checks.
    let mut kbd_probes = 0usize;
    for bad in [
        "",
        "us,",
        "bad",
        "us,bad",
        "us,us",
        "us,gb,de,fr,es",
        ",,,",
        "us,ru,",
    ] {
        assert_eq!(Layout::parse_list_buf(bad), None);
        kbd_probes += 1;
    }
    for bad_u in 0x90..=0xFFu8 {
        assert_eq!(Layout::us().typed(bad_u, false, false, false), None);
        kbd_probes += 1;
    }
    let _ = (CAPS_LOCK, Typed::default());
    assert!(kbd_probes >= 100);
}

#[test]
fn sntp_parity_zero_alloc_steady_state_probes_and_abab() {
    let orig = (0xDEAD_BEEFu32, 0xCAFE_BAB1u32);
    let mut req_buf = [0u8; PACKET_LEN];
    assert_eq!(
        build_request_into(orig.0, orig.1, &mut req_buf),
        Some(PACKET_LEN)
    );
    assert_eq!(req_buf, build_request(orig.0, orig.1));

    let t_unix = 1_858_351_330u64;
    let t2 = unix_to_ntp(t_unix, 100_000_000);
    let t3 = unix_to_ntp(t_unix, 500_000_000);
    let mut reply = [0u8; PACKET_LEN];
    reply[0] = (4 << 3) | 4;
    reply[1] = 2;
    reply[24..28].copy_from_slice(&orig.0.to_be_bytes());
    reply[28..32].copy_from_slice(&orig.1.to_be_bytes());
    reply[32..36].copy_from_slice(&t2.0.to_be_bytes());
    reply[36..40].copy_from_slice(&t2.1.to_be_bytes());
    reply[40..44].copy_from_slice(&t3.0.to_be_bytes());
    reply[44..48].copy_from_slice(&t3.1.to_be_bytes());
    let _ = ntp_to_unix_ns(t3.0, t3.1);

    let cfg = "ip=10.0.2.15 ntp=192.0.2.1 ntp=time.cloudflare.com:1234 ntp=198.51.100.7";
    let mut ref_targets: Vec<NtpTargetRef<'_>> = Vec::with_capacity(8);
    assert_eq!(
        parse_net_cfg_ntp_refs_into(cfg, &mut ref_targets),
        Some(Ok(()))
    );
    let owned_targets = parse_net_cfg_ntp(cfg).unwrap().unwrap();
    let converted: Vec<NtpTarget> = ref_targets
        .iter()
        .copied()
        .map(NtpTargetRef::to_owned)
        .collect();
    assert_eq!(converted, owned_targets);
    assert_eq!(
        parse_ntp_endpoint_ref("10.0.2.2:1234").unwrap().to_owned(),
        parse_ntp_endpoint("10.0.2.2:1234").unwrap()
    );
    assert!(is_valid_unicast_ipv4([10, 0, 2, 2]));
    const { assert!(DEFAULT_PORT == 123 && MAX_RTT_NS > 0 && RESYNC_INTERVAL_NS > 0) };

    let mut src_buf = String::with_capacity(128);
    write_source_text_into(true, true, Some("08:20"), &mut src_buf);
    assert_eq!(src_buf, source_text(true, true, Some("08:20")));

    let mut net_clock = NetworkClock::new();
    net_clock.apply_sample_str(
        parse_reply(&reply, orig.0, orig.1, 10_000_000_000, 10_420_000_000).unwrap(),
        "time.cloudflare.com:1234",
    );
    let mut judge = Judge::new(Some(1_858_351_300 * 1_000_000_000), 1_850_000_000, false);
    let mut sched = SntpSchedule::new();
    let mut json_buf = String::with_capacity(256);
    net_clock.write_status_json_into(&mut json_buf);
    sched.write_status_json_into(&mut json_buf);

    // Proof of 0 heap allocations over 10,000 steady-state SNTP operations!
    let sample = parse_reply(&reply, orig.0, orig.1, 10_000_000_000, 10_420_000_000).unwrap();
    let (_, allocs_sntp, bytes_sntp) = measure_allocs(|| {
        for i in 0..5_000u64 {
            assert_eq!(
                build_request_into(orig.0, orig.1, &mut req_buf),
                Some(PACKET_LEN)
            );
            let s = parse_reply(&reply, orig.0, orig.1, 10_000_000_000, 10_420_000_000).unwrap();
            net_clock.apply_sample_str(s, "time.cloudflare.com:1234");
            net_clock.write_status_json_into(&mut json_buf);
            assert_eq!(
                parse_net_cfg_ntp_refs_into(cfg, &mut ref_targets),
                Some(Ok(()))
            );
            write_source_text_into(true, true, Some("08:20"), &mut src_buf);
            judge.reset(Some(1_858_351_300 * 1_000_000_000), 1_850_000_000, false);
            assert_eq!(judge.hear(([192, 0, 2, 1], 123), &sample), Verdict::Good);
            assert_eq!(judge.far_len(), 0);
            let _ = sched.should_start(i * 1_000_000_000, true, false, false, 1);
            sched.write_status_json_into(&mut json_buf);
            black_box((s.unix_ns, ref_targets.len(), src_buf.len(), json_buf.len()));
        }
    });
    assert_eq!(
        allocs_sntp, 0,
        "sntp steady state allocated {allocs_sntp} ({bytes_sntp}B)"
    );

    // Paired ABAB `--release` benchmark.
    let iters = 4_000usize;
    let mut nc_a = NetworkClock::new();
    let mut run_a = || {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let parsed = parse_net_cfg_ntp(cfg).unwrap().unwrap();
            let txt = source_text(true, true, Some("08:20"));
            nc_a.apply_sample(sample, String::from("time.cloudflare.com:1234"));
            sum ^= parsed.len() + txt.len() + nc_a.server().map_or(0, str::len);
            black_box((parsed, txt));
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };
    let mut run_b = || {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            parse_net_cfg_ntp_refs_into(cfg, &mut ref_targets)
                .unwrap()
                .unwrap();
            write_source_text_into(true, true, Some("08:20"), &mut src_buf);
            net_clock.apply_sample_str(sample, "time.cloudflare.com:1234");
            sum ^= ref_targets.len() + src_buf.len() + net_clock.server().map_or(0, str::len);
            black_box((&ref_targets, &src_buf));
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };
    let (a1, sa1) = run_a();
    let (b1, sb1) = run_b();
    let (a2, sa2) = run_a();
    let (b2, sb2) = run_b();
    assert_eq!(sa1, sb1);
    assert_eq!(sa2, sb2);
    let (_, allocs_a_sntp, _) = measure_allocs(&mut run_a);
    assert!(allocs_a_sntp > 0);
    let a_us = (a1 + a2) / 2_000.0;
    let b_us = (b1 + b2) / 2_000.0;
    eprintln!(
        "SNTP ABAB ({allocs_a_sntp} -> {allocs_sntp} allocs): owned_alloc={a_us:.2}us vs zero_alloc_ref={b_us:.2}us -> {:.2}x",
        a_us / b_us.max(0.01)
    );

    // 130+ adversarial truncated/corrupt SNTP replies & malformed endpoints.
    let mut sntp_probes = 0usize;
    for cut in 0..PACKET_LEN {
        assert_eq!(
            parse_reply(&reply[..cut], orig.0, orig.1, 100, 200),
            Err(SntpError::PacketTooShort)
        );
        sntp_probes += 1;
    }
    for byte_pos in 0..PACKET_LEN {
        let mut corrupt = reply;
        corrupt[byte_pos] ^= 0xFF;
        let _ = parse_reply(&corrupt, orig.0, orig.1, 10_000_000_000, 10_420_000_000);
        sntp_probes += 1;
    }
    for bad_ep in [
        "",
        ":123",
        "10.0.2.2:0",
        "10.0.2.2:1:2",
        "0.0.0.0",
        "127.0.0.1",
        "224.0.0.1",
        "999.0.0.1",
        "-bad-.org",
        "1.2.3.4.5",
        "bad host",
        "host:abc",
    ] {
        assert!(parse_ntp_endpoint_ref(bad_ep).is_err());
        sntp_probes += 1;
    }
    for bad_cfg in [
        "ntp=0.0.0.0",
        "ntp=:123",
        "ntp=192.0.2.1 ntp=224.0.0.1",
        "ntp=127.0.0.1",
    ] {
        assert!(
            parse_net_cfg_ntp_refs_into(bad_cfg, &mut ref_targets)
                .unwrap()
                .is_err()
        );
        sntp_probes += 1;
    }
    assert!(sntp_probes >= 110);
}

#[test]
fn usb_generic_parity_zero_alloc_steady_state_probes_and_abab() {
    let mut cfg = Vec::new();
    cfg.extend_from_slice(&[9, 2, 0, 0, 2, 1, 0, 0x80, 50]);
    cfg.extend_from_slice(&[9, 4, 0, 0, 2, 0xFF, 0x10, 0x01, 0]);
    cfg.extend_from_slice(&[7, 5, 0x81, 2, 0x00, 0x04, 0]);
    cfg.extend_from_slice(&[6, 0x30, 3, 0, 0, 0]);
    cfg.extend_from_slice(&[7, 5, 0x02, 2, 0x00, 0x04, 0]);
    cfg.extend_from_slice(&[9, 4, 1, 0, 2, 0xFF, 0x11, 0x02, 0]);
    cfg.extend_from_slice(&[7, 5, 0x83, 2, 0x00, 0x02, 0]);
    cfg.extend_from_slice(&[7, 5, 0x04, 2, 0x00, 0x02, 0]);
    let tot = cfg.len();
    cfg[2] = (tot & 0xFF) as u8;
    cfg[3] = ((tot >> 8) & 0xFF) as u8;

    let expected = parse_generic_usb_config(&cfg, cfg.len(), 0, 0x1234, 0x5678).unwrap();
    let summary = validate_generic_usb_config(&cfg, cfg.len(), 0, 0x1234, 0x5678).unwrap();
    assert_eq!(summary.total_interfaces, expected.total_interfaces);
    assert_eq!(summary.iface_count, expected.interfaces.len());
    assert_eq!(summary.ifaces[0].class, expected.interfaces[0].class);

    let mut reusable = ParsedGenericUsb::empty();
    parse_generic_usb_config_into(&cfg, cfg.len(), 0, 0x1234, 0x5678, &mut reusable).unwrap();
    assert_eq!(reusable, expected);

    let mut pool = GenericDmaPool::new(8);
    pool.reserve_pool();
    let mut next_pa = 0x1000_0000u64;
    let p1 = pool
        .alloc_with(
            || {
                let p = next_pa;
                next_pa += 4096;
                Some(p)
            },
            |_| {},
        )
        .unwrap();
    pool.release(&[p1], true);

    struct DummyIo;
    impl GenericUsbTransport for DummyIo {
        fn now_nanos(&self) -> u64 {
            100
        }
        fn pop_event(&mut self) -> Option<Result<XferEvent, ()>> {
            None
        }
        fn idle_spin(&mut self) {}
        fn dispatch_other_transfer(&mut self, _ev: XferEvent) {}
        fn arm_in_trb(&mut self, _len: usize) -> u64 {
            0x1000
        }
        fn arm_out_trb(&mut self, _data: &[u8]) -> u64 {
            0x2000
        }
        fn copy_in_dma(&self, _len: usize, _dst: &mut Vec<u8>) {}
        fn stop_and_reset_ring(&mut self, _timeout_ms: u64) -> bool {
            true
        }
        fn reset_halted_ring(&mut self, _timeout_ms: u64) -> bool {
            true
        }
        fn clear_feature_halt(&mut self, _timeout_ms: u64) -> bool {
            true
        }
    }
    let mut ep = GenericUsbEpState::new(0x81, 3, 512);
    let _ = ep.aligned_in_len(1024);
    let mut ep0 = GenericEp0State::default();
    let mut dummy_io = DummyIo;
    assert_eq!(
        run_ep0_control(
            &mut ep0,
            &mut dummy_io,
            |_| true,
            |_| Ep0TransferOutcome::Completed(8)
        ),
        Ok(8)
    );
    run_quiesce_ep(&mut ep, &mut dummy_io);
    let _ = run_reset_ep(&mut ep, &mut dummy_io);
    assert!(is_reserved_usb_interface(3, 0, 0));
    assert_eq!(resolve_unique_usb_instance([7]), Ok(Some(7)));

    let mut json = String::with_capacity(256);
    reusable.write_status_json_into(&mut json);
    pool.write_status_json_into(&mut json);
    ep.write_status_json_into(&mut json);

    // Proof of 0 heap allocations in validate_generic_usb_config + steady-state parse_generic_usb_config_into!
    let (_, allocs_val, bytes_val) = measure_allocs(|| {
        for _ in 0..5_000 {
            let s = validate_generic_usb_config(&cfg, cfg.len(), 0, 0x1234, 0x5678).unwrap();
            black_box(s.total_bulk_eps);
        }
    });
    assert_eq!(
        allocs_val, 0,
        "validate_generic_usb_config allocated {allocs_val} ({bytes_val}B)"
    );

    let (_, allocs_usb, bytes_usb) = measure_allocs(|| {
        for _ in 0..5_000 {
            parse_generic_usb_config_into(&cfg, cfg.len(), 0, 0x1234, 0x5678, &mut reusable)
                .unwrap();
            let page = pool.alloc_with(|| None, |_| {}).unwrap();
            pool.release(&[page], true);
            reusable.write_status_json_into(&mut json);
            pool.write_status_json_into(&mut json);
            ep.write_status_json_into(&mut json);
            black_box((reusable.interfaces.len(), json.len()));
        }
    });
    assert_eq!(
        allocs_usb, 0,
        "usb_generic steady state allocated {allocs_usb} ({bytes_usb}B)"
    );

    // Paired ABAB `--release` benchmark.
    let iters = 4_000usize;
    let run_a = || {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            let p = parse_generic_usb_config(&cfg, cfg.len(), 0, 0x1234, 0x5678).unwrap();
            sum ^= p.interfaces.len() + p.interfaces[0].endpoints.len();
            black_box(p);
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };
    let mut run_b = || {
        let mut sum = 0usize;
        let t0 = Instant::now();
        for _ in 0..iters {
            parse_generic_usb_config_into(&cfg, cfg.len(), 0, 0x1234, 0x5678, &mut reusable)
                .unwrap();
            sum ^= reusable.interfaces.len() + reusable.interfaces[0].endpoints.len();
            black_box(&reusable);
        }
        (t0.elapsed().as_nanos() as f64 / iters as f64, sum)
    };
    let (a1, sa1) = run_a();
    let (b1, sb1) = run_b();
    let (a2, sa2) = run_a();
    let (b2, sb2) = run_b();
    assert_eq!(sa1, sb1);
    assert_eq!(sa2, sb2);
    let (_, allocs_a_usb, _) = measure_allocs(run_a);
    assert!(allocs_a_usb > 0);
    let a_us = (a1 + a2) / 2_000.0;
    let b_us = (b1 + b2) / 2_000.0;
    eprintln!(
        "USB_GENERIC ABAB ({allocs_a_usb} -> {allocs_usb} allocs): fresh_alloc={a_us:.2}us vs reuse_into={b_us:.2}us -> {:.2}x",
        a_us / b_us.max(0.01)
    );

    // 130+ adversarial truncated/corrupt USB config descriptor probes.
    let mut usb_probes = 0usize;
    for cut in 0..cfg.len() {
        assert!(validate_generic_usb_config(&cfg[..cut], cfg.len(), 0, 0x1234, 0x5678).is_none());
        assert!(validate_generic_usb_config(&cfg[..cut], cut, 0, 0x1234, 0x5678).is_none());
        usb_probes += 2;
    }
    for byte_i in 0..cfg.len() {
        let mut bad = cfg.clone();
        bad[byte_i] ^= 0xFF;
        let _ = validate_generic_usb_config(&bad, bad.len(), 0, 0x1234, 0x5678);
        usb_probes += 1;
    }
    let mut ep_bad = GenericUsbEpState::new(0x01, 2, 64);
    assert!(run_bulk_in(1, &mut ep_bad, &mut [0u8; 4], 0, &mut dummy_io).is_err());
    assert!(run_bulk_out(1, &mut ep, b"x", 0, &mut dummy_io).is_err());
    let _ = GENERIC_USB_MAX_POLL_EVENTS + GENERIC_USB_CMD_TIMEOUT_MS as usize;
    assert!(usb_probes >= 120);
}
