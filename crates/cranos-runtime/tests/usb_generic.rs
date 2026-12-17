use std::collections::VecDeque;

use cranos_runtime::driver_sdk::{
    DRIVER_ABI_VERSION, DeviceMatch, DriverCapability, DriverManifest, GrantTable,
};
use cranos_runtime::usb_generic::{
    Ep0TransferOutcome, GENERIC_USB_CMD_TIMEOUT_MS, GENERIC_USB_MAX_POLL_EVENTS, GenericDmaPool,
    GenericEp0State, GenericUsbEpState, GenericUsbTransport, XferEvent, parse_generic_usb_config,
    resolve_unique_usb_instance, run_bulk_in, run_bulk_out, run_ep0_control, run_quiesce_ep,
    run_reset_ep,
};
use cranos_runtime::worker::{EAGAIN, EIO};

fn make_config(b_num_interfaces: u8, body: &[u8]) -> Vec<u8> {
    let total = 9 + body.len();
    let mut cfg = vec![
        9,
        2,
        (total & 0xFF) as u8,
        ((total >> 8) & 0xFF) as u8,
        b_num_interfaces,
        1,
        0,
        0x80,
        50,
    ];
    cfg.extend_from_slice(body);
    cfg
}

fn iface_desc(num: u8, alt: u8, cls: u8, sub: u8, proto: u8, num_eps: u8) -> [u8; 9] {
    [9, 4, num, alt, num_eps, cls, sub, proto, 0]
}

fn bulk_ep_desc(addr: u8, mps: u16) -> [u8; 7] {
    [7, 5, addr, 2, (mps & 0xFF) as u8, (mps >> 8) as u8, 0]
}

#[test]
fn config_parser_reserves_adb_ncm_all_mass_storage_hid_and_hub_independently_of_slots() {
    // Valid FTDI-style vendor serial device passes.
    let mut valid_body = Vec::new();
    valid_body.extend_from_slice(&iface_desc(0, 0, 0xFF, 0xFF, 0xFF, 2));
    valid_body.extend_from_slice(&bulk_ep_desc(0x81, 64));
    valid_body.extend_from_slice(&bulk_ep_desc(0x02, 64));
    let valid_cfg = make_config(1, &valid_body);
    let parsed = parse_generic_usb_config(&valid_cfg, valid_cfg.len(), 0, 0x0403, 0x6001)
        .expect("valid vendor serial device should qualify");
    assert_eq!(parsed.total_interfaces, 1);
    assert_eq!(parsed.interfaces.len(), 1);
    assert_eq!(parsed.interfaces[0].endpoints.len(), 2);

    // Second ADB device (FF/42/01) MUST be rejected regardless of kernel ADB slot occupancy.
    let mut adb_body = Vec::new();
    adb_body.extend_from_slice(&iface_desc(0, 0, 0xFF, 0x42, 0x01, 2));
    adb_body.extend_from_slice(&bulk_ep_desc(0x81, 512));
    adb_body.extend_from_slice(&bulk_ep_desc(0x01, 512));
    let adb_cfg = make_config(1, &adb_body);
    assert!(parse_generic_usb_config(&adb_cfg, adb_cfg.len(), 0, 0x2833, 0x5018).is_none());

    // Non-BOT Mass Storage (class 8, UAS proto 0x62 or CBI proto 0x00) MUST be rejected.
    let mut uas_body = Vec::new();
    uas_body.extend_from_slice(&iface_desc(0, 0, 0x08, 0x06, 0x62, 2));
    uas_body.extend_from_slice(&bulk_ep_desc(0x81, 1024));
    uas_body.extend_from_slice(&bulk_ep_desc(0x02, 1024));
    let uas_cfg = make_config(1, &uas_body);
    assert!(parse_generic_usb_config(&uas_cfg, uas_cfg.len(), 0, 0x174C, 0x55AA).is_none());

    // Second CDC-NCM device (02/0D + 0A/00) MUST be rejected regardless of kernel NCM slot.
    let mut ncm_body = Vec::new();
    ncm_body.extend_from_slice(&iface_desc(0, 0, 0x02, 0x0D, 0x00, 0));
    ncm_body.extend_from_slice(&iface_desc(1, 0, 0x0A, 0x00, 0x01, 2));
    ncm_body.extend_from_slice(&bulk_ep_desc(0x81, 512));
    ncm_body.extend_from_slice(&bulk_ep_desc(0x02, 512));
    let ncm_cfg = make_config(2, &ncm_body);
    assert!(parse_generic_usb_config(&ncm_cfg, ncm_cfg.len(), 0, 0x2833, 0x5018).is_none());

    // Composite device containing an HID interface alongside a vendor Bulk interface is rejected.
    let mut hid_mix = Vec::new();
    hid_mix.extend_from_slice(&iface_desc(0, 0, 0x03, 0x00, 0x00, 0));
    hid_mix.extend_from_slice(&iface_desc(1, 0, 0xFF, 0x00, 0x00, 2));
    hid_mix.extend_from_slice(&bulk_ep_desc(0x81, 64));
    hid_mix.extend_from_slice(&bulk_ep_desc(0x02, 64));
    let hid_cfg = make_config(2, &hid_mix);
    assert!(parse_generic_usb_config(&hid_cfg, hid_cfg.len(), 0, 0x1234, 0x5678).is_none());

    // Hub device class or interface class 9 is rejected.
    assert!(parse_generic_usb_config(&valid_cfg, valid_cfg.len(), 9, 0x0403, 0x6001).is_none());
}

#[test]
fn config_parser_rejects_truncated_malformed_and_inconsistent_b_num_interfaces() {
    let mut body = Vec::new();
    body.extend_from_slice(&iface_desc(0, 0, 0xFF, 0xFF, 0xFF, 2));
    body.extend_from_slice(&bulk_ep_desc(0x81, 64));
    body.extend_from_slice(&bulk_ep_desc(0x02, 64));

    // Short read (returned bytes < wTotalLength) must reject.
    let full = make_config(1, &body);
    assert!(parse_generic_usb_config(&full[..full.len() - 2], full.len(), 0, 0x0403, 0x6001).is_none());

    // Declared bNumInterfaces=2 with only 1 parsed interface (partial prefix) must reject so a
    // multi-interface device can never masquerade as exclusive single-interface.
    let mismatch = make_config(2, &body);
    assert!(parse_generic_usb_config(&mismatch, mismatch.len(), 0, 0x0403, 0x6001).is_none());

    // Trailing malformed descriptor (length=0 or overrunning buffer) must reject.
    let mut bad_tail = body.clone();
    bad_tail.extend_from_slice(&[0, 0xFF]);
    let malformed = make_config(1, &bad_tail);
    assert!(parse_generic_usb_config(&malformed, malformed.len(), 0, 0x0403, 0x6001).is_none());

    let mut overrun_tail = body;
    overrun_tail.extend_from_slice(&[10, 0xFF, 1, 2]);
    let overrun = make_config(1, &overrun_tail);
    assert!(parse_generic_usb_config(&overrun, overrun.len(), 0, 0x0403, 0x6001).is_none());
}

#[test]
fn duplicate_usb_devices_reject_ambiguity_and_pin_live_instance_id() {
    assert_eq!(resolve_unique_usb_instance([]), Ok(None));
    assert_eq!(resolve_unique_usb_instance([7]), Ok(Some(7)));
    assert!(resolve_unique_usb_instance([7, 8]).is_err());

    let manifest = DriverManifest {
        name: String::from("ftdi"),
        abi_version: DRIVER_ABI_VERSION,
        revision: 1,
        rollback_revision: None,
        source_sha256: None,
        elf_sha256: [0x11; 32],
        device: DeviceMatch::UsbInterface {
            vendor_id: 0x0403,
            product_id: 0x6001,
            interface: 0,
        },
        capabilities: vec![DriverCapability::UsbInterface {
            vendor_id: 0x0403,
            product_id: 0x6001,
            interface: 0,
            allow_control: true,
            allow_bulk: true,
        }],
        dma_budget_bytes: 0,
        launch_mode: cranos_runtime::driver_sdk::DriverLaunchMode::OneShot,
    };

    // Ambiguous duplicate hardware must fail before creating a grant table.
    let err = GrantTable::from_manifest_with_usb_resolver(&manifest, false, |_, _, _| {
        resolve_unique_usb_instance([10, 11]).map_err(String::from)
    })
    .unwrap_err();
    assert!(err.contains("ambiguous"), "{err}");

    // Unique hardware pins exact instance_id=10 onto the grant and quiesce list.
    let mut table = GrantTable::from_manifest_with_usb_resolver(&manifest, false, |_, _, _| {
        resolve_unique_usb_instance([10]).map_err(String::from)
    })
    .unwrap();
    assert_eq!(table.pinned_usb_interfaces(), vec![(10, 0)]);
    let h = cranos_runtime::driver_sdk::GrantHandle::new(0, 1);
    assert_eq!(table.check_usb_bulk(h), Ok((Some(10), 0x0403, 0x6001, 0)));
}

#[test]
fn dma_pool_reuses_pages_only_after_confirmed_hardware_stop() {
    let mut pool = GenericDmaPool::new(8);
    let mut next_pa = 0x1000_0000u64;
    let mut fresh_allocs = 0usize;
    let mut zeroes = 0usize;

    let p1 = pool
        .alloc_with(
            || {
                fresh_allocs += 1;
                let p = next_pa;
                next_pa += 4096;
                Some(p)
            },
            |_| zeroes += 1,
        )
        .unwrap();
    let p2 = pool
        .alloc_with(
            || {
                fresh_allocs += 1;
                let p = next_pa;
                next_pa += 4096;
                Some(p)
            },
            |_| zeroes += 1,
        )
        .unwrap();
    assert_eq!(fresh_allocs, 2);

    // Confirmed hardware stop recycles pages back into the bounded pool.
    pool.release(&[p1, p2], true);
    assert_eq!(pool.free_len(), 2);
    assert_eq!(pool.quarantined_pages, 0);

    let r1 = pool
        .alloc_with(
            || {
                fresh_allocs += 1;
                Some(0xDEAD_0000)
            },
            |_| zeroes += 1,
        )
        .unwrap();
    assert_eq!(r1, p2);
    assert_eq!(fresh_allocs, 2);
    assert_eq!(zeroes, 1);

    // Unconfirmed hardware stop MUST quarantine pages and never reuse them.
    pool.release(&[r1], false);
    assert_eq!(pool.free_len(), 1);
    assert_eq!(pool.quarantined_pages, 1);

    // Total fresh allocations MUST stay capped at pool capacity across in-use & quarantined pages.
    let mut cap1 = GenericDmaPool::new(1);
    let mut cap1_fresh = 0usize;
    let only = cap1
        .alloc_with(
            || {
                cap1_fresh += 1;
                Some(0x2000_0000)
            },
            |_| {},
        )
        .expect("first page within capacity");
    assert_eq!(cap1.total_allocated(), 1);
    // While in use, a second allocation MUST fail closed rather than exceeding capacity.
    assert_eq!(
        cap1.alloc_with(
            || {
                cap1_fresh += 1;
                Some(0x2000_1000)
            },
            |_| {}
        ),
        None
    );
    assert_eq!(cap1_fresh, 1);
    // After permanent quarantine (hw_stopped=false), capacity remains exhausted.
    cap1.release(&[only], false);
    assert_eq!(cap1.quarantined_pages, 1);
    assert_eq!(
        cap1.alloc_with(
            || {
                cap1_fresh += 1;
                Some(0x2000_2000)
            },
            |_| {}
        ),
        None
    );
    assert_eq!(cap1_fresh, 1);
}

struct FakeUsbIo {
    now_ns: u64,
    step_ns_per_event: u64,
    events: VecDeque<Result<XferEvent, ()>>,
    next_trb: u64,
    dma_in_payload: Vec<u8>,
    sibling_ep: Option<GenericUsbEpState>,
    sibling_dma: Vec<u8>,
    other_dispatched: usize,
    stop_ok: bool,
    reset_ok: bool,
    clear_ok: bool,
    last_cmd_timeout_ms: u64,
    cmd_drain_events: VecDeque<XferEvent>,
}

impl FakeUsbIo {
    fn new(step_ns_per_event: u64) -> Self {
        Self {
            now_ns: 1_000_000,
            step_ns_per_event,
            events: VecDeque::new(),
            next_trb: 0x4000_0000,
            dma_in_payload: Vec::new(),
            sibling_ep: None,
            sibling_dma: Vec::new(),
            other_dispatched: 0,
            stop_ok: true,
            reset_ok: true,
            clear_ok: true,
            last_cmd_timeout_ms: 0,
            cmd_drain_events: VecDeque::new(),
        }
    }

    fn drain_cmd_events(&mut self) {
        while let Some(ev) = self.cmd_drain_events.pop_front() {
            self.dispatch_other_transfer(ev);
        }
    }
}

impl GenericUsbTransport for FakeUsbIo {
    fn now_nanos(&self) -> u64 {
        self.now_ns
    }

    fn pop_event(&mut self) -> Option<Result<XferEvent, ()>> {
        let ev = self.events.pop_front()?;
        self.now_ns += self.step_ns_per_event;
        Some(ev)
    }

    fn idle_spin(&mut self) {
        self.now_ns += 100_000;
    }

    fn dispatch_other_transfer(&mut self, ev: XferEvent) {
        if let Some(sib) = self.sibling_ep.as_mut()
            && sib.dci == ev.dci
        {
            let payload = self.sibling_dma.clone();
            if sib.complete_in_event(ev, |n, buf| {
                let take = n.min(payload.len());
                buf.extend_from_slice(&payload[..take]);
            }) {
                return;
            }
        }
        self.other_dispatched += 1;
    }

    fn arm_in_trb(&mut self, _len: usize) -> u64 {
        let addr = self.next_trb;
        self.next_trb += 16;
        addr
    }

    fn arm_out_trb(&mut self, _data: &[u8]) -> u64 {
        let addr = self.next_trb;
        self.next_trb += 16;
        addr
    }

    fn copy_in_dma(&self, len: usize, dst: &mut Vec<u8>) {
        let take = len.min(self.dma_in_payload.len());
        dst.extend_from_slice(&self.dma_in_payload[..take]);
    }

    fn stop_and_reset_ring(&mut self, timeout_ms: u64) -> bool {
        self.last_cmd_timeout_ms = timeout_ms;
        self.drain_cmd_events();
        self.stop_ok
    }

    fn reset_halted_ring(&mut self, timeout_ms: u64) -> bool {
        self.last_cmd_timeout_ms = timeout_ms;
        self.drain_cmd_events();
        self.reset_ok
    }

    fn clear_feature_halt(&mut self, timeout_ms: u64) -> bool {
        self.last_cmd_timeout_ms = timeout_ms;
        self.drain_cmd_events();
        self.clear_ok
    }
}

#[test]
fn bulk_in_bounds_work_on_unrelated_event_flood_and_zero_time_poll() {
    // Regression 1a: 2 ms poll with 200 unrelated events at 0.1 ms each stops at 2 ms, not 20.1 ms.
    let mut ep = GenericUsbEpState::new(0x81, 3, 64);
    let mut io = FakeUsbIo::new(100_000); // 0.1 ms per event
    for _ in 0..200 {
        io.events.push_back(Ok(XferEvent {
            slot_id: 9,
            dci: 3,
            trb_addr: 0x1000,
            cc: 1,
            residual: 0,
        }));
    }
    let t0 = io.now_ns;
    let mut dst = [0u8; 64];
    assert_eq!(run_bulk_in(3, &mut ep, &mut dst, 2, &mut io), Err(EAGAIN));
    let elapsed_ms = (io.now_ns - t0) as f64 / 1_000_000.0;
    assert!(
        elapsed_ms <= 2.1,
        "2 ms bulk_in took {elapsed_ms} ms under unrelated event flood"
    );
    assert!(io.other_dispatched <= 20, "drained too many unrelated events: {}", io.other_dispatched);

    // Regression 1b: 0 ms poll with 200 zero-cost events still caps drained events cleanly.
    let mut io0 = FakeUsbIo::new(0);
    for _ in 0..200 {
        io0.events.push_back(Ok(XferEvent {
            slot_id: 9,
            dci: 3,
            trb_addr: 0x1000,
            cc: 1,
            residual: 0,
        }));
    }
    assert_eq!(run_bulk_in(3, &mut ep, &mut dst, 0, &mut io0), Err(EAGAIN));
    assert_eq!(io0.other_dispatched, GENERIC_USB_MAX_POLL_EVENTS);
}

#[test]
fn sibling_endpoint_completion_is_routed_during_reset_and_failed_reset_keeps_ep_unusable() {
    // Regression 2: resetting EP 0x81 routes a sibling EP 0x82 completion instead of dropping it.
    let mut ep81 = GenericUsbEpState::new(0x81, 3, 64);
    let mut ep82 = GenericUsbEpState::new(0x82, 5, 64);
    ep82.active_in_trb = Some(0x5000_0000);
    ep82.in_req_len = 64;

    let mut io = FakeUsbIo::new(10_000);
    io.sibling_ep = Some(ep82);
    io.sibling_dma = b"SIBLING!".to_vec();
    io.cmd_drain_events.push_back(XferEvent {
        slot_id: 3,
        dci: 5,
        trb_addr: 0x5000_0000,
        cc: 13,
        residual: 56,
    });
    assert_eq!(run_reset_ep(&mut ep81, &mut io), Ok(()));
    assert_eq!(io.last_cmd_timeout_ms, GENERIC_USB_CMD_TIMEOUT_MS);

    let mut sib = io.sibling_ep.take().unwrap();
    assert!(sib.active_in_trb.is_none(), "sibling IN TRB must complete cleanly");
    let mut dst = [0u8; 64];
    let n = run_bulk_in(3, &mut sib, &mut dst, 1, &mut io).expect("buffered sibling data");
    assert_eq!(&dst[..n], b"SIBLING!");

    // Regression 3: when STOP/SET_TR_DEQ/RESET/CLEAR_FEATURE fail, reset returns EIO and keeps
    // endpoint unusable until verified recovery succeeds.
    io.stop_ok = false;
    io.reset_ok = false;
    io.clear_ok = false;
    assert_eq!(run_reset_ep(&mut ep81, &mut io), Err(EIO));
    assert!(ep81.unusable && ep81.halted);
    assert_eq!(run_bulk_in(3, &mut ep81, &mut dst, 1, &mut io), Err(EIO));

    // Even if ring reset succeeds, failing CLEAR_FEATURE still fails closed.
    io.reset_ok = true;
    io.clear_ok = false;
    assert_eq!(run_reset_ep(&mut ep81, &mut io), Err(EIO));
    assert!(ep81.unusable);

    // Once both ring reset and CLEAR_FEATURE succeed, endpoint recovers cleanly.
    io.clear_ok = true;
    assert_eq!(run_reset_ep(&mut ep81, &mut io), Ok(()));
    assert!(!ep81.unusable && !ep81.halted);
}

#[test]
fn late_completion_after_quiesce_and_mismatched_out_trb_are_rejected() {
    // Regression 4a: late Bulk IN completion after quiesce cannot inject bytes into rx_buf.
    let mut ep_in = GenericUsbEpState::new(0x81, 3, 64);
    let mut io = FakeUsbIo::new(10_000);
    io.dma_in_payload = b"STALE123".to_vec();
    let mut dst = [0u8; 64];
    assert_eq!(run_bulk_in(3, &mut ep_in, &mut dst, 1, &mut io), Err(EAGAIN));
    let old_trb = ep_in.active_in_trb.expect("armed TRB");

    run_quiesce_ep(&mut ep_in, &mut io);
    assert!(ep_in.active_in_trb.is_none());

    let late_ev = XferEvent {
        slot_id: 3,
        dci: 3,
        trb_addr: old_trb,
        cc: 13,
        residual: 56,
    };
    assert!(!ep_in.complete_in_event(late_ev, |n, buf| io.copy_in_dma(n, buf)));
    assert!(ep_in.rx_buf.is_empty(), "late completion polluted rx_buf after quiesce");

    // Even after arming a fresh TRB, both an old TRB and a zero-address completion are rejected.
    io.events.push_back(Ok(late_ev));
    io.events.push_back(Ok(XferEvent {
        slot_id: 3,
        dci: 3,
        trb_addr: 0,
        cc: 1,
        residual: 0,
    }));
    assert_eq!(run_bulk_in(3, &mut ep_in, &mut dst, 1, &mut io), Err(EAGAIN));
    assert!(ep_in.rx_buf.is_empty());

    // Regression 4b: Bulk OUT ignores both stale and zero-address completions, waiting for its own TRB.
    let mut ep_out = GenericUsbEpState::new(0x02, 4, 64);
    let expected_out_trb = io.next_trb;
    io.events.push_back(Ok(XferEvent {
        slot_id: 3,
        dci: 4,
        trb_addr: 0, // zero address must NOT match
        cc: 1,
        residual: 0,
    }));
    io.events.push_back(Ok(XferEvent {
        slot_id: 3,
        dci: 4,
        trb_addr: 0x3000_0000, // stale old OUT TRB
        cc: 1,
        residual: 0,
    }));
    io.events.push_back(Ok(XferEvent {
        slot_id: 3,
        dci: 4,
        trb_addr: expected_out_trb, // real current OUT TRB
        cc: 1,
        residual: 0,
    }));
    let sent = run_bulk_out(3, &mut ep_out, b"HELLO", 5, &mut io).expect("matched current OUT TRB");
    assert_eq!(sent, 5);
}

#[test]
fn ep0_stays_unusable_after_failed_timeout_or_stall_recovery_until_verified_reset() {
    // All failure modes (timeout/stop, timeout/dequeue, stall/reset, stall/dequeue) return
    // `recovered: false` and MUST block a second request from touching ep0_dma or queuing TRBs
    // until verified EP0 recovery succeeds.
    for failure in [
        Ep0TransferOutcome::Timeout { recovered: false },
        Ep0TransferOutcome::Stall { recovered: false },
        Ep0TransferOutcome::Error { recovered: false },
    ] {
        let mut ep0 = GenericEp0State::default();
        let mut dma_writes = 0usize;
        let first = run_ep0_control(
            &mut ep0,
            &mut dma_writes,
            |_| true,
            |writes| {
                *writes += 1;
                failure
            },
        );
        assert_eq!(first, Err(EIO));
        assert!(ep0.unusable, "failed recovery must mark EP0 unusable");
        assert_eq!(dma_writes, 1);

        // Second request while hardware recovery still fails: must NOT touch DMA or push TRBs.
        let second = run_ep0_control(
            &mut ep0,
            &mut dma_writes,
            |_| false,
            |writes| {
                *writes += 1;
                Ep0TransferOutcome::Completed(8)
            },
        );
        assert_eq!(second, Err(EIO));
        assert!(ep0.unusable);
        assert_eq!(dma_writes, 1, "unusable EP0 must not overwrite DMA buffer or push TRBs");

        // Once verified EP0 recovery succeeds, the next request executes normally.
        let third = run_ep0_control(
            &mut ep0,
            &mut dma_writes,
            |_| true,
            |writes| {
                *writes += 1;
                Ep0TransferOutcome::Completed(8)
            },
        );
        assert_eq!(third, Ok(8));
        assert!(!ep0.unusable);
        assert_eq!(dma_writes, 2);
    }

    // Confirmed recovery (`recovered: true`) keeps EP0 usable for the next request.
    for recovered_fail in [
        Ep0TransferOutcome::Timeout { recovered: true },
        Ep0TransferOutcome::Stall { recovered: true },
    ] {
        let mut ep0 = GenericEp0State::default();
        let mut ctx = ();
        assert_eq!(
            run_ep0_control(&mut ep0, &mut ctx, |_| false, |_| recovered_fail),
            Err(EIO)
        );
        assert!(!ep0.unusable);
        assert_eq!(
            run_ep0_control(
                &mut ep0,
                &mut ctx,
                |_| false,
                |_| Ep0TransferOutcome::Completed(4)
            ),
            Ok(4)
        );
    }
}
