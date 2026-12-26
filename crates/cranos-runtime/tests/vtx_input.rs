use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_input::{
    ABS_X, ABS_Y, BTN_LEFT, EV_ABS, EV_KEY, EV_REL, EV_SYN, KEY_A, KEY_ENTER, REL_X, REL_Y,
    SYN_REPORT, VIRTIO_DEVICE_ID_INPUT, VIRTIO_INPUT_CFG_ABS_INFO, VIRTIO_INPUT_CFG_EV_BITS,
    VIRTIO_INPUT_CFG_ID_DEVIDS, VIRTIO_INPUT_CFG_ID_NAME, VIRTIO_INPUT_CFG_ID_SERIAL,
    VIRTIO_INPUT_CFG_PROP_BITS, VIRTIO_INPUT_EVENT_BYTES, VTX_CTR_CLONE_BANNER, VTX_CTR_CLONE_ID,
    VTX_CTR_READY_BANNER, VTX_CTR_UDP_ACK_PAYLOAD, VTX_CTR_UDP_FRAME_LEN, VTX_CTR_UDP_REQ_PAYLOAD,
    VTX_CTR_VMCALL_CHECKPOINT, VTX_CTR_VMCALL_DONE, VTX_CTR_VMCALL_FB_PRESENT,
    VTX_CTR_VMCALL_INPUT_POLL, VTX_CTR_VMCALL_NET_RECV, VTX_CTR_VMCALL_NET_SEND, VTX_INPUT_ABS_MAX,
    VTX_INPUT_DEVICE_NAME, VTX_INPUT_DEVICE_SERIAL, VTX_INPUT_GSI, VTX_INPUT_MAX_PENDING,
    VTX_INPUT_MMIO_GPA, VTX_INPUT_QUEUE_EVENT, VTX_INPUT_QUEUE_STATUS, VTX_INPUT_SNAPSHOT_MAGIC,
    VTX_INPUT_SNAPSHOT_VERSION, VirtioInputEvent, VtxContainerProbeSummary, VtxContainerSession,
    VtxVirtioInput, VtxVirtioInputSnapshot, VtxVirtioInputSnapshotError, build_container_udp_reply,
    build_container_udp_request_frame, build_vtx_container_init_elf, build_vtx_container_initramfs,
    expected_container_clone_fb_crc32, expected_container_clone_mutated,
    expected_container_input_digest,
};
use cranos_runtime::vtx_mmio::{
    GuestIrqWindowState, IrqInjectAction, RFLAGS_IF_BIT, VtxIrqInjector,
};
use cranos_runtime::vtx_net_fb::build_expected_probe_fb_surface;
use cranos_runtime::vtx_virtio::{
    REG_CONFIG_BASE, REG_DEVICE_FEATURES, REG_DEVICE_FEATURES_SEL, REG_DEVICE_ID,
    REG_DRIVER_FEATURES, REG_DRIVER_FEATURES_SEL, REG_INTERRUPT_ACK, REG_INTERRUPT_STATUS,
    REG_MAGIC_VALUE, REG_QUEUE_DESC_LOW, REG_QUEUE_DEVICE_LOW, REG_QUEUE_DRIVER_LOW,
    REG_QUEUE_NOTIFY, REG_QUEUE_NUM, REG_QUEUE_NUM_MAX, REG_QUEUE_READY, REG_QUEUE_SEL, REG_STATUS,
    REG_VERSION, VIRTIO_F_VERSION_1, VIRTIO_MMIO_MAGIC, VIRTIO_MMIO_VERSION_MODERN,
    VIRTIO_STATUS_ACKNOWLEDGE, VIRTIO_STATUS_DRIVER, VIRTIO_STATUS_DRIVER_OK,
    VIRTIO_STATUS_FEATURES_OK, VIRTQ_DESC_F_INDIRECT, VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE,
    VTX_VIO_SECTOR0_MAGIC,
};

struct CountingAlloc;

static TRACKING_ACTIVE: AtomicBool = AtomicBool::new(false);

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING_ACTIVE.load(Ordering::Relaxed)
            && TRACK_THIS_THREAD.try_with(Cell::get).unwrap_or(false)
        {
            let _ = THREAD_ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

const RAM_BYTES: usize = 64 * 1024;
const EV_DESC_GPA: u64 = 0x1000;
const EV_AVAIL_GPA: u64 = 0x1400;
const EV_USED_GPA: u64 = 0x1800;
const ST_DESC_GPA: u64 = 0x2000;
const ST_AVAIL_GPA: u64 = 0x2400;
const ST_USED_GPA: u64 = 0x2800;
const EV_BUF_BASE: u64 = 0x4000;
const ST_BUF_BASE: u64 = 0x6000;

fn mem_read(ram: &RefCell<Vec<u8>>, gpa: u64, dst: &mut [u8]) -> bool {
    let ram = ram.borrow();
    let Ok(off) = usize::try_from(gpa) else {
        return false;
    };
    let Some(end) = off.checked_add(dst.len()) else {
        return false;
    };
    if end > ram.len() {
        return false;
    }
    dst.copy_from_slice(&ram[off..end]);
    true
}

fn mem_write(ram: &RefCell<Vec<u8>>, gpa: u64, src: &[u8]) -> bool {
    let mut ram = ram.borrow_mut();
    let Ok(off) = usize::try_from(gpa) else {
        return false;
    };
    let Some(end) = off.checked_add(src.len()) else {
        return false;
    };
    if end > ram.len() {
        return false;
    }
    ram[off..end].copy_from_slice(src);
    true
}

fn setup_ready_input() -> (VtxVirtioInput, RefCell<Vec<u8>>) {
    let ram = RefCell::new(vec![0u8; RAM_BYTES]);
    let mut inp = VtxVirtioInput::new(VTX_INPUT_MMIO_GPA, VTX_INPUT_GSI);
    assert_eq!(inp.mmio_read(REG_MAGIC_VALUE, 4), VIRTIO_MMIO_MAGIC);
    assert_eq!(inp.mmio_read(REG_VERSION, 4), VIRTIO_MMIO_VERSION_MODERN);
    assert_eq!(inp.mmio_read(REG_DEVICE_ID, 4), VIRTIO_DEVICE_ID_INPUT);

    inp.mmio_write(REG_STATUS, 4, 0);
    inp.mmio_write(REG_STATUS, 4, VIRTIO_STATUS_ACKNOWLEDGE);
    inp.mmio_write(
        REG_STATUS,
        4,
        VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER,
    );
    inp.mmio_write(REG_DEVICE_FEATURES_SEL, 4, 1);
    assert_eq!(
        inp.mmio_read(REG_DEVICE_FEATURES, 4),
        (VIRTIO_F_VERSION_1 >> 32) as u32
    );
    inp.mmio_write(REG_DRIVER_FEATURES_SEL, 4, 1);
    inp.mmio_write(REG_DRIVER_FEATURES, 4, (VIRTIO_F_VERSION_1 >> 32) as u32);
    inp.mmio_write(
        REG_STATUS,
        4,
        VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK,
    );
    assert_ne!(inp.mmio_read(REG_STATUS, 4) & VIRTIO_STATUS_FEATURES_OK, 0);

    for (qsel, d, a, u) in [
        (
            VTX_INPUT_QUEUE_EVENT,
            EV_DESC_GPA,
            EV_AVAIL_GPA,
            EV_USED_GPA,
        ),
        (
            VTX_INPUT_QUEUE_STATUS,
            ST_DESC_GPA,
            ST_AVAIL_GPA,
            ST_USED_GPA,
        ),
    ] {
        inp.mmio_write(REG_QUEUE_SEL, 4, qsel);
        assert_eq!(inp.mmio_read(REG_QUEUE_NUM_MAX, 4), 128);
        inp.mmio_write(REG_QUEUE_NUM, 4, 16);
        inp.mmio_write(REG_QUEUE_DESC_LOW, 4, d as u32);
        inp.mmio_write(REG_QUEUE_DRIVER_LOW, 4, a as u32);
        inp.mmio_write(REG_QUEUE_DEVICE_LOW, 4, u as u32);
        inp.mmio_write(REG_QUEUE_READY, 4, 1);
    }

    // Invalid queue selector 2 reports QueueNumMax == 0.
    inp.mmio_write(REG_QUEUE_SEL, 4, 2);
    assert_eq!(inp.mmio_read(REG_QUEUE_NUM_MAX, 4), 0);
    inp.mmio_write(REG_QUEUE_SEL, 4, VTX_INPUT_QUEUE_EVENT);

    inp.mmio_write(
        REG_STATUS,
        4,
        VIRTIO_STATUS_ACKNOWLEDGE
            | VIRTIO_STATUS_DRIVER
            | VIRTIO_STATUS_FEATURES_OK
            | VIRTIO_STATUS_DRIVER_OK,
    );
    (inp, ram)
}

fn read_cfg_bytes(inp: &mut VtxVirtioInput, select: u8, subsel: u8) -> Vec<u8> {
    inp.mmio_write(REG_CONFIG_BASE, 1, u32::from(select));
    inp.mmio_write(REG_CONFIG_BASE + 1, 1, u32::from(subsel));
    let sz = inp.mmio_read(REG_CONFIG_BASE + 2, 1) as usize;
    let mut out = Vec::with_capacity(sz);
    for i in 0..sz {
        out.push(inp.mmio_read(REG_CONFIG_BASE + 8 + i as u64, 1) as u8);
    }
    out
}

#[test]
fn virtio_input_config_queries_event_delivery_backpressure_and_zero_alloc_hotpath() {
    let (mut inp, ram) = setup_ready_input();

    // 1. Verify VirtIO 1.2 config space queries (ID_NAME, ID_SERIAL, ID_DEVIDS, PROP, EV_BITS, ABS_INFO).
    assert_eq!(
        read_cfg_bytes(&mut inp, VIRTIO_INPUT_CFG_ID_NAME, 0),
        VTX_INPUT_DEVICE_NAME
    );
    assert_eq!(
        read_cfg_bytes(&mut inp, VIRTIO_INPUT_CFG_ID_SERIAL, 0),
        VTX_INPUT_DEVICE_SERIAL
    );
    let devids = read_cfg_bytes(&mut inp, VIRTIO_INPUT_CFG_ID_DEVIDS, 0);
    assert_eq!(devids.len(), 8);
    assert_eq!(u16::from_le_bytes([devids[0], devids[1]]), 0x0006); // BUS_VIRTUAL
    assert_eq!(u16::from_le_bytes([devids[2], devids[3]]), 0xC4A0);

    let prop = read_cfg_bytes(&mut inp, VIRTIO_INPUT_CFG_PROP_BITS, 0);
    assert_eq!(prop, [1 << 1]);

    let ev_types = read_cfg_bytes(&mut inp, VIRTIO_INPUT_CFG_EV_BITS, 0);
    assert_eq!(
        ev_types[0] & ((1 << EV_SYN) | (1 << EV_KEY) | (1 << EV_REL) | (1 << EV_ABS)),
        (1 << EV_SYN) | (1 << EV_KEY) | (1 << EV_REL) | (1 << EV_ABS)
    );
    let key_bits = read_cfg_bytes(&mut inp, VIRTIO_INPUT_CFG_EV_BITS, EV_KEY as u8);
    assert_ne!(key_bits[usize::from(KEY_A / 8)] & (1 << (KEY_A % 8)), 0);
    assert_ne!(
        key_bits[usize::from(BTN_LEFT / 8)] & (1 << (BTN_LEFT % 8)),
        0
    );
    let rel_bits = read_cfg_bytes(&mut inp, VIRTIO_INPUT_CFG_EV_BITS, EV_REL as u8);
    assert_eq!(rel_bits[0], (1 << REL_X) | (1 << REL_Y));
    let abs_bits = read_cfg_bytes(&mut inp, VIRTIO_INPUT_CFG_EV_BITS, EV_ABS as u8);
    assert_eq!(abs_bits[0], (1 << ABS_X) | (1 << ABS_Y));

    for axis in [ABS_X as u8, ABS_Y as u8] {
        let abs_info = read_cfg_bytes(&mut inp, VIRTIO_INPUT_CFG_ABS_INFO, axis);
        assert_eq!(abs_info.len(), 20);
        assert_eq!(u32::from_le_bytes(abs_info[0..4].try_into().unwrap()), 0);
        assert_eq!(
            u32::from_le_bytes(abs_info[4..8].try_into().unwrap()),
            VTX_INPUT_ABS_MAX
        );
    }

    // 2. Post 8 writable 8-byte buffers on eventq (Queue 0) and deliver keyboard + abs pointer.
    for i in 0u16..8 {
        let buf_gpa = EV_BUF_BASE + u64::from(i) * 16;
        let mut desc = [0u8; 16];
        desc[0..8].copy_from_slice(&buf_gpa.to_le_bytes());
        desc[8..12].copy_from_slice(&(VIRTIO_INPUT_EVENT_BYTES as u32).to_le_bytes());
        desc[12..14].copy_from_slice(&VIRTQ_DESC_F_WRITE.to_le_bytes());
        assert!(mem_write(&ram, EV_DESC_GPA + u64::from(i) * 16, &desc));
        assert!(mem_write(
            &ram,
            EV_AVAIL_GPA + 4 + u64::from(i) * 2,
            &i.to_le_bytes()
        ));
    }
    assert!(mem_write(&ram, EV_AVAIL_GPA + 2, &8u16.to_le_bytes()));

    // Verify ZERO heap allocations during steady-state event push + split-virtqueue delivery!
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    TRACK_THIS_THREAD.with(|t| t.set(true));
    TRACKING_ACTIVE.store(true, Ordering::SeqCst);
    assert!(inp.push_key(KEY_A, true));
    assert!(inp.push_abs_pointer(16_384, 8_192));
    let res =
        inp.deliver_pending_to_eventq(|g, d| mem_read(&ram, g, d), |g, s| mem_write(&ram, g, s));
    TRACKING_ACTIVE.store(false, Ordering::SeqCst);
    TRACK_THIS_THREAD.with(|t| t.set(false));
    assert_eq!(THREAD_ALLOC_COUNT.with(Cell::get), 0);

    assert_eq!(res.delivered, 5);
    assert_eq!(res.malformed, 0);
    assert_eq!(res.remaining, 0);
    assert!(res.irq_level);

    // Verify exact 5 delivered 8-byte events in guest RAM.
    let expected = [
        VirtioInputEvent::new(EV_KEY, KEY_A, 1),
        VirtioInputEvent::new(EV_SYN, SYN_REPORT, 0),
        VirtioInputEvent::new(EV_ABS, ABS_X, 16_384),
        VirtioInputEvent::new(EV_ABS, ABS_Y, 8_192),
        VirtioInputEvent::new(EV_SYN, SYN_REPORT, 0),
    ];
    for (i, exp) in expected.iter().enumerate() {
        let mut raw = [0u8; VIRTIO_INPUT_EVENT_BYTES];
        assert!(mem_read(&ram, EV_BUF_BASE + (i as u64) * 16, &mut raw));
        assert_eq!(VirtioInputEvent::from_le_bytes(raw), *exp);
    }

    // Verify IOAPIC GSI 3 -> LAPIC vector delivery and InterruptAck clear.
    let mut bus = VtxDeviceBus::new(2_500_000_000);
    let mut injector = VtxIrqInjector::new();
    bus.mmio_write(0xFEE0_00F0, 4, 0x1FF);
    bus.mmio_write(0xFEC0_0000, 4, 0x10 + u64::from(VTX_INPUT_GSI) * 2 + 1);
    bus.mmio_write(0xFEC0_0010, 4, 0);
    bus.mmio_write(0xFEC0_0000, 4, 0x10 + u64::from(VTX_INPUT_GSI) * 2);
    bus.mmio_write(0xFEC0_0010, 4, 0x0000_8057);
    bus.set_ioapic_irq(VTX_INPUT_GSI, inp.irq_level());
    assert_eq!(bus.poll_interrupts(0, &mut injector), 1);
    match injector.next_action(GuestIrqWindowState {
        guest_rflags: RFLAGS_IF_BIT | 0x2,
        interruptibility_state: 0,
        activity_state: 0,
    }) {
        IrqInjectAction::Inject { info, .. } => assert_eq!(info.vector, 0x57),
        other => panic!("expected vector 0x57 inject, got {other:?}"),
    }
    assert_eq!(inp.mmio_read(REG_INTERRUPT_STATUS, 4), 1);
    assert!(!inp.mmio_write(REG_INTERRUPT_ACK, 4, 1).irq_level);

    // 3. Test statusq (Queue 1) drain for LED/status feedback.
    let led_ev = VirtioInputEvent::new(0x11, 0, 1).to_le_bytes();
    assert!(mem_write(&ram, ST_BUF_BASE, &led_ev));
    let mut sdesc = [0u8; 16];
    sdesc[0..8].copy_from_slice(&ST_BUF_BASE.to_le_bytes());
    sdesc[8..12].copy_from_slice(&8u32.to_le_bytes());
    assert!(mem_write(&ram, ST_DESC_GPA, &sdesc));
    assert!(mem_write(&ram, ST_AVAIL_GPA + 4, &0u16.to_le_bytes()));
    assert!(mem_write(&ram, ST_AVAIL_GPA + 2, &1u16.to_le_bytes()));
    let eff = inp.mmio_write(REG_QUEUE_NOTIFY, 4, VTX_INPUT_QUEUE_STATUS);
    assert_eq!(eff.notify_queue, Some(VTX_INPUT_QUEUE_STATUS));
    let sres = inp.process_statusq(|g, d| mem_read(&ram, g, d), |g, s| mem_write(&ram, g, s));
    assert_eq!(sres.drained, 1);
    assert_eq!(sres.malformed, 0);

    // 4. Verify bounded 64-event backpressure drops overflow cleanly without panicking.
    for i in 0..VTX_INPUT_MAX_PENDING {
        assert!(inp.push_event(VirtioInputEvent::new(EV_KEY, KEY_ENTER, (i & 1) as u32)));
    }
    assert_eq!(inp.pending_len(), VTX_INPUT_MAX_PENDING);
    assert!(!inp.push_event(VirtioInputEvent::syn_report()));
    assert!(!inp.push_key(KEY_A, true));
    assert!(!inp.push_abs_pointer(100, 200));
    assert_eq!(inp.stats().events_dropped, 6);
}

#[test]
fn adversarial_132_malformed_cyclic_and_oob_input_chains_never_panic() {
    let (mut inp, ram) = setup_ready_input();
    let mut ev_idx = 0u16;
    let mut st_idx = 0u16;

    for case in 0u16..132 {
        let _ = inp.push_event(VirtioInputEvent::new(EV_KEY, KEY_A, 1));
        let (addr, len, flags, next) = match case % 7 {
            0 => (EV_BUF_BASE, 8u32, 0u16, 0u16), // missing WRITE bit on eventq
            1 => (EV_BUF_BASE, 4, VIRTQ_DESC_F_WRITE, 0), // too small (< 8 bytes)
            2 => (EV_BUF_BASE, 8, VIRTQ_DESC_F_WRITE | VIRTQ_DESC_F_NEXT, 0), // self-cycle
            3 => (
                EV_BUF_BASE,
                8,
                VIRTQ_DESC_F_WRITE | VIRTQ_DESC_F_INDIRECT,
                0,
            ),
            4 => (0xFFFF_0000, 8, VIRTQ_DESC_F_WRITE, 0), // OOB GPA
            5 => (u64::MAX - 2, 8, VIRTQ_DESC_F_WRITE, 0), // u64 wrap
            _ => (EV_BUF_BASE, 0, VIRTQ_DESC_F_WRITE, 0), // zero length
        };
        let mut desc = [0u8; 16];
        desc[0..8].copy_from_slice(&addr.to_le_bytes());
        desc[8..12].copy_from_slice(&len.to_le_bytes());
        desc[12..14].copy_from_slice(&flags.to_le_bytes());
        desc[14..16].copy_from_slice(&next.to_le_bytes());
        assert!(mem_write(&ram, EV_DESC_GPA, &desc));

        let slot = usize::from(ev_idx) % 16;
        let head = if case % 11 == 0 { 99u16 } else { 0u16 };
        assert!(mem_write(
            &ram,
            EV_AVAIL_GPA + 4 + (slot as u64) * 2,
            &head.to_le_bytes()
        ));
        ev_idx = ev_idx.wrapping_add(1);
        assert!(mem_write(&ram, EV_AVAIL_GPA + 2, &ev_idx.to_le_bytes()));

        let res = inp
            .deliver_pending_to_eventq(|g, d| mem_read(&ram, g, d), |g, s| mem_write(&ram, g, s));
        assert_eq!(res.delivered, 0);
        assert_eq!(res.malformed, 1);
        // Drain pending event so queue doesn't hit cap during adversarial loop.
        let _ = inp.pop_pending_event();

        // Adversarial statusq chain (wrong dir WRITE bit, truncated, cyclic, OOB).
        let (sa, sl, sf, sn) = match case % 5 {
            0 => (ST_BUF_BASE, 8u32, VIRTQ_DESC_F_WRITE, 0u16),
            1 => (ST_BUF_BASE, 4, 0, 0),
            2 => (ST_BUF_BASE, 8, VIRTQ_DESC_F_NEXT, 0),
            3 => (0xFFFF_0000, 8, 0, 0),
            _ => (ST_BUF_BASE, 8, VIRTQ_DESC_F_INDIRECT, 0),
        };
        let mut sdesc = [0u8; 16];
        sdesc[0..8].copy_from_slice(&sa.to_le_bytes());
        sdesc[8..12].copy_from_slice(&sl.to_le_bytes());
        sdesc[12..14].copy_from_slice(&sf.to_le_bytes());
        sdesc[14..16].copy_from_slice(&sn.to_le_bytes());
        assert!(mem_write(&ram, ST_DESC_GPA, &sdesc));
        let sslot = usize::from(st_idx) % 16;
        assert!(mem_write(
            &ram,
            ST_AVAIL_GPA + 4 + (sslot as u64) * 2,
            &head.to_le_bytes()
        ));
        st_idx = st_idx.wrapping_add(1);
        assert!(mem_write(&ram, ST_AVAIL_GPA + 2, &st_idx.to_le_bytes()));
        let sres = inp.process_statusq(|g, d| mem_read(&ram, g, d), |g, s| mem_write(&ram, g, s));
        assert_eq!(sres.drained, 0);
        assert_eq!(sres.malformed, 1);
    }

    assert_eq!(inp.stats().malformed_chains, 264);
    assert_eq!(inp.stats().status_events_rx, 0);
}

#[test]
fn crnvtxi1_tamper_container_session_udp_loopback_and_initramfs_are_valid() {
    // 1. CRNVTXI1 snapshot round-trip + every-byte CRC32 tamper detection.
    let (mut inp, _) = setup_ready_input();
    assert!(inp.push_key(KEY_A, true));
    assert!(inp.push_abs_pointer(16_384, 8_192));
    let snap = inp.capture_snapshot();
    let encoded = snap.encode();
    assert_eq!(&encoded[0..8], &VTX_INPUT_SNAPSHOT_MAGIC);
    assert_eq!(
        u32::from_le_bytes(encoded[8..12].try_into().unwrap()),
        VTX_INPUT_SNAPSHOT_VERSION
    );
    let decoded = VtxVirtioInputSnapshot::decode(&encoded).expect("valid CRNVTXI1 decode");
    assert_eq!(decoded, snap);
    assert_eq!(decoded.pending_events.len(), 5);

    let mut restored = VtxVirtioInput::new(0, 0);
    restored
        .restore_snapshot(&decoded)
        .expect("restore CRNVTXI1");
    assert_eq!(restored.capture_snapshot(), snap);

    for idx in 0..encoded.len() {
        let mut tampered = encoded.clone();
        tampered[idx] ^= 0x01;
        assert!(
            VtxVirtioInputSnapshot::decode(&tampered).is_err(),
            "CRNVTXI1 byte flip at {idx} was not rejected"
        );
    }
    assert_eq!(
        VtxVirtioInputSnapshot::decode(&encoded[..10]),
        Err(VtxVirtioInputSnapshotError::TooShort)
    );

    // 2. VtxContainerSession + IPv4/UDP loopback validation + bad checksum rejection.
    let mut sess = VtxContainerSession::new(2_500_000_000);
    let req = build_container_udp_request_frame();
    assert_eq!(req.len(), VTX_CTR_UDP_FRAME_LEN);
    assert_eq!(&req[42..50], &VTX_CTR_UDP_REQ_PAYLOAD);
    assert_eq!(sess.submit_guest_udp_eth(&req), Some(VTX_CTR_UDP_FRAME_LEN));
    let reply = sess.take_guest_udp_reply().expect("UDP loopback reply");
    assert_eq!(reply.len(), VTX_CTR_UDP_FRAME_LEN);
    assert_eq!(&reply[0..6], &req[6..12]);
    assert_eq!(&reply[26..30], &[10, 0, 2, 2]);
    assert_eq!(&reply[30..34], &[10, 0, 2, 15]);
    assert_eq!(u16::from_be_bytes([reply[34], reply[35]]), 4001);
    assert_eq!(u16::from_be_bytes([reply[36], reply[37]]), 4000);
    assert_eq!(&reply[42..50], &VTX_CTR_UDP_ACK_PAYLOAD);

    let mut bad_csum = req;
    bad_csum[24] ^= 0xFF;
    assert!(build_container_udp_reply(&bad_csum).is_none());

    // 3. Container Ring-3 ELF64 + SVR4 CPIO initramfs validation.
    let elf = build_vtx_container_init_elf();
    assert_eq!(&elf[0..4], b"\x7fELF");
    assert_eq!(elf[4], 2);
    assert_eq!(u16::from_le_bytes([elf[56], elf[57]]), 2); // 2 PT_LOAD segments
    let vmcall_count = elf.windows(3).filter(|w| *w == [0x0F, 0x01, 0xC1]).count();
    assert_eq!(vmcall_count, 8); // NET_SEND, NET_RECV, INPUT_POLL(pre), FB_PRESENT(base), CHECKPOINT, INPUT_POLL(post), FB_PRESENT(clone), DONE
    for nr in [
        VTX_CTR_VMCALL_NET_SEND,
        VTX_CTR_VMCALL_NET_RECV,
        VTX_CTR_VMCALL_INPUT_POLL,
        VTX_CTR_VMCALL_FB_PRESENT,
        VTX_CTR_VMCALL_CHECKPOINT,
        VTX_CTR_VMCALL_DONE,
    ] {
        assert!(
            elf.windows(4).any(|w| w == (nr as u32).to_le_bytes()),
            "missing VMCALL constant {nr:#x} in container ELF"
        );
    }
    assert!(
        elf.windows(VTX_CTR_READY_BANNER.len())
            .any(|w| w == VTX_CTR_READY_BANNER.as_bytes())
    );
    assert!(
        elf.windows(VTX_CTR_CLONE_BANNER.len())
            .any(|w| w == VTX_CTR_CLONE_BANNER.as_bytes())
    );

    let cpio = build_vtx_container_initramfs();
    assert_eq!(&cpio[0..6], b"070701");
    assert_eq!(cpio.len() % 4, 0);
    assert!(cpio.windows(11).any(|w| w == b"dev/console"));
    assert!(cpio.windows(4).any(|w| w == b"mnt\0"));
    assert!(cpio.windows(10).any(|w| w == b"TRAILER!!!"));
    assert!(cpio.windows(elf.len()).any(|w| w == elf.as_slice()));

    // 4. VtxContainerProbeSummary pass & fail-closed rejection checks.
    let (_, base_fb_crc, base_fb_nz) = build_expected_probe_fb_surface();
    let (clone_fb_crc, _) = expected_container_clone_fb_crc32();
    assert_ne!(base_fb_crc, clone_fb_crc);
    let good = VtxContainerProbeSummary {
        block_magic: VTX_VIO_SECTOR0_MAGIC,
        udp_tx_count: 1,
        udp_rx_count: 1,
        udp_ack_match: true,
        pre_fork_input_digest: expected_container_input_digest(),
        base_fb_crc32: base_fb_crc,
        base_fb_nonzero: base_fb_nz,
        checkpoint_cpl: 3,
        clone_cpl: 3,
        clone_resume_us: 2100,
        clone_cow_pages: 52,
        clone_mutated: expected_container_clone_mutated(VTX_CTR_CLONE_ID),
        clone_fb_crc32: clone_fb_crc,
        base_sentinel_preserved: true,
        input_snapshot_crc_ok: true,
        net_snapshot_crc_ok: true,
        zygote_snapshot_crc_ok: true,
        clone_serial: String::from(VTX_CTR_CLONE_BANNER),
        arena_bytes_after: 0,
    };
    assert!(good.all_passed(VTX_VIO_SECTOR0_MAGIC));
    let mut bad = good.clone();
    bad.base_sentinel_preserved = false;
    assert!(!bad.all_passed(VTX_VIO_SECTOR0_MAGIC));
}
