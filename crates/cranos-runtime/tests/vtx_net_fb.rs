use std::cell::RefCell;

use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_mmio::{
    GuestIrqWindowState, IrqInjectAction, RFLAGS_IF_BIT, VtxIrqInjector, decode_mmio_insn,
};
use cranos_runtime::vtx_net_fb::{
    FB_REG_DIRTY_WH, FB_REG_DIRTY_XY, FB_REG_FORMAT, FB_REG_GPA_HI, FB_REG_GPA_LO, FB_REG_HEIGHT,
    FB_REG_LAST_CRC32, FB_REG_LAST_NONZERO_PIXELS, FB_REG_MAGIC, FB_REG_PRESENT_BELL,
    FB_REG_PRESENT_SEQ, FB_REG_STRIDE, FB_REG_VERSION, FB_REG_WIDTH, VIRTIO_DEVICE_ID_NET,
    VIRTIO_NET_F_MAC, VIRTIO_NET_F_STATUS, VIRTIO_NET_HDR_BYTES, VIRTIO_NET_MIN_ETH_FRAME,
    VIRTIO_NET_S_LINK_UP, VTX_FB_FORMAT_RGBA8888, VTX_FB_MAGIC, VTX_FB_MMIO_GPA,
    VTX_FB_PROBE_HEIGHT, VTX_FB_PROBE_STRIDE, VTX_FB_PROBE_WIDTH, VTX_FB_VERSION,
    VTX_NET_DEFAULT_MAC, VTX_NET_GSI, VTX_NET_MMIO_GPA, VTX_NET_PROBE_FRAME_LEN, VTX_NET_QUEUE_RX,
    VTX_NET_QUEUE_TX, VTX_NET_SNAPSHOT_MAGIC, VTX_NET_SNAPSHOT_VERSION, VTX_NF_CODE_GPA,
    VTX_NF_FB_GPA, VTX_NF_IRQ_VECTOR, VTX_NF_ISR_CODE, VTX_NF_ISR_GPA, VTX_NF_RAM_BYTES,
    VTX_NF_RX_AVAIL_GPA, VTX_NF_RX_BUF_GPA, VTX_NF_RX_DESC_GPA, VTX_NF_RX_USED_GPA,
    VTX_NF_TX_AVAIL_GPA, VTX_NF_TX_BUF_GPA, VTX_NF_TX_DESC_GPA, VTX_NF_TX_USED_GPA, VtxFbError,
    VtxGuestFramebuffer, VtxVirtioNet, VtxVirtioNetRxStatus, VtxVirtioNetSnapshot,
    VtxVirtioNetSnapshotError, build_expected_probe_fb_surface, build_loopback_reply_frame,
    build_probe_tx_eth_frame, build_vtx_net_fb_guest_code, populate_vtx_net_fb_probe_ram,
};
use cranos_runtime::vtx_virtio::{
    REG_CONFIG_BASE, REG_DEVICE_FEATURES, REG_DEVICE_FEATURES_SEL, REG_DEVICE_ID,
    REG_DRIVER_FEATURES, REG_DRIVER_FEATURES_SEL, REG_INTERRUPT_ACK, REG_INTERRUPT_STATUS,
    REG_MAGIC_VALUE, REG_QUEUE_DESC_LOW, REG_QUEUE_DEVICE_LOW, REG_QUEUE_DRIVER_LOW,
    REG_QUEUE_NOTIFY, REG_QUEUE_NUM, REG_QUEUE_NUM_MAX, REG_QUEUE_READY, REG_QUEUE_SEL, REG_STATUS,
    REG_VERSION, VIRTIO_F_VERSION_1, VIRTIO_MMIO_MAGIC, VIRTIO_MMIO_VERSION_MODERN,
    VIRTIO_STATUS_ACKNOWLEDGE, VIRTIO_STATUS_DRIVER, VIRTIO_STATUS_DRIVER_OK,
    VIRTIO_STATUS_FEATURES_OK, VIRTQ_DESC_F_INDIRECT, VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE,
};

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

fn setup_ready_net() -> (VtxVirtioNet, RefCell<Vec<u8>>) {
    let mut ram = vec![0u8; VTX_NF_RAM_BYTES];
    populate_vtx_net_fb_probe_ram(&mut ram).expect("populate probe RAM");

    let mut net = VtxVirtioNet::new(VTX_NET_MMIO_GPA, VTX_NET_GSI, VTX_NET_DEFAULT_MAC);
    assert_eq!(net.mmio_read(REG_MAGIC_VALUE, 4), VIRTIO_MMIO_MAGIC);
    assert_eq!(net.mmio_read(REG_VERSION, 4), VIRTIO_MMIO_VERSION_MODERN);
    assert_eq!(net.mmio_read(REG_DEVICE_ID, 4), VIRTIO_DEVICE_ID_NET);

    net.mmio_write(REG_STATUS, 4, 0);
    net.mmio_write(REG_STATUS, 4, VIRTIO_STATUS_ACKNOWLEDGE);
    net.mmio_write(
        REG_STATUS,
        4,
        VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER,
    );
    net.mmio_write(REG_DRIVER_FEATURES_SEL, 4, 0);
    net.mmio_write(
        REG_DRIVER_FEATURES,
        4,
        (VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS) as u32,
    );
    net.mmio_write(REG_DRIVER_FEATURES_SEL, 4, 1);
    net.mmio_write(REG_DRIVER_FEATURES, 4, (VIRTIO_F_VERSION_1 >> 32) as u32);
    net.mmio_write(
        REG_STATUS,
        4,
        VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK,
    );
    assert_ne!(net.mmio_read(REG_STATUS, 4) & VIRTIO_STATUS_FEATURES_OK, 0);

    // Queue 0 = RX, Queue 1 = TX
    for (qsel, d, a, u) in [
        (
            VTX_NET_QUEUE_RX,
            VTX_NF_RX_DESC_GPA,
            VTX_NF_RX_AVAIL_GPA,
            VTX_NF_RX_USED_GPA,
        ),
        (
            VTX_NET_QUEUE_TX,
            VTX_NF_TX_DESC_GPA,
            VTX_NF_TX_AVAIL_GPA,
            VTX_NF_TX_USED_GPA,
        ),
    ] {
        net.mmio_write(REG_QUEUE_SEL, 4, qsel);
        assert_eq!(net.mmio_read(REG_QUEUE_NUM_MAX, 4), 128);
        net.mmio_write(REG_QUEUE_NUM, 4, 16);
        net.mmio_write(REG_QUEUE_DESC_LOW, 4, d as u32);
        net.mmio_write(REG_QUEUE_DRIVER_LOW, 4, a as u32);
        net.mmio_write(REG_QUEUE_DEVICE_LOW, 4, u as u32);
        net.mmio_write(REG_QUEUE_READY, 4, 1);
        assert_eq!(net.mmio_read(REG_QUEUE_READY, 4), 1);
    }

    // Invalid queue selector 2 reports QueueNumMax == 0.
    net.mmio_write(REG_QUEUE_SEL, 4, 2);
    assert_eq!(net.mmio_read(REG_QUEUE_NUM_MAX, 4), 0);
    net.mmio_write(REG_QUEUE_SEL, 4, VTX_NET_QUEUE_RX);

    net.mmio_write(
        REG_STATUS,
        4,
        VIRTIO_STATUS_ACKNOWLEDGE
            | VIRTIO_STATUS_DRIVER
            | VIRTIO_STATUS_FEATURES_OK
            | VIRTIO_STATUS_DRIVER_OK,
    );
    (net, RefCell::new(ram))
}

#[test]
fn virtio_net_handshake_mac_tx_loopback_rx_and_ioapic_irq_delivery() {
    let (mut net, ram) = setup_ready_net();

    // Verify 6-byte MAC + link-up status in config space (both 1-byte and 4-byte reads).
    for (i, &expected_byte) in VTX_NET_DEFAULT_MAC.iter().enumerate() {
        assert_eq!(
            net.mmio_read(REG_CONFIG_BASE + i as u64, 1) as u8,
            expected_byte
        );
    }
    let word0 = net.mmio_read(REG_CONFIG_BASE, 4);
    let word1 = net.mmio_read(REG_CONFIG_BASE + 4, 4);
    assert_eq!(
        word0,
        u32::from_le_bytes(VTX_NET_DEFAULT_MAC[0..4].try_into().unwrap())
    );
    assert_eq!(
        word1 & 0xFFFF,
        u32::from(u16::from_le_bytes([
            VTX_NET_DEFAULT_MAC[4],
            VTX_NET_DEFAULT_MAC[5]
        ]))
    );
    assert_eq!((word1 >> 16) as u16, VIRTIO_NET_S_LINK_UP);

    // Features offered include VIRTIO_F_VERSION_1 | VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS.
    net.mmio_write(REG_DEVICE_FEATURES_SEL, 4, 0);
    assert_eq!(
        net.mmio_read(REG_DEVICE_FEATURES, 4),
        (VIRTIO_NET_F_MAC | VIRTIO_NET_F_STATUS) as u32
    );
    net.mmio_write(REG_DEVICE_FEATURES_SEL, 4, 1);
    assert_eq!(
        net.mmio_read(REG_DEVICE_FEATURES, 4),
        (VIRTIO_F_VERSION_1 >> 32) as u32
    );

    // Post RX desc 0 on Queue 0 and TX desc 0 on Queue 1.
    assert!(mem_write(
        &ram,
        VTX_NF_RX_AVAIL_GPA + 4,
        &0u16.to_le_bytes()
    ));
    assert!(mem_write(
        &ram,
        VTX_NF_RX_AVAIL_GPA + 2,
        &1u16.to_le_bytes()
    ));
    assert!(mem_write(
        &ram,
        VTX_NF_TX_AVAIL_GPA + 4,
        &0u16.to_le_bytes()
    ));
    assert!(mem_write(
        &ram,
        VTX_NF_TX_AVAIL_GPA + 2,
        &1u16.to_le_bytes()
    ));

    let eff = net.mmio_write(REG_QUEUE_NOTIFY, 4, VTX_NET_QUEUE_TX);
    assert_eq!(eff.notify_queue, Some(VTX_NET_QUEUE_TX));

    let tx_res = net.process_tx_queue(|g, d| mem_read(&ram, g, d), |g, s| mem_write(&ram, g, s));
    assert_eq!(tx_res.frames_dequeued, 1);
    assert_eq!(tx_res.malformed, 0);
    assert!(tx_res.irq_level);
    assert_eq!(net.pending_tx_count(), 1);

    let tx_frame = net.take_tx_frame().expect("TX frame captured");
    assert_eq!(tx_frame, build_probe_tx_eth_frame(VTX_NET_DEFAULT_MAC));
    let reply = build_loopback_reply_frame(&tx_frame).expect("valid loopback reply");

    // Inject reply into RX Queue 0 and verify IOAPIC GSI 6 -> LAPIC vector 0x56 delivery.
    let rx_status = net.inject_rx_frame(
        &reply,
        |g, d| mem_read(&ram, g, d),
        |g, s| mem_write(&ram, g, s),
    );
    assert_eq!(
        rx_status,
        VtxVirtioNetRxStatus::Delivered {
            used_len: (VIRTIO_NET_HDR_BYTES + VTX_NET_PROBE_FRAME_LEN) as u32,
            irq_level: true,
        }
    );

    let mut bus = VtxDeviceBus::new(2_500_000_000);
    let mut injector = VtxIrqInjector::new();
    bus.mmio_write(0xFEE0_00F0, 4, 0x1FF); // LAPIC software enable
    bus.mmio_write(0xFEC0_0000, 4, 0x1D);
    bus.mmio_write(0xFEC0_0010, 4, 0);
    bus.mmio_write(0xFEC0_0000, 4, 0x1C);
    bus.mmio_write(0xFEC0_0010, 4, 0x0000_8000 | u64::from(VTX_NF_IRQ_VECTOR));
    bus.set_ioapic_irq(VTX_NET_GSI, net.irq_level());
    assert_eq!(bus.poll_interrupts(0, &mut injector), 1);

    let ready = GuestIrqWindowState {
        guest_rflags: RFLAGS_IF_BIT | 0x2,
        interruptibility_state: 0,
        activity_state: 0,
    };
    match injector.next_action(ready) {
        IrqInjectAction::Inject { info, .. } => assert_eq!(info.vector, VTX_NF_IRQ_VECTOR),
        other => panic!("expected vector 0x56 inject, got {other:?}"),
    }

    // Verify RX buffer bytes in guest RAM match `virtio_net_hdr_v1` (num_buffers=1) + reply frame.
    let mut rx_hdr = [0u8; VIRTIO_NET_HDR_BYTES];
    assert!(mem_read(&ram, VTX_NF_RX_BUF_GPA, &mut rx_hdr));
    assert_eq!(u16::from_le_bytes([rx_hdr[10], rx_hdr[11]]), 1);
    let mut rx_eth = vec![0u8; reply.len()];
    assert!(mem_read(
        &ram,
        VTX_NF_RX_BUF_GPA + VIRTIO_NET_HDR_BYTES as u64,
        &mut rx_eth
    ));
    assert_eq!(rx_eth, reply);

    // Acknowledge interrupt and verify level drops to false.
    assert_eq!(net.mmio_read(REG_INTERRUPT_STATUS, 4), 1);
    let ack = net.mmio_write(REG_INTERRUPT_ACK, 4, 1);
    assert!(!ack.irq_level);
    assert_eq!(net.mmio_read(REG_INTERRUPT_STATUS, 4), 0);

    // Second RX injection with no posted buffer returns NoAvailableBuffer cleanly.
    assert_eq!(
        net.inject_rx_frame(
            &reply,
            |g, d| mem_read(&ram, g, d),
            |g, s| mem_write(&ram, g, s)
        ),
        VtxVirtioNetRxStatus::NoAvailableBuffer
    );
}

#[test]
fn adversarial_malformed_cyclic_oversized_and_oob_rx_tx_chains_never_panic() {
    let (mut net, ram) = setup_ready_net();
    let sample_eth = build_probe_tx_eth_frame(VTX_NET_DEFAULT_MAC);

    // Reject invalid inbound Ethernet lengths (too short & jumbo > 1514).
    assert_eq!(
        net.inject_rx_frame(
            &[0u8; VIRTIO_NET_MIN_ETH_FRAME - 1],
            |g, d| mem_read(&ram, g, d),
            |g, s| mem_write(&ram, g, s)
        ),
        VtxVirtioNetRxStatus::InvalidFrameLength(13)
    );
    assert_eq!(
        net.inject_rx_frame(
            &vec![0u8; 1515],
            |g, d| mem_read(&ram, g, d),
            |g, s| mem_write(&ram, g, s)
        ),
        VtxVirtioNetRxStatus::InvalidFrameLength(1515)
    );

    // Run 128 adversarial TX + RX descriptor chain cases: self-cycles, 2-cycles, indirect flags,
    // wrong direction flags, zero-length, oversized > 1526B, out-of-range desc indices, u64 wrap,
    // and OOB GPAs.
    let mut tx_idx = 0u16;
    let mut rx_idx = 0u16;
    for case in 0u16..128 {
        let tx_slot = usize::from(tx_idx) % 16;
        let rx_slot = usize::from(rx_idx) % 16;
        let (addr, len, flags, next) = match case % 8 {
            0 => (VTX_NF_TX_BUF_GPA, 90u32, VIRTQ_DESC_F_NEXT, 0u16), // self-cycle
            1 => (VTX_NF_TX_BUF_GPA, 90, VIRTQ_DESC_F_INDIRECT, 0),   // unnegotiated indirect
            2 => (VTX_NF_TX_BUF_GPA, 0, 0, 0),                        // zero-length
            3 => (VTX_NF_TX_BUF_GPA, 2000, 0, 0),                     // oversized TX
            4 => (u64::MAX - 8, 64, 0, 0),                            // u64 address overflow
            5 => (0xFFFF_0000, 90, 0, 0),                             // OOB GPA
            6 => (VTX_NF_TX_BUF_GPA, 90, VIRTQ_DESC_F_WRITE, 0),      // wrong dir on TX
            _ => (VTX_NF_TX_BUF_GPA, 10, 0, 0),                       // truncated < hdr+eth
        };
        let mut desc = [0u8; 16];
        desc[0..8].copy_from_slice(&addr.to_le_bytes());
        desc[8..12].copy_from_slice(&len.to_le_bytes());
        desc[12..14].copy_from_slice(&flags.to_le_bytes());
        desc[14..16].copy_from_slice(&next.to_le_bytes());
        assert!(mem_write(&ram, VTX_NF_TX_DESC_GPA, &desc));

        let head = if case % 13 == 0 { 99u16 } else { 0u16 }; // also probe OOB desc index
        assert!(mem_write(
            &ram,
            VTX_NF_TX_AVAIL_GPA + 4 + (tx_slot as u64) * 2,
            &head.to_le_bytes()
        ));
        tx_idx = tx_idx.wrapping_add(1);
        assert!(mem_write(
            &ram,
            VTX_NF_TX_AVAIL_GPA + 2,
            &tx_idx.to_le_bytes()
        ));
        let tx_res =
            net.process_tx_queue(|g, d| mem_read(&ram, g, d), |g, s| mem_write(&ram, g, s));
        assert_eq!(tx_res.frames_dequeued, 0);
        assert_eq!(tx_res.malformed, 1);

        // Adversarial RX chain (missing WRITE bit, too small, cyclic, indirect, OOB).
        let (r_addr, r_len, r_flags, r_next) = match case % 6 {
            0 => (VTX_NF_RX_BUF_GPA, 1526u32, 0u16, 0u16), // missing VIRTQ_DESC_F_WRITE
            1 => (VTX_NF_RX_BUF_GPA, 20, VIRTQ_DESC_F_WRITE, 0), // buffer too small
            2 => (
                VTX_NF_RX_BUF_GPA,
                64,
                VIRTQ_DESC_F_WRITE | VIRTQ_DESC_F_NEXT,
                0,
            ), // self-cycle
            3 => (
                VTX_NF_RX_BUF_GPA,
                1526,
                VIRTQ_DESC_F_WRITE | VIRTQ_DESC_F_INDIRECT,
                0,
            ),
            4 => (0xFFFF_0000, 1526, VIRTQ_DESC_F_WRITE, 0), // OOB GPA
            _ => (u64::MAX - 4, 1526, VIRTQ_DESC_F_WRITE, 0), // wrap
        };
        let mut rdesc = [0u8; 16];
        rdesc[0..8].copy_from_slice(&r_addr.to_le_bytes());
        rdesc[8..12].copy_from_slice(&r_len.to_le_bytes());
        rdesc[12..14].copy_from_slice(&r_flags.to_le_bytes());
        rdesc[14..16].copy_from_slice(&r_next.to_le_bytes());
        assert!(mem_write(&ram, VTX_NF_RX_DESC_GPA, &rdesc));
        assert!(mem_write(
            &ram,
            VTX_NF_RX_AVAIL_GPA + 4 + (rx_slot as u64) * 2,
            &head.to_le_bytes()
        ));
        rx_idx = rx_idx.wrapping_add(1);
        assert!(mem_write(
            &ram,
            VTX_NF_RX_AVAIL_GPA + 2,
            &rx_idx.to_le_bytes()
        ));
        assert_eq!(
            net.inject_rx_frame(
                &sample_eth,
                |g, d| mem_read(&ram, g, d),
                |g, s| mem_write(&ram, g, s)
            ),
            VtxVirtioNetRxStatus::MalformedRxChain
        );
    }

    assert_eq!(net.stats().tx_malformed, 128);
    assert_eq!(net.stats().rx_malformed, 128);
    assert_eq!(net.stats().tx_frames_ok, 0);
    assert_eq!(net.stats().rx_frames_ok, 0);
}

#[test]
fn framebuffer_bounds_crc32_crnvtxn1_tamper_and_probe_mmio_decode() {
    // 1. Framebuffer validation + deterministic 64x32 RGBA8888 present CRC32.
    let mut fb = VtxGuestFramebuffer::new(VTX_FB_MMIO_GPA);
    assert_eq!(fb.mmio_read(FB_REG_MAGIC), VTX_FB_MAGIC);
    assert_eq!(fb.mmio_read(FB_REG_VERSION), VTX_FB_VERSION);
    assert_eq!(fb.mmio_read(FB_REG_FORMAT), VTX_FB_FORMAT_RGBA8888);

    let (expected_pixels, expected_crc, expected_nonzero) = build_expected_probe_fb_surface();
    assert_eq!(
        expected_pixels.len(),
        (VTX_FB_PROBE_STRIDE * VTX_FB_PROBE_HEIGHT) as usize
    );
    assert_eq!(expected_nonzero, VTX_FB_PROBE_WIDTH * VTX_FB_PROBE_HEIGHT);

    let ram = RefCell::new(vec![0u8; VTX_NF_RAM_BYTES]);
    assert!(mem_write(&ram, VTX_NF_FB_GPA, &expected_pixels));

    // Reject invalid dimensions, invalid stride, OOB dirty rect, and OOB GPA fail-closed.
    assert!(matches!(
        fb.present(|g, d| mem_read(&ram, g, d)),
        Err(VtxFbError::InvalidDimensions { .. })
    ));
    fb.mmio_write(FB_REG_WIDTH, VTX_FB_PROBE_WIDTH);
    fb.mmio_write(FB_REG_HEIGHT, VTX_FB_PROBE_HEIGHT);
    fb.mmio_write(FB_REG_STRIDE, VTX_FB_PROBE_STRIDE - 4);
    assert!(matches!(
        fb.present(|g, d| mem_read(&ram, g, d)),
        Err(VtxFbError::InvalidStride { .. })
    ));
    fb.mmio_write(FB_REG_STRIDE, VTX_FB_PROBE_STRIDE);
    fb.mmio_write(FB_REG_GPA_LO, 0xFFFF_0000);
    fb.mmio_write(FB_REG_GPA_HI, 0);
    assert!(matches!(
        fb.present(|g, d| mem_read(&ram, g, d)),
        Err(VtxFbError::GuestReadFailed(_))
    ));
    fb.mmio_write(FB_REG_GPA_LO, VTX_NF_FB_GPA as u32);
    fb.mmio_write(FB_REG_DIRTY_XY, 0);
    fb.mmio_write(FB_REG_DIRTY_WH, ((VTX_FB_PROBE_HEIGHT + 1) << 16) | 16);
    assert_eq!(
        fb.present(|g, d| mem_read(&ram, g, d)),
        Err(VtxFbError::InvalidDirtyRect)
    );
    assert_eq!(fb.present_seq(), 0);
    assert_eq!(fb.rejected_presents(), 4);

    // Valid present updates sequence, CRC32, and non-zero pixel count.
    fb.mmio_write(
        FB_REG_DIRTY_WH,
        (VTX_FB_PROBE_HEIGHT << 16) | VTX_FB_PROBE_WIDTH,
    );
    assert!(fb.mmio_write(FB_REG_PRESENT_BELL, 1));
    let info = fb
        .present(|g, d| mem_read(&ram, g, d))
        .expect("valid framebuffer present");
    assert_eq!(info.seq, 1);
    assert_eq!(info.crc32, expected_crc);
    assert_eq!(info.nonzero_pixels, expected_nonzero);
    assert_eq!(fb.mmio_read(FB_REG_PRESENT_SEQ), 1);
    assert_eq!(fb.mmio_read(FB_REG_LAST_CRC32), expected_crc);
    assert_eq!(fb.mmio_read(FB_REG_LAST_NONZERO_PIXELS), expected_nonzero);

    // 2. CRNVTXN1 VirtIO-Net snapshot round-trip + every-byte CRC32 tamper detection.
    let (net, _) = setup_ready_net();
    let snap = net.capture_snapshot();
    let encoded = snap.encode();
    assert_eq!(&encoded[0..8], &VTX_NET_SNAPSHOT_MAGIC);
    assert_eq!(
        u32::from_le_bytes(encoded[8..12].try_into().unwrap()),
        VTX_NET_SNAPSHOT_VERSION
    );
    let decoded = VtxVirtioNetSnapshot::decode(&encoded).expect("valid CRNVTXN1 decode");
    assert_eq!(decoded, snap);

    let mut restored = VtxVirtioNet::new(0, 0, [0; 6]);
    restored.restore_snapshot(&decoded);
    assert_eq!(restored.capture_snapshot(), snap);

    for idx in 0..encoded.len() {
        let mut tampered = encoded.clone();
        tampered[idx] ^= 0x01;
        assert!(
            VtxVirtioNetSnapshot::decode(&tampered).is_err(),
            "CRNVTXN1 byte flip at {idx} was not rejected"
        );
    }
    assert_eq!(
        VtxVirtioNetSnapshot::decode(&encoded[..12]),
        Err(VtxVirtioNetSnapshotError::TooShort)
    );

    // 3. Verify probe RAM population, IDT gate, and decode of MMIO instructions in ISR & probe.
    {
        let mut ram_guard = ram.borrow_mut();
        populate_vtx_net_fb_probe_ram(&mut ram_guard).expect("populate net+fb probe RAM");
        let code = build_vtx_net_fb_guest_code();
        assert_eq!(
            &ram_guard[VTX_NF_CODE_GPA as usize..VTX_NF_CODE_GPA as usize + code.len()],
            code.as_slice()
        );
        assert_eq!(
            &ram_guard[VTX_NF_ISR_GPA as usize..VTX_NF_ISR_GPA as usize + VTX_NF_ISR_CODE.len()],
            VTX_NF_ISR_CODE
        );
        // ISR MMIO writes (`[rax] = 1` at offset 6, `[rax] = 0` at offset 25) must decode cleanly.
        let isr_ack = decode_mmio_insn(&VTX_NF_ISR_CODE[6..]).expect("ISR InterruptAck decode");
        assert!(isr_ack.is_write && isr_ack.imm == Some(1) && isr_ack.insn_len == 6);
        let isr_eoi = decode_mmio_insn(&VTX_NF_ISR_CODE[25..]).expect("ISR LAPIC EOI decode");
        assert!(isr_eoi.is_write && isr_eoi.imm == Some(0) && isr_eoi.insn_len == 6);

        // First MMIO read `[rbx]` at offset 5 in guest code must decode cleanly.
        let rd_magic = decode_mmio_insn(&code[5..]).expect("probe Magic MMIO read decode");
        assert!(!rd_magic.is_write && rd_magic.insn_len == 2);
    }
}
