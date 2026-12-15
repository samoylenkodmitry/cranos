use cranos_runtime::surface::Binding;
use cranos_runtime::usb_ncm::{
    decode_ntb16, encode_ntb16, parse_mac_utf16le, parse_ncm_config, NcmError, NtbParams,
    UsbNetBridge, DEFAULT_NTB_SIZE, MAX_QUEUED_FRAMES, MAX_TX_QUEUED_FRAMES,
};

/// Realistic composite USB 3.0 configuration descriptor modeled after Meta Quest 3 (`2833:5018`):
/// CDC-NCM communication interface 0 + CDC Data interface 1 (alt 0 idle, alt 1 Bulk IN/OUT + SS
/// companion burst descriptors) + trailing ADB vendor interface 2.
fn quest3_ncm_plus_adb_config_descriptor() -> Vec<u8> {
    let mut cfg = Vec::new();
    // Configuration descriptor (9 bytes) — total length filled at end.
    cfg.extend_from_slice(&[9, 2, 0, 0, 3, 1, 0, 0xC0, 0]);
    // Interface Association Descriptor for CDC-NCM (8 bytes)
    cfg.extend_from_slice(&[8, 0x0B, 0, 2, 0x02, 0x0D, 0x00, 0]);
    // Interface 0, alt 0: CDC-NCM Comm (0x02/0x0D/0x00)
    cfg.extend_from_slice(&[9, 4, 0, 0, 1, 0x02, 0x0D, 0x00, 0]);
    // CDC Header Functional Descriptor
    cfg.extend_from_slice(&[5, 0x24, 0x00, 0x10, 0x01]);
    // CDC Union Functional Descriptor: master=0, slave=1
    cfg.extend_from_slice(&[5, 0x24, 0x06, 0, 1]);
    // CDC Ethernet Networking Functional Descriptor: iMACAddress=5, wMaxSegmentSize=1514
    cfg.extend_from_slice(&[13, 0x24, 0x0F, 5, 0, 0, 0, 0, 0xEA, 0x05, 0, 0, 0]);
    // CDC NCM Functional Descriptor (version 1.0)
    cfg.extend_from_slice(&[6, 0x24, 0x1A, 0x00, 0x01, 0x1F]);
    // Interrupt IN endpoint on Comm interface (ignored for bulk data)
    cfg.extend_from_slice(&[7, 5, 0x81, 0x03, 16, 0, 9]);
    cfg.extend_from_slice(&[6, 0x30, 0, 0, 16, 0]);
    // Interface 1, alt 0: CDC Data (0x0A), 0 endpoints (idle)
    cfg.extend_from_slice(&[9, 4, 1, 0, 0, 0x0A, 0x00, 0x01, 0]);
    // Interface 1, alt 1: CDC Data (0x0A), Bulk IN 0x82 (1024B, burst 15) + Bulk OUT 0x01 (1024B, burst 7)
    cfg.extend_from_slice(&[9, 4, 1, 1, 2, 0x0A, 0x00, 0x01, 0]);
    cfg.extend_from_slice(&[7, 5, 0x82, 0x02, 0x00, 0x04, 0]);
    cfg.extend_from_slice(&[6, 0x30, 15, 0, 0, 0]);
    cfg.extend_from_slice(&[7, 5, 0x01, 0x02, 0x00, 0x04, 0]);
    cfg.extend_from_slice(&[6, 0x30, 7, 0, 0, 0]);
    // Interface 2, alt 0: ADB vendor-specific (0xFF/0x42/0x01) — must not confuse NCM parser
    cfg.extend_from_slice(&[9, 4, 2, 0, 2, 0xFF, 0x42, 0x01, 0]);
    cfg.extend_from_slice(&[7, 5, 0x83, 0x02, 0x00, 0x04, 0]);
    cfg.extend_from_slice(&[7, 5, 0x02, 0x02, 0x00, 0x04, 0]);

    let total = cfg.len() as u16;
    cfg[2..4].copy_from_slice(&total.to_le_bytes());
    cfg
}

#[test]
fn parses_composite_quest3_cdc_ncm_descriptor_and_mac_string() {
    let cfg = quest3_ncm_plus_adb_config_descriptor();
    let ncm = parse_ncm_config(&cfg).expect("must detect CDC-NCM inside composite descriptor");
    assert_eq!(ncm.comm_iface, 0);
    assert_eq!(ncm.data_iface, 1);
    assert_eq!(ncm.data_alt, 1);
    assert_eq!(ncm.bulk_in_ep, 0x82);
    assert_eq!(ncm.bulk_in_mps, 1024);
    assert_eq!(ncm.bulk_in_burst, 15);
    assert_eq!(ncm.bulk_out_ep, 0x01);
    assert_eq!(ncm.bulk_out_mps, 1024);
    assert_eq!(ncm.bulk_out_burst, 7);
    assert_eq!(ncm.mac_string_idx, 5);
    assert_eq!(ncm.max_segment_size, 1514);

    // UTF-16LE USB string descriptor for "02a1B2c3D4e5"
    let mut sdesc = vec![26u8, 3];
    for ch in "02a1B2c3D4e5".encode_utf16() {
        sdesc.extend_from_slice(&ch.to_le_bytes());
    }
    assert_eq!(
        parse_mac_utf16le(&sdesc),
        Some([0x02, 0xA1, 0xB2, 0xC3, 0xD4, 0xE5])
    );
    assert_eq!(parse_mac_utf16le(&[4, 3, b'0', 0]), None);
}

#[test]
fn ntb16_round_trips_multi_frame_ipv6_with_alignment_divisor_and_short_packet_padding() {
    let mut raw_params = [0u8; 28];
    raw_params[0..2].copy_from_slice(&28u16.to_le_bytes());
    raw_params[2..4].copy_from_slice(&0x0001u16.to_le_bytes()); // NTB16 supported
    raw_params[4..8].copy_from_slice(&16384u32.to_le_bytes()); // in_max
    raw_params[16..20].copy_from_slice(&16384u32.to_le_bytes()); // out_max
    raw_params[20..22].copy_from_slice(&8u16.to_le_bytes()); // divisor = 8
    raw_params[22..24].copy_from_slice(&2u16.to_le_bytes()); // remainder = 2 (IP aligned on +14)
    raw_params[24..26].copy_from_slice(&8u16.to_le_bytes()); // ndp_alignment = 8
    raw_params[26..28].copy_from_slice(&16u16.to_le_bytes()); // max datagrams
    let params = NtbParams::parse(&raw_params).expect("valid NTB params");
    assert!(!params.supports_ntb32);
    assert_eq!(params.negotiated_in_size(DEFAULT_NTB_SIZE), 16384);

    // Two synthetic IPv6 Ethernet frames (ethertype 0x86DD).
    let mut f1 = vec![0x33, 0x33, 0x00, 0x00, 0x00, 0x01, 0x02, 0x11, 0x22, 0x33, 0x44, 0x55, 0x86, 0xDD];
    f1.extend_from_slice(&[0x60; 80]);
    let mut f2 = vec![0x02, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0x02, 0x11, 0x22, 0x33, 0x44, 0x55, 0x86, 0xDD];
    f2.extend_from_slice(&[0x5A; 1400]);

    let mut buf = vec![0u8; DEFAULT_NTB_SIZE];
    let n = encode_ntb16(&[&f1, &f2], 42, &params, 1024, &mut buf).expect("encode_ntb16");
    assert_ne!(n % 1024, 0, "short-packet padding must avoid exact MPS multiple");

    // Verify NDP alignment and payload divisor/remainder invariants directly on wire bytes.
    let ndp_idx = u16::from_le_bytes([buf[10], buf[11]]) as usize;
    assert_eq!(ndp_idx % 8, 0);
    let dg0_idx = u16::from_le_bytes([buf[ndp_idx + 8], buf[ndp_idx + 9]]) as usize;
    let dg1_idx = u16::from_le_bytes([buf[ndp_idx + 12], buf[ndp_idx + 13]]) as usize;
    assert_eq!(dg0_idx % 8, 2);
    assert_eq!(dg1_idx % 8, 2);

    let mut out = Vec::new();
    let count = decode_ntb16(&buf[..n], |frame| out.push(frame.to_vec())).expect("decode_ntb16");
    assert_eq!(count, 2);
    assert_eq!(out, vec![f1, f2]);
}

#[test]
fn ntb16_decoder_rejects_malformed_cyclic_and_oob_inputs() {
    assert_eq!(decode_ntb16(&[0; 8], |_| {}), Err(NcmError::Truncated));

    let mut bad_sig = [0u8; 32];
    bad_sig[0..4].copy_from_slice(b"XXXX");
    assert_eq!(decode_ntb16(&bad_sig, |_| {}), Err(NcmError::BadNthSignature));

    // Cyclic NDP chain pointing back to itself at offset 12.
    let mut cyclic = [0u8; 32];
    cyclic[0..4].copy_from_slice(b"NCMH");
    cyclic[4..6].copy_from_slice(&12u16.to_le_bytes());
    cyclic[8..10].copy_from_slice(&32u16.to_le_bytes());
    cyclic[10..12].copy_from_slice(&12u16.to_le_bytes());
    cyclic[12..16].copy_from_slice(b"NCM0");
    cyclic[16..18].copy_from_slice(&16u16.to_le_bytes());
    cyclic[18..20].copy_from_slice(&12u16.to_le_bytes()); // self-loop!
    assert_eq!(decode_ntb16(&cyclic, |_| {}), Err(NcmError::NdpChainTooDeep));

    // Out-of-bounds datagram pointer.
    let mut oob = [0u8; 32];
    oob[0..4].copy_from_slice(b"NCMH");
    oob[4..6].copy_from_slice(&12u16.to_le_bytes());
    oob[8..10].copy_from_slice(&32u16.to_le_bytes());
    oob[10..12].copy_from_slice(&12u16.to_le_bytes());
    oob[12..16].copy_from_slice(b"NCM0");
    oob[16..18].copy_from_slice(&16u16.to_le_bytes());
    oob[20..22].copy_from_slice(&28u16.to_le_bytes());
    oob[22..24].copy_from_slice(&64u16.to_le_bytes()); // past block_len=32
    assert_eq!(decode_ntb16(&oob, |_| {}), Err(NcmError::DatagramOutOfBounds));
}

#[test]
fn usb_net_bridge_enforces_single_vr_lease_and_clears_on_detach() {
    let mut bridge = UsbNetBridge::new();
    let vr = Binding { instance: 1, surface: 1 };
    let other = Binding { instance: 2, surface: 1 };

    assert!(bridge.open_lease(vr));
    assert!(!bridge.open_lease(other), "second guest must not steal USB net lease");
    assert_eq!(bridge.guest_recv(other, &mut [0u8; 64]), None);
    assert_eq!(bridge.guest_send(other, &[0u8; 64]), None);

    // Link down drops outbound sends safely while keeping lease authorized (Some(0), not None).
    assert_eq!(bridge.guest_send(vr, &[0u8; 64]), Some(0));

    bridge.attach_device(0x2833, 0x5018, [0x02, 0x11, 0x22, 0x33, 0x44, 0x55]);
    let eth = vec![0xFFu8; 64];
    bridge.push_from_usb(&eth);
    assert!(bridge.guest_readable(vr));
    assert!(!bridge.guest_readable(other));

    let mut rx_buf = [0u8; 128];
    assert_eq!(bridge.guest_recv(vr, &mut rx_buf), Some(64));
    assert_eq!(&rx_buf[..64], eth.as_slice());

    assert_eq!(bridge.guest_send(vr, &eth), Some(64));
    assert_eq!(bridge.pop_for_usb(), Some(eth));

    let st = bridge.stats();
    assert!(st.link_up && st.leased);
    assert_eq!((st.vendor, st.product), (0x2833, 0x5018));
    assert_eq!((st.rx_frames, st.tx_frames), (1, 1));

    bridge.detach_device();
    assert!(!bridge.stats().link_up);
    bridge.release_lease(vr);
    assert!(!bridge.stats().leased);
}

#[test]
fn bridge_batches_multiple_frames_into_ntb16_within_budget() {
    let mut bridge = UsbNetBridge::new();
    let vr_guest = Binding {
        instance: 7,
        surface: 1,
    };
    assert!(bridge.open_lease(vr_guest));
    bridge.attach_device(0x2833, 0x5018, [0x02, 0x11, 0x22, 0x33, 0x44, 0x55]);

    let f1 = vec![0x11u8; 900];
    let f2 = vec![0x22u8; 900];
    let f3 = vec![0x33u8; 900];
    assert_eq!(bridge.guest_send(vr_guest, &f1), Some(900));
    assert_eq!(bridge.guest_send(vr_guest, &f2), Some(900));
    assert_eq!(bridge.guest_send(vr_guest, &f3), Some(900));

    let params = NtbParams {
        supports_ntb32: false,
        in_max_size: 2048,
        out_max_size: 2048,
        out_divisor: 4,
        out_payload_remainder: 0,
        out_ndp_alignment: 4,
        out_max_datagrams: 8,
    };
    let mut ntb = vec![0u8; 2048];
    let n1 = bridge
        .encode_next_ntb16(1, &params, 512, &mut ntb)
        .expect("first batch fits f1+f2");
    let mut decoded = Vec::new();
    decode_ntb16(&ntb[..n1], |f| decoded.push(f.to_vec())).expect("valid ntb1");
    assert_eq!(decoded, vec![f1, f2]);
    assert!(bridge.has_tx_pending());

    let n2 = bridge
        .encode_next_ntb16(2, &params, 512, &mut ntb)
        .expect("second batch fits f3");
    decoded.clear();
    decode_ntb16(&ntb[..n2], |f| decoded.push(f.to_vec())).expect("valid ntb2");
    assert_eq!(decoded, vec![f3]);
    assert!(!bridge.has_tx_pending());
    assert!(bridge.encode_next_ntb16(3, &params, 512, &mut ntb).is_none());
}

#[test]
fn bridge_absorbs_idr_burst_in_order_and_bounds_tx_rx_separately() {
    let mut bridge = UsbNetBridge::new();
    let vr_guest = Binding {
        instance: 9,
        surface: 2,
    };
    let other_guest = Binding {
        instance: 10,
        surface: 3,
    };
    assert!(bridge.open_lease(vr_guest));
    bridge.attach_device(0x2833, 0x5018, [0x02, 0x11, 0x22, 0x33, 0x44, 0x55]);

    // RX stays capped at MAX_QUEUED_FRAMES (128) independently of TX burst capacity.
    for seq in 0..(MAX_QUEUED_FRAMES + 2) {
        let mut rx = vec![0xA0u8; 64];
        rx[0..2].copy_from_slice(&(seq as u16).to_le_bytes());
        bridge.push_from_usb(&rx);
    }
    assert_eq!(bridge.stats().rx_frames, MAX_QUEUED_FRAMES as u64);
    assert_eq!(bridge.stats().rx_dropped, 2);

    // TX absorbs a 256-frame IDR burst in strict FIFO order without dropping, then
    // bounds overflow cleanly at MAX_TX_QUEUED_FRAMES while separating queue drops
    // from invalid-size drops.
    assert_eq!(bridge.guest_send(vr_guest, &[0u8; 4]), Some(0));
    assert_eq!(bridge.stats().tx_dropped, 1);
    assert_eq!(bridge.stats().tx_queue_drops, 0);

    for seq in 0..MAX_TX_QUEUED_FRAMES {
        let mut frame = vec![0x5Au8; 64];
        frame[0..2].copy_from_slice(&(seq as u16).to_le_bytes());
        assert_eq!(bridge.guest_send(vr_guest, &frame), Some(frame.len()));
    }
    assert_eq!(bridge.stats().tx_frames, MAX_TX_QUEUED_FRAMES as u64);
    assert_eq!(bridge.stats().tx_peak_queued, MAX_TX_QUEUED_FRAMES);
    assert_eq!(bridge.stats().tx_queue_drops, 0);

    // Overflow increments both tx_dropped and tx_queue_drops.
    assert_eq!(bridge.guest_send(vr_guest, &[0x5Au8; 64]), Some(0));
    assert_eq!(bridge.stats().tx_dropped, 2);
    assert_eq!(bridge.stats().tx_queue_drops, 1);

    // Verify FIFO order across the first 256 burst packets.
    for seq in 0..256usize {
        let popped = bridge.pop_for_usb().expect("queued burst frame");
        assert_eq!(u16::from_le_bytes([popped[0], popped[1]]), seq as u16);
    }

    // Disconnect drains queued frames; owner handoff starts clean and rejects old owner.
    bridge.detach_device();
    assert!(!bridge.has_tx_pending());
    bridge.release_lease(vr_guest);
    assert_eq!(bridge.guest_send(vr_guest, &[0x5Au8; 64]), None);
    assert!(bridge.open_lease(other_guest));
    bridge.attach_device(0x2833, 0x5018, [0x02, 0x11, 0x22, 0x33, 0x44, 0x55]);
    assert!(!bridge.guest_readable(other_guest));
    assert!(!bridge.has_tx_pending());
    assert_eq!(bridge.stats().tx_peak_queued, 0);
}
