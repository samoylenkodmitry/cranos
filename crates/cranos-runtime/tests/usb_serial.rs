use cranos_runtime::driver_sdk::{
    DriverCapability, GrantHandle, GrantTable, USB_MAX_BULK_LEN, USB_MAX_CONTROL_LEN,
    UsbEndpointDesc, UsbInterfaceDesc, validate_usb_control_setup,
};
use cranos_runtime::driver_service::{RestartDecision, ServiceRunState};
use cranos_runtime::usb_generic::parse_generic_usb_config;
use cranos_runtime::usb_serial::{
    CDC_FD_UNION, FtdiVariant, LineCoding, MediatedSerialHost, ModemLines, Parity,
    SERIAL_DESC_CS_INTERFACE, SERIAL_MAX_CONFIG_BYTES, SERIAL_MIN_RING_BYTES, SerialChipset,
    SerialDriver, SerialDriverSupervisor, SerialError, SerialLeaseId, SerialLeasePool,
    SerialReplayDevice, SerialReplayStep, SerialWatchdogOutcome, StopBits, SupervisedSerialDevice,
    USB_PID_CP2102, USB_PID_CP2105, USB_PID_FTDI_FT232H, USB_PID_FTDI_FT232R, USB_PID_FTDI_FT2232,
    USB_VID_FTDI, USB_VID_SILABS, build_serial_config_descriptor, cdc_decode_line_coding,
    cdc_set_control_line_state, cdc_set_line_coding, cp210x_decode_line_ctl, cp210x_ifc_enable,
    cp210x_set_baudrate, cp210x_set_line_ctl, cp210x_set_mhs,
    discover_serial_ports_from_interfaces, ftdi_decode_baud_rate, ftdi_decode_rx_packet,
    ftdi_encode_rx_packet, ftdi_reset_setup, ftdi_set_baudrate, ftdi_set_data, ftdi_set_modem_ctrl,
    parse_usb_serial_config, run_serial_selftest,
};
use cranos_runtime::worker::{EACCES, EINVAL, ENODEV};

fn make_raw_usb_config(b_num_interfaces: u8, body: &[u8]) -> Vec<u8> {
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

#[test]
fn descriptor_parsing_and_generic_usb_eligibility_for_cdc_ftdi_and_cp210x() {
    // 1. CDC-ACM single and dual-port (with Union functional descriptors).
    let cdc_1 = build_serial_config_descriptor(SerialChipset::CdcAcm, 1, 64, 64);
    assert!(parse_generic_usb_config(&cdc_1, cdc_1.len(), 0x02, 0x2341, 0x0043).is_some());
    let parsed_cdc = parse_usb_serial_config(0x2341, 0x0043, &cdc_1).expect("CDC-ACM 1 port");
    assert_eq!(parsed_cdc.ports.len(), 1);
    assert_eq!(parsed_cdc.ports[0].chipset, SerialChipset::CdcAcm);
    assert_eq!(parsed_cdc.ports[0].control_interface, 0);
    assert_eq!(parsed_cdc.ports[0].data_interface, 1);
    assert_eq!(parsed_cdc.ports[0].bulk_in.ep_addr, 0x82);
    assert_eq!(parsed_cdc.ports[0].bulk_out.ep_addr, 0x02);
    assert!(parsed_cdc.ports[0].interrupt_in.is_some());
    assert!(parsed_cdc.ports[0].union_verified);

    let cdc_2 = build_serial_config_descriptor(SerialChipset::CdcAcm, 2, 512, 512);
    assert!(parse_generic_usb_config(&cdc_2, cdc_2.len(), 0xEF, 0x1D6B, 0x0104).is_some());
    let parsed_cdc2 = parse_usb_serial_config(0x1D6B, 0x0104, &cdc_2).expect("CDC-ACM 2 ports");
    assert_eq!(parsed_cdc2.ports.len(), 2);
    assert_eq!(parsed_cdc2.ports[1].control_interface, 2);
    assert_eq!(parsed_cdc2.ports[1].data_interface, 3);
    assert!(parsed_cdc2.ports[1].union_verified);

    // 2. FTDI FT232R (64B MPS), FT232H (512B MPS), FT2232 (dual port).
    let ftdi_r =
        build_serial_config_descriptor(SerialChipset::Ftdi(FtdiVariant::Ft232r), 1, 64, 64);
    assert!(
        parse_generic_usb_config(&ftdi_r, ftdi_r.len(), 0, USB_VID_FTDI, USB_PID_FTDI_FT232R)
            .is_some()
    );
    let p_r = parse_usb_serial_config(USB_VID_FTDI, USB_PID_FTDI_FT232R, &ftdi_r).unwrap();
    assert_eq!(
        p_r.ports[0].chipset,
        SerialChipset::Ftdi(FtdiVariant::Ft232r)
    );

    let ftdi_h =
        build_serial_config_descriptor(SerialChipset::Ftdi(FtdiVariant::Ft232h), 1, 512, 512);
    let p_h = parse_usb_serial_config(USB_VID_FTDI, USB_PID_FTDI_FT232H, &ftdi_h).unwrap();
    assert_eq!(
        p_h.ports[0].chipset,
        SerialChipset::Ftdi(FtdiVariant::Ft232h)
    );
    assert_eq!(p_h.ports[0].bulk_in.max_packet_size, 512);

    let ft2232 =
        build_serial_config_descriptor(SerialChipset::Ftdi(FtdiVariant::Ft2232), 2, 512, 512);
    let p_2232 = parse_usb_serial_config(USB_VID_FTDI, USB_PID_FTDI_FT2232, &ft2232).unwrap();
    assert_eq!(p_2232.ports.len(), 2);
    assert_eq!(p_2232.ports[0].data_interface, 0);
    assert_eq!(p_2232.ports[1].data_interface, 1);

    // 3. CP2102 single port and CP2105 dual port.
    let cp_1 = build_serial_config_descriptor(SerialChipset::Cp210x, 1, 64, 64);
    assert!(
        parse_generic_usb_config(&cp_1, cp_1.len(), 0, USB_VID_SILABS, USB_PID_CP2102).is_some()
    );
    let cp_2 = build_serial_config_descriptor(SerialChipset::Cp210x, 2, 64, 64);
    let p_cp2 = parse_usb_serial_config(USB_VID_SILABS, USB_PID_CP2105, &cp_2).unwrap();
    assert_eq!(p_cp2.ports.len(), 2);
    assert_eq!(p_cp2.ports[0].chipset, SerialChipset::Cp210x);

    // 4. Interface-summary discovery matches xHCI GenericUsbSummary path.
    let ifaces = vec![
        UsbInterfaceDesc {
            vendor_id: 0x2341,
            product_id: 0x0043,
            interface: 0,
            class: 0x02,
            subclass: 0x02,
            protocol: 0x01,
            speed: 2,
            device_interface_count: 2,
            endpoints: Vec::new(),
        },
        UsbInterfaceDesc {
            vendor_id: 0x2341,
            product_id: 0x0043,
            interface: 1,
            class: 0x0A,
            subclass: 0,
            protocol: 0,
            speed: 2,
            device_interface_count: 2,
            endpoints: vec![
                UsbEndpointDesc {
                    ep_addr: 0x82,
                    attrs: 2,
                    mps: 64,
                    burst: 0,
                    interval: 0,
                },
                UsbEndpointDesc {
                    ep_addr: 0x02,
                    attrs: 2,
                    mps: 64,
                    burst: 0,
                    interval: 0,
                },
            ],
        },
    ];
    let disc = discover_serial_ports_from_interfaces(0x2341, 0x0043, &ifaces).unwrap();
    assert_eq!(disc.ports[0].control_interface, 0);
    assert_eq!(disc.ports[0].data_interface, 1);

    // 5. Reject malformed, truncated, oversized MPS, missing EP, reserved class, and bad CDC Union.
    assert!(matches!(
        parse_usb_serial_config(0, 0x6001, &ftdi_r),
        Err(SerialError::MalformedDescriptor(_))
    ));
    assert!(matches!(
        parse_usb_serial_config(0x2341, 0x0043, &cdc_1[..cdc_1.len() - 3]),
        Err(SerialError::MalformedDescriptor(_))
    ));
    assert!(matches!(
        parse_usb_serial_config(0x2341, 0x0043, &vec![0u8; SERIAL_MAX_CONFIG_BYTES + 1]),
        Err(SerialError::MalformedDescriptor(_))
    ));

    let bad_mps_lo = build_serial_config_descriptor(SerialChipset::Cp210x, 1, 4, 64);
    assert_eq!(
        parse_usb_serial_config(USB_VID_SILABS, USB_PID_CP2102, &bad_mps_lo),
        Err(SerialError::InvalidEndpointSize(4))
    );
    let bad_mps_hi = build_serial_config_descriptor(SerialChipset::Cp210x, 1, 1024, 64);
    assert_eq!(
        parse_usb_serial_config(USB_VID_SILABS, USB_PID_CP2102, &bad_mps_hi),
        Err(SerialError::InvalidEndpointSize(1024))
    );

    // Broken CDC Union pointing subordinate to missing interface 9.
    let mut bad_union = cdc_1.clone();
    let union_pos = bad_union
        .windows(4)
        .position(|w| w == [5, SERIAL_DESC_CS_INTERFACE, CDC_FD_UNION, 0])
        .unwrap();
    bad_union[union_pos + 4] = 9;
    assert!(matches!(
        parse_usb_serial_config(0x2341, 0x0043, &bad_union),
        Err(SerialError::MalformedDescriptor(_))
    ));

    // Vendor device missing Bulk OUT endpoint fails with MissingBulkEndpoint.
    let missing_out = make_raw_usb_config(
        1,
        &[
            9, 4, 0, 0, 1, 0xFF, 0, 0, 0, // vendor interface
            7, 5, 0x81, 2, 64, 0, 0, // only Bulk IN
        ],
    );
    assert_eq!(
        parse_usb_serial_config(USB_VID_FTDI, USB_PID_FTDI_FT232R, &missing_out),
        Err(SerialError::MissingBulkEndpoint)
    );

    // Reserved ADB interface fails with UnsupportedDevice.
    let adb_cfg = make_raw_usb_config(
        1,
        &[
            9, 4, 0, 0, 2, 0xFF, 0x42, 0x01, 0, 7, 5, 0x81, 2, 64, 0, 0, 7, 5, 0x01, 2, 64, 0, 0,
        ],
    );
    assert_eq!(
        parse_usb_serial_config(0x18D1, 0x4EE7, &adb_cfg),
        Err(SerialError::UnsupportedDevice)
    );
}

#[test]
fn line_coding_control_packets_and_protocol_codecs_verify_exact_wire_encodings() {
    // 1. CDC-ACM LINE_CODING + SET_CONTROL_LINE_STATE exact wire layout.
    let coding = LineCoding {
        baud_rate: 921_600,
        data_bits: 7,
        parity: Parity::Even,
        stop_bits: StopBits::Two,
        modem: ModemLines {
            dtr: true,
            rts: false,
        },
    };
    let op = cdc_set_line_coding(2, &coding).unwrap();
    assert_eq!(op.setup, [0x21, 0x20, 0, 0, 2, 0, 7, 0]);
    let decoded = cdc_decode_line_coding(&op.data_out, coding.modem).unwrap();
    assert_eq!(decoded, coding);
    let modem_op = cdc_set_control_line_state(2, coding.modem);
    assert_eq!(modem_op.setup, [0x21, 0x22, 1, 0, 2, 0, 0, 0]);

    // 2. FTDI FT232R & FT232H baud divisor accuracy + 2-byte status packet framing.
    for (variant, bauds) in [
        (
            FtdiVariant::Ft232r,
            &[300u32, 9600, 115_200, 921_600, 1_500_000, 3_000_000][..],
        ),
        (
            FtdiVariant::Ft232h,
            &[300u32, 9600, 115_200, 921_600, 1_500_000, 3_000_000][..],
        ),
    ] {
        for &baud in bauds {
            let op = ftdi_set_baudrate(variant, 0, baud).unwrap();
            assert_eq!(op.setup[0], 0x40);
            assert_eq!(op.setup[1], 0x03);
            let w_val = u16::from_le_bytes([op.setup[2], op.setup[3]]);
            let w_idx = u16::from_le_bytes([op.setup[4], op.setup[5]]);
            let actual = ftdi_decode_baud_rate(variant, w_val, w_idx, 0);
            let err_pct = ((actual as i64 - baud as i64).unsigned_abs() * 100) / baud as u64;
            assert!(
                err_pct <= 2,
                "{variant:?} baud {baud} decoded to {actual} (err={err_pct}%)"
            );
        }
    }
    assert_eq!(ftdi_reset_setup(0, 0).setup, [0x40, 0x00, 0, 0, 0, 0, 0, 0]);
    assert_eq!(
        ftdi_set_data(0, &coding).unwrap().setup,
        [0x40, 0x04, 7, 0x0A, 0, 0, 0, 0]
    );
    assert_eq!(
        ftdi_set_modem_ctrl(
            0,
            ModemLines {
                dtr: true,
                rts: true
            }
        )
        .setup,
        [0x40, 0x01, 0x03, 0x03, 0, 0, 0, 0]
    );
    let rx_wire = ftdi_encode_rx_packet(0x11, 0x60, b"UART!");
    assert_eq!(
        ftdi_decode_rx_packet(&rx_wire),
        Ok(((0x11, 0x60), &b"UART!"[..]))
    );
    assert!(matches!(
        ftdi_decode_rx_packet(&[0x01]),
        Err(SerialError::InvalidPayload(_))
    ));

    // 3. CP210x control packets.
    assert_eq!(
        cp210x_ifc_enable(0, true).setup,
        [0x41, 0x00, 1, 0, 0, 0, 0, 0]
    );
    let cp_baud = cp210x_set_baudrate(0, 230_400).unwrap();
    assert_eq!(cp_baud.setup, [0x41, 0x1E, 0, 0, 0, 0, 4, 0]);
    assert_eq!(cp_baud.data_out, 230_400u32.to_le_bytes().to_vec());
    let cp_ctl = cp210x_set_line_ctl(0, &coding).unwrap();
    let w_ctl = u16::from_le_bytes([cp_ctl.setup[2], cp_ctl.setup[3]]);
    assert_eq!(
        cp210x_decode_line_ctl(w_ctl),
        Ok((7, Parity::Even, StopBits::Two))
    );
    assert_eq!(
        cp210x_set_mhs(
            0,
            ModemLines {
                dtr: false,
                rts: true
            }
        )
        .setup,
        [0x41, 0x07, 0x02, 0x03, 0, 0, 0, 0]
    );

    // 4. Reject invalid line coding bounds.
    assert!(matches!(
        LineCoding {
            baud_rate: 299,
            ..Default::default()
        }
        .validate(),
        Err(SerialError::InvalidLineCoding(_))
    ));
    assert!(matches!(
        LineCoding {
            baud_rate: 3_000_001,
            ..Default::default()
        }
        .validate(),
        Err(SerialError::InvalidLineCoding(_))
    ));
    assert!(matches!(
        LineCoding {
            data_bits: 4,
            ..Default::default()
        }
        .validate(),
        Err(SerialError::InvalidLineCoding(_))
    ));
    assert!(matches!(
        LineCoding {
            stop_bits: StopBits::OnePointFive,
            data_bits: 8,
            ..Default::default()
        }
        .validate(),
        Err(SerialError::InvalidLineCoding(_))
    ));
    assert!(
        LineCoding {
            stop_bits: StopBits::OnePointFive,
            data_bits: 5,
            ..Default::default()
        }
        .validate()
        .is_ok()
    );
    assert!(matches!(
        LineCoding {
            data_bits: 6,
            ..Default::default()
        }
        .validate_for(SerialChipset::Ftdi(FtdiVariant::Ft232r)),
        Err(SerialError::InvalidLineCoding(_))
    ));
}

#[test]
fn bidirectional_tx_rx_loopback_framing_and_ring_backpressure() {
    let mut pool = SerialLeasePool::new(4).unwrap();

    // 1. FTDI FT232R with 256-byte ring: test ring wraparound + TX WouldBlock + RX backpressure + status prefix.
    let ftdi_cfg =
        build_serial_config_descriptor(SerialChipset::Ftdi(FtdiVariant::Ft232r), 1, 64, 64);
    let (mut dev, ctrl_h, data_h, _) =
        SerialReplayDevice::new(USB_VID_FTDI, USB_PID_FTDI_FT232R, 50, ftdi_cfg, 0).unwrap();
    dev.loopback_enabled = true;
    dev.ftdi_modem_status = 0x31;
    dev.ftdi_line_status = 0x62;

    let mut drv = SerialDriver::new(7, ctrl_h, data_h, 50);
    let coding = LineCoding::default();
    drv.start(&mut dev, coding, 0).unwrap();
    // FT232R 3 MHz base clock / 26 divisor yields 115,385 baud (0.16% of 115,200).
    assert_eq!(dev.configured_baud, Some(115_385));

    let lease_id = pool
        .open(
            7,
            700,
            50,
            dev.port.data_interface,
            SERIAL_MIN_RING_BYTES,
            coding,
        )
        .unwrap();

    // Saturate TX ring (256B capacity) to prove bounded fixed storage + explicit WouldBlock backpressure.
    let fill = vec![0x41u8; SERIAL_MIN_RING_BYTES];
    pool.write_tx_exact(lease_id, 700, &fill).unwrap();
    assert_eq!(
        pool.write_tx(lease_id, 700, b"Z"),
        Err(SerialError::WouldBlock)
    );
    assert_eq!(
        pool.write_tx_exact(lease_id, 700, b"Z"),
        Err(SerialError::WouldBlock)
    );

    // Pump 2 OUT chunks (128B) -> FTDI splits into 62+2+62+2 IN packets; all 128B fit cleanly.
    let batch1 = drv.pump_io(&mut dev, &mut pool, lease_id, 2, 4).unwrap();
    assert_eq!(batch1.tx_sent, 128);
    assert_eq!(batch1.rx_received, 128);
    assert_eq!(drv.hardware_status(), (0x31, 0x62));

    // Pump remaining 128B TX: RX ring hits backpressure once free space drops below 64B MPS
    // (128 + 62 + 2 + 62 = 254B buffered, 2B tail stays queued cleanly on the USB device).
    let batch2 = drv.pump_io(&mut dev, &mut pool, lease_id, 2, 4).unwrap();
    assert_eq!(batch2.tx_sent, 128);
    assert_eq!(batch2.rx_received, 126);

    // Enqueue extra TX -> pump TX cleanly while RX ring is nearly full; pump_io MUST hold RX back
    // via backpressure instead of calling usb_bulk_in and overflowing the RX ring!
    pool.write_tx_exact(lease_id, 700, b"BACKPRESSURE").unwrap();
    let batch3 = drv.pump_io(&mut dev, &mut pool, lease_id, 2, 2).unwrap();
    assert_eq!(batch3.tx_sent, 12);
    assert_eq!(batch3.rx_received, 0);
    let info_bp = pool.info(lease_id).unwrap();
    assert!(info_bp.tx_backpressure >= 2);
    assert!(info_bp.rx_backpressure >= 2);

    // Drain buffered 254B RX ring -> next pump pulls held 2B tail + "BACKPRESSURE" (14B) without loss.
    let mut rx_first = vec![0u8; 256];
    assert_eq!(pool.read_rx(lease_id, 700, &mut rx_first), Ok(254));
    assert_eq!(&rx_first[..254], &fill[..254]);
    let mut empty_rx = [0u8; 16];
    assert_eq!(
        pool.read_rx(lease_id, 700, &mut empty_rx),
        Err(SerialError::WouldBlock)
    );

    let batch4 = drv.pump_io(&mut dev, &mut pool, lease_id, 1, 4).unwrap();
    assert_eq!(batch4.rx_received, 14);
    let mut tail = [0u8; 32];
    let n_tail = pool.read_rx(lease_id, 700, &mut tail).unwrap();
    assert_eq!(&tail[..2], &fill[254..256]);
    assert_eq!(&tail[2..n_tail], b"BACKPRESSURE");

    // Verify dynamic line coding update propagates through control pipe + lease metadata.
    let new_coding = LineCoding {
        baud_rate: 460_800,
        data_bits: 8,
        parity: Parity::Odd,
        stop_bits: StopBits::One,
        modem: ModemLines {
            dtr: false,
            rts: true,
        },
    };
    drv.set_line_coding(&mut dev, &mut pool, lease_id, new_coding)
        .unwrap();
    assert_eq!(pool.info(lease_id).unwrap().line_coding, new_coding);

    // 2. CDC-ACM bidirectional loopback (separate control & data grants) + 4x wraparound stream.
    let cdc_cfg = build_serial_config_descriptor(SerialChipset::CdcAcm, 1, 64, 64);
    let (mut cdc_dev, cdc_ctrl, cdc_data, _) =
        SerialReplayDevice::new(0x2341, 0x0043, 60, cdc_cfg, 0).unwrap();
    assert_ne!(cdc_ctrl, cdc_data);
    cdc_dev.loopback_enabled = true;
    let mut cdc_drv = SerialDriver::new(8, cdc_ctrl, cdc_data, 60);
    cdc_drv.start(&mut cdc_dev, coding, 0).unwrap();
    let cdc_lease = pool
        .open(
            8,
            800,
            60,
            cdc_dev.port.data_interface,
            SERIAL_MIN_RING_BYTES,
            coding,
        )
        .unwrap();
    let mut sent_stream = Vec::new();
    let mut recv_stream = Vec::new();
    for round in 0..16u8 {
        let msg: Vec<u8> = (0..64)
            .map(|i| round.wrapping_mul(17).wrapping_add(i))
            .collect();
        pool.write_tx_exact(cdc_lease, 800, &msg).unwrap();
        sent_stream.extend_from_slice(&msg);
        cdc_drv
            .pump_io(&mut cdc_dev, &mut pool, cdc_lease, 4, 4)
            .unwrap();
        let mut rbuf = [0u8; 64];
        let r = pool.read_rx(cdc_lease, 800, &mut rbuf).unwrap();
        recv_stream.extend_from_slice(&rbuf[..r]);
    }
    assert_eq!(recv_stream, sent_stream);

    pool.release(lease_id, 700).unwrap();
    pool.release(cdc_lease, 800).unwrap();
    assert_eq!(pool.active_leases(), 0);
    assert_eq!(pool.active_buffer_bytes(), 0);
}

#[test]
fn isolation_gate_blocks_over_1000_invalid_and_forged_requests_with_zero_escapes() {
    // Prepare two distinct attached USB serial bridges sharing a real kernel-style GrantTable.
    let cfg_cp = build_serial_config_descriptor(SerialChipset::Cp210x, 1, 64, 64);
    let cfg_cdc = build_serial_config_descriptor(SerialChipset::CdcAcm, 1, 64, 64);
    let mut grants = GrantTable::default();
    let (mut dev_a, a_ctrl, a_data, _) = SerialReplayDevice::mint_into_table(
        &mut grants,
        USB_VID_SILABS,
        USB_PID_CP2102,
        100,
        cfg_cp,
        0,
    )
    .unwrap();
    let (mut dev_b, b_ctrl, b_data, _) =
        SerialReplayDevice::mint_into_table(&mut grants, 0x2341, 0x0043, 200, cfg_cdc, 0).unwrap();
    dev_a.grants = grants.clone();
    dev_b.grants = grants;

    let mut pool = SerialLeasePool::new(4).unwrap();
    let valid_lease = pool
        .open(
            1,
            1001,
            100,
            0,
            SERIAL_MIN_RING_BYTES,
            LineCoding::default(),
        )
        .unwrap();

    let ft2232_cfg =
        build_serial_config_descriptor(SerialChipset::Ftdi(FtdiVariant::Ft2232), 2, 64, 64);
    let ft2232 = parse_usb_serial_config(USB_VID_FTDI, USB_PID_FTDI_FT2232, &ft2232_cfg).unwrap();
    assert_eq!(ft2232.total_interfaces, 2);

    let mut scratch = [0u8; 64];
    let mut huge_in = vec![0u8; USB_MAX_BULK_LEN + 1];
    let huge_out = vec![0x5Au8; USB_MAX_BULK_LEN + 1];
    let mut rejected = 0usize;
    let total_checks = 1_200usize;

    let tx_before_a = dev_a.recorded_tx.len();
    let ctrl_before_a = dev_a.recorded_controls.len();
    let tx_before_b = dev_b.recorded_tx.len();
    let ctrl_before_b = dev_b.recorded_controls.len();

    for i in 0..total_checks {
        let denied = match i % 15 {
            // 1. Out-of-bounds / non-existent GrantHandle slot.
            0 => dev_a.usb_desc(GrantHandle::new(15, 77)).is_err(),
            // 2. Zero generation forged GrantHandle.
            1 => dev_a
                .usb_bulk_in(GrantHandle::new(0, 0), 0x81, &mut scratch)
                .is_err(),
            // 3. Stale generation forged GrantHandle.
            2 => dev_a
                .usb_bulk_out(GrantHandle::new(a_data.slot() as u16, 999), 0x02, b"x")
                .is_err(),
            // 4. Cross-device handle: CDC Device B bulk handle sent to CP210x Device A.
            3 => dev_a.usb_bulk_out(b_data, 0x02, b"cross").is_err(),
            // 5. Cross-device handle: CP210x Device A handle sent to CDC Device B.
            4 => dev_b.usb_bulk_in(a_data, 0x82, &mut scratch).is_err(),
            // 6. CDC least-privilege breach: control op invoked on bulk-only data_handle.
            5 => dev_b
                .usb_control(b_data, [0x21, 0x20, 0, 0, 0, 0, 7, 0], &[0; 7], &mut [])
                .is_err(),
            // 7. CDC least-privilege breach: bulk op invoked on control-only ctrl_handle.
            6 => dev_b.usb_bulk_out(b_ctrl, 0x02, b"x").is_err(),
            // 8. Forbidden USB standard SET_CONFIGURATION via EP0 control.
            7 => dev_a
                .usb_control(a_ctrl, [0x00, 9, 1, 0, 0, 0, 0, 0], &[], &mut [])
                .is_err(),
            // 9. Cross-interface CDC control targeting iface 1 with iface 0 grant.
            8 => dev_b
                .usb_control(b_ctrl, [0x21, 0x20, 0, 0, 1, 0, 7, 0], &[0; 7], &mut [])
                .is_err(),
            // 10. Multi-interface FT2232 device-wide vendor control (0x40) rejected by policy.
            9 => {
                validate_usb_control_setup([0x40, 0x03, 0, 0, 1, 0, 0, 0], 0, &[0x81, 0x02], 2)
                    == Err(EACCES)
            }
            // 11. Wrong endpoint direction & unowned endpoint address.
            10 => {
                dev_a.usb_bulk_out(a_data, 0x81, b"dir").is_err()
                    && dev_a.usb_bulk_in(a_data, 0x87, &mut scratch).is_err()
            }
            // 12. Oversized & zero-byte slices exceed USB_MAX_BULK_LEN / USB_MAX_CONTROL_LEN bounds.
            11 => {
                dev_a.usb_bulk_out(a_data, 0x02, &huge_out) == Err(EINVAL)
                    && dev_a.usb_bulk_in(a_data, 0x81, &mut huge_in) == Err(EINVAL)
                    && dev_a.usb_bulk_out(a_data, 0x02, &[]) == Err(EINVAL)
                    && validate_usb_control_setup(
                        [0x80, 6, 0, 2, 0, 0, 0xFF, 0x07],
                        0,
                        &[0x81, 0x02],
                        1,
                    ) == Err(EINVAL)
            }
            // 13. Out-of-range baud rates and data bits.
            12 => {
                LineCoding {
                    baud_rate: 150,
                    ..Default::default()
                }
                .validate()
                .is_err()
                    && LineCoding {
                        baud_rate: 5_000_000,
                        ..Default::default()
                    }
                    .validate()
                    .is_err()
                    && LineCoding {
                        data_bits: 9,
                        ..Default::default()
                    }
                    .validate()
                    .is_err()
            }
            // 14. Cross-client & forged SerialLeaseId attacks.
            13 => {
                pool.write_tx(valid_lease, 9999, b"hijack") == Err(SerialError::Unauthorized)
                    && pool.read_rx(valid_lease, 9999, &mut scratch)
                        == Err(SerialError::Unauthorized)
                    && pool.write_tx(SerialLeaseId::new(12, 55), 1001, b"fake")
                        == Err(SerialError::LeaseRevoked)
            }
            // 15. Revoked grant handle denial.
            _ => {
                let mut temp_g = GrantTable::default();
                let h = temp_g
                    .grant(DriverCapability::UsbInterface {
                        vendor_id: USB_VID_SILABS,
                        product_id: USB_PID_CP2102,
                        interface: 0,
                        allow_control: true,
                        allow_bulk: true,
                    })
                    .unwrap();
                assert!(temp_g.revoke(h));
                temp_g.check_usb_bulk(h) == Err(EACCES)
                    && temp_g.check_usb_control(h) == Err(EACCES)
            }
        };
        if denied {
            rejected += 1;
        }
    }

    assert_eq!(
        rejected, total_checks,
        "every injected invalid request must fail closed"
    );
    assert_eq!(dev_a.recorded_tx.len(), tx_before_a);
    assert_eq!(dev_a.recorded_controls.len(), ctrl_before_a);
    assert_eq!(dev_b.recorded_tx.len(), tx_before_b);
    assert_eq!(dev_b.recorded_controls.len(), ctrl_before_b);

    // Explicitly revoke everything and ensure zero active leases remain.
    assert_eq!(pool.revoke_client(1001), 1);
    assert_eq!(
        pool.write_tx(valid_lease, 1001, b"after"),
        Err(SerialError::LeaseRevoked)
    );
    assert_eq!(dev_a.quiesce_and_revoke(), 3);
    assert_eq!(dev_a.usb_bulk_in(a_data, 0x81, &mut scratch), Err(EACCES));
    assert_eq!(pool.active_leases(), 0);
    assert_eq!(pool.active_buffer_bytes(), 0);

    // Confirm USB_MAX_CONTROL_LEN boundary matches driver_sdk.
    const _: () = assert!(SERIAL_MAX_CONFIG_BYTES >= USB_MAX_CONTROL_LEN);
}

#[test]
fn fault_recovery_gate_runs_100_cycles_with_zero_leaks_and_verified_rollback() {
    let cfg = build_serial_config_descriptor(SerialChipset::CdcAcm, 1, 64, 64);
    let (mut dev, ctrl_h, data_h, rev1_manifest) =
        SerialReplayDevice::new(0x2341, 0x0043, 2000, cfg, 0).unwrap();
    dev.loopback_enabled = true;

    let mut sup = SerialDriverSupervisor::new("usb-serial-cdc", 3, 200);
    sup.registry
        .record_trial(
            &rev1_manifest,
            false,
            true,
            None,
            String::from("cdc rev1 ok"),
        )
        .unwrap();
    sup.registry.install(rev1_manifest.clone(), false).unwrap();

    let mut rev2_manifest = rev1_manifest.clone();
    rev2_manifest.revision = 2;
    rev2_manifest.rollback_revision = Some(1);
    rev2_manifest.elf_sha256 = [0xAA; 32];
    sup.registry
        .record_trial(
            &rev2_manifest,
            false,
            true,
            None,
            String::from("cdc rev2 ok"),
        )
        .unwrap();
    sup.registry.install(rev2_manifest, false).unwrap();
    assert_eq!(
        sup.registry.installed("usb-serial-cdc").unwrap().revision,
        2
    );

    sup.policy.on_manual_start().unwrap();
    let mut pool = SerialLeasePool::new(4).unwrap();
    let mut driver = SerialDriver::new(1, ctrl_h, data_h, 2000);
    driver.start(&mut dev, LineCoding::default(), 0).unwrap();

    let mut now_ns = 10_000_000_000u64;
    let total_cycles = 105usize;

    for cycle in 0..total_cycles {
        let client_id = 500 + cycle as u64;
        let lease_id = pool
            .open(
                driver.driver_id(),
                client_id,
                driver.instance_id(),
                dev.port.data_interface,
                SERIAL_MIN_RING_BYTES,
                LineCoding::default(),
            )
            .unwrap();
        assert_eq!(pool.active_leases(), 1);

        // Inject rotating faults: USB detach, Bulk IN stall, Bulk OUT stall, 3x watchdog timeout,
        // and transient stall followed by endpoint reset before tearing down on final fault.
        let trigger_err = match cycle % 5 {
            0 => {
                dev.enqueue_in(SerialReplayStep::Disconnect);
                let err = driver
                    .pump_io(&mut dev, &mut pool, lease_id, 1, 1)
                    .unwrap_err();
                assert_eq!(err, SerialError::DeviceDisconnected);
                err
            }
            1 => {
                // First verify mediated usb_reset_ep clears transient IN stall cleanly, then stall OUT for teardown.
                dev.enqueue_in(SerialReplayStep::StallIn);
                assert_eq!(
                    driver.pump_io(&mut dev, &mut pool, lease_id, 1, 1),
                    Err(SerialError::TransferStalled)
                );
                driver.reset_endpoints(&mut dev).unwrap();
                assert!(!dev.in_halted && !dev.out_halted);

                pool.write_tx_exact(lease_id, client_id, b"STALLOUT")
                    .unwrap();
                dev.enqueue_out(SerialReplayStep::StallOut);
                let err = driver
                    .pump_io(&mut dev, &mut pool, lease_id, 1, 1)
                    .unwrap_err();
                assert_eq!(err, SerialError::TransferStalled);
                err
            }
            2 => {
                // Watchdog expiry after 3 consecutive IN timeouts.
                for step in 0..3 {
                    dev.enqueue_in(SerialReplayStep::TimeoutIn);
                    let err = driver
                        .pump_io(&mut dev, &mut pool, lease_id, 1, 1)
                        .unwrap_err();
                    assert_eq!(err, SerialError::TransferTimeout);
                    if step < 2 {
                        assert_eq!(
                            sup.handle_fault(
                                driver.driver_id(),
                                &err,
                                now_ns,
                                false,
                                &mut dev,
                                &mut pool,
                            ),
                            SerialWatchdogOutcome::Healthy
                        );
                    }
                }
                SerialError::TransferTimeout
            }
            3 => {
                // Explicit physical USB detach while TX bytes sit buffered in ring lease.
                pool.write_tx_exact(lease_id, client_id, b"PENDING_TX")
                    .unwrap();
                dev.inject_disconnect();
                let err = driver
                    .pump_io(&mut dev, &mut pool, lease_id, 1, 1)
                    .unwrap_err();
                assert_eq!(err, SerialError::DeviceDisconnected);
                err
            }
            _ => {
                // Control pipe stall mid-reconfigure -> reset/teardown.
                dev.inject_control_stall();
                let err = driver
                    .set_line_coding(
                        &mut dev,
                        &mut pool,
                        lease_id,
                        LineCoding {
                            baud_rate: 57_600,
                            ..Default::default()
                        },
                    )
                    .unwrap_err();
                assert_eq!(err, SerialError::TransferStalled);
                err
            }
        };

        let do_rollback = cycle == 0;
        let outcome = sup.handle_fault(
            driver.driver_id(),
            &trigger_err,
            now_ns,
            do_rollback,
            &mut dev,
            &mut pool,
        );
        let restart_at = match outcome {
            SerialWatchdogOutcome::RecoveredAfterFault {
                revoked_grants,
                revoked_leases,
                rolled_back_to_revision,
                restart_decision: RestartDecision::ScheduleRestartAt { restart_at_ns, .. },
            } => {
                assert_eq!(revoked_grants, 2); // CDC ctrl + data handles
                assert_eq!(revoked_leases, 1);
                if do_rollback {
                    assert_eq!(rolled_back_to_revision, Some(1));
                    assert_eq!(
                        sup.registry.installed("usb-serial-cdc").unwrap().revision,
                        1
                    );
                }
                restart_at_ns
            }
            other => panic!("cycle {cycle} unexpected recovery outcome: {other:?}"),
        };

        // Prove 0 leaked grants, 0 leaked leases, 0 leaked ring bytes, and permanently dead old handles.
        assert_eq!(dev.grants.active_count(), 0);
        assert_eq!(pool.active_leases(), 0);
        assert_eq!(pool.active_buffer_bytes(), 0);
        assert_eq!(
            pool.read_rx(lease_id, client_id, &mut [0u8; 8]),
            Err(SerialError::LeaseRevoked)
        );
        assert_eq!(sup.policy.state, ServiceRunState::Backoff);

        let stale_data_handle = driver.data_handle();
        now_ns = restart_at;
        driver = sup
            .restart_driver(now_ns, 2 + cycle as u64, 2001 + cycle as u64, &mut dev)
            .unwrap();
        assert_eq!(sup.policy.state, ServiceRunState::Running);
        assert_eq!(
            dev.usb_bulk_out(stale_data_handle, 0x02, b"stale"),
            Err(EACCES)
        );
        assert_eq!(dev.usb_bulk_out(data_h, 0x02, b"orig"), Err(EACCES));

        driver.start(&mut dev, LineCoding::default(), 0).unwrap();
        let fresh_lease = pool
            .open(
                driver.driver_id(),
                10_000 + cycle as u64,
                driver.instance_id(),
                dev.port.data_interface,
                SERIAL_MIN_RING_BYTES,
                LineCoding::default(),
            )
            .unwrap();
        let msg = format!("RECOVERED_{cycle}");
        pool.write_tx_exact(fresh_lease, 10_000 + cycle as u64, msg.as_bytes())
            .unwrap();
        let io = driver
            .pump_io(&mut dev, &mut pool, fresh_lease, 2, 2)
            .unwrap();
        assert_eq!(io.tx_sent, msg.len());
        assert_eq!(io.rx_received, msg.len());
        let mut echo = vec![0u8; msg.len()];
        assert_eq!(
            pool.read_rx(fresh_lease, 10_000 + cycle as u64, &mut echo),
            Ok(msg.len())
        );
        assert_eq!(echo, msg.as_bytes());
        pool.release(fresh_lease, 10_000 + cycle as u64).unwrap();
        assert_eq!(pool.active_leases(), 0);
        assert_eq!(pool.active_buffer_bytes(), 0);

        sup.on_io_progress();
        sup.policy.on_manual_start().unwrap();
        now_ns += 1_000_000_000;
    }

    assert_eq!(sup.watchdog_trips, (total_cycles / 5) as u64);
    assert_eq!(sup.rollbacks, 1);
    assert_eq!(sup.clean_recoveries, total_cycles as u64);
    assert_eq!(dev.quiesce_calls, total_cycles as u64);
    assert_eq!(dev.quiesce_and_revoke(), 2);
    assert_eq!(dev.grants.active_count(), 0);
    assert_eq!(pool.active_leases(), 0);
    assert_eq!(pool.active_buffer_bytes(), 0);
    assert_eq!(
        pool.total_opened(),
        pool.total_released() + pool.total_revoked()
    );

    // Run the shared runtime selftest entrypoint used by kernel POST /drivers/serial/selftest.
    let report = run_serial_selftest(1000, 100).unwrap();
    assert!(report.passed);
    assert!(report.cdc_acm_passed && report.ftdi_passed && report.cp210x_passed);
    assert_eq!(report.isolation_checks, 1000);
    assert_eq!(report.unauthorized_blocked, 1000);
    assert_eq!(report.recovery_cycles, 100);
    assert_eq!(report.leaked_grants, 0);
    assert_eq!(report.leaked_leases, 0);
    assert_eq!(report.leaked_buffer_bytes, 0);

    // Verify ENODEV propagation directly on disconnected replay handle with fresh grant.
    let mut one = SerialReplayDevice::new(
        USB_VID_SILABS,
        USB_PID_CP2102,
        99,
        build_serial_config_descriptor(SerialChipset::Cp210x, 1, 64, 64),
        0,
    )
    .unwrap();
    one.0.inject_disconnect();
    assert_eq!(one.0.usb_bulk_in(one.2, 0x81, &mut [0u8; 8]), Err(ENODEV));
}
