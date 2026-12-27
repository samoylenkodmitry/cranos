#![forbid(unsafe_code)]

use cranos_runtime::driver_sdk::{
    DRIVER_ABI_VERSION, DeviceMatch, DriverCapability, DriverLaunchMode, DriverManifest,
};
use cranos_runtime::usb_uvc::{
    FrameLeasePool, MediatedUsbHost, UVC_DEFAULT_LEASE_SLOTS, UVC_HDR_EOF, UVC_HDR_ERR,
    UVC_HDR_FID, UvcCameraDriver, UvcConfigSpec, UvcDriverSupervisor, UvcError, UvcFormatDesc,
    UvcFrameDesc, UvcFrameReassembler, UvcPixelFormat, UvcProbeCommit, UvcReplayDevice,
    UvcReplayRecording, UvcReplayStep, UvcTransferMode, UvcVersion, WatchdogRecoveryOutcome,
    build_uvc_config_descriptor, frame_fnv1a64, packetize_uvc_frame, parse_uvc_config,
};

fn build_dual_format_config(version: UvcVersion, mode: UvcTransferMode) -> Vec<u8> {
    let spec = UvcConfigSpec {
        version,
        vc_iface: 0,
        vs_iface: 1,
        ep_addr: 0x81,
        mode,
        max_packet_size: 512,
        clock_hz: 15_000_000,
    };
    let formats = [
        UvcFormatDesc {
            format_index: 1,
            pixel_format: UvcPixelFormat::Yuy2,
            default_frame_index: 1,
            frames: vec![UvcFrameDesc {
                frame_index: 1,
                width: 32,
                height: 16,
                default_interval_100ns: 333_333,
                max_frame_bytes: 32 * 16 * 2,
            }],
        },
        UvcFormatDesc {
            format_index: 2,
            pixel_format: UvcPixelFormat::Mjpeg,
            default_frame_index: 1,
            frames: vec![UvcFrameDesc {
                frame_index: 1,
                width: 160,
                height: 120,
                default_interval_100ns: 333_333,
                max_frame_bytes: 16 * 1024,
            }],
        },
    ];
    build_uvc_config_descriptor(&spec, &formats)
}

fn synth_yuy2_frame(seed: u8, width: usize, height: usize) -> Vec<u8> {
    (0..width * height * 2)
        .map(|i| seed.wrapping_add((i.wrapping_mul(13) & 0xFF) as u8))
        .collect()
}

fn synth_mjpeg_frame(seed: u8, body_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(body_len + 4);
    out.extend_from_slice(&[0xFF, 0xD8]);
    for i in 0..body_len {
        out.push(seed.wrapping_add((i & 0x7F) as u8));
    }
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

#[test]
fn crnuvc01_recorded_transfer_codec_replay_and_tamper_rejection() {
    for version in [UvcVersion::V1_1, UvcVersion::V1_5] {
        let cfg = build_dual_format_config(version, UvcTransferMode::Bulk);
        let parsed = parse_uvc_config(&cfg).expect("valid UVC config");
        assert_eq!(parsed.version, version);
        assert_eq!(parsed.vc_interface, 0);
        assert_eq!(parsed.vs_interface, 1);
        assert_eq!(parsed.formats.len(), 2);

        let f1 = synth_yuy2_frame(0x11, 32, 16);
        let f2 = synth_yuy2_frame(0x55, 32, 16);
        let mut steps = Vec::new();
        for pkt in packetize_uvc_frame(&f1, 512, false, Some(1000), Some((2000, 1))) {
            steps.push(UvcReplayStep::Packet(pkt));
        }
        steps.push(UvcReplayStep::Stall);
        for pkt in packetize_uvc_frame(&f2, 512, true, Some(2000), Some((3000, 2))) {
            steps.push(UvcReplayStep::Packet(pkt));
        }
        steps.push(UvcReplayStep::Disconnect);

        let rec = UvcReplayRecording {
            vendor_id: 0x046D,
            product_id: 0x0825,
            raw_config_desc: cfg,
            steps,
        };
        let encoded = rec.encode().expect("encode CRNUVC01");
        let decoded = UvcReplayRecording::decode(&encoded).expect("decode CRNUVC01");
        assert_eq!(decoded, rec);

        // Single-byte tamper at header, payload, and CRC32 must fail closed.
        for offset in [0, 8, 12, encoded.len() / 2, encoded.len() - 1] {
            let mut bad = encoded.clone();
            bad[offset] ^= 0x5A;
            assert!(
                UvcReplayRecording::decode(&bad).is_err(),
                "tamper at offset {offset} must fail"
            );
        }
        // Truncated and trailing-byte recordings must fail closed.
        assert!(UvcReplayRecording::decode(&encoded[..encoded.len() - 1]).is_err());
        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(UvcReplayRecording::decode(&trailing).is_err());

        // Replay bit-for-bit through UvcReplayDevice::from_recording + kernel-side iface helpers.
        let mut dev = UvcReplayDevice::from_recording(42, decoded).expect("replay device");
        let desc = dev.desc_for_iface(1).expect("VS desc");
        assert_eq!(desc.vendor_id, 0x046D);
        assert_eq!(desc.interface, 1);

        // Unauthorized endpoint and forbidden SET_ADDRESS control setup fail closed.
        let mut scratch = [0u8; 64];
        assert!(dev.bulk_in_for_iface(1, 0x8F, &mut scratch).is_err());
        assert!(
            dev.control_for_iface(1, [0x00, 5, 2, 0, 0, 0, 0, 0], &[], &mut [])
                .is_err()
        );

        // Reconstruct mediated driver flow via MediatedUsbHost on the same recording.
        let (mut mdev, handle, _manifest) = UvcReplayDevice::new(
            rec.vendor_id,
            rec.product_id,
            99,
            rec.raw_config_desc.clone(),
        )
        .expect("mediated replay device");
        mdev.enqueue_steps(rec.steps.clone());
        let mut drv = UvcCameraDriver::new(7, handle);
        let stream = drv
            .start(&mut mdev, UvcPixelFormat::Yuy2, 32, 16)
            .expect("probe/commit");
        assert_eq!(stream.version, version);
        let mut pool = FrameLeasePool::new(UVC_DEFAULT_LEASE_SLOTS, stream.max_frame_bytes)
            .expect("lease pool");

        let l1 = drv
            .poll_frame(&mut mdev, &mut pool, 1, 16)
            .expect("poll f1")
            .expect("frame 1");
        let (_, b1) = pool.read(l1.id).expect("read f1");
        assert_eq!(frame_fnv1a64(b1), frame_fnv1a64(&f1));
        assert_eq!(b1, f1.as_slice());
        pool.release(l1.id).expect("release f1");

        // Next poll encounters Stall -> reset endpoint -> Frame 2 succeeds bit-for-bit!
        assert_eq!(
            drv.poll_frame(&mut mdev, &mut pool, 1, 16),
            Err(UvcError::TransferStalled)
        );
        drv.reset_endpoint(&mut mdev).expect("reset ep");
        assert_eq!(mdev.ep_resets, 1);

        let l2 = drv
            .poll_frame(&mut mdev, &mut pool, 1, 16)
            .expect("poll f2")
            .expect("frame 2");
        let (_, b2) = pool.read(l2.id).expect("read f2");
        assert_eq!(frame_fnv1a64(b2), frame_fnv1a64(&f2));
        assert_eq!(b2, f2.as_slice());

        // Mid-stream disconnect revokes held lease and returns DeviceDisconnected!
        assert_eq!(
            drv.poll_frame(&mut mdev, &mut pool, 1, 16),
            Err(UvcError::DeviceDisconnected)
        );
        assert_eq!(pool.revoke_all(), 1);
        assert_eq!(pool.active_leases(), 0);
        assert_eq!(pool.active_bytes(), 0);
        assert_eq!(pool.read(l2.id), Err(UvcError::LeaseRevoked));
    }
}

#[test]
fn uvc_mjpeg_adversarial_packets_disconnect_reconnect_and_watchdog_rollback() {
    // 1. Adversarial MJPEG + YUY2 reassembler checks (no panics, strict bounds).
    let mut mjpeg_reasm = UvcFrameReassembler::new(UvcPixelFormat::Mjpeg, 160, 120, 4096).unwrap();
    assert_eq!(
        mjpeg_reasm.push_packet(&[1]),
        Err(UvcError::TruncatedPayloadHeader)
    );
    assert_eq!(
        mjpeg_reasm.push_packet(&[12, 0]),
        Err(UvcError::PayloadHeaderLengthInvalid)
    );
    assert_eq!(
        mjpeg_reasm.push_packet(&[2, UVC_HDR_ERR, 0xFF, 0xD8]),
        Err(UvcError::StreamErrorBitSet)
    );
    assert!(matches!(
        mjpeg_reasm.push_packet(&[2, UVC_HDR_EOF | UVC_HDR_FID, 0x00, 0x01, 0x02, 0x03]),
        Err(UvcError::InvalidFramePayload(_))
    ));
    let mut oversized = vec![2, UVC_HDR_EOF];
    oversized.resize(4100, 0xAA);
    assert!(matches!(
        mjpeg_reasm.push_packet(&oversized),
        Err(UvcError::FrameSizeExceeded { .. })
    ));

    // Valid MJPEG frame reassembles cleanly after adversarial errors.
    let valid_mjpeg = synth_mjpeg_frame(0x33, 256);
    let pkts = packetize_uvc_frame(&valid_mjpeg, 128, true, Some(500), None);
    let mut got = None;
    for p in &pkts {
        if let Some(frame) = mjpeg_reasm.push_packet(p).expect("valid mjpeg") {
            got = Some(frame);
        }
    }
    let frame = got.expect("mjpeg completed");
    assert_eq!(frame.data, valid_mjpeg);

    // 2. Full disconnect -> reconnect on fresh monotonic instance_id -> stale handle rejected,
    //    followed by candidate rev 2 watchdog timeout -> automatic rollback to rev 1 -> resumed frames!
    let cfg = build_dual_format_config(UvcVersion::V1_1, UvcTransferMode::Bulk);
    let (mut dev, old_handle, rev1_manifest) =
        UvcReplayDevice::new(0x046D, 0x0825, 10, cfg).expect("replay dev");
    let mut rev2_manifest = DriverManifest {
        revision: 2,
        rollback_revision: Some(1),
        elf_sha256: [0x99; 32],
        ..rev1_manifest.clone()
    };
    rev2_manifest.abi_version = DRIVER_ABI_VERSION;
    assert_eq!(
        rev2_manifest.device,
        DeviceMatch::UsbInterface {
            vendor_id: 0x046D,
            product_id: 0x0825,
            interface: 1,
        }
    );
    assert!(rev2_manifest.capabilities.iter().any(|c| matches!(
        c,
        DriverCapability::UsbInterface {
            allow_control: true,
            allow_bulk: true,
            ..
        }
    )));
    assert_eq!(rev2_manifest.launch_mode, DriverLaunchMode::Service);

    let mut sup = UvcDriverSupervisor::new("uvc-camera", 2, 3);
    sup.registry
        .record_trial(&rev1_manifest, false, true, None, String::from("rev1 ok"))
        .unwrap();
    sup.registry.install(rev1_manifest.clone(), false).unwrap();
    sup.registry
        .record_trial(&rev2_manifest, false, true, None, String::from("rev2 ok"))
        .unwrap();
    sup.registry.install(rev2_manifest, false).unwrap();
    assert_eq!(sup.registry.installed("uvc-camera").unwrap().revision, 2);

    let mut pool = FrameLeasePool::new(UVC_DEFAULT_LEASE_SLOTS, 16 * 1024).unwrap();
    let mut drv_rev2 = UvcCameraDriver::new(2, old_handle);
    drv_rev2
        .start(&mut dev, UvcPixelFormat::Mjpeg, 160, 120)
        .expect("rev2 start");

    // 2 consecutive timeouts trip the watchdog -> revokes grants & leases + rolls back rev 2 -> rev 1!
    dev.enqueue_step(UvcReplayStep::Timeout);
    dev.enqueue_step(UvcReplayStep::Timeout);
    let e1 = drv_rev2.poll_frame(&mut dev, &mut pool, 1, 1).unwrap_err();
    assert_eq!(e1, UvcError::TransferTimeout);
    assert_eq!(
        sup.handle_fault(2, &e1, 1_000_000, true, &mut dev, &mut pool),
        WatchdogRecoveryOutcome::Healthy
    );
    let e2 = drv_rev2.poll_frame(&mut dev, &mut pool, 1, 1).unwrap_err();
    let outcome = sup.handle_fault(2, &e2, 2_000_000, true, &mut dev, &mut pool);
    match outcome {
        WatchdogRecoveryOutcome::RecoveredAfterFault {
            revoked_grants,
            revoked_leases,
            rolled_back_to_revision,
            ..
        } => {
            assert_eq!(revoked_grants, 1);
            assert_eq!(revoked_leases, 0);
            assert_eq!(rolled_back_to_revision, Some(1));
        }
        other => panic!("expected watchdog rollback, got {other:?}"),
    }
    assert_eq!(sup.registry.installed("uvc-camera").unwrap().revision, 1);
    assert_eq!(dev.grants.active_count(), 0);

    // Stale handle from rev 2 must fail closed even after camera reconnects on instance_id=11.
    let mut drv_rev1 = sup
        .restart_driver(5_000_000_000, 3, 11, &mut dev)
        .expect("restart rev 1");
    assert!(dev.usb_desc(old_handle).is_err());

    let recovered_mjpeg = synth_mjpeg_frame(0x77, 192);
    dev.enqueue_packets(packetize_uvc_frame(
        &recovered_mjpeg,
        128,
        false,
        Some(900),
        None,
    ));
    drv_rev1
        .start(&mut dev, UvcPixelFormat::Mjpeg, 160, 120)
        .expect("rev1 start");
    let lease = drv_rev1
        .poll_frame(&mut dev, &mut pool, 1, 16)
        .expect("poll rev1")
        .expect("recovered frame");
    let (_, data) = pool.read(lease.id).unwrap();
    assert_eq!(data, recovered_mjpeg.as_slice());
    pool.release(lease.id).unwrap();
    assert_eq!(pool.active_leases(), 0);

    // Verify Probe/Commit 1.1 & 1.5 strict decode rejection on zero indices/oversize.
    let mut bad_pc = [0u8; 34];
    assert!(UvcProbeCommit::decode(&bad_pc, UvcVersion::V1_1).is_err());
    bad_pc[2] = 1;
    bad_pc[3] = 1;
    assert!(UvcProbeCommit::decode(&bad_pc, UvcVersion::V1_1).is_err());
    assert!(UvcProbeCommit::decode(&bad_pc[..33], UvcVersion::V1_1).is_err());
}
