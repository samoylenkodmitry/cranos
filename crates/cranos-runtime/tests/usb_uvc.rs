use cranos_runtime::driver_sdk::GrantHandle;
use cranos_runtime::driver_service::{RestartDecision, ServiceRunState};
use cranos_runtime::usb_generic::parse_generic_usb_config;
use cranos_runtime::usb_uvc::{
    DESC_TYPE_CONFIG, FrameLeasePool, MediatedUsbHost, UVC_DEFAULT_LEASE_SLOTS, UVC_HDR_EOF,
    UVC_HDR_EOH, UVC_HDR_ERR, UVC_HDR_FID, UVC_HDR_PTS, UVC_HDR_SCR, UVC_MAX_FRAME_BYTES,
    UVC_REQ_GET_CUR, UvcCameraDriver, UvcConfigSpec, UvcDriverSupervisor, UvcError, UvcFormatDesc,
    UvcFrameDesc, UvcFrameReassembler, UvcPixelFormat, UvcProbeCommit, UvcReplayDevice,
    UvcReplayStep, UvcTransferMode, UvcVersion, UvcVsControl, WatchdogRecoveryOutcome,
    build_uvc_config_descriptor, packetize_uvc_frame, parse_uvc_config, parse_uvc_payload_packet,
};
use cranos_runtime::worker::EACCES;

fn sample_formats() -> Vec<UvcFormatDesc> {
    vec![
        UvcFormatDesc {
            format_index: 1,
            pixel_format: UvcPixelFormat::Yuy2,
            default_frame_index: 1,
            frames: vec![
                UvcFrameDesc {
                    frame_index: 1,
                    width: 64,
                    height: 32,
                    default_interval_100ns: 333_333, // 30 fps
                    max_frame_bytes: 64 * 32 * 2,
                },
                UvcFrameDesc {
                    frame_index: 2,
                    width: 160,
                    height: 120,
                    default_interval_100ns: 333_333,
                    max_frame_bytes: 160 * 120 * 2,
                },
            ],
        },
        UvcFormatDesc {
            format_index: 2,
            pixel_format: UvcPixelFormat::Mjpeg,
            default_frame_index: 1,
            frames: vec![UvcFrameDesc {
                frame_index: 1,
                width: 640,
                height: 480,
                default_interval_100ns: 333_333,
                max_frame_bytes: 64 * 1024,
            }],
        },
    ]
}

fn make_yuy2_frame(width: u16, height: u16, seed: u8) -> Vec<u8> {
    let len = usize::from(width) * usize::from(height) * 2;
    (0..len)
        .map(|i| seed.wrapping_add((i % 251) as u8))
        .collect()
}

fn make_mjpeg_frame(payload_len: usize, seed: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload_len + 4);
    out.extend_from_slice(&[0xFF, 0xD8]); // SOI
    for i in 0..payload_len {
        out.push(seed.wrapping_add((i % 200) as u8));
    }
    out.extend_from_slice(&[0xFF, 0xD9]); // EOI
    out
}

#[test]
fn uvc_11_and_15_descriptors_probe_commit_and_multipacket_yuy2_mjpeg_replay() {
    let formats = sample_formats();

    // 1. UVC 1.1 Bulk camera: also accepted by kernel generic USB mediation (`parse_generic_usb_config`).
    let cfg_11 = build_uvc_config_descriptor(
        &UvcConfigSpec {
            version: UvcVersion::V1_1,
            vc_iface: 0,
            vs_iface: 1,
            ep_addr: 0x81,
            mode: UvcTransferMode::Bulk,
            max_packet_size: 512,
            clock_hz: 48_000_000,
        },
        &formats,
    );
    let generic = parse_generic_usb_config(&cfg_11, cfg_11.len(), 0xEF, 0x046D, 0x0825)
        .expect("Bulk UVC 1.1 camera must qualify for trusted xHCI generic mediation");
    assert_eq!(generic.total_interfaces, 2);
    assert_eq!(generic.interfaces[1].class, 0x0E);
    assert_eq!(generic.interfaces[1].subclass, 0x02);

    let parsed_11 = parse_uvc_config(&cfg_11).expect("parse UVC 1.1");
    assert_eq!(parsed_11.version, UvcVersion::V1_1);
    assert_eq!(parsed_11.vc_interface, 0);
    assert_eq!(parsed_11.vs_interface, 1);
    assert_eq!(parsed_11.clock_hz, 48_000_000);
    assert_eq!(parsed_11.formats.len(), 2);

    let (mut dev, handle, _manifest) =
        UvcReplayDevice::new(0x046D, 0x0825, 100, cfg_11).expect("replay device");
    let mut driver = UvcCameraDriver::new(1, handle);
    let stream = driver
        .start(&mut dev, UvcPixelFormat::Yuy2, 64, 32)
        .expect("negotiate YUY2 64x32");
    assert_eq!(stream.version, UvcVersion::V1_1);
    assert_eq!(stream.stream_ep_addr, 0x81);
    assert_eq!(stream.transfer_mode, UvcTransferMode::Bulk);
    assert_eq!(stream.max_frame_bytes, 64 * 32 * 2);
    assert!(dev.committed.is_some());

    // Enqueue two multi-packet YUY2 frames with toggling FID + PTS/SCR timestamps.
    let f1 = make_yuy2_frame(64, 32, 0x10);
    let f2 = make_yuy2_frame(64, 32, 0x55);
    dev.enqueue_packets(packetize_uvc_frame(
        &f1,
        512,
        false,
        Some(100_000),
        Some((900_000, 12)),
    ));
    dev.enqueue_packets(packetize_uvc_frame(
        &f2,
        512,
        true,
        Some(133_333),
        Some((933_333, 45)),
    ));

    let mut pool = FrameLeasePool::new(UVC_DEFAULT_LEASE_SLOTS, UVC_MAX_FRAME_BYTES).unwrap();
    let lease1 = driver
        .poll_frame(&mut dev, &mut pool, 7, 32)
        .unwrap()
        .expect("frame 1");
    let lease2 = driver
        .poll_frame(&mut dev, &mut pool, 7, 32)
        .unwrap()
        .expect("frame 2");
    assert_eq!(pool.active_leases(), 2);

    let (m1, b1) = pool.read(lease1.id).unwrap();
    assert_eq!(m1.seq, 1);
    assert_eq!(m1.format, UvcPixelFormat::Yuy2);
    assert_eq!(m1.width, 64);
    assert_eq!(m1.height, 32);
    assert_eq!(m1.pts, Some(100_000));
    assert_eq!(m1.scr_stc, Some(900_000));
    assert_eq!(m1.scr_sof, Some(12));
    assert_eq!(b1, f1.as_slice());

    let (m2, b2) = pool.read(lease2.id).unwrap();
    assert_eq!(m2.seq, 2);
    assert_eq!(m2.pts, Some(133_333));
    assert_eq!(b2, f2.as_slice());

    // Explicit release reclaims slots and invalidates stale lease IDs.
    pool.release(lease1.id).unwrap();
    pool.release(lease2.id).unwrap();
    assert_eq!(pool.active_leases(), 0);
    assert_eq!(pool.active_bytes(), 0);
    assert_eq!(pool.read(lease1.id), Err(UvcError::LeaseRevoked));
    assert_eq!(pool.release(lease1.id), Err(UvcError::LeaseRevoked));

    // Verify grant boundary rejects unauthorized control requests (SET_CONFIGURATION, wrong iface, forged handle).
    assert_eq!(
        dev.usb_control(handle, [0x00, 9, 1, 0, 0, 0, 0, 0], &[], &mut []),
        Err(EACCES)
    );
    let wrong_iface_probe =
        UvcProbeCommit::setup_packet(UvcVsControl::Probe, UVC_REQ_GET_CUR, 0, UvcVersion::V1_1);
    let mut scratch = [0u8; 34];
    assert_eq!(
        dev.usb_control(handle, wrong_iface_probe, &[], &mut scratch),
        Err(EACCES)
    );
    assert_eq!(
        dev.usb_control(
            GrantHandle::new(0, 99),
            wrong_iface_probe,
            &[],
            &mut scratch
        ),
        Err(EACCES)
    );
    assert!(dev.grants.unauthorized_attempts >= 3);

    // 2. UVC 1.5 Isochronous MJPEG camera (48-byte Probe/Commit, multi-packet JPEG).
    let cfg_15 = build_uvc_config_descriptor(
        &UvcConfigSpec {
            version: UvcVersion::V1_5,
            vc_iface: 0,
            vs_iface: 1,
            ep_addr: 0x82,
            mode: UvcTransferMode::Isochronous,
            max_packet_size: 1024,
            clock_hz: 24_000_000,
        },
        &formats,
    );
    let (mut dev15, handle15, _) =
        UvcReplayDevice::new(0x0C45, 0x6366, 200, cfg_15).expect("UVC 1.5 replay");
    let mut driver15 = UvcCameraDriver::new(2, handle15);
    let stream15 = driver15
        .start(&mut dev15, UvcPixelFormat::Mjpeg, 640, 480)
        .expect("negotiate MJPEG 640x480 UVC 1.5");
    assert_eq!(stream15.version, UvcVersion::V1_5);
    assert_eq!(stream15.transfer_mode, UvcTransferMode::Isochronous);
    assert_eq!(stream15.stream_ep_addr, 0x82);
    assert_eq!(
        stream15.committed.encode(UvcVersion::V1_5).len(),
        UvcVersion::V1_5.probe_commit_len()
    );

    let jpeg = make_mjpeg_frame(3000, 0x7A);
    dev15.enqueue_packets(packetize_uvc_frame(&jpeg, 1024, false, Some(777), None));
    let lease_jpg = driver15
        .poll_frame(&mut dev15, &mut pool, 9, 16)
        .unwrap()
        .expect("MJPEG frame");
    let (mj_meta, mj_bytes) = pool.read(lease_jpg.id).unwrap();
    assert_eq!(mj_meta.format, UvcPixelFormat::Mjpeg);
    assert_eq!(mj_meta.width, 640);
    assert_eq!(mj_meta.height, 480);
    assert_eq!(mj_bytes, jpeg.as_slice());
    pool.release(lease_jpg.id).unwrap();
    assert_eq!(pool.active_leases(), 0);
}

#[test]
fn malformed_descriptors_headers_err_flag_fid_desync_and_oversized_frames_fail_closed() {
    let spec = UvcConfigSpec {
        version: UvcVersion::V1_1,
        vc_iface: 0,
        vs_iface: 1,
        ep_addr: 0x81,
        mode: UvcTransferMode::Bulk,
        max_packet_size: 512,
        clock_hz: 48_000_000,
    };
    let valid_cfg = build_uvc_config_descriptor(&spec, &sample_formats());

    // Truncated / wTotalLength mismatch.
    assert!(matches!(
        parse_uvc_config(&valid_cfg[..valid_cfg.len() - 4]),
        Err(UvcError::MalformedDescriptor(_))
    ));
    assert!(matches!(
        parse_uvc_config(&[9, DESC_TYPE_CONFIG, 9, 0, 1, 1, 0, 0x80, 50]),
        Err(UvcError::MalformedDescriptor(_))
    ));

    // Unsupported bcdUVC (e.g. 0x0200).
    let mut bad_bcd = valid_cfg.clone();
    let vc_hdr_pos = bad_bcd
        .windows(5)
        .position(|w| w == [13, 0x24, 0x01, 0x10, 0x01])
        .unwrap();
    bad_bcd[vc_hdr_pos + 3] = 0x00;
    bad_bcd[vc_hdr_pos + 4] = 0x02;
    assert_eq!(
        parse_uvc_config(&bad_bcd),
        Err(UvcError::UnsupportedVersion(0x0200))
    );

    // Zero formats rejected.
    let no_fmt = build_uvc_config_descriptor(&spec, &[]);
    assert_eq!(parse_uvc_config(&no_fmt), Err(UvcError::NoSupportedFormats));

    // Probe/Commit decode rejects wrong length, zero format/frame index, and oversized buffer.
    assert!(matches!(
        UvcProbeCommit::decode(&[0u8; 26], UvcVersion::V1_1),
        Err(UvcError::InvalidControlPayload(_))
    ));
    let mut bad_pc = UvcProbeCommit {
        format_index: 1,
        frame_index: 1,
        max_video_frame_size: (UVC_MAX_FRAME_BYTES as u32) + 1,
        ..UvcProbeCommit::default()
    }
    .encode(UvcVersion::V1_1);
    assert!(matches!(
        UvcProbeCommit::decode(&bad_pc, UvcVersion::V1_1),
        Err(UvcError::InvalidControlPayload(_))
    ));
    bad_pc[2] = 0; // format_index=0
    assert!(matches!(
        UvcProbeCommit::decode(&bad_pc, UvcVersion::V1_1),
        Err(UvcError::InvalidControlPayload(_))
    ));

    // Truncated / inconsistent UVC payload headers fail closed.
    assert_eq!(
        parse_uvc_payload_packet(&[]),
        Err(UvcError::TruncatedPayloadHeader)
    );
    assert_eq!(
        parse_uvc_payload_packet(&[2]),
        Err(UvcError::TruncatedPayloadHeader)
    );
    // Claims PTS (needs 6 bytes) but bHeaderLength=2.
    assert_eq!(
        parse_uvc_payload_packet(&[2, UVC_HDR_EOH | UVC_HDR_PTS, 1, 2, 3, 4]),
        Err(UvcError::PayloadHeaderLengthInvalid)
    );
    // Claims PTS+SCR (needs 12 bytes) but packet only has 8 bytes.
    assert_eq!(
        parse_uvc_payload_packet(&[
            12,
            UVC_HDR_EOH | UVC_HDR_PTS | UVC_HDR_SCR,
            0,
            0,
            0,
            0,
            0,
            0
        ]),
        Err(UvcError::PayloadHeaderLengthInvalid)
    );

    // Streaming reassembler checks: ERR bit, FID desync, oversized frame, invalid MJPEG/YUY2.
    let mut reasm = UvcFrameReassembler::new(UvcPixelFormat::Mjpeg, 64, 32, 64).unwrap();

    // Partial frame followed by ERR packet discards partial buffer and returns StreamErrorBitSet.
    assert_eq!(
        reasm.push_packet(&[2, UVC_HDR_EOH, 0xFF, 0xD8, 1, 2, 3]),
        Ok(None)
    );
    assert_eq!(reasm.buffered_bytes(), 5);
    assert_eq!(
        reasm.push_packet(&[2, UVC_HDR_EOH | UVC_HDR_ERR]),
        Err(UvcError::StreamErrorBitSet)
    );
    assert_eq!(reasm.buffered_bytes(), 0);
    assert_eq!(reasm.err_packets, 1);

    // Premature FID toggle without EOF returns FidDesync and drops partial frame.
    assert_eq!(
        reasm.push_packet(&[2, UVC_HDR_EOH, 0xFF, 0xD8, 9]),
        Ok(None)
    );
    assert_eq!(
        reasm.push_packet(&[2, UVC_HDR_EOH | UVC_HDR_FID, 0xAA]),
        Err(UvcError::FidDesync)
    );
    assert_eq!(reasm.buffered_bytes(), 0);

    // Complete frame then stuck FID (failing to toggle) returns FidDesync.
    let good = reasm
        .push_packet(&[2, UVC_HDR_EOH | UVC_HDR_EOF, 0xFF, 0xD8, 1, 2, 0xFF, 0xD9])
        .unwrap()
        .expect("valid MJPEG");
    assert_eq!(good.data, vec![0xFF, 0xD8, 1, 2, 0xFF, 0xD9]);
    assert_eq!(
        reasm.push_packet(&[2, UVC_HDR_EOH | UVC_HDR_EOF, 0xFF, 0xD8, 0xFF, 0xD9]),
        Err(UvcError::FidDesync)
    );

    // Oversized frame rejected before exceeding cap, partial buffer cleared.
    let mut huge = vec![2, UVC_HDR_EOH | UVC_HDR_FID | UVC_HDR_EOF];
    huge.extend_from_slice(&[0xAB; 65]);
    assert_eq!(
        reasm.push_packet(&huge),
        Err(UvcError::FrameSizeExceeded {
            received: 65,
            limit: 64
        })
    );
    assert_eq!(reasm.buffered_bytes(), 0);
    assert_eq!(reasm.oversized_drops, 1);

    // MJPEG without SOI/EOI rejected.
    assert!(matches!(
        reasm.push_packet(&[2, UVC_HDR_EOH | UVC_HDR_EOF, 1, 2, 3, 4]),
        Err(UvcError::InvalidFramePayload(_))
    ));

    // YUY2 with truncated length rejected.
    let mut yuy2 = UvcFrameReassembler::new(UvcPixelFormat::Yuy2, 4, 2, 64).unwrap();
    assert!(matches!(
        yuy2.push_packet(&[2, UVC_HDR_EOH | UVC_HDR_EOF, 1, 2, 3, 4]),
        Err(UvcError::InvalidFramePayload(_))
    ));
}

#[test]
fn mid_stream_disconnect_client_death_and_lease_exhaustion_reclaim_zero_leaks() {
    let cfg = build_uvc_config_descriptor(
        &UvcConfigSpec {
            version: UvcVersion::V1_1,
            vc_iface: 0,
            vs_iface: 1,
            ep_addr: 0x81,
            mode: UvcTransferMode::Bulk,
            max_packet_size: 512,
            clock_hz: 48_000_000,
        },
        &sample_formats(),
    );
    let (mut dev, handle, _) = UvcReplayDevice::new(0x046D, 0x0825, 300, cfg).unwrap();
    let mut driver = UvcCameraDriver::new(11, handle);
    driver
        .start(&mut dev, UvcPixelFormat::Yuy2, 64, 32)
        .unwrap();

    // Bounded 2-slot lease pool: third un-released frame fails with LeasePoolExhausted.
    let mut pool = FrameLeasePool::new(2, UVC_MAX_FRAME_BYTES).unwrap();
    let frame_a = make_yuy2_frame(64, 32, 1);
    let frame_b = make_yuy2_frame(64, 32, 2);
    let frame_c = make_yuy2_frame(64, 32, 3);
    dev.enqueue_packets(packetize_uvc_frame(&frame_a, 512, false, Some(10), None));
    dev.enqueue_packets(packetize_uvc_frame(&frame_b, 512, true, Some(20), None));
    dev.enqueue_packets(packetize_uvc_frame(&frame_c, 512, false, Some(30), None));

    let l1 = driver
        .poll_frame(&mut dev, &mut pool, 42, 32)
        .unwrap()
        .unwrap();
    let l2 = driver
        .poll_frame(&mut dev, &mut pool, 99, 32)
        .unwrap()
        .unwrap();
    assert_eq!(pool.active_leases(), 2);
    assert_eq!(
        driver.poll_frame(&mut dev, &mut pool, 42, 32),
        Err(UvcError::LeasePoolExhausted)
    );
    assert_eq!(pool.exhaustion_drops(), 1);

    // Consumer 42 dies -> revoke_client reclaims ONLY client 42's lease; client 99 keeps l2 live.
    assert_eq!(pool.revoke_client(42), 1);
    assert_eq!(pool.read(l1.id), Err(UvcError::LeaseRevoked));
    assert!(pool.read(l2.id).is_ok());
    assert_eq!(pool.active_leases(), 1);

    // Inject transient Bulk IN stall -> recover cleanly via mediated reset_endpoint.
    dev.enqueue_step(UvcReplayStep::Stall);
    dev.enqueue_packets(packetize_uvc_frame(&frame_c, 512, true, Some(40), None));
    assert_eq!(
        driver.poll_frame(&mut dev, &mut pool, 99, 4),
        Err(UvcError::TransferStalled)
    );
    driver.reset_endpoint(&mut dev).expect("mediated ep reset");
    assert_eq!(dev.ep_resets, 1);
    let l3 = driver
        .poll_frame(&mut dev, &mut pool, 99, 32)
        .unwrap()
        .expect("recovered frame after stall");
    assert_eq!(pool.active_leases(), 2);

    // Mid-stream disconnect: first half of a frame arrives, then device disconnects!
    let mut partial = packetize_uvc_frame(&frame_a, 512, false, Some(50), None);
    partial.truncate(2);
    dev.enqueue_packets(partial);
    dev.enqueue_step(UvcReplayStep::Disconnect);
    assert_eq!(
        driver.poll_frame(&mut dev, &mut pool, 99, 8),
        Err(UvcError::DeviceDisconnected)
    );

    // Immediate teardown revokes all grants AND all driver frame leases with zero leaks.
    let mut sup = UvcDriverSupervisor::new("uvc-camera", 3, 5);
    sup.policy.on_manual_start().unwrap();
    let outcome = sup.handle_fault(
        driver.driver_id(),
        &UvcError::DeviceDisconnected,
        1_000_000,
        false,
        &mut dev,
        &mut pool,
    );
    assert!(matches!(
        outcome,
        WatchdogRecoveryOutcome::RecoveredAfterFault {
            revoked_grants: 1,
            revoked_leases: 2,
            rolled_back_to_revision: None,
            ..
        }
    ));
    assert_eq!(dev.grants.active_count(), 0);
    assert_eq!(pool.active_leases(), 0);
    assert_eq!(pool.active_bytes(), 0);
    assert_eq!(pool.read(l2.id), Err(UvcError::LeaseRevoked));
    assert_eq!(pool.read(l3.id), Err(UvcError::LeaseRevoked));
    assert_eq!(
        pool.total_published(),
        pool.total_released() + pool.total_revoked()
    );
    // Stale grant handle is permanently denied even after device reconnects.
    let _new_handle = dev.reconnect_and_grant(301).unwrap();
    let mut dst = [0u8; 64];
    assert_eq!(dev.usb_bulk_in(handle, 0x81, &mut dst), Err(EACCES));
}

#[test]
fn hundred_fault_cycles_trigger_watchdog_rollback_and_recover_with_zero_leaks() {
    let cfg = build_uvc_config_descriptor(
        &UvcConfigSpec {
            version: UvcVersion::V1_1,
            vc_iface: 0,
            vs_iface: 1,
            ep_addr: 0x81,
            mode: UvcTransferMode::Bulk,
            max_packet_size: 512,
            clock_hz: 48_000_000,
        },
        &sample_formats(),
    );
    let (mut dev, handle, rev1_manifest) = UvcReplayDevice::new(0x046D, 0x0825, 1000, cfg).unwrap();
    let mut sup = UvcDriverSupervisor::new("uvc-camera", 3, 200);
    // Register rev 1 known-good (with verified trial receipt) and upgrade to rev 2 so watchdog
    // rollback proves rev 2 -> rev 1 restoration.
    sup.registry
        .record_trial(
            &rev1_manifest,
            false,
            true,
            None,
            String::from("uvc rev1 ok"),
        )
        .unwrap();
    sup.registry.install(rev1_manifest.clone(), false).unwrap();
    let mut rev2_manifest = rev1_manifest.clone();
    rev2_manifest.revision = 2;
    rev2_manifest.rollback_revision = Some(1);
    rev2_manifest.elf_sha256 = [0x99; 32];
    sup.registry
        .record_trial(
            &rev2_manifest,
            false,
            true,
            None,
            String::from("uvc rev2 ok"),
        )
        .unwrap();
    sup.registry.install(rev2_manifest.clone(), false).unwrap();
    assert_eq!(sup.registry.installed("uvc-camera").unwrap().revision, 2);

    sup.policy.on_manual_start().unwrap();
    let mut pool = FrameLeasePool::new(UVC_DEFAULT_LEASE_SLOTS, UVC_MAX_FRAME_BYTES).unwrap();
    let mut driver = UvcCameraDriver::new(1, handle);
    driver
        .start(&mut dev, UvcPixelFormat::Yuy2, 64, 32)
        .unwrap();

    let mut now_ns = 10_000_000_000u64;
    let mut next_fid = false;

    for cycle in 0..100u64 {
        let seed = (cycle & 0xFF) as u8;
        let frame_ok = make_yuy2_frame(64, 32, seed);
        let pre_fid = next_fid;

        // Publish one active frame (held by consumer during the injected fault to prove revocation).
        dev.enqueue_packets(packetize_uvc_frame(
            &frame_ok,
            512,
            pre_fid,
            Some(cycle as u32),
            None,
        ));
        let held_lease = driver
            .poll_frame(&mut dev, &mut pool, 500 + cycle, 32)
            .unwrap()
            .expect("pre-fault frame");
        sup.on_frame_received();
        assert_eq!(pool.active_leases(), 1);

        // Inject rotating faults across all 100 cycles: watchdog timeouts, disconnect, stall, ERR, FID desync.
        let trigger_err = match cycle % 5 {
            0 => {
                // 3 consecutive timeouts trip the watchdog!
                dev.enqueue_step(UvcReplayStep::Timeout);
                dev.enqueue_step(UvcReplayStep::Timeout);
                dev.enqueue_step(UvcReplayStep::Timeout);
                assert_eq!(
                    driver.poll_frame(&mut dev, &mut pool, 500, 1),
                    Err(UvcError::TransferTimeout)
                );
                assert_eq!(
                    sup.handle_fault(
                        driver.driver_id(),
                        &UvcError::TransferTimeout,
                        now_ns,
                        false,
                        &mut dev,
                        &mut pool
                    ),
                    WatchdogRecoveryOutcome::Healthy
                );
                assert_eq!(
                    driver.poll_frame(&mut dev, &mut pool, 500, 1),
                    Err(UvcError::TransferTimeout)
                );
                assert_eq!(
                    sup.handle_fault(
                        driver.driver_id(),
                        &UvcError::TransferTimeout,
                        now_ns,
                        false,
                        &mut dev,
                        &mut pool
                    ),
                    WatchdogRecoveryOutcome::Healthy
                );
                assert_eq!(
                    driver.poll_frame(&mut dev, &mut pool, 500, 1),
                    Err(UvcError::TransferTimeout)
                );
                UvcError::TransferTimeout
            }
            1 => {
                dev.enqueue_step(UvcReplayStep::Disconnect);
                driver.poll_frame(&mut dev, &mut pool, 500, 4).unwrap_err()
            }
            2 => {
                dev.enqueue_step(UvcReplayStep::Stall);
                driver.poll_frame(&mut dev, &mut pool, 500, 4).unwrap_err()
            }
            3 => {
                dev.enqueue_step(UvcReplayStep::Packet(vec![2, UVC_HDR_EOH | UVC_HDR_ERR]));
                driver.poll_frame(&mut dev, &mut pool, 500, 4).unwrap_err()
            }
            _ => {
                // Stuck FID (same FID bit as pre_fid instead of toggling) -> FidDesync.
                let stuck_flags = UVC_HDR_EOH | UVC_HDR_EOF | if pre_fid { UVC_HDR_FID } else { 0 };
                dev.enqueue_step(UvcReplayStep::Packet(vec![2, stuck_flags, 1, 2]));
                let err = driver.poll_frame(&mut dev, &mut pool, 500, 4).unwrap_err();
                assert_eq!(err, UvcError::FidDesync);
                err
            }
        };

        // On cycle 0, verify rollback from rev 2 -> rev 1; on later cycles verify clean restart.
        let do_rollback = cycle == 0;
        let outcome = sup.handle_fault(
            driver.driver_id(),
            &trigger_err,
            now_ns,
            do_rollback,
            &mut dev,
            &mut pool,
        );
        let restart_at_ns = match outcome {
            WatchdogRecoveryOutcome::RecoveredAfterFault {
                revoked_grants,
                revoked_leases,
                rolled_back_to_revision,
                restart_decision: RestartDecision::ScheduleRestartAt { restart_at_ns, .. },
            } => {
                assert_eq!(revoked_grants, 1, "cycle {cycle} must revoke active grant");
                assert_eq!(revoked_leases, 1, "cycle {cycle} must revoke held lease");
                if do_rollback {
                    assert_eq!(rolled_back_to_revision, Some(1));
                    assert_eq!(sup.registry.installed("uvc-camera").unwrap().revision, 1);
                }
                restart_at_ns
            }
            other => panic!("cycle {cycle} unexpected recovery outcome: {other:?}"),
        };

        // Zero leaks immediately after fault teardown.
        assert_eq!(dev.grants.active_count(), 0);
        assert_eq!(pool.active_leases(), 0);
        assert_eq!(pool.active_bytes(), 0);
        assert_eq!(pool.read(held_lease.id), Err(UvcError::LeaseRevoked));
        assert_eq!(sup.policy.state, ServiceRunState::Backoff);

        // Advance past backoff, relaunch a fresh isolated driver instance, and capture a live frame.
        now_ns = restart_at_ns;
        driver = sup
            .restart_driver(now_ns, 2 + cycle, 1001 + cycle, &mut dev)
            .expect("clean restart after backoff");
        assert_eq!(sup.policy.state, ServiceRunState::Running);
        driver
            .start(&mut dev, UvcPixelFormat::Yuy2, 64, 32)
            .expect("renegotiate after recovery");

        let recovered_frame = make_yuy2_frame(64, 32, seed.wrapping_add(1));
        dev.enqueue_packets(packetize_uvc_frame(
            &recovered_frame,
            512,
            false,
            Some(10_000 + cycle as u32),
            None,
        ));
        next_fid = true;
        let post_lease = driver
            .poll_frame(&mut dev, &mut pool, 700 + cycle, 32)
            .unwrap()
            .expect("post-recovery live frame");
        assert_eq!(
            pool.read(post_lease.id).unwrap().1,
            recovered_frame.as_slice()
        );
        pool.release(post_lease.id).unwrap();
        assert_eq!(pool.active_leases(), 0);

        // Keep policy healthy for the next injection cycle (reset crash-loop counter after verified frame).
        sup.policy.on_manual_start().unwrap();
        now_ns += 1_000_000_000;
    }

    assert_eq!(sup.watchdog_trips, 20);
    assert_eq!(sup.rollbacks, 1);
    assert_eq!(sup.clean_recoveries, 100);
    assert_eq!(dev.quiesce_calls, 100);
    assert_eq!(pool.active_leases(), 0);
    assert_eq!(pool.active_bytes(), 0);
    assert_eq!(pool.total_published(), 200);
    assert_eq!(pool.total_released(), 100);
    assert_eq!(pool.total_revoked(), 100);
    assert_eq!(
        pool.total_published(),
        pool.total_released() + pool.total_revoked()
    );
}
