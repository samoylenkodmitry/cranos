use cranos_runtime::{gpu_service::ClientGrant, vr_bus::*};

const A: ClientGrant = ClientGrant {
    service_generation: 1,
    client_generation: 2,
};
const B: ClientGrant = ClientGrant {
    service_generation: 1,
    client_generation: 3,
};
const STATE: SessionState = SessionState {
    connected: true,
    eye_w: 2064,
    eye_h: 2208,
    codec: Codec::Hevc,
    fps: 120,
    focus: true,
    max_bitrate_mbps: 120,
};

fn game() -> GameAttach {
    GameAttach {
        name: "VR test".into(),
        eye_w: 2064,
        eye_h: 2208,
        fps: 120,
        codec: Codec::Hevc,
    }
}
fn pack(m: Message) -> Vec<u8> {
    let mut v = Vec::new();
    m.encode(&mut v).unwrap();
    v
}
fn drain(b: &mut VrBus, g: ClientGrant) -> Vec<u8> {
    let mut result = Vec::new();
    let mut part = [0; 7];
    while b.has_guest_tx(g) {
        let n = b.drain_guest_tx_into(g, &mut part);
        assert!(n > 0);
        result.extend_from_slice(&part[..n]);
    }
    result
}
fn attach(b: &mut VrBus, g: ClientGrant) {
    b.register_client(g).unwrap();
    let bytes = [pack(Message::Hello), pack(Message::GameAttach(&game()))].concat();
    for chunk in bytes.chunks(3) {
        b.push_guest_rx(g, chunk).unwrap();
    }
    assert_eq!(b.pop_event(g), Some(GuestEvent::Hello));
    assert_eq!(b.pop_event(g), Some(GuestEvent::GameAttach(game())));
    assert!(b.is_attached(g));
    assert_eq!(drain(b, g), pack(Message::HelloAck));
}

#[test]
fn host_frames_roundtrip_across_partial_drains() {
    let mut b = VrBus::new();
    attach(&mut b, A);
    for m in [
        Message::SessionState(STATE),
        Message::Tracking(&[0; 932]),
        Message::RequestIdr,
        Message::InputHold(&[9]),
        Message::Views(&[8; 42]),
        Message::Recenter(&[7]),
        Message::Floor(-1.65),
        Message::MicAudio(&[1; 1200]),
    ] {
        let wire = pack(m);
        b.send(A, Message::decode_host(&wire).unwrap()).unwrap();
        let out = drain(&mut b, A);
        assert_eq!(frame_len(&out[..HEADER_BYTES]).unwrap(), out.len());
        assert_eq!(Message::decode_host(&out).unwrap(), m);
        assert!(Message::decode_host(&out[..out.len() - 1]).is_err());
        assert!(!b.has_any_guest_tx());
    }
}

#[test]
fn one_write_can_carry_multiple_messages_and_an_incomplete_tail() {
    let mut b = VrBus::new();
    attach(&mut b, A);
    let messages = [
        Message::DecoderConfig(&[3, 1]),
        Message::GameScreen(&[]),
        Message::MicWanted(true),
        Message::TrackingWish(12),
        Message::GameAudio {
            format: AudioFormat::Pcm16,
            sequence: 99,
            data: &[2; 1200],
        },
        Message::Haptic {
            hand: 1,
            duration_s: 0.3,
            freq: 81.,
            amplitude: 0.5,
        },
    ];
    let mut wire: Vec<_> = messages.into_iter().flat_map(pack).collect();
    let last = wire.pop().unwrap();
    b.push_guest_rx(A, &wire).unwrap();
    for event in [
        GuestEvent::DecoderConfig(vec![3, 1]),
        GuestEvent::GameScreen(vec![]),
        GuestEvent::MicWanted(true),
        GuestEvent::TrackingWish(12),
        GuestEvent::GameAudio {
            format: AudioFormat::Pcm16,
            sequence: 99,
            data: vec![2; 1200],
        },
    ] {
        assert_eq!(b.pop_event(A), Some(event));
    }
    assert_eq!(b.pop_event(A), None);
    b.push_guest_rx(A, &[last]).unwrap();
    assert_eq!(
        b.pop_event(A),
        Some(GuestEvent::Haptic {
            hand: 1,
            duration_s: 0.3,
            freq: 81.,
            amplitude: 0.5
        })
    );
}

#[test]
fn slow_reader_finishes_partial_tracking_then_receives_latest() {
    let mut b = VrBus::new();
    attach(&mut b, A);
    b.send(A, Message::Tracking(&[0])).unwrap();
    let mut start = [0; 5];
    assert_eq!(b.drain_guest_tx_into(A, &mut start), 5);
    b.send(A, Message::RequestIdr).unwrap();
    for i in 1..=255 {
        b.send(A, Message::Tracking(&[i])).unwrap();
    }
    assert_eq!(
        [start.to_vec(), drain(&mut b, A)].concat(),
        [
            pack(Message::Tracking(&[0])),
            pack(Message::RequestIdr),
            pack(Message::Tracking(&[255]))
        ]
        .concat()
    );
    b.send(A, Message::Tracking(&[2])).unwrap();
    b.send(A, Message::MicAudio(&[1, 0])).unwrap();
    let off = SessionState {
        connected: false,
        ..STATE
    };
    b.send(A, Message::SessionState(off)).unwrap();
    assert_eq!(drain(&mut b, A), pack(Message::SessionState(off)));
}

#[test]
fn peer_failure_and_grant_reuse_do_not_cross_sessions() {
    let mut b = VrBus::new();
    attach(&mut b, A);
    attach(&mut b, B);
    let new = ClientGrant {
        service_generation: 4,
        ..A
    };
    assert_eq!(b.register_client(new), Err(BusError::DuplicateClient));
    assert_eq!(
        b.send(new, Message::RequestIdr),
        Err(BusError::UnknownClient)
    );
    b.send(A, Message::Tracking(&[2])).unwrap();
    b.send(B, Message::Tracking(&[3])).unwrap();
    assert_eq!(
        b.push_guest_rx(A, &pack(Message::HelloAck)),
        Err(BusError::InvalidFrame)
    );
    assert!(!b.is_attached(A));
    assert!(!b.has_guest_tx(A));
    b.push_guest_rx(A, &pack(Message::Hello)).unwrap();
    assert_eq!(b.pop_event(A), Some(GuestEvent::GameDetach));
    assert_eq!(b.pop_event(A), Some(GuestEvent::Hello));
    assert_eq!(
        b.push_guest_rx(A, &pack(Message::MicWanted(true))),
        Err(BusError::InvalidState)
    );
    b.close_client(A);
    b.register_client(new).unwrap();
    assert_eq!(
        b.push_guest_rx(A, &pack(Message::Hello)),
        Err(BusError::UnknownClient)
    );
    assert_eq!(b.pop_event(new), None);
    assert_eq!(drain(&mut b, B), pack(Message::Tracking(&[3])));
    assert!(b.is_attached(B));
}

#[test]
fn malformed_lengths_types_and_nonfinite_numbers_fail_closed() {
    let mut b = VrBus::new();
    b.register_client(A).unwrap();
    for i in [0, 4, 6, 11] {
        let mut bad = pack(Message::Hello);
        bad[i] = 0xff;
        assert!(b.push_guest_rx(A, &bad).is_err());
    }
    assert!(
        b.push_guest_rx(A, &pack(Message::GameAttach(&game())))
            .is_err()
    );
    for m in [
        Message::Floor(f32::NAN),
        Message::MicAudio(&[1]),
        Message::Tracking(&[0; MAX_PAYLOAD + 1]),
        Message::GameAudio {
            format: AudioFormat::Pcm16,
            sequence: 0,
            data: &[0; 1204],
        },
        Message::GameAudio {
            format: AudioFormat::Pcm16,
            sequence: 0,
            data: &[1; 3],
        },
    ] {
        assert!(m.encode(&mut vec![]).is_err());
    }
    b.push_guest_rx(A, &pack(Message::Hello)).unwrap();
    b.push_guest_rx(A, &pack(Message::GameAttach(&game())))
        .unwrap();
    let mut invalid = pack(Message::Haptic {
        hand: 0,
        duration_s: 1.,
        freq: 10.,
        amplitude: 1.,
    });
    invalid[HEADER_BYTES + 9..].copy_from_slice(&f32::NAN.to_le_bytes());
    assert_eq!(b.push_guest_rx(A, &invalid), Err(BusError::InvalidFrame));
    assert_eq!(b.pop_event(A), Some(GuestEvent::GameDetach));
}
#[test]
fn audio_is_bounded_and_control_overflow_cancels_the_attachment() {
    let mut b = VrBus::new();
    attach(&mut b, A);
    for sequence in 0..64 {
        b.push_guest_rx(
            A,
            &pack(Message::GameAudio {
                format: AudioFormat::Opus,
                sequence,
                data: &[3],
            }),
        )
        .unwrap();
    }
    assert!(matches!(
        b.pop_event(A),
        Some(GuestEvent::GameAudio { sequence: 32, .. })
    ));
    b.push_guest_rx(A, &pack(Message::GameDetach)).unwrap();
    assert_eq!(b.pop_event(A), Some(GuestEvent::GameDetach));
    assert_eq!(b.pop_event(A), None);
    b.push_guest_rx(A, &pack(Message::GameAttach(&game())))
        .unwrap();
    for _ in 0..31 {
        b.push_guest_rx(A, &pack(Message::TrackingWish(1))).unwrap();
    }
    assert_eq!(
        b.push_guest_rx(A, &pack(Message::TrackingWish(2))),
        Err(BusError::Capacity)
    );
    assert_eq!(b.pop_event(A), Some(GuestEvent::GameDetach));
    assert!(!b.is_attached(A));
}

#[test]
fn unfoveated_eye_width_stays_within_nvenc_and_quest3_ceiling() {
    use cranos_runtime::vr_bus::{
        DEFAULT_UNFOVEATED_EYE_WIDTH, MAX_NVENC_EYE_HEIGHT, MAX_NVENC_STEREO_WIDTH,
        unfoveated_eye_width,
    };

    // Meta Quest 3 native [2064, 2208] would produce 4128 px stereo width (> 4096 px NVENC max).
    let q3 = unfoveated_eye_width([2064, 2208]);
    assert_eq!(q3, DEFAULT_UNFOVEATED_EYE_WIDTH);
    assert!(q3 * 2 <= MAX_NVENC_STEREO_WIDTH);
    assert_eq!(q3 % 2, 0);

    // Smaller headsets are not upscaled and remain even-aligned.
    assert_eq!(unfoveated_eye_width([1024, 1024]), 1024);
    assert_eq!(unfoveated_eye_width([1201, 1201]), 1200);

    // Ultra-tall native eye aspect stays inside the 4096 px NVENC height ceiling.
    let tall = unfoveated_eye_width([2000, 8000]);
    assert_eq!(tall, 1024);
    assert!(u64::from(tall) * 8000 / 2000 <= u64::from(MAX_NVENC_EYE_HEIGHT));

    // Degenerate zero/tiny extents clamp cleanly to the 64 px floor.
    assert_eq!(unfoveated_eye_width([0, 0]), 64);
    assert_eq!(unfoveated_eye_width([16, 16]), 64);
}

#[test]
fn negotiated_nvenc_eye_size_rejects_out_of_range_and_odd_extents() {
    use cranos_runtime::vr_bus::{
        MAX_NVENC_EYE_HEIGHT, MAX_NVENC_EYE_WIDTH, is_valid_nvenc_eye_size,
    };

    // Valid lower, Quest 3 unfoveated, and upper NVENC bounds.
    assert!(is_valid_nvenc_eye_size([64, 64]));
    assert!(is_valid_nvenc_eye_size([1680, 1796]));
    assert!(is_valid_nvenc_eye_size([MAX_NVENC_EYE_WIDTH, MAX_NVENC_EYE_HEIGHT]));

    // Invalid lower bounds (including degenerate [0, 0] -> negotiated [64, 0]).
    assert!(!is_valid_nvenc_eye_size([0, 0]));
    assert!(!is_valid_nvenc_eye_size([64, 0]));
    assert!(!is_valid_nvenc_eye_size([62, 64]));
    assert!(!is_valid_nvenc_eye_size([64, 62]));

    // Invalid upper bounds (including extreme aspect [64, 8192] and 4128 px stereo).
    assert!(!is_valid_nvenc_eye_size([64, 8192]));
    assert!(!is_valid_nvenc_eye_size([2064, 2208]));
    assert!(!is_valid_nvenc_eye_size([MAX_NVENC_EYE_WIDTH + 2, 1024]));
    assert!(!is_valid_nvenc_eye_size([1024, MAX_NVENC_EYE_HEIGHT + 2]));

    // Odd dimensions are rejected by NVENC.
    assert!(!is_valid_nvenc_eye_size([1025, 1024]));
    assert!(!is_valid_nvenc_eye_size([1024, 1025]));
}
