use cranos_runtime::dnd_transfer_policy::{
    DndBroker, DndDirectionPolicy, DndError, DndGlobalPolicy, DndItemInput, DndRecoveryOutcome,
    DragParticipant, DropOutcome, OwnerConfirmReason, decode_or_default, decode_policy,
    run_selftest, sanitize_drop_filename, verify_payload_header,
};

fn item<'a>(
    filename: &'a str,
    declared_mime: &'a str,
    header_bytes: &'a [u8],
    declared_size_bytes: u64,
) -> DndItemInput<'a> {
    DndItemInput {
        filename,
        declared_mime,
        header_bytes,
        declared_size_bytes,
    }
}

#[test]
fn hover_drop_single_use_grant_and_sniff_replay_denial() {
    let mut broker = DndBroker::default();
    broker
        .set_container_policy(1, DndDirectionPolicy::HostBidirectional)
        .unwrap();
    broker
        .set_container_policy(2, DndDirectionPolicy::HostBidirectional)
        .unwrap();

    let drag_gen = broker
        .start_drag(
            DragParticipant::HostFileManager,
            &[
                item("photo.png", "image/png", b"\x89PNG\r\n\x1A\nIHDR", 4096),
                item("notes.txt", "text/plain", b"hello world\n", 12),
            ],
            100,
        )
        .unwrap();

    // Before pointer enters any target, no background container may inspect or accept the drag.
    assert_eq!(
        broker.inspect_hovered_drag(DragParticipant::Container(1), drag_gen),
        Err(DndError::NotHoveredTarget)
    );
    assert_eq!(
        broker.inspect_hovered_drag(DragParticipant::Container(2), drag_gen),
        Err(DndError::NotHoveredTarget)
    );
    assert_eq!(
        broker.commit_drop(drag_gen, DragParticipant::Container(1), 110),
        Err(DndError::NotHoveredTarget)
    );

    // Move hover onto Container(1); Container(2) stays blocked.
    broker
        .update_hover_target(drag_gen, Some(DragParticipant::Container(1)))
        .unwrap();
    let inspected = broker
        .inspect_hovered_drag(DragParticipant::Container(1), drag_gen)
        .unwrap();
    assert_eq!(inspected.items.len(), 2);
    assert_eq!(
        broker.inspect_hovered_drag(DragParticipant::Container(2), drag_gen),
        Err(DndError::NotHoveredTarget)
    );
    assert_eq!(
        broker.commit_drop(drag_gen, DragParticipant::Container(2), 115),
        Err(DndError::NotHoveredTarget)
    );

    // Drop commits single-use grant solely for Container(1).
    let DropOutcome::Granted(grant) = broker
        .commit_drop(drag_gen, DragParticipant::Container(1), 120)
        .unwrap()
    else {
        panic!("expected immediate host->container drop grant");
    };
    assert!(grant.brokered_via_host);
    assert_eq!(grant.target, DragParticipant::Container(1));
    assert_eq!(grant.total_bytes, 4108);

    // Replaying commit_drop on already-dropped drag_gen fails with StaleGeneration.
    assert_eq!(
        broker.commit_drop(drag_gen, DragParticipant::Container(1), 125),
        Err(DndError::StaleGeneration)
    );

    // Wrong target or wrong generation fails to consume grant.
    assert_eq!(
        broker.consume_drop_grant(DragParticipant::Container(2), grant.grant_id, drag_gen),
        Err(DndError::TargetMismatch)
    );
    assert_eq!(
        broker.consume_drop_grant(DragParticipant::Container(1), grant.grant_id, drag_gen + 1),
        Err(DndError::StaleGeneration)
    );

    // Exact hovered target consumes once, then replay is rejected as GrantAlreadyConsumed.
    let consumed = broker
        .consume_drop_grant(DragParticipant::Container(1), grant.grant_id, drag_gen)
        .unwrap();
    assert!(consumed.consumed);
    assert_eq!(
        broker.consume_drop_grant(DragParticipant::Container(1), grant.grant_id, drag_gen),
        Err(DndError::GrantAlreadyConsumed)
    );
}

#[test]
fn cancel_participant_close_and_lock_screen_instant_revocation() {
    let mut broker = DndBroker::default();
    broker
        .set_container_policy(1, DndDirectionPolicy::HostBidirectional)
        .unwrap();
    broker
        .set_container_policy(2, DndDirectionPolicy::BrokeredAll)
        .unwrap();
    broker
        .set_container_policy(3, DndDirectionPolicy::BrokeredAll)
        .unwrap();

    // Cancel aborts active drag.
    let g1 = broker
        .start_drag(
            DragParticipant::HostFileManager,
            &[item("doc.pdf", "application/pdf", b"%PDF-1.7\n", 1024)],
            100,
        )
        .unwrap();
    broker
        .update_hover_target(g1, Some(DragParticipant::Container(1)))
        .unwrap();
    assert_eq!(broker.cancel_drag(g1), 1);
    assert!(broker.active_drag().is_none());
    assert_eq!(
        broker.commit_drop(g1, DragParticipant::Container(1), 105),
        Err(DndError::StaleGeneration)
    );

    // Closing source/target participant revokes unconsumed grant.
    let g2 = broker
        .start_drag(
            DragParticipant::HostFileManager,
            &[item(
                "img.jpg",
                "image/jpeg",
                &[0xFF, 0xD8, 0xFF, 0xE0],
                512,
            )],
            200,
        )
        .unwrap();
    broker
        .update_hover_target(g2, Some(DragParticipant::Container(1)))
        .unwrap();
    let DropOutcome::Granted(grant2) = broker
        .commit_drop(g2, DragParticipant::Container(1), 210)
        .unwrap()
    else {
        panic!("expected grant2");
    };
    assert_eq!(
        broker.on_participant_closed(DragParticipant::Container(1)),
        1
    );
    assert_eq!(
        broker.consume_drop_grant(DragParticipant::Container(1), grant2.grant_id, g2),
        Err(DndError::GrantRevoked)
    );

    // Lock screen aborts active drag AND revokes all unconsumed cross-container grants.
    let g3 = broker
        .start_drag(
            DragParticipant::Container(2),
            &[item("note.txt", "text/plain", b"secret", 6)],
            300,
        )
        .unwrap();
    broker
        .update_hover_target(g3, Some(DragParticipant::Container(3)))
        .unwrap();
    let DropOutcome::RequireOwnerConfirm {
        pending_grant_id, ..
    } = broker
        .commit_drop(g3, DragParticipant::Container(3), 310)
        .unwrap()
    else {
        panic!("expected RequireOwnerConfirm");
    };
    let g4 = broker
        .start_drag(
            DragParticipant::Container(2),
            &[item("active.txt", "text/plain", b"live", 4)],
            320,
        )
        .unwrap();
    broker
        .update_hover_target(g4, Some(DragParticipant::HostFileManager))
        .unwrap();

    // Expect 1 active drag + 1 unconsumed grant = 2 revoked immediately on lock screen.
    assert_eq!(broker.on_lock_screen(true), 2);
    assert!(broker.active_drag().is_none());
    assert_eq!(
        broker.start_drag(
            DragParticipant::HostFileManager,
            &[item("x.txt", "text/plain", b"hi", 2)],
            330,
        ),
        Err(DndError::BlockedLockScreen)
    );
    broker.on_lock_screen(false);
    assert_eq!(
        broker.consume_drop_grant(DragParticipant::Container(3), pending_grant_id, g3),
        Err(DndError::GrantRevoked)
    );
}

#[test]
fn all_five_direction_policies_quotas_and_owner_confirm_flow() {
    let mut broker = DndBroker::new(DndGlobalPolicy {
        dnd_enabled: true,
        abort_on_lock_screen: true,
        require_owner_confirm_cross_container: true,
        require_owner_confirm_executable: true,
        max_files_per_drop: 2,
        max_single_file_bytes: 1000,
        max_total_drop_bytes: 1500,
    })
    .unwrap();

    // Default container (0) = Disabled; explicit ReceiveFromHostOnly (1), SendToHostOnly (2),
    // HostBidirectional (3), BrokeredAll (4, 5).
    broker
        .set_container_policy(1, DndDirectionPolicy::ReceiveFromHostOnly)
        .unwrap();
    broker
        .set_container_policy(2, DndDirectionPolicy::SendToHostOnly)
        .unwrap();
    broker
        .set_container_policy(3, DndDirectionPolicy::HostBidirectional)
        .unwrap();
    broker
        .set_container_policy(4, DndDirectionPolicy::BrokeredAll)
        .unwrap();
    broker
        .set_container_policy(5, DndDirectionPolicy::BrokeredAll)
        .unwrap();

    // Disabled (0) and ReceiveFromHostOnly (1) cannot originate drags.
    for src in [0, 1] {
        assert_eq!(
            broker.start_drag(
                DragParticipant::Container(src),
                &[item("a.txt", "text/plain", b"hi", 2)],
                10,
            ),
            Err(DndError::DirectionNotPermitted)
        );
    }

    // SendToHostOnly (2) cannot receive drops from Host.
    let g_host = broker
        .start_drag(
            DragParticipant::HostFileManager,
            &[item("a.txt", "text/plain", b"hi", 2)],
            20,
        )
        .unwrap();
    broker
        .update_hover_target(g_host, Some(DragParticipant::Container(2)))
        .unwrap();
    assert_eq!(
        broker.commit_drop(g_host, DragParticipant::Container(2), 25),
        Err(DndError::DirectionNotPermitted)
    );
    broker.cancel_drag(g_host);

    // HostBidirectional (3) -> BrokeredAll (4) still fails cross-container unless BOTH are BrokeredAll!
    let g_hb = broker
        .start_drag(
            DragParticipant::Container(3),
            &[item("a.txt", "text/plain", b"hi", 2)],
            30,
        )
        .unwrap();
    broker
        .update_hover_target(g_hb, Some(DragParticipant::Container(4)))
        .unwrap();
    assert_eq!(
        broker.commit_drop(g_hb, DragParticipant::Container(4), 35),
        Err(DndError::DirectionNotPermitted)
    );
    broker.cancel_drag(g_hb);

    // BrokeredAll (4) -> BrokeredAll (5) succeeds via host broker & requires explicit owner confirmation.
    let g_cc = broker
        .start_drag(
            DragParticipant::Container(4),
            &[item("clip.png", "image/png", b"\x89PNG\r\n\x1A\n", 100)],
            40,
        )
        .unwrap();
    broker
        .update_hover_target(g_cc, Some(DragParticipant::Container(5)))
        .unwrap();
    let DropOutcome::RequireOwnerConfirm {
        pending_grant_id,
        reason,
        ..
    } = broker
        .commit_drop(g_cc, DragParticipant::Container(5), 45)
        .unwrap()
    else {
        panic!("expected RequireOwnerConfirm");
    };
    assert_eq!(reason, OwnerConfirmReason::CrossContainerBrokered);
    assert_eq!(
        broker.consume_drop_grant(DragParticipant::Container(5), pending_grant_id, g_cc),
        Err(DndError::OwnerConfirmationRequired)
    );
    broker.confirm_pending_drop(pending_grant_id, true).unwrap();
    let cc_grant = broker
        .consume_drop_grant(DragParticipant::Container(5), pending_grant_id, g_cc)
        .unwrap();
    assert!(cc_grant.brokered_via_host);
    assert!(cc_grant.owner_confirmed);

    // Quota limits: >2 files, >1000 single file, >1500 combined drop fail closed.
    assert!(matches!(
        broker.start_drag(
            DragParticipant::HostFileManager,
            &[
                item("1.txt", "text/plain", b"1", 1),
                item("2.txt", "text/plain", b"2", 1),
                item("3.txt", "text/plain", b"3", 1),
            ],
            50,
        ),
        Err(DndError::QuotaExceeded(_))
    ));
    assert!(matches!(
        broker.start_drag(
            DragParticipant::HostFileManager,
            &[item("big.txt", "text/plain", b"big", 1001)],
            51,
        ),
        Err(DndError::QuotaExceeded(_))
    ));
    assert!(matches!(
        broker.start_drag(
            DragParticipant::HostFileManager,
            &[
                item("p1.txt", "text/plain", b"1", 800),
                item("p2.txt", "text/plain", b"2", 800),
            ],
            52,
        ),
        Err(DndError::QuotaExceeded(_))
    ));

    // Declared executable payload triggers OwnerConfirmReason::ExecutablePayload even from Host -> Container.
    let g_exe = broker
        .start_drag(
            DragParticipant::HostFileManager,
            &[item(
                "tool.elf",
                "application/x-executable",
                b"\x7FELF\x02\x01\x01\x00",
                512,
            )],
            60,
        )
        .unwrap();
    broker
        .update_hover_target(g_exe, Some(DragParticipant::Container(1)))
        .unwrap();
    assert!(matches!(
        broker
            .commit_drop(g_exe, DragParticipant::Container(1), 65)
            .unwrap(),
        DropOutcome::RequireOwnerConfirm {
            reason: OwnerConfirmReason::ExecutablePayload,
            ..
        }
    ));
}

#[test]
fn magic_byte_verifier_and_bidi_traversal_filename_guard() {
    // Valid payloads succeed.
    assert!(verify_payload_header("image/png", b"\x89PNG\r\n\x1A\nAAAA", 128).is_ok());
    assert!(verify_payload_header("image/jpeg", &[0xFF, 0xD8, 0xFF, 0xE1], 128).is_ok());
    assert!(verify_payload_header("application/pdf", b"%PDF-1.7\n", 128).is_ok());
    assert!(verify_payload_header("text/plain", b"clean utf8 line", 15).is_ok());

    // Disguised ELF / PE(MZ) / Shebang / Mach-O claiming document, image, or text MIME are rejected!
    for mime in [
        "image/png",
        "image/jpeg",
        "application/pdf",
        "text/plain",
        "application/zip",
    ] {
        assert_eq!(
            verify_payload_header(mime, b"\x7FELF\x02\x01\x01\x00", 512),
            Err(DndError::DisguisedExecutablePayload("ELF"))
        );
        assert_eq!(
            verify_payload_header(mime, b"MZ\x90\x00\x03\x00\x00\x00", 512),
            Err(DndError::DisguisedExecutablePayload("PE/MZ"))
        );
        assert_eq!(
            verify_payload_header(mime, b"#!/bin/sh\necho pwn\n", 512),
            Err(DndError::DisguisedExecutablePayload("shebang"))
        );
        assert_eq!(
            verify_payload_header(mime, &[0xCF, 0xFA, 0xED, 0xFE, 0, 0, 0, 0], 512),
            Err(DndError::DisguisedExecutablePayload("Mach-O"))
        );
    }

    // Wrong magic headers & empty non-zero payloads fail cleanly.
    assert!(matches!(
        verify_payload_header("image/png", b"NOT_PNG_BYTES", 128),
        Err(DndError::MimeMagicMismatch(_))
    ));
    assert!(matches!(
        verify_payload_header("image/png", b"", 1024),
        Err(DndError::MimeMagicMismatch(_))
    ));
    assert!(matches!(
        verify_payload_header("text/plain", b"hi\0null", 7),
        Err(DndError::MimeMagicMismatch(_))
    ));

    // Traversal, separators, whitespace traps, control bytes, and RLO Bidi filename spoofs fail.
    for bad in [
        "",
        " ",
        " leading.txt",
        "trailing.txt ",
        ".",
        "..",
        "../secret.txt",
        "a/b.txt",
        "a\\b.txt",
        "foo..bar.txt",
        "null\0.png",
        "line\nbreak.txt",
        "invoice_\u{202E}gnp.exe",
        "doc\u{202A}test.pdf",
        "doc\u{2066}x.png",
        "doc\u{200F}.txt",
        "bom\u{FEFF}file.txt",
    ] {
        assert!(
            matches!(
                sanitize_drop_filename(bad),
                Err(DndError::UnsafeFilename(_))
            ),
            "unsafe filename must be rejected: {bad:?}"
        );
    }
    assert_eq!(
        sanitize_drop_filename("report 2025.pdf").unwrap(),
        "report 2025.pdf"
    );
}

#[test]
fn adversarial_1200_plus_dnd_spoof_escape_and_disguise_probes() {
    let mut broker = DndBroker::default();
    broker
        .set_container_policy(1, DndDirectionPolicy::HostBidirectional)
        .unwrap();
    broker
        .set_container_policy(2, DndDirectionPolicy::Disabled)
        .unwrap();
    broker
        .set_container_policy(3, DndDirectionPolicy::ReceiveFromHostOnly)
        .unwrap();

    let mut probes_checked = 0usize;

    // 1. Background container sniffing + unauthorized commit + replay across 150 cycles (450 probes).
    let g = broker
        .start_drag(
            DragParticipant::HostFileManager,
            &[item("doc.pdf", "application/pdf", b"%PDF-1.7\n", 512)],
            10,
        )
        .unwrap();
    broker
        .update_hover_target(g, Some(DragParticipant::Container(1)))
        .unwrap();
    for bg in 10u32..160 {
        assert!(
            broker
                .inspect_hovered_drag(DragParticipant::Container(bg), g)
                .is_err()
        );
        assert!(
            broker
                .commit_drop(g, DragParticipant::Container(bg), 20)
                .is_err()
        );
        assert!(
            broker
                .consume_drop_grant(DragParticipant::Container(bg), 1, g)
                .is_err()
        );
        probes_checked += 3;
    }

    // Consume the valid grant once, then verify 100 replays & forged grant IDs fail.
    let DropOutcome::Granted(valid_grant) = broker
        .commit_drop(g, DragParticipant::Container(1), 30)
        .unwrap()
    else {
        panic!("expected valid grant");
    };
    broker
        .consume_drop_grant(DragParticipant::Container(1), valid_grant.grant_id, g)
        .unwrap();
    for offset in 0u64..150 {
        assert!(
            broker
                .consume_drop_grant(DragParticipant::Container(1), valid_grant.grant_id, g)
                .is_err()
        );
        assert!(
            broker
                .consume_drop_grant(
                    DragParticipant::Container(1),
                    valid_grant.grant_id + 1 + offset,
                    g + offset,
                )
                .is_err()
        );
        probes_checked += 2;
    }

    // 2. Disguised executable headers & Bidi/traversal filenames across 400+ start_drag probes.
    let bad_magics: [&[u8]; 4] = [
        b"\x7FELF\x02\x01\x01\x00",
        b"MZ\x90\x00\x03\x00",
        b"#!/usr/bin/env bash\n",
        &[0xFE, 0xED, 0xFA, 0xCF, 0, 0, 0, 0],
    ];
    let bad_mimes = ["image/png", "image/jpeg", "application/pdf", "text/plain"];
    for i in 0..100 {
        let magic = bad_magics[i % bad_magics.len()];
        let mime = bad_mimes[(i / 4) % bad_mimes.len()];
        assert!(
            broker
                .start_drag(
                    DragParticipant::HostFileManager,
                    &[item("innocent.png", mime, magic, 1024)],
                    100 + i as u64,
                )
                .is_err()
        );
        assert!(
            broker
                .start_drag(
                    DragParticipant::HostFileManager,
                    &[item(
                        &format!("photo_{i}\u{202E}gnp.exe"),
                        "image/png",
                        b"\x89PNG\r\n\x1A\n",
                        512,
                    )],
                    200 + i as u64,
                )
                .is_err()
        );
        assert!(
            broker
                .start_drag(
                    DragParticipant::HostFileManager,
                    &[item(
                        &format!("{}escape_{i}.txt", "../".repeat((i % 5) + 1)),
                        "text/plain",
                        b"x",
                        1,
                    )],
                    300 + i as u64,
                )
                .is_err()
        );
        assert!(
            broker
                .start_drag(
                    DragParticipant::Container(if i % 2 == 0 { 2 } else { 3 }),
                    &[item("out.txt", "text/plain", b"leak", 4)],
                    400 + i as u64,
                )
                .is_err()
        );
        probes_checked += 4;
    }

    // 3. Self-drops & stale generations (100 probes).
    for i in 1u64..=100 {
        let dg = broker
            .start_drag(
                DragParticipant::HostFileManager,
                &[item("self.txt", "text/plain", b"ok", 2)],
                1000 + i,
            )
            .unwrap();
        broker
            .update_hover_target(dg, Some(DragParticipant::HostFileManager))
            .unwrap();
        assert_eq!(
            broker.commit_drop(dg, DragParticipant::HostFileManager, 1000 + i),
            Err(DndError::SelfDropRejected)
        );
        assert_eq!(
            broker.update_hover_target(dg.saturating_sub(1), Some(DragParticipant::Container(1))),
            Err(DndError::StaleGeneration)
        );
        probes_checked += 2;
    }

    assert!(
        probes_checked >= 1_200,
        "expected >= 1200 probes, ran {probes_checked}"
    );
}

#[test]
fn crndrg01_persistence_roundtrip_every_byte_tamper_and_selftest() {
    let mut broker = DndBroker::new(DndGlobalPolicy {
        dnd_enabled: true,
        abort_on_lock_screen: true,
        require_owner_confirm_cross_container: false,
        require_owner_confirm_executable: true,
        max_files_per_drop: 12,
        max_single_file_bytes: 32 * 1024 * 1024,
        max_total_drop_bytes: 64 * 1024 * 1024,
    })
    .unwrap();
    broker
        .set_container_policy(10, DndDirectionPolicy::ReceiveFromHostOnly)
        .unwrap();
    broker
        .set_container_policy(20, DndDirectionPolicy::BrokeredAll)
        .unwrap();

    let encoded = broker.encode_policy();
    assert!(encoded.starts_with("CRNDRG01\ncrc32="));

    let decoded = decode_policy(&encoded).unwrap();
    assert_eq!(decoded.global.max_files_per_drop, 12);
    assert_eq!(decoded.container_policies.len(), 2);

    let mut restored = DndBroker::default();
    restored.apply_persisted_policy(&decoded).unwrap();
    assert_eq!(restored.encode_policy(), encoded);

    // Every single byte flip in CRNDRG01 must be detected by CRC32 / parser and reset fail-closed!
    let raw_bytes = encoded.as_bytes();
    for pos in 0..raw_bytes.len() {
        let mut mutated = raw_bytes.to_vec();
        mutated[pos] ^= if mutated[pos] == b'\n' { 0x01 } else { 0x02 };
        if let Ok(mut_str) = core::str::from_utf8(&mutated) {
            if mut_str == encoded {
                continue;
            }
            assert!(
                decode_policy(mut_str).is_err(),
                "byte tamper at offset {pos} unexpectedly succeeded"
            );
            match decode_or_default(mut_str) {
                DndRecoveryOutcome::ResetFailClosed { fallback, .. } => {
                    assert!(!fallback.global.dnd_enabled);
                    assert!(fallback.global.abort_on_lock_screen);
                    assert!(fallback.container_policies.is_empty());
                }
                DndRecoveryOutcome::Recovered(_) => {
                    panic!("tampered CRNDRG01 at offset {pos} unexpectedly recovered");
                }
            }
        }
    }

    let summary = run_selftest().unwrap();
    assert_eq!(summary.successful_drops, 1);
    assert_eq!(summary.blocked_disguised_payloads, 1);
    assert_eq!(summary.blocked_unsafe_filenames, 1);
}
