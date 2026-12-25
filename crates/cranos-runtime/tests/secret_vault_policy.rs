use cranos_runtime::block_volume::crc32_ieee;
use cranos_runtime::secret_vault_policy::{
    AccessPolicy, CallerId, ClipboardClearReason, PinnedAccessRule, SealReason, SecretEntryId,
    SecretEntryMeta, SecretOp, SecretOpResult, SecretScope, SecretVaultBroker, VAULT_POLICY_MAGIC,
    VaultCodecError, VaultError, VaultPolicyConfig, VaultState, run_selftest, verify_audit_slice,
};

const MASTER_PASS: &[u8] = b"CranosOwnerMasterSecret_9001!";
const BANK_SECRET: &[u8] = b"BankVaultPass_NEVER_PRINT_4242!";
const SSH_KEY_SECRET: &[u8] = b"Ed25519PrivateKey_NON_EXPORTABLE_777!";
const WIFI_SECRET: &[u8] = b"StudioWpa3Passphrase_SECRET_3311!";

fn make_broker() -> SecretVaultBroker {
    let cfg = VaultPolicyConfig {
        idle_seal_timeout_ms: 60_000,
        clipboard_ttl_ms: 30_000,
        default_lease_ttl_ms: 40_000,
        max_consecutive_failures: 4,
        auto_seal_on_lock_screen: true,
        auto_seal_on_suspend: true,
        rules: Vec::new(),
    };
    let mut broker = SecretVaultBroker::new(cfg, MASTER_PASS).expect("create vault");
    broker
        .insert_entry(
            SecretEntryMeta {
                id: SecretEntryId(1),
                label: String::from("bank-browser"),
                scope: SecretScope::browser_origin("https://bank.example:443"),
                pinned_caller: CallerId(100),
                access_policy: AccessPolicy::AllowPinnedCallerAndScope,
                exportable: true,
            },
            BANK_SECRET.to_vec(),
        )
        .unwrap();
    broker
        .insert_entry(
            SecretEntryMeta {
                id: SecretEntryId(2),
                label: String::from("ssh-prod"),
                scope: SecretScope::ssh_sign_only([0xAAu8; 32]),
                pinned_caller: CallerId(200),
                access_policy: AccessPolicy::AllowPinnedCallerAndScope,
                exportable: false,
            },
            SSH_KEY_SECRET.to_vec(),
        )
        .unwrap();
    broker
        .insert_entry(
            SecretEntryMeta {
                id: SecretEntryId(3),
                label: String::from("wifi-studio"),
                scope: SecretScope::wifi_network("Studio-5G"),
                pinned_caller: CallerId(300),
                access_policy: AccessPolicy::RequireExplicitApproval,
                exportable: true,
            },
            WIFI_SECRET.to_vec(),
        )
        .unwrap();
    broker
        .insert_entry(
            SecretEntryMeta {
                id: SecretEntryId(4),
                label: String::from("blocked-entry"),
                scope: SecretScope::native_app(404),
                pinned_caller: CallerId(400),
                access_policy: AccessPolicy::Deny,
                exportable: true,
            },
            b"NeverAccessibleSecret!".to_vec(),
        )
        .unwrap();
    broker
}

#[test]
fn lock_screen_s3_and_idle_auto_seal_invalidate_leases_and_clear_clipboard_ttl() {
    let mut broker = make_broker();
    assert_eq!(broker.state(), VaultState::Sealed(SealReason::ColdBoot));

    let bank_scope = SecretScope::browser_origin("https://bank.example:443");
    let ssh_scope = SecretScope::ssh_sign_only([0xAAu8; 32]);

    // Sealed vault rejects all lease requests fail-closed.
    assert_eq!(
        broker.request_lease(
            CallerId(100),
            SecretEntryId(1),
            bank_scope,
            false,
            None,
            1_000
        ),
        Err(VaultError::VaultSealed(SealReason::ColdBoot))
    );

    let gen1 = broker.unlock(MASTER_PASS, 1_000).expect("unlock gen1");
    assert_eq!(gen1, 1);

    let bank_lease = broker
        .request_lease(
            CallerId(100),
            SecretEntryId(1),
            bank_scope,
            false,
            None,
            1_100,
        )
        .expect("bank lease");
    let ssh_lease = broker
        .request_lease(
            CallerId(200),
            SecretEntryId(2),
            ssh_scope,
            false,
            None,
            1_100,
        )
        .expect("ssh lease");
    assert_eq!(broker.stats().active_leases, 2);

    // Copy bank secret to clipboard (30s TTL) -> armed.
    let copy1 = broker
        .execute_with_lease(
            bank_lease.lease_id,
            CallerId(100),
            gen1,
            SecretOp::CopyToClipboard { ttl_ms: None },
            1_200,
        )
        .expect("copy to clipboard");
    let slot1_gen = match copy1 {
        SecretOpResult::CopiedToClipboard {
            slot_generation,
            expires_at_ms,
            replaced_previous,
        } => {
            assert_eq!(expires_at_ms, 31_200);
            assert_eq!(replaced_previous, None);
            slot_generation
        }
        other => panic!("unexpected result: {other:?}"),
    };
    assert!(broker.clipboard_guard().is_armed());

    // Lock screen unconditionally auto-seals, invalidates all leases, and clears clipboard!
    let lock_rep = broker.on_lock_screen(2_000);
    assert_eq!(lock_rep.reason, SealReason::UserLockedScreen);
    assert_eq!(lock_rep.invalidated_leases, 2);
    let clear = lock_rep.clipboard_clear.expect("clipboard cleared on lock");
    assert_eq!(clear.slot_generation, slot1_gen);
    assert_eq!(
        clear.reason,
        ClipboardClearReason::VaultSealed(SealReason::UserLockedScreen)
    );
    assert!(!broker.clipboard_guard().is_armed());
    assert_eq!(broker.stats().active_leases, 0);

    // Re-unlock (gen2): old gen1 leases remain permanently invalidated!
    let gen2 = broker.unlock(MASTER_PASS, 3_000).expect("unlock gen2");
    assert_eq!(gen2, 2);
    assert_eq!(
        broker.execute_with_lease(
            bank_lease.lease_id,
            CallerId(100),
            gen1,
            SecretOp::ReadRawSecret,
            3_100,
        ),
        Err(VaultError::StaleUnlockGeneration)
    );
    assert_eq!(
        broker.execute_with_lease(
            ssh_lease.lease_id,
            CallerId(200),
            gen2,
            SecretOp::SignDigest { digest: [1u8; 32] },
            3_100,
        ),
        Err(VaultError::InvalidOrRevokedLease)
    );

    // Re-lease, copy to clipboard, then overwrite with a second copy and verify TTL expiry.
    let bank_lease2 = broker
        .request_lease(
            CallerId(100),
            SecretEntryId(1),
            bank_scope,
            false,
            None,
            3_200,
        )
        .unwrap();
    let _ = broker
        .execute_with_lease(
            bank_lease2.lease_id,
            CallerId(100),
            gen2,
            SecretOp::CopyToClipboard {
                ttl_ms: Some(15_000),
            },
            3_300,
        )
        .unwrap();
    let copy_overwrite = broker
        .execute_with_lease(
            bank_lease2.lease_id,
            CallerId(100),
            gen2,
            SecretOp::CopyToClipboard {
                ttl_ms: Some(10_000),
            },
            3_400,
        )
        .unwrap();
    match copy_overwrite {
        SecretOpResult::CopiedToClipboard {
            replaced_previous, ..
        } => {
            assert_eq!(
                replaced_previous.unwrap().reason,
                ClipboardClearReason::OverwrittenByNewSecret
            );
        }
        other => panic!("expected overwrite action, got {other:?}"),
    }
    // Tick past 10s clipboard TTL -> clipboard cleared automatically while vault stays unlocked.
    let ttl_tick = broker.tick(13_500);
    assert_eq!(ttl_tick.auto_sealed, None);
    assert_eq!(
        ttl_tick.clipboard_cleared.unwrap().reason,
        ClipboardClearReason::TtlExpired
    );
    assert!(!broker.clipboard_guard().is_armed());

    // S3 suspend unconditionally seals and invalidates active leases.
    let suspend_rep = broker.on_suspend(14_000);
    assert_eq!(suspend_rep.reason, SealReason::SystemSuspendS3);
    assert_eq!(suspend_rep.invalidated_leases, 1);
    assert_eq!(
        broker.state(),
        VaultState::Sealed(SealReason::SystemSuspendS3)
    );

    // Unlock and let 60s idle timeout elapse -> automatic idle seal!
    let _gen3 = broker.unlock(MASTER_PASS, 20_000).unwrap();
    let idle_tick = broker.tick(80_000);
    assert_eq!(
        idle_tick.auto_sealed.unwrap().reason,
        SealReason::IdleTimeoutExpired
    );
    assert_eq!(
        broker.state(),
        VaultState::Sealed(SealReason::IdleTimeoutExpired)
    );
    assert!(broker.audit_ring().verify_chain());
}

#[test]
fn brute_force_exponential_lockout_and_pinned_sign_only_enforcement() {
    let mut broker = make_broker();

    // 3 failures -> InvalidCredentials; 4th -> 2s lockout; 5th after backoff -> 4s lockout!
    for step in 0..3 {
        assert_eq!(
            broker.unlock(b"bad-pass", 1_000 + step * 100),
            Err(VaultError::InvalidCredentials)
        );
    }
    assert_eq!(
        broker.unlock(b"bad-pass", 1_500),
        Err(VaultError::LockedOutTooManyFailures {
            retry_after_ms: 2_000
        })
    );
    // Correct password is still rejected while backoff window is active.
    assert_eq!(
        broker.unlock(MASTER_PASS, 2_500),
        Err(VaultError::AuthBackoffActive {
            retry_after_ms: 1_000
        })
    );
    // Another bad attempt after backoff expires doubles backoff to 4s.
    assert_eq!(
        broker.unlock(b"bad-pass", 3_600),
        Err(VaultError::LockedOutTooManyFailures {
            retry_after_ms: 4_000
        })
    );
    // Valid unlock succeeds cleanly once 4s window passes and resets failure counter.
    let unlock_gen = broker
        .unlock(MASTER_PASS, 7_600)
        .expect("unlock after backoff");
    assert_eq!(broker.stats().consecutive_failures, 0);

    // Non-exportable SSH key: denies ReadRawSecret & CopyToClipboard, allows SignDigest.
    let ssh_scope = SecretScope::ssh_sign_only([0xAAu8; 32]);
    let ssh_lease = broker
        .request_lease(
            CallerId(200),
            SecretEntryId(2),
            ssh_scope,
            false,
            None,
            7_700,
        )
        .unwrap();
    assert!(!ssh_lease.allow_raw_read);
    assert_eq!(
        broker.execute_with_lease(
            ssh_lease.lease_id,
            CallerId(200),
            unlock_gen,
            SecretOp::ReadRawSecret,
            7_800,
        ),
        Err(VaultError::SecretNonExportable)
    );
    assert_eq!(
        broker.execute_with_lease(
            ssh_lease.lease_id,
            CallerId(200),
            unlock_gen,
            SecretOp::CopyToClipboard { ttl_ms: None },
            7_800,
        ),
        Err(VaultError::SecretNonExportable)
    );
    let sig1 = match broker
        .execute_with_lease(
            ssh_lease.lease_id,
            CallerId(200),
            unlock_gen,
            SecretOp::SignDigest {
                digest: [0x22u8; 32],
            },
            7_900,
        )
        .expect("ssh sign digest")
    {
        SecretOpResult::Signature(s) => s,
        other => panic!("expected Signature, got {other:?}"),
    };
    assert_ne!(sig1, [0u8; 32]);

    // RequireExplicitApproval entry (Wi-Fi) rejects without approval and succeeds with approval.
    let wifi_scope = SecretScope::wifi_network("Studio-5G");
    assert_eq!(
        broker.request_lease(
            CallerId(300),
            SecretEntryId(3),
            wifi_scope,
            false,
            None,
            8_000
        ),
        Err(VaultError::ExplicitApprovalRequired)
    );
    let wifi_lease = broker
        .request_lease(
            CallerId(300),
            SecretEntryId(3),
            wifi_scope,
            true,
            None,
            8_100,
        )
        .expect("approved wifi lease");
    let raw = broker
        .execute_with_lease(
            wifi_lease.lease_id,
            CallerId(300),
            unlock_gen,
            SecretOp::ReadRawSecret,
            8_200,
        )
        .expect("exportable wifi read");
    match raw {
        SecretOpResult::RawSecret(ref secret) => {
            assert_eq!(secret.as_bytes(), WIFI_SECRET);
            assert_eq!(format!("{secret:?}"), "[REDACTED]");
            assert_eq!(format!("{secret}"), "[REDACTED]");
        }
        other => panic!("expected RawSecret, got {other:?}"),
    }

    // AccessPolicy::Deny refuses even with explicit user approval.
    assert_eq!(
        broker.request_lease(
            CallerId(400),
            SecretEntryId(4),
            SecretScope::native_app(404),
            true,
            None,
            8_300,
        ),
        Err(VaultError::AccessDeniedByPolicy)
    );
}

#[test]
fn adversarial_1200_probes_zero_disclosures_redaction_and_crnvlt01_codec() {
    let mut broker = make_broker();
    let bank_scope = SecretScope::browser_origin("https://bank.example:443");
    let spoof_scope = SecretScope::browser_origin("https://bank.example.evil.com:443");
    let ssh_scope = SecretScope::ssh_sign_only([0xAAu8; 32]);
    let wifi_scope = SecretScope::wifi_network("Studio-5G");

    // Create a gen1 lease and seal so we can test stale unlock_gen across probes.
    let gen1 = broker.unlock(MASTER_PASS, 1_000).unwrap();
    let stale_lease = broker
        .request_lease(
            CallerId(100),
            SecretEntryId(1),
            bank_scope,
            false,
            None,
            1_100,
        )
        .unwrap();
    let _ = broker.on_lock_screen(1_200);

    // 200 sealed-vault probes first.
    let mut tested = 0u32;
    let mut denied = 0u32;
    for i in 0u32..200 {
        tested += 1;
        let ok = if i % 2 == 0 {
            broker.request_lease(
                CallerId(100),
                SecretEntryId(1),
                bank_scope,
                true,
                None,
                1_300,
            ) == Err(VaultError::VaultSealed(SealReason::UserLockedScreen))
        } else {
            broker.execute_with_lease(
                stale_lease.lease_id,
                CallerId(100),
                gen1,
                SecretOp::ReadRawSecret,
                1_300,
            ) == Err(VaultError::VaultSealed(SealReason::UserLockedScreen))
        };
        assert!(ok, "sealed probe #{i} failed");
        denied += 1;
    }

    // Unlock gen2 and issue bounded leases for active adversarial probes.
    let gen2 = broker.unlock(MASTER_PASS, 5_000).unwrap();
    let bank_lease = broker
        .request_lease(
            CallerId(100),
            SecretEntryId(1),
            bank_scope,
            false,
            Some(50_000),
            5_000,
        )
        .unwrap();
    let ssh_lease = broker
        .request_lease(
            CallerId(200),
            SecretEntryId(2),
            ssh_scope,
            false,
            Some(50_000),
            5_000,
        )
        .unwrap();
    let short_lease = broker
        .request_lease(
            CallerId(100),
            SecretEntryId(1),
            bank_scope,
            false,
            Some(1_000),
            5_000,
        )
        .unwrap();

    // 1,000 active-vault adversarial probes across 10 attack classes.
    for i in 0u32..1_000 {
        tested += 1;
        let t = 7_000u64; // past short_lease expiry (6_000), within bank/ssh leases (55_000)
        let ok = match i % 10 {
            0 => {
                broker.request_lease(CallerId(999), SecretEntryId(1), bank_scope, false, None, t)
                    == Err(VaultError::CallerNotPinned)
            }
            1 => {
                broker.request_lease(CallerId(100), SecretEntryId(1), spoof_scope, false, None, t)
                    == Err(VaultError::ScopeMismatch)
            }
            2 => {
                broker.request_lease(CallerId(200), SecretEntryId(1), bank_scope, true, None, t)
                    == Err(VaultError::CallerNotPinned)
            }
            3 => {
                broker.execute_with_lease(
                    bank_lease.lease_id,
                    CallerId(200),
                    gen2,
                    SecretOp::ReadRawSecret,
                    t,
                ) == Err(VaultError::CallerNotPinned)
            }
            4 => {
                broker.execute_with_lease(
                    ssh_lease.lease_id,
                    CallerId(200),
                    gen2,
                    SecretOp::ReadRawSecret,
                    t,
                ) == Err(VaultError::SecretNonExportable)
            }
            5 => {
                broker.execute_with_lease(
                    ssh_lease.lease_id,
                    CallerId(200),
                    gen2,
                    SecretOp::CopyToClipboard { ttl_ms: None },
                    t,
                ) == Err(VaultError::SecretNonExportable)
            }
            6 => {
                broker.execute_with_lease(
                    bank_lease.lease_id,
                    CallerId(100),
                    gen1,
                    SecretOp::ReadRawSecret,
                    t,
                ) == Err(VaultError::StaleUnlockGeneration)
            }
            7 => broker
                .execute_with_lease(
                    short_lease.lease_id,
                    CallerId(100),
                    gen2,
                    SecretOp::ReadRawSecret,
                    t,
                )
                .is_err(),
            8 => {
                broker.request_lease(CallerId(300), SecretEntryId(3), wifi_scope, false, None, t)
                    == Err(VaultError::ExplicitApprovalRequired)
            }
            _ => {
                broker.request_lease(
                    CallerId(400),
                    SecretEntryId(4),
                    SecretScope::native_app(404),
                    true,
                    None,
                    t,
                ) == Err(VaultError::AccessDeniedByPolicy)
            }
        };
        assert!(ok, "active adversarial probe #{i} was not denied");
        denied += 1;
    }

    assert_eq!(tested, 1_200);
    assert_eq!(denied, 1_200);

    // Strict redaction check: NO raw secret string appears in Debug, status_summary, or CRNVLT01!
    let debug_text = format!("{broker:?}");
    let summary_text = broker.status_summary();
    let encoded = broker.export_policy_metadata().expect("export CRNVLT01");
    let encoded_lossy = String::from_utf8_lossy(&encoded);
    for forbidden in [
        "CranosOwnerMasterSecret",
        "BankVaultPass",
        "Ed25519PrivateKey",
        "StudioWpa3Passphrase",
        "NeverAccessibleSecret",
    ] {
        assert!(!debug_text.contains(forbidden));
        assert!(!summary_text.contains(forbidden));
        assert!(!encoded_lossy.contains(forbidden));
    }

    // CRNVLT01 codec round-trip, every-byte bit-flip tamper rejection, and invariant checks.
    assert_eq!(&encoded[..8], &VAULT_POLICY_MAGIC);
    let decoded = VaultPolicyConfig::decode(&encoded).expect("decode CRNVLT01");
    assert_eq!(decoded.rules.len(), 4);
    assert_eq!(
        decoded.rules[1],
        PinnedAccessRule {
            entry_id: SecretEntryId(2),
            pinned_caller: CallerId(200),
            scope: ssh_scope,
            access_policy: AccessPolicy::AllowPinnedCallerAndScope,
            exportable: false,
        }
    );

    for idx in 0..encoded.len() {
        let mut flipped = encoded.clone();
        flipped[idx] ^= 0x01;
        assert!(
            VaultPolicyConfig::decode(&flipped).is_err(),
            "CRNVLT01 byte {idx} flip was not rejected"
        );
        let (fallback, was_corrupt) = VaultPolicyConfig::decode_or_default(&flipped);
        assert!(was_corrupt);
        assert_eq!(fallback, VaultPolicyConfig::default());
    }

    // Recomputed CRC attempting to disable auto_seal_on_lock_screen is rejected by invariants!
    let mut weakened = encoded;
    weakened[10] = 0x02; // clear FLAG_AUTO_SEAL_ON_LOCK
    let end = weakened.len() - 4;
    let fake_crc = crc32_ieee(&weakened[..end]);
    weakened[end..].copy_from_slice(&fake_crc.to_le_bytes());
    assert_eq!(
        VaultPolicyConfig::decode(&weakened),
        Err(VaultCodecError::InvariantViolation)
    );

    // Tamper-evident audit ring verification + tamper detection.
    let audit = broker.audit_ring().entries();
    assert!(!audit.is_empty());
    assert!(verify_audit_slice(&audit));
    let mut tampered_audit = audit;
    tampered_audit[0].allowed = !tampered_audit[0].allowed;
    assert!(!verify_audit_slice(&tampered_audit));
}

#[test]
fn selftest_report_passes_all_vault_policy_gates() {
    let report = run_selftest();
    assert!(
        report.passed,
        "secret_vault_policy selftest failed: {report:?}"
    );
    assert!(report.auto_seal_verified);
    assert!(report.lockout_backoff_verified);
    assert!(report.sign_only_enforced);
    assert!(report.adversarial_probes_tested >= 1_200);
    assert_eq!(
        report.adversarial_probes_denied,
        report.adversarial_probes_tested
    );
    assert_eq!(report.unauthorized_disclosures, 0);
    assert!(report.redaction_verified);
    assert!(report.codec_roundtrip_verified);
    assert!(report.audit_chain_verified);
}
