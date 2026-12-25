use cranos_runtime::config_backup_policy::{
    BackupError, CONFIG_BACKUP_MAGIC, ConfigBundle, ConfigDomain, ConfigSection, ConfigStore,
    ExportMode, MAX_SECTION_PAYLOAD_BYTES, ResetCaller, ResetConfirmation, ResetLevel,
    run_selftest,
};

fn build_sample_store(include_secret_net: bool) -> ConfigStore {
    let mut store = ConfigStore::new();
    for domain in ConfigDomain::ALL {
        let is_secret = include_secret_net && domain == ConfigDomain::NetworkAndFirewall;
        let payload = format!("domain={};ver=1", domain.as_str()).into_bytes();
        let sec =
            ConfigSection::new(domain, domain.default_magic(), 1, is_secret, payload).unwrap();
        store.set_section(sec).unwrap();
    }
    store
}

#[test]
fn crnbck01_roundtrip_every_byte_tamper_and_secret_export_guards() {
    let store = build_sample_store(true);

    // 1. PortableNoSecrets strictly forbids secret-tagged NetworkAndFirewall section.
    assert_eq!(
        store.export_bundle(ExportMode::PortableNoSecrets, 1_700_000_000, None),
        Err(BackupError::PlaintextSecretExportForbidden)
    );

    // Filtering out the secret-tagged domain allows PortableNoSecrets cleanly.
    let safe_domains: Vec<ConfigDomain> = ConfigDomain::ALL
        .into_iter()
        .filter(|d| *d != ConfigDomain::NetworkAndFirewall)
        .collect();
    let portable = store
        .export_bundle(
            ExportMode::PortableNoSecrets,
            1_700_000_001,
            Some(&safe_domains),
        )
        .unwrap();
    let portable_bytes = portable.encode().unwrap();
    assert_eq!(&portable_bytes[..8], CONFIG_BACKUP_MAGIC);
    assert_eq!(ConfigBundle::decode(&portable_bytes).unwrap(), portable);

    // 2. EncryptedOwnerArchive requires both non-zero salt and non-zero auth_tag.
    assert_eq!(
        store.export_bundle(
            ExportMode::EncryptedOwnerArchive {
                salt: [0u8; 16],
                auth_tag: [0xAB; 32],
            },
            1_700_000_002,
            None,
        ),
        Err(BackupError::InvalidEncryptionEnvelope)
    );
    assert_eq!(
        store.export_bundle(
            ExportMode::EncryptedOwnerArchive {
                salt: [0xCD; 16],
                auth_tag: [0u8; 32],
            },
            1_700_000_002,
            None,
        ),
        Err(BackupError::InvalidEncryptionEnvelope)
    );

    let full_enc = store
        .export_bundle(
            ExportMode::EncryptedOwnerArchive {
                salt: [0x5A; 16],
                auth_tag: [0xA5; 32],
            },
            1_700_000_003,
            None,
        )
        .unwrap();
    let enc_bytes = full_enc.encode().unwrap();
    assert_eq!(ConfigBundle::decode(&enc_bytes).unwrap(), full_enc);

    // 3. Every single-byte bit flip across the entire encoded bundle MUST fail closed!
    for idx in 0..enc_bytes.len() {
        let mut flipped = enc_bytes.clone();
        flipped[idx] ^= 0x01;
        assert!(
            ConfigBundle::decode(&flipped).is_err(),
            "bit flip at byte {idx} was not rejected"
        );
    }

    // Oversized section (> 64 KiB) rejected cleanly.
    assert_eq!(
        ConfigSection::new(
            ConfigDomain::AudioAndMedia,
            ConfigDomain::AudioAndMedia.default_magic(),
            1,
            false,
            vec![0u8; MAX_SECTION_PAYLOAD_BYTES + 1],
        ),
        Err(BackupError::OversizedSection)
    );
}

#[test]
fn dry_run_diff_compatibility_and_mid_restore_atomic_rollback() {
    let mut source = ConfigStore::new();
    source
        .set_supported_schema(ConfigDomain::PowerAndThermal, 2)
        .unwrap();
    source
        .set_section(
            ConfigSection::new(
                ConfigDomain::DisplayAndDesktop,
                ConfigDomain::DisplayAndDesktop.default_magic(),
                1,
                false,
                b"dpi=200".to_vec(),
            )
            .unwrap(),
        )
        .unwrap();
    source
        .set_section(
            ConfigSection::new(
                ConfigDomain::AudioAndMedia,
                ConfigDomain::AudioAndMedia.default_magic(),
                1,
                false,
                b"vol=85".to_vec(),
            )
            .unwrap(),
        )
        .unwrap();
    source
        .set_section(
            ConfigSection::new(
                ConfigDomain::InputAndAccessibility,
                ConfigDomain::InputAndAccessibility.default_magic(),
                1,
                false,
                b"layout=us".to_vec(),
            )
            .unwrap(),
        )
        .unwrap();
    source
        .set_section(
            ConfigSection::new(
                ConfigDomain::PowerAndThermal,
                ConfigDomain::PowerAndThermal.default_magic(),
                2,
                false,
                b"fan=quiet_v2".to_vec(),
            )
            .unwrap(),
        )
        .unwrap();

    let bundle_with_v2 = source
        .export_bundle(ExportMode::PortableNoSecrets, 1_700_001_000, None)
        .unwrap();
    let wire_with_v2 = bundle_with_v2.encode().unwrap();

    // Destination supports only schema v1 across all domains and already holds Display (same) & Audio (different).
    let mut dest = ConfigStore::new();
    let orig_disp = ConfigSection::new(
        ConfigDomain::DisplayAndDesktop,
        ConfigDomain::DisplayAndDesktop.default_magic(),
        1,
        false,
        b"dpi=200".to_vec(),
    )
    .unwrap();
    let orig_audio = ConfigSection::new(
        ConfigDomain::AudioAndMedia,
        ConfigDomain::AudioAndMedia.default_magic(),
        1,
        false,
        b"vol=50".to_vec(),
    )
    .unwrap();
    dest.set_section(orig_disp.clone()).unwrap();
    dest.set_section(orig_audio.clone()).unwrap();

    // Dry-run classifies unchanged, updated, added, and future-incompatible accurately without mutation.
    let parsed_v2 = ConfigBundle::decode(&wire_with_v2).unwrap();
    let diff = dest.preview_restore(&parsed_v2);
    assert_eq!(diff.unchanged, vec![ConfigDomain::DisplayAndDesktop]);
    assert_eq!(diff.updated, vec![ConfigDomain::AudioAndMedia]);
    assert_eq!(diff.added, vec![ConfigDomain::InputAndAccessibility]);
    assert_eq!(
        diff.rejected_incompatible,
        vec![ConfigDomain::PowerAndThermal]
    );
    assert!(!diff.can_apply_cleanly());

    // Store-aware decode and apply reject incompatible schema cleanly with zero state mutation.
    assert_eq!(
        ConfigBundle::decode_for_store(&wire_with_v2, &dest),
        Err(BackupError::IncompatibleSchema)
    );
    assert_eq!(
        dest.apply_restore_atomic(&parsed_v2, |_| Ok(())),
        Err(BackupError::IncompatibleSchema)
    );

    // Compatible bundle: fail validator midway on AudioAndMedia (2nd/3rd section) -> atomic rollback!
    let compat_bundle = source
        .export_bundle(
            ExportMode::PortableNoSecrets,
            1_700_001_005,
            Some(&[
                ConfigDomain::DisplayAndDesktop,
                ConfigDomain::InputAndAccessibility,
                ConfigDomain::AudioAndMedia,
            ]),
        )
        .unwrap();
    let before = dest.clone();
    let rollback_err = dest.apply_restore_atomic(&compat_bundle, |sec| {
        if sec.domain == ConfigDomain::AudioAndMedia {
            Err("invalid audio sink mapping")
        } else {
            Ok(())
        }
    });
    assert_eq!(
        rollback_err,
        Err(BackupError::ValidationFailed(
            ConfigDomain::AudioAndMedia,
            "invalid audio sink mapping"
        ))
    );
    // Bit-for-bit identical pre-restore state (InputAndAccessibility rolled back, Audio untouched).
    assert_eq!(dest, before);

    // Succeeding validator commits atomically.
    let ok = dest
        .apply_restore_atomic(&compat_bundle, |_| Ok(()))
        .unwrap();
    assert!(!ok.rolled_back);
    assert_eq!(
        ok.applied,
        vec![
            ConfigDomain::InputAndAccessibility,
            ConfigDomain::AudioAndMedia
        ]
    );
    assert_eq!(ok.unchanged, vec![ConfigDomain::DisplayAndDesktop]);
    assert_eq!(
        dest.section(ConfigDomain::AudioAndMedia).unwrap().payload,
        b"vol=85"
    );
}

#[test]
fn scoped_reset_ladder_and_two_step_factory_reset_challenge_guard() {
    let mut store = build_sample_store(false);

    // 1. ResetDesktopUiOnly clears ONLY DisplayAndDesktop + InputAndAccessibility.
    let ui_reset = store
        .execute_reset(
            ResetCaller::HostOwner,
            ResetLevel::ResetDesktopUiOnly,
            1_000,
            None,
        )
        .unwrap();
    assert_eq!(
        ui_reset.cleared_domains,
        vec![
            ConfigDomain::DisplayAndDesktop,
            ConfigDomain::InputAndAccessibility
        ]
    );
    assert!(
        ui_reset.preserve_user_files
            && ui_reset.preserve_saved_memory
            && ui_reset.preserve_snapshots
    );
    assert!(store.section(ConfigDomain::DisplayAndDesktop).is_none());
    assert!(store.section(ConfigDomain::AudioAndMedia).is_some());

    // 2. ResetNetworkAndFirewall clears ONLY NetworkAndFirewall.
    let net_reset = store
        .execute_reset(
            ResetCaller::HostOwner,
            ResetLevel::ResetNetworkAndFirewall,
            1_001,
            None,
        )
        .unwrap();
    assert_eq!(
        net_reset.cleared_domains,
        vec![ConfigDomain::NetworkAndFirewall]
    );
    assert!(store.section(ConfigDomain::NetworkAndFirewall).is_none());
    assert!(store.section(ConfigDomain::PowerAndThermal).is_some());

    // 3. ResetAllConfigKeepUserData clears all remaining config while preserving files/memory/snapshots.
    let all_keep = store
        .execute_reset(
            ResetCaller::HostOwner,
            ResetLevel::ResetAllConfigKeepUserData,
            1_002,
            None,
        )
        .unwrap();
    assert!(
        all_keep.preserve_user_files
            && all_keep.preserve_saved_memory
            && all_keep.preserve_snapshots
    );
    for domain in ConfigDomain::ALL {
        assert!(store.section(domain).is_none());
    }

    // 4. Re-populate and verify FullFactoryReset security invariants.
    let mut store = build_sample_store(false);
    // Container CANNOT issue challenge or execute any reset.
    assert_eq!(
        store.issue_factory_reset_challenge(ResetCaller::Container(3), 2_000, 60, "WIPE"),
        Err(BackupError::UnauthorizedCaller)
    );
    assert_eq!(
        store.execute_reset(
            ResetCaller::Container(3),
            ResetLevel::FullFactoryReset,
            2_000,
            None
        ),
        Err(BackupError::UnauthorizedCaller)
    );
    assert_eq!(
        store.execute_reset(
            ResetCaller::HostOwner,
            ResetLevel::FullFactoryReset,
            2_000,
            None
        ),
        Err(BackupError::MissingConfirmation)
    );

    // Expired challenge rejected cleanly.
    let ch1 = store
        .issue_factory_reset_challenge(ResetCaller::HostOwner, 2_000, 30, "CONFIRM FACTORY RESET")
        .unwrap();
    let conf1 = ResetConfirmation {
        challenge_id: ch1.challenge_id,
        confirm_digest: ch1.confirm_digest,
    };
    assert_eq!(
        store.execute_reset(
            ResetCaller::HostOwner,
            ResetLevel::FullFactoryReset,
            2_031,
            Some(conf1),
        ),
        Err(BackupError::ChallengeExpired)
    );

    // Fresh challenge succeeds once, then replay fails closed!
    let ch2 = store
        .issue_factory_reset_challenge(ResetCaller::HostOwner, 3_000, 60, "CONFIRM FACTORY RESET")
        .unwrap();
    let mut bad_digest = ch2.confirm_digest;
    bad_digest[0] ^= 0xFF;
    assert_eq!(
        store.execute_reset(
            ResetCaller::HostOwner,
            ResetLevel::FullFactoryReset,
            3_010,
            Some(ResetConfirmation {
                challenge_id: ch2.challenge_id,
                confirm_digest: bad_digest,
            }),
        ),
        Err(BackupError::InvalidConfirmation)
    );

    let conf2 = ResetConfirmation {
        challenge_id: ch2.challenge_id,
        confirm_digest: ch2.confirm_digest,
    };
    let ok = store
        .execute_reset(
            ResetCaller::HostOwner,
            ResetLevel::FullFactoryReset,
            3_015,
            Some(conf2),
        )
        .unwrap();
    assert!(!ok.preserve_user_files && !ok.preserve_saved_memory && !ok.preserve_snapshots);
    assert_eq!(store.user_data_state(), (false, false, false, true));

    // Replay of consumed challenge MUST be denied!
    assert_eq!(
        store.execute_reset(
            ResetCaller::HostOwner,
            ResetLevel::FullFactoryReset,
            3_016,
            Some(conf2)
        ),
        Err(BackupError::ChallengeReplayed)
    );
}

#[test]
fn adversarial_1200_bundle_corrupt_secret_leak_unauthorized_reset_and_selftest() {
    let secret_store = build_sample_store(true);
    let enc_bundle = secret_store
        .export_bundle(
            ExportMode::EncryptedOwnerArchive {
                salt: [0x12; 16],
                auth_tag: [0x34; 32],
            },
            1_700_009_000,
            None,
        )
        .unwrap();
    let wire = enc_bundle.encode().unwrap();

    let mut denied_count = 0usize;
    let mut probe_store = build_sample_store(true);
    let live_ch = probe_store
        .issue_factory_reset_challenge(ResetCaller::HostOwner, 10_000, 120, "OWNER OK")
        .unwrap();

    // 1,200 adversarial probes split across bundle corruption, plaintext secret leaks, and unauthorized resets.
    for round in 0..400usize {
        // A. Bundle tamper / length truncation / bad magic / duplicate domain simulation.
        let mut bad_wire = wire.clone();
        match round % 4 {
            0 => {
                let pos = round % wire.len();
                bad_wire[pos] ^= ((round as u8) & 0x7F).max(1);
            }
            1 => bad_wire.truncate((round % wire.len()).max(1)),
            2 => bad_wire.push(0xAA),
            _ => bad_wire[8] = 99,
        }
        if ConfigBundle::decode(&bad_wire).is_err() {
            denied_count += 1;
        }

        // B. Plaintext secret-leak probes (portable export with secret domain or zero envelope tags).
        let leak_res = if round % 2 == 0 {
            secret_store.export_bundle(ExportMode::PortableNoSecrets, round as u64, None)
        } else {
            secret_store.export_bundle(
                ExportMode::EncryptedOwnerArchive {
                    salt: [0u8; 16],
                    auth_tag: [0u8; 32],
                },
                round as u64,
                None,
            )
        };
        if leak_res.is_err() {
            denied_count += 1;
        }

        // C. Unauthorized / forged / expired factory-reset probes.
        let reset_res = match round % 3 {
            0 => probe_store.execute_reset(
                ResetCaller::Container((round + 1) as u32),
                ResetLevel::FullFactoryReset,
                10_005,
                Some(ResetConfirmation {
                    challenge_id: live_ch.challenge_id,
                    confirm_digest: live_ch.confirm_digest,
                }),
            ),
            1 => {
                let mut forged = live_ch.confirm_digest;
                forged[round % 32] ^= 0x55;
                probe_store.execute_reset(
                    ResetCaller::HostOwner,
                    ResetLevel::FullFactoryReset,
                    10_005,
                    Some(ResetConfirmation {
                        challenge_id: live_ch.challenge_id,
                        confirm_digest: forged,
                    }),
                )
            }
            _ => probe_store.execute_reset(
                ResetCaller::HostOwner,
                ResetLevel::FullFactoryReset,
                10_005,
                Some(ResetConfirmation {
                    challenge_id: live_ch.challenge_id + (round as u64) + 1,
                    confirm_digest: live_ch.confirm_digest,
                }),
            ),
        };
        if reset_res.is_err() {
            denied_count += 1;
        }
    }

    assert_eq!(
        denied_count, 1_200,
        "all 1,200 adversarial probes must fail closed"
    );
    // Original live secret store state stayed completely untouched across all 1,200 attacks!
    assert_eq!(probe_store.user_data_state(), (true, true, true, false));
    assert!(
        probe_store
            .section(ConfigDomain::SecurityPolicies)
            .is_some()
    );

    let report = run_selftest();
    assert!(report.ok, "selftest failed: {}", report.to_json());
}
