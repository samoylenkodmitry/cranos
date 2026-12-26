use cranos_runtime::package_update_policy::{
    BeginTxRequest, CachedArtifact, ContainerId, LayerDigest, PACKAGE_LEDGER_MAGIC, PackageError,
    PackageLedgerError, PackageLedgerSnapshot, PackageSource, PackageTxManager, PackageTxState,
    ResolveOutcome, RollbackReason, SemVer, decode_ledger, decode_ledger_or_default, encode_ledger,
    run_selftest,
};

fn digest_with(tag: u8) -> [u8; 32] {
    [tag; 32]
}

fn full_commit(
    mgr: &mut PackageTxManager,
    req: BeginTxRequest,
    offline: bool,
    size_bytes: u64,
    now_ms: u64,
) -> Result<(ResolveOutcome, SemVer), PackageError> {
    let digest = req.expected_sha256;
    let tx = mgr.begin_transaction(req, now_ms)?;
    assert_eq!(mgr.tx_state(tx), Some(PackageTxState::Queued));
    let resolved = mgr.resolve_artifact(tx, offline, size_bytes, now_ms)?;
    assert_eq!(mgr.tx_state(tx), Some(PackageTxState::Resolving));
    mgr.verify_digest_and_signature(tx, digest, true)?;
    assert_eq!(mgr.tx_state(tx), Some(PackageTxState::VerifiedDigest));
    mgr.stage_artifact(tx, true)?;
    assert_eq!(mgr.tx_state(tx), Some(PackageTxState::Staged));
    mgr.run_health_check(tx, true)?;
    assert_eq!(mgr.tx_state(tx), Some(PackageTxState::HealthChecked));
    let rev = mgr.commit(tx, now_ms + 50)?;
    assert_eq!(mgr.tx_state(tx), None);
    Ok((resolved, rev.version))
}

#[test]
fn atomic_install_upgrade_failure_preservation_and_owner_rollback() {
    let mut mgr = PackageTxManager::new(128 * 1024 * 1024);
    let layer_v1 = LayerDigest(digest_with(0x11));
    let layer_v2 = LayerDigest(digest_with(0x22));
    let layer_bad = LayerDigest(digest_with(0x99));

    // Install v1.0.0 from NativeCranOs.
    let (res1, v1) = full_commit(
        &mut mgr,
        BeginTxRequest {
            canonical_id: String::from("cran-editor"),
            target_version: SemVer::new(1, 0, 0),
            source: PackageSource::NativeCranOs,
            expected_sha256: digest_with(0x01),
            target_layer: Some(layer_v1),
            allow_owner_downgrade: false,
        },
        false,
        4 * 1024 * 1024,
        1_000,
    )
    .expect("install v1.0.0");
    assert_eq!(res1, ResolveOutcome::NetworkFetched);
    assert_eq!(v1, SemVer::new(1, 0, 0));
    assert_eq!(mgr.stats().active_staging_slots, 0);

    // Upgrade to v1.2.0 from LinuxOfficialRepo.
    let (_, v2) = full_commit(
        &mut mgr,
        BeginTxRequest {
            canonical_id: String::from("cran-editor"),
            target_version: SemVer::new(1, 2, 0),
            source: PackageSource::LinuxOfficialRepo,
            expected_sha256: digest_with(0x02),
            target_layer: Some(layer_v2),
            allow_owner_downgrade: false,
        },
        false,
        6 * 1024 * 1024,
        2_000,
    )
    .expect("upgrade v1.2.0");
    assert_eq!(v2, SemVer::new(1, 2, 0));
    assert_eq!(
        mgr.installed("cran-editor")
            .unwrap()
            .previous_good
            .unwrap()
            .version,
        SemVer::new(1, 0, 0)
    );

    // Digest mismatch on v1.3.0 rolls back atomically and leaves v1.2.0 active.
    let tx_digest = mgr
        .begin_transaction(
            BeginTxRequest {
                canonical_id: String::from("cran-editor"),
                target_version: SemVer::new(1, 3, 0),
                source: PackageSource::LinuxAurBuild,
                expected_sha256: digest_with(0x03),
                target_layer: Some(layer_bad),
                allow_owner_downgrade: false,
            },
            3_000,
        )
        .unwrap();
    mgr.resolve_artifact(tx_digest, false, 1024, 3_000).unwrap();
    assert_eq!(
        mgr.verify_digest_and_signature(tx_digest, digest_with(0xFF), true),
        Err(PackageError::DigestMismatch)
    );
    assert_eq!(
        mgr.installed("cran-editor").unwrap().active.version,
        SemVer::new(1, 2, 0)
    );
    assert_eq!(mgr.stats().active_staging_slots, 0);

    // Staging I/O error on v1.3.0 rolls back atomically and leaves v1.2.0 active.
    let tx_stage = mgr
        .begin_transaction(
            BeginTxRequest {
                canonical_id: String::from("cran-editor"),
                target_version: SemVer::new(1, 3, 0),
                source: PackageSource::LinuxAurBuild,
                expected_sha256: digest_with(0x03),
                target_layer: Some(layer_bad),
                allow_owner_downgrade: false,
            },
            3_100,
        )
        .unwrap();
    mgr.resolve_artifact(tx_stage, false, 1024, 3_100).unwrap();
    mgr.verify_digest_and_signature(tx_stage, digest_with(0x03), true)
        .unwrap();
    assert_eq!(
        mgr.stage_artifact(tx_stage, false),
        Err(PackageError::StagingFailed)
    );
    assert_eq!(mgr.layers().get(layer_bad), None);
    assert_eq!(mgr.stats().active_staging_slots, 0);

    // Post-staging smoke-test failure rolls back atomically and deletes transient layer_bad!
    let tx_health = mgr
        .begin_transaction(
            BeginTxRequest {
                canonical_id: String::from("cran-editor"),
                target_version: SemVer::new(1, 3, 0),
                source: PackageSource::WindowsManifest,
                expected_sha256: digest_with(0x03),
                target_layer: Some(layer_bad),
                allow_owner_downgrade: false,
            },
            3_200,
        )
        .unwrap();
    mgr.resolve_artifact(tx_health, false, 1024, 3_200).unwrap();
    mgr.verify_digest_and_signature(tx_health, digest_with(0x03), true)
        .unwrap();
    mgr.stage_artifact(tx_health, true).unwrap();
    assert_eq!(mgr.stats().active_staging_slots, 1);
    assert_eq!(
        mgr.run_health_check(tx_health, false),
        Err(PackageError::HealthCheckFailed)
    );
    assert_eq!(mgr.stats().active_staging_slots, 0);
    assert_eq!(mgr.layers().get(layer_bad), None);
    assert_eq!(
        mgr.installed("cran-editor").unwrap().active.version,
        SemVer::new(1, 2, 0)
    );

    // Owner-authorized atomic rollback restores v1.0.0; unauthorized rollback fails closed.
    assert_eq!(
        mgr.rollback_installed("cran-editor", false, 4_000),
        Err(PackageError::OwnerApprovalRequired)
    );
    let restored = mgr
        .rollback_installed("cran-editor", true, 4_100)
        .expect("owner rollback to v1.0.0");
    assert_eq!(restored.version, SemVer::new(1, 0, 0));
    assert_eq!(
        mgr.installed("cran-editor").unwrap().active.version,
        SemVer::new(1, 0, 0)
    );
}

#[test]
fn offline_cache_reuse_lru_pin_protection_and_layer_ref_guard_gc() {
    // 10 KiB cache quota to exercise exact LRU eviction & pin preservation.
    let mut mgr = PackageTxManager::new(10 * 1024);

    // Seed two verified cached entries (4 KiB pinned + 4 KiB unpinned).
    mgr.cache_mut()
        .insert(
            CachedArtifact {
                canonical_id: String::from("pinned-tool"),
                version: SemVer::new(1, 0, 0),
                sha256: digest_with(0x41),
                source: PackageSource::LocalOfflineBundle,
                size_bytes: 4 * 1024,
                pinned: true,
                last_used_ms: 100,
            },
            &[],
        )
        .unwrap();
    mgr.cache_mut()
        .insert(
            CachedArtifact {
                canonical_id: String::from("lru-evictable"),
                version: SemVer::new(1, 0, 0),
                sha256: digest_with(0x42),
                source: PackageSource::NativeCranOs,
                size_bytes: 4 * 1024,
                pinned: false,
                last_used_ms: 200,
            },
            &[],
        )
        .unwrap();

    // Offline install of cached `pinned-tool` succeeds with 0 network calls!
    let (outcome, _) = full_commit(
        &mut mgr,
        BeginTxRequest {
            canonical_id: String::from("pinned-tool"),
            target_version: SemVer::new(1, 0, 0),
            source: PackageSource::LocalOfflineBundle,
            expected_sha256: digest_with(0x41),
            target_layer: None,
            allow_owner_downgrade: false,
        },
        true,
        4 * 1024,
        300,
    )
    .expect("offline cache hit");
    assert_eq!(outcome, ResolveOutcome::OfflineCacheHit);
    assert_eq!(mgr.stats().network_fetches, 0);
    assert_eq!(mgr.stats().offline_cache_hits, 1);

    // Offline install of uncached package fails closed with OfflineCacheMiss and 0 network calls.
    let tx_miss = mgr
        .begin_transaction(
            BeginTxRequest {
                canonical_id: String::from("not-in-cache"),
                target_version: SemVer::new(1, 0, 0),
                source: PackageSource::NativeCranOs,
                expected_sha256: digest_with(0x43),
                target_layer: None,
                allow_owner_downgrade: false,
            },
            400,
        )
        .unwrap();
    assert_eq!(
        mgr.resolve_artifact(tx_miss, true, 2 * 1024, 400),
        Err(PackageError::OfflineCacheMiss)
    );
    assert_eq!(mgr.stats().network_fetches, 0);

    // Inserting a 5 KiB entry evicts unpinned `lru-evictable` (4 KiB) while preserving `pinned-tool`.
    mgr.cache_mut()
        .insert(
            CachedArtifact {
                canonical_id: String::from("new-entry"),
                version: SemVer::new(1, 0, 0),
                sha256: digest_with(0x44),
                source: PackageSource::NativeCranOs,
                size_bytes: 5 * 1024,
                pinned: true,
                last_used_ms: 500,
            },
            &[],
        )
        .unwrap();
    assert_eq!(mgr.cache().evictions(), 1);
    assert_eq!(mgr.cache().used_bytes(), 9 * 1024);

    // Inserting another 4 KiB entry when only pinned items remain fails closed (CacheQuotaExceeded).
    assert_eq!(
        mgr.cache_mut().insert(
            CachedArtifact {
                canonical_id: String::from("overflow-entry"),
                version: SemVer::new(1, 0, 0),
                sha256: digest_with(0x45),
                source: PackageSource::NativeCranOs,
                size_bytes: 4 * 1024,
                pinned: false,
                last_used_ms: 600,
            },
            &[],
        ),
        Err(PackageError::CacheQuotaExceeded)
    );

    // Container layer reference-count GC protection.
    let base_layer = LayerDigest(digest_with(0xB1));
    let app_layer = LayerDigest(digest_with(0xB2));
    let stale_layer = LayerDigest(digest_with(0xB3));
    mgr.layers_mut().register_layer(base_layer, 80_000).unwrap();
    mgr.layers_mut().register_layer(app_layer, 20_000).unwrap();
    mgr.layers_mut()
        .register_layer(stale_layer, 15_000)
        .unwrap();
    mgr.layers_mut()
        .attach_container(base_layer, ContainerId(1))
        .unwrap();
    mgr.layers_mut()
        .attach_container(base_layer, ContainerId(2))
        .unwrap();
    mgr.layers_mut()
        .attach_container(app_layer, ContainerId(1))
        .unwrap();

    assert_eq!(
        mgr.delete_layer(base_layer),
        Err(PackageError::LayerInUseByContainer { ref_count: 2 })
    );
    let gc1 = mgr.gc_unreferenced_layers();
    assert_eq!(gc1.reclaimed_layers, 1);
    assert_eq!(gc1.reclaimed_bytes, 15_000);
    assert!(mgr.layers().get(stale_layer).is_none());
    assert!(mgr.layers().get(base_layer).is_some());

    // Detach Container 1 -> app_layer now reaches ref_count 0 and GC reclaims it while base_layer stays.
    mgr.layers_mut()
        .detach_container(base_layer, ContainerId(1))
        .unwrap();
    mgr.layers_mut()
        .detach_container(app_layer, ContainerId(1))
        .unwrap();
    let gc2 = mgr.gc_unreferenced_layers();
    assert_eq!(gc2.reclaimed_layers, 1);
    assert_eq!(gc2.reclaimed_bytes, 20_000);
    assert_eq!(mgr.layers().get(base_layer).unwrap().ref_count(), 1);
}

#[test]
fn adversarial_1200_probes_100_churn_cycles_and_crnpkg01_ledger_tamper() {
    let mut mgr = PackageTxManager::new(64 * 1024 * 1024);
    let pinned_layer = LayerDigest(digest_with(0xC1));
    full_commit(
        &mut mgr,
        BeginTxRequest {
            canonical_id: String::from("core-app"),
            target_version: SemVer::new(2, 0, 0),
            source: PackageSource::NativeCranOs,
            expected_sha256: digest_with(0xC1),
            target_layer: Some(pinned_layer),
            allow_owner_downgrade: false,
        },
        false,
        2 * 1024 * 1024,
        1_000,
    )
    .unwrap();
    mgr.layers_mut()
        .attach_container(pinned_layer, ContainerId(77))
        .unwrap();

    let mut tested = 0u32;
    let mut denied = 0u32;
    for i in 0u32..1_200 {
        tested += 1;
        let ok = match i % 8 {
            // 0: Silent version downgrade denied.
            0 => {
                mgr.begin_transaction(
                    BeginTxRequest {
                        canonical_id: String::from("core-app"),
                        target_version: SemVer::new(1, 9, i % 10),
                        source: PackageSource::NativeCranOs,
                        expected_sha256: digest_with(0xD1),
                        target_layer: None,
                        allow_owner_downgrade: false,
                    },
                    2_000,
                ) == Err(PackageError::DowngradeDenied)
            }
            // 1: Path-traversal or control-character package names denied.
            1 => {
                let bad_name = match (i / 8) % 4 {
                    0 => "../evil",
                    1 => "a/b/c",
                    2 => "bad\0name",
                    _ => "..",
                };
                mgr.begin_transaction(
                    BeginTxRequest {
                        canonical_id: String::from(bad_name),
                        target_version: SemVer::new(1, 0, 0),
                        source: PackageSource::LinuxAurBuild,
                        expected_sha256: digest_with(0xD2),
                        target_layer: None,
                        allow_owner_downgrade: false,
                    },
                    2_000,
                ) == Err(PackageError::InvalidPackageName)
            }
            // 2: Zero SHA-256 digest denied.
            2 => {
                mgr.begin_transaction(
                    BeginTxRequest {
                        canonical_id: String::from("zero-app"),
                        target_version: SemVer::new(1, 0, 0),
                        source: PackageSource::NativeCranOs,
                        expected_sha256: [0u8; 32],
                        target_layer: None,
                        allow_owner_downgrade: false,
                    },
                    2_000,
                ) == Err(PackageError::InvalidDigest)
            }
            // 3: Deleting layer pinned by active container denied.
            3 => {
                mgr.delete_layer(pinned_layer)
                    == Err(PackageError::LayerInUseByContainer { ref_count: 1 })
            }
            // 4: Phase-skipping from Queued straight to stage_artifact or commit denied.
            4 => {
                let tx = mgr
                    .begin_transaction(
                        BeginTxRequest {
                            canonical_id: String::from("skip-stage"),
                            target_version: SemVer::new(1, 0, 0),
                            source: PackageSource::NativeCranOs,
                            expected_sha256: digest_with(0xD4),
                            target_layer: None,
                            allow_owner_downgrade: false,
                        },
                        2_000,
                    )
                    .unwrap();
                let res = mgr.stage_artifact(tx, true) == Err(PackageError::InvalidPhaseTransition)
                    && mgr.commit(tx, 2_001) == Err(PackageError::InvalidPhaseTransition);
                mgr.abort_transaction(tx, RollbackReason::Cancelled)
                    .unwrap();
                res
            }
            // 5: Bad signature rolls back cleanly.
            5 => {
                let tx = mgr
                    .begin_transaction(
                        BeginTxRequest {
                            canonical_id: String::from("bad-sig-app"),
                            target_version: SemVer::new(1, 0, 0),
                            source: PackageSource::LinuxOfficialRepo,
                            expected_sha256: digest_with(0xD5),
                            target_layer: None,
                            allow_owner_downgrade: false,
                        },
                        2_000,
                    )
                    .unwrap();
                mgr.resolve_artifact(tx, false, 4096, 2_000).unwrap();
                mgr.verify_digest_and_signature(tx, digest_with(0xD5), false)
                    == Err(PackageError::SignatureVerificationFailed)
            }
            // 6: Digest mismatch rolls back cleanly.
            6 => {
                let tx = mgr
                    .begin_transaction(
                        BeginTxRequest {
                            canonical_id: String::from("bad-hash-app"),
                            target_version: SemVer::new(1, 0, 0),
                            source: PackageSource::WindowsManifest,
                            expected_sha256: digest_with(0xD6),
                            target_layer: None,
                            allow_owner_downgrade: false,
                        },
                        2_000,
                    )
                    .unwrap();
                mgr.resolve_artifact(tx, false, 4096, 2_000).unwrap();
                mgr.verify_digest_and_signature(tx, digest_with(0xEE), true)
                    == Err(PackageError::DigestMismatch)
            }
            // 7: Uncached offline fetch fails closed.
            _ => {
                let tx = mgr
                    .begin_transaction(
                        BeginTxRequest {
                            canonical_id: String::from("offline-miss-app"),
                            target_version: SemVer::new(1, 0, 0),
                            source: PackageSource::LocalOfflineBundle,
                            expected_sha256: digest_with(0xD7),
                            target_layer: None,
                            allow_owner_downgrade: false,
                        },
                        2_000,
                    )
                    .unwrap();
                mgr.resolve_artifact(tx, true, 4096, 2_000) == Err(PackageError::OfflineCacheMiss)
            }
        };
        assert!(ok, "adversarial probe #{i} was not denied");
        denied += 1;
    }
    assert_eq!(tested, 1_200);
    assert_eq!(denied, 1_200);
    assert_eq!(
        mgr.installed("core-app").unwrap().active.version,
        SemVer::new(2, 0, 0)
    );

    // 100 consecutive install/upgrade/abort/power-loss churn cycles -> 0 leaked staging slots.
    for cycle in 0u32..100 {
        let mut d = [0x66u8; 32];
        d[0..4].copy_from_slice(&cycle.to_le_bytes());
        let tx = mgr
            .begin_transaction(
                BeginTxRequest {
                    canonical_id: String::from("churn-pkg"),
                    target_version: SemVer::new(1, 0, cycle + 1),
                    source: PackageSource::NativeCranOs,
                    expected_sha256: d,
                    target_layer: Some(LayerDigest(d)),
                    allow_owner_downgrade: false,
                },
                5_000 + u64::from(cycle),
            )
            .unwrap();
        mgr.resolve_artifact(tx, false, 32 * 1024, 5_000 + u64::from(cycle))
            .unwrap();
        mgr.verify_digest_and_signature(tx, d, true).unwrap();
        mgr.stage_artifact(tx, true).unwrap();
        match cycle % 3 {
            0 => {
                mgr.run_health_check(tx, true).unwrap();
                mgr.commit(tx, 5_000 + u64::from(cycle)).unwrap();
            }
            1 => {
                assert_eq!(
                    mgr.run_health_check(tx, false),
                    Err(PackageError::HealthCheckFailed)
                );
            }
            _ => {
                assert_eq!(mgr.recover_all_after_power_loss(), 1);
            }
        }
        assert_eq!(mgr.stats().active_staging_slots, 0);
        assert_eq!(mgr.stats().active_transactions, 0);
    }

    // CRNPKG01 encode/decode exact round-trip + every-byte tamper rejection.
    let snap = mgr.snapshot();
    let encoded = encode_ledger(&snap).expect("encode CRNPKG01");
    assert_eq!(&encoded[..8], &PACKAGE_LEDGER_MAGIC);
    let decoded = decode_ledger(&encoded).expect("decode CRNPKG01");
    assert_eq!(decoded, snap);
    let restored = PackageTxManager::from_snapshot(decoded).expect("restore manager from CRNPKG01");
    assert_eq!(
        restored.installed("core-app").unwrap().active.version,
        SemVer::new(2, 0, 0)
    );

    for idx in 0..encoded.len() {
        let mut flipped = encoded.clone();
        flipped[idx] ^= 0x01;
        assert!(
            decode_ledger(&flipped).is_err(),
            "CRNPKG01 byte {idx} flip was not rejected"
        );
        let (fallback, was_corrupt) = decode_ledger_or_default(&flipped);
        assert!(was_corrupt);
        assert_eq!(fallback, PackageLedgerSnapshot::default());
    }
    assert_eq!(
        decode_ledger(&encoded[..10]),
        Err(PackageLedgerError::Truncated)
    );
}

#[test]
fn selftest_report_passes_all_package_update_gates() {
    let report = run_selftest();
    assert!(
        report.passed,
        "package_update_policy selftest failed: {report:?}"
    );
    assert!(report.atomic_tx_verified);
    assert!(report.offline_cache_verified);
    assert!(report.layer_ref_guard_verified);
    assert!(report.adversarial_probes_tested >= 1_200);
    assert_eq!(
        report.adversarial_probes_denied,
        report.adversarial_probes_tested
    );
    assert_eq!(report.unauthorized_mutations, 0);
    assert_eq!(report.churn_cycles_completed, 100);
    assert_eq!(report.leaked_staging_slots, 0);
    assert!(report.ledger_roundtrip_verified);
}
