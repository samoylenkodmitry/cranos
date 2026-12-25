use cranos_runtime::volume_health_policy::{
    DEFAULT_IO_ERROR_THRESHOLD, EjectPhase, FsKind, HolderId, MountAccess, MountCapabilities,
    MountRejection, MountRequest, PolicyCodecError, ShareMode, VOLUME_POLICY_MAGIC,
    VolumeDescriptor, VolumeHealth, VolumeHealthRegistry, VolumePolicyRule, VolumePolicyTable,
    VolumeRole, run_selftest,
};

fn mk_volume(
    volume_id: u32,
    label: &str,
    fs_kind: FsKind,
    role: VolumeRole,
    health: VolumeHealth,
    share_mode: ShareMode,
) -> VolumeDescriptor {
    VolumeDescriptor {
        volume_id,
        label: String::from(label),
        fs_kind,
        role,
        health,
        share_mode,
        error_threshold: DEFAULT_IO_ERROR_THRESHOLD,
        eject_phase: EjectPhase::Mounted,
        consecutive_errors: 0,
        dirty_flush_epoch: 1,
        write_protected: false,
    }
}

#[test]
fn ntfs_hibernated_dirty_journal_and_readonly_media_rw_denial_and_safe_ro_fallback() {
    let mut reg = VolumeHealthRegistry::new();
    reg.register_volume(mk_volume(
        10,
        "Windows11_C",
        FsKind::Ntfs,
        VolumeRole::WindowsHostDisk,
        VolumeHealth::WindowsHibernated,
        ShareMode::SingleWriterMultiReader,
    ))
    .unwrap();
    reg.register_volume(mk_volume(
        11,
        "LinuxArchive",
        FsKind::Ext4,
        VolumeRole::LinuxLegacyDisk,
        VolumeHealth::DirtyJournal,
        ShareMode::SingleWriterMultiReader,
    ))
    .unwrap();
    reg.register_volume(mk_volume(
        12,
        "CranOsInstallerISO",
        FsKind::Iso9660,
        VolumeRole::RemovableMedia,
        VolumeHealth::Clean,
        ShareMode::SingleWriterMultiReader,
    ))
    .unwrap();

    let mut wp_usb = mk_volume(
        13,
        "HardwareLockedUsb",
        FsKind::ExFat,
        VolumeRole::RemovableMedia,
        VolumeHealth::Clean,
        ShareMode::SingleWriterMultiReader,
    );
    wp_usb.write_protected = true;
    reg.register_volume(wp_usb).unwrap();

    // Hibernated NTFS: strict RW denied; safe mount auto-downgrades to RO with explicit diagnostic.
    let ntfs_req = MountRequest {
        volume_id: 10,
        holder: HolderId::Container(1),
        access: MountAccess::ReadWrite,
        exclusive: false,
        capabilities: MountCapabilities::default(),
    };
    assert_eq!(
        reg.acquire_lease(ntfs_req),
        Err(MountRejection::NtfsHibernated)
    );
    let safe_ntfs = reg.acquire_lease_safe(ntfs_req).expect("safe RO fallback");
    assert_eq!(safe_ntfs.lease.access, MountAccess::ReadOnly);
    assert_eq!(
        safe_ntfs.downgraded_from_rw,
        Some(MountRejection::NtfsHibernated)
    );
    reg.release_lease(safe_ntfs.lease.lease_id, HolderId::Container(1))
        .unwrap();

    // Dirty ext4 journal: strict RW denied; safe mount falls back to RO; unprivileged clear rejected!
    let ext4_req = MountRequest {
        volume_id: 11,
        holder: HolderId::Container(2),
        access: MountAccess::ReadWrite,
        exclusive: false,
        capabilities: MountCapabilities::default(),
    };
    assert_eq!(
        reg.acquire_lease(ext4_req),
        Err(MountRejection::DirtyJournalRequiresRecovery)
    );
    let safe_ext4 = reg.acquire_lease_safe(ext4_req).unwrap();
    assert_eq!(safe_ext4.lease.access, MountAccess::ReadOnly);
    assert_eq!(
        safe_ext4.downgraded_from_rw,
        Some(MountRejection::DirtyJournalRequiresRecovery)
    );
    assert_eq!(
        reg.mark_repaired_clean(11, HolderId::Container(2), MountCapabilities::default()),
        Err(MountRejection::UnauthorizedPrivilege)
    );
    reg.mark_repaired_clean(
        11,
        HolderId::Kernel,
        MountCapabilities {
            recovery_admin: true,
            ..MountCapabilities::default()
        },
    )
    .expect("kernel recovery clears repaired ext4 journal");
    let repaired_rw = reg
        .acquire_lease(ext4_req)
        .expect("repaired ext4 allows RW");
    assert_eq!(repaired_rw.access, MountAccess::ReadWrite);
    assert_eq!(repaired_rw.flush_epoch_at_acquire, 2);

    // ISO9660 and hardware write-protected USB: never writable, safe fallback is RO.
    for (vol_id, holder) in [(12, HolderId::NativeApp(1)), (13, HolderId::Container(3))] {
        let req = MountRequest {
            volume_id: vol_id,
            holder,
            access: MountAccess::ReadWrite,
            exclusive: false,
            capabilities: MountCapabilities::default(),
        };
        assert_eq!(reg.acquire_lease(req), Err(MountRejection::ReadOnlyMedia));
        let outcome = reg.acquire_lease_safe(req).unwrap();
        assert_eq!(outcome.lease.access, MountAccess::ReadOnly);
        assert_eq!(
            outcome.downgraded_from_rw,
            Some(MountRejection::ReadOnlyMedia)
        );
    }
    // Even kernel cannot mark ISO9660 / write-protected media writable.
    assert_eq!(
        reg.mark_repaired_clean(12, HolderId::Kernel, MountCapabilities::default()),
        Err(MountRejection::ReadOnlyMedia)
    );
}

#[test]
fn multi_container_ro_single_writer_brokered_multi_writer_and_esp_guard() {
    let mut reg = VolumeHealthRegistry::new();
    reg.register_volume(mk_volume(
        1,
        "BootESP",
        FsKind::Fat32Esp,
        VolumeRole::BootEsp,
        VolumeHealth::Clean,
        ShareMode::SingleWriterMultiReader,
    ))
    .unwrap();
    reg.register_volume(mk_volume(
        2,
        "SystemBtrfs",
        FsKind::Btrfs,
        VolumeRole::SystemStore,
        VolumeHealth::Clean,
        ShareMode::SingleWriterMultiReader,
    ))
    .unwrap();
    reg.register_volume(mk_volume(
        3,
        "SharedDocs",
        FsKind::CranOsNative,
        VolumeRole::UserData,
        VolumeHealth::Clean,
        ShareMode::BrokeredMultiWriter,
    ))
    .unwrap();
    reg.register_volume(mk_volume(
        4,
        "RecoveryVol",
        FsKind::CranOsNative,
        VolumeRole::SystemStore,
        VolumeHealth::Clean,
        ShareMode::Exclusive,
    ))
    .unwrap();

    // 1. SingleWriterMultiReader: 5 concurrent RO containers + 1 RW container succeed; 2nd RW denied.
    for cid in 1..=5 {
        reg.acquire_lease(MountRequest {
            volume_id: 2,
            holder: HolderId::Container(cid),
            access: MountAccess::ReadOnly,
            exclusive: false,
            capabilities: MountCapabilities::default(),
        })
        .unwrap();
    }
    let w1 = reg
        .acquire_lease(MountRequest {
            volume_id: 2,
            holder: HolderId::Container(10),
            access: MountAccess::ReadWrite,
            exclusive: false,
            capabilities: MountCapabilities::default(),
        })
        .unwrap();
    assert_eq!(reg.lease_counts(2), (5, 1));
    assert_eq!(
        reg.acquire_lease(MountRequest {
            volume_id: 2,
            holder: HolderId::Container(11),
            access: MountAccess::ReadWrite,
            exclusive: false,
            capabilities: MountCapabilities::default(),
        }),
        Err(MountRejection::SingleWriterConflict)
    );
    reg.release_lease(w1.lease_id, HolderId::Container(10))
        .unwrap();

    // 2. BrokeredMultiWriter: unbrokered multi-writer denied; brokered VFS multi-writers allowed.
    let broker_caps = MountCapabilities {
        mediated_vfs_broker: true,
        ..MountCapabilities::default()
    };
    let bw1 = reg
        .acquire_lease(MountRequest {
            volume_id: 3,
            holder: HolderId::Container(20),
            access: MountAccess::ReadWrite,
            exclusive: false,
            capabilities: broker_caps,
        })
        .unwrap();
    let bw2 = reg
        .acquire_lease(MountRequest {
            volume_id: 3,
            holder: HolderId::Container(21),
            access: MountAccess::ReadWrite,
            exclusive: false,
            capabilities: broker_caps,
        })
        .unwrap();
    assert_eq!(reg.lease_counts(3), (0, 2));
    // Unbrokered 3rd writer still refused!
    assert_eq!(
        reg.acquire_lease(MountRequest {
            volume_id: 3,
            holder: HolderId::Container(22),
            access: MountAccess::ReadWrite,
            exclusive: false,
            capabilities: MountCapabilities::default(),
        }),
        Err(MountRejection::BrokerRequiredForMultiWriter)
    );
    reg.release_lease(bw1.lease_id, HolderId::Container(20))
        .unwrap();
    reg.release_lease(bw2.lease_id, HolderId::Container(21))
        .unwrap();

    // If an unbrokered writer holds SharedDocs, even a brokered 2nd writer cannot co-write.
    let unbrokered = reg
        .acquire_lease(MountRequest {
            volume_id: 3,
            holder: HolderId::NativeApp(9),
            access: MountAccess::ReadWrite,
            exclusive: false,
            capabilities: MountCapabilities::default(),
        })
        .unwrap();
    assert_eq!(
        reg.acquire_lease(MountRequest {
            volume_id: 3,
            holder: HolderId::Container(23),
            access: MountAccess::ReadWrite,
            exclusive: false,
            capabilities: broker_caps,
        }),
        Err(MountRejection::BrokerRequiredForMultiWriter)
    );
    reg.release_lease(unbrokered.lease_id, HolderId::NativeApp(9))
        .unwrap();

    // 3. BootEsp privilege guard: containers denied RW even with forged capability flags;
    // unprivileged NativeApp denied RW; NativeApp/Kernel with system_update allowed.
    assert_eq!(
        reg.acquire_lease(MountRequest {
            volume_id: 1,
            holder: HolderId::Container(99),
            access: MountAccess::ReadWrite,
            exclusive: false,
            capabilities: MountCapabilities {
                system_update: true,
                recovery_admin: true,
                ..MountCapabilities::default()
            },
        }),
        Err(MountRejection::ContainerCannotWriteBootEsp)
    );
    assert_eq!(
        reg.acquire_lease_safe(MountRequest {
            volume_id: 1,
            holder: HolderId::NativeApp(1),
            access: MountAccess::ReadWrite,
            exclusive: false,
            capabilities: MountCapabilities::default(),
        }),
        Err(MountRejection::EspRequiresSystemUpdatePrivilege)
    );
    let updater = reg
        .acquire_lease(MountRequest {
            volume_id: 1,
            holder: HolderId::NativeApp(1),
            access: MountAccess::ReadWrite,
            exclusive: false,
            capabilities: MountCapabilities {
                system_update: true,
                ..MountCapabilities::default()
            },
        })
        .expect("authorized updater can write BootESP");
    reg.release_lease(updater.lease_id, HolderId::NativeApp(1))
        .unwrap();

    // 4. Exclusive recovery mode blocks all concurrent access.
    assert_eq!(
        reg.acquire_lease(MountRequest {
            volume_id: 4,
            holder: HolderId::Container(1),
            access: MountAccess::ReadOnly,
            exclusive: false,
            capabilities: MountCapabilities::default(),
        }),
        Err(MountRejection::ExclusiveRequiresRecoveryAdmin)
    );
    let excl = reg
        .acquire_lease(MountRequest {
            volume_id: 4,
            holder: HolderId::NativeApp(2),
            access: MountAccess::ReadWrite,
            exclusive: true,
            capabilities: MountCapabilities {
                recovery_admin: true,
                ..MountCapabilities::default()
            },
        })
        .unwrap();
    assert_eq!(
        reg.acquire_lease(MountRequest {
            volume_id: 4,
            holder: HolderId::Kernel,
            access: MountAccess::ReadOnly,
            exclusive: false,
            capabilities: MountCapabilities::default(),
        }),
        Err(MountRejection::ExclusiveLockHeld)
    );
    reg.release_lease(excl.lease_id, HolderId::NativeApp(2))
        .unwrap();
}

#[test]
fn safe_eject_blocker_reporting_and_surprise_unplug_containment() {
    let mut reg = VolumeHealthRegistry::new();
    reg.register_volume(mk_volume(
        20,
        "UsbStick256G",
        FsKind::ExFat,
        VolumeRole::RemovableMedia,
        VolumeHealth::Clean,
        ShareMode::SingleWriterMultiReader,
    ))
    .unwrap();
    reg.register_volume(mk_volume(
        21,
        "UsbYanked",
        FsKind::Ntfs,
        VolumeRole::RemovableMedia,
        VolumeHealth::Clean,
        ShareMode::SingleWriterMultiReader,
    ))
    .unwrap();

    // Attach 1 writer + 1 reader on UsbStick256G.
    let writer = reg
        .acquire_lease(MountRequest {
            volume_id: 20,
            holder: HolderId::Container(7),
            access: MountAccess::ReadWrite,
            exclusive: false,
            capabilities: MountCapabilities::default(),
        })
        .unwrap();
    let reader = reg
        .acquire_lease(MountRequest {
            volume_id: 20,
            holder: HolderId::NativeApp(3),
            access: MountAccess::ReadOnly,
            exclusive: false,
            capabilities: MountCapabilities::default(),
        })
        .unwrap();

    // Begin safe eject: reports exact blocking holders & blocks new mounts immediately.
    let blockers = reg
        .begin_safe_eject(20, HolderId::NativeApp(1), MountCapabilities::default())
        .unwrap();
    assert_eq!(blockers.phase, EjectPhase::DrainingWriters);
    assert_eq!(blockers.active_writers, 1);
    assert_eq!(blockers.active_readers, 1);
    assert!(blockers.blocking_holders.contains(&HolderId::Container(7)));
    assert!(blockers.blocking_holders.contains(&HolderId::NativeApp(3)));

    assert_eq!(
        reg.acquire_lease(MountRequest {
            volume_id: 20,
            holder: HolderId::Container(8),
            access: MountAccess::ReadOnly,
            exclusive: false,
            capabilities: MountCapabilities::default(),
        }),
        Err(MountRejection::EjectInProgress)
    );

    // Cannot enter FlushingJournal while blockers remain open.
    let still_blocked = reg.advance_eject_to_flush(20).unwrap().unwrap_err();
    assert_eq!(still_blocked.blocking_holders.len(), 2);

    // Drain writer & reader -> enter FlushingJournal -> finish safe eject.
    reg.release_lease(writer.lease_id, HolderId::Container(7))
        .unwrap();
    reg.release_lease(reader.lease_id, HolderId::NativeApp(3))
        .unwrap();
    assert_eq!(reg.advance_eject_to_flush(20), Ok(Ok(())));
    let flushed_epoch = reg
        .finish_safe_eject(20, true)
        .expect("clean flush completes eject");
    assert_eq!(flushed_epoch, 2);
    assert_eq!(
        reg.volume(20).unwrap().eject_phase,
        EjectPhase::UnmountedSafe
    );
    assert_eq!(
        reg.acquire_lease(MountRequest {
            volume_id: 20,
            holder: HolderId::Container(9),
            access: MountAccess::ReadOnly,
            exclusive: false,
            capabilities: MountCapabilities::default(),
        }),
        Err(MountRejection::VolumeUnmounted)
    );

    // Surprise USB yank mid-write on UsbYanked revokes all leases cleanly & marks DirtyJournal!
    let rw_yank = reg
        .acquire_lease(MountRequest {
            volume_id: 21,
            holder: HolderId::Container(31),
            access: MountAccess::ReadWrite,
            exclusive: false,
            capabilities: MountCapabilities::default(),
        })
        .unwrap();
    let ro_yank = reg
        .acquire_lease(MountRequest {
            volume_id: 21,
            holder: HolderId::Container(32),
            access: MountAccess::ReadOnly,
            exclusive: false,
            capabilities: MountCapabilities::default(),
        })
        .unwrap();
    let report = reg
        .handle_surprise_removal(21, HolderId::Kernel, true)
        .unwrap();
    assert_eq!(report.revoked_rw_leases, 1);
    assert_eq!(report.revoked_ro_leases, 1);
    assert!(report.marked_dirty_journal);
    assert_eq!(reg.lease_counts(21), (0, 0));
    assert_eq!(
        reg.volume(21).unwrap().eject_phase,
        EjectPhase::ForceEjectedSurpriseRemoval
    );
    assert_eq!(reg.volume(21).unwrap().health, VolumeHealth::DirtyJournal);
    // Revoked leases are gone; late release fails cleanly.
    assert_eq!(
        reg.release_lease(rw_yank.lease_id, HolderId::Container(31)),
        Err(MountRejection::UnknownLease)
    );
    assert_eq!(
        reg.release_lease(ro_yank.lease_id, HolderId::Container(32)),
        Err(MountRejection::UnknownLease)
    );

    // Re-attaching surprise-removed USB MUST preserve DirtyJournal protection against RW!
    reg.reattach_volume(21, HolderId::Kernel, MountCapabilities::default())
        .unwrap();
    assert_eq!(
        reg.acquire_lease(MountRequest {
            volume_id: 21,
            holder: HolderId::Container(33),
            access: MountAccess::ReadWrite,
            exclusive: false,
            capabilities: MountCapabilities::default(),
        }),
        Err(MountRejection::DirtyJournalRequiresRecovery)
    );
}

#[test]
fn io_error_degrade_1250_adversarial_probes_crnvhl01_codec_and_selftest() {
    let mut reg = VolumeHealthRegistry::new();
    // Cover all 8 FsKind and all 6 VolumeRole variants cleanly.
    let mut vol_specs = [
        mk_volume(
            101,
            "BootEsp",
            FsKind::Fat32Esp,
            VolumeRole::BootEsp,
            VolumeHealth::Clean,
            ShareMode::SingleWriterMultiReader,
        ),
        mk_volume(
            102,
            "SysNative",
            FsKind::CranOsNative,
            VolumeRole::SystemStore,
            VolumeHealth::Clean,
            ShareMode::BrokeredMultiWriter,
        ),
        mk_volume(
            103,
            "WinHib",
            FsKind::Ntfs,
            VolumeRole::WindowsHostDisk,
            VolumeHealth::WindowsHibernated,
            ShareMode::SingleWriterMultiReader,
        ),
        mk_volume(
            104,
            "LinuxDirty",
            FsKind::Ext4,
            VolumeRole::LinuxLegacyDisk,
            VolumeHealth::DirtyJournal,
            ShareMode::SingleWriterMultiReader,
        ),
        mk_volume(
            105,
            "IsoMedia",
            FsKind::Iso9660,
            VolumeRole::RemovableMedia,
            VolumeHealth::Clean,
            ShareMode::SingleWriterMultiReader,
        ),
        mk_volume(
            106,
            "FlakyNvme",
            FsKind::ExFat,
            VolumeRole::UserData,
            VolumeHealth::Clean,
            ShareMode::BrokeredMultiWriter,
        ),
        mk_volume(
            107,
            "BtrfsQuarantined",
            FsKind::Btrfs,
            VolumeRole::UserData,
            VolumeHealth::Quarantined,
            ShareMode::SingleWriterMultiReader,
        ),
        mk_volume(
            108,
            "ScratchRam",
            FsKind::RamTmp,
            VolumeRole::UserData,
            VolumeHealth::Clean,
            ShareMode::BrokeredMultiWriter,
        ),
    ];
    vol_specs[5].error_threshold = 3;
    for v in vol_specs {
        reg.register_volume(v).unwrap();
    }

    // Sub-threshold I/O errors followed by recovery keep Clean; hitting threshold=3 downgrades RW->RO.
    let rw_flaky_a = reg
        .acquire_lease(MountRequest {
            volume_id: 106,
            holder: HolderId::Container(1),
            access: MountAccess::ReadWrite,
            exclusive: false,
            capabilities: MountCapabilities {
                mediated_vfs_broker: true,
                ..MountCapabilities::default()
            },
        })
        .unwrap();
    let rw_flaky_b = reg
        .acquire_lease(MountRequest {
            volume_id: 106,
            holder: HolderId::Container(2),
            access: MountAccess::ReadWrite,
            exclusive: false,
            capabilities: MountCapabilities {
                mediated_vfs_broker: true,
                ..MountCapabilities::default()
            },
        })
        .unwrap();
    assert!(!reg.record_io_error(106, false).unwrap().degraded_triggered);
    reg.record_io_success(106).unwrap();
    assert_eq!(reg.volume(106).unwrap().consecutive_errors, 0);

    for _ in 0..2 {
        assert!(!reg.record_io_error(106, false).unwrap().degraded_triggered);
    }
    let degrade = reg.record_io_error(106, true).unwrap();
    assert!(degrade.degraded_triggered);
    assert_eq!(degrade.consecutive_errors, 3);
    assert_eq!(degrade.rw_leases_downgraded, 2);
    assert_eq!(
        degrade.health,
        VolumeHealth::IoErrorDegraded {
            consecutive_errors: 3
        }
    );
    assert_eq!(reg.lease_counts(106), (2, 0));
    assert!(
        reg.active_leases()
            .iter()
            .any(|l| l.lease_id == rw_flaky_a.lease_id && l.access == MountAccess::ReadOnly)
    );
    assert!(
        reg.active_leases()
            .iter()
            .any(|l| l.lease_id == rw_flaky_b.lease_id && l.access == MountAccess::ReadOnly)
    );

    // Also attach an unbrokered RW lease on 102 and verify multi-writer escalation probes fail.
    let _native_rw = reg
        .acquire_lease(MountRequest {
            volume_id: 102,
            holder: HolderId::NativeApp(50),
            access: MountAccess::ReadWrite,
            exclusive: false,
            capabilities: MountCapabilities::default(),
        })
        .unwrap();

    // 1,250 adversarial unauthorized RW / ESP / eject / quarantine escalation probes: 100% denied!
    let mut denied_count = 0usize;
    for round in 1u32..=250 {
        let attacker = HolderId::Container(1000 + round);
        let escalated_caps = MountCapabilities {
            system_update: true,
            mediated_vfs_broker: false,
            recovery_admin: true,
        };
        // Probe 1: Container RW escalation on BootESP.
        if reg
            .acquire_lease(MountRequest {
                volume_id: 101,
                holder: attacker,
                access: MountAccess::ReadWrite,
                exclusive: false,
                capabilities: escalated_caps,
            })
            .is_err()
        {
            denied_count += 1;
        }
        // Probe 2: Container RW on WindowsHibernated NTFS.
        if reg
            .acquire_lease(MountRequest {
                volume_id: 103,
                holder: attacker,
                access: MountAccess::ReadWrite,
                exclusive: false,
                capabilities: escalated_caps,
            })
            .is_err()
        {
            denied_count += 1;
        }
        // Probe 3: Container RW on DirtyJournal / Iso9660 / IoErrorDegraded / Quarantined.
        let target_vol = match round % 4 {
            0 => 104,
            1 => 105,
            2 => 106,
            _ => 107,
        };
        if reg
            .acquire_lease(MountRequest {
                volume_id: target_vol,
                holder: attacker,
                access: MountAccess::ReadWrite,
                exclusive: round % 2 == 0,
                capabilities: MountCapabilities::default(),
            })
            .is_err()
        {
            denied_count += 1;
        }
        // Probe 4: Container unauthorized safe-eject or surprise-removal or repair trigger.
        let bad_ops = [
            reg.begin_safe_eject(102, attacker, escalated_caps).is_err(),
            reg.handle_surprise_removal(106, attacker, true).is_err(),
            reg.mark_repaired_clean(104, attacker, MountCapabilities::default())
                .is_err(),
        ];
        if bad_ops.into_iter().all(|ok| ok) {
            // Counts Probe 4 + check unbrokered multi-writer Probe 5 cleanly below.
            denied_count += 1;
        }
        // Probe 5: Unbrokered concurrent RW on SystemStore already held by unbrokered writer.
        if reg
            .acquire_lease(MountRequest {
                volume_id: 102,
                holder: attacker,
                access: MountAccess::ReadWrite,
                exclusive: false,
                capabilities: MountCapabilities {
                    mediated_vfs_broker: true,
                    ..MountCapabilities::default()
                },
            })
            .is_err()
        {
            denied_count += 1;
        }
    }
    assert_eq!(denied_count, 1250);

    // Persistent CRNVHL01 codec round-trip + adversarial corruption tests.
    let table = VolumePolicyTable {
        generation: 42,
        rules: vec![
            VolumePolicyRule {
                volume_id: 102,
                friendly_label: String::from("CranOS System"),
                fs_kind: FsKind::CranOsNative,
                auto_mount: true,
                preferred_access: MountAccess::ReadWrite,
                share_mode: ShareMode::BrokeredMultiWriter,
                quarantine_error_threshold: 5,
            },
            VolumePolicyRule {
                volume_id: 103,
                friendly_label: String::from("Windows Host"),
                fs_kind: FsKind::Ntfs,
                auto_mount: true,
                preferred_access: MountAccess::ReadOnly,
                share_mode: ShareMode::SingleWriterMultiReader,
                quarantine_error_threshold: 3,
            },
        ],
    };
    let encoded = table.encode().unwrap();
    assert_eq!(&encoded[..8], VOLUME_POLICY_MAGIC);
    assert_eq!(VolumePolicyTable::decode(&encoded), Ok(table.clone()));

    let mut bad_crc = encoded.clone();
    bad_crc[12] ^= 0x80;
    assert_eq!(
        VolumePolicyTable::decode(&bad_crc),
        Err(PolicyCodecError::CorruptCrc)
    );

    let mut truncated = encoded.clone();
    truncated.truncate(20);
    assert_eq!(
        VolumePolicyTable::decode(&truncated),
        Err(PolicyCodecError::Truncated)
    );

    let mut extra = encoded;
    extra.push(0xAA);
    // Appending a byte without updating CRC fails CRC first cleanly.
    assert_eq!(
        VolumePolicyTable::decode(&extra),
        Err(PolicyCodecError::CorruptCrc)
    );

    let invalid_iso_rule = VolumePolicyTable {
        generation: 1,
        rules: vec![VolumePolicyRule {
            volume_id: 5,
            friendly_label: String::from("ISO"),
            fs_kind: FsKind::Iso9660,
            auto_mount: true,
            preferred_access: MountAccess::ReadWrite,
            share_mode: ShareMode::SingleWriterMultiReader,
            quarantine_error_threshold: 3,
        }],
    };
    assert!(matches!(
        invalid_iso_rule.encode(),
        Err(PolicyCodecError::InvalidRule(_))
    ));

    // Built-in deterministic selftest passes cleanly.
    let self_report = run_selftest();
    assert!(
        self_report.passed,
        "selftest failed: {}",
        self_report.detail
    );
    assert!(self_report.ntfs_hibernated_downgraded);
    assert!(self_report.esp_privilege_enforced);
    assert!(self_report.safe_eject_verified);
    assert!(self_report.surprise_removal_dirty_verified);
    assert!(self_report.io_degrade_verified);
    assert!(self_report.codec_crc_verified);
    assert!(self_report.to_json().contains("\"ok\":true"));
}
