use cranos_runtime::usb_device_policy::{
    DetachOutcome, LockScreenUsbMode, PrivacySwitchState, TrustedUsbDevice, UsbAuthDecision,
    UsbDeviceClass, UsbDeviceDescriptor, UsbDeviceId, UsbDevicePolicy, UsbError, UsbHolder,
    UsbPolicyRecoveryOutcome, decode_or_default, decode_policy, run_selftest,
};

fn id(raw: u32) -> UsbDeviceId {
    UsbDeviceId::new(raw).expect("non-zero device id")
}

fn desc(
    device_id: u32,
    vid: u16,
    pid: u16,
    class: UsbDeviceClass,
    serial_byte: u8,
    has_serial: bool,
    has_microphone: bool,
) -> UsbDeviceDescriptor {
    UsbDeviceDescriptor {
        device_id: id(device_id),
        vid,
        pid,
        class,
        serial_hash: if has_serial {
            [serial_byte; 32]
        } else {
            [0u8; 32]
        },
        has_serial,
        has_microphone,
    }
}

#[test]
fn lock_screen_badusb_quarantine_preserves_prelock_and_reconciles_on_unlock() {
    let mut policy = UsbDevicePolicy::new();
    let kbd_trusted =
        TrustedUsbDevice::new(0x046D, 0xC31C, [0x11u8; 32], UsbDeviceClass::HidKeyboard).unwrap();
    let quest_trusted =
        TrustedUsbDevice::new(0x2833, 0x0186, [0x22u8; 32], UsbDeviceClass::AdbDebug).unwrap();
    policy.add_trusted_device(kbd_trusted).unwrap();
    policy.add_trusted_device(quest_trusted).unwrap();

    // Attach pre-lock trusted keyboard & camera (approved pre-lock).
    assert_eq!(
        policy
            .attach_device(
                desc(
                    1,
                    0x046D,
                    0xC31C,
                    UsbDeviceClass::HidKeyboard,
                    0x11,
                    true,
                    false
                ),
                100,
            )
            .unwrap(),
        UsbAuthDecision::AuthorizedTrusted
    );
    assert_eq!(
        policy
            .attach_device(
                desc(
                    2,
                    0x046D,
                    0x085E,
                    UsbDeviceClass::CameraUvc,
                    0x33,
                    true,
                    true
                ),
                110,
            )
            .unwrap(),
        UsbAuthDecision::PendingUserApproval
    );
    assert_eq!(
        policy.approve_device(id(2), false).unwrap(),
        UsbAuthDecision::AuthorizedExplicit
    );

    // Pre-lock camera lease held by container 7; keyboard leased by HostKernel.
    let _host_kbd = policy
        .claim_lease(id(1), UsbHolder::HostKernel, 120)
        .unwrap();
    let cam_lease = policy
        .claim_lease(id(2), UsbHolder::Container(7), 125)
        .unwrap();

    // Engaging lock screen preserves pre-lock keyboard/camera auth, revokes sensitive container lease.
    let lock_summary = policy.set_lock_screen(true);
    assert_eq!(lock_summary.kept_authorized, 2);
    assert_eq!(lock_summary.revoked_sensitive_leases, 1);
    assert_eq!(
        policy.device_decision(id(1)),
        Some(UsbAuthDecision::AuthorizedPreLock)
    );
    assert_eq!(
        policy.verify_lease(cam_lease.lease_id, id(2), UsbHolder::Container(7)),
        Err(UsbError::UnknownLease)
    );
    assert!(
        policy
            .verify_lease(_host_kbd.lease_id, id(1), UsbHolder::HostKernel)
            .is_ok()
    );

    // Any newly attached BadUSB (keyboard, storage, NCM, ADB) while locked is quarantined.
    for (idx, class) in [
        UsbDeviceClass::HidKeyboard,
        UsbDeviceClass::MassStorage,
        UsbDeviceClass::CdcNcmNetwork,
        UsbDeviceClass::AdbDebug,
    ]
    .into_iter()
    .enumerate()
    {
        let dev_id = 10 + idx as u32;
        assert_eq!(
            policy
                .attach_device(
                    desc(
                        dev_id,
                        0x1337,
                        0x0001 + idx as u16,
                        class,
                        0x00,
                        false,
                        false
                    ),
                    200
                )
                .unwrap(),
            UsbAuthDecision::BlockedLockScreenBadUsb
        );
        assert_eq!(
            policy.claim_lease(id(dev_id), UsbHolder::HostKernel, 205),
            Err(UsbError::BlockedLockScreenBadUsb)
        );
    }

    // Trusted Quest plugged in while locked under BlockAllNewUntilUnlock waits safely until unlock.
    assert_eq!(
        policy
            .attach_device(
                desc(
                    20,
                    0x2833,
                    0x0186,
                    UsbDeviceClass::AdbDebug,
                    0x22,
                    true,
                    false
                ),
                210,
            )
            .unwrap(),
        UsbAuthDecision::BlockedLockScreenBadUsb
    );

    // Approving quarantined device while still locked is refused.
    assert_eq!(
        policy.approve_device(id(10), false),
        Err(UsbError::LockScreenMustBeUnlocked)
    );

    // Unlocking auto-authorizes trusted Quest serial while leaving untrusted devices PendingUserApproval.
    let unlock_summary = policy.set_lock_screen(false);
    assert_eq!(unlock_summary.auto_authorized_on_unlock, 1);
    assert_eq!(unlock_summary.pending_review_on_unlock, 4);
    assert_eq!(
        policy.device_decision(id(20)),
        Some(UsbAuthDecision::AuthorizedTrusted)
    );
    assert_eq!(
        policy.device_decision(id(10)),
        Some(UsbAuthDecision::PendingUserApproval)
    );

    // Unserialized devices cannot be saved into persistent allowlist.
    assert_eq!(
        policy.approve_device(id(10), true),
        Err(UsbError::InvalidDescriptor(
            "cannot persist allowlist entry without hardware serial",
        ))
    );
    assert_eq!(
        policy.approve_device(id(10), false).unwrap(),
        UsbAuthDecision::AuthorizedExplicit
    );

    // AllowTrustedSerialWhileLocked mode lets trusted serial attach immediately while blocking untrusted.
    policy.detach_device(id(20));
    policy.set_lock_mode(LockScreenUsbMode::AllowTrustedSerialWhileLocked);
    policy.set_lock_screen(true);
    assert_eq!(
        policy
            .attach_device(
                desc(
                    21,
                    0x2833,
                    0x0186,
                    UsbDeviceClass::AdbDebug,
                    0x22,
                    true,
                    false
                ),
                300,
            )
            .unwrap(),
        UsbAuthDecision::AuthorizedTrusted
    );
    assert_eq!(
        policy
            .attach_device(
                desc(
                    22,
                    0xDEAD,
                    0xBEEF,
                    UsbDeviceClass::MassStorage,
                    0x99,
                    true,
                    false
                ),
                305,
            )
            .unwrap(),
        UsbAuthDecision::BlockedLockScreenBadUsb
    );
}

#[test]
fn exclusive_container_lease_arbiter_and_privacy_kill_switches() {
    let mut policy = UsbDevicePolicy::new();

    for (did, vid, pid, class, ser, has_mic) in [
        (1, 0x2833, 0x0186, UsbDeviceClass::AdbDebug, 0x10, false),
        (2, 0x046D, 0x085E, UsbDeviceClass::CameraUvc, 0x20, true),
        (3, 0x1235, 0x8210, UsbDeviceClass::AudioClass, 0x30, true), // USB audio interface + mic
        (4, 0x20B1, 0x3008, UsbDeviceClass::AudioClass, 0x40, false), // Output-only USB DAC
        (5, 0x046D, 0xC31C, UsbDeviceClass::HidKeyboard, 0x50, false),
        (6, 0x05E3, 0x0610, UsbDeviceClass::Hub, 0x60, false),
        (7, 0x0781, 0x5581, UsbDeviceClass::MassStorage, 0x70, false),
    ] {
        policy
            .attach_device(desc(did, vid, pid, class, ser, true, has_mic), 100)
            .unwrap();
        policy.approve_device(id(did), false).unwrap();
    }

    // Host-exclusive HidKeyboard & Hub reject container and native-app grabs.
    for dev in [5, 6] {
        assert_eq!(
            policy.claim_lease(id(dev), UsbHolder::Container(1), 200),
            Err(UsbError::HostExclusiveClass)
        );
        assert_eq!(
            policy.claim_lease(id(dev), UsbHolder::NativeApp(1), 200),
            Err(UsbError::HostExclusiveClass)
        );
    }
    assert!(
        policy
            .claim_lease(id(5), UsbHolder::HostKernel, 200)
            .is_ok()
    );

    // Single-owner exclusivity prevents two containers fighting over Quest ADB or camera.
    let adb_lease = policy
        .claim_lease(id(1), UsbHolder::Container(100), 210)
        .unwrap();
    assert_eq!(
        policy.claim_lease(id(1), UsbHolder::Container(200), 215),
        Err(UsbError::DeviceAlreadyLeased {
            existing_holder: UsbHolder::Container(100),
        })
    );
    assert_eq!(
        policy.claim_lease(id(1), UsbHolder::NativeApp(1), 216),
        Err(UsbError::DeviceAlreadyLeased {
            existing_holder: UsbHolder::Container(100),
        })
    );

    // Unplug revokes lease cleanly so subsequent re-plug can be claimed by container 200.
    assert_eq!(
        policy.detach_device(id(1)),
        DetachOutcome {
            was_attached: true,
            revoked_holder: Some(UsbHolder::Container(100)),
        }
    );
    assert_eq!(
        policy.verify_lease(adb_lease.lease_id, id(1), UsbHolder::Container(100)),
        Err(UsbError::UnknownLease)
    );
    policy
        .attach_device(
            desc(
                1,
                0x2833,
                0x0186,
                UsbDeviceClass::AdbDebug,
                0x10,
                true,
                false,
            ),
            220,
        )
        .unwrap();
    policy.approve_device(id(1), false).unwrap();
    let adb_c200 = policy
        .claim_lease(id(1), UsbHolder::Container(200), 225)
        .unwrap();
    assert_eq!(policy.on_container_exit(200), 1);
    assert_eq!(
        policy.verify_lease(adb_c200.lease_id, id(1), UsbHolder::Container(200)),
        Err(UsbError::UnknownLease)
    );

    // Lease camera (id=2), USB mic interface (id=3), output DAC (id=4), mass storage (id=7).
    let cam_l = policy
        .claim_lease(id(2), UsbHolder::Container(10), 300)
        .unwrap();
    let mic_l = policy
        .claim_lease(id(3), UsbHolder::Container(10), 301)
        .unwrap();
    let dac_l = policy
        .claim_lease(id(4), UsbHolder::Container(10), 302)
        .unwrap();
    let disk_l = policy
        .claim_lease(id(7), UsbHolder::NativeApp(2), 303)
        .unwrap();

    // Engaging camera_kill_switch revokes CameraUvc immediately while leaving mic/DAC/disk alive.
    let cam_priv = policy.set_privacy_switches(PrivacySwitchState {
        camera_kill_switch: true,
        mic_kill_switch: false,
    });
    assert_eq!(cam_priv.revoked_camera_leases, 1);
    assert_eq!(cam_priv.revoked_mic_leases, 0);
    assert_eq!(
        policy.verify_lease(cam_l.lease_id, id(2), UsbHolder::Container(10)),
        Err(UsbError::UnknownLease)
    );
    assert_eq!(
        policy.claim_lease(id(2), UsbHolder::HostKernel, 310),
        Err(UsbError::CameraKillSwitchEngaged)
    );
    assert_eq!(
        policy.check_camera_permitted(id(2)),
        Err(UsbError::CameraKillSwitchEngaged)
    );
    assert!(
        policy
            .verify_lease(mic_l.lease_id, id(3), UsbHolder::Container(10))
            .is_ok()
    );

    // Engaging mic_kill_switch revokes mic interface while output-only DAC & disk remain alive!
    let mic_priv = policy.set_privacy_switches(PrivacySwitchState {
        camera_kill_switch: true,
        mic_kill_switch: true,
    });
    assert_eq!(mic_priv.revoked_mic_leases, 1);
    assert_eq!(
        policy.verify_lease(mic_l.lease_id, id(3), UsbHolder::Container(10)),
        Err(UsbError::UnknownLease)
    );
    assert_eq!(
        policy.claim_lease(id(3), UsbHolder::Container(10), 320),
        Err(UsbError::MicKillSwitchEngaged)
    );
    assert_eq!(
        policy.check_mic_permitted(id(3)),
        Err(UsbError::MicKillSwitchEngaged)
    );
    assert!(
        policy
            .verify_lease(dac_l.lease_id, id(4), UsbHolder::Container(10))
            .is_ok()
    );
    assert!(
        policy
            .verify_lease(disk_l.lease_id, id(7), UsbHolder::NativeApp(2))
            .is_ok()
    );
}

#[test]
fn adversarial_1200_plus_badusb_keylogger_and_privacy_probes() {
    let mut policy = UsbDevicePolicy::new();

    // Pre-lock authorized host keyboard (1), hub (2), camera+mic (3), mic (4), held ADB (5), locked BadUSB (6), pending device (7).
    for (did, class, has_mic) in [
        (1, UsbDeviceClass::HidKeyboard, false),
        (2, UsbDeviceClass::Hub, false),
        (3, UsbDeviceClass::CameraUvc, true),
        (4, UsbDeviceClass::AudioClass, true),
        (5, UsbDeviceClass::AdbDebug, false),
    ] {
        policy
            .attach_device(
                desc(
                    did,
                    0x046D,
                    0x1000 + did as u16,
                    class,
                    did as u8,
                    true,
                    has_mic,
                ),
                10,
            )
            .unwrap();
        policy.approve_device(id(did), false).unwrap();
    }
    policy
        .attach_device(
            desc(
                7,
                0x0999,
                0x7777,
                UsbDeviceClass::MassStorage,
                0x77,
                true,
                false,
            ),
            11,
        )
        .unwrap(); // stays PendingUserApproval
    let valid_adb_lease = policy
        .claim_lease(id(5), UsbHolder::Container(42), 12)
        .unwrap();

    // Engage privacy kill-switches AND lock screen; attach rogue devices during lock.
    policy.set_privacy_switches(PrivacySwitchState {
        camera_kill_switch: true,
        mic_kill_switch: true,
    });
    policy.set_lock_screen(true);
    policy
        .attach_device(
            desc(
                6,
                0x1337,
                0xDEAD,
                UsbDeviceClass::HidKeyboard,
                0x00,
                false,
                false,
            ),
            20,
        )
        .unwrap();

    let mut probes_checked = 0usize;

    // 1. Keylogger / Hub passthrough grabs across 200 distinct containers & native apps (400 probes).
    for actor in 1u32..=200 {
        for dev in [1u32, 2u32] {
            for holder in [UsbHolder::Container(actor), UsbHolder::NativeApp(actor)] {
                assert!(
                    policy
                        .claim_lease(id(dev), holder, 100 + actor as u64)
                        .is_err()
                );
                probes_checked += 1;
            }
        }
    }

    // 2. Camera & Mic privacy bypass probes across containers, apps, and host kernel (300 probes).
    for actor in 1u32..=100 {
        assert_eq!(
            policy.claim_lease(id(3), UsbHolder::Container(actor), 500),
            Err(UsbError::CameraKillSwitchEngaged)
        );
        assert_eq!(
            policy.claim_lease(id(3), UsbHolder::HostKernel, 500),
            Err(UsbError::CameraKillSwitchEngaged)
        );
        assert_eq!(
            policy.claim_lease(id(4), UsbHolder::Container(actor), 500),
            Err(UsbError::MicKillSwitchEngaged)
        );
        probes_checked += 3;
    }

    // 3. Lock-screen BadUSB + contention + unapproved + invalid descriptor probes (300+ probes).
    policy.set_lock_screen(false);
    let active_adb = policy
        .claim_lease(id(5), UsbHolder::Container(42), 600)
        .unwrap();
    policy.set_lock_screen(true);

    for i in 0u32..100 {
        let new_id = id(20 + (i % 40));
        let d = desc(
            new_id.as_u32(),
            0x2222,
            0x1111 + i as u16,
            UsbDeviceClass::ALL[(i as usize) % UsbDeviceClass::ALL.len()],
            0x00,
            false,
            false,
        );
        let auth = policy.attach_device(d, 700 + i as u64).unwrap();
        assert_eq!(auth, UsbAuthDecision::BlockedLockScreenBadUsb);
        assert!(
            policy
                .claim_lease(new_id, UsbHolder::HostKernel, 700)
                .is_err()
        );
        policy.detach_device(new_id);

        assert!(
            policy
                .claim_lease(id(6), UsbHolder::HostKernel, 701)
                .is_err()
        );
        assert!(
            policy
                .claim_lease(id(7), UsbHolder::Container(i + 1), 702)
                .is_err()
        );
        assert_eq!(
            policy.verify_lease(valid_adb_lease.lease_id, id(5), UsbHolder::Container(43)),
            Err(UsbError::UnknownLease)
        );
        assert!(
            policy
                .verify_lease(active_adb.lease_id, id(5), UsbHolder::Container(42))
                .is_err()
        );
        probes_checked += 5;
    }

    // 4. Forged lease handles, holder mismatches, VID=0, zero-serial allowlist attempts (100+ probes).
    for forged in 1000u64..1100 {
        assert_eq!(policy.release_lease(forged), Err(UsbError::UnknownLease));
        assert!(matches!(
            TrustedUsbDevice::new(0x0000, 0x1234, [0x44; 32], UsbDeviceClass::MassStorage),
            Err(UsbError::InvalidDescriptor(_))
        ));
        assert!(matches!(
            TrustedUsbDevice::new(0x1234, 0x5678, [0u8; 32], UsbDeviceClass::MassStorage),
            Err(UsbError::InvalidDescriptor(_))
        ));
        probes_checked += 3;
    }

    assert!(
        probes_checked >= 1_200,
        "expected >= 1200 adversarial probes, ran {probes_checked}"
    );
}

#[test]
fn crnusb01_persistence_roundtrip_tamper_rejection_and_selftest() {
    let mut policy = UsbDevicePolicy::new();
    policy.set_lock_mode(LockScreenUsbMode::AllowTrustedSerialWhileLocked);
    policy.set_privacy_switches(PrivacySwitchState {
        camera_kill_switch: true,
        mic_kill_switch: false,
    });
    policy
        .add_trusted_device(
            TrustedUsbDevice::new(0x2833, 0x0186, [0xAAu8; 32], UsbDeviceClass::AdbDebug).unwrap(),
        )
        .unwrap();
    policy
        .add_trusted_device(
            TrustedUsbDevice::new(0x046D, 0xC31C, [0xBBu8; 32], UsbDeviceClass::HidKeyboard)
                .unwrap(),
        )
        .unwrap();

    let encoded = policy.encode_policy();
    assert!(encoded.starts_with("CRNUSB01\ncrc32="));

    let decoded = decode_policy(&encoded).unwrap();
    assert_eq!(
        decoded.lock_mode,
        LockScreenUsbMode::AllowTrustedSerialWhileLocked
    );
    assert_eq!(
        decoded.privacy,
        PrivacySwitchState {
            camera_kill_switch: true,
            mic_kill_switch: false,
        }
    );
    assert_eq!(decoded.trusted.len(), 2);

    let mut restored = UsbDevicePolicy::new();
    restored.apply_persisted_policy(&decoded).unwrap();
    assert_eq!(restored.encode_policy(), encoded);

    // Bit-flip / tampered line / truncated header must fail CRC32 and reset strictly fail-closed!
    let mut tampered = encoded.clone();
    tampered.push_str("TRUSTED 1337 9999 hid_keyboard ");
    tampered.push_str(&"cc".repeat(32));
    tampered.push('\n');

    assert_eq!(
        decode_policy(&tampered),
        Err(UsbError::CorruptLedger("CRC32 checksum mismatch"))
    );
    for bad in [
        tampered.as_str(),
        "",
        "BADMAGIC\n",
        "CRNUSB01\ncrc32=deadbeef\n",
    ] {
        match decode_or_default(bad) {
            UsbPolicyRecoveryOutcome::ResetFailClosed { fallback, .. } => {
                assert_eq!(
                    fallback.lock_mode,
                    LockScreenUsbMode::BlockAllNewUntilUnlock
                );
                assert!(fallback.privacy.camera_kill_switch);
                assert!(fallback.privacy.mic_kill_switch);
                assert!(fallback.trusted.is_empty());
            }
            UsbPolicyRecoveryOutcome::Recovered(_) => {
                panic!("corrupt policy unexpectedly recovered: {bad:?}");
            }
        }
    }

    // Built-in runtime selftest succeeds cleanly.
    let summary = run_selftest().unwrap();
    assert_eq!(summary.badusb_quarantined_count, 1);
    assert_eq!(summary.host_exclusive_blocked, 1);
    assert_eq!(summary.privacy_revocations, 1);
}
