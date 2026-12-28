use cranos_runtime::time_zone::Zone;
use cranos_runtime::vm_snapshot::{
    DeviceSnapshot, LapicSnapshot, PlatformSnapshot, SNAPSHOT_COOKIE_BYTES, SegmentSnapshot,
    SnapshotChunkDesc, SnapshotCookie, SnapshotImage, SnapshotManifest, VcpuSnapshot,
    VirtioDevSnapshot, VirtioQueueSnapshot, decode_disk_header, decode_manifest,
    encode_disk_snapshot, encode_manifest, kept_size, newest_store_index, sha256_chunk,
    verify_disk_chunk,
};

#[test]
fn cransnp1_manifest_round_trips_and_detects_corruption() {
    let manifest = SnapshotManifest {
        name: String::from("venus/chrome"),
        mem_mib: 4096,
        tsc_hz: 3_500_000_000,
        vcpus: vec![VcpuSnapshot {
            vcpu_id: 0,
            rax: 0x1111_2222_3333_4444,
            rip: 0x0000_0000_0100_0200,
            rsp: 0x0000_0000_0009_0000,
            rflags: 0x202,
            cr0: 0x8005_0033,
            cr3: 0x0000_0000_0020_0000,
            cr4: 0x0000_06F8,
            efer: 0x0000_0D01,
            cs: SegmentSnapshot {
                selector: 0x08,
                attrib: 0x029B,
                limit: 0xFFFF_FFFF,
                base: 0,
            },
            xcr0: 0x7,
            xsave: vec![0xA5; 576],
            ..VcpuSnapshot::default()
        }],
        device: DeviceSnapshot {
            pic_master_imr: 0xF8,
            pic_slave_imr: 0xFF,
            pic_master_vec: 0x20,
            pic_slave_vec: 0x28,
            uart_ier: 0x01,
            uart_lcr: 0x03,
        },
        chunks: vec![
            SnapshotChunkDesc {
                chunk_idx: 0,
                gpa: 0,
                byte_len: 2 << 20,
                sha256: [0x11; 32],
            },
            SnapshotChunkDesc {
                chunk_idx: 4,
                gpa: 8 << 20,
                byte_len: 2 << 20,
                sha256: [0x22; 32],
            },
        ],
        platform: None,
    };

    let bytes = encode_manifest(&manifest).unwrap();
    let decoded = decode_manifest(&bytes).unwrap();
    assert_eq!(decoded, manifest);

    // Flipping any byte must fail SHA-256 verification.
    let mut corrupt = bytes.clone();
    corrupt[16] ^= 0x01;
    assert!(decode_manifest(&corrupt).is_err());

    // Truncation must fail.
    assert!(decode_manifest(&bytes[..bytes.len() - 5]).is_err());
}

#[test]
fn cransnp2_platform_cookie_and_disk_container_round_trip() {
    let chunk0 = vec![0x5Au8; 4096];
    let chunk1 = vec![0xC3u8; 4096];
    let manifest = SnapshotManifest {
        name: String::from("linux/chrome-warm"),
        mem_mib: 2048,
        tsc_hz: 3_500_000_000,
        vcpus: vec![VcpuSnapshot {
            vcpu_id: 0,
            rax: 1,
            rip: 0x0000_7FFF_0001_2345,
            rsp: 0x0000_7FFF_F000_0F00,
            rflags: 0x246,
            cr0: 0x8005_0033,
            cr3: 0x0000_0000_0820_0000,
            cr4: 0x0000_06F8,
            efer: 0x0000_0D01,
            xcr0: 0x7,
            xsave: vec![0x33; 832],
            ..VcpuSnapshot::default()
        }],
        device: DeviceSnapshot {
            pic_master_imr: 0xEC,
            pic_slave_imr: 0xFF,
            pic_master_vec: 0x30,
            pic_slave_vec: 0x38,
            uart_ier: 0x01,
            uart_lcr: 0x03,
        },
        chunks: vec![
            SnapshotChunkDesc {
                chunk_idx: 0,
                gpa: 0,
                byte_len: chunk0.len() as u32,
                sha256: sha256_chunk(&chunk0),
            },
            SnapshotChunkDesc {
                chunk_idx: 3,
                gpa: 6 << 20,
                byte_len: chunk1.len() as u32,
                sha256: sha256_chunk(&chunk1),
            },
        ],
        platform: Some(PlatformSnapshot {
            pic_icw_step: 0,
            pic_has_icw4: true,
            uart_mcr: 0x0B,
            uart_scr: 0x42,
            pit_access: 3,
            pit_periodic: true,
            pit_period: 14_000_000,
            capture_tsc: 0x0000_0123_4567_89AB,
            lapic: LapicSnapshot {
                apic_base: 0xFEE0_0900,
                tpr: 0,
                ldr: 0x0100_0000,
                dfr: 0xFFFF_FFFF,
                svr: 0x0000_01FF,
                icr_lo: 0,
                icr_hi: 0,
                lvt: [0x20, 0x10000, 0x10000, 0x10000, 0x10000, 0x10000],
                timer_init: 100_000,
                timer_dcr: 0x03,
            },
            cookie_gpa: 0x0000_0000_0412_3000,
            cookie_gva: 0x0000_7F00_0001_0000,
            virtio_devs: vec![VirtioDevSnapshot {
                base_gpa: 0xD000_1000,
                device_id: 2,
                feat_lo: 1 << 5,
                queue_count: 1,
                dev_feat_sel: 1,
                drv_feat_sel: 1,
                drv_feat: [1 << 5, 1],
                queue_sel: 0,
                status: 0x0F,
                irq_status: 0,
                queues: [
                    VirtioQueueSnapshot {
                        num: 64,
                        ready: true,
                        desc: 0x0120_0000,
                        driver: 0x0120_1000,
                        device: 0x0120_2000,
                        last_avail: 17,
                        used_idx: 17,
                    },
                    VirtioQueueSnapshot::default(),
                    VirtioQueueSnapshot::default(),
                ],
            }],
            smp_vcpus: Vec::new(),
            app_key: String::new(),
            image: SnapshotImage::default(),
            home_write_seq: 0,
            group: None,
        }),
    };

    let v2_bytes = encode_manifest(&manifest).unwrap();
    let decoded = decode_manifest(&v2_bytes).unwrap();
    assert_eq!(decoded, manifest);

    let disk = encode_disk_snapshot(&manifest, &[&chunk0, &chunk1]).unwrap();
    let hdr = decode_disk_header(&disk).unwrap();
    assert_eq!(hdr.manifest, manifest);
    assert_eq!(hdr.chunk_offsets.len(), 2);
    for (i, desc) in hdr.manifest.chunks.iter().enumerate() {
        let off = hdr.chunk_offsets[i] as usize;
        let end = off + desc.byte_len as usize;
        verify_disk_chunk(desc, &disk[off..end]).unwrap();
    }

    // Corrupting a payload byte must fail per-chunk verification.
    let mut bad_chunk = chunk1.clone();
    bad_chunk[17] ^= 0xFF;
    assert!(verify_disk_chunk(&hdr.manifest.chunks[1], &bad_chunk).is_err());

    // Corrupting the header must fail container header verification.
    let mut bad_disk = disk.clone();
    bad_disk[12] ^= 0x01;
    assert!(decode_disk_header(&bad_disk).is_err());

    // SnapshotCookie round-trip and validation (including generic base-template launch fields).
    let cookie = SnapshotCookie {
        flags: 3,
        restore_gen: 7,
        epoch_secs: 1_797_800_000,
        rng64: [0x1111, 0x2222, 0x3333, 0x4444],
        launch_program: String::from("chrome"),
        launch_home: String::from("dir"),
        launch_flags: String::from("web,audio,venus,keep_alive"),
        open_url: String::from("https://www.google.com"),
        open_file: String::from("/grants/doc.pdf"),
        launch_mounts: String::new(),
        launch_share_group: String::new(),
        zone: None,
    };
    let raw = cookie.encode().unwrap();
    assert_eq!(raw.len(), SNAPSHOT_COOKIE_BYTES);
    assert_eq!(SnapshotCookie::decode(&raw).unwrap(), cookie);

    let mut bad_cookie = raw;
    bad_cookie[0] = b'X';
    assert!(SnapshotCookie::decode(&bad_cookie).is_err());
}

#[test]
fn v3_smp_manifest_and_store_index_roundtrip() {
    use cranos_runtime::vm_snapshot::{
        SNAPSHOT_STORE_INDEX_BYTES, SmpVcpuSnapshot, SnapshotStoreIndex, SnapshotStoreSlot,
        decode_store_index, encode_store_index,
    };

    let manifest = SnapshotManifest {
        name: String::from("chrome_smp"),
        mem_mib: 4096,
        tsc_hz: 3_493_000_000,
        vcpus: vec![
            VcpuSnapshot {
                vcpu_id: 0,
                rip: 0x0040_3148,
                ..VcpuSnapshot::default()
            },
            VcpuSnapshot {
                vcpu_id: 1,
                rip: 0xFFFF_FFFF_8100_1234,
                ..VcpuSnapshot::default()
            },
        ],
        device: DeviceSnapshot::default(),
        chunks: vec![],
        platform: Some(PlatformSnapshot {
            capture_tsc: 123_456_789,
            cookie_gpa: 0x01FF_0000,
            cookie_gva: 0x0040_9000,
            app_key: String::from("venus/chrome+venus"),
            image: SnapshotImage {
                size: 943_718_400,
                ..Default::default()
            },
            home_write_seq: 42,
            smp_vcpus: vec![
                SmpVcpuSnapshot {
                    apic_base: 0xFEE0_0D00,
                    x2apic: true,
                    lapic: LapicSnapshot {
                        apic_base: 0xFEE0_0D00,
                        ..LapicSnapshot::default()
                    },
                    timer_remaining_tsc: 500_000,
                    timer_period_tsc: 3_493_000,
                    isr: [0, 1, 0, 0],
                    irr: [0, 0, 4, 0],
                    initialized: true,
                    halted: false,
                    capturing: true,
                },
                SmpVcpuSnapshot {
                    apic_base: 0xFEE0_0C00,
                    x2apic: true,
                    lapic: LapicSnapshot {
                        apic_base: 0xFEE0_0C00,
                        ..LapicSnapshot::default()
                    },
                    initialized: true,
                    halted: true,
                    capturing: false,
                    ..SmpVcpuSnapshot::default()
                },
            ],
            ..PlatformSnapshot::default()
        }),
    };
    let enc = encode_manifest(&manifest).unwrap();
    let dec = decode_manifest(&enc).unwrap();
    assert_eq!(dec, manifest);

    let idx = SnapshotStoreIndex {
        seq: 7,
        slots: vec![SnapshotStoreSlot {
            app_key: String::from("venus/chrome+venus"),
            offset: SnapshotStoreIndex::DATA_BASE_OFFSET,
            byte_len: 300 * 1024 * 1024,
            image_size: 943_718_400,
            home_write_seq: 42,
            generation: 3,
            mem_mib: 4096,
            chunk_count: 150,
            vcpu_count: 6,
        }],
        ..Default::default()
    };
    let page = encode_store_index(&idx).unwrap();
    assert_eq!(page.len(), SNAPSHOT_STORE_INDEX_BYTES);
    assert_eq!(decode_store_index(&page).unwrap(), idx);

    // Replacing an existing slot allocates non-overlapping space first for A/B atomicity.
    let next_off = idx
        .find_free_region(2 * 1024 * 1024 * 1024, 300 * 1024 * 1024, None)
        .unwrap();
    assert_eq!(
        next_off,
        SnapshotStoreIndex::DATA_BASE_OFFSET + 300 * 1024 * 1024
    );
    // Corrupting any byte fails SHA-256 verification.
    let mut bad = page;
    bad[20] ^= 0x80;
    assert!(decode_store_index(&bad).is_err());
}

#[test]
fn guest_prefetch_uses_the_same_names_as_capture_and_restore() {
    use cranos_runtime::vm_snapshot::cache_name;
    assert_eq!(cache_name("base:desktop"), "base:desktop");
    assert_eq!(cache_name("desktop/editor"), "app:desktop/editor");
}

fn guest_superblock() -> [u8; 1024] {
    let mut sb = [0; 1024];
    sb[0x38..0x3a].copy_from_slice(&0xef53u16.to_le_bytes());
    sb[0x68..0x78].fill(1);
    sb
}

#[test]
fn guest_restore_rejects_rebuilt_images_and_old_manifests() {
    let size = 702_545_920;
    let sb = guest_superblock();
    let original = SnapshotImage::from_ext4(size, &sb).unwrap();
    let mut rebuilt = sb;
    rebuilt[0x68] ^= 1; // new filesystem UUID, identical capacity
    let mut edited = sb;
    edited[0x30] ^= 1; // changed write time, identical UUID
    for (key, home) in [("base:desktop", None), ("desktop/editor", Some(7))] {
        let mut manifest = SnapshotManifest {
            name: key.into(),
            mem_mib: 2048,
            tsc_hz: 1_000_000_000,
            vcpus: vec![VcpuSnapshot::default()],
            device: DeviceSnapshot::default(),
            chunks: vec![],
            platform: Some(PlatformSnapshot {
                app_key: key.into(),
                image: original,
                home_write_seq: home.unwrap_or(0),
                ..Default::default()
            }),
        };
        let bytes = encode_manifest(&manifest).unwrap();
        assert_eq!(&bytes[8..12], &4u32.to_le_bytes());
        let disk = encode_disk_snapshot(&manifest, &[]).unwrap();
        let decoded = decode_disk_header(&disk).unwrap().manifest;
        assert_eq!(decoded, manifest);
        for candidate in [&manifest, &decoded] {
            assert!(candidate.matches_guest(key, original, home, 2048, 1));
            for stale in [
                SnapshotImage::from_ext4(size, &rebuilt).unwrap(),
                SnapshotImage::from_ext4(size, &edited).unwrap(),
                SnapshotImage::from_ext4(size + 4096, &sb).unwrap(),
                SnapshotImage::default(),
            ] {
                assert!(!candidate.matches_guest(key, stale, home, 2048, 1));
            }
            assert!(!candidate.matches_guest("other/editor", original, home, 2048, 1));
            assert!(!candidate.matches_guest(key, original, Some(home.unwrap_or(0) + 1), 2048, 1));
            assert!(!candidate.matches_guest(key, original, home, 1024, 1));
            // The automatic size is 1984 MiB today. The person chose no size, or 576, 1984 or 2048. Only a
            // guest of its own has the chosen size.
            for (configured, today, is_common, fits) in [
                (0, 1984, false, true),
                (1984, 1984, false, false),
                (2048, 2048, false, true),
                (0, 1984, true, true),
                (576, 1984, true, true),
            ] {
                let size = kept_size(configured, today, is_common);
                assert_eq!(
                    candidate.matches_guest(key, original, home, size, 1),
                    fits,
                    "{configured}"
                );
                assert!(!candidate.matches_guest(key, original, home, size, 2));
            }
            let huge = SnapshotManifest {
                mem_mib: 1 << 20,
                ..candidate.clone()
            };
            assert!(!huge.matches_guest(key, original, home, kept_size(0, 1984, false), 1));
            assert!(!candidate.matches_guest(key, original, home, 2048, 2));
        }

        manifest.platform.as_mut().unwrap().image.superblock_sha256 = [0; 32];
        let old = encode_manifest(&manifest).unwrap();
        assert_eq!(&old[8..12], &3u32.to_le_bytes());
        let legacy = decode_manifest(&old).unwrap();
        assert_eq!(legacy, manifest);
        assert!(!legacy.matches_guest(key, original, home, 2048, 1));
        assert!(!legacy.matches_guest(key, manifest.platform.unwrap().image, home, 2048, 1));
    }
}

#[test]
fn snapshot_image_requires_a_complete_ext4_superblock_with_a_uuid() {
    let mut sb = guest_superblock();
    assert!(SnapshotImage::from_ext4(2047, &sb).is_none());
    assert!(SnapshotImage::from_ext4(4096, &sb[..1023]).is_none());
    sb[0x38] ^= 1;
    assert!(SnapshotImage::from_ext4(4096, &sb).is_none());
    sb[0x38] ^= 1;
    sb[0x68..0x78].fill(0);
    assert!(SnapshotImage::from_ext4(4096, &sb).is_none());
}

#[test]
fn image_replacement_during_boot_only_stops_template_capture() {
    let sb = guest_superblock();
    let image = SnapshotImage::from_ext4(4096, &sb).unwrap();
    let mut updated = sb;
    updated[0x68] ^= 1;
    for template in [true, false] {
        assert_eq!(image.capture_after_open(Some(image), template), Ok(true));
    }
    for current in [None, SnapshotImage::from_ext4(4096, &updated)] {
        assert!(image.capture_after_open(current, true).is_err());
        assert_eq!(image.capture_after_open(current, false), Ok(false));
    }
}

#[test]
fn prefetch_does_not_retry_rejected_slots_or_use_replaced_extents() {
    use cranos_runtime::vm_snapshot::{SnapshotPrefetch, SnapshotStoreIndex, SnapshotStoreSlot};
    let slot = |key: &str, generation| SnapshotStoreSlot {
        app_key: key.into(),
        generation,
        ..Default::default()
    };
    let mut index = SnapshotStoreIndex {
        slots: vec![
            slot("old", 1),
            slot("rejected", 4),
            slot("foreground", 3),
            slot("replaced", 2),
        ],
        ..Default::default()
    };
    let mut queue = SnapshotPrefetch::new(&index);
    assert_eq!(queue.next_slot(&index).unwrap().app_key, "rejected");
    // The foreground rejected the first snapshot and evicted it from RAM.
    // Its slot remains intact. The background worker must move on.
    queue.skip("foreground");
    index.slots[3].offset += SnapshotStoreIndex::SLOT_ALIGN;
    assert_eq!(queue.next_slot(&index).unwrap().app_key, "old");
    assert_eq!(queue.next_slot(&index), None);
    assert_eq!(index.slots.len(), 4);
}

#[test]
fn snapshot_cookie_v2_carries_mounts_and_share_group_and_v1_fails_closed() {
    use cranos_runtime::vm_snapshot::{
        SNAPSHOT_COOKIE_BYTES, SNAPSHOT_COOKIE_BYTES_V2, SNAPSHOT_COOKIE_MOUNTS_BYTES,
        SNAPSHOT_COOKIE_SHORT_BYTES, SNAPSHOT_COOKIE_VERSION, SNAPSHOT_COOKIE_VERSION_V2,
        SnapshotCookie, can_restore_app_cookie, can_restore_base_cookie,
        cookie_version_from_header,
    };

    let base_v1 = SnapshotCookie {
        flags: 0,
        restore_gen: 3,
        epoch_secs: 1_798_000_000,
        rng64: [1, 2, 3, 4],
        launch_program: String::from("calc"),
        launch_home: String::from("dir"),
        launch_flags: String::from("web,audio"),
        open_url: String::new(),
        open_file: String::from("/grants/1/report.pdf"),
        launch_mounts: String::new(),
        launch_share_group: String::new(),
        zone: None,
    };
    let enc_v1 = base_v1.encode_for_version(SNAPSHOT_COOKIE_VERSION).unwrap();
    assert_eq!(enc_v1.len(), SNAPSHOT_COOKIE_BYTES);
    assert_eq!(
        cookie_version_from_header(&enc_v1),
        Some(SNAPSHOT_COOKIE_VERSION)
    );
    assert_eq!(SnapshotCookie::decode(&enc_v1).unwrap(), base_v1);

    // Populating mounts or share_group fails closed on v1 encode and v1 capability check.
    let mounted_group = SnapshotCookie {
        launch_program: String::from("zygote"),
        launch_mounts: String::from("alpha:ro,beta:rw"),
        launch_share_group: String::from("group_a"),
        open_file: String::new(),
        ..base_v1.clone()
    };
    assert!(mounted_group.encode().is_err());
    assert!(
        mounted_group
            .encode_for_version(SNAPSHOT_COOKIE_VERSION)
            .is_err()
    );
    assert!(!can_restore_base_cookie(
        SNAPSHOT_COOKIE_VERSION,
        "alpha:ro",
        None,
        ""
    ));
    assert!(!can_restore_base_cookie(
        SNAPSHOT_COOKIE_VERSION,
        "",
        Some("group_a"),
        ""
    ));
    assert!(can_restore_base_cookie(
        SNAPSHOT_COOKIE_VERSION,
        "",
        None,
        "/grants/1/a.txt"
    ));

    // v2 round-trips mounts and share_group cleanly inside the 2048-byte layout.
    assert!(can_restore_base_cookie(
        SNAPSHOT_COOKIE_VERSION_V2,
        "alpha:ro,beta:rw",
        Some("group_a"),
        ""
    ));
    let enc_v2 = mounted_group
        .encode_for_version(SNAPSHOT_COOKIE_VERSION_V2)
        .unwrap();
    assert_eq!(enc_v2.len(), SNAPSHOT_COOKIE_BYTES_V2);
    assert_eq!(
        cookie_version_from_header(&enc_v2),
        Some(SNAPSHOT_COOKIE_VERSION_V2)
    );
    assert_eq!(SnapshotCookie::decode(&enc_v2).unwrap(), mounted_group);
    // The zone goes only into a v2 page. A v1 page and a page of an older desktop stay valid.
    let zoned = |zone| SnapshotCookie {
        zone: Some(zone),
        ..base_v1.clone()
    };
    assert_eq!(zoned(Zone::UTC).encode().unwrap(), enc_v1[..]);
    for zone in Zone::all().chain([Zone::UTC]) {
        let page = zoned(zone).encode_v2().unwrap();
        assert_eq!(SnapshotCookie::decode(&page).unwrap(), zoned(zone));
        assert_eq!(page[..1600], base_v1.encode_v2().unwrap()[..1600]);
    }
    assert_eq!(enc_v2[1600..], [0; 448]);
    let mut other = zoned(Zone::find("Asia/Tokyo").unwrap())
        .encode_v2()
        .unwrap();
    other[1608..1612].copy_from_slice(b"Mars");
    assert_eq!(SnapshotCookie::decode(&other).unwrap(), base_v1);
    // Truncated v2 buffer is rejected.
    assert!(SnapshotCookie::decode(&enc_v2[..SNAPSHOT_COOKIE_BYTES]).is_err());

    // Overlong strings and interior NULs are rejected.
    let too_long_mounts = "a".repeat(SNAPSHOT_COOKIE_MOUNTS_BYTES);
    let too_long_group = "g".repeat(SNAPSHOT_COOKIE_SHORT_BYTES);
    assert!(!can_restore_base_cookie(
        SNAPSHOT_COOKIE_VERSION_V2,
        &too_long_mounts,
        None,
        ""
    ));
    assert!(!can_restore_base_cookie(
        SNAPSHOT_COOKIE_VERSION_V2,
        "",
        Some(&too_long_group),
        ""
    ));
    assert!(!can_restore_base_cookie(
        SNAPSHOT_COOKIE_VERSION_V2,
        "a\0b",
        None,
        ""
    ));

    // Exact version matching: unsupported/future versions (0, 3, u32::MAX) must fail closed
    // across base restore, fresh app snapshot restore, and cookie encoding.
    assert!(can_restore_app_cookie(SNAPSHOT_COOKIE_VERSION, ""));
    assert!(can_restore_app_cookie(
        SNAPSHOT_COOKIE_VERSION,
        "/grants/1/a.txt"
    ));
    assert!(can_restore_app_cookie(
        SNAPSHOT_COOKIE_VERSION_V2,
        "/grants/1/a.txt"
    ));
    assert!(!can_restore_app_cookie(
        SNAPSHOT_COOKIE_VERSION_V2,
        "bad\0path"
    ));
    for unsupported in [0u32, 3u32, u32::MAX] {
        assert!(!can_restore_base_cookie(unsupported, "", None, ""));
        assert!(!can_restore_base_cookie(
            unsupported,
            "alpha:ro",
            Some("group_a"),
            ""
        ));
        assert!(!can_restore_app_cookie(unsupported, ""));
        assert!(!can_restore_app_cookie(unsupported, "/grants/1/a.txt"));
        assert!(base_v1.encode_for_version(unsupported).is_err());
        assert!(mounted_group.encode_for_version(unsupported).is_err());
    }
}

#[test]
fn a_new_copy_takes_the_place_of_the_oldest_ones() {
    use cranos_runtime::vm_snapshot::{
        MAX_SNAPSHOT_STORE_SLOTS, SnapshotStoreIndex, SnapshotStoreSlot,
    };
    const MIB: u64 = 1 << 20;
    let slot = |key: &str, offset, byte_len| SnapshotStoreSlot {
        app_key: key.into(),
        offset,
        byte_len,
        ..Default::default()
    };
    let keys = |index: &SnapshotStoreIndex| {
        index
            .slots
            .iter()
            .map(|s| s.app_key.clone())
            .collect::<Vec<_>>()
    };
    let mut index = SnapshotStoreIndex::default();
    for (key, offset) in [("a", 2), ("b", 12), ("c", 22)] {
        index.add(slot(key, offset * MIB, 9 * MIB + 1));
    }
    // The generations count upwards from the oldest entry.
    assert_eq!(
        index.slots.iter().map(|s| s.generation).collect::<Vec<_>>(),
        [1, 2, 3]
    );

    // The older copy of the same program goes first. Its place is enough.
    let mut same = index.clone();
    assert_eq!(
        same.make_room(32 * MIB, 10 * MIB, "b"),
        Some((12 * MIB, vec![]))
    );
    assert_eq!(keys(&same), ["a", "c"]);
    // Another program needs the place of the oldest one.
    let mut other = index.clone();
    assert_eq!(
        other.make_room(32 * MIB, 10 * MIB, "d"),
        Some((2 * MIB, vec!["a".into()]))
    );
    assert_eq!(keys(&other), ["b", "c"]);
    // A large copy needs two places side by side.
    let mut large = index.clone();
    assert_eq!(
        large.make_room(32 * MIB, 20 * MIB, "d"),
        Some((2 * MIB, vec!["a".into(), "b".into()]))
    );
    assert_eq!(keys(&large), ["c"]);
    // A copy that never fits keeps the other programs.
    let mut never = index.clone();
    assert_eq!(never.make_room(32 * MIB, 40 * MIB, "b"), None);
    assert_eq!(keys(&never), ["a", "c"]);
    // The index has a limited number of entries.
    let mut full = SnapshotStoreIndex::default();
    let count = MAX_SNAPSHOT_STORE_SLOTS as u64;
    for i in 0..count {
        full.add(slot(&i.to_string(), (2 + 2 * i) * MIB, MIB));
    }
    assert!(full.make_room(1 << 40, MIB, "new").is_some());
    assert_eq!(full.slots.len(), MAX_SNAPSHOT_STORE_SLOTS - 1);
    assert!(!keys(&full).contains(&"0".to_string()));
}

#[test]
fn stored_containers_never_leave_the_store_for_a_kept_program() {
    use cranos_runtime::{
        linux_base,
        vm_snapshot::{SnapshotStoreIndex, SnapshotStoreSlot},
    };
    const MIB: u64 = 1 << 20;
    let mut index = SnapshotStoreIndex::default();
    for (key, offset, mib) in [
        (linux_base::KEY, 2, 4),
        ("base:desktop", 8, 4),
        ("a", 14, 8),
        ("b", 24, 6),
    ] {
        index.add(SnapshotStoreSlot {
            app_key: key.into(),
            offset: offset * MIB,
            byte_len: mib * MIB,
            ..Default::default()
        });
    }
    let removed = |mib: u64| {
        index
            .clone()
            .make_room(32 * MIB, mib * MIB, "c")
            .map(|(_, removed)| removed)
    };
    // Oldest kept program ("a") leaves first; base containers stay untouched.
    assert_eq!(removed(4), Some(vec!["a".to_string()]));
    assert_eq!(removed(10), Some(vec!["a".to_string()]));
    // Needs both kept programs' contiguous span (12..32 = 20 MiB); base containers remain intact.
    assert_eq!(removed(14), Some(vec!["a".to_string(), "b".into()]));
    assert_eq!(removed(20), Some(vec!["a".to_string(), "b".into()]));
    // Asking for more than the 20 MiB non-base span fails rather than evicting any base slot.
    assert_eq!(removed(22), None);
    assert_eq!(removed(28), None);
    let mut fail = index.clone();
    assert_eq!(fail.make_room(32 * MIB, 22 * MIB, "c"), None);
    assert!(fail.slots.iter().any(|s| s.app_key == linux_base::KEY));
    assert!(fail.slots.iter().any(|s| s.app_key == "base:desktop"));
}

#[test]
fn a_copy_can_grow_without_the_place_of_another_program() {
    use cranos_runtime::vm_snapshot::{SnapshotStoreIndex, SnapshotStoreSlot};
    const MIB: u64 = 1 << 20;
    let mut index = SnapshotStoreIndex::default();
    let mut save = |key: &str, mib: u64| {
        let (offset, removed) = index.make_room(4096 * MIB, mib * MIB, key).unwrap();
        index.add(SnapshotStoreSlot {
            app_key: key.into(),
            offset,
            byte_len: mib * MIB,
            ..Default::default()
        });
        removed
    };
    for (key, mib) in [
        ("a", 1688),
        ("b", 1688),
        ("a", 1694),
        ("b", 1750),
        ("a", 1700),
    ] {
        assert!(save(key, mib).is_empty(), "{key} with {mib} MiB");
    }
    assert_eq!(save("a", 2100), ["b"]);
    assert!(save("c", 1000).is_empty());
}

#[test]
fn a_copy_moves_beside_itself() {
    use cranos_runtime::vm_snapshot::{SnapshotStoreIndex, SnapshotStoreSlot};
    const MIB: u64 = 1 << 20;
    let mut index = SnapshotStoreIndex::default();
    for (key, offset) in [("a", 2), ("b", 12)] {
        index.add(SnapshotStoreSlot {
            app_key: key.into(),
            offset: offset * MIB,
            byte_len: 10 * MIB,
            ..Default::default()
        });
    }
    let slots = index.slots.clone();
    let place = index.place_beside(32 * MIB, 10 * MIB, "a").unwrap();
    assert_eq!((place, &index.slots), (22 * MIB, &slots));
    // No other copy leaves for it.
    assert_eq!(index.place_beside(32 * MIB, 11 * MIB, "a"), None);
    assert_eq!(index.slots, slots);
    // The program closed again in the meantime.
    let old = SnapshotStoreSlot {
        generation: slots[0].generation + 9,
        ..slots[0].clone()
    };
    assert!(!index.move_copy(&old, place, 10 * MIB));
    assert_eq!(index.slots, slots);
    // The age stays, so the same copy leaves the store first.
    assert!(index.move_copy(&slots[0], place, 9 * MIB));
    let moved = SnapshotStoreSlot {
        offset: place,
        byte_len: 9 * MIB,
        ..slots[0].clone()
    };
    assert!(
        index.slots.contains(&moved) && index.slots.contains(&slots[1]) && index.slots.len() == 2
    );
    assert_eq!(index.place_beside(32 * MIB, 10 * MIB, "b"), Some(2 * MIB));
}

#[test]
fn a_copy_on_the_disk_leaves_the_ram_first() {
    use cranos_runtime::vm_snapshot::{MemoryNeed::*, memory_of_closed_programs as choose};
    assert_eq!(choose(&[], Some(100)), Nothing);
    // The oldest copy on the disk loses nothing.
    assert_eq!(
        choose(&[None, Some(7), Some(0), Some(0)], Some(100)),
        Take(2)
    );
    assert_eq!(choose(&[None, Some(0)], None), Take(1));
    // A short wait saves the only copy, also when another program has no place on the disk.
    assert_eq!(choose(&[Some(100), Some(200)], Some(100)), Wait);
    assert_eq!(choose(&[None, Some(50)], Some(100)), Wait);
    // A new program takes nothing from a closed one that would start new.
    assert_eq!(choose(&[Some(101), Some(200)], Some(100)), Nothing);
    assert_eq!(choose(&[None, None], Some(100)), Nothing);
    // A running guest cannot wait. The oldest program starts new.
    assert_eq!(choose(&[Some(1)], None), Take(0));
    assert_eq!(choose(&[], None), Nothing);
}

fn rules(rows: &[(&str, bool)]) -> cranos_runtime::kept_memory::Rules {
    cranos_runtime::kept_memory::Rules::new(
        rows.iter()
            .map(|(name, keeps)| (String::from(*name), *keeps))
            .collect(),
    )
}

fn entries_of(page: &[u8], keys: &[&str]) -> usize {
    let len = 24 + keys.iter().map(|key| 2 + key.len() + 49).sum::<usize>();
    assert!(len < page.len() - 32);
    len
}

#[test]
fn an_older_version_reads_an_index_with_marks_as_before() {
    use cranos_runtime::vm_snapshot::{
        SnapshotStoreIndex, SnapshotStoreSlot, decode_store_index, encode_store_index,
    };
    let key = |i: usize| format!("{i:0>128}");
    let slots = (0..16)
        .map(|i| SnapshotStoreSlot {
            app_key: key(i),
            offset: i as u64,
            vcpu_count: 7,
            ..Default::default()
        })
        .collect();
    // The largest old index has 16 long names. Each row of the catalog can have two marks.
    let mut index = SnapshotStoreIndex {
        seq: 9,
        slots,
        ..Default::default()
    };
    let old = encode_store_index(&index).unwrap();
    index.clean = (0..64).map(|i| u64::MAX - i).collect();
    index.wiping = true;
    let new = encode_store_index(&index).unwrap();
    assert_eq!(decode_store_index(&new).unwrap(), index);

    let keys: Vec<String> = (0..16).map(key).collect();
    let len = entries_of(&old, &keys.iter().map(String::as_str).collect::<Vec<_>>());
    assert_eq!(old[..len], new[..len]);
    assert!(old[len..old.len() - 32].iter().all(|byte| *byte == 0));
    // The index of an older version has no marks.
    let old = decode_store_index(&old).unwrap();
    assert_eq!(
        (old.slots, old.clean, old.wiping),
        (index.slots, vec![], false)
    );
}

#[test]
fn a_wipe_covers_each_free_block_and_no_block_of_a_copy() {
    use cranos_runtime::vm_snapshot::{SnapshotStoreIndex, SnapshotStoreSlot};
    const MIB: u64 = 1 << 20;
    let slot = |key: &str, offset: u64, byte_len: u64| SnapshotStoreSlot {
        app_key: key.into(),
        offset,
        byte_len,
        ..Default::default()
    };
    let slots = vec![
        slot("a/late~1", 20 * MIB, 4 * MIB + 8192),
        slot("a/first~1", 2 * MIB, 2 * MIB + 4096),
        slot("a/next~1", 6 * MIB, 6 * MIB),
        slot("a/off~1", 12 * MIB, 2 * MIB),
    ];
    let mut index = SnapshotStoreIndex {
        slots,
        ..Default::default()
    };
    let off = rules(&[("a/off~1", false), ("a/next~1", true)]);
    assert!(!index.needs_wipe(&rules(&[("a/off~1", true)])));
    assert!(!index.needs_wipe(&cranos_runtime::kept_memory::Rules::unknown()));
    assert!(index.needs_wipe(&off));
    assert_eq!(index.begin_wipe(&off), Some(vec!["a/off~1".to_string()]));
    // The same wipe goes on after a pause.
    assert_eq!(index.begin_wipe(&off), None);

    let (mut at, mut free) = (0, Vec::new());
    while let Some((place, len)) = index.next_free(28 * MIB, at, MIB) {
        assert!(place >= at && len > 0 && len <= MIB && place % 4096 == 0);
        free.push((place, len));
        at = place + len;
    }
    let is_free = |byte: u64| {
        free.iter()
            .any(|&(place, len)| (place..place + len).contains(&byte))
    };
    for block in 0..28 * MIB / 4096 {
        let byte = block * 4096;
        let used = byte < 2 * MIB
            || index
                .slots
                .iter()
                .any(|s| (s.offset..s.offset + s.byte_len).contains(&byte));
        assert_eq!(is_free(byte), !used, "block at {byte}");
    }
    assert_eq!(index.next_free(28 * MIB, 28 * MIB, MIB), None);

    // The end of the wipe.
    index.wiping = false;
    assert!(!index.needs_wipe(&off));
    // A program without an older copy joins.
    assert!(index.needs_wipe(&rules(&[("a/off~1", false), ("a/more~1", false)])));
    // The person switches the copy on and later off again. The chunks of a copy can reach the disk
    // without an entry.
    assert!(index.make_room(28 * MIB, MIB, "a/off~1").is_some());
    assert!(!index.needs_wipe(&rules(&[("a/off~1", true)])));
    assert!(index.needs_wipe(&off));
}

#[test]
fn a_copy_that_begins_during_a_wipe_needs_another_wipe_later() {
    use cranos_runtime::vm_snapshot::SnapshotStoreIndex;
    let (off, on) = (rules(&[("a/x~1", false)]), rules(&[("a/x~1", true)]));
    let mut index = SnapshotStoreIndex::default();
    assert_eq!(index.begin_wipe(&off), Some(vec![]));
    assert!(index.make_room(1 << 30, 1 << 20, "a/x~1").is_some());
    index.wiping = false;
    assert!(!index.needs_wipe(&on));
    assert!(index.needs_wipe(&off));
}

#[test]
fn the_memory_of_the_boot_test_has_the_right_format() {
    let scripts = concat!(env!("CARGO_MANIFEST_DIR"), "/../../scripts");
    let file = std::env::temp_dir().join(format!("cranos-saved-memory-{}", std::process::id()));
    let run = "import pathlib, saved_memory, sys; saved_memory.write_store(pathlib.Path(sys.argv[1]), {'base:one': 2, 'two': 6}, 2)";
    let status = std::process::Command::new("python3")
        .args(["-B", "-c", run])
        .arg(&file)
        .env("PYTHONPATH", scripts)
        .status();
    assert!(status.unwrap().success());
    let data = std::fs::read(&file).unwrap();
    std::fs::remove_file(&file).unwrap();
    let index = newest_store_index(&[0, 4096].map(|at| data[at..at + 4096].try_into().unwrap()));
    assert_eq!(
        index
            .slots
            .iter()
            .map(|slot| slot.app_key.as_str())
            .collect::<Vec<_>>(),
        ["base:one", "two"]
    );
    for slot in &index.slots {
        let data = &data[slot.offset as usize..][..slot.byte_len as usize];
        let header = decode_disk_header(data).unwrap();
        let platform = header.manifest.platform.as_ref().unwrap();
        assert!(platform.app_key == slot.app_key && platform.image.has_identity());
        assert_eq!(
            (header.manifest.mem_mib, header.chunk_offsets.len() as u32),
            (slot.mem_mib, slot.chunk_count)
        );
        for (desc, at) in header.manifest.chunks.iter().zip(&header.chunk_offsets) {
            assert!(
                verify_disk_chunk(desc, &data[*at as usize..][..desc.byte_len as usize]).is_ok()
            );
        }
    }
}

#[test]
fn the_programs_of_a_shared_guest_are_a_part_of_its_copy() {
    use cranos_runtime::zygote::{SavedApp, SavedGroup};
    let app = |app_id, program: &str, label: &str| SavedApp {
        app_id,
        guest_pid: 40 + app_id,
        program: program.into(),
        label: label.into(),
    };
    let group = SavedGroup {
        capabilities: 5,
        next_app_id: 8,
        apps: vec![
            app(2, "writer", "Schreiber \u{e4}\u{f6}"),
            app(7, "calc", ""),
        ],
    };
    let image = SnapshotImage {
        size: 1 << 20,
        superblock_sha256: [7; 32],
    };
    let manifest = |group: Option<SavedGroup>| SnapshotManifest {
        name: String::from("app:pkg_a/zygote"),
        mem_mib: 2048,
        tsc_hz: 3_500_000_000,
        vcpus: vec![VcpuSnapshot::default()],
        device: DeviceSnapshot::default(),
        chunks: Vec::new(),
        platform: Some(PlatformSnapshot {
            image,
            group,
            ..PlatformSnapshot::default()
        }),
    };
    let bytes = encode_manifest(&manifest(Some(group.clone()))).unwrap();
    assert_eq!(bytes[8], 5);
    assert_eq!(
        decode_manifest(&bytes).unwrap(),
        manifest(Some(group.clone()))
    );
    // An older CranOS still reads the copy of a program alone.
    let alone = encode_manifest(&manifest(None)).unwrap();
    assert_eq!(alone[8], 4);
    assert_eq!(decode_manifest(&alone).unwrap(), manifest(None));

    let many = SavedGroup {
        apps: vec![app(1, "x", "x"); 17],
        ..group.clone()
    };
    assert!(encode_manifest(&manifest(Some(many))).is_err());
    let long = SavedGroup {
        apps: vec![app(1, &"x".repeat(256), "x")],
        ..group
    };
    assert!(encode_manifest(&manifest(Some(long))).is_err());
}
