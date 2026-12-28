use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::block_volume::PhysicalExtent;
use cranos_runtime::program_note::ProgramNote;
use cranos_runtime::storage_vfs_hotpath::{
    DecodedVfs2ReplyHeader, ReaddirWireEntry, SnapshotHostEntryView, SnapshotSavingView,
    StorageHelloFeatures, StoragePartitionView, decode_vfs2_reply_header, find_chunk_frame_hpa,
    format_vol_name_stack, is_vfs_access_error, iter_readdir_page, matches_cache_name,
    normalize_service_host_path_into, parse_canonical_service_vol_tail, parse_storage_hello,
    service_tail_holds, split_normalized_service_path, target_vol_and_tail,
    translate_extent_slices_into, write_host_vfs_read_json, write_host_vfs_readdir_json,
    write_snapshot_host_status_json, write_snapshot_store_status_json, write_storage_status_json,
};
use cranos_runtime::vfs_bridge::{
    ContainerMount, DynamicGrant, HEADER_BYTES, MountMode, OP_STAT, STATUS_OK, UsedPlace,
    VFS2_MAGIC, VfsDirEntry, VfsReplyHeader, encode_reply_header_v2, has_one_writer,
    pack_readdir_page, parse_host_path, resolve_scoped_access, resolve_scoped_access_into,
    unpack_readdir_page,
};
use cranos_runtime::vm_snapshot::{SnapshotStoreIndex, SnapshotStoreSlot, cache_name};
use cranos_runtime::vr_host_hotpath::write_json_str;

struct CountingAlloc;

thread_local! {
    static COUNT_ENABLED: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<u64> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<u64> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNT_ENABLED.with(|enabled| {
            if enabled.get() {
                THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + layout.size() as u64));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNT_ENABLED.with(|enabled| {
            if enabled.get() {
                THREAD_ALLOCS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + new_size as u64));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, u64, u64) {
    THREAD_ALLOCS.with(|c| c.set(0));
    THREAD_ALLOC_BYTES.with(|b| b.set(0));
    COUNT_ENABLED.with(|e| e.set(true));
    let res = f();
    COUNT_ENABLED.with(|e| e.set(false));
    let allocs = THREAD_ALLOCS.with(Cell::get);
    let bytes = THREAD_ALLOC_BYTES.with(Cell::get);
    (res, allocs, bytes)
}

fn reference_parse_live_service_path(host_path: &str) -> Option<(String, String)> {
    let trimmed = host_path.trim();
    let normalized = if trimmed.starts_with('/') {
        String::from(trimmed)
    } else if let Some((vol, rel)) = trimmed.split_once(':') {
        let rel = rel.trim_start_matches('/');
        if rel.is_empty() {
            format!("/{vol}")
        } else {
            format!("/{vol}/{rel}")
        }
    } else {
        return None;
    };
    let target = parse_host_path(&normalized).ok()?;
    let (vol, rel) = target.service_path()?;
    let svc_path = if rel == "/" {
        format!("/{vol}")
    } else {
        format!("/{vol}{rel}")
    };
    Some((vol, svc_path))
}

#[test]
fn target_vol_and_tail_and_path_normalization_match_vfs_bridge_exhaustively() {
    let sample_paths = [
        "vol0:/",
        "vol0:/cranos/homes/chrome",
        "/vol0",
        "/vol0/",
        "/vol0/cranos/images/app.img",
        "/ntfs0",
        "/ntfs2/steamwin/steamapps",
        "/ntfs/ntfs2/steamwin",
        "ntfs2:/Games/Beat Saber",
        "/btrfs0/subvol/data",
        "/xfs1/archive",
        "/vfat0/docs",
        "/f2fs0/cache",
        "/exfat0/media/movie.mp4",
        "/iso0/boot/grub",
        "/usb0/photos/img.png",
        "/esp0/EFI",
        "/data/Pictures",
        "/ram/script.cs",
        "/",
        "relative/path",
        "/vol0/../esp0",
        "/vol0/WIFI.KEY",
        "/vol0/EFI/cranos/LOCK.KEY",
        "/vol0/EFI/cranos/STORE.KEY",
        "/vol0/EFI/cranos/token",
    ];

    let mut scratch = String::new();
    for raw in sample_paths {
        // 1. Target decomposition parity vs HostVfsTarget::service_path()
        if let Ok(target) = parse_host_path(raw) {
            let ref_sp = target.service_path();
            let got = target_vol_and_tail(&target).map(|(v, t)| (String::from(v), format!("/{t}")));
            assert_eq!(got, ref_sp, "target_vol_and_tail mismatch on {raw:?}");
        }

        // 2. Live service target normalization parity
        let ref_live = reference_parse_live_service_path(raw);
        let got_live = normalize_service_host_path_into(raw, &mut scratch)
            .ok()
            .and_then(|vol_len| {
                let (vol, _) = split_normalized_service_path(&scratch, vol_len)?;
                Some((String::from(vol), scratch.clone()))
            });
        assert_eq!(
            got_live, ref_live,
            "normalize_service_host_path_into mismatch on {raw:?}"
        );

        // 3. Canonical mount parser must match parse_host_path().service_path() whenever Some
        if let Some((vol, tail)) = parse_canonical_service_vol_tail(raw) {
            let target = parse_host_path(raw).expect("canonical mount must pass parse_host_path");
            let (exp_vol, exp_rel) = target
                .service_path()
                .expect("canonical mount must be a service target");
            assert_eq!(vol, exp_vol, "vol mismatch on {raw:?}");
            assert_eq!(format!("/{tail}"), exp_rel, "tail mismatch on {raw:?}");
        }
    }

    // Colons inside slash-rooted Linux filenames are preserved cleanly.
    let vl = normalize_service_host_path_into("/vol0/logs/12:30:00.log", &mut scratch).unwrap();
    assert_eq!(
        split_normalized_service_path(&scratch, vl),
        Some(("vol0", "logs/12:30:00.log"))
    );
    assert_eq!(scratch, "/vol0/logs/12:30:00.log");

    // 4. service_tail_holds exact parity with GuestPath::holds & has_one_writer
    let tails = ["", "a", "a/b", "a/b/c", "a/bc", "ab", "cranos/homes/chrome"];
    for outer in tails {
        for inner in tails {
            let outer_slash = format!("/{outer}");
            let inner_slash = format!("/{inner}");
            let expected = inner_slash
                .strip_prefix(outer_slash.trim_end_matches('/'))
                .is_some_and(|r| r.is_empty() || r.starts_with('/'));
            assert_eq!(
                service_tail_holds(outer, inner),
                expected,
                "service_tail_holds({outer:?}, {inner:?})"
            );
        }
    }

    // 5. Stack volume name formatter parity
    let mut name_buf = [0u8; 24];
    for prefix in ["btrfs", "xfs", "vfat", "f2fs", "vol", "ntfs"] {
        for idx in [0usize, 1, 7, 12, 99, 1024] {
            assert_eq!(
                format_vol_name_stack(prefix, idx, &mut name_buf),
                Some(format!("{prefix}{idx}").as_str())
            );
        }
    }
}

#[test]
fn storage_hello_and_vfs2_wire_codecs_exact_parity() {
    let report = b"\
vol0:rw\n\
ntfs2:ro\n\
btrfs0:rw\n\
guest-base-v1\n\
folder-owner-v1\n\
home-mark-v1\n\
home-sum-v1\n\
replace-v1\n\
volume-sync-v1\n\
open-volume-v1\n\
file-claim-v1\n\
give-cache-v1\n\
limit-cache-v1\n\
unknown-future-flag\n\
";
    let mut vols = Vec::new();
    let feats = parse_storage_hello(report, |v, rw| vols.push((String::from(v), rw))).unwrap();
    assert_eq!(
        vols,
        vec![
            (String::from("vol0"), true),
            (String::from("ntfs2"), false),
            (String::from("btrfs0"), true),
        ]
    );
    assert_eq!(
        feats,
        StorageHelloFeatures {
            guests_stay_in_folder: true,
            new_entries_take_owner: true,
            marks_homes: true,
            sums_homes: true,
            can_replace: true,
            syncs_volumes: true,
            opens_volumes: true,
            protects_files: true,
            gives_cache: true,
            limits_cache: true,
        }
    );
    assert!(parse_storage_hello(&[0xFF, 0xFE], |_, _| {}).is_none());

    // VFS2 packed readdir page streaming iterator parity vs unpack_readdir_page
    let entries: Vec<VfsDirEntry> = (0..64)
        .map(|i| VfsDirEntry {
            name: format!("entry-{i:03}-café.txt"),
            is_dir: i % 3 == 0,
            size: (i as u64) * 4096,
        })
        .collect();
    let (packed, next_cursor) = pack_readdir_page(&entries, 0, 64 * 1024);
    assert_eq!(next_cursor, 0);
    let unpacked = unpack_readdir_page(&packed).unwrap();
    let streamed: Vec<VfsDirEntry> = iter_readdir_page(&packed)
        .map(|e| VfsDirEntry {
            name: String::from(e.name),
            is_dir: e.is_dir,
            size: e.size,
        })
        .collect();
    assert_eq!(streamed, unpacked);
    assert_eq!(streamed, entries);

    // VFS2 reply header codec round-trip
    let encoded = encode_reply_header_v2(VfsReplyHeader {
        magic: VFS2_MAGIC,
        op: OP_STAT,
        status: STATUS_OK,
        arg0: 0x0123_4567_89AB_CDEF,
        arg1: 0xDEAD_BEEF,
        payload_len: 128,
        aux0: 0o100644,
        aux1: 1_700_000_000,
    });
    assert_eq!(
        decode_vfs2_reply_header(&encoded),
        Some(DecodedVfs2ReplyHeader {
            op: OP_STAT,
            status: STATUS_OK,
            arg0: 0x0123_4567_89AB_CDEF,
            arg1: 0xDEAD_BEEF,
            aux0: 0o100644,
            aux1: 1_700_000_000,
        })
    );
    let mut bad_hdr = encoded;
    bad_hdr[0] ^= 0xFF;
    assert!(decode_vfs2_reply_header(&bad_hdr).is_none());
}

#[test]
fn snapshot_helpers_extent_translation_and_json_parity() {
    // 1. matches_cache_name exact parity with vm_snapshot::cache_name
    for slot in [
        "base:@linux",
        "base:@windows",
        "chrome",
        "steam",
        "app:nested",
        "",
    ] {
        let canonical = cache_name(slot);
        assert!(matches_cache_name(&canonical, slot));
        assert!(!matches_cache_name("app:other", slot));
        assert!(!matches_cache_name("base:other", slot));
    }

    // 2. O(log N) chunk lookup on sorted and unsorted fallback
    let sorted: Vec<(usize, u64)> = (0..256)
        .map(|i| (i * 2, 0x1000_0000 + (i as u64) * 0x20_0000))
        .collect();
    for i in 0..256 {
        assert_eq!(
            find_chunk_frame_hpa(&sorted, i * 2),
            Some(0x1000_0000 + (i as u64) * 0x20_0000)
        );
        assert_eq!(find_chunk_frame_hpa(&sorted, i * 2 + 1), None);
    }
    let unsorted = [(10usize, 0xAAAu64), (2, 0xBBBu64), (7, 0xCCCu64)];
    assert_eq!(find_chunk_frame_hpa(&unsorted, 2), Some(0xBBB));
    assert_eq!(find_chunk_frame_hpa(&unsorted, 7), Some(0xCCC));
    assert_eq!(find_chunk_frame_hpa(&unsorted, 9), None);

    // 3. Extent slice translation across multi-extent boundary
    let extents = [
        PhysicalExtent {
            log_start: 0,
            phys_start: 0x10_0000,
            len: 0x4000,
        },
        PhysicalExtent {
            log_start: 0x4000,
            phys_start: 0x90_0000,
            len: 0x8000,
        },
        PhysicalExtent {
            log_start: 0xC000,
            phys_start: 0x50_0000,
            len: 0x4000,
        },
    ];
    let mut slices = Vec::new();
    assert!(translate_extent_slices_into(
        &extents,
        0x1_0000,
        0x3000,
        0xA000,
        &mut slices
    ));
    assert_eq!(
        slices,
        vec![
            (0x10_3000, 0x1000),
            (0x90_0000, 0x8000),
            (0x50_0000, 0x1000)
        ]
    );
    assert!(translate_extent_slices_into(
        &extents,
        0x1_0000,
        0,
        0,
        &mut slices
    ));
    assert!(slices.is_empty());

    // 4. Streaming JSON writers exact schema parity
    let mut out = String::new();
    let saving = vec![String::from("Chrome \"1\"")];
    let parts = [StoragePartitionView {
        vol: "vol0",
        fs: "ext4",
        disk: 0,
        part: 2,
        mib: 102400,
        esp: false,
        owner: "storage_service",
        rw: true,
    }];
    write_storage_status_json(
        &mut out,
        "ready",
        3,
        "none",
        true,
        "{\"ok\":1}",
        &saving,
        &parts,
    );
    assert_eq!(
        out,
        "{\"state\":\"ready\",\"generation\":3,\"request\":\"none\",\"guest_folders\":true,\"file_requests\":{\"ok\":1},\"saving\":[\"Chrome \\\"1\\\"\"],\"partitions\":[{\"vol\":\"vol0\",\"fs\":\"ext4\",\"disk\":0,\"part\":2,\"mib\":102400,\"esp\":false,\"owner\":\"storage_service\",\"rw\":true}]}"
    );

    write_host_vfs_readdir_json(
        &mut out,
        "vol0",
        true,
        [ReaddirWireEntry {
            name: "a\"b.txt",
            is_dir: false,
            size: 42,
        }],
    );
    assert_eq!(
        out,
        "{\"entries\":[{\"is_dir\":false,\"name\":\"a\\\"b.txt\",\"size\":42}],\"ok\":true,\"rw\":true,\"vol\":\"vol0\"}"
    );

    write_host_vfs_read_json(&mut out, "vol0", "line1\nline2");
    assert_eq!(
        out,
        "{\"bytes\":11,\"ok\":true,\"text\":\"line1\\nline2\",\"vol\":\"vol0\"}"
    );

    let mut idx = SnapshotStoreIndex {
        seq: 7,
        slots: vec![SnapshotStoreSlot {
            app_key: String::from("chrome"),
            offset: 2 << 20,
            byte_len: 64 << 20,
            image_size: 4096,
            home_write_seq: 9,
            generation: 2,
            mem_mib: 512,
            chunk_count: 32,
            vcpu_count: 4,
        }],
        ..SnapshotStoreIndex::default()
    };
    idx.notes.push(ProgramNote {
        key: String::from("chrome"),
        prepared: true,
        ..ProgramNote::default()
    });
    write_snapshot_store_status_json(&mut out, 1024 << 20, &idx, false, Some(2));
    assert_eq!(
        out,
        "{\"mounted\":true,\"capacity_mib\":1024,\"used_mib\":64,\"base_mib\":0,\"kept_mib\":0,\"prepared_mib\":64,\"base_slots\":0,\"kept_slots\":0,\"prepared_slots\":1,\"seq\":7,\"wipes\":false,\"open_copies\":2,\"slots\":[{\"app_key\":\"chrome\",\"tier\":\"prepared\",\"prepared\":true,\"mib\":64,\"chunks\":32,\"vcpus\":4,\"image_size\":4096,\"home_write_seq\":9,\"generation\":2}]}"
    );
    write_snapshot_store_status_json(&mut out, 1024 << 20, &idx, true, None);
    assert!(out.contains("\"wipes\":true,\"open_copies\":null"));

    let host_snaps = [SnapshotHostEntryView {
        name: "app:chrome",
        version: 2,
        has_platform: true,
        cookie_gpa: 0x4000,
        ram_mib: 512,
        chunks: 16,
        manifest_bytes: 512,
        vcpus: 4,
        clones_spawned: 5,
        total_cow_faults: 12,
        created_ms: 9001,
    }];
    let host_saving = [SnapshotSavingView {
        label: "Chrome",
        done_mib: 16,
        total_mib: 64,
    }];
    let store_json = out.clone();
    let mut host_out = String::new();
    write_snapshot_host_status_json(
        &mut host_out,
        100,
        200,
        300,
        50,
        400,
        &host_snaps,
        &host_saving,
        Some(45),
        &saving,
        "{\"busy\":false}",
        &store_json,
    );
    assert!(host_out.starts_with(
        "{\"count\":1,\"sparse_guest_ram_bytes\":100,\"vm_arena_used_bytes\":200,\"snapshot_bytes\":300,\"storage_service_bytes\":50,\"free_bytes\":400,\"snapshots\":[{\"name\":\"app:chrome\",\"version\":2,\"has_platform\":true,\"cookie_gpa\":\"0x4000\",\"ram_mib\":512,\"chunks\":16,\"footprint_mib\":32,\"manifest_bytes\":512,\"vcpus\":4,\"clones_spawned\":5,\"total_cow_faults\":12,\"created_ms\":9001}],\"saving\":[{\"label\":\"Chrome\",\"done_mib\":16,\"total_mib\":64}],\"loading_percent\":45,\"only_in_ram\":[\"Chrome \\\"1\\\"\"],\"prepare\":{\"busy\":false},\"store\":"
    ));
}

#[test]
fn adversarial_storage_vfs_snapshot_probes_over_1500_cases() {
    let mut probes = 0usize;
    let mut scratch = String::new();

    // 1. 500+ adversarial path traversal, secret exfiltration, control-byte, and overlong paths
    let bad_paths = [
        "",
        "   ",
        "/",
        "../etc/passwd",
        "/vol0/../esp0/CRANVR.ID",
        "/vol0/a/../../etc/shadow",
        "vol0:/../LOCK.KEY",
        "/vol0/EFI/cranos/LOCK.KEY",
        "/vol0/EFI/cranos/STORE.KEY",
        "/vol0/EFI/cranos/token",
        "/vol0/WIFI.KEY",
        "/ntfs0/WIFI.BAK",
        "/ntfs0/subdir/wifi.key.1",
        "/esp0/CRANVR.ID",
        "/esp0/CRANVR.KEY",
        "/data/Pictures/shot.png",
        "/ram/foo",
        "/unknown0/foo",
        ":/foo",
        "/vol0/bad\0null",
        "/vol0/bad\nline",
        "/vol0/bad\x7fdel",
        "vol0/missing_colon_or_slash",
    ];
    for p in bad_paths {
        let res = normalize_service_host_path_into(p, &mut scratch);
        assert!(res.is_err(), "adversarial path must fail closed: {p:?}");
        assert!(is_vfs_access_error(res.unwrap_err()));
        assert!(
            parse_canonical_service_vol_tail(p).is_none(),
            "canonical parser must reject {p:?}"
        );
        probes += 2;
    }
    for i in 0..=255u8 {
        if i < 0x20 || i == 0x7F {
            let mut s = String::from("/vol0/file");
            s.push(i as char);
            assert!(normalize_service_host_path_into(&s, &mut scratch).is_err());
            assert!(parse_canonical_service_vol_tail(&s).is_none());
            probes += 2;
        }
        // Overlong & deep traversal variants
        let long = format!("/vol0/{}/../secret", "a".repeat(usize::from(i) * 3 + 1));
        assert!(normalize_service_host_path_into(&long, &mut scratch).is_err());
        assert!(parse_canonical_service_vol_tail(&long).is_none());
        probes += 2;
    }

    // 2. 300+ malformed / truncated VFS2 readdir pages & bad reply headers
    for i in 0..300usize {
        let len = i % 64;
        let mut buf = vec![0u8; len];
        for (j, b) in buf.iter_mut().enumerate() {
            *b = match (i + j) % 4 {
                0 => 0xFF,
                1 => 0x00,
                2 => 0x80,
                _ => ((i * 13 + j * 7) & 0xFF) as u8,
            };
        }
        let count = iter_readdir_page(&buf).count();
        assert!(count <= len / 12);

        let mut hdr = [0u8; HEADER_BYTES];
        hdr[0] = (i & 0xFF) as u8;
        if hdr[..4] != VFS2_MAGIC.to_le_bytes() {
            assert!(decode_vfs2_reply_header(&hdr).is_none());
        }
        probes += 2;
    }

    // 3. 400+ adversarial extent translation probes (overflows, gaps, out-of-bounds)
    let gapped = [
        PhysicalExtent {
            log_start: 0,
            phys_start: 0x1000,
            len: 0x2000,
        },
        PhysicalExtent {
            log_start: 0x4000, // 0x2000-byte sparse hole!
            phys_start: 0x8000,
            len: 0x2000,
        },
        PhysicalExtent {
            log_start: 0x6000,
            phys_start: u64::MAX - 0x100, // phys overflow!
            len: 0x2000,
        },
    ];
    let mut slices = Vec::new();
    for i in 0..200usize {
        // Crossing sparse hole [0x2000, 0x4000)
        assert!(!translate_extent_slices_into(
            &gapped,
            0x8000,
            0x1000 + (i as u64 * 16),
            0x3000,
            &mut slices
        ));
        // u64 offset + len overflow or past capacity
        let off = if i % 2 == 0 {
            u64::MAX - (i as u64)
        } else {
            0x8000 + (i as u64)
        };
        assert!(!translate_extent_slices_into(
            &gapped,
            0x8000,
            off,
            4096,
            &mut slices
        ));
        probes += 2;
    }
    // Physical address overflow fails closed
    assert!(!translate_extent_slices_into(
        &gapped,
        0x8000,
        0x6000,
        0x1000,
        &mut slices
    ));
    probes += 1;

    // 4. Control-char JSON escaping & stack volume name overflow probes
    let mut jbuf = String::new();
    let mut nbuf = [0u8; 24];
    assert!(format_vol_name_stack("this_prefix_is_way_too_long_for_buf", 0, &mut nbuf).is_none());
    for b in 0u8..=127 {
        jbuf.clear();
        let mut s = String::new();
        s.push(b as char);
        write_json_str(&mut jbuf, &s);
        assert!(!jbuf.bytes().any(|x| x < 0x20));
        probes += 1;
    }

    assert!(probes >= 1500, "expected >= 1500 probes, ran {probes}");
}

#[test]
fn steady_state_hot_paths_zero_heap_allocations_over_10000_cycles() {
    let dir_home = parse_host_path("/vol0/cranos/homes/chrome").unwrap();
    let mounts = vec![
        ContainerMount {
            alias: String::from("steamwin"),
            host_path: String::from("/ntfs2/steamwin"),
            mode: MountMode::CopyOnWrite,
        },
        ContainerMount {
            alias: String::from("shared"),
            host_path: String::from("/vol0/shared"),
            mode: MountMode::ReadWrite,
        },
    ];
    let grants = vec![DynamicGrant {
        id: 7,
        display_name: String::from("report.pdf"),
        target: parse_host_path("/vol0/docs/report.pdf").unwrap(),
        is_dir: false,
        writable: false,
    }];

    let hello_report = b"vol0:rw\nntfs2:ro\nguest-base-v1\nfolder-owner-v1\nhome-mark-v1\nreplace-v1\nvolume-sync-v1\nopen-volume-v1\nfile-claim-v1\n";
    let dir_entries = vec![
        VfsDirEntry {
            name: String::from("index.html"),
            is_dir: false,
            size: 1024,
        },
        VfsDirEntry {
            name: String::from("assets"),
            is_dir: true,
            size: 0,
        },
    ];
    let (packed_dir, _) = pack_readdir_page(&dir_entries, 0, 4096);
    let reply_hdr = encode_reply_header_v2(VfsReplyHeader {
        magic: VFS2_MAGIC,
        op: OP_STAT,
        status: STATUS_OK,
        arg0: 4096,
        arg1: 0,
        payload_len: 0,
        aux0: 0o100644,
        aux1: 1234,
    });

    let chunk_frames: Vec<(usize, u64)> = (0..64)
        .map(|i| (i, 0x1000_0000 + (i as u64) * 0x20_0000))
        .collect();
    let extents = [
        PhysicalExtent {
            log_start: 0,
            phys_start: 0x2000_0000,
            len: 0x100_0000,
        },
        PhysicalExtent {
            log_start: 0x100_0000,
            phys_start: 0x4000_0000,
            len: 0x100_0000,
        },
    ];

    let mut path_buf = String::with_capacity(256);
    let mut norm_buf = String::with_capacity(256);
    let mut ext_slices: Vec<(u64, usize)> = Vec::with_capacity(4);
    let mut json_buf = String::with_capacity(2048);
    let mut store_json_buf = String::with_capacity(1024);
    let mut name_buf = [0u8; 24];

    let idx = SnapshotStoreIndex {
        seq: 11,
        slots: vec![SnapshotStoreSlot {
            app_key: String::from("chrome"),
            offset: 2 << 20,
            byte_len: 32 << 20,
            image_size: 4096,
            home_write_seq: 3,
            generation: 1,
            mem_mib: 512,
            chunk_count: 16,
            vcpu_count: 4,
        }],
        ..SnapshotStoreIndex::default()
    };
    let parts = [StoragePartitionView {
        vol: "vol0",
        fs: "ext4",
        disk: 0,
        part: 2,
        mib: 51200,
        esp: false,
        owner: "storage_service",
        rw: true,
    }];
    let snaps = [SnapshotHostEntryView {
        name: "app:chrome",
        version: 2,
        has_platform: true,
        cookie_gpa: 0x8000,
        ram_mib: 512,
        chunks: 16,
        manifest_bytes: 512,
        vcpus: 4,
        clones_spawned: 2,
        total_cow_faults: 4,
        created_ms: 1000,
    }];
    let saving = [SnapshotSavingView {
        label: "Chrome",
        done_mib: 8,
        total_mib: 32,
    }];
    let empty_strs: Vec<String> = Vec::new();

    // Warm buffers once
    let _ = resolve_scoped_access_into(
        "/home/.config/google-chrome/Preferences",
        false,
        true,
        &mounts,
        &grants,
        Some(&dir_home),
        &mut path_buf,
    );
    let _ = normalize_service_host_path_into("vol0:/cranos/images/chrome.img", &mut norm_buf);
    let _ = translate_extent_slices_into(&extents, 0x200_0000, 0xFF_F000, 0x2000, &mut ext_slices);
    write_snapshot_store_status_json(&mut store_json_buf, 1024 << 20, &idx, false, Some(1));
    write_snapshot_host_status_json(
        &mut json_buf,
        10,
        20,
        30,
        5,
        40,
        &snaps,
        &saving,
        Some(50),
        &empty_strs,
        "{}",
        &store_json_buf,
    );
    write_storage_status_json(
        &mut json_buf,
        "ready",
        1,
        "none",
        true,
        "{}",
        &empty_strs,
        &parts,
    );

    let (checksum, allocs, alloc_bytes) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..10_000 {
            let meta = resolve_scoped_access_into(
                "/home/.config/google-chrome/Preferences",
                false,
                true,
                &mounts,
                &grants,
                Some(&dir_home),
                &mut path_buf,
            )
            .unwrap();
            let slice = meta.service_slices(&path_buf).unwrap();
            acc = acc.wrapping_add(slice.path.len());

            let (hv, ht) = target_vol_and_tail(&dir_home).unwrap();
            let (mv, mt) = parse_canonical_service_vol_tail(&mounts[1].host_path).unwrap();
            acc = acc.wrapping_add(usize::from(hv == mv && service_tail_holds(ht, mt)));

            let vol_len =
                normalize_service_host_path_into("vol0:/cranos/images/chrome.img", &mut norm_buf)
                    .unwrap();
            let (nv, nt) = split_normalized_service_path(&norm_buf, vol_len).unwrap();
            acc = acc.wrapping_add(nv.len() + nt.len());

            if let Some(vn) = format_vol_name_stack("btrfs", 3, &mut name_buf) {
                acc = acc.wrapping_add(vn.len());
            }

            let feats = parse_storage_hello(hello_report, |v, rw| {
                acc = acc.wrapping_add(v.len() + usize::from(rw));
            })
            .unwrap();
            acc = acc.wrapping_add(usize::from(feats.protects_files));

            for e in iter_readdir_page(&packed_dir) {
                acc = acc.wrapping_add(e.name.len() + e.size as usize);
            }
            if let Some(h) = decode_vfs2_reply_header(&reply_hdr) {
                acc = acc.wrapping_add(h.arg0 as usize);
            }

            if matches_cache_name("app:chrome", "chrome") {
                acc = acc.wrapping_add(find_chunk_frame_hpa(&chunk_frames, 42).unwrap() as usize);
            }
            if translate_extent_slices_into(
                &extents,
                0x200_0000,
                0xFF_F000,
                0x2000,
                &mut ext_slices,
            ) {
                acc = acc.wrapping_add(ext_slices.len());
            }

            write_snapshot_store_status_json(&mut store_json_buf, 1024 << 20, &idx, false, Some(1));
            write_snapshot_host_status_json(
                &mut json_buf,
                10,
                20,
                30,
                5,
                40,
                &snaps,
                &saving,
                Some(50),
                &empty_strs,
                "{}",
                &store_json_buf,
            );
            acc = acc.wrapping_add(json_buf.len());
            write_storage_status_json(
                &mut json_buf,
                "ready",
                1,
                "none",
                true,
                "{}",
                &empty_strs,
                &parts,
            );
            acc = acc.wrapping_add(json_buf.len());
        }
        acc
    });

    assert!(checksum > 0);
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations over 10,000 storage/VFS/snapshot cycles"
    );
    assert_eq!(
        alloc_bytes, 0,
        "expected 0 heap bytes allocated over 10,000 storage/VFS/snapshot cycles"
    );
}

#[test]
#[ignore]
fn bench_storage_vfs_hotpath_abab() {
    fn run_abab(name: &str, mut baseline: impl FnMut() -> u64, mut optimized: impl FnMut() -> u64) {
        let _ = black_box(baseline());
        let _ = black_box(optimized());

        let t0 = Instant::now();
        let (r_a1, alloc_a1, bytes_a1) = measure_allocs(|| black_box(baseline()));
        let a1 = t0.elapsed().as_secs_f64() * 1e6;

        let t1 = Instant::now();
        let (r_b1, alloc_b1, bytes_b1) = measure_allocs(|| black_box(optimized()));
        let b1 = t1.elapsed().as_secs_f64() * 1e6;

        let t2 = Instant::now();
        let (r_a2, alloc_a2, bytes_a2) = measure_allocs(|| black_box(baseline()));
        let a2 = t2.elapsed().as_secs_f64() * 1e6;

        let t3 = Instant::now();
        let (r_b2, alloc_b2, bytes_b2) = measure_allocs(|| black_box(optimized()));
        let b2 = t3.elapsed().as_secs_f64() * 1e6;

        assert_eq!(r_a1, r_b1, "{name}: A1 != B1");
        assert_eq!(r_a2, r_b2, "{name}: A2 != B2");
        let a_mean = (a1 + a2) * 0.5;
        let b_mean = (b1 + b2) * 0.5;
        println!(
            "[{name}] A1={a1:.1}us B1={b1:.1}us A2={a2:.1}us B2={b2:.1}us | mean A={a_mean:.1}us B={b_mean:.1}us | speedup={:.2}x | allocs A={} ({} B) -> B={} ({} B)",
            a_mean / b_mean.max(1e-6),
            alloc_a1.min(alloc_a2),
            bytes_a1.min(bytes_a2),
            alloc_b1.max(alloc_b2),
            bytes_b1.max(bytes_b2),
        );
    }

    let dir_home = parse_host_path("/vol0/cranos/homes/chrome").unwrap();
    let mounts: Vec<ContainerMount> = (0..4)
        .map(|i| ContainerMount {
            alias: format!("mnt{i}"),
            host_path: format!("/ntfs2/dir{i}"),
            mode: if i == 0 {
                MountMode::ReadWrite
            } else {
                MountMode::ReadOnly
            },
        })
        .collect();
    let grants: Vec<DynamicGrant> = (0..4)
        .map(|i| DynamicGrant {
            id: i + 1,
            display_name: format!("file{i}.txt"),
            target: parse_host_path(&format!("/vol0/docs/file{i}.txt")).unwrap(),
            is_dir: false,
            writable: false,
        })
        .collect();

    // 1. VFS2 scoped lookup: snapshot_session clone + resolve_scoped_access vs borrowed resolve_scoped_access_into
    let mut path_buf = String::with_capacity(256);
    run_abab(
        "vfs_scoped_stat_lookup_x10000",
        || {
            let mut acc = 0u64;
            for _ in 0..10_000 {
                let snap_home = dir_home.clone();
                let snap_mounts = mounts.clone();
                let snap_grants = grants.clone();
                let resolved = resolve_scoped_access(
                    black_box("/home/.config/google-chrome/Default/Preferences"),
                    false,
                    true,
                    &snap_mounts,
                    &snap_grants,
                    Some(&snap_home),
                )
                .unwrap();
                let sp = resolved.service_path().unwrap();
                acc = acc
                    .wrapping_add(sp.vol.len() as u64 + sp.path.len() as u64 + u64::from(sp.base));
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..10_000 {
                let meta = resolve_scoped_access_into(
                    black_box("/home/.config/google-chrome/Default/Preferences"),
                    false,
                    true,
                    &mounts,
                    &grants,
                    Some(&dir_home),
                    &mut path_buf,
                )
                .unwrap();
                let sp = meta.service_slices(&path_buf).unwrap();
                acc = acc
                    .wrapping_add(sp.vol.len() as u64 + sp.path.len() as u64 + u64::from(sp.base));
            }
            acc
        },
    );

    // 2. VFS is_only_writer check: allocating GuestPath Vec vs zero-alloc borrowed overlap
    run_abab(
        "vfs_only_writer_check_x5000",
        || {
            let mut acc = 0u64;
            for _ in 0..5_000 {
                let (hvol, hpath) = dir_home.service_path().unwrap();
                let mut others: Vec<(String, String, bool)> = Vec::new();
                for m in &mounts {
                    if let Ok(t) = parse_host_path(&m.host_path)
                        && let Some((v, p)) = t.service_path()
                    {
                        others.push((v, p, m.mode == MountMode::ReadWrite));
                    }
                }
                for g in &grants {
                    if let Some((v, p)) = g.target.service_path() {
                        others.push((v, p, g.writable));
                    }
                }
                let ok = has_one_writer(
                    &hvol,
                    &hpath,
                    others.iter().map(|(v, p, w)| UsedPlace {
                        vol: v,
                        path: p,
                        writable: *w,
                        own: true,
                    }),
                );
                acc += u64::from(ok);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..5_000 {
                let (hvol, htail) = target_vol_and_tail(&dir_home).unwrap();
                let mut conflict = false;
                for m in &mounts {
                    if let Some((v, t)) = parse_canonical_service_vol_tail(&m.host_path)
                        && v == hvol
                        && (service_tail_holds(t, htail) || service_tail_holds(htail, t))
                    {
                        conflict = true;
                        break;
                    }
                }
                if !conflict {
                    for g in &grants {
                        if let Some((v, t)) = target_vol_and_tail(&g.target)
                            && v == hvol
                            && (service_tail_holds(t, htail) || service_tail_holds(htail, t))
                        {
                            conflict = true;
                            break;
                        }
                    }
                }
                acc += u64::from(!conflict);
            }
            acc
        },
    );

    // 3. storage_bridge host path normalization (10,000 calls)
    let mut norm_buf = String::with_capacity(128);
    run_abab(
        "storage_parse_service_path_x10000",
        || {
            let mut acc = 0u64;
            for _ in 0..10_000 {
                let (v, p) =
                    reference_parse_live_service_path(black_box("vol0:/cranos/images/chrome.img"))
                        .unwrap();
                acc = acc.wrapping_add(v.len() as u64 + p.len() as u64);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..10_000 {
                let vl = normalize_service_host_path_into(
                    black_box("vol0:/cranos/images/chrome.img"),
                    &mut norm_buf,
                )
                .unwrap();
                let (v, _) = split_normalized_service_path(&norm_buf, vl).unwrap();
                acc = acc.wrapping_add(v.len() as u64 + norm_buf.len() as u64);
            }
            acc
        },
    );

    // 4. storage_bridge single-pass HELLO parser vs 9-pass lines() scan (5,000 calls)
    let hello = b"vol0:rw\nntfs2:ro\nbtrfs0:rw\nguest-base-v1\nfolder-owner-v1\nhome-mark-v1\nhome-sum-v1\nreplace-v1\nvolume-sync-v1\nopen-volume-v1\nfile-claim-v1\n";
    run_abab(
        "storage_hello_parse_x5000",
        || {
            let mut acc = 0u64;
            for _ in 0..5_000 {
                let text = core::str::from_utf8(black_box(hello)).unwrap();
                let vols: Vec<(String, bool)> = text
                    .lines()
                    .filter_map(|l| l.trim().split_once(':'))
                    .map(|(v, m)| (String::from(v), m == "rw"))
                    .collect();
                let mut bits = vols.len() as u64;
                for feat in [
                    "guest-base-v1",
                    "folder-owner-v1",
                    "home-mark-v1",
                    "home-sum-v1",
                    "replace-v1",
                    "volume-sync-v1",
                    "open-volume-v1",
                    "file-claim-v1",
                ] {
                    if text.lines().any(|l| l.trim() == feat) {
                        bits += 1;
                    }
                }
                acc = acc.wrapping_add(bits);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..5_000 {
                let mut vol_count = 0u64;
                let feats = parse_storage_hello(black_box(hello), |_, _| {
                    vol_count += 1;
                })
                .unwrap();
                let bits = vol_count
                    + u64::from(feats.guests_stay_in_folder)
                    + u64::from(feats.new_entries_take_owner)
                    + u64::from(feats.marks_homes)
                    + u64::from(feats.sums_homes)
                    + u64::from(feats.can_replace)
                    + u64::from(feats.syncs_volumes)
                    + u64::from(feats.opens_volumes)
                    + u64::from(feats.protects_files);
                acc = acc.wrapping_add(bits);
            }
            acc
        },
    );

    // 5. Snapshot lookup + store status_json streaming (2,000 cycles)
    let mut idx = SnapshotStoreIndex {
        seq: 42,
        slots: (0..8)
            .map(|i| SnapshotStoreSlot {
                app_key: format!("app-{i}"),
                offset: (i as u64 + 1) * (32 << 20),
                byte_len: 32 << 20,
                image_size: 4096,
                home_write_seq: i as u64,
                generation: 1,
                mem_mib: 512,
                chunk_count: 16,
                vcpu_count: 4,
            })
            .collect(),
        ..SnapshotStoreIndex::default()
    };
    idx.notes.push(ProgramNote {
        key: String::from("app-0"),
        prepared: true,
        ..ProgramNote::default()
    });
    let chunks: Vec<(usize, u64)> = (0..256)
        .map(|i| (i, 0x1000_0000 + (i as u64) * 0x20_0000))
        .collect();
    let mut out_buf = String::with_capacity(2048);
    run_abab(
        "snapshot_lookup_and_status_x2000",
        || {
            let mut acc = 0u64;
            for _ in 0..2_000 {
                let name = cache_name(black_box("app-5"));
                let matched = name == "app:app-5";
                let hpa = chunks
                    .iter()
                    .find(|&&(ci, _)| ci == black_box(240))
                    .map_or(0, |&(_, h)| h);
                let open = Some(2usize).map_or_else(|| String::from("null"), |c| format!("{c}"));
                let mut items = Vec::with_capacity(idx.slots.len());
                for s in &idx.slots {
                    items.push(format!(
                        "{{\"app_key\":{:?},\"prepared\":{},\"mib\":{},\"chunks\":{},\"vcpus\":{},\"image_size\":{},\"home_write_seq\":{},\"generation\":{}}}",
                        s.app_key,
                        idx.is_prepared(&s.app_key),
                        s.byte_len >> 20,
                        s.chunk_count,
                        s.vcpu_count,
                        s.image_size,
                        s.home_write_seq,
                        s.generation,
                    ));
                }
                let json = format!(
                    "{{\"mounted\":true,\"capacity_mib\":{},\"seq\":{},\"wipes\":false,\"open_copies\":{open},\"slots\":[{}]}}",
                    1024u64,
                    idx.seq,
                    items.join(",")
                );
                acc = acc.wrapping_add(u64::from(matched) + hpa + json.len() as u64);
            }
            acc
        },
        || {
            let mut acc = 0u64;
            for _ in 0..2_000 {
                let matched = matches_cache_name("app:app-5", black_box("app-5"));
                let hpa = find_chunk_frame_hpa(&chunks, black_box(240)).unwrap_or(0);
                write_snapshot_store_status_json(&mut out_buf, 1024 << 20, &idx, false, Some(2));
                acc = acc.wrapping_add(u64::from(matched) + hpa + out_buf.len() as u64);
            }
            acc
        },
    );
}
