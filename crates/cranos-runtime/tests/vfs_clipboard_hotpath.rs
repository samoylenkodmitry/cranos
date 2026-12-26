use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::clipboard::{
    ClipboardEntry, ClipboardHistory, ClipboardPolicy, ContainerClipboardGate, MAX_ENTRY_BYTES,
    MAX_HISTORY_ENTRIES, MAX_OFFERINGS, MimeOffering, MimeOfferingRef, decode_bundle,
    decode_bundle_into, decode_bundle_refs, encode_bundle, encode_bundle_into,
    encode_bundle_refs_into,
};
use cranos_runtime::vfs_bridge::{
    ContainerMount, DynamicGrant, HEADER_BYTES, HostLocalKind, HostVfsTarget,
    MAX_VFS_BULK_PAYLOAD_BYTES, MAX_VFS_PATH_BYTES, MountMode, OP_CHMOD, OP_CREATE, OP_FALLOCATE,
    OP_FSYNC, OP_MKDIR, OP_READ, OP_READDIR, OP_READLINK, OP_RENAME, OP_RMDIR, OP_STAT, OP_STATFS,
    OP_SYMLINK, OP_TRUNCATE, OP_UNLINK, OP_UTIMENS, OP_WRITE, STAT_CAN_SAVE, STATUS_EINVAL,
    ScopedAccessMeta, ScopedTargetMeta, ScopedVfsTarget, ServicePath, ServiceSlice, VFS_MAGIC,
    VFS2_MAGIC, Vfs2Request, Vfs2RequestRef, VfsDirEntry, decode_request_v2, decode_request_v2_ref,
    join_host_subpath, pack_readdir_page, pack_readdir_page_into, parse_host_path,
    resolve_scoped_access, resolve_scoped_access_into, resolve_scoped_rename,
    resolve_scoped_rename_into, unpack_readdir_page,
};
use cranos_runtime::wifi::storage::{
    WIFI_STORE_FILE_NAME, backup_file_name, is_restricted_secret_path,
    is_restricted_secret_write_path, wifi_backup_file_name,
};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn record_alloc(sz: usize) {
    let _ = TRACK_ALLOCS.try_with(|a| {
        if a.get() {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + sz));
        }
    });
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|a| a.set(true));
    let out = f();
    TRACK_ALLOCS.with(|a| a.set(false));
    let count = ALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, count, bytes)
}

fn build_vfs_packet(
    magic: u32,
    op: u16,
    arg0: u64,
    arg1: u32,
    aux0: u32,
    aux1: u32,
    payload: &[u8],
) -> Vec<u8> {
    let mut buf = vec![0u8; HEADER_BYTES + payload.len()];
    buf[0..4].copy_from_slice(&magic.to_le_bytes());
    buf[4..6].copy_from_slice(&op.to_le_bytes());
    buf[8..16].copy_from_slice(&arg0.to_le_bytes());
    buf[16..20].copy_from_slice(&arg1.to_le_bytes());
    buf[20..24].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    buf[24..28].copy_from_slice(&aux0.to_le_bytes());
    buf[28..32].copy_from_slice(&aux1.to_le_bytes());
    buf[HEADER_BYTES..].copy_from_slice(payload);
    buf
}

fn build_write_packet(path: &str, offset: u64, flags: u32, unsaved: u32, data: &[u8]) -> Vec<u8> {
    let mut payload = Vec::with_capacity(path.len() + data.len());
    payload.extend_from_slice(path.as_bytes());
    payload.extend_from_slice(data);
    build_vfs_packet(
        VFS2_MAGIC,
        OP_WRITE,
        offset,
        flags,
        path.len() as u32,
        unsaved,
        &payload,
    )
}

fn build_two_path_packet(op: u16, flags: u32, first: &str, second: &str) -> Vec<u8> {
    let mut payload = Vec::with_capacity(first.len() + second.len());
    payload.extend_from_slice(first.as_bytes());
    payload.extend_from_slice(second.as_bytes());
    build_vfs_packet(VFS2_MAGIC, op, 0, flags, first.len() as u32, 0, &payload)
}

fn build_fallocate_packet(path: &str, offset: u64, len: u64, mode: u32, unsaved: u32) -> Vec<u8> {
    let mut payload = Vec::with_capacity(path.len() + 8);
    payload.extend_from_slice(path.as_bytes());
    payload.extend_from_slice(&len.to_le_bytes());
    build_vfs_packet(
        VFS2_MAGIC,
        OP_FALLOCATE,
        offset,
        mode,
        path.len() as u32,
        unsaved,
        &payload,
    )
}

#[test]
fn vfs2_ref_decoder_matches_owned_decoder_across_all_opcodes_and_errors() {
    let cases = vec![
        build_vfs_packet(VFS_MAGIC, OP_STAT, STAT_CAN_SAVE, 0, 0, 9, b"/home/a.txt"),
        build_vfs_packet(VFS_MAGIC, OP_READDIR, 17, 0, 0, 0, b"/mounts/docs"),
        build_vfs_packet(
            VFS_MAGIC,
            OP_READ,
            4096,
            1_048_576,
            0,
            55,
            b"/grants/1/big.bin",
        ),
        build_vfs_packet(VFS2_MAGIC, OP_STAT, 0, 0, 0, 0, b"/home"),
        build_vfs_packet(VFS2_MAGIC, OP_STAT, STAT_CAN_SAVE, 0, 0, 0, b"/home/doc.md"),
        build_vfs_packet(VFS2_MAGIC, OP_READDIR, 42, 0, 0, 0, b"/mounts/steamwin"),
        build_vfs_packet(VFS2_MAGIC, OP_READ, 8192, 65536, 0, 88, b"/home/state.db"),
        build_write_packet("/home/state.db", 1024, 0o100, 91, b""),
        build_write_packet("/home/state.db", 2048, 7, 92, &[0xAB; 4096]),
        build_vfs_packet(VFS2_MAGIC, OP_CREATE, 0, 0o644, 0o202, 0, b"/home/new.txt"),
        build_vfs_packet(VFS2_MAGIC, OP_MKDIR, 0, 0o755, 0, 0, b"/home/sub"),
        build_vfs_packet(VFS2_MAGIC, OP_UNLINK, 0, 0, 0, 0, b"/home/old.txt"),
        build_vfs_packet(VFS2_MAGIC, OP_RMDIR, 0, 0, 0, 0, b"/home/sub"),
        build_two_path_packet(OP_RENAME, 1, "/home/old.txt", "/home/new.txt"),
        build_vfs_packet(VFS2_MAGIC, OP_TRUNCATE, 4096, 0, 0, 14, b"/home/log"),
        build_vfs_packet(VFS2_MAGIC, OP_CHMOD, 0, 0o600, 0, 0, b"/home/secret"),
        build_two_path_packet(OP_SYMLINK, 0, "/home/link", "../target"),
        build_vfs_packet(VFS2_MAGIC, OP_READLINK, 0, 0, 0, 0, b"/home/link"),
        build_vfs_packet(VFS2_MAGIC, OP_STATFS, 0, 0, 0, 0, b"/home"),
        build_vfs_packet(VFS2_MAGIC, OP_FSYNC, 0, 0, 33, 44, b"/home/state.db"),
        build_vfs_packet(
            VFS2_MAGIC,
            OP_UTIMENS,
            1_766_700_000,
            123_456_789,
            0,
            0,
            b"/home/state.db",
        ),
        build_fallocate_packet("/home/big.pak", 512, 1_048_576, 3, 21),
    ];

    for pkt in &cases {
        for cap in [4096usize, MAX_VFS_BULK_PAYLOAD_BYTES] {
            let owned = decode_request_v2(pkt, cap);
            let borrowed = decode_request_v2_ref(pkt, cap);
            match (&owned, &borrowed) {
                (Ok((om, oreq)), Ok((bm, breq))) => {
                    assert_eq!(om, bm);
                    assert_eq!(oreq.opcode(), breq.opcode());
                    assert_eq!(oreq.is_mutating(), breq.is_mutating());
                    assert_eq!(oreq.unsaved(), breq.unsaved());
                    assert_eq!(oreq, &breq.to_owned());
                }
                _ => assert_eq!(owned.err(), borrowed.err()),
            }
        }
    }

    // Malformed / boundary / injection packets must return identical error codes.
    let mut overlong_path = vec![b'a'; MAX_VFS_PATH_BYTES + 1];
    overlong_path[0] = b'/';
    let mut bad_utf8_rename = b"/home/ok".to_vec();
    bad_utf8_rename.extend_from_slice(&[0xFF, 0xFE]);

    let invalid_cases = vec![
        vec![],
        vec![0u8; HEADER_BYTES - 1],
        build_vfs_packet(0xDEADBEEF, OP_STAT, 0, 0, 0, 0, b"/home"),
        build_vfs_packet(VFS_MAGIC, OP_WRITE, 0, 0, 0, 0, b"/home"),
        build_vfs_packet(VFS2_MAGIC, 999, 0, 0, 0, 0, b"/home"),
        build_vfs_packet(VFS2_MAGIC, OP_STAT, 0, 0, 0, 0, b""),
        build_vfs_packet(VFS_MAGIC, OP_STAT, 0, 0, 0, 0, b""),
        build_vfs_packet(VFS2_MAGIC, OP_STAT, 0, 0, 0, 0, &overlong_path),
        build_vfs_packet(VFS_MAGIC, OP_STAT, 0, 0, 0, 0, &overlong_path),
        build_vfs_packet(VFS2_MAGIC, OP_STAT, 0, 0, 0, 0, &[0xFF, 0x80]),
        build_vfs_packet(VFS2_MAGIC, OP_WRITE, 0, 0, 0, 0, b"/home/x"),
        build_vfs_packet(VFS2_MAGIC, OP_WRITE, 0, 0, 99, 0, b"/home/x"),
        build_vfs_packet(VFS2_MAGIC, OP_WRITE, 0, 0, 513, 0, &vec![b'x'; 520]),
        build_vfs_packet(VFS2_MAGIC, OP_RENAME, 0, 0, 0, 0, b"/home/a/home/b"),
        build_vfs_packet(VFS2_MAGIC, OP_RENAME, 0, 0, 8, 0, b"/home/aa"),
        build_vfs_packet(VFS2_MAGIC, OP_RENAME, 0, 0, 8, 0, &bad_utf8_rename),
        build_two_path_packet(OP_SYMLINK, 0, "/home/link", "bad\0target"),
        build_vfs_packet(VFS2_MAGIC, OP_FALLOCATE, 0, 0, 7, 0, b"/home/a1234567"),
        build_vfs_packet(VFS2_MAGIC, OP_FALLOCATE, 0, 0, 7, 0, b"/home/a12345678"),
    ];

    for pkt in &invalid_cases {
        for cap in [0usize, 8, MAX_VFS_BULK_PAYLOAD_BYTES] {
            let owned = decode_request_v2(pkt, cap);
            let borrowed = decode_request_v2_ref(pkt, cap);
            assert_eq!(owned.is_ok(), borrowed.is_ok(), "cap={cap}");
            if let (Err(e1), Err(e2)) = (owned, borrowed) {
                assert_eq!(e1, e2, "cap={cap}");
            }
        }
    }

    // Payload length mismatch in header (header lies past buffer end or overflow).
    let mut trunc = build_vfs_packet(VFS2_MAGIC, OP_READ, 0, 0, 0, 0, b"/home/a");
    trunc[20..24].copy_from_slice(&500u32.to_le_bytes());
    assert_eq!(
        decode_request_v2_ref(&trunc, MAX_VFS_BULK_PAYLOAD_BYTES).err(),
        Some(STATUS_EINVAL)
    );
}

#[test]
fn scoped_resolver_zero_alloc_parity_across_500_plus_paths_and_all_fs_types() {
    assert_eq!(
        wifi_backup_file_name(),
        backup_file_name(WIFI_STORE_FILE_NAME)
    );

    let dir_home = parse_host_path("vol0:/cranos/homes/chrome").unwrap();
    let mounts = vec![
        ContainerMount {
            alias: String::from("steamwin"),
            host_path: String::from("/ntfs2/steamwin"),
            mode: MountMode::ReadWrite,
        },
        ContainerMount {
            alias: String::from("disk"),
            host_path: String::from("vol0:/"),
            mode: MountMode::ReadWrite,
        },
        ContainerMount {
            alias: String::from("docs"),
            host_path: String::from("vol0:/home/docs"),
            mode: MountMode::ReadOnly,
        },
        ContainerMount {
            alias: String::from("boot_vfat"),
            host_path: String::from("/vfat1/EFI"),
            mode: MountMode::ReadWrite,
        },
        ContainerMount {
            alias: String::from("boot_esp"),
            host_path: String::from("/esp/EFI"),
            mode: MountMode::ReadOnly,
        },
        ContainerMount {
            alias: String::from("data_sub"),
            host_path: String::from("/data/EFI"),
            mode: MountMode::ReadWrite,
        },
        ContainerMount {
            alias: String::from("stick"),
            host_path: String::from("/usb3"),
            mode: MountMode::ReadOnly,
        },
    ];
    let grants = vec![
        DynamicGrant {
            id: 1,
            display_name: String::from("clip.mp4"),
            target: parse_host_path("/ntfs2/Videos/clip.mp4").unwrap(),
            is_dir: false,
            writable: false,
        },
        DynamicGrant {
            id: 2,
            display_name: String::from("Album"),
            target: parse_host_path("/btrfs0/Photos/Album").unwrap(),
            is_dir: true,
            writable: true,
        },
        DynamicGrant {
            id: 3,
            display_name: String::from("Scratch"),
            target: parse_host_path("/ram/scratch").unwrap(),
            is_dir: true,
            writable: true,
        },
    ];

    let mut deep = String::from("/home");
    for i in 0..45 {
        deep.push_str("/d");
        deep.push((b'0' + (i % 10) as u8) as char);
    }

    let mut overlong = String::from("/home/");
    overlong.push_str(&"x".repeat(MAX_VFS_PATH_BYTES));

    let esp_boundary_506 = format!("/esp/{}", "a".repeat(506));
    let esp_boundary_507 = format!("/esp/{}", "a".repeat(507));

    let static_probes = [
        "/",
        "/.",
        "///.///",
        "/home",
        "/home/",
        "/home/a/./b//c",
        "/home/Profile/Cookies",
        "/home/foo2",
        "/grants",
        "/grants/1",
        "/grants/1/clip.mp4",
        "/grants/1/clip.mp4/child",
        "/grants/1/other",
        "/grants/2/Album",
        "/grants/2/Album/sub/img.png",
        "/grants/3/Scratch/note.txt",
        "/grants/999/missing",
        "/grants/not_a_num/a",
        "/mounts",
        "/mounts/steamwin",
        "/mounts/steamwin/steamapps/app.acf",
        "/mounts/steamwin/../Windows",
        "/mounts/steamwin_extra/a",
        "/mounts/disk",
        "/mounts/disk/x/y",
        "/mounts/docs/notes.txt",
        "/mounts/unknown/a",
        "/mounts/boot_vfat/cranos/NET.CFG",
        "/mounts/boot_vfat/cranos/token",
        "/mounts/boot_vfat/cranos/TOKEN.BAK",
        "/mounts/boot_vfat/cranos/token.",
        "/mounts/boot_esp/cranos/NET.CFG",
        "/mounts/boot_esp/cranos/token",
        "/mounts/boot_esp/cranos/WIFI.KEY",
        "/mounts/data_sub/cranos/token",
        "/mounts/data_sub/cranos/NET.CFG",
        "/mounts/stick",
        "/mounts/stick/Photos/1.jpg",
        "/vol0",
        "/vol0/etc/passwd",
        "/vol0/../esp0/WIFI.KEY",
        "/ntfs2/Windows",
        "/btrfs0/subvol/file.dat",
        "/xfs1/games/save.bin",
        "/vfat1/EFI/cranos/token",
        "/f2fs0/work/cache.bin",
        "/esp0",
        "/esp0/EFI/cranos/LINUX.CFG",
        "/esp0/EFI/cranos/WIFI.BAK",
        "/esp0/EFI/cranos/token",
        "/esp0/EFI/cranos/TOKEN ",
        "/esp0/EFI/cranos/OPENED.KEY",
        "/esp0/EFI/cranos/LOCK.KEY",
        "/esp0/EFI/cranos/LOCKTRY.DAT",
        "/esp0/EFI/cranos/STORE.KEY",
        "/data",
        "/data/EFI/cranos/token",
        "/data/models/weights.gguf",
        "/exfat0/DCIM/IMG_001.JPG",
        "/iso0/boot/vmlinuz",
        "/usb3/folder/a.txt",
        "/usbstick/a",
        "/ram",
        "/ram/hello.rs",
        "/unknown/foo",
        "",
        "relative/path",
        "/home/bad\\slash",
        "/home/nul\0byte",
    ];

    let mut all_probes: Vec<String> = static_probes.iter().map(|s| (*s).to_string()).collect();
    all_probes.push(deep);
    all_probes.push(overlong);
    all_probes.push(esp_boundary_506.clone());
    all_probes.push(esp_boundary_507.clone());

    // Add 500+ combinatorial adversarial probes (secret files, traversals, backslashes, prefix traps).
    let secret_names = [
        "WIFI.KEY",
        "wifi.key",
        "WIFI.BAK",
        "wifi.key.bak",
        "WIFI.DAT",
        "wifi.dat.1",
        "token",
        "TOKEN",
        "token.",
        "token. ",
        "TOKEN.BAK",
        "LOCK.KEY",
        "lock.bak",
        "LOCKTRY.DAT",
        "STORE.KEY",
        "OPENED.KEY",
        "opened.bak",
    ];
    let prefixes = [
        "/esp0",
        "/esp0/EFI/cranos",
        "/data/EFI/cranos",
        "/vfat1/EFI/cranos",
        "/mounts/boot_esp/cranos",
        "/mounts/boot_vfat/cranos",
        "/mounts/data_sub/cranos",
        "/home",
        "/mounts/docs",
        "/mounts/steamwin",
        "/grants/2/Album",
    ];
    for p in prefixes {
        for s in secret_names {
            all_probes.push(format!("{p}/{s}"));
            all_probes.push(format!("{p}/sub/../{s}"));
            all_probes.push(format!("{p}/{s}/"));
        }
    }
    for i in 0..160 {
        all_probes.push(format!("/mounts/steamwin/dir_{i}/file_{}.bin", i % 17));
        all_probes.push(format!("/home/d{}/../escape_{i}", i % 7));
        all_probes.push(format!("/home/d{}/b\\c_{i}", i % 7));
    }
    assert!(all_probes.len() > 500);

    let mut buf = String::with_capacity(MAX_VFS_PATH_BYTES + 64);

    for full_ro in [false, true] {
        for allow_grants in [false, true] {
            for probe in &all_probes {
                let expected = resolve_scoped_access(
                    probe,
                    full_ro,
                    allow_grants,
                    &mounts,
                    &grants,
                    Some(&dir_home),
                );
                let actual = resolve_scoped_access_into(
                    probe,
                    full_ro,
                    allow_grants,
                    &mounts,
                    &grants,
                    Some(&dir_home),
                    &mut buf,
                );
                assert_access_matches(&expected, actual, &buf, probe, full_ro, allow_grants);
            }
        }
    }

    // Parse boundary checks on /esp/506 vs /esp/507 (normalized /esp0/ exceeds 512 at 507).
    assert!(parse_host_path(&esp_boundary_506).is_ok());
    assert_eq!(parse_host_path(&esp_boundary_507), Err(STATUS_EINVAL));

    // Rename parity across RW, grant root (below == 0 -> EACCES), RO (EROFS), cross-volume (EXDEV), and local Ram (EROFS).
    let rename_pairs = [
        ("/home/a", "/home/b"),
        ("/home/a", "/mounts/disk/b"),
        ("/home", "/home/b"),
        ("/home/a", "/home"),
        ("/mounts/docs/a", "/home/b"),
        ("/home/a", "/mounts/docs/b"),
        ("/home/a", "/mounts/steamwin/b"),
        ("/grants/2/Album/a.jpg", "/grants/2/Album/b.jpg"),
        ("/grants/3/Scratch/a", "/grants/3/Scratch/b"),
    ];
    let mut old_buf = String::with_capacity(256);
    let mut new_buf = String::with_capacity(256);
    for (old_p, new_p) in rename_pairs {
        let exp =
            resolve_scoped_rename(old_p, new_p, true, true, &mounts, &grants, Some(&dir_home));
        let act = resolve_scoped_rename_into(
            old_p,
            new_p,
            true,
            true,
            &mounts,
            &grants,
            Some(&dir_home),
            &mut old_buf,
            &mut new_buf,
        );
        match (exp, act) {
            (Ok((eo, en)), Ok((s1, s2))) => {
                assert_eq!(
                    eo,
                    ServicePath {
                        vol: s1.vol.into(),
                        path: s1.path.into(),
                        base: s1.base,
                    }
                );
                assert_eq!(
                    en,
                    ServicePath {
                        vol: s2.vol.into(),
                        path: s2.path.into(),
                        base: s2.base,
                    }
                );
            }
            (Err(e1), Err(e2)) => assert_eq!(e1, e2, "rename {old_p} -> {new_p}"),
            other => panic!("rename mismatch for {old_p} -> {new_p}: {other:?}"),
        }
    }

    // Cover unusual manual HostVfsTarget forms in join_host_subpath vs resolve_scoped_access_into.
    let manual_base = HostVfsTarget::Ext4 {
        path: String::from("vol0:sub/dir"),
        is_root: false,
    };
    assert_eq!(
        join_host_subpath(&manual_base, &["x"])
            .unwrap()
            .service_path(),
        Some((String::from("vol0"), String::from("/sub/dir/x")))
    );
    let mut mbuf = String::with_capacity(128);
    let meta = resolve_scoped_access_into(
        "/home/x",
        false,
        false,
        &[],
        &[],
        Some(&manual_base),
        &mut mbuf,
    )
    .unwrap();
    let legacy =
        resolve_scoped_access("/home/x", false, false, &[], &[], Some(&manual_base)).unwrap();
    assert_access_matches(
        &Ok(legacy),
        Ok(meta),
        &mbuf,
        "/home/x(manual)",
        false,
        false,
    );
}

fn assert_access_matches(
    expected: &Result<cranos_runtime::vfs_bridge::ScopedAccess, i16>,
    actual: Result<ScopedAccessMeta, i16>,
    buf: &str,
    probe: &str,
    full_ro: bool,
    allow_grants: bool,
) {
    match (expected, actual) {
        (Err(e1), Err(e2)) => assert_eq!(
            e1, &e2,
            "probe={probe} full_ro={full_ro} grants={allow_grants}"
        ),
        (Ok(exp), Ok(act)) => {
            assert_eq!(exp.writable, act.writable, "probe={probe}");
            assert_eq!(exp.below, act.below, "probe={probe}");
            match (&exp.target, act.target) {
                (ScopedVfsTarget::ScopedRoot, ScopedTargetMeta::ScopedRoot)
                | (ScopedVfsTarget::GrantsRoot, ScopedTargetMeta::GrantsRoot)
                | (ScopedVfsTarget::MountsRoot, ScopedTargetMeta::MountsRoot) => {}
                (ScopedVfsTarget::GrantIdDir { id: a }, ScopedTargetMeta::GrantIdDir { id: b }) => {
                    assert_eq!(a, &b, "probe={probe}");
                }
                (ScopedVfsTarget::Host(host), target_meta) => {
                    if let Some(exp_sp) = exp.service_path() {
                        let ServiceSlice { vol, path, base } = act
                            .service_slices(buf)
                            .expect("expected HostService slices");
                        assert_eq!(
                            exp_sp,
                            ServicePath {
                                vol: String::from(vol),
                                path: String::from(path),
                                base,
                            },
                            "probe={probe}"
                        );
                        assert_eq!(
                            exp.writable_path().err(),
                            act.writable_slices(buf).err(),
                            "probe={probe}"
                        );
                        assert_eq!(
                            exp.entry_path().err(),
                            act.entry_slices(buf).err(),
                            "probe={probe}"
                        );
                        if matches!(target_meta, ScopedTargetMeta::HostService { is_root, .. } if is_root)
                        {
                            assert!(matches!(
                                host,
                                HostVfsTarget::Ext4 { is_root: true, .. }
                                    | HostVfsTarget::Ntfs { is_root: true, .. }
                                    | HostVfsTarget::Btrfs { is_root: true, .. }
                                    | HostVfsTarget::Xfs { is_root: true, .. }
                                    | HostVfsTarget::Vfat { is_root: true, .. }
                                    | HostVfsTarget::F2fs { is_root: true, .. }
                                    | HostVfsTarget::Exfat { is_root: true, .. }
                                    | HostVfsTarget::Iso { is_root: true, .. }
                                    | HostVfsTarget::Usb { is_root: true, .. }
                            ));
                        }
                    } else {
                        assert!(act.service_slices(buf).is_none());
                        match (host, target_meta) {
                            (
                                HostVfsTarget::VirtualRoot,
                                ScopedTargetMeta::HostLocal {
                                    kind: HostLocalKind::VirtualRoot,
                                    is_root: true,
                                },
                            ) => {}
                            (
                                HostVfsTarget::Esp { rel, is_root: r1 },
                                ScopedTargetMeta::HostLocal {
                                    kind: HostLocalKind::Esp,
                                    is_root: r2,
                                },
                            ) => {
                                assert_eq!(rel, buf, "probe={probe}");
                                assert_eq!(*r1, r2, "probe={probe}");
                            }
                            (
                                HostVfsTarget::Data { rel, is_root: r1 },
                                ScopedTargetMeta::HostLocal {
                                    kind: HostLocalKind::Data,
                                    is_root: r2,
                                },
                            ) => {
                                assert_eq!(rel, buf, "probe={probe}");
                                assert_eq!(*r1, r2, "probe={probe}");
                            }
                            (
                                HostVfsTarget::Ram { path, is_root: r1 },
                                ScopedTargetMeta::HostLocal {
                                    kind: HostLocalKind::Ram,
                                    is_root: r2,
                                },
                            ) => {
                                assert_eq!(path, buf, "probe={probe}");
                                assert_eq!(*r1, r2, "probe={probe}");
                            }
                            other => panic!("host local mismatch for {probe}: {other:?}"),
                        }
                    }
                }
                other => panic!("target variant mismatch for {probe}: {other:?}"),
            }
        }
        other => {
            panic!("result mismatch for {probe} full_ro={full_ro} grants={allow_grants}: {other:?}")
        }
    }
}

#[test]
fn clipboard_zero_alloc_codecs_and_ui_formatters_match_owning_apis() {
    let entries = [
        ClipboardEntry {
            generation: 1,
            source: String::from("Term"),
            source_binding: None,
            timestamp_ns: 100,
            offerings: vec![
                MimeOffering {
                    mime: String::from("text/plain;charset=utf-8"),
                    data: b"  hello\nworld\x07\tCranOS  ".to_vec(),
                },
                MimeOffering {
                    mime: String::from("text/plain"),
                    data: b"fallback".to_vec(),
                },
                MimeOffering {
                    mime: String::from("text/html"),
                    data: b"<b>hello</b>".to_vec(),
                },
                MimeOffering {
                    mime: String::from("text/uri-list"),
                    data: b"file:///a\n".to_vec(),
                },
                MimeOffering {
                    mime: String::from("image/png"),
                    data: vec![0x89; 2048],
                },
                MimeOffering {
                    mime: String::from("application/x-custom"),
                    data: vec![1, 2, 3],
                },
            ],
        },
        ClipboardEntry {
            generation: 2,
            source: String::from("SpacesOnly"),
            source_binding: Some(7),
            timestamp_ns: 200,
            offerings: vec![MimeOffering {
                mime: String::from("text/plain"),
                data: b"   \n\t\r  ".to_vec(),
            }],
        },
        ClipboardEntry {
            generation: 3,
            source: String::from("Img"),
            source_binding: Some(9),
            timestamp_ns: 300,
            offerings: vec![MimeOffering {
                mime: String::from("image/webp"),
                data: vec![0xAA; 500],
            }],
        },
    ];

    let mut wire_buf = Vec::new();
    let mut summary_buf = String::new();
    let mut preview_buf = String::new();

    for entry in &entries {
        let legacy_wire = entry.encode_wire().unwrap();
        entry.encode_wire_into(&mut wire_buf).unwrap();
        assert_eq!(wire_buf, legacy_wire);

        let refs = decode_bundle_refs(&wire_buf).unwrap();
        let dec_legacy = decode_bundle(&wire_buf).unwrap();
        assert_eq!(refs.len(), dec_legacy.len());
        for (r, o) in refs.iter().zip(&dec_legacy) {
            assert_eq!(r.mime, o.mime);
            assert_eq!(r.data, o.data.as_slice());
        }

        let mut wire_from_refs = Vec::new();
        encode_bundle_refs_into(&refs, &mut wire_from_refs).unwrap();
        assert_eq!(wire_from_refs, legacy_wire);

        entry.write_mime_summary(&mut summary_buf);
        assert_eq!(summary_buf, entry.mime_summary());

        for max_chars in [0usize, 1, 5, 11, 20, 100] {
            entry.write_preview(max_chars, &mut preview_buf);
            assert_eq!(
                preview_buf,
                entry.preview(max_chars),
                "gen={} max_chars={max_chars}",
                entry.generation
            );
        }
    }

    // Invalid bundles match decode_bundle error and leave refs empty.
    let mut refs_into = Vec::new();
    for bad in [
        b"".as_slice(),
        b"BAD!1234",
        b"CLP1\x01\x00\x01\x00",
        b"CLP1\x00\x00\x00\x00",
        b"CLP1\x01\x00\x00\x00\x04\x00\x01\x00\x00\x00text",
        &[
            b"CLP1\x01\x00\x00\x00\x04\x00\x01\x00\x00\x00texta".as_slice(),
            b"EXTRA",
        ]
        .concat(),
    ] {
        assert!(decode_bundle(bad).is_err());
        assert!(decode_bundle_refs(bad).is_err());
        assert!(decode_bundle_into(bad, &mut refs_into).is_err());
        assert!(refs_into.is_empty());
    }

    // Oversized push_offerings fails cleanly without allocating a huge wire buffer.
    let mut hist = ClipboardHistory::new();
    let (_, big_err_allocs, _) = measure_allocs(|| {
        let too_big = vec![MimeOffering {
            mime: String::from("application/octet-stream"),
            data: vec![0u8; MAX_ENTRY_BYTES],
        }];
        hist.push_offerings(String::from("app"), None, 1, too_big)
    });
    // Only caller's `String` + `Vec` setup ran; validate_bundle_parts did not allocate 4 MiB.
    assert!(big_err_allocs <= 4);

    // Too many offerings rejected fail-closed.
    let too_many: Vec<MimeOffering> = (0..=MAX_OFFERINGS)
        .map(|i| MimeOffering {
            mime: format!("application/x-{i}"),
            data: vec![1],
        })
        .collect();
    assert!(encode_bundle(&too_many).is_err());
    assert!(encode_bundle_into(&too_many, &mut wire_buf).is_err());

    // History cap retention + gate transitions.
    let g1 = hist.set_text(String::from("host"), 10, "first").unwrap();
    let (g1_dup, changed_dup) = hist.set_text_if_changed("host", 11, "first").unwrap();
    assert_eq!(g1_dup, g1);
    assert!(!changed_dup);

    let (g2, changed_new) = hist.set_text_if_changed("host", 12, "second").unwrap();
    assert!(g2 > g1);
    assert!(changed_new);

    let mut gate = ContainerClipboardGate::new(ClipboardPolicy::Manual);
    assert_eq!(gate.pending_delivery(g2), None);
    gate.approve(g2, hist.current_generation()).unwrap();
    assert_eq!(gate.pending_delivery(g2), Some(g2));
    gate.mark_delivered(g2);
    assert_eq!(gate.pending_delivery(g2), None);

    for i in 0..(MAX_HISTORY_ENTRIES * 2) {
        hist.set_text_if_changed("host", 100 + i as u64, &format!("item-{i}"))
            .unwrap();
    }
    assert_eq!(hist.entries().len(), MAX_HISTORY_ENTRIES);
}

#[test]
fn vfs2_and_clipboard_and_wifi_secret_steady_state_are_strictly_zero_allocation() {
    let dir_home = parse_host_path("vol0:/cranos/homes/chrome").unwrap();
    let mounts = vec![
        ContainerMount {
            alias: String::from("steamwin"),
            host_path: String::from("/ntfs2/steamwin"),
            mode: MountMode::ReadWrite,
        },
        ContainerMount {
            alias: String::from("docs"),
            host_path: String::from("vol0:/home/docs"),
            mode: MountMode::ReadOnly,
        },
        ContainerMount {
            alias: String::from("boot_vfat"),
            host_path: String::from("/vfat0/EFI"),
            mode: MountMode::ReadOnly,
        },
    ];
    let grants = vec![DynamicGrant {
        id: 3,
        display_name: String::from("shared.txt"),
        target: parse_host_path("vol0:/Shared/shared.txt").unwrap(),
        is_dir: false,
        writable: true,
    }];

    let packets = [
        build_vfs_packet(
            VFS2_MAGIC,
            OP_STAT,
            STAT_CAN_SAVE,
            0,
            0,
            0,
            b"/home/Profile/Cookies",
        ),
        build_vfs_packet(
            VFS2_MAGIC,
            OP_READ,
            4096,
            65536,
            0,
            12,
            b"/mounts/steamwin/steamapps/app.acf",
        ),
        build_write_packet("/home/state.db", 512, 0, 15, &[0x5A; 4096]),
        build_vfs_packet(
            VFS2_MAGIC,
            OP_CREATE,
            0,
            0o644,
            0,
            0,
            b"/mounts/docs/readonly.txt",
        ),
        build_vfs_packet(VFS2_MAGIC, OP_UNLINK, 0, 0, 0, 0, b"/grants/3/shared.txt"),
        build_two_path_packet(OP_RENAME, 1, "/home/tmp.db", "/home/state.db"),
        build_vfs_packet(
            VFS2_MAGIC,
            OP_UTIMENS,
            1_766_700_123,
            456,
            0,
            0,
            b"/home/state.db",
        ),
        build_vfs_packet(
            VFS2_MAGIC,
            OP_STAT,
            0,
            0,
            0,
            0,
            b"/mounts/boot_vfat/cranos/token",
        ),
        build_vfs_packet(
            VFS2_MAGIC,
            OP_STAT,
            0,
            0,
            0,
            0,
            b"/mounts/steamwin/../Windows",
        ),
    ];
    let readdir_entries = vec![
        VfsDirEntry {
            name: String::from("EFI"),
            is_dir: true,
            size: 0,
        },
        VfsDirEntry {
            name: String::from("WIFI.KEY"),
            is_dir: false,
            size: 128,
        },
        VfsDirEntry {
            name: String::from("WIFI.BAK"),
            is_dir: false,
            size: 64,
        },
        VfsDirEntry {
            name: String::from("state.db"),
            is_dir: false,
            size: 8192,
        },
        VfsDirEntry {
            name: String::from("cache.bin"),
            is_dir: false,
            size: 4096,
        },
    ];

    let mut path_buf = String::with_capacity(512);
    let mut old_buf = String::with_capacity(512);
    let mut new_buf = String::with_capacity(512);
    let mut readdir_buf = Vec::with_capacity(4096);

    // Warm once so buffers hold steady-state capacity.
    for pkt in &packets {
        if let Ok((_, req)) = decode_request_v2_ref(pkt, MAX_VFS_BULK_PAYLOAD_BYTES)
            && let Vfs2RequestRef::Rename {
                old_path, new_path, ..
            } = req
        {
            let _ = resolve_scoped_rename_into(
                old_path,
                new_path,
                false,
                true,
                &mounts,
                &grants,
                Some(&dir_home),
                &mut old_buf,
                &mut new_buf,
            );
        }
    }
    let _ = pack_readdir_page_into(&readdir_entries, 0, 4096, &mut readdir_buf);

    let (ok_count, vfs_allocs, vfs_bytes) = measure_allocs(|| {
        let mut ok = 0usize;
        for i in 0..10_000usize {
            let pkt = &packets[i % packets.len()];
            let (_, req) = decode_request_v2_ref(pkt, MAX_VFS_BULK_PAYLOAD_BYTES).unwrap();
            match req {
                Vfs2RequestRef::Rename {
                    old_path, new_path, ..
                } => {
                    if let Ok((s1, s2)) = resolve_scoped_rename_into(
                        old_path,
                        new_path,
                        false,
                        true,
                        &mounts,
                        &grants,
                        Some(&dir_home),
                        &mut old_buf,
                        &mut new_buf,
                    ) {
                        black_box((s1, s2));
                        ok += 1;
                    }
                }
                Vfs2RequestRef::Stat { path, .. }
                | Vfs2RequestRef::Read { path, .. }
                | Vfs2RequestRef::Write { path, .. }
                | Vfs2RequestRef::Create { path, .. }
                | Vfs2RequestRef::Unlink { path }
                | Vfs2RequestRef::Utimens { path, .. } => {
                    if let Ok(meta) = resolve_scoped_access_into(
                        path,
                        false,
                        true,
                        &mounts,
                        &grants,
                        Some(&dir_home),
                        &mut path_buf,
                    ) && (meta.writable_slices(&path_buf).is_ok()
                        || meta.service_slices(&path_buf).is_some())
                    {
                        ok += 1;
                    }
                }
                _ => {}
            }
            if i % 4 == 0 {
                let next = pack_readdir_page_into(&readdir_entries, 0, 4096, &mut readdir_buf);
                black_box((next, readdir_buf.len()));
            }
        }
        ok
    });
    assert!(ok_count > 6_000);
    assert_eq!(
        vfs_allocs, 0,
        "expected 0 allocations in 10k VFS2 steady-state ops, got {vfs_allocs} ({vfs_bytes} B)"
    );

    // Clipboard steady state: dedup + wire encode/decode + summary/preview -> 0 allocations!
    let mut hist = ClipboardHistory::new();
    let img_payload = [0xABu8; 4096];
    let static_refs = [
        MimeOfferingRef {
            mime: "text/plain;charset=utf-8",
            data: b"steady-state-clipboard-text",
        },
        MimeOfferingRef {
            mime: "text/html",
            data: b"<p>steady-state</p>",
        },
        MimeOfferingRef {
            mime: "image/png",
            data: &img_payload,
        },
    ];
    let (_, changed) = hist
        .push_offering_refs_if_changed("Chrome", Some(1), 1000, &static_refs)
        .unwrap();
    assert!(changed);

    let mut clip_wire = Vec::with_capacity(8192);
    let mut summary = String::with_capacity(128);
    let mut preview = String::with_capacity(128);
    let entry_snapshot = hist.current().unwrap().clone();
    entry_snapshot.encode_wire_into(&mut clip_wire).unwrap();

    let (dup_gen_sum, clip_allocs, clip_bytes) = measure_allocs(|| {
        let mut sum = 0u64;
        for i in 0..10_000usize {
            let (generation, ch) = hist
                .push_offering_refs_if_changed("Chrome", Some(1), 2000 + i as u64, &static_refs)
                .unwrap();
            assert!(!ch);
            sum = sum.wrapping_add(generation);

            let entry = hist.current().unwrap();
            entry.encode_wire_into(&mut clip_wire).unwrap();
            let refs = decode_bundle_refs(&clip_wire).unwrap();
            entry.write_mime_summary(&mut summary);
            entry.write_preview(48, &mut preview);
            black_box((refs.len(), summary.len(), preview.len()));
        }
        sum
    });
    assert!(dup_gen_sum > 0);
    assert_eq!(
        clip_allocs, 0,
        "expected 0 allocations in 10k multi-MIME clipboard ops, got {clip_allocs} ({clip_bytes} B)"
    );

    // Dedicated text dedup steady-state: 0 allocations.
    let mut text_hist = ClipboardHistory::new();
    let _ = text_hist
        .set_text_if_changed("CranOS", 1, "unchanged")
        .unwrap();
    let (_, txt_allocs, txt_bytes) = measure_allocs(|| {
        for i in 0..5_000u64 {
            let (_, changed) = text_hist
                .set_text_if_changed("CranOS", 10 + i, "unchanged")
                .unwrap();
            assert!(!changed);
        }
    });
    assert_eq!(
        txt_allocs, 0,
        "text dedup allocated {txt_allocs} ({txt_bytes} B)"
    );

    // Wi-Fi / ESP credential secret-path check: 0 allocations.
    let secret_probes = [
        "/esp/EFI/cranos/WIFI.KEY",
        "/esp/EFI/cranos/WIFI.BAK",
        "esp0:/efi/cranos/token",
        "/EFI/cranos/WIFI.TXT",
        "/esp/EFI/cranos/NET.CFG",
        "/vol0/home/user/documents/project/notes.md",
    ];
    let (hits, wifi_allocs, wifi_bytes) = measure_allocs(|| {
        let mut h = 0usize;
        for i in 0..10_000usize {
            let p = secret_probes[i % secret_probes.len()];
            if is_restricted_secret_path(p) {
                h += 1;
            }
            if is_restricted_secret_write_path(p) {
                h += 1;
            }
        }
        h
    });
    assert!(hits > 0);
    assert_eq!(
        wifi_allocs, 0,
        "wifi secret check allocated {wifi_allocs} ({wifi_bytes} B)"
    );

    // Also test pack_readdir_page matches pack_readdir_page_into identically.
    let (legacy_dir, legacy_next) = pack_readdir_page(&readdir_entries, 0, 64);
    let fast_next = pack_readdir_page_into(&readdir_entries, 0, 64, &mut readdir_buf);
    assert_eq!(legacy_next, fast_next);
    assert_eq!(legacy_dir, readdir_buf);
    let unpacked = unpack_readdir_page(&readdir_buf).unwrap();
    assert!(!unpacked.iter().any(|e| e.name.contains("WIFI")));
}

#[test]
#[ignore]
fn bench_100k_vfs_and_10k_clip_abab_release() {
    let dir_home = parse_host_path("vol0:/cranos/homes/chrome").unwrap();
    let mounts = vec![
        ContainerMount {
            alias: String::from("steamwin"),
            host_path: String::from("/ntfs2/steamwin"),
            mode: MountMode::ReadWrite,
        },
        ContainerMount {
            alias: String::from("docs"),
            host_path: String::from("vol0:/home/docs"),
            mode: MountMode::ReadOnly,
        },
    ];
    let grants = vec![DynamicGrant {
        id: 1,
        display_name: String::from("clip.mp4"),
        target: parse_host_path("/ntfs2/Videos/clip.mp4").unwrap(),
        is_dir: false,
        writable: false,
    }];
    let req_bytes = [
        build_vfs_packet(
            VFS2_MAGIC,
            OP_STAT,
            STAT_CAN_SAVE,
            0,
            0,
            0,
            b"/home/Profile/Cookies",
        ),
        build_vfs_packet(
            VFS2_MAGIC,
            OP_READ,
            4096,
            65536,
            0,
            12,
            b"/mounts/steamwin/steamapps/app.acf",
        ),
        build_write_packet("/home/state.db", 1024, 0, 42, &[0xAB; 4096]),
        build_two_path_packet(OP_RENAME, 1, "/home/old.tmp", "/home/new.tmp"),
        build_vfs_packet(VFS2_MAGIC, OP_STAT, 0, 0, 0, 0, b"/grants/1/clip.mp4"),
    ];

    let img_payload = [0xCDu8; 4096];
    let base_offerings = vec![
        MimeOffering {
            mime: String::from("text/plain;charset=utf-8"),
            data: b"hello CranOS clipboard benchmark".to_vec(),
        },
        MimeOffering {
            mime: String::from("text/plain"),
            data: b"hello CranOS clipboard benchmark".to_vec(),
        },
        MimeOffering {
            mime: String::from("text/html"),
            data: b"<b>hello</b>".to_vec(),
        },
        MimeOffering {
            mime: String::from("image/png"),
            data: img_payload.to_vec(),
        },
    ];
    let ref_offerings: Vec<MimeOfferingRef<'_>> = base_offerings
        .iter()
        .map(|o| MimeOfferingRef {
            mime: &o.mime,
            data: &o.data,
        })
        .collect();

    let run_vfs_legacy = |iters: usize| -> (u128, usize, usize, usize) {
        let mut ok = 0usize;
        let t0 = Instant::now();
        let (_, allocs, bytes) = measure_allocs(|| {
            for i in 0..iters {
                let pkt = &req_bytes[i % req_bytes.len()];
                if let Ok((_, req)) = decode_request_v2(pkt, MAX_VFS_BULK_PAYLOAD_BYTES) {
                    match req {
                        Vfs2Request::Rename {
                            old_path, new_path, ..
                        } => {
                            if let Ok(r) = resolve_scoped_rename(
                                &old_path,
                                &new_path,
                                false,
                                true,
                                &mounts,
                                &grants,
                                Some(&dir_home),
                            ) {
                                black_box(&r);
                                ok += 1;
                            }
                        }
                        Vfs2Request::Stat { path, .. }
                        | Vfs2Request::Read { path, .. }
                        | Vfs2Request::Write { path, .. } => {
                            if let Ok(acc) = resolve_scoped_access(
                                &path,
                                false,
                                true,
                                &mounts,
                                &grants,
                                Some(&dir_home),
                            ) {
                                black_box(acc.service_path());
                                ok += 1;
                            }
                        }
                        _ => {}
                    }
                }
            }
        });
        (t0.elapsed().as_nanos(), ok, allocs, bytes)
    };

    let run_vfs_zero_alloc = |iters: usize| -> (u128, usize, usize, usize) {
        let mut ok = 0usize;
        let mut path_buf = String::with_capacity(512);
        let mut old_buf = String::with_capacity(512);
        let mut new_buf = String::with_capacity(512);
        // Warm once outside measured region.
        let _ = resolve_scoped_access_into(
            "/home/a",
            false,
            true,
            &mounts,
            &grants,
            Some(&dir_home),
            &mut path_buf,
        );
        let _ = resolve_scoped_rename_into(
            "/home/a",
            "/home/b",
            false,
            true,
            &mounts,
            &grants,
            Some(&dir_home),
            &mut old_buf,
            &mut new_buf,
        );

        let t0 = Instant::now();
        let (_, allocs, bytes) = measure_allocs(|| {
            for i in 0..iters {
                let pkt = &req_bytes[i % req_bytes.len()];
                if let Ok((_, req)) = decode_request_v2_ref(pkt, MAX_VFS_BULK_PAYLOAD_BYTES) {
                    match req {
                        Vfs2RequestRef::Rename {
                            old_path, new_path, ..
                        } => {
                            if let Ok(r) = resolve_scoped_rename_into(
                                old_path,
                                new_path,
                                false,
                                true,
                                &mounts,
                                &grants,
                                Some(&dir_home),
                                &mut old_buf,
                                &mut new_buf,
                            ) {
                                black_box(r);
                                ok += 1;
                            }
                        }
                        Vfs2RequestRef::Stat { path, .. }
                        | Vfs2RequestRef::Read { path, .. }
                        | Vfs2RequestRef::Write { path, .. } => {
                            if let Ok(meta) = resolve_scoped_access_into(
                                path,
                                false,
                                true,
                                &mounts,
                                &grants,
                                Some(&dir_home),
                                &mut path_buf,
                            ) {
                                black_box(meta.service_slices(&path_buf));
                                ok += 1;
                            }
                        }
                        _ => {}
                    }
                }
            }
        });
        (t0.elapsed().as_nanos(), ok, allocs, bytes)
    };

    let run_clip_legacy = |iters: usize| -> (u128, usize, usize, usize) {
        let mut hist = ClipboardHistory::new();
        hist.set_text(
            String::from("Chrome"),
            1,
            "hello CranOS clipboard benchmark",
        )
        .unwrap();
        let entry = ClipboardEntry {
            generation: 1,
            source: String::from("Chrome"),
            source_binding: Some(1),
            timestamp_ns: 1,
            offerings: base_offerings.clone(),
        };
        let t0 = Instant::now();
        let (_, allocs, bytes) = measure_allocs(|| {
            for i in 0..iters {
                let _ = hist.set_text(
                    String::from("Chrome"),
                    i as u64,
                    "hello CranOS clipboard benchmark",
                );
                let wire = entry.encode_wire().unwrap();
                let dec = decode_bundle(&wire).unwrap();
                let summary = entry.mime_summary();
                let preview = entry.preview(48);
                black_box((dec.len(), summary.len(), preview.len()));
            }
        });
        (t0.elapsed().as_nanos(), hist.entries().len(), allocs, bytes)
    };

    let run_clip_zero_alloc = |iters: usize| -> (u128, usize, usize, usize) {
        let mut hist = ClipboardHistory::new();
        hist.set_text_if_changed("Chrome", 1, "hello CranOS clipboard benchmark")
            .unwrap();
        let mut hist_multi = ClipboardHistory::new();
        hist_multi
            .push_offering_refs_if_changed("Chrome", Some(1), 1, &ref_offerings)
            .unwrap();
        let entry = ClipboardEntry {
            generation: 1,
            source: String::from("Chrome"),
            source_binding: Some(1),
            timestamp_ns: 1,
            offerings: base_offerings.clone(),
        };
        let mut wire_buf = Vec::with_capacity(8192);
        let mut summary_buf = String::with_capacity(128);
        let mut preview_buf = String::with_capacity(128);
        entry.encode_wire_into(&mut wire_buf).unwrap();

        let t0 = Instant::now();
        let (_, allocs, bytes) = measure_allocs(|| {
            for i in 0..iters {
                let _ = hist.set_text_if_changed(
                    "Chrome",
                    i as u64,
                    "hello CranOS clipboard benchmark",
                );
                let _ = hist_multi.push_offering_refs_if_changed(
                    "Chrome",
                    Some(1),
                    i as u64,
                    &ref_offerings,
                );
                entry.encode_wire_into(&mut wire_buf).unwrap();
                let refs = decode_bundle_refs(&wire_buf).unwrap();
                entry.write_mime_summary(&mut summary_buf);
                entry.write_preview(48, &mut preview_buf);
                black_box((refs.len(), summary_buf.len(), preview_buf.len()));
            }
        });
        (t0.elapsed().as_nanos(), hist.entries().len(), allocs, bytes)
    };

    for pair in 1..=2usize {
        let (ns_a, ok_a, al_a, by_a) = run_vfs_legacy(100_000);
        let (ns_b, ok_b, al_b, by_b) = run_vfs_zero_alloc(100_000);
        assert_eq!(ok_a, ok_b);
        println!(
            "ABAB pair={pair} vfs_100k: legacy={:.3}ms ({:.1}ns/op, allocs={al_a}, bytes={by_a}) | zero_alloc={:.3}ms ({:.1}ns/op, allocs={al_b}, bytes={by_b}) | speedup={:.2}x",
            ns_a as f64 / 1e6,
            ns_a as f64 / 100_000.0,
            ns_b as f64 / 1e6,
            ns_b as f64 / 100_000.0,
            ns_a as f64 / ns_b.max(1) as f64
        );
        assert_eq!(al_b, 0);

        let (c_ns_a, _, c_al_a, c_by_a) = run_clip_legacy(10_000);
        let (c_ns_b, _, c_al_b, c_by_b) = run_clip_zero_alloc(10_000);
        println!(
            "ABAB pair={pair} clip_10k: legacy={:.3}ms ({:.1}ns/op, allocs={c_al_a}, bytes={c_by_a}) | zero_alloc={:.3}ms ({:.1}ns/op, allocs={c_al_b}, bytes={c_by_b}) | speedup={:.2}x",
            c_ns_a as f64 / 1e6,
            c_ns_a as f64 / 10_000.0,
            c_ns_b as f64 / 1e6,
            c_ns_b as f64 / 10_000.0,
            c_ns_a as f64 / c_ns_b.max(1) as f64
        );
        assert_eq!(c_al_b, 0);
    }
}
