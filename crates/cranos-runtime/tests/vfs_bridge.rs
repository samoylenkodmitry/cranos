use cranos_runtime::vfs_bridge::{
    ContainerMount, DynamicGrant, HEADER_BYTES, HostVfsTarget, MAX_VFS_BULK_PAYLOAD_BYTES,
    MountMode, OP_READ, OP_READDIR, OP_STAT, STATUS_EACCES, STATUS_EINVAL, STATUS_ENOENT,
    STATUS_ENOTDIR, STATUS_EROFS, STATUS_OK, ScopedVfsTarget, VFS_MAGIC, VfsDirEntry, VfsRequest,
    decode_request, decode_request_with_max, encode_reply, map_guest_vfs_path, pack_readdir_page,
    parse_host_path, resolve_scoped_path, sanitize_grant_display_name, unpack_readdir_page,
};

fn build_request(op: u16, arg0: u64, arg1: u32, path: &str) -> Vec<u8> {
    let mut buf = vec![0u8; HEADER_BYTES + path.len()];
    buf[0..4].copy_from_slice(&VFS_MAGIC.to_le_bytes());
    buf[4..6].copy_from_slice(&op.to_le_bytes());
    buf[8..16].copy_from_slice(&arg0.to_le_bytes());
    buf[16..20].copy_from_slice(&arg1.to_le_bytes());
    buf[20..24].copy_from_slice(&(path.len() as u32).to_le_bytes());
    buf[HEADER_BYTES..].copy_from_slice(path.as_bytes());
    buf
}

#[test]
fn maps_mounted_volumes_and_blocks_traversal_and_secret_paths() {
    assert_eq!(map_guest_vfs_path("/"), Ok(HostVfsTarget::VirtualRoot));
    assert_eq!(
        map_guest_vfs_path("/vol0"),
        Ok(HostVfsTarget::Ext4 {
            path: String::from("vol0:/"),
            is_root: true,
        })
    );
    assert_eq!(
        map_guest_vfs_path("/vol1/home/notes.md"),
        Ok(HostVfsTarget::Ext4 {
            path: String::from("vol1:/home/notes.md"),
            is_root: false,
        })
    );
    assert_eq!(
        map_guest_vfs_path("/ntfs0/Music/song.flac"),
        Ok(HostVfsTarget::Ntfs {
            path: String::from("/ntfs0/Music/song.flac"),
            is_root: false,
        })
    );
    assert_eq!(
        map_guest_vfs_path("/esp0/EFI/cranos/LINUX.CFG"),
        Ok(HostVfsTarget::Esp {
            rel: String::from("/EFI/cranos/LINUX.CFG"),
            is_root: false,
        })
    );
    assert_eq!(
        map_guest_vfs_path("/ram/hello.rs"),
        Ok(HostVfsTarget::Ram {
            path: String::from("/ram/hello.rs"),
            is_root: false,
        })
    );

    // Reject traversal, secrets, unknown mounts, and malformed paths.
    assert_eq!(map_guest_vfs_path("/vol0/../esp0/WIFI.DAT"), Err(STATUS_EACCES));
    assert_eq!(map_guest_vfs_path("/esp0/WIFI.DAT"), Err(STATUS_EACCES));
    assert_eq!(map_guest_vfs_path("/esp0/EFI/cranos/WIFI.BAK"), Err(STATUS_EACCES));
    assert_eq!(map_guest_vfs_path("/unknown/foo"), Err(STATUS_ENOENT));
    assert_eq!(map_guest_vfs_path("relative/path"), Err(STATUS_EINVAL));
    assert_eq!(map_guest_vfs_path("/esp0/bad\\path"), Err(STATUS_EINVAL));
}

#[test]
fn decodes_valid_requests_and_rejects_unknown_write_ops_as_erofs() {
    let stat_req = build_request(OP_STAT, 0, 0, "/vol0/README.md");
    assert_eq!(
        decode_request(&stat_req),
        Ok(VfsRequest::Stat {
            path: String::from("/vol0/README.md"),
        })
    );

    let readdir_req = build_request(OP_READDIR, 12, 0, "/ntfs0");
    assert_eq!(
        decode_request(&readdir_req),
        Ok(VfsRequest::ReadDir {
            path: String::from("/ntfs0"),
            cursor: 12,
        })
    );

    let read_req = build_request(OP_READ, 4096, 999_999, "/ram/a.txt");
    assert_eq!(
        decode_request(&read_req),
        Ok(VfsRequest::Read {
            path: String::from("/ram/a.txt"),
            offset: 4096,
            max_len: 3840,
        })
    );

    // Any unknown opcode (such as a fabricated write attempt) fails closed with EROFS.
    let write_attempt = build_request(99, 0, 0, "/esp0/EFI/cranos/LINUX.CFG");
    assert_eq!(decode_request(&write_attempt), Err(STATUS_EROFS));
}

#[test]
fn packs_paginated_readdir_and_strips_restricted_secret_files() {
    let entries = vec![
        VfsDirEntry {
            name: String::from("EFI"),
            is_dir: true,
            size: 0,
        },
        VfsDirEntry {
            name: String::from("WIFI.DAT"),
            is_dir: false,
            size: 128,
        },
        VfsDirEntry {
            name: String::from("notes.txt"),
            is_dir: false,
            size: 42,
        },
        VfsDirEntry {
            name: String::from("photo.png"),
            is_dir: false,
            size: 9000,
        },
    ];

    // Paginate tightly so page 1 holds EFI + notes.txt (skipping WIFI.DAT) and page 2 holds photo.png.
    let (page1, next1) = pack_readdir_page(&entries, 0, 40);
    assert!(next1 > 0);
    let dec1 = unpack_readdir_page(&page1).unwrap();
    assert_eq!(dec1.len(), 2);
    assert_eq!(dec1[0].name, "EFI");
    assert_eq!(dec1[1].name, "notes.txt");
    assert!(!dec1.iter().any(|e| e.name.contains("WIFI")));

    let (page2, next2) = pack_readdir_page(&entries, u64::from(next1), 40);
    assert_eq!(next2, 0);
    let dec2 = unpack_readdir_page(&page2).unwrap();
    assert_eq!(dec2.len(), 1);
    assert_eq!(dec2[0].name, "photo.png");

    let mut wire = vec![0u8; 256];
    let n = encode_reply(&mut wire, OP_READDIR, STATUS_OK, 0, next1, &page1);
    assert_eq!(n, HEADER_BYTES + page1.len());
    assert_eq!(i16::from_le_bytes([wire[6], wire[7]]), STATUS_OK);
}

#[test]
fn bulk_vfs_decodes_1mib_reads_and_scoped_mounts_isolate_subtrees() {
    let bulk_req = build_request(OP_READ, 16 * 1024 * 1024, 1024 * 1024, "/mounts/steamwin/game.pak");
    assert_eq!(
        decode_request_with_max(&bulk_req, MAX_VFS_BULK_PAYLOAD_BYTES),
        Ok(VfsRequest::Read {
            path: String::from("/mounts/steamwin/game.pak"),
            offset: 16 * 1024 * 1024,
            max_len: MAX_VFS_BULK_PAYLOAD_BYTES as u32,
        })
    );

    assert_eq!(
        parse_host_path("/ntfs/ntfs2/steamwin"),
        Ok(HostVfsTarget::Ntfs {
            path: String::from("/ntfs2/steamwin"),
            is_root: false,
        })
    );
    assert_eq!(
        parse_host_path("vol0:/cranos/test.mp4"),
        Ok(HostVfsTarget::Ext4 {
            path: String::from("vol0:/cranos/test.mp4"),
            is_root: false,
        })
    );
    assert_eq!(
        parse_host_path("/exfat0/Games"),
        Ok(HostVfsTarget::Exfat {
            path: String::from("/exfat0/Games"),
            is_root: false,
        })
    );

    let mounts = vec![ContainerMount {
        alias: String::from("steamwin"),
        host_path: String::from("/ntfs2/steamwin"),
        mode: MountMode::CopyOnWrite,
    }];
    assert!(mounts[0].validate().is_ok());

    let grants = vec![
        DynamicGrant {
            id: 1,
            display_name: String::from("big_movie.mp4"),
            target: parse_host_path("/ntfs2/Videos/big_movie.mp4").unwrap(),
            is_dir: false,
        },
        DynamicGrant {
            id: 2,
            display_name: String::from("Album"),
            target: parse_host_path("/ntfs2/Photos/Album").unwrap(),
            is_dir: true,
        },
    ];

    // Without +vfs=ro, ambient host roots fail closed with EACCES.
    assert_eq!(
        resolve_scoped_path("/ntfs2/Windows", false, true, &mounts, &grants),
        Err(STATUS_EACCES)
    );
    assert_eq!(
        resolve_scoped_path("/vol0/etc/passwd", false, true, &mounts, &grants),
        Err(STATUS_EACCES)
    );
    // Scoped mount resolves strictly inside /ntfs2/steamwin and rejects traversal.
    assert_eq!(
        resolve_scoped_path(
            "/mounts/steamwin/steamapps/common/Beat Saber/Beat Saber.exe",
            false,
            true,
            &mounts,
            &grants
        ),
        Ok(ScopedVfsTarget::Host(HostVfsTarget::Ntfs {
            path: String::from("/ntfs2/steamwin/steamapps/common/Beat Saber/Beat Saber.exe"),
            is_root: false,
        }))
    );
    assert_eq!(
        resolve_scoped_path("/mounts/steamwin/../Windows", false, true, &mounts, &grants),
        Err(STATUS_EACCES)
    );
    // Dynamic grants support both arbitrary-size files and full directory subtrees.
    assert_eq!(
        resolve_scoped_path("/grants/1/big_movie.mp4", false, true, &mounts, &grants),
        Ok(ScopedVfsTarget::Host(HostVfsTarget::Ntfs {
            path: String::from("/ntfs2/Videos/big_movie.mp4"),
            is_root: false,
        }))
    );
    assert_eq!(
        resolve_scoped_path("/grants/1/big_movie.mp4/child", false, true, &mounts, &grants),
        Err(STATUS_ENOTDIR)
    );
    assert_eq!(
        resolve_scoped_path("/grants/2/Album/sub/img.png", false, true, &mounts, &grants),
        Ok(ScopedVfsTarget::Host(HostVfsTarget::Ntfs {
            path: String::from("/ntfs2/Photos/Album/sub/img.png"),
            is_root: false,
        }))
    );
    assert_eq!(
        sanitize_grant_display_name("/ntfs2/Videos/My Movie 4K.mp4", false),
        "My Movie 4K.mp4"
    );
}
