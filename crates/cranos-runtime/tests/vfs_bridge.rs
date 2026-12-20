use cranos_runtime::vfs_bridge::{
    ContainerMount, DynamicGrant, HEADER_BYTES, HostVfsTarget, MAX_VFS_BULK_PAYLOAD_BYTES,
    MountMode, OP_FALLOCATE, OP_READ, OP_READDIR, OP_RENAME, OP_STAT, OP_SYMLINK, OP_WRITE,
    STATUS_EACCES, STATUS_EINVAL, STATUS_ENOENT, STATUS_ENOTDIR, STATUS_EROFS, STATUS_EXDEV,
    STATUS_OK, ScopedVfsTarget, VFS_MAGIC, VFS2_MAGIC, Vfs2Request, VfsDirEntry, VfsRequest,
    VfsStatFs, decode_request, decode_request_v2, decode_request_with_max, encode_reply,
    map_guest_vfs_path, pack_readdir_page, parse_host_path, resolve_scoped_access,
    resolve_scoped_path, resolve_scoped_rename, sanitize_grant_display_name, unpack_readdir_page,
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
            writable: false,
        },
        DynamicGrant {
            id: 2,
            display_name: String::from("Album"),
            target: parse_host_path("/ntfs2/Photos/Album").unwrap(),
            is_dir: true,
            writable: false,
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

#[test]
fn vfs2_decodes_rw_ops_enforces_mount_modes_and_maps_all_multi_fs_roots() {
    // All multi-FS partition roots normalize cleanly into `(vol_name, rel_path)`.
    assert_eq!(
        parse_host_path("/btrfs0/subvol/a.txt").unwrap().service_path(),
        Some((String::from("btrfs0"), String::from("/subvol/a.txt")))
    );
    assert_eq!(
        parse_host_path("/xfs1/games/save.bin").unwrap().service_path(),
        Some((String::from("xfs1"), String::from("/games/save.bin")))
    );
    assert_eq!(
        parse_host_path("/vfat0/DCIM/1.jpg").unwrap().service_path(),
        Some((String::from("vfat0"), String::from("/DCIM/1.jpg")))
    );
    assert_eq!(
        parse_host_path("/f2fs0/work").unwrap().service_path(),
        Some((String::from("f2fs0"), String::from("/work")))
    );
    assert_eq!(
        parse_host_path("vol0:/cranos/homes/chrome").unwrap().service_path(),
        Some((String::from("vol0"), String::from("/cranos/homes/chrome")))
    );

    // Encode VFS2 OP_WRITE (`aux0 = path_len`), OP_RENAME, OP_SYMLINK, OP_FALLOCATE.
    let path = b"/home/state.db";
    let body = b"hello-vfs2";
    let mut wbuf = vec![0u8; HEADER_BYTES + path.len() + body.len()];
    wbuf[0..4].copy_from_slice(&VFS2_MAGIC.to_le_bytes());
    wbuf[4..6].copy_from_slice(&OP_WRITE.to_le_bytes());
    wbuf[8..16].copy_from_slice(&128u64.to_le_bytes());
    wbuf[20..24].copy_from_slice(&((path.len() + body.len()) as u32).to_le_bytes());
    wbuf[24..28].copy_from_slice(&(path.len() as u32).to_le_bytes());
    wbuf[HEADER_BYTES..HEADER_BYTES + path.len()].copy_from_slice(path);
    wbuf[HEADER_BYTES + path.len()..].copy_from_slice(body);
    assert_eq!(
        decode_request_v2(&wbuf, MAX_VFS_BULK_PAYLOAD_BYTES),
        Ok((
            VFS2_MAGIC,
            Vfs2Request::Write {
                path: String::from("/home/state.db"),
                offset: 128,
                flags: 0,
                data: body.to_vec(),
            }
        ))
    );

    let p1 = b"/home/a";
    let p2 = b"/home/b";
    let mut rbuf = vec![0u8; HEADER_BYTES + p1.len() + p2.len()];
    rbuf[0..4].copy_from_slice(&VFS2_MAGIC.to_le_bytes());
    rbuf[4..6].copy_from_slice(&OP_RENAME.to_le_bytes());
    rbuf[20..24].copy_from_slice(&((p1.len() + p2.len()) as u32).to_le_bytes());
    rbuf[24..28].copy_from_slice(&(p1.len() as u32).to_le_bytes());
    rbuf[HEADER_BYTES..HEADER_BYTES + p1.len()].copy_from_slice(p1);
    rbuf[HEADER_BYTES + p1.len()..].copy_from_slice(p2);
    assert_eq!(
        decode_request_v2(&rbuf, MAX_VFS_BULK_PAYLOAD_BYTES),
        Ok((
            VFS2_MAGIC,
            Vfs2Request::Rename {
                old_path: String::from("/home/a"),
                new_path: String::from("/home/b"),
                flags: 0,
            }
        ))
    );

    let lpath = b"/home/link";
    let ltarget = b"target.txt";
    let mut sbuf = vec![0u8; HEADER_BYTES + lpath.len() + ltarget.len()];
    sbuf[0..4].copy_from_slice(&VFS2_MAGIC.to_le_bytes());
    sbuf[4..6].copy_from_slice(&OP_SYMLINK.to_le_bytes());
    sbuf[20..24].copy_from_slice(&((lpath.len() + ltarget.len()) as u32).to_le_bytes());
    sbuf[24..28].copy_from_slice(&(lpath.len() as u32).to_le_bytes());
    sbuf[HEADER_BYTES..HEADER_BYTES + lpath.len()].copy_from_slice(lpath);
    sbuf[HEADER_BYTES + lpath.len()..].copy_from_slice(ltarget);
    assert_eq!(
        decode_request_v2(&sbuf, MAX_VFS_BULK_PAYLOAD_BYTES),
        Ok((
            VFS2_MAGIC,
            Vfs2Request::Symlink {
                link_path: String::from("/home/link"),
                target: String::from("target.txt"),
            }
        ))
    );

    let fpath = b"/home/big.pak";
    let mut fbuf = vec![0u8; HEADER_BYTES + fpath.len() + 8];
    fbuf[0..4].copy_from_slice(&VFS2_MAGIC.to_le_bytes());
    fbuf[4..6].copy_from_slice(&OP_FALLOCATE.to_le_bytes());
    fbuf[8..16].copy_from_slice(&4096u64.to_le_bytes());
    fbuf[20..24].copy_from_slice(&((fpath.len() + 8) as u32).to_le_bytes());
    fbuf[24..28].copy_from_slice(&(fpath.len() as u32).to_le_bytes());
    fbuf[HEADER_BYTES..HEADER_BYTES + fpath.len()].copy_from_slice(fpath);
    fbuf[HEADER_BYTES + fpath.len()..].copy_from_slice(&(65536u64).to_le_bytes());
    assert_eq!(
        decode_request_v2(&fbuf, MAX_VFS_BULK_PAYLOAD_BYTES),
        Ok((
            VFS2_MAGIC,
            Vfs2Request::Fallocate {
                path: String::from("/home/big.pak"),
                offset: 4096,
                len: 65536,
                mode: 0,
            }
        ))
    );

    // Scoped RW enforcement: `:rw` mount and `/home` dir-home allow writes; `:ro` and `:cow` reject direct host writes.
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
    assert!(
        resolve_scoped_access("/home/Profile/Cookies", false, false, &mounts, &[], Some(&dir_home))
            .unwrap()
            .writable
    );
    assert!(
        resolve_scoped_access("/mounts/steamwin/app.acf", false, false, &mounts, &[], Some(&dir_home))
            .unwrap()
            .writable
    );
    assert!(
        !resolve_scoped_access("/mounts/docs/notes.txt", false, false, &mounts, &[], Some(&dir_home))
            .unwrap()
            .writable
    );
    // Same-volume RW rename succeeds; RO destination fails EROFS; cross-volume fails EXDEV.
    assert_eq!(
        resolve_scoped_rename("/home/a", "/home/b", false, false, &mounts, &[], Some(&dir_home)),
        Ok((
            String::from("vol0"),
            String::from("/cranos/homes/chrome/a"),
            String::from("/cranos/homes/chrome/b"),
        ))
    );
    assert_eq!(
        resolve_scoped_rename(
            "/home/a",
            "/mounts/docs/b",
            false,
            false,
            &mounts,
            &[],
            Some(&dir_home)
        ),
        Err(STATUS_EROFS)
    );
    assert_eq!(
        resolve_scoped_rename(
            "/home/a",
            "/mounts/steamwin/b",
            false,
            false,
            &mounts,
            &[],
            Some(&dir_home)
        ),
        Err(STATUS_EXDEV)
    );

    // StatFs roundtrip.
    let st = VfsStatFs {
        blocks: 1000,
        bfree: 400,
        bavail: 350,
        files: 50000,
        ffree: 49000,
        bsize: 4096,
    };
    assert_eq!(VfsStatFs::from_le_bytes(&st.to_le_bytes()), Some(st));
}
