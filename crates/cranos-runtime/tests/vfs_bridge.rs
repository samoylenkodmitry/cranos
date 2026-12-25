use cranos_runtime::unsaved_files::Unsaved;
use cranos_runtime::vfs_bridge::{
    ContainerMount, DynamicGrant, HEADER_BYTES, HostVfsTarget, MAX_VFS_BULK_PAYLOAD_BYTES,
    MountMode, OP_FALLOCATE, OP_FSYNC, OP_READ, OP_READDIR, OP_RENAME, OP_STAT, OP_SYMLINK, OP_WRITE,
    STATUS_EACCES, STATUS_EINVAL, STATUS_ENOENT, STATUS_ENOTDIR, STATUS_EROFS, STATUS_EXDEV,
    STAT_CAN_SAVE, STATUS_OK, ScopedVfsTarget, ServicePath, UsedPlace, VFS_MAGIC, VFS2_MAGIC, Vfs2Request, VfsDirEntry, VfsRequest,
    VfsStatFs, decode_request, decode_request_v2, decode_request_with_max, encode_reply, has_one_writer,
    join_host_subpath, map_guest_vfs_path, pack_readdir_page, parse_host_path, resolve_scoped_access,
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
    let stick = parse_host_path("/usb12/Photos").unwrap();
    assert_eq!(stick, HostVfsTarget::Usb { path: String::from("/usb12/Photos"), is_root: false });
    assert_eq!(stick.service_path(), Some(("usb12".into(), "/Photos".into())));
    let root = parse_host_path("/usb12/").unwrap();
    assert_eq!(join_host_subpath(&root, &["Photos"]), Ok(stick));
    assert_eq!(root.service_path(), Some(("usb12".into(), "/".into())));
    assert_eq!(parse_host_path("/usbstick/a"), Err(STATUS_ENOENT));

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
    wbuf[28..32].copy_from_slice(&77u32.to_le_bytes());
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
                unsaved: Unsaved::at(77),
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

    // Only a bridge that says so can save a document.
    for (sign, can_save) in [(0u64, false), (STAT_CAN_SAVE, true)] {
        let path = b"/grants/1/a.txt";
        let mut buf = vec![0u8; HEADER_BYTES + path.len()];
        buf[0..4].copy_from_slice(&VFS2_MAGIC.to_le_bytes());
        buf[4..6].copy_from_slice(&OP_STAT.to_le_bytes());
        buf[8..16].copy_from_slice(&sign.to_le_bytes());
        buf[20..24].copy_from_slice(&(path.len() as u32).to_le_bytes());
        buf[HEADER_BYTES..].copy_from_slice(path);
        let stat = Vfs2Request::Stat { path: String::from("/grants/1/a.txt"), can_save };
        assert_eq!(decode_request_v2(&buf, MAX_VFS_BULK_PAYLOAD_BYTES), Ok((VFS2_MAGIC, stat)));
        buf[0..4].copy_from_slice(&VFS_MAGIC.to_le_bytes());
        let stat = Vfs2Request::Stat { path: String::from("/grants/1/a.txt"), can_save: false };
        assert_eq!(decode_request_v2(&buf, MAX_VFS_BULK_PAYLOAD_BYTES), Ok((VFS_MAGIC, stat)));
    }

    // A read and a save to the drive say which changes of the file are not on the disk yet.
    for (magic, op, unsaved) in [
        (VFS_MAGIC, OP_READ, Unsaved::at(77)),
        (VFS2_MAGIC, OP_READ, Unsaved::at(77)),
        (VFS2_MAGIC, OP_FSYNC, Unsaved { first: 60, last: 77 }),
    ] {
        let mut buf = vec![0u8; HEADER_BYTES + path.len()];
        buf[0..4].copy_from_slice(&magic.to_le_bytes());
        buf[4..6].copy_from_slice(&op.to_le_bytes());
        buf[20..24].copy_from_slice(&(path.len() as u32).to_le_bytes());
        buf[24..28].copy_from_slice(&60u32.to_le_bytes());
        buf[28..32].copy_from_slice(&77u32.to_le_bytes());
        buf[HEADER_BYTES..].copy_from_slice(path);
        let (_, request) = decode_request_v2(&buf, MAX_VFS_BULK_PAYLOAD_BYTES).unwrap();
        assert_eq!((request.opcode(), request.unsaved()), (op, unsaved));
    }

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
                unsaved: Unsaved::NONE,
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
            service_path("vol0", "/vol0/cranos/homes/chrome", "/a"),
            service_path("vol0", "/vol0/cranos/homes/chrome", "/b"),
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

fn service_path(vol: &str, folder: &str, below: &str) -> ServicePath {
    ServicePath { vol: vol.into(), path: format!("{folder}{below}"), base: folder.len() as u32 }
}

#[test]
fn a_service_path_marks_the_part_that_the_guest_chose() {
    let home = parse_host_path("vol0:/cranos/homes/shop").unwrap();
    let mount = |alias: &str, host_path: &str, mode| ContainerMount {
        alias: alias.into(),
        host_path: host_path.into(),
        mode,
    };
    let mounts = [
        mount("games", "/ntfs2/games", MountMode::ReadWrite),
        mount("disk", "vol0:/", MountMode::ReadWrite),
        mount("docs", "/vol0/docs", MountMode::ReadOnly),
    ];
    let grants = [DynamicGrant {
        id: 1,
        display_name: "photos".into(),
        target: parse_host_path("/vol0/home/me/photos").unwrap(),
        is_dir: true,
        writable: false,
    }];
    let access = |path: &str| {
        resolve_scoped_access(path, true, true, &mounts, &grants, Some(&home)).unwrap()
    };
    for (guest, vol, folder, below) in [
        ("/home", "vol0", "/vol0/cranos/homes/shop", ""),
        ("/home/a/./b//c", "vol0", "/vol0/cranos/homes/shop", "/a/b/c"),
        ("/mounts/games/x", "ntfs2", "/ntfs2/games", "/x"),
        ("/mounts/disk/x/y", "vol0", "/vol0", "/x/y"),
        ("/mounts/docs/x", "vol0", "/vol0/docs", "/x"),
        ("/grants/1/photos", "vol0", "/vol0/home/me/photos", ""),
        ("/grants/1/photos/2026/a.jpg", "vol0", "/vol0/home/me/photos", "/2026/a.jpg"),
        ("/vol0/etc/fstab", "vol0", "/vol0", "/etc/fstab"),
    ] {
        assert_eq!(access(guest).service_path(), Some(service_path(vol, folder, below)), "{guest}");
    }
    assert_eq!(access("/mounts").service_path(), None);
}

#[test]
fn a_guest_cannot_replace_its_granted_folder() {
    let home = parse_host_path("vol0:/cranos/homes/shop").unwrap();
    let mounts = [ContainerMount {
        alias: "games".into(),
        host_path: "/vol0/games".into(),
        mode: MountMode::ReadWrite,
    }];
    let access =
        |path: &str| resolve_scoped_access(path, false, true, &mounts, &[], Some(&home)).unwrap();
    for folder in ["/home", "/home/", "/mounts/games"] {
        assert!(access(folder).writable_path().is_ok(), "a guest can sync or date the folder");
        assert_eq!(access(folder).entry_path(), Err(STATUS_EACCES), "{folder}");
        let rename = |from: &str, to: &str| {
            resolve_scoped_rename(from, to, false, true, &mounts, &[], Some(&home))
        };
        assert_eq!(rename(folder, "/home/x"), Err(STATUS_EACCES), "{folder}");
        assert_eq!(rename("/home/x", folder), Err(STATUS_EACCES), "{folder}");
        assert!(rename("/home/x", "/mounts/games/x").is_ok());
    }
    assert!(access("/home/x").entry_path().is_ok());
}

#[test]
fn a_shared_boot_volume_keeps_the_http_token() {
    for host_path in ["/esp", "/esp/EFI", "/esp0/EFI/cranos", "/vfat1", "/vfat1/EFI/cranos", "/data/EFI/cranos"] {
        let mount = ContainerMount { alias: "boot".into(), host_path: host_path.into(), mode: MountMode::ReadWrite };
        mount.validate().unwrap();
        let base = parse_host_path(host_path).unwrap();
        let rest: Vec<&str> = ["EFI", "cranos"]
            .into_iter()
            .skip(host_path.split('/').filter(|part| ["EFI", "cranos"].contains(part)).count())
            .collect();
        let open = |name| join_host_subpath(&base, &[rest.as_slice(), &[name]].concat());
        assert_eq!(open("token"), Err(STATUS_EACCES), "{host_path}");
        assert_eq!(open("TOKEN.BAK"), Err(STATUS_EACCES), "{host_path}");
        assert!(open("NET.CFG").is_ok(), "{host_path}");
    }
    assert_eq!(map_guest_vfs_path("/esp0/EFI/cranos/token"), Err(STATUS_EACCES));
    let path = ContainerMount { alias: "t".into(), host_path: "/esp/EFI/cranos/token".into(), mode: MountMode::ReadOnly };
    assert!(path.validate().is_err());
}

#[test]
fn a_home_has_one_writer_until_something_else_can_change_it() {
    let one = |vol, path, writable, own| has_one_writer("vol0:", "/homes/a", [UsedPlace { vol, path, writable, own }]);
    assert!(has_one_writer("vol0:", "/homes/a", []));
    // Another place, or the same path on another volume.
    assert!(one("vol0:", "/homes/ab", true, false) && one("vol0:", "/homes", false, false));
    assert!(one("vol1:", "/homes/a", true, false) && one("vol0:", "/documents", true, true));
    // Another guest can change the home, a file in it or the folder above it.
    for path in ["/homes/a", "/homes/a/", "/homes/a/letter.txt", "/homes", "/"] {
        assert!(!one("vol0:", path, true, false), "{path}");
        // A second folder of the same guest does not see the writes of the first one.
        assert!(!one("vol0:", path, false, true), "{path}");
    }
    let far = UsedPlace { vol: "vol0:", path: "/documents", writable: true, own: true };
    let near = UsedPlace { vol: "vol0:", path: "/homes/a/x", writable: true, own: false };
    assert!(!has_one_writer("vol0:", "/homes/a", [far, near]));
}
