use cranos_runtime::elf;
use cranos_runtime::worker::{
    EACCES, EBADF, EEXIST, EINVAL, EISDIR, EMFILE, ENOENT, ENOSPC, ENOTDIR, ENOTEMPTY, FdTable,
    MAX_OPEN_FDS, MAX_STDIO_BYTES, O_APPEND, O_CREAT, O_EXCL, O_RDONLY, O_RDWR, O_TRUNC, O_WRONLY,
    SEEK_CUR, SEEK_END, SEEK_SET, STAT_FLAG_DIR, StatInfo, WORKER_IMAGE_START, WORKER_PAGE,
    WORKER_STACK_LEN, WORKER_STACK_MAX_LEN, Workspace, append_bounded_stdio, decode_spawn_reply,
    decode_spawn_request, encode_spawn_reply, encode_spawn_request, is_valid_rel_path,
    is_valid_tls_base, resolve_scoped_path, worker_image, worker_image_min_bytes,
    worker_image_min_bytes_with_stack,
};

#[test]
fn mounted_libraries_leave_the_build_budget_intact_across_workers() {
    let mut ws = Workspace::new(5, 16);
    ws.insert_input("src/lib.rs", vec![1; 3]).unwrap();
    let mut libs = Workspace::new(2, 16);
    libs.insert_input("lib/core", vec![2; 12]).unwrap();
    let mut ws = ws.mount_inputs(libs).unwrap();
    assert_eq!(ws.remaining_files(), 3);
    assert_eq!(ws.remaining_bytes(), 13);
    assert_eq!(ws.total_bytes(), 15);
    let mut fds = FdTable::default();
    let fd = fds.open(&mut ws, "tmp/meta", O_CREAT | O_WRONLY).unwrap();
    assert_eq!(fds.write(&mut ws, fd, &[3; 8]), Ok(8));
    ws.insert("out/lib", vec![4; 5]).unwrap();
    assert_eq!(fds.write(&mut ws, fd, &[0]), Err(ENOSPC));
    assert_eq!(ws.remove("lib/core"), Err(EACCES));
    assert_eq!(ws.rename("tmp/meta", "lib/core"), Err(EACCES));

    let mut next = ws.seal_output("out/lib").unwrap();
    assert_eq!(next.get("tmp/meta"), None);
    assert_eq!(next.get("lib/core"), Some(&[2; 12][..]));
    assert_eq!(next.total_bytes(), 20);
    assert_eq!(next.remaining_bytes(), 8);
    assert_eq!(next.insert("lib/core", vec![]), Err(EACCES));
    next.insert("out/app", vec![5; 8]).unwrap();
    assert_eq!(next.insert("out/app", vec![0; 9]), Err(ENOSPC));
    assert_eq!(next.mount_inputs(Workspace::default()).unwrap_err(), EINVAL);
}

#[test]
fn mounts_reject_writable_files_collisions_and_excess_grants() {
    let mut libs = Workspace::new(2, 8);
    libs.insert_input("lib/core", vec![0; 8]).unwrap();
    let mut ws = Workspace::new(2, 8);
    ws.insert_input("lib", vec![0]).unwrap();
    assert_eq!(ws.mount_inputs(libs.clone()).unwrap_err(), EEXIST);
    assert_eq!(
        Workspace::new(0, 8).mount_inputs(libs.clone()).unwrap_err(),
        ENOSPC
    );
    assert_eq!(
        Workspace::new(1, 7).mount_inputs(libs.clone()).unwrap_err(),
        ENOSPC
    );
    assert_eq!(
        Workspace::new(1, usize::MAX)
            .mount_inputs(libs.clone())
            .unwrap_err(),
        ENOSPC
    );
    libs.insert("scratch", vec![]).unwrap();
    assert_eq!(Workspace::default().mount_inputs(libs).unwrap_err(), EINVAL);
}

#[test]
fn workspace_enforces_path_safety_collisions_quotas_and_fd_lifecycle() {
    let mut ws = Workspace::new(4, 16);
    assert_eq!(ws.remaining_files(), 4);
    assert_eq!(ws.remaining_bytes(), 16);
    assert!(is_valid_rel_path("src/main.rs"));
    for bad in ["", "/abs", "../escape", "a//b", "a/./b", "bad\nname"] {
        assert!(!is_valid_rel_path(bad), "expected invalid path: {bad}");
        assert_eq!(ws.insert(bad, vec![1]), Err(EINVAL));
    }

    ws.insert("src/main.rs", b"fn main".to_vec()).unwrap();
    assert_eq!(ws.remaining_files(), 3);
    assert_eq!(ws.remaining_bytes(), 9);
    // Directory/file collision in either direction is rejected.
    assert_eq!(ws.insert("src", b"x".to_vec()), Err(EEXIST));
    assert_eq!(ws.insert("src/main.rs/child", b"x".to_vec()), Err(EEXIST));

    let mut fds = FdTable::default();
    assert_eq!(fds.open(&mut ws, "missing.txt", O_RDONLY), Err(ENOENT));
    assert_eq!(
        fds.open(&mut ws, "new.txt", O_RDONLY | O_CREAT),
        Err(EACCES)
    );

    let fd = fds
        .open(&mut ws, "out/data.bin", O_RDWR | O_CREAT | O_TRUNC)
        .unwrap();
    assert_eq!(fds.write(&mut ws, fd, b"123456"), Ok(6));
    // Exceeding the 16-byte total workspace quota fails without partial corruption (7 + 6 + 4 = 17).
    assert_eq!(fds.write(&mut ws, fd, b"7890"), Err(ENOSPC));
    assert_eq!(ws.total_bytes(), 13);

    assert_eq!(fds.seek(&ws, fd, 2, SEEK_SET), Ok(2));
    let mut buf = [0u8; 4];
    assert_eq!(fds.read(&ws, fd, &mut buf), Ok(4));
    assert_eq!(&buf, b"3456");
    assert_eq!(fds.seek(&ws, fd, -3, SEEK_END), Ok(3));
    assert_eq!(fds.seek(&ws, fd, -10, SEEK_CUR), Err(EINVAL));
    assert_eq!(fds.close(fd), Ok(()));
    assert_eq!(fds.close(fd), Err(EBADF));

    // O_APPEND always appends to end of file, and O_TRUNC clears prior bytes.
    let afd = fds
        .open(&mut ws, "out/data.bin", O_WRONLY | O_APPEND)
        .unwrap();
    assert_eq!(fds.write(&mut ws, afd, b"!"), Ok(1));
    assert_eq!(ws.get("out/data.bin"), Some(&b"123456!"[..]));
    fds.close(afd).unwrap();

    let listed = String::from_utf8(ws.list_matching("out").unwrap()).unwrap();
    assert_eq!(listed, "out/data.bin\n");
    let all = String::from_utf8(ws.list_matching("").unwrap()).unwrap();
    assert_eq!(all, "out/data.bin\nsrc/main.rs\n");

    let tfd = fds
        .open(&mut ws, "out/data.bin", O_WRONLY | O_TRUNC)
        .unwrap();
    assert_eq!(ws.get("out/data.bin"), Some(&b""[..]));
    fds.close(tfd).unwrap();

    assert_eq!(ws.remove("out/data.bin"), Ok(()));
    assert_eq!(ws.remove("out/data.bin"), Err(ENOENT));
    assert_eq!(ws.remaining_files(), 3);
    assert_eq!(fds.open_count(), 0);
}

#[test]
fn fd_table_caps_open_handles_and_reclaims_closed_slots() {
    let mut ws = Workspace::new(8, 4096);
    ws.insert("f.txt", b"ok".to_vec()).unwrap();
    let mut fds = FdTable::default();
    let mut opened = Vec::new();
    for _ in 0..MAX_OPEN_FDS {
        opened.push(fds.open(&mut ws, "f.txt", O_RDONLY).unwrap());
    }
    assert_eq!(fds.open(&mut ws, "f.txt", O_RDONLY), Err(EMFILE));
    fds.close(opened[7]).unwrap();
    let reused = fds.open(&mut ws, "f.txt", O_RDONLY).unwrap();
    assert_eq!(reused, opened[7]);
}

#[test]
fn spawn_request_and_reply_roundtrip_and_reject_malformed_inputs() {
    let wire = encode_spawn_request(
        "bin/child.elf",
        &["child", "--emit", "out/res.txt"],
        &[("RUSTC_STAGE", "1"), ("EMPTY", "")],
    );
    let req = decode_spawn_request(&wire).unwrap();
    assert_eq!(req.elf_path, "bin/child.elf");
    assert_eq!(req.args, vec!["child", "--emit", "out/res.txt"]);
    assert_eq!(
        req.envs,
        vec![
            (String::from("RUSTC_STAGE"), String::from("1")),
            (String::from("EMPTY"), String::new()),
        ]
    );

    // Traversal path or truncated buffer must fail.
    let bad_path = encode_spawn_request("../evil.elf", &[], &[]);
    assert_eq!(decode_spawn_request(&bad_path), Err(EINVAL));
    assert_eq!(decode_spawn_request(&wire[..wire.len() - 1]), Err(EINVAL));

    let mut reply_buf = [0u8; 64];
    let n = encode_spawn_reply(42, 0, b"hello stdout", b"warn stderr", &mut reply_buf).unwrap();
    let decoded = decode_spawn_reply(&reply_buf[..n]).unwrap();
    assert_eq!(decoded.exit_code, 42);
    assert_eq!(decoded.fault_vector, 0);
    assert_eq!(decoded.stdout, b"hello stdout");
    assert_eq!(decoded.stderr, b"warn stderr");

    // Faulting child carries its CPU vector cleanly; tiny output buffer truncates body safely.
    let mut tiny = [0u8; 20];
    let n = encode_spawn_reply(-1, 14, b"abcdef", b"xyz", &mut tiny).unwrap();
    let decoded = decode_spawn_reply(&tiny[..n]).unwrap();
    assert_eq!(decoded.fault_vector, 14);
    assert_eq!(decoded.stdout, b"abcd");
    assert!(decoded.stderr.is_empty());
    assert_eq!(encode_spawn_reply(0, 0, b"", b"", &mut [0u8; 8]), Err(ENOSPC));
}

#[test]
fn tls_bounds_stdio_cap_and_worker_image_validation() {
    assert!(is_valid_tls_base(0));
    assert!(is_valid_tls_base(0x80_0020_0000));
    assert!(!is_valid_tls_base(0x1000));
    assert!(!is_valid_tls_base(0xFFFF_FFFF_8000_0000));

    let mut cap_buf = Vec::new();
    let big = vec![b'a'; MAX_STDIO_BYTES + 128];
    assert_eq!(append_bounded_stdio(&mut cap_buf, &big, MAX_STDIO_BYTES), big.len());
    assert_eq!(cap_buf.len(), MAX_STDIO_BYTES);

    // Invalid ELF fails worker_image validation cleanly.
    assert!(worker_image(b"not-an-elf").is_err());
}

#[test]
fn worker_image_min_bytes_accounts_segments_stack_trampoline_and_tables() {
    let img = elf::Image {
        entry: WORKER_IMAGE_START,
        dynamic: false,
        segments: vec![
            elf::Segment {
                index: 0,
                file: 0x1000,
                start: WORKER_IMAGE_START,
                file_len: 12_000,
                len: 12_000,
                executable: true,
                writable: false,
            },
            elf::Segment {
                index: 1,
                file: 0x4000,
                start: WORKER_IMAGE_START + (4 << 20),
                file_len: 4096,
                len: 3 << 20,
                executable: false,
                writable: true,
            },
        ],
    };
    let required = worker_image_min_bytes(&img).expect("exact preflight bytes");
    // Regions: trampoline (4 KiB) + code (12 KiB) + data (3 MiB) + stack (8 MiB).
    let expected_regions = WORKER_PAGE + 12_288 + (3 << 20) + WORKER_STACK_LEN;
    // Page tables: PML4 + PDPT + PD0 (3) + PTs: trampoline (1) + code (1) + data (2) + stack (4) = 11.
    assert_eq!(required, expected_regions + 11 * WORKER_PAGE);

    // Configurable large stack (64 MiB) accounts for 28 extra 2 MiB leaf PTs and rejects invalid bounds.
    let large_required =
        worker_image_min_bytes_with_stack(&img, WORKER_STACK_MAX_LEN).expect("64 MiB stack");
    let extra_stack = WORKER_STACK_MAX_LEN - WORKER_STACK_LEN;
    let extra_pts = extra_stack >> 21;
    assert_eq!(large_required, required + extra_stack + extra_pts * WORKER_PAGE);
    assert_eq!(
        worker_image_min_bytes_with_stack(&img, WORKER_STACK_LEN - WORKER_PAGE),
        None
    );
    assert_eq!(
        worker_image_min_bytes_with_stack(&img, WORKER_STACK_MAX_LEN + WORKER_PAGE),
        None
    );
    assert_eq!(
        worker_image_min_bytes_with_stack(&img, WORKER_STACK_LEN + 1),
        None
    );

    // Overflowing segment length is rejected before mapping.
    let overflow = elf::Image {
        entry: WORKER_IMAGE_START,
        dynamic: false,
        segments: vec![elf::Segment {
            index: 0,
            file: 0,
            start: WORKER_IMAGE_START,
            file_len: 0,
            len: usize::MAX,
            executable: true,
            writable: false,
        }],
    };
    assert_eq!(worker_image_min_bytes(&overflow), None);
}

#[test]
fn scoped_paths_dirs_metadata_rename_readdir_and_o_excl_work() {
    assert_eq!(resolve_scoped_path("", "/").unwrap(), "");
    assert_eq!(resolve_scoped_path("", ".").unwrap(), "");
    assert_eq!(resolve_scoped_path("src", "./main.rs").unwrap(), "src/main.rs");
    assert_eq!(resolve_scoped_path("src/sub", "../main.rs").unwrap(), "src/main.rs");
    assert_eq!(resolve_scoped_path("src", "/out/a.o").unwrap(), "out/a.o");
    assert_eq!(resolve_scoped_path("src", "../../escape"), Err(EINVAL));
    assert_eq!(resolve_scoped_path("", "../escape"), Err(EINVAL));

    let mut ws = Workspace::new(16, 4096);
    ws.mkdir("tmp").unwrap();
    assert_eq!(ws.mkdir("tmp"), Err(EEXIST));
    assert_eq!(ws.metadata("").unwrap().flags, STAT_FLAG_DIR);
    assert_eq!(ws.metadata("tmp").unwrap().flags, STAT_FLAG_DIR);

    let mut fds = FdTable::default();
    let fd = fds
        .open(&mut ws, "tmp/a.tmp", O_RDWR | O_CREAT | O_EXCL)
        .unwrap();
    assert_eq!(
        fds.open(&mut ws, "tmp/a.tmp", O_RDWR | O_CREAT | O_EXCL),
        Err(EEXIST)
    );
    fds.write(&mut ws, fd, b"objbytes").unwrap();
    let st = fds.fstat(&ws, fd).unwrap();
    assert_eq!(st, StatInfo { size: 8, flags: 0 });
    assert_eq!(StatInfo::decode(&st.encode()), Some(st));
    fds.close(fd).unwrap();

    assert_eq!(ws.rmdir("tmp"), Err(ENOTEMPTY));
    ws.rename("tmp/a.tmp", "out/app.o").unwrap();
    assert_eq!(ws.get("tmp/a.tmp"), None);
    assert_eq!(ws.get("out/app.o"), Some(&b"objbytes"[..]));
    assert_eq!(ws.remove("out"), Err(EISDIR));
    assert_eq!(ws.mkdir("out/app.o/sub"), Err(ENOTDIR));

    let root_dir = ws.readdir("").unwrap();
    assert_eq!(root_dir, b"Dout\0Dtmp\0");
    let out_dir = ws.readdir("out").unwrap();
    assert_eq!(out_dir, b"Fapp.o\0");
    ws.rmdir("tmp").unwrap();
    assert_eq!(ws.metadata("tmp"), Err(ENOENT));

    // Implicit parent directory from mkdir("nested/leaf") must reject file creation at "nested",
    // and renaming a file under itself must fail with ENOTDIR.
    ws.mkdir("nested/leaf").unwrap();
    assert_eq!(ws.insert("nested", b"nope".to_vec()), Err(EEXIST));
    assert_eq!(ws.rename("out/app.o", "out/app.o/child"), Err(ENOTDIR));

    // Read-only toolchain inputs report STAT_FLAG_READONLY and reject rename/overwrite.
    ws.insert_input("ro/core.rlib", b"ro".to_vec()).unwrap();
    let ro_meta = ws.metadata("ro/core.rlib").unwrap();
    assert_eq!(
        ro_meta,
        StatInfo {
            size: 2,
            flags: cranos_runtime::worker::STAT_FLAG_READONLY
        }
    );
    assert_eq!(ws.rename("ro/core.rlib", "out/core.rlib"), Err(EACCES));
    assert_eq!(ws.rename("out/app.o", "ro/core.rlib"), Err(EACCES));
}
