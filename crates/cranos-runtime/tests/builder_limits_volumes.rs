#![forbid(unsafe_code)]

use cranos_runtime::block_volume::PhysicalExtent;
use cranos_runtime::builder::{
    OutputKind, RAM_MAX_FILES, WORKSPACE_MAX_DEPTH, WORKSPACE_MAX_DISK_MIB,
    WORKSPACE_MAX_FILE_BYTES, WORKSPACE_MAX_FILES, WORKSPACE_MIN_DISK_MIB, decode_output,
    is_safe_workspace_path, pack_workspace_into, prepare_build_outputs,
    required_workspace_disk_mib, scan_workspace_entries, workspace_path_depth,
};
use cranos_runtime::builder_volumes::{
    BUILDER_CACHE_CANDIDATE_PATHS, BUILDER_CACHE_MIN_BYTES, BUILDER_TOOLCHAIN_CANDIDATE_PATHS,
    BuilderExtentMap, BuilderStatusView, BuilderVolumeStatusView, is_disabled_volume_arg,
    write_builder_status_json_into,
};

#[test]
fn crws0001_lifted_limits_pack_and_scan_deep_trees_and_over_128_files() {
    assert_eq!(WORKSPACE_MAX_FILES, 4096);
    assert_eq!(WORKSPACE_MAX_DEPTH, 16);
    assert_eq!(WORKSPACE_MAX_FILE_BYTES, 256 << 20);
    assert_eq!(WORKSPACE_MAX_DISK_MIB, 256);

    // Build 260 nested files (> old 128 limit) at depth 6 (> old depth 2 limit) + control files.
    let mut owned: Vec<(String, Vec<u8>)> = Vec::with_capacity(262);
    owned.push((String::from(".vm_status.txt"), b"0\n".to_vec()));
    owned.push((String::from(".vm_log.txt"), b"deep tree ok\n".to_vec()));
    for i in 0..260usize {
        let path = format!("l1/l2/l3/l4/l5/l6/file_{i:04}.txt");
        assert_eq!(workspace_path_depth(&path), 6);
        assert!(is_safe_workspace_path(&path));
        owned.push((path, format!("payload-{i}").into_bytes()));
    }

    let refs: Vec<(&str, &[u8])> = owned
        .iter()
        .map(|(p, b)| (p.as_str(), b.as_slice()))
        .collect();
    let disk_mib = required_workspace_disk_mib(&refs, 4);
    assert!((WORKSPACE_MIN_DISK_MIB..=WORKSPACE_MAX_DISK_MIB).contains(&disk_mib));

    let mut disk = vec![0u8; disk_mib << 20];
    let written = pack_workspace_into(&refs, &mut disk).expect("pack 262 deep files");
    assert!(written > 12);

    let mut scanned = 0usize;
    scan_workspace_entries(&disk, |total, path, data| {
        assert_eq!(total, 262);
        assert!(!path.is_empty());
        assert!(!data.is_empty());
        scanned += 1;
    })
    .expect("scan 262 deep files");
    assert_eq!(scanned, 262);

    let decoded = decode_output(&disk, Some(0)).expect("decode 262 deep files");
    assert_eq!(decoded.len(), 262);

    // > RAM_MAX_FILES text outputs must publish cleanly without overflowing /ram/out mirror.
    let prepared = prepare_build_outputs(&decoded, None);
    assert_eq!(prepared.exit_status, "0");
    assert_eq!(prepared.artifact_lines.len(), 260);
    assert!(prepared.pending_ram_writes.is_empty());
    assert!(prepared.artifact_lines[0].contains("l1/l2/l3/l4/l5/l6/file_0000.txt"));
    assert!(prepared.artifact_lines[259].contains("l1/l2/l3/l4/l5/l6/file_0259.txt"));
    assert_eq!(RAM_MAX_FILES, 128);
}

#[test]
fn crws0001_accepts_max_depth_16_and_rejects_depth_17_duplicates_and_traversals() {
    let depth16 = "d1/d2/d3/d4/d5/d6/d7/d8/d9/d10/d11/d12/d13/d14/d15/d16/leaf.bin";
    let depth17 = "d1/d2/d3/d4/d5/d6/d7/d8/d9/d10/d11/d12/d13/d14/d15/d16/d17/leaf.bin";
    assert_eq!(workspace_path_depth(depth16), 16);
    assert_eq!(workspace_path_depth(depth17), 17);
    assert!(is_safe_workspace_path(depth16));
    assert!(!is_safe_workspace_path(depth17));

    let mut disk = vec![0u8; 64 * 1024];
    pack_workspace_into(&[(depth16, b"ok")], &mut disk).expect("depth 16 accepted");
    assert!(pack_workspace_into(&[(depth17, b"no")], &mut disk).is_err());

    for bad in [
        "../escape.txt",
        "a/../b.txt",
        "./rel.txt",
        "/abs/path.txt",
        "a//b.txt",
        "bad\0name.txt",
        "bad\nname.txt",
    ] {
        assert!(!is_safe_workspace_path(bad), "expected reject for {bad:?}");
        assert!(pack_workspace_into(&[(bad, b"x")], &mut disk).is_err());
    }

    // Duplicate path detection works across the >128 heap-backed hash table path too.
    let mut dup_entries: Vec<(String, Vec<u8>)> = (0..150)
        .map(|i| (format!("dir/f_{i}.txt"), b"v".to_vec()))
        .collect();
    dup_entries.push((String::from("dir/f_42.txt"), b"dup".to_vec()));
    let dup_refs: Vec<(&str, &[u8])> = dup_entries
        .iter()
        .map(|(p, b)| (p.as_str(), b.as_slice()))
        .collect();
    pack_workspace_into(&dup_refs, &mut disk).expect("raw pack");
    assert_eq!(
        scan_workspace_entries(&disk, |_, _, _| {}),
        Err("invalid or duplicate workspace path")
    );

    // Exceeding WORKSPACE_MAX_FILES fails closed on both pack and scan.
    let over: Vec<(String, Vec<u8>)> = (0..=WORKSPACE_MAX_FILES)
        .map(|i| (format!("f{i}"), Vec::new()))
        .collect();
    let over_refs: Vec<(&str, &[u8])> = over
        .iter()
        .map(|(p, b)| (p.as_str(), b.as_slice()))
        .collect();
    assert!(pack_workspace_into(&over_refs, &mut disk).is_err());

    let mut bad_hdr = b"CRWS0001".to_vec();
    bad_hdr.extend_from_slice(&((WORKSPACE_MAX_FILES as u32) + 1).to_le_bytes());
    assert_eq!(
        scan_workspace_entries(&bad_hdr, |_, _, _| {}),
        Err("invalid workspace count")
    );
}

#[test]
fn crws0001_handles_over_32_mib_artifact_with_exact_sha256() {
    // 34 MiB (> old 32 MiB cap) binary artifact round-trips cleanly with zero truncation.
    let size = 34 << 20;
    let mut payload = vec![0u8; size];
    payload[0..4].copy_from_slice(b"\x7fELF");
    for (idx, b) in payload[4..].iter_mut().step_by(4096).enumerate() {
        *b = (idx & 0xFF) as u8;
    }

    let entries: [(&str, &[u8]); 3] = [
        (".vm_status.txt", b"0\n"),
        (".vm_log.txt", b"built 34 MiB artifact\n"),
        ("nested/a/b/c/big.elf", &payload),
    ];
    let needed_mib = required_workspace_disk_mib(&entries, 8);
    assert!((36..=WORKSPACE_MAX_DISK_MIB).contains(&needed_mib));

    let mut disk = vec![0u8; needed_mib << 20];
    pack_workspace_into(&entries, &mut disk).expect("pack 34 MiB artifact");
    let decoded = decode_output(&disk, Some(0)).expect("decode 34 MiB artifact");
    let prepared = prepare_build_outputs(&decoded, None);
    assert_eq!(prepared.exit_status, "0");
    assert_eq!(prepared.artifact_lines.len(), 1);
    assert!(
        prepared.artifact_lines[0].contains("nested/a/b/c/big.elf (35651584 bytes, kind=elf)"),
        "{}",
        prepared.artifact_lines[0]
    );
    assert_eq!(
        cranos_runtime::builder::classify_output("nested/a/b/c/big.elf", &payload, None),
        OutputKind::Elf
    );
}

#[test]
fn builder_extent_map_translates_multi_extent_io_and_rejects_malformed_layouts() {
    let extents = vec![
        PhysicalExtent {
            log_start: 0,
            phys_start: 0x0010_0000,
            len: 2 << 20,
        },
        PhysicalExtent {
            log_start: 2 << 20,
            phys_start: 0x0080_0000,
            len: 4 << 20,
        },
    ];
    let map = BuilderExtentMap::new(1, 512, 6 << 20, extents).expect("valid 6 MiB extent map");
    assert_eq!(map.disk_idx(), 1);
    assert_eq!(map.sector_size(), 512);
    assert_eq!(map.byte_len(), 6 << 20);
    assert_eq!(map.extent_count(), 2);

    // Cross-extent I/O splits cleanly at the 2 MiB boundary.
    let mut visited = Vec::new();
    let ok = map.visit_ranges((2 << 20) - 1024, 4096, |phys, len| {
        visited.push((phys, len));
        true
    });
    assert!(ok);
    assert_eq!(
        visited,
        vec![(0x0010_0000 + (2 << 20) - 1024, 1024), (0x0080_0000, 3072)]
    );

    // Out-of-bounds and unaligned I/O fail closed.
    assert!(!map.visit_ranges(513, 512, |_, _| true));
    assert!(!map.visit_ranges(0, 513, |_, _| true));
    assert!(!map.visit_ranges((6 << 20) - 512, 1024, |_, _| true));

    // Too small, hole, or unaligned extent fails construction.
    assert!(
        BuilderExtentMap::new(
            1,
            512,
            BUILDER_CACHE_MIN_BYTES - 4096,
            vec![PhysicalExtent {
                log_start: 0,
                phys_start: 4096,
                len: BUILDER_CACHE_MIN_BYTES - 4096,
            }],
        )
        .is_err()
    );
    assert!(
        BuilderExtentMap::new(
            1,
            512,
            BUILDER_CACHE_MIN_BYTES,
            vec![PhysicalExtent {
                log_start: 4096,
                phys_start: 4096,
                len: BUILDER_CACHE_MIN_BYTES - 4096,
            }],
        )
        .is_err()
    );
}

#[test]
fn builder_status_json_reports_independent_base_iso_and_attached_volumes() {
    assert!(BUILDER_CACHE_CANDIDATE_PATHS.contains(&"vol0:/cranos/builder-cache.img"));
    assert!(BUILDER_TOOLCHAIN_CANDIDATE_PATHS.contains(&"vol0:/cranos/toolchain.img"));
    assert!(is_disabled_volume_arg(Some("none")));
    assert!(is_disabled_volume_arg(Some("OFF")));
    assert!(!is_disabled_volume_arg(None));

    let mut json = String::new();
    write_builder_status_json_into(
        &mut json,
        &BuilderStatusView {
            default_backend: "linux_guest",
            hardware_virt_backend: "vtx",
            base_iso_independent: true,
            active_builders: 0,
            linux_guest_boots: 2,
            vm_arena_used_bytes: 0,
            scratch_cache: BuilderVolumeStatusView {
                available: true,
                path: "vol0:/cranos/builder-cache.img",
                bytes: 64 << 20,
                writable: true,
                extents: 3,
                note: "ready",
            },
            offline_toolchain: BuilderVolumeStatusView {
                available: false,
                path: "",
                bytes: 0,
                writable: false,
                extents: 0,
                note: "optional toolchain volume not present; base ISO runs independently",
            },
        },
    );
    assert!(json.contains("\"base_iso_independent\":true"), "{json}");
    assert!(json.contains("\"max_files\":4096"), "{json}");
    assert!(json.contains("\"max_depth\":16"), "{json}");
    assert!(json.contains("\"max_disk_mib\":256"), "{json}");
    assert!(json.contains("\"work_tmpfs\":\"size=75%\""), "{json}");
    assert!(
        json.contains(
            "\"scratch_cache\":{\"available\":true,\"path\":\"vol0:/cranos/builder-cache.img\""
        ),
        "{json}"
    );
    assert!(
        json.contains("\"offline_toolchain\":{\"available\":false,\"path\":\"\",\"bytes\":0,\"writable\":false,\"read_only\":true"),
        "{json}"
    );
}
